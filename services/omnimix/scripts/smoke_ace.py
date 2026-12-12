#!/usr/bin/env python3
"""ACE-Step 1.5 instrumental-repaint smoke test for V100 (sm_70, fp16-only).

Builds a 22-s, 48 kHz stereo source = excerpt A (0-8 s) + 6-s silent gap (8-14 s)
+ excerpt B (14-22 s), then asks ACE-Step 1.5 (turbo DiT, DiT-only: the 5 Hz LM is
never loaded because ``repaint`` is a direct-conditioning task, see
``acestep/inference.py:36`` ``DIRECT_CONDITIONING_TASKS`` and ``:654`` ``skip_lm``)
to repaint the gap [8 s, 14 s] with BPM/key/time-signature metadata.

Runs fp16 first (never bf16). If the DiT produces NaN/Inf (the handler raises a
``RuntimeError("Generation produced NaN or Inf latents ...")`` in
``acestep/core/generation/handler/generate_music_decode.py``) or the decoded audio
is non-finite, it retries with the DiT cast to fp32.

ACE-Step is used from source (``src/third_party/ACE-Step-1.5`` on ``sys.path``), not
pip-installed. Nothing under ``src/third_party`` or ``models/`` is modified: the
handler's auto-download (``_ensure_models_present``) and model-code sync
(``_sync_model_code_if_needed``, which would overwrite ``.py`` files in the model
dir) are disabled in a subclass, and an overlay checkpoint dir is built under
``$PROJ/cache/ace_ckpt_overlay`` (symlinks to the weights + the repo's current
model code from ``acestep/models/turbo``).

Outputs: ``<out-dir>/ace_source.wav``, ``<out-dir>/ace_repaint.wav``,
``<out-dir>/ace.json``.  Exit codes: 0 ok, 1 failed, 2 skipped (missing weights).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJ: Path = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
ACE_ROOT: Path = PROJ / "src" / "third_party" / "ACE-Step-1.5"
DEFAULT_MODEL_DIR: Path = PROJ / "models" / "ACE-Music__Ace-Step1.5"
DEFAULT_OUT_DIR: Path = PROJ / "results" / "smoke"
OVERLAY_DIR: Path = PROJ / "cache" / "ace_ckpt_overlay"
ACE_RUNTIME_ROOT: Path = PROJ / "cache" / "ace_runtime_root"

SR: int = 48_000  # Hz; ACE-Step 1.5 VAE native rate (AceStepHandler.sample_rate)
SEG_A_S: float = 8.0  # s
GAP_S: float = 6.0  # s
SEG_B_S: float = 8.0  # s
TOTAL_S: float = SEG_A_S + GAP_S + SEG_B_S  # 22 s
REPAINT_START_S: float = SEG_A_S  # 8 s
REPAINT_END_S: float = SEG_A_S + GAP_S  # 14 s
BPM: int = 124
KEYSCALE: str = "A minor"  # format from acestep/constants.py VALID_KEYSCALES
TIMESIG: str = "4"  # '4' == 4/4 (GenerationParams docstring)
DIT_CONFIG: str = "acestep-v15-turbo"

# Files the DiT-only repaint path needs (relative to the model repo root).
REQUIRED_FILES: Dict[str, List[str]] = {
    "acestep-v15-turbo": ["config.json", "model.safetensors", "silence_latent.pt"],
    "vae": ["config.json", "diffusion_pytorch_model.safetensors"],
    "Qwen3-Embedding-0.6B": ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"],
}


class SmokeTimeout(Exception):
    """Raised by SIGALRM when the wall-clock budget (--timeout-s) is exhausted."""


def _on_alarm(signum: int, frame: Any) -> None:  # noqa: ARG001
    """SIGALRM handler: abort the run with :class:`SmokeTimeout`."""
    raise SmokeTimeout("wall-clock timeout reached")


# --------------------------------------------------------------------------- weights
def check_weights(model_dir: Path) -> Tuple[List[str], Dict[str, int]]:
    """Return (missing relative paths, {relative path: size in bytes}) for REQUIRED_FILES."""
    missing: List[str] = []
    sizes: Dict[str, int] = {}
    for sub, files in REQUIRED_FILES.items():
        for f in files:
            rel = f"{sub}/{f}"
            p = model_dir / sub / f
            if not p.is_file() or p.stat().st_size == 0:
                missing.append(rel)
            else:
                sizes[rel] = p.stat().st_size
    return missing, sizes


def download_marker_present(repo_id: str = "ACE-Music/Ace-Step1.5") -> bool:
    """Return True if ``logs/downloads.log`` contains ``DONE <repo_id>`` (informational)."""
    log = PROJ / "logs" / "downloads.log"
    try:
        return any(line.strip().endswith(f"DONE {repo_id}") or f"DONE {repo_id}" in line
                   for line in log.read_text(errors="replace").splitlines())
    except OSError:
        return False


def build_overlay(model_dir: Path, overlay: Path = OVERLAY_DIR) -> Path:
    """Create a checkpoint dir that the handler can load without touching ``model_dir``.

    Layout expected by ``AceStepHandler.initialize_service`` (checkpoint_dir/<config_path>,
    checkpoint_dir/vae, checkpoint_dir/Qwen3-Embedding-0.6B; see
    ``init_service_orchestrator.py`` / ``init_service_loader_components.py``).
    The DiT folder gets symlinks to the weights/config and *copies* of the repo's model
    code (``acestep/models/turbo/*.py``), which is what upstream's
    ``_sync_model_code_files`` would otherwise write into the downloaded model folder.
    """
    overlay.mkdir(parents=True, exist_ok=True)
    for sub in ("vae", "Qwen3-Embedding-0.6B"):
        link = overlay / sub
        if link.is_symlink() or link.exists():
            if link.resolve() == (model_dir / sub).resolve():
                continue
            raise RuntimeError(f"overlay entry {link} exists and points elsewhere")
        link.symlink_to(model_dir / sub, target_is_directory=True)
    dit = overlay / DIT_CONFIG
    dit.mkdir(exist_ok=True)
    for f in REQUIRED_FILES[DIT_CONFIG]:
        link = dit / f
        if link.is_symlink() and link.resolve() == (model_dir / DIT_CONFIG / f).resolve():
            continue
        if link.is_symlink() or link.exists():
            raise RuntimeError(f"overlay entry {link} exists and points elsewhere")
        link.symlink_to(model_dir / DIT_CONFIG / f)
    for src in sorted((ACE_ROOT / "acestep" / "models" / "turbo").glob("*.py")):
        if src.name == "__init__.py":
            continue
        shutil.copy2(src, dit / src.name)
    return overlay


# --------------------------------------------------------------------------- audio
def synth_track(duration_s: float = TOTAL_S, sr: int = SR, bpm: float = BPM, seed: int = 0) -> np.ndarray:
    """Deterministic four-on-the-floor test track (A minor, Am-F-C-G), shape (2, n), float32.

    Kick on every beat, closed hats on off-beat 8ths, saw bass on 8ths following the chord
    root, sine-triad pad. Peak-normalised to -3 dBFS. Time axis in seconds, sr in Hz.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sr))
    t = np.arange(n) / sr
    beat = 60.0 / bpm  # s
    out = np.zeros((2, n), dtype=np.float64)

    # Kick: exponential pitch sweep 150 -> 45 Hz, 0.25-s decay.
    kl = int(0.30 * sr)
    tk = np.arange(kl) / sr
    f_k = 45.0 + 105.0 * np.exp(-tk / 0.03)
    kick = np.sin(2 * np.pi * np.cumsum(f_k) / sr) * np.exp(-tk / 0.09)
    # Hat: seeded white noise, first-difference high-pass, 40-ms decay.
    hl = int(0.06 * sr)
    th = np.arange(hl) / sr
    hat = np.diff(rng.standard_normal(hl + 1)) * np.exp(-th / 0.012) * 0.12

    n_beats = int(math.ceil(duration_s / beat)) + 1
    for b in range(n_beats):
        s = int(round(b * beat * sr))
        if s < n:
            e = min(n, s + kl)
            out[:, s:e] += 0.9 * kick[: e - s]
        s8 = int(round((b + 0.5) * beat * sr))
        if s8 < n:
            e = min(n, s8 + hl)
            out[0, s8:e] += hat[: e - s8] * 0.9
            out[1, s8:e] += hat[: e - s8] * 1.1

    # Chord loop: one chord per bar (4 beats). MIDI roots: A2, F2, C3, G2.
    roots = [45, 41, 48, 43]
    triads = [[57, 60, 64], [53, 57, 60], [55, 60, 64], [55, 59, 62]]
    midi_hz = lambda m: 440.0 * 2 ** ((m - 69) / 12.0)  # noqa: E731
    bar = 4 * beat
    for k in range(int(math.ceil(duration_s / bar))):
        c = k % 4
        s, e = int(round(k * bar * sr)), min(n, int(round((k + 1) * bar * sr)))
        if s >= n:
            break
        tt = np.arange(e - s) / sr
        # Bass: 8th-note saw (8 partials) with per-note decay.
        f0 = midi_hz(roots[c] - 12)
        ph8 = np.mod(tt, beat / 2) / (beat / 2)
        env_b = np.exp(-ph8 * 3.0)
        saw = sum(np.sin(2 * np.pi * f0 * h * tt) / h for h in range(1, 9))
        out[:, s:e] += 0.25 * saw * env_b
        # Pad: sine triad, soft attack/release per bar.
        env_p = np.minimum(1.0, tt / 0.05) * np.minimum(1.0, (tt[-1] - tt + 1e-9) / 0.05)
        pad = sum(np.sin(2 * np.pi * midi_hz(m) * tt + 0.3 * i) for i, m in enumerate(triads[c]))
        out[0, s:e] += 0.07 * pad * env_p
        out[1, s:e] += 0.07 * np.roll(pad, 24) * env_p
    out *= 10 ** (-3 / 20) / max(1e-9, np.abs(out).max())
    return out.astype(np.float32)


def load_input_audio(path: Path, sr: int = SR) -> np.ndarray:
    """Read an audio file with soundfile, return float32 (2, n) at ``sr`` Hz."""
    import soundfile as sf
    from scipy.signal import resample_poly

    x, file_sr = sf.read(str(path), dtype="float32", always_2d=True)  # (n, ch)
    x = x.T
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    x = x[:2]
    if file_sr != sr:
        g = math.gcd(int(file_sr), sr)
        x = resample_poly(x, sr // g, int(file_sr) // g, axis=1).astype(np.float32)
    return x


def build_source(track: np.ndarray, offset_s: float = 0.0, sr: int = SR) -> np.ndarray:
    """Return the 22-s source: track[off:off+8] + 6 s silence + track[off+14:off+22] (grid-aligned)."""
    o = int(round(offset_s * sr))
    need = o + int(round(TOTAL_S * sr))
    if track.shape[1] < need:
        raise ValueError(f"input needs >= {need / sr:.1f} s from offset, has {track.shape[1] / sr:.1f} s")
    a0, a1 = o, o + int(round(SEG_A_S * sr))
    b0, b1 = o + int(round(REPAINT_END_S * sr)), need
    src = np.zeros((2, need - o), dtype=np.float32)
    src[:, : a1 - a0] = track[:, a0:a1]
    src[:, b0 - o:] = track[:, b0:b1]
    return src


def rms_dbfs(x: np.ndarray, t0: float, t1: float, sr: int = SR) -> float:
    """RMS level (dBFS, full-scale sine = -3 dB) of x[:, t0:t1] (seconds)."""
    seg = x[:, int(round(t0 * sr)): int(round(t1 * sr))]
    if seg.size == 0:
        return float("nan")
    r = float(np.sqrt(np.mean(np.square(seg.astype(np.float64)))))
    return 20.0 * math.log10(max(r, 1e-12))


def region_stats(y: np.ndarray, src: np.ndarray, sr: int = SR) -> Dict[str, Any]:
    """RMS of the repainted region, boundary windows (+-0.25 s), context, and splice error."""
    win = {
        "a_context_0_7.5s": (0.0, 7.5),
        "boundary_in_7.75_8.25s": (REPAINT_START_S - 0.25, REPAINT_START_S + 0.25),
        "repaint_8_14s": (REPAINT_START_S, REPAINT_END_S),
        "repaint_core_9_13s": (REPAINT_START_S + 1.0, REPAINT_END_S - 1.0),
        "boundary_out_13.75_14.25s": (REPAINT_END_S - 0.25, REPAINT_END_S + 0.25),
        "b_context_14.5_22s": (REPAINT_END_S + 0.5, TOTAL_S),
    }
    out: Dict[str, Any] = {"output_rms_dbfs": {}, "source_rms_dbfs": {}}
    for k, (a, b) in win.items():
        out["output_rms_dbfs"][k] = rms_dbfs(y, a, b, sr)
        out["source_rms_dbfs"][k] = rms_dbfs(src, a, b, sr)
    n = min(y.shape[1], src.shape[1])
    keep = np.ones(n, dtype=bool)
    keep[int((REPAINT_START_S - 0.5) * sr): int((REPAINT_END_S + 0.5) * sr)] = False
    out["max_abs_err_outside_repaint_pm0.5s"] = float(np.abs(y[:, :n][:, keep] - src[:, :n][:, keep]).max())
    out["peak_abs"] = float(np.abs(y).max())
    out["output_seconds"] = y.shape[1] / sr
    return out


# --------------------------------------------------------------------------- versions
def collect_versions() -> Dict[str, Any]:
    """Return interpreter/library/GPU versions and the ACE-Step git commit."""
    v: Dict[str, Any] = {"python": platform.python_version()}
    for mod in ("torch", "transformers", "diffusers", "numpy", "soundfile", "safetensors",
                "accelerate", "vector_quantize_pytorch", "einops", "peft", "loguru"):
        try:
            m = __import__(mod)
            v[mod] = getattr(m, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001
            v[mod] = f"unavailable: {type(exc).__name__}: {exc}"
    try:
        import torch
        v["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            v["gpu"] = torch.cuda.get_device_name(0)
            v["gpu_capability"] = list(torch.cuda.get_device_capability(0))
            v["torch_arch_list"] = torch.cuda.get_arch_list()
    except Exception:  # noqa: BLE001
        pass
    try:
        v["acestep_commit"] = subprocess.run(
            ["git", "-C", str(ACE_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        v["acestep_commit"] = "unknown"
    v["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    return v


# --------------------------------------------------------------------------- ACE-Step
def _setup_ace_env(overlay: Path) -> None:
    """Set env vars read by ACE-Step *before* importing it; put the repo on sys.path."""
    ACE_RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(overlay)        # model_downloader.get_checkpoints_dir
    os.environ["ACESTEP_PROJECT_ROOT"] = str(ACE_RUNTIME_ROOT)  # progress.py .cache/acestep/...
    os.environ["ACESTEP_USE_FLASH_ATTENTION"] = "0"             # API/server paths only; we pass False
    os.environ["ACESTEP_DISABLE_TQDM"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HOME", str(PROJ / "cache" / "hf"))
    if sys.pycache_prefix is None:
        # Keep .pyc files of the third-party tree out of src/third_party.
        sys.pycache_prefix = str(PROJ / "cache" / "pycache")
    if str(ACE_ROOT) not in sys.path:
        sys.path.insert(0, str(ACE_ROOT))


def make_handler_class() -> type:
    """Build an ``AceStepHandler`` subclass safe for this cluster (no downloads, fp32 text encoder)."""
    import torch
    from acestep.handler import AceStepHandler

    class SmokeAceHandler(AceStepHandler):
        """AceStepHandler with downloads/code-sync disabled and an fp32 text encoder."""

        text_encoder_fp32: bool = True

        def _ensure_models_present(self, *, checkpoint_path: Path, config_path: str,
                                   prefer_source: Optional[str], vae_variant: Optional[str] = None):
            """Never download (upstream auto-downloads in init_service_downloads.py); just verify."""
            missing, _ = check_weights(Path(checkpoint_path))
            if missing:
                return f"ERROR: missing weights (download disabled): {missing}", False
            return None

        @staticmethod
        def _sync_model_code_if_needed(config_path: str, checkpoint_path: Path) -> None:
            """No-op: the overlay already holds the repo's model code; never write into models/."""
            return None

        def infer_text_embeddings(self, text_token_idss: "torch.Tensor") -> "torch.Tensor":
            """Run the Qwen3 text encoder (fp32 if enabled) and cast hidden states to the DiT dtype."""
            out = super().infer_text_embeddings(text_token_idss)
            return out.to(self.dtype)

        def infer_lyric_embeddings(self, lyric_token_ids: "torch.Tensor") -> "torch.Tensor":
            """Embed lyric tokens (fp32 table if enabled) and cast to the DiT dtype."""
            out = super().infer_lyric_embeddings(lyric_token_ids)
            return out.to(self.dtype)

    return SmokeAceHandler


def set_dit_dtype(handler: Any, dtype: Any) -> None:
    """Cast the DiT (``handler.model``) and silence latent to ``dtype``; VAE/text encoder untouched."""
    handler.model = handler.model.to(dtype)
    handler.dtype = dtype
    handler.silence_latent = handler.silence_latent.to(dtype)


def param_dtype_counts(module: Any) -> Dict[str, int]:
    """Return {dtype name: number of parameters} for a torch module."""
    counts: Dict[str, int] = {}
    for p in module.parameters():
        k = str(p.dtype).replace("torch.", "")
        counts[k] = counts.get(k, 0) + p.numel()
    return counts


def run_repaint(handler: Any, src_path: Path, seed: int, steps: int, shift: float, caption: str
                ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Call ``acestep.inference.generate_music`` for an instrumental repaint of [8 s, 14 s].

    Returns (audio (2, n) float32 at 48 kHz or None, info dict with timing/errors).
    """
    import torch
    from acestep.constants import TASK_INSTRUCTIONS
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    params = GenerationParams(
        task_type="repaint",
        instruction=TASK_INSTRUCTIONS["repaint"],
        src_audio=str(src_path),
        caption=caption,
        lyrics="[Instrumental]",
        instrumental=True,
        vocal_language="unknown",
        bpm=BPM,
        keyscale=KEYSCALE,
        timesignature=TIMESIG,
        repainting_start=REPAINT_START_S,
        repainting_end=REPAINT_END_S,
        chunk_mask_mode="explicit",  # what the Gradio UI uses for repaint (generation_task_type.py)
        repaint_mode="balanced",
        repaint_strength=0.5,
        inference_steps=steps,
        guidance_scale=1.0,  # turbo: handler forces 1.0 anyway (generate_music.py, issue #927)
        shift=shift,
        seed=seed,
        thinking=False,
        use_cot_metas=False,
        use_cot_caption=False,
        use_cot_language=False,
        enable_normalization=False,  # keep level comparable with the source
    )
    config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = generate_music(handler, None, params, config, save_dir=None)
    torch.cuda.synchronize()
    info: Dict[str, Any] = {
        "seconds": time.perf_counter() - t0,
        "max_memory_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "max_memory_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "success": bool(res.success),
        "error": res.error,
        "status_message": (res.status_message or "")[-2000:],
        "time_costs": {k: float(v) for k, v in (res.extra_outputs or {}).get("time_costs", {}).items()
                       if isinstance(v, (int, float))},
    }
    if not res.success or not res.audios:
        return None, info
    wav = res.audios[0]["tensor"]
    info["sample_rate"] = int(res.audios[0].get("sample_rate", SR))
    y = wav.detach().float().cpu().numpy()
    if y.ndim == 3:
        y = y[0]
    return y.astype(np.float32), info


def is_nan_error(info: Dict[str, Any]) -> bool:
    """True if the generate call failed with the handler's NaN/Inf message."""
    msg = f"{info.get('error') or ''} {info.get('status_message') or ''}".lower()
    return ("nan" in msg.split() or "nan or inf" in msg or "nan/inf" in msg or "inf latents" in msg)


# --------------------------------------------------------------------------- main
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """CLI arguments."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR,
                    help="ACE-Music/Ace-Step1.5 snapshot (needs acestep-v15-turbo/, vae/, Qwen3-Embedding-0.6B/)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--input-audio", type=Path, default=None,
                    help="optional track; excerpts A=[off,off+8s], B=[off+14s,off+22s]; else synthetic 124-BPM loop")
    ap.add_argument("--input-offset-s", type=float, default=0.0, help="offset into --input-audio (s)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=8, help="diffusion steps (turbo default 8)")
    ap.add_argument("--shift", type=float, default=3.0, help="timestep shift (docs/en/INFERENCE.md: 3.0 for turbo)")
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16", help="DiT dtype for the first attempt")
    ap.add_argument("--no-fp32-retry", action="store_true", help="do not retry in fp32 on NaN/Inf")
    ap.add_argument("--attn", choices=["auto", "eager", "sdpa"], default="auto",
                    help="auto = upstream choice (eager on pre-Ampere, init_service_loader.py:146)")
    ap.add_argument("--text-encoder-dtype", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--vae-dtype", choices=["fp16", "fp32"], default="fp16",
                    help="VAE dtype (upstream: fp16 on cc<8, memory_utils.py:_get_vae_dtype); "
                         "auto-upgraded to fp32 on retry if the decoded audio is non-finite")
    ap.add_argument("--max-gib", type=float, default=12.0, help="per-process CUDA memory cap (GiB)")
    ap.add_argument("--caption", type=str,
                    default="instrumental four-on-the-floor house groove, punchy kick, closed hi-hats, "
                            "saw bass, warm minor pad chords, club DJ mix transition")
    ap.add_argument("--timeout-s", type=int, default=900, help="wall-clock budget for load+generate (s)")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Run the smoke test; write WAVs and ace.json; return the process exit code."""
    args = parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "ace.json"
    report: Dict[str, Any] = {
        "status": "failed",
        "script": str(Path(__file__).resolve()),
        "argv": sys.argv[1:] if argv is None else argv,
        "started": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "model_dir": str(args.model_dir),
        "task": {"task_type": "repaint", "repainting_start_s": REPAINT_START_S, "repainting_end_s": REPAINT_END_S,
                 "bpm": BPM, "keyscale": KEYSCALE, "timesignature": TIMESIG, "lyrics": "[Instrumental]",
                 "seed": args.seed, "steps": args.steps, "shift": args.shift, "lm_used": False,
                 "chunk_mask_mode": "explicit", "repaint_mode": "balanced", "repaint_strength": 0.5,
                 "sample_rate_hz": SR, "duration_s": TOTAL_S},
    }

    def dump(code: int) -> int:
        report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
        json_path.write_text(json.dumps(report, indent=2, default=str))
        print(json.dumps({k: report.get(k) for k in ("status", "dtype_used", "nan_fp16", "attempts_summary",
                                                      "missing", "error")}, default=str))
        return code

    missing, sizes = check_weights(args.model_dir)
    report["download_marker_done"] = download_marker_present()
    if missing:
        report.update(status="skipped_missing_weights", missing=missing,
                      error="required ACE-Step weight files missing; not loading")
        return dump(2)
    report["weight_sizes_bytes"] = sizes

    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(max(1, int(args.timeout_s)))
    try:
        # ---- source audio
        if args.input_audio is not None:
            track = load_input_audio(args.input_audio)
            report["source"] = {"kind": "file", "path": str(args.input_audio), "offset_s": args.input_offset_s}
        else:
            track = synth_track()
            report["source"] = {"kind": "synthetic", "bpm": BPM, "key": KEYSCALE, "seed": 0}
        src = build_source(track, args.input_offset_s if args.input_audio is not None else 0.0)
        import soundfile as sf
        src_path = out_dir / "ace_source.wav"
        sf.write(str(src_path), src.T, SR, subtype="PCM_16")
        report["source"]["wav"] = str(src_path)

        # ---- ACE-Step
        overlay = build_overlay(args.model_dir)
        _setup_ace_env(overlay)
        report["versions"] = collect_versions()
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        total = torch.cuda.get_device_properties(0).total_memory
        frac = min(1.0, args.max_gib * 2**30 / total)
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        report["memory_fraction"] = frac

        Handler = make_handler_class()
        handler = Handler()
        t0 = time.perf_counter()
        status_msg, ok = handler.initialize_service(
            project_root=str(ACE_RUNTIME_ROOT), config_path=DIT_CONFIG, device="cuda",
            use_flash_attention=False, compile_model=False, offload_to_cpu=False,
            offload_dit_to_cpu=False, quantization=None, prefer_source=None, use_mlx_dit=False,
        )
        report["load_seconds"] = time.perf_counter() - t0
        report["init_status"] = status_msg[-3000:]
        if not ok:
            raise RuntimeError(f"initialize_service failed: {status_msg[-1500:]}")
        report["load_max_memory_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        report["handler_auto_dtype"] = str(handler.dtype)
        if handler.dtype == torch.bfloat16:
            # Never run bf16 on V100 (emulated). Upstream only picks bf16 for cc>=8.
            set_dit_dtype(handler, torch.float16)
        if args.attn != "auto":
            handler.model.config._attn_implementation = args.attn
        report["attn_implementation"] = handler.model.config._attn_implementation
        if args.text_encoder_dtype == "fp32":
            handler.text_encoder = handler.text_encoder.float()
        report["text_encoder_param_dtypes"] = param_dtype_counts(handler.text_encoder)
        report["vae_param_dtypes"] = param_dtype_counts(handler.vae)

        if args.vae_dtype == "fp32":
            handler.vae = handler.vae.float()
        first = torch.float16 if args.dtype == "fp16" else torch.float32
        plan = [first] + ([torch.float32] if first == torch.float16 and not args.no_fp32_retry else [])
        attempts: List[Dict[str, Any]] = []
        y: Optional[np.ndarray] = None
        for dt in plan:
            set_dit_dtype(handler, dt)
            if attempts and attempts[-1].get("output_finite") is False:
                # Latents were finite but the decoded waveform was not -> fp16 VAE overflow.
                handler.vae = handler.vae.float()
            dt_counts = param_dtype_counts(handler.model)
            assert "bfloat16" not in dt_counts, "bf16 parameters present in DiT"
            assert "bfloat16" not in param_dtype_counts(handler.vae), "bf16 parameters present in VAE"
            att: Dict[str, Any] = {"dit_dtype": str(dt).replace("torch.", ""), "dit_param_dtypes": dt_counts,
                                   "vae_dtype": str(next(handler.vae.parameters()).dtype).replace("torch.", "")}
            try:
                y_try, info = run_repaint(handler, src_path, args.seed, args.steps, args.shift, args.caption)
                att.update(info)
            except SmokeTimeout:
                raise
            except Exception as exc:  # noqa: BLE001
                y_try = None
                att.update(success=False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            nan = False
            if y_try is not None:
                att["output_finite"] = bool(np.isfinite(y_try).all())
                nan = not att["output_finite"]
            else:
                nan = is_nan_error(att)
            att["nan_or_inf"] = nan
            attempts.append(att)
            if y_try is not None and not nan:
                y = y_try
                report["dtype_used"] = att["dit_dtype"]
                report["vae_dtype_used"] = att["vae_dtype"]
                break
            if not nan:
                break  # non-NaN failure: fp32 retry would not help; report it
        report["attempts"] = attempts
        report["attempts_summary"] = [{k: a.get(k) for k in ("dit_dtype", "vae_dtype", "success", "nan_or_inf",
                                                             "seconds", "max_memory_allocated_gib")}
                                      for a in attempts]
        report["nan_fp16"] = next((a["nan_or_inf"] for a in attempts if a["dit_dtype"] == "float16"), None)
        if y is None:
            report["error"] = attempts[-1].get("error") if attempts else "no attempt ran"
            return dump(1)
        out_wav = out_dir / "ace_repaint.wav"
        sf.write(str(out_wav), np.clip(y, -1.0, 1.0).T, SR, subtype="PCM_16")
        report["output_wav"] = str(out_wav)
        report["metrics"] = region_stats(y, src)
        report["seconds"] = attempts[-1].get("seconds")
        report["max_memory_allocated_gib"] = attempts[-1].get("max_memory_allocated_gib")
        report["status"] = "ok"
        return dump(0)
    except SmokeTimeout as exc:
        report.update(status="failed", error=f"timeout after {args.timeout_s} s: {exc}",
                      traceback=traceback.format_exc())
        return dump(1)
    except Exception as exc:  # noqa: BLE001
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        return dump(1)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    sys.exit(main())
