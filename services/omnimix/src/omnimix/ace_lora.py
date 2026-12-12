"""ACE-Step 1.5 repaint LoRA helpers (T06): handler loading, repaint calls, conditioning capture, LoRA I/O.

Design (see ``reports/T06_ace_lora.md``):

* The DiT is loaded through ACE-Step's own ``AceStepHandler`` with the cluster-safe subclass of
  ``scripts/smoke_ace.py`` (no downloads, no model-code sync into ``models/``, symlink overlay in
  ``cache/ace_ckpt_overlay``). On V100 the handler picks fp16 + eager attention by itself.
* Training uses *exactly* the inference conditioning: :func:`capture_condition` runs the normal
  ``acestep.inference.generate_music`` repaint request and intercepts the handler right before
  diffusion (``_execute_service_generate_diffusion``), then runs ``model.prepare_condition`` once.
  The cached tensors (target latents, context latents = source-with-silence-hole + chunk mask,
  encoder states) feed a plain flow-matching loss on the decoder (:func:`flow_matching_loss`).
* LoRA (PEFT ``inject_adapter_in_model``) on the decoder's self/cross-attention q/k/v/o and MLP
  gate/up/down projections; LoRA weights are fp32 (GradScaler-safe), the base stays fp16.

Units: audio sample rates in Hz, times in s, latent frames at 25 Hz (48 kHz / 1920).
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

PROJ: Path = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
SR_ACE: int = 48_000  # Hz, ACE-Step VAE rate
LATENT_HZ: float = 25.0  # latent frames per second (48 kHz / 1920)
DIT_CONFIG: str = "acestep-v15-turbo"
#: PEFT regex over ``model.decoder`` module names: DiT attention (self + cross) and FFN projections.
LORA_TARGET_REGEX: str = (r".*layers\.\d+\.(self_attn|cross_attn)\.(q_proj|k_proj|v_proj|o_proj)"
                          r"|.*layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)")
DEFAULT_SEED: int = 1234
DEFAULT_STEPS: int = 8  # turbo default


class _Captured(Exception):
    """Raised by the diffusion interceptor once the conditioning payload is captured."""


def _smoke_module() -> ModuleType:
    """Import ``scripts/smoke_ace.py`` (T01) as a module to reuse its overlay + handler subclass."""
    spec = importlib.util.spec_from_file_location("omx_smoke_ace", PROJ / "scripts" / "smoke_ace.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def foreign_gpu_processes() -> Optional[List[int]]:
    """PIDs of other users' compute processes on the granted GPU (first index of
    ``CUDA_VISIBLE_DEVICES``, PCI bus order), or None if ``nvidia-smi`` cannot be queried."""
    import subprocess
    try:
        idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
        uuid = subprocess.run(["nvidia-smi", "-i", idx, "--query-gpu=uuid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
        rows = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    out: List[int] = []
    for r in rows:
        parts = [x.strip() for x in r.split(",")]
        if len(parts) != 2 or parts[0] != uuid:
            continue
        pid = int(parts[1])
        try:
            uid_line = [ln for ln in Path(f"/proc/{pid}/status").read_text().splitlines() if ln.startswith("Uid:")]
            uid = int(uid_line[0].split()[1])
        except (OSError, IndexError, ValueError):
            uid = -1
        if uid != os.getuid():
            out.append(pid)
    return out


def gpu_memory_cap(max_gib: float = 30.0) -> Dict[str, Any]:
    """Cap this process's CUDA memory on device 0 at ``max_gib`` GiB, or at 11 GiB if a process of
    another user runs on the granted GPU (CLAUDE.md rule 3)."""
    free, total = torch.cuda.mem_get_info(0)
    foreign = foreign_gpu_processes()
    is_foreign = bool(foreign) if foreign is not None else (total - free) / 2**30 > 1.0
    cap = 11.0 if is_foreign else max_gib
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2**30 / total), 0)
    return {"gpu_used_before_gib": round((total - free) / 2**30, 3), "foreign_pids": foreign,
            "foreign_process": is_foreign, "cap_gib": cap}


def load_handler(max_gib: float = 30.0, text_encoder_fp32: bool = True) -> Tuple[Any, Dict[str, Any]]:
    """Load ACE-Step 1.5 turbo (fp16 DiT + VAE, fp32 Qwen3 text encoder) on ``cuda:0``.

    Returns ``(handler, info)``; info has the load time (s), dtype, attention implementation and
    the memory cap that was applied.
    """
    sm = _smoke_module()
    overlay = sm.build_overlay(sm.DEFAULT_MODEL_DIR)
    sm._setup_ace_env(overlay)
    info: Dict[str, Any] = gpu_memory_cap(max_gib)
    handler_cls = sm.make_handler_class()
    h = handler_cls()
    t0 = time.perf_counter()
    status, ok = h.initialize_service(
        project_root=str(sm.ACE_RUNTIME_ROOT), config_path=DIT_CONFIG, device="cuda",
        use_flash_attention=False, compile_model=False, offload_to_cpu=False,
        offload_dit_to_cpu=False, quantization=None, prefer_source=None, use_mlx_dit=False)
    if not ok:
        raise RuntimeError(f"initialize_service failed: {status[-1500:]}")
    if h.dtype == torch.bfloat16:  # never bf16 on V100 (upstream only picks it for cc >= 8)
        sm.set_dit_dtype(h, torch.float16)
    if text_encoder_fp32:
        h.text_encoder = h.text_encoder.float()
    info.update(load_seconds=round(time.perf_counter() - t0, 2), dit_dtype=str(h.dtype),
                attn_implementation=str(h.model.config._attn_implementation))
    return h, info


def generation_params(src_path: str, s0: float, s1: float, caption: str, bpm: Optional[int],
                      keyscale: str, seed: int = DEFAULT_SEED, steps: int = DEFAULT_STEPS) -> Any:
    """``GenerationParams`` for an instrumental repaint of [s0, s1) s of ``src_path`` (same settings
    for training capture, evaluation and the generator)."""
    from acestep.constants import TASK_INSTRUCTIONS
    from acestep.inference import GenerationParams
    return GenerationParams(
        task_type="repaint", instruction=TASK_INSTRUCTIONS["repaint"], src_audio=str(src_path),
        caption=caption, lyrics="[Instrumental]", instrumental=True, vocal_language="unknown",
        bpm=bpm, keyscale=keyscale or "", timesignature="4",
        repainting_start=float(s0), repainting_end=float(s1),
        chunk_mask_mode="explicit", repaint_mode="balanced", repaint_strength=0.5,
        inference_steps=int(steps), guidance_scale=1.0, shift=1.0, seed=int(seed),
        thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False,
        enable_normalization=False)


def repaint(h: Any, src_path: str, s0: float, s1: float, caption: str, bpm: Optional[int],
            keyscale: str, seed: int = DEFAULT_SEED, steps: int = DEFAULT_STEPS
            ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Repaint [s0, s1) s of ``src_path``. Returns (audio (2, n) float32 at 48 kHz or None, info)."""
    from acestep.inference import GenerationConfig, generate_music
    params = generation_params(src_path, s0, s1, caption, bpm, keyscale, seed, steps)
    config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[int(seed)], audio_format="wav")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = generate_music(h, None, params, config, save_dir=None)
    torch.cuda.synchronize()
    info: Dict[str, Any] = {"seconds": time.perf_counter() - t0, "success": bool(res.success),
                            "error": res.error}
    if not res.success or not res.audios:
        return None, info
    y = res.audios[0]["tensor"].detach().float().cpu().numpy()
    if y.ndim == 3:
        y = y[0]
    info["sample_rate"] = int(res.audios[0].get("sample_rate", SR_ACE))
    return y.astype(np.float32), info


@torch.no_grad()
def capture_condition(h: Any, src_path: str, s0: float, s1: float, caption: str,
                      bpm: Optional[int], keyscale: str) -> Dict[str, torch.Tensor]:
    """Run the real repaint request up to diffusion and return the DiT conditioning (CPU fp16).

    Keys: ``target_latents`` (T, 64) clean VAE latents of the window; ``context_latents`` (T, 128)
    = [source latents with silence in the repaint range | chunk mask]; ``encoder_hidden_states``
    (L, D); ``encoder_attention_mask`` (L,); ``repaint_mask`` (T,) bool, True inside [s0, s1).
    """
    from acestep.inference import GenerationConfig, generate_music
    box: Dict[str, Any] = {}

    def _intercept(*args: Any, **kwargs: Any) -> Any:
        box["payload"] = kwargs.get("payload", args[0] if args else None)
        raise _Captured()

    params = generation_params(src_path, s0, s1, caption, bpm, keyscale)
    config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[DEFAULT_SEED], audio_format="wav")
    h._execute_service_generate_diffusion = _intercept  # instance attribute shadows the mixin method
    try:
        generate_music(h, None, params, config, save_dir=None)
    except _Captured:
        pass
    finally:
        del h._execute_service_generate_diffusion
    p = box.get("payload")
    if p is None:
        raise RuntimeError(f"conditioning capture failed for {src_path}")
    src = p["src_latents"]
    enc_hs, enc_mask, ctx = h.model.prepare_condition(
        text_hidden_states=p["text_hidden_states"], text_attention_mask=p["text_attention_mask"],
        lyric_hidden_states=p["lyric_hidden_states"], lyric_attention_mask=p["lyric_attention_mask"],
        refer_audio_acoustic_hidden_states_packed=p["refer_audio_acoustic_hidden_states_packed"],
        refer_audio_order_mask=p["refer_audio_order_mask"], hidden_states=src,
        attention_mask=torch.ones(src.shape[0], src.shape[1], device=src.device, dtype=src.dtype),
        silence_latent=h.silence_latent, src_latents=src, chunk_masks=p["chunk_mask"],
        is_covers=p["is_covers"], precomputed_lm_hints_25Hz=p["precomputed_lm_hints_25Hz"])
    rm = p.get("repaint_mask")
    if rm is None:
        raise RuntimeError("no repaint mask in payload (repaint range not applied)")
    out = {"target_latents": p["target_latents"][0], "context_latents": ctx[0],
           "encoder_hidden_states": enc_hs[0], "encoder_attention_mask": enc_mask[0],
           "repaint_mask": rm[0].bool()}
    for k, v in out.items():
        v = v.detach().cpu()
        out[k] = v if v.dtype == torch.bool else v.to(torch.float16)
        if v.dtype != torch.bool and not torch.isfinite(out[k].float()).all():
            raise FloatingPointError(f"non-finite {k} for {src_path}")
    return out


def select_eval_windows(n: int = 60) -> List[Dict[str, Any]]:
    """Deterministic held-out evaluation windows: ``data/r3/val.json`` samples of kind ``ramp``,
    sorted by window id, taken round-robin over source tracks (val tracks never occur in training)."""
    d = json.loads((PROJ / "data" / "r3" / "val.json").read_text())
    s = [x for x in (d["samples"] if isinstance(d, dict) else d) if x.get("kind") == "ramp"]
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for x in sorted(s, key=lambda x: Path(x["audio_path"]).stem):
        by_track.setdefault(x["source_track"], []).append(x)
    out: List[Dict[str, Any]] = []
    i = 0
    while len(out) < n and any(i < len(v) for v in by_track.values()):
        for v in by_track.values():
            if i < len(v) and len(out) < n:
                out.append(v[i])
        i += 1
    return out


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------
def inject_lora(decoder: torch.nn.Module, rank: int = 32, alpha: float = 32.0, dropout: float = 0.0
                ) -> Tuple[List[torch.nn.Parameter], Dict[str, Any]]:
    """Inject PEFT LoRA into ``decoder`` (fp32 LoRA weights, everything else frozen).

    Returns (trainable parameters, config dict saved next to every checkpoint).
    """
    from peft import LoraConfig, inject_adapter_in_model
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGET_REGEX,
                     bias="none", init_lora_weights=True)
    inject_adapter_in_model(cfg, decoder, adapter_name="default")
    params: List[torch.nn.Parameter] = []
    n_mod = 0
    for n, p in decoder.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
            params.append(p)
            n_mod += n.endswith("lora_A.default.weight")
        else:
            p.requires_grad_(False)
    if not params:
        raise RuntimeError("LoRA injection matched no modules")
    meta = {"rank": rank, "alpha": alpha, "dropout": dropout, "target_regex": LORA_TARGET_REGEX,
            "n_modules": n_mod, "trainable_params": int(sum(p.numel() for p in params))}
    return params, meta


def lora_state_dict(decoder: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """CPU fp32 copy of the LoRA weights of ``decoder``."""
    return {n: p.detach().float().cpu().contiguous() for n, p in decoder.named_parameters() if "lora_" in n}


def save_lora(decoder: torch.nn.Module, out_dir: Path, meta: Dict[str, Any]) -> None:
    """Write ``lora.safetensors`` + ``lora_config.json`` into ``out_dir``."""
    from safetensors.torch import save_file
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(lora_state_dict(decoder), str(out_dir / "lora.safetensors"))
    (out_dir / "lora_config.json").write_text(json.dumps(meta, indent=1))


def load_lora(decoder: torch.nn.Module, ckpt_dir: Path) -> Dict[str, Any]:
    """Inject LoRA with the config in ``ckpt_dir`` and load its weights (all keys must match)."""
    from safetensors.torch import load_file
    meta = json.loads((Path(ckpt_dir) / "lora_config.json").read_text())
    inject_lora(decoder, rank=int(meta["rank"]), alpha=float(meta["alpha"]))
    sd = load_file(str(Path(ckpt_dir) / "lora.safetensors"))
    own = dict(decoder.named_parameters())
    missing = [k for k in own if "lora_" in k and k not in sd]
    unexpected = [k for k in sd if k not in own]
    if missing or unexpected:
        raise RuntimeError(f"LoRA key mismatch: missing {missing[:3]}, unexpected {unexpected[:3]}")
    with torch.no_grad():
        for k, v in sd.items():
            own[k].copy_(v.to(own[k].device, own[k].dtype))
    decoder.eval()
    return meta


def latest_checkpoint(run_dir: Path) -> Optional[Path]:
    """Newest complete checkpoint ``run_dir/ckpt_XXXXXX`` (has a ``DONE`` marker) or None."""
    cks = sorted(p for p in Path(run_dir).glob("ckpt_*") if (p / "DONE").exists())
    return cks[-1] if cks else None


def flow_matching_loss(decoder: torch.nn.Module, batch: Dict[str, torch.Tensor], timestep_mu: float,
                       timestep_sigma: float, outside_weight: float = 0.1,
                       generator: Optional[torch.Generator] = None, amp: bool = True
                       ) -> Tuple[torch.Tensor, float]:
    """Repaint flow-matching loss for one window (batch size 1, tensors on the decoder's device).

    x_t = t * noise + (1 - t) * x0 over the whole window (outside the repaint range this is exactly
    the noised source the sampler injects), t ~ sigmoid(N(mu, sigma)) as in ACE-Step training;
    target velocity = noise - x0; per-frame MSE weighted 1 inside the repaint range and
    ``outside_weight`` outside. ``amp``: fp16 autocast (fp16 DiT); False for an fp32 DiT.
    Returns (fp32 loss, t).
    """
    x0 = batch["target_latents"].unsqueeze(0)
    dev = x0.device
    t = torch.sigmoid(torch.randn((1,), device=dev, generator=generator) * timestep_sigma + timestep_mu)
    noise = torch.randn(x0.shape, device=dev, generator=generator, dtype=torch.float32)
    dt = torch.float16 if amp else torch.float32
    xt = (t.view(1, 1, 1) * noise + (1.0 - t.view(1, 1, 1)) * x0.float()).to(dt)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        out = decoder(hidden_states=xt, timestep=t.to(dt), timestep_r=t.to(dt),
                      attention_mask=torch.ones(1, x0.shape[1], device=dev, dtype=dt),
                      encoder_hidden_states=batch["encoder_hidden_states"].unsqueeze(0).to(dt),
                      encoder_attention_mask=batch["encoder_attention_mask"].unsqueeze(0),
                      context_latents=batch["context_latents"].unsqueeze(0).to(dt))[0]
    err = (out.float() - (noise - x0.float())).pow(2).mean(-1)[0]  # (T,)
    m = batch["repaint_mask"].float()
    w = m + outside_weight * (1.0 - m)
    return (err * w).sum() / w.sum(), float(t.item())
