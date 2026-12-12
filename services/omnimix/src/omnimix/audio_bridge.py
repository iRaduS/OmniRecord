"""Beat-aligned audio bridges between two tracks with ACE-Step 1.5 repaint (T06).

The pipeline gives the tail of deck A (ending on a downbeat of A, where the bridge starts), the head
of deck B (starting on a downbeat of B, where the bridge ends), the bridge length in bars and the
tempo/key path (A -> B) from the planner's EDL. The bridge duration is the exact sum of the beat
periods along the tempo path (:func:`bridge_duration_s`), so A's beat grid runs into B's grid without
a seam jump. ACE-Step repaints the gap of ``[tail_a | gap | head_b]`` (the gap content is irrelevant:
repaint replaces it with the silence latent) with the shared caption template
(:func:`omnimix.captions.audio_bridge_caption`); the optional LoRA comes from ``scripts/train_ace_lora.py``.
Without a LoRA (or if the LoRA output is non-finite) the base model is used; if that is non-finite too the row
says ``nan: True`` and the caller (``pipeline.mix``) falls back to the DSP mix (each step logs a warning).
T13: the bridge is gained to the integrated LUFS of the context excerpts (last/first ``CTX_S`` s of
``tail_a``/``head_b``) and limited to -1 dBTP (:func:`match_loudness`); ``BridgeRequest.match_loudness=False``
or ``OMX_BRIDGE_LOUDNESS_MATCH=0`` disables it.

Units: audio (2, n) float32 at ``sr`` Hz (the mix rate, 44.1 kHz by default), times in s, tempo in BPM.
"""
from __future__ import annotations

import logging
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
log = logging.getLogger("omnimix.audio_bridge")

CTX_S = 4.0            # context excerpt per side (s), same as audio_metrics.lufs_dip
CEILING_DBTP = -1.0    # true-peak ceiling of the limiter (dBTP)
MAX_GAIN_DB = 24.0     # |gain| cap of the loudness match (dB), so a near-silent bridge is not blown up


def true_peak_db(x: np.ndarray, oversample: int = 4) -> float:
    """True peak (dBTP) of ``x`` (C, n) estimated with ``oversample``-x polyphase oversampling (BS.1770-4 annex 2)."""
    from scipy.signal import resample_poly
    x = np.atleast_2d(np.asarray(x, np.float32))
    if x.shape[-1] == 0:
        return float("-inf")
    pk = float(np.max(np.abs(resample_poly(x, oversample, 1, axis=-1))))
    pk = max(pk, float(np.max(np.abs(x))))
    return 20.0 * math.log10(pk) if pk > 0 else float("-inf")


def limit_true_peak(x: np.ndarray, sr: int, ceiling_dbtp: float = CEILING_DBTP, lookahead_s: float = 0.005,
                    oversample: int = 4) -> Tuple[np.ndarray, Dict[str, float]]:
    """Look-ahead peak limiter: (C, n) float32 -> (C, n) float32 with true peak <= ``ceiling_dbtp`` dBTP.

    Gain curve: per-sample need ``min(1, ceiling / |x_os|)`` (4x oversampled, max over channels), held over
    2 x ``lookahead_s`` by a sliding minimum and smoothed by a ``lookahead_s`` moving average (so it is still below
    the need); a final static trim guarantees the ceiling. Returns (y, {"tp_in_dbtp", "tp_out_dbtp", "gr_max_db"}).
    """
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    from scipy.signal import resample_poly
    x = np.asarray(x, np.float32)
    ceil = 10.0 ** (ceiling_dbtp / 20.0)
    tp_in = true_peak_db(x, oversample)
    info = {"tp_in_dbtp": tp_in, "tp_out_dbtp": tp_in, "gr_max_db": 0.0}
    if not math.isfinite(tp_in) or tp_in <= ceiling_dbtp:
        return x, info
    n = x.shape[-1]
    m = n * oversample
    env_os = np.abs(resample_poly(np.atleast_2d(x), oversample, 1, axis=-1)).max(axis=0)
    env = np.pad(env_os[:m], (0, max(0, m - env_os.shape[0]))).reshape(n, oversample).max(axis=1)
    env = np.maximum(env, np.abs(x).max(axis=0))
    need = np.minimum(1.0, ceil / np.maximum(env, 1e-12))
    w = max(1, int(round(lookahead_s * sr)))
    g = uniform_filter1d(minimum_filter1d(need, size=2 * w + 1, mode="nearest"), size=w, mode="nearest")
    y = (x * g[None].astype(np.float32)).astype(np.float32)
    tp = true_peak_db(y, oversample)
    if tp > ceiling_dbtp:                                   # residual overshoot: static trim
        y = (y * 10.0 ** ((ceiling_dbtp - tp - 0.05) / 20.0)).astype(np.float32)
        tp = true_peak_db(y, oversample)
    info.update(tp_out_dbtp=tp, gr_max_db=float(-20.0 * np.log10(max(float(g.min()), 1e-12))))
    return y, info


def match_loudness(bridge: np.ndarray, contexts: Sequence[np.ndarray], sr: int, ceiling_dbtp: float = CEILING_DBTP,
                   max_gain_db: float = MAX_GAIN_DB) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Gain ``bridge`` (C, n) to the integrated loudness of the context excerpts, then limit to ``ceiling_dbtp``.

    Target (LUFS) = mean of the finite BS.1770 integrated loudness of each excerpt in ``contexts`` (the same
    definition as ``audio_metrics.lufs_dip``'s context). Gain = target - LUFS(bridge), clipped to +-``max_gain_db``.
    No gain (limiter only) if the bridge or every context is unmeasurable (silent, < 0.5 s or non-finite).
    Returns (y float32, {"target_lufs", "bridge_lufs_in", "gain_db", "bridge_lufs_out", limiter info}).
    """
    from omnimix.audio_metrics import lufs
    x = np.asarray(bridge, np.float32)
    ctx_l = [lufs(c, sr) for c in contexts if c is not None and np.asarray(c).shape[-1] > 0]
    ctx_l = [v for v in ctx_l if math.isfinite(v)]
    l_in = lufs(x, sr) if np.isfinite(x).all() else float("nan")
    info: Dict[str, Any] = {"target_lufs": float(np.mean(ctx_l)) if ctx_l else None,
                            "bridge_lufs_in": l_in if math.isfinite(l_in) else None, "gain_db": 0.0}
    if ctx_l and math.isfinite(l_in) and l_in > -69.0:
        gain = float(np.clip(info["target_lufs"] - l_in, -max_gain_db, max_gain_db))
        info["gain_db"] = gain
        x = (x * 10.0 ** (gain / 20.0)).astype(np.float32)
    if np.isfinite(x).all():
        x, lim = limit_true_peak(x, sr, ceiling_dbtp)
        info.update(lim)
        l_out = lufs(x, sr)
        info["bridge_lufs_out"] = l_out if math.isfinite(l_out) else None
    return x, info


def tempo_at(u: float, bpm_a: float, bpm_b: float, ramp: str = "cosine") -> float:
    """Tempo (BPM) at relative position ``u`` in [0, 1] of the bridge (cosine or linear ramp)."""
    u = min(1.0, max(0.0, u))
    w = (1.0 - math.cos(math.pi * u)) / 2.0 if ramp == "cosine" else u
    return bpm_a + (bpm_b - bpm_a) * w


def bridge_duration_s(n_bars: int, bpm_a: float, bpm_b: float, ramp: str = "cosine",
                      beats_per_bar: int = 4) -> float:
    """Exact bridge duration (s): sum of the beat periods of ``n_bars`` bars along the tempo path
    (tempo of beat k taken at its centre, u = (k + 0.5) / n_beats)."""
    n = int(n_bars) * beats_per_bar
    return float(sum(60.0 / tempo_at((k + 0.5) / n, bpm_a, bpm_b, ramp) for k in range(n)))


@dataclass
class BridgeRequest:
    """One bridge request. ``tail_a``/``head_b``: (2, n) float32 at ``sr`` Hz."""
    tail_a: np.ndarray
    head_b: np.ndarray
    sr: int
    n_bars: int
    bpm_a: float
    bpm_b: float
    key_a: str = ""
    key_b: str = ""
    genre: str = "electronic"
    ramp: str = "cosine"
    seed: int = 1234
    steps: int = 8
    match_loudness: bool = field(default_factory=lambda: os.environ.get("OMX_BRIDGE_LOUDNESS_MATCH", "1") != "0")


def _stereo(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x])
    if x.shape[0] != 2 and x.shape[-1] == 2:
        x = x.T
    return np.ascontiguousarray(x[:2])


class AudioBridgeGenerator:
    """Loads ACE-Step once (optionally with a LoRA checkpoint dir) and generates bridges."""

    def __init__(self, lora_ckpt: Optional[str | Path] = None, max_gib: float = 30.0,
                 tracker_device: str = "cuda") -> None:
        from omnimix.ace_lora import load_handler, load_lora
        self.handler, self.info = load_handler(max_gib)
        self.lora_ckpt: Optional[str] = None
        self.lora_error: Optional[str] = None
        if lora_ckpt:
            try:
                load_lora(self.handler.model.decoder, Path(lora_ckpt))
                self.lora_ckpt = str(lora_ckpt)
            except Exception as e:  # noqa: BLE001 - fall back to the base model
                self.lora_error = f"{type(e).__name__}: {e}"[:300]
        self._tracker_device = tracker_device
        self._tracker: Any = None

    def _set_lora(self, enabled: bool) -> None:
        for m in self.handler.model.decoder.modules():
            if hasattr(m, "enable_adapters") and hasattr(m, "lora_A"):
                m.enable_adapters(enabled)

    @property
    def tracker(self) -> Any:
        if self._tracker is None:
            from omnimix.audio_metrics import BeatTracker
            self._tracker = BeatTracker(device=self._tracker_device)
        return self._tracker

    def generate(self, req: BridgeRequest, use_lora: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Return (bridge (2, n) float32 at ``req.sr``, JSON row). n = round(duration * sr)."""
        import soundfile as sf
        import torch
        import torchaudio.functional as AF
        from omnimix.ace_lora import repaint
        from omnimix.audio_metrics import bpm_drift, nan_flag
        from omnimix.captions import audio_bridge_caption, audio_bridge_metas

        sr = int(req.sr)
        a, b = _stereo(req.tail_a), _stereo(req.head_b)
        dur = bridge_duration_s(req.n_bars, req.bpm_a, req.bpm_b, req.ramp)
        n_br = int(round(dur * sr))
        src = np.concatenate([a, np.zeros((2, n_br), np.float32), b], axis=1)
        s0, s1 = a.shape[1] / sr, (a.shape[1] + n_br) / sr
        caption = audio_bridge_caption(req.bpm_a, req.key_a, req.bpm_b, req.key_b, req.genre)
        metas = audio_bridge_metas(req.bpm_a, req.key_a)
        lora_on = bool(use_lora and self.lora_ckpt)
        tmp_dir = PROJ / "tmp" / "audio_bridge"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        row: Dict[str, Any] = {"bridge_s": dur, "n_samples": n_br, "sr": sr, "n_bars": req.n_bars,
                               "bpm_a": req.bpm_a, "bpm_b": req.bpm_b, "key_a": req.key_a, "key_b": req.key_b,
                               "caption": caption, "seed": req.seed, "steps": req.steps, "s0": s0, "s1": s1,
                               "lora": self.lora_ckpt if lora_on else None, "lora_error": self.lora_error,
                               "fallback_to_base": False}
        with tempfile.NamedTemporaryFile(suffix=".wav", dir=tmp_dir, delete=False) as f:
            src_path = f.name
        try:
            sf.write(src_path, src.T, sr, subtype="FLOAT")
            t0 = time.perf_counter()
            attempts = [True, False] if lora_on else [False]
            y48 = None
            for att in attempts:
                self._set_lora(att)
                y48, info = repaint(self.handler, src_path, s0, s1, caption, int(metas["bpm"]),
                                    metas["keyscale"], seed=req.seed, steps=req.steps)
                if y48 is not None and not nan_flag(y48):
                    row["fallback_to_base"] = lora_on and not att
                    row["lora"] = self.lora_ckpt if att else None
                    break
                log.warning("audio bridge: non-finite ACE-Step output with %s -> %s", "LoRA" if att else "base",
                            "base model" if att else "DSP mix (caller)")
                y48 = None
            self._set_lora(True)
            row["seconds"] = time.perf_counter() - t0
        finally:
            os.unlink(src_path)
        if y48 is None:
            row.update(nan=True, bpm_measured=None)
            return np.zeros((2, n_br), np.float32), row
        y = AF.resample(torch.from_numpy(np.ascontiguousarray(y48)), 48_000, sr).numpy().astype(np.float32)
        if y.shape[0] == 1:
            y = np.repeat(y, 2, 0)
        n_tot = src.shape[1]
        y = np.pad(y, ((0, 0), (0, max(0, n_tot - y.shape[1]))))[:, :n_tot]
        i0 = a.shape[1]
        bridge = np.ascontiguousarray(y[:, i0:i0 + n_br])
        row["nan"] = bool(nan_flag(bridge))
        row["loudness_match"] = None
        if req.match_loudness and not row["nan"]:          # T13: gain to the context LUFS, -1 dBTP limiter
            n_ctx = int(round(CTX_S * sr))
            bridge, row["loudness_match"] = match_loudness(bridge, [a[:, -n_ctx:], b[:, :n_ctx]], sr)
            y[:, i0:i0 + n_br] = bridge
            row["nan"] = bool(nan_flag(bridge))
        if row["nan"]:
            log.warning("audio bridge: non-finite bridge after resampling/matching -> DSP mix (caller)")
        try:
            beats, _ = self.tracker(y, sr)
            row.update(bpm_drift(beats, s0, s1, req.bpm_a, req.bpm_b, ramp=req.ramp))
        except Exception as e:  # noqa: BLE001 - measurement failure must not lose the bridge
            row.update(bpm_measured=None, bpm_error=f"{type(e).__name__}: {e}"[:200])
        row["full_context"] = y  # (2, n_tot) for callers that want the context too; dropped by to_json_row
        return bridge, row


def to_json_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """JSON-serialisable copy of a generator row (drops arrays)."""
    out: Dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, np.ndarray):
            continue
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        if isinstance(v, float) and not math.isfinite(v):
            v = None
        out[k] = v
    return out
