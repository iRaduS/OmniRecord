"""Audio evaluation metrics for generated DJ-mix bridges (CPU-friendly).

All functions accept audio either as mono ``(N,)`` or channel-first ``(C, N)`` float arrays
(sample values in [-1, 1], sample rate ``sr`` in Hz). Where a metric needs mono, channels are
downmixed by the mean over the channel axis. Times are in seconds, loudness in LUFS / LU,
tempo in BPM.

Contents
--------
- :func:`mrstft` -- multi-resolution STFT distance (auraloss convention, dimensionless).
- :func:`lufs` -- integrated loudness (ITU-R BS.1770 via pyloudnorm), LUFS.
- :func:`lufs_dip` -- loudness of a bridge segment relative to its context, LU.
- :func:`bpm_drift` -- deviation of measured beat tempo from a target tempo ramp, BPM.
- :func:`seam_downbeat_hits` -- downbeat alignment of generated vs reference audio at seams.
- :class:`BeatTracker` -- thin wrapper around ``beat_this`` (imported lazily).
- :func:`nan_flag` -- True if any sample is non-finite.
"""
from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

__all__ = [
    "mrstft",
    "lufs",
    "lufs_dip",
    "bpm_drift",
    "seam_downbeat_hits",
    "BeatTracker",
    "nan_flag",
    "LUFS_FLOOR",
    "MIN_LUFS_DURATION_S",
]

#: Lower clamp for integrated loudness (LUFS); silence / -inf maps to this value.
LUFS_FLOOR: float = -70.0
#: Segments shorter than this (seconds) get ``lufs == nan``.
MIN_LUFS_DURATION_S: float = 0.5

_REPO_ROOT: Path = Path(__file__).resolve().parents[2]
_DEFAULT_BEAT_THIS_CKPT: Path = _REPO_ROOT / "models" / "teamup-tech__Beat-This-weights" / "final0.ckpt"


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _as_float32(x: Any) -> np.ndarray:
    """Convert an array-like / CPU tensor to a float32 numpy array (no copy if possible)."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _to_mono(x: Any) -> np.ndarray:
    """Downmix ``(N,)`` or channel-first ``(C, N)`` audio to mono float32 ``(N,)``.

    Raises:
        ValueError: if ``x`` is not 1-D or 2-D.
    """
    a = _as_float32(x)
    if a.ndim == 1:
        return a
    if a.ndim == 2:
        return a.mean(axis=0, dtype=np.float32)
    raise ValueError(f"expected audio of shape (N,) or (C, N), got {a.shape}")


def _check_sr(sr: int | float) -> None:
    """Validate a sample rate in Hz."""
    if not (isinstance(sr, (int, float, np.integer, np.floating)) and sr > 0):
        raise ValueError(f"sample rate must be a positive number (Hz), got {sr!r}")


# --------------------------------------------------------------------------------------
# 1. multi-resolution STFT distance
# --------------------------------------------------------------------------------------
def _stft_mag(x: torch.Tensor, n_fft: int, hop: int, win: int) -> torch.Tensor:
    """Magnitude STFT of a mono float32 CPU tensor ``(N,)`` -> ``(n_fft//2+1, frames)``."""
    window = torch.hann_window(win, dtype=torch.float32)
    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop,
        win_length=win,
        window=window,
        center=True,
        return_complex=True,
    )
    return spec.abs()


def mrstft(
    pred: Any,
    ref: Any,
    sr: int,
    fft_sizes: Sequence[int] = (512, 1024, 2048),
    hops: Sequence[int] = (128, 256, 512),
    wins: Sequence[int] = (512, 1024, 2048),
    eps: float = 1e-7,
) -> float:
    """Multi-resolution STFT distance between ``pred`` and ``ref`` (auraloss convention).

    Per resolution: spectral convergence ``|| |R| - |P| ||_F / || |R| ||_F`` plus the mean
    absolute log-magnitude difference ``mean |log(|P| + eps) - log(|R| + eps)|``. The result is
    the mean over resolutions (dimensionless; 0 for identical signals).

    Both signals are downmixed to mono and trimmed to the shorter length. Signals shorter than
    the largest FFT size are zero-padded to it. Computation is float32 on CPU.

    Args:
        pred: Predicted audio, ``(N,)`` or ``(C, N)``.
        ref: Reference audio, ``(M,)`` or ``(C, M)``.
        sr: Sample rate in Hz (validated; the metric itself is sample-rate agnostic).
        fft_sizes: FFT sizes in samples.
        hops: Hop sizes in samples (same length as ``fft_sizes``).
        wins: Hann window lengths in samples (same length as ``fft_sizes``).
        eps: Magnitude floor inside the log.

    Returns:
        Mean over resolutions of (spectral convergence + log-magnitude L1).

    Raises:
        ValueError: on mismatched resolution lists, empty inputs, or bad shapes.
    """
    _check_sr(sr)
    if not (len(fft_sizes) == len(hops) == len(wins)) or len(fft_sizes) == 0:
        raise ValueError("fft_sizes, hops and wins must be non-empty and of equal length")
    p = _to_mono(pred)
    r = _to_mono(ref)
    n = min(p.shape[0], r.shape[0])
    if n == 0:
        raise ValueError("mrstft: empty input signal")
    p, r = p[:n], r[:n]
    n_min = max(fft_sizes)
    if n < n_min:
        p = np.pad(p, (0, n_min - n))
        r = np.pad(r, (0, n_min - n))
    pt = torch.from_numpy(np.ascontiguousarray(p))
    rt = torch.from_numpy(np.ascontiguousarray(r))

    losses: list[float] = []
    with torch.no_grad():
        for n_fft, hop, win in zip(fft_sizes, hops, wins):
            if win > n_fft:
                raise ValueError(f"window length {win} > n_fft {n_fft}")
            pm = _stft_mag(pt, int(n_fft), int(hop), int(win))
            rm = _stft_mag(rt, int(n_fft), int(hop), int(win))
            ref_norm = torch.linalg.norm(rm)
            sc = torch.linalg.norm(rm - pm) / torch.clamp(ref_norm, min=eps)
            log_mag = torch.mean(torch.abs(torch.log(pm + eps) - torch.log(rm + eps)))
            losses.append(float(sc + log_mag))
    return float(np.mean(losses))


# --------------------------------------------------------------------------------------
# 2./3. loudness
# --------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=8)
def _meter(sr: int) -> Any:
    """Cached BS.1770 loudness meter for sample rate ``sr`` (Hz)."""
    import pyloudnorm  # lightweight, but keep import local to the loudness code path

    return pyloudnorm.Meter(int(sr))


def lufs(x: Any, sr: int) -> float:
    """Integrated loudness of ``x`` in LUFS (ITU-R BS.1770-4 via pyloudnorm).

    Args:
        x: Audio ``(N,)`` or channel-first ``(C, N)``; passed to pyloudnorm as ``(N, C)``.
            More than 5 channels are downmixed to mono (BS.1770 weights cover <= 5).
        sr: Sample rate in Hz.

    Returns:
        Loudness in LUFS, clamped below at :data:`LUFS_FLOOR` (-70; silence / -inf maps
        there). ``nan`` if the segment is shorter than 0.5 s or contains non-finite samples.
    """
    _check_sr(sr)
    a = _as_float32(x)
    if a.ndim == 2:
        a = a.T if a.shape[0] <= 5 else a.mean(axis=0, dtype=np.float32)
    elif a.ndim != 1:
        raise ValueError(f"expected audio of shape (N,) or (C, N), got {a.shape}")
    if a.shape[0] < MIN_LUFS_DURATION_S * sr:
        return float("nan")
    if not np.all(np.isfinite(a)):
        return float("nan")
    val = float(_meter(int(sr)).integrated_loudness(np.ascontiguousarray(a, dtype=np.float64)))
    if math.isnan(val):
        return float("nan")
    return max(val, LUFS_FLOOR)


def _slice_time(y: np.ndarray, sr: int, t0: float, t1: float) -> np.ndarray:
    """Slice the last axis of ``y`` between times ``t0`` and ``t1`` (s), clipped to the signal."""
    n = y.shape[-1]
    i0 = int(np.clip(round(t0 * sr), 0, n))
    i1 = int(np.clip(round(t1 * sr), 0, n))
    return y[..., i0:max(i0, i1)]


def lufs_dip(y: Any, sr: int, s0: float, s1: float, ctx_s: float = 4.0) -> dict[str, float]:
    """Loudness dip of the bridge ``[s0, s1)`` relative to its surrounding context.

    Context is ``[s0 - ctx_s, s0)`` and ``[s1, s1 + ctx_s)``, clipped to the signal.

    Args:
        y: Audio ``(N,)`` or ``(C, N)``.
        sr: Sample rate in Hz.
        s0: Bridge start (s).
        s1: Bridge end (s), must be > ``s0``.
        ctx_s: Context length on each side (s).

    Returns:
        ``{"lufs_bridge": LUFS, "lufs_ctx": LUFS (mean of the finite context values, nan if
        none), "lufs_dip": lufs_ctx - lufs_bridge (LU; positive = bridge quieter)}``.
    """
    _check_sr(sr)
    if not s1 > s0:
        raise ValueError(f"lufs_dip: need s1 > s0, got s0={s0}, s1={s1}")
    if ctx_s < 0:
        raise ValueError(f"lufs_dip: ctx_s must be >= 0, got {ctx_s}")
    a = _as_float32(y)
    bridge = lufs(_slice_time(a, sr, s0, s1), sr)
    ctx_vals = [
        lufs(_slice_time(a, sr, s0 - ctx_s, s0), sr),
        lufs(_slice_time(a, sr, s1, s1 + ctx_s), sr),
    ]
    finite = [v for v in ctx_vals if math.isfinite(v)]
    ctx = float(np.mean(finite)) if finite else float("nan")
    return {"lufs_bridge": bridge, "lufs_ctx": ctx, "lufs_dip": ctx - bridge}


# --------------------------------------------------------------------------------------
# 4. tempo drift against a ramp
# --------------------------------------------------------------------------------------
def _ramp_weight(u: np.ndarray, ramp: str) -> np.ndarray:
    """Ramp shape ``w(u)`` for ``u`` in [0, 1]: cosine ``(1 - cos(pi u)) / 2`` or linear ``u``."""
    if ramp == "cosine":
        return 0.5 * (1.0 - np.cos(np.pi * u))
    if ramp == "linear":
        return u
    raise ValueError(f"unknown ramp {ramp!r}; expected 'cosine' or 'linear'")


def bpm_drift(
    beats: Any,
    s0: float,
    s1: float,
    bpm_start: float,
    bpm_end: float,
    ramp: str = "cosine",
) -> dict[str, float | int]:
    """Median deviation (BPM) of measured beat tempo from a target tempo ramp over ``[s0, s1]``.

    Uses inter-beat intervals (IBIs) whose both beats lie in ``[s0, s1]``. Measured BPM is
    ``60 / IBI`` at the interval midpoint ``t``; the target is
    ``bpm_start + (bpm_end - bpm_start) * w(u)`` with ``u = clip((t - s0) / (s1 - s0), 0, 1)``.
    Each measured BPM is octave-folded by the factor in {0.5, 1, 2} closest to its target.

    Args:
        beats: Beat times (s), any order.
        s0: Window start (s).
        s1: Window end (s), must be > ``s0``.
        bpm_start: Target tempo at ``s0`` (BPM).
        bpm_end: Target tempo at ``s1`` (BPM).
        ramp: ``"cosine"`` or ``"linear"``.

    Returns:
        ``{"bpm_drift": median |folded - target| (BPM), "bpm_measured": median folded BPM,
        "n_ibi": number of IBIs used}``; both floats are nan if fewer than 2 IBIs.
    """
    if not s1 > s0:
        raise ValueError(f"bpm_drift: need s1 > s0, got s0={s0}, s1={s1}")
    b = np.sort(np.asarray(beats, dtype=np.float64).ravel())
    b = b[np.isfinite(b)]
    b = b[(b >= s0) & (b <= s1)]
    ibi = np.diff(b)
    keep = ibi > 0
    ibi = ibi[keep]
    mid = (b[:-1] + 0.5 * np.diff(b))[keep] if b.size > 1 else np.empty(0)
    n_ibi = int(ibi.size)
    if n_ibi < 2:
        return {"bpm_drift": float("nan"), "bpm_measured": float("nan"), "n_ibi": n_ibi}
    measured = 60.0 / ibi
    u = np.clip((mid - s0) / (s1 - s0), 0.0, 1.0)
    target = bpm_start + (bpm_end - bpm_start) * _ramp_weight(u, ramp)
    cands = measured[:, None] * np.array([0.5, 1.0, 2.0])[None, :]
    best = np.argmin(np.abs(cands - target[:, None]), axis=1)
    folded = cands[np.arange(n_ibi), best]
    return {
        "bpm_drift": float(np.median(np.abs(folded - target))),
        "bpm_measured": float(np.median(folded)),
        "n_ibi": n_ibi,
    }


# --------------------------------------------------------------------------------------
# 5. downbeat alignment at the seams
# --------------------------------------------------------------------------------------
def _hit_fraction(gen: np.ndarray, ref_near: np.ndarray, tol: float) -> float:
    """Fraction of ``ref_near`` downbeats with a ``gen`` downbeat within ``±tol`` s (nan if none)."""
    if ref_near.size == 0:
        return float("nan")
    if gen.size == 0:
        return 0.0
    dist = np.min(np.abs(ref_near[:, None] - gen[None, :]), axis=1)
    return float(np.mean(dist <= tol + 1e-9))


def seam_downbeat_hits(
    gen_db: Any,
    ref_db: Any,
    s0: float,
    s1: float,
    bar_a: float,
    bar_b: float,
    tol: float = 0.07,
) -> dict[str, float | int]:
    """Downbeat hit rate of generated audio against ground truth near seams A (``s0``) and B (``s1``).

    Reference downbeats near seam A are those in ``[s0 - bar_a - tol, s0 + bar_a + tol]``; near
    seam B those in ``[s1 - bar_b - tol, s1 + bar_b + tol]``. A reference downbeat is hit if a
    generated downbeat lies within ``±tol`` s of it.

    Args:
        gen_db: Downbeat times (s) of the generated audio.
        ref_db: Downbeat times (s) of the ground-truth audio.
        s0: Seam A time (s).
        s1: Seam B time (s).
        bar_a: Bar duration at seam A (s).
        bar_b: Bar duration at seam B (s).
        tol: Hit tolerance (s).

    Returns:
        ``{"seam_a_hit", "seam_b_hit"}`` fractions in [0, 1] (nan if no reference downbeats near
        that seam), ``"seam_hit"`` = mean of the finite ones (nan if none), and integer
        ``"n_ref_a"``, ``"n_ref_b"``.
    """
    if tol < 0 or bar_a < 0 or bar_b < 0:
        raise ValueError("tol, bar_a and bar_b must be >= 0")
    gen = np.asarray(gen_db, dtype=np.float64).ravel()
    gen = gen[np.isfinite(gen)]
    ref = np.asarray(ref_db, dtype=np.float64).ravel()
    ref = ref[np.isfinite(ref)]
    near_a = ref[(ref >= s0 - bar_a - tol) & (ref <= s0 + bar_a + tol)]
    near_b = ref[(ref >= s1 - bar_b - tol) & (ref <= s1 + bar_b + tol)]
    hit_a = _hit_fraction(gen, near_a, tol)
    hit_b = _hit_fraction(gen, near_b, tol)
    finite = [h for h in (hit_a, hit_b) if math.isfinite(h)]
    return {
        "seam_a_hit": hit_a,
        "seam_b_hit": hit_b,
        "seam_hit": float(np.mean(finite)) if finite else float("nan"),
        "n_ref_a": int(near_a.size),
        "n_ref_b": int(near_b.size),
    }


# --------------------------------------------------------------------------------------
# 6. beat tracking
# --------------------------------------------------------------------------------------
class BeatTracker:
    """Beat / downbeat tracker wrapping ``beat_this.inference.Audio2Beats`` (no DBN).

    ``beat_this`` is imported lazily in ``__init__`` so this module imports without it. The
    checkpoint is loaded from a local path (no download).
    """

    def __init__(
        self,
        checkpoint_path: str = str(_DEFAULT_BEAT_THIS_CKPT),
        device: str = "cuda",
        float16: bool = False,
    ) -> None:
        """Load the Beat This! model.

        Args:
            checkpoint_path: Local path to a Beat This! ``.ckpt`` file.
            device: Torch device string, e.g. ``"cuda"``, ``"cuda:0"`` or ``"cpu"``.
            float16: Run the model in fp16 (V100-friendly; never bf16).

        Raises:
            FileNotFoundError: if the checkpoint does not exist.
            RuntimeError: if a CUDA device is requested but CUDA is unavailable.
            ImportError: if ``beat_this`` is not installed.
        """
        ckpt = Path(checkpoint_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"Beat This! checkpoint not found: {ckpt}")
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"BeatTracker: device={device!r} requested but CUDA is not available "
                "(pass device='cpu')"
            )
        from beat_this.inference import Audio2Beats  # lazy: heavy optional dependency

        self.checkpoint_path: str = str(ckpt)
        self.device: str = str(device)
        self.float16: bool = bool(float16)
        self._model = Audio2Beats(
            checkpoint_path=self.checkpoint_path, device=self.device, float16=self.float16, dbn=False
        )

    def __call__(self, y: Any, sr: int) -> tuple[np.ndarray, np.ndarray]:
        """Track beats and downbeats.

        Args:
            y: Audio ``(N,)`` or channel-first ``(C, N)``; downmixed to mono float32.
            sr: Sample rate in Hz (beat_this resamples internally to 22.05 kHz).

        Returns:
            ``(beats, downbeats)``: 1-D float64 arrays of times in seconds.

        Raises:
            ValueError: if the audio contains non-finite samples or has a bad shape.
        """
        _check_sr(sr)
        mono = _to_mono(y)
        if nan_flag(mono):
            raise ValueError("BeatTracker: audio contains NaN/Inf samples")
        with torch.inference_mode():
            beats, downbeats = self._model(np.ascontiguousarray(mono), int(sr))
        return (
            np.asarray(beats, dtype=np.float64).ravel(),
            np.asarray(downbeats, dtype=np.float64).ravel(),
        )


# --------------------------------------------------------------------------------------
# 7. sanity flag
# --------------------------------------------------------------------------------------
def nan_flag(y: Any) -> bool:
    """Return True if any sample of ``y`` is NaN or +/-Inf."""
    a = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
    return bool(not np.all(np.isfinite(a)))
