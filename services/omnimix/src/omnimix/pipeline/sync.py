"""Clip-to-master audio synchronisation for the aftermovie pipeline.

Event clips (phone / drone footage) carry a camera audio track recorded in a venue where one of
the clean studio masters was playing over the PA. For every clip this module finds which master
it was recorded from, the time offset into that master, a clock-drift estimate and a confidence
score. Confident clips are *anchored* (their picture can be placed on the master timeline); the
rest (unrelated audio, crowd noise only, silence, ambiguous loops) are *free* B-roll.

Method (all CPU, numpy / scipy / librosa only):

1. Features (:func:`sync_features`), computed identically for clips and masters and restricted to
   the phone-microphone band (150 Hz - 7 kHz) so that a band-limited capture and the full-band
   master see the same spectrum:

   * onset-strength envelope (log-mel spectral flux, 64 mel bands, hop 128 samples at 22.05 kHz
     = 5.8 ms), detrended, robustly clipped (crowd claps), z-scored;
   * 12-dim chroma at a 4x coarser hop (23.2 ms), z-scored per pitch class.

2. Coarse search (:func:`estimate_offset`): FFT cross-correlation giving, for every lag, the
   Pearson correlation over the overlapping frames (partial overlap allowed down to 50 % of the
   clip), scaled by ``sqrt(n_overlap / n_full)`` so that partial-overlap lags are not favoured by
   their larger noise. The chroma correlation (mean over the 12 pitch classes) is interpolated
   onto the onset lag grid and the two are combined::

       score(lag) = W_ONSET * r_onset(lag) + W_CHROMA * r_chroma(lag)

3. Confidence. EDM is periodic, so the correlation has peaks at every beat / bar multiple and the
   height of the best peak alone says little. The confidence is a *peak-to-sidelobe margin*::

       confidence = max(0, (p1 - p2) / sigma)

   where ``p1`` is the best combined score, ``p2`` the best score at least ``EXCLUDE_S`` = 0.25 s
   away from it (the strongest competing alignment, typically one beat / bar off) and ``sigma`` is
   the robust standard deviation (1.4826 * MAD) of the score over all searched lags. It is
   dimensionless (units of score noise); 0 means "no unique alignment".

4. Fine search: the lag is refined on the onset correlation alone within +-50 ms of the coarse
   peak with parabolic interpolation (sub-frame, ~1 ms resolution).

5. Drift: for clips >= 8 s the two halves are aligned separately near the global lag; the
   difference of their offsets divided by the distance of their centres gives the drift in ppm.

:func:`sync_clips` computes master features once, scores every clip against every master and
keeps the master with the highest confidence; ``anchored = confidence >= threshold``. The default
threshold :data:`DEFAULT_THRESHOLD` was calibrated with :func:`simulate_phone_capture` (R8
recipe: crowd noise at 3 dB SNR, 1 s RT60 PA reverb, AGC, hard clipping) on synthetic EDM masters
and a real track against negatives (crowd noise only, a same-tempo track that is not among the
candidates, silence); see ``tests/test_pipeline_sync.py``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

__all__ = [
    "DEFAULT_SR",
    "DEFAULT_HOP",
    "DEFAULT_THRESHOLD",
    "SyncResult",
    "sync_features",
    "estimate_offset",
    "sync_clips",
    "simulate_phone_capture",
]

DEFAULT_SR: int = 22050
"""Analysis sample rate in Hz (clips and masters must be mono float32 at this rate)."""
DEFAULT_HOP: int = 128
"""Onset-envelope hop in samples (5.8 ms at 22.05 kHz)."""
CHROMA_HOP_FACTOR: int = 4
"""Chroma hop = CHROMA_HOP_FACTOR * onset hop (23.2 ms at 22.05 kHz)."""
BAND_HZ: Tuple[float, float] = (150.0, 7000.0)
"""Analysis band in Hz, matching a phone microphone (HPF ~200 Hz, LPF ~7 kHz)."""
N_MELS: int = 64
N_ONSET_BANDS: int = 8
"""Number of mel sub-bands with their own onset envelope (correlated separately, then averaged)."""
W_ONSET: float = 0.6
"""Weight of the onset correlation in the combined score."""
W_CHROMA: float = 0.4
"""Weight of the chroma correlation in the combined score."""
EXCLUDE_S: float = 0.25
"""Half-width in s of the region around the best peak excluded when looking for the second peak."""
FINE_S: float = 0.05
"""Half-width in s of the fine (onset-only) refinement window."""
MIN_OVERLAP_FRAC: float = 0.5
"""Minimum overlap between clip and master, as a fraction of min(clip, master) length."""
MIN_CLIP_S: float = 2.0
"""Clips shorter than this (s) are not synchronised (track None)."""
MIN_DRIFT_CLIP_S: float = 8.0
"""Drift is only estimated for clips at least this long (s)."""
SILENCE_RMS: float = 1e-4
"""RMS below which audio counts as silent (-80 dBFS)."""
DEFAULT_THRESHOLD: float = 2.0
"""Calibrated confidence threshold for ``anchored``.

Calibration (R8 simulations, 12-20 s clips): 30 negatives (crowd noise only, a same-tempo track not
among the candidates at 0/3/10 dB SNR, real-track captures against synthetic candidates) reached at
most 1.02; 17/18 synthetic-master captures at 0/3/6 dB SNR scored 2.52-3.84 (one 0 dB capture 0.94).
Captures of a strongly 2-bar-looped real techno track mostly score < 1.1 (the runner-up alignment
2 bars away is almost identical) and therefore stay free unless the arrangement disambiguates.
"""
_EPS = 1e-12


@dataclass
class SyncResult:
    """Synchronisation result of one clip.

    Attributes:
        clip: clip id.
        track: id of the best master, or None if the clip has no usable audio.
        offset_s: master time in s that corresponds to clip time 0 (negative if the clip starts
            before the master).
        drift_ppm: clip-vs-master clock drift in ppm, from first-half vs second-half offsets
            (positive: the clip covers more master time than its own duration); 0 if clip < 8 s.
        confidence: peak-to-sidelobe margin ``(p1 - p2) / robust_std`` of the combined score
            (dimensionless, >= 0; larger = more confident).
        anchored: ``confidence >= threshold``.
        corr_onset: Pearson correlation of the onset envelopes at the chosen lag (-1..1).
        corr_chroma: mean per-pitch-class Pearson correlation of the chroma at the chosen lag.
        second_track: id of the runner-up master (None if fewer than two usable masters).
        second_confidence: confidence of the runner-up master.
    """

    clip: str
    track: Optional[str]
    offset_s: float
    drift_ppm: float
    confidence: float
    anchored: bool
    corr_onset: float
    corr_chroma: float
    second_track: Optional[str]
    second_confidence: float

    def to_json(self) -> dict:
        """Return a JSON-serialisable dict (plain Python floats / bools / None)."""
        d = asdict(self)
        for k in ("offset_s", "drift_ppm", "confidence", "corr_onset", "corr_chroma", "second_confidence"):
            d[k] = float(d[k])
        d["anchored"] = bool(d["anchored"])
        return d


# ----------------------------------------------------------------------------------------------
# Input checks
# ----------------------------------------------------------------------------------------------
def _as_mono(y: np.ndarray, name: str = "audio") -> np.ndarray:
    """Return ``y`` as a finite 1-D float32 array; (C, T) / (T, C) inputs are downmixed."""
    y = np.asarray(y)
    if y.ndim == 2:
        y = y.mean(axis=0 if y.shape[0] <= y.shape[1] else 1)
    if y.ndim != 1:
        raise ValueError(f"{name}: expected mono audio of shape (T,), got shape {y.shape}")
    y = y.astype(np.float32, copy=False)
    if y.size and not np.all(np.isfinite(y)):
        raise ValueError(f"{name}: contains NaN/Inf samples")
    return y


def _is_silent(y: np.ndarray, sr: int) -> bool:
    """True if ``y`` is shorter than MIN_CLIP_S or its RMS is below SILENCE_RMS."""
    if y.size < int(MIN_CLIP_S * sr):
        return True
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) < SILENCE_RMS


# ----------------------------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------------------------
def _zscore(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Zero-mean / unit-variance along ``axis`` (constant rows become zeros), float64."""
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(axis=axis, keepdims=True)
    sd = x.std(axis=axis, keepdims=True)
    return np.where(sd > 1e-9, (x - mu) / np.maximum(sd, 1e-9), 0.0)


def _robust_clip(x: np.ndarray, k: float = 6.0) -> np.ndarray:
    """Clip values above median + k * 1.4826 * MAD (tames isolated crowd claps)."""
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med)) + 1e-9
    return np.minimum(x, med + k * mad)


def sync_features(y: np.ndarray, sr: int = DEFAULT_SR, hop: int = DEFAULT_HOP) -> Dict[str, np.ndarray]:
    """Compute the synchronisation features of a mono signal.

    Args:
        y: mono audio (T,), float, at ``sr``.
        sr: sample rate in Hz.
        hop: onset hop in samples (default 128 = 5.8 ms at 22.05 kHz); chroma uses 4 * hop.

    Returns:
        dict with
            ``onset``: (N,) float64 z-scored onset-strength envelope (frame k at k * hop / sr s),
            ``chroma``: (12, M) float64 chroma, z-scored per pitch class (hop 4 * hop),
            ``onset_rate`` / ``chroma_rate``: 0-d arrays, frame rates in Hz,
            ``rms``: 0-d array, signal RMS (linear full scale),
            ``duration_s``: 0-d array, signal length in s.
        Empty / very short input yields empty feature arrays.
    """
    y = _as_mono(y)
    chroma_hop = hop * CHROMA_HOP_FACTOR
    out: Dict[str, np.ndarray] = {
        "onset_rate": np.asarray(sr / hop, dtype=np.float64),
        "chroma_rate": np.asarray(sr / chroma_hop, dtype=np.float64),
        "rms": np.asarray(float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) if y.size else 0.0),
        "duration_s": np.asarray(y.size / float(sr)),
    }
    n_fft_on = 8 * hop
    if y.size < n_fft_on:
        out["onset"] = np.zeros(0)
        out["onset_bands"] = np.zeros((N_ONSET_BANDS, 0))
        out["chroma"] = np.zeros((12, 0))
        return out
    fmax = min(BAND_HZ[1], 0.5 * sr)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft_on, hop_length=hop, n_mels=N_MELS,
                                         fmin=BAND_HZ[0], fmax=fmax, power=2.0)
    log_mel = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
    edges = np.linspace(0, N_MELS, N_ONSET_BANDS + 1).astype(int)
    bands = librosa.onset.onset_strength_multi(S=log_mel, sr=sr, hop_length=hop, detrend=True,
                                               channels=list(edges)).astype(np.float64)
    bands = np.stack([_zscore(_robust_clip(b)) for b in bands])
    out["onset_bands"] = bands
    out["onset"] = _zscore(bands.mean(axis=0))

    n_fft_ch = 8 * chroma_hop
    if y.size >= n_fft_ch:
        spec = np.abs(librosa.stft(y, n_fft=n_fft_ch, hop_length=chroma_hop)) ** 2
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft_ch)
        spec[(freqs < BAND_HZ[0]) | (freqs > fmax)] = 0.0
        chroma = librosa.feature.chroma_stft(S=spec, sr=sr, n_fft=n_fft_ch, hop_length=chroma_hop,
                                             tuning=0.0, norm=None)
        chroma = np.log1p(chroma / (chroma.max() + _EPS) * 100.0)
        out["chroma"] = _zscore(chroma, axis=1)
    else:
        out["chroma"] = np.zeros((12, 0))
    return out


# ----------------------------------------------------------------------------------------------
# Normalised cross-correlation with partial overlap
# ----------------------------------------------------------------------------------------------
def _lag_range(n_clip: int, n_master: int) -> Tuple[int, int, int]:
    """Lags (master frame of clip frame 0) with overlap >= MIN_OVERLAP_FRAC * min(n_clip, n_master).

    Returns:
        (lag_min, lag_max, n_ref) with n_ref = min(n_clip, n_master).
    """
    n_ref = min(n_clip, n_master)
    min_ov = max(1, int(np.ceil(MIN_OVERLAP_FRAC * n_ref)))
    return min_ov - n_clip, n_master - min_ov, n_ref


def _ncc(clip: np.ndarray, master: np.ndarray, lag_min: int, lag_max: int, n_ref: int) -> np.ndarray:
    """Overlap-normalised cross-correlation for lags ``lag_min..lag_max`` (inclusive).

    For each lag L the Pearson correlation between ``clip[t]`` and ``master[L + t]`` over the
    overlapping frames is computed (per row for 2-D inputs, then averaged over rows) and scaled by
    ``sqrt(n_overlap / n_ref)``.

    Args:
        clip: (N,) or (D, N) features.
        master: (M,) or (D, M) features (same D).
        lag_min, lag_max: lag range in frames; lags must lie in [-(N-1), M-1].
        n_ref: overlap length that gets weight 1.

    Returns:
        (lag_max - lag_min + 1,) float64 scores.
    """
    c = np.atleast_2d(np.asarray(clip, dtype=np.float64))
    m = np.atleast_2d(np.asarray(master, dtype=np.float64))
    n_c, n_m = c.shape[1], m.shape[1]
    lags = np.arange(lag_min, lag_max + 1)
    if lags.size == 0 or n_c == 0 or n_m == 0:
        return np.zeros(lags.size)
    # cross[j] = sum_t c[t] m[t + L] with L = j - (n_c - 1)
    cross = signal.fftconvolve(m, c[:, ::-1], mode="full", axes=1)[:, lags + n_c - 1]
    t0 = np.maximum(0, -lags)
    t1 = np.minimum(n_c, n_m - lags)
    n = np.maximum(t1 - t0, 1).astype(np.float64)
    zero = np.zeros((c.shape[0], 1))
    pc = np.concatenate([zero, np.cumsum(c, axis=1)], axis=1)
    pcc = np.concatenate([zero, np.cumsum(c * c, axis=1)], axis=1)
    pm = np.concatenate([zero, np.cumsum(m, axis=1)], axis=1)
    pmm = np.concatenate([zero, np.cumsum(m * m, axis=1)], axis=1)
    sc, scc = pc[:, t1] - pc[:, t0], pcc[:, t1] - pcc[:, t0]
    sm, smm = pm[:, lags + t1] - pm[:, lags + t0], pmm[:, lags + t1] - pmm[:, lags + t0]
    cov = cross - sc * sm / n
    var_c = np.maximum(scc - sc * sc / n, 0.0)
    var_m = np.maximum(smm - sm * sm / n, 0.0)
    den = np.sqrt(var_c * var_m)
    r = np.where(den > 1e-9 * n, cov / np.maximum(den, _EPS), 0.0)
    return r.mean(axis=0) * np.sqrt(np.minimum(n / max(n_ref, 1), 1.0))


def _parabolic(y: np.ndarray, i: int) -> float:
    """Sub-sample peak position near index ``i`` of ``y`` via a 3-point parabola."""
    if i <= 0 or i >= y.size - 1:
        return float(i)
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2.0 * b + c
    if den >= 0:  # not a local maximum
        return float(i)
    return float(i + np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def _refine(clip_on: np.ndarray, master_on: np.ndarray, lag0: float, half_win: int, n_ref: int) -> Tuple[float, float]:
    """Refine a lag on the onset correlation within ``lag0 +- half_win`` frames.

    Returns:
        (lag in frames, sub-frame precision; correlation at the best integer lag).
    """
    n_c, n_m = clip_on.shape[-1], master_on.shape[-1]
    lo = max(int(np.floor(lag0)) - half_win - 1, -(n_c - 1))
    hi = min(int(np.ceil(lag0)) + half_win + 1, n_m - 1)
    if hi < lo:
        return float(lag0), 0.0
    r = _ncc(clip_on, master_on, lo, hi, n_ref)
    lags = np.arange(lo, hi + 1)
    inner = np.abs(lags - lag0) <= half_win + 0.5
    idx = np.flatnonzero(inner)
    if idx.size == 0:
        return float(lag0), 0.0
    i = int(idx[np.argmax(r[idx])])
    return lo + _parabolic(r, i), float(r[i])


def _valid(feats: Dict[str, np.ndarray]) -> bool:
    """True if the features come from usable (non-silent, long enough) audio."""
    return (feats["onset"].size > 0 and float(feats["rms"]) >= SILENCE_RMS
            and float(feats["duration_s"]) >= MIN_CLIP_S and float(np.abs(feats["onset"]).max()) > 0)


def _empty_details() -> Dict[str, float]:
    return {"corr_onset": 0.0, "corr_chroma": 0.0, "peak": 0.0, "second_peak": 0.0, "robust_std": 0.0,
            "drift_ppm": 0.0, "lag_frames": 0.0, "overlap_frac": 0.0}


def _match(cf: Dict[str, np.ndarray], mf: Dict[str, np.ndarray]) -> Tuple[float, float, Dict[str, float]]:
    """Align clip features ``cf`` to master features ``mf``; see :func:`estimate_offset`."""
    if not (_valid(cf) and _valid(mf)):
        return 0.0, 0.0, _empty_details()
    fps, fps_c = float(cf["onset_rate"]), float(cf["chroma_rate"])
    if abs(fps - float(mf["onset_rate"])) > 1e-6 or abs(fps_c - float(mf["chroma_rate"])) > 1e-6:
        raise ValueError(f"clip/master feature rates differ ({fps} vs {float(mf['onset_rate'])} Hz): "
                         "use the same sr and hop for both")
    con, mon = cf["onset_bands"], mf["onset_bands"]
    n_c, n_m = con.shape[1], mon.shape[1]
    lag_min, lag_max, n_ref = _lag_range(n_c, n_m)
    lags = np.arange(lag_min, lag_max + 1)
    s_on = _ncc(con, mon, lag_min, lag_max, n_ref)

    # chroma correlation on its own (coarser) grid, interpolated onto the onset lag times
    cch, mch = cf["chroma"], mf["chroma"]
    s_ch = np.zeros_like(s_on)
    if cch.shape[1] > 1 and mch.shape[1] > 1:
        nc_c, nc_m = cch.shape[1], mch.shape[1]
        lo_c, hi_c, nref_c = _lag_range(nc_c, nc_m)
        lo_c2 = max(int(np.floor(lag_min / fps * fps_c)) - 1, -(nc_c - 1))
        hi_c2 = min(int(np.ceil(lag_max / fps * fps_c)) + 1, nc_m - 1)
        lo_c, hi_c = min(lo_c, lo_c2), max(hi_c, hi_c2)
        r_ch = _ncc(cch, mch, lo_c, hi_c, nref_c)
        s_ch = np.interp(lags / fps, np.arange(lo_c, hi_c + 1) / fps_c, r_ch)
    score = W_ONSET * s_on + W_CHROMA * s_ch

    i1 = int(np.argmax(score))
    p1 = float(score[i1])
    excl = int(round(EXCLUDE_S * fps))
    outside = np.abs(np.arange(score.size) - i1) > excl
    med = float(np.median(score))
    p2 = float(score[outside].max()) if outside.any() else med
    sigma = max(1.4826 * float(np.median(np.abs(score - med))), 1e-3)
    conf = max(0.0, (p1 - p2) / sigma)

    lag_c = float(lags[i1])
    lag_f, r_on = _refine(con, mon, lag_c, int(round(FINE_S * fps)), n_ref)
    offset_s = lag_f / fps

    drift = 0.0
    if n_c / fps >= MIN_DRIFT_CLIP_S:
        h = n_c // 2
        win = int(round(0.1 * fps))
        la, _ = _refine(con[:, :h], mon, lag_f, win, h)
        lb, _ = _refine(con[:, h:], mon, lag_f + h, win, n_c - h)
        o_a, o_b = la / fps, (lb - h) / fps  # clip-time-0 offsets implied by each half
        drift = (o_b - o_a) / (0.5 * n_c / fps) * 1e6
    t0, t1 = max(0, -int(lag_c)), min(n_c, n_m - int(lag_c))
    details = {"corr_onset": r_on, "corr_chroma": float(s_ch[i1]), "peak": p1, "second_peak": p2,
               "robust_std": sigma, "drift_ppm": float(drift), "lag_frames": lag_f,
               "overlap_frac": float(max(t1 - t0, 0) / n_c)}
    return float(offset_s), float(conf), details


# ----------------------------------------------------------------------------------------------
# Public matching API
# ----------------------------------------------------------------------------------------------
def estimate_offset(clip: np.ndarray, master: np.ndarray, sr: int = DEFAULT_SR,
                    master_feats: Optional[Dict[str, np.ndarray]] = None) -> Tuple[float, float, Dict[str, float]]:
    """Estimate where ``clip`` lies in ``master``.

    Args:
        clip: mono clip audio (T,), float32, at ``sr``.
        master: mono master audio, at ``sr`` (ignored if ``master_feats`` is given).
        sr: sample rate in Hz.
        master_feats: precomputed :func:`sync_features` of the master (same sr / hop).

    Returns:
        (offset_s, confidence, details): master time (s) of clip time 0; peak-to-sidelobe
        confidence (>= 0, see module docstring; 0 for silent / too-short audio); details with
        ``corr_onset``, ``corr_chroma`` (correlations at the chosen lag), ``peak``, ``second_peak``,
        ``robust_std`` (combined-score values), ``drift_ppm``, ``lag_frames``, ``overlap_frac``.
    """
    mf = master_feats if master_feats is not None else sync_features(master, sr)
    return _match(sync_features(clip, sr), mf)


def sync_clips(clips: Dict[str, np.ndarray], masters: Dict[str, np.ndarray], sr: int = DEFAULT_SR,
               threshold: float = DEFAULT_THRESHOLD) -> List[SyncResult]:
    """Synchronise every clip against every master (master features are computed once).

    Args:
        clips: clip id -> mono float32 audio at ``sr``.
        masters: master id -> mono float32 audio at ``sr``.
        sr: sample rate in Hz.
        threshold: confidence needed for ``anchored`` (default: calibrated DEFAULT_THRESHOLD).

    Returns:
        One :class:`SyncResult` per clip, in ``clips`` order. Silent / empty / too-short clips
        (or no usable master) give ``track=None, confidence=0, anchored=False``.
    """
    mfeats = {mid: sync_features(_as_mono(m, f"master {mid}"), sr) for mid, m in masters.items()}
    mfeats = {mid: f for mid, f in mfeats.items() if _valid(f)}
    results: List[SyncResult] = []
    for cid, y in clips.items():
        y = _as_mono(y, f"clip {cid}")
        cf = sync_features(y, sr)
        if _is_silent(y, sr) or not _valid(cf) or not mfeats:
            results.append(SyncResult(cid, None, 0.0, 0.0, 0.0, False, 0.0, 0.0, None, 0.0))
            continue
        # master = highest correlation peak (T09 fix: the margin favours aperiodic wrong masters); the margin
        # (confidence) of that master then decides anchoring
        scored = sorted(((mid,) + _match(cf, mf) for mid, mf in mfeats.items()), key=lambda r: -r[3]["peak"])
        best_id, off, conf, det = scored[0]
        second_id, second_conf = (scored[1][0], scored[1][2]) if len(scored) > 1 else (None, 0.0)
        results.append(SyncResult(
            clip=cid, track=best_id, offset_s=off, drift_ppm=det["drift_ppm"], confidence=conf,
            anchored=bool(conf >= threshold), corr_onset=det["corr_onset"], corr_chroma=det["corr_chroma"],
            second_track=second_id, second_confidence=float(second_conf)))
    return results


# ----------------------------------------------------------------------------------------------
# R8 phone-capture simulation
# ----------------------------------------------------------------------------------------------
AGC_TARGET_RMS: float = 0.25
"""AGC / normalisation target RMS (linear full scale, -12 dBFS) applied before hard clipping."""


def _excerpt(x: np.ndarray, start: int, n: int) -> np.ndarray:
    """``x[start:start + n]`` with zero padding outside ``x`` (start may be negative)."""
    out = np.zeros(n, dtype=np.float64)
    a, b = max(start, 0), min(start + n, x.size)
    if b > a:
        out[a - start:b - start] = x[a:b]
    return out


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-RMS pink (1/f power) noise of ``n`` samples."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(spec.size, dtype=np.float64)
    f[0] = 1.0
    x = np.fft.irfft(spec / np.sqrt(f), n)
    return x / (np.sqrt(np.mean(x * x)) + _EPS)


def _crowd_noise(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Crowd noise: pink noise + random clap bursts (~3 /s) + cheer swells (~0.3 /s), unit RMS."""
    x = _pink_noise(n, rng)
    sos_clap = signal.butter(2, [800.0, min(4000.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    sos_cheer = signal.butter(2, [300.0, min(3000.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    dur = n / sr
    claps = np.zeros(n)
    for t in rng.uniform(0.0, dur, rng.poisson(3.0 * dur)):
        m = int(0.03 * sr)
        burst = rng.standard_normal(m) * np.exp(-np.arange(m) / (0.008 * sr)) * rng.lognormal(0.0, 0.5)
        i = int(t * sr)
        j = min(n, i + m)
        claps[i:j] += burst[: j - i]
    claps = signal.sosfilt(sos_clap, claps) * 6.0
    cheers = np.zeros(n)
    for t in rng.uniform(0.0, dur, rng.poisson(0.3 * dur)):
        m = int(rng.uniform(0.5, 2.0) * sr)
        env = np.sin(np.linspace(0.0, np.pi, m)) * (1.0 + 0.3 * np.sin(2 * np.pi * rng.uniform(3, 8) * np.arange(m) / sr))
        i = int(t * sr)
        j = min(n, i + m)
        cheers[i:j] += (rng.standard_normal(m) * env)[: j - i] * rng.uniform(1.0, 3.0)
    cheers = signal.sosfilt(sos_cheer, cheers)
    y = x + claps + cheers
    return y / (np.sqrt(np.mean(y * y)) + _EPS)


def _reverb_ir(sr: int, rt60_s: float, rng: np.random.Generator) -> np.ndarray:
    """PA/venue impulse response: unit direct path at lag 0 + exponentially decaying noise tail.

    The tail starts 5 ms after the direct path, decays by 60 dB in ``rt60_s`` and carries the same
    energy as the direct path (direct-to-reverberant ratio 0 dB).
    """
    n = max(int(min(1.5 * rt60_s, 3.0) * sr), 2)
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.9078 * t / max(rt60_s, 1e-3))
    tail[: int(0.005 * sr) + 1] = 0.0
    tail /= np.sqrt(np.sum(tail * tail)) + _EPS
    tail[0] = 1.0
    return tail


def _agc(x: np.ndarray, sr: int, win_s: float = 1.0, target: float = AGC_TARGET_RMS) -> np.ndarray:
    """Slow automatic gain control: divide by a sliding RMS (``win_s`` s window), max gain 40 dB."""
    ms = uniform_filter1d(x * x, size=max(int(win_s * sr), 1), mode="nearest")
    gain = np.minimum(target / np.sqrt(ms + 1e-10), 100.0)
    gain = uniform_filter1d(gain, size=max(int(0.5 * win_s * sr), 1), mode="nearest")
    return x * gain


def simulate_phone_capture(master: np.ndarray, sr: int, offset_s: float, dur_s: float, seed: int = 0,
                           snr_db: float = 3.0, rt60_s: float = 1.0, agc: bool = True,
                           clip_level: float = 0.5, drift_ppm: float = 0.0) -> np.ndarray:
    """Simulate a phone recording of ``master`` playing over a venue PA (R8 recipe).

    Clip sample at clip time t contains master time ``offset_s + t * (1 + drift_ppm * 1e-6)``.
    Chain: master excerpt [offset, offset + dur) (zero outside the master; preceded by the reverb
    pre-roll so tails of earlier audio are present) -> PA reverb (:func:`_reverb_ir`, direct path at
    lag 0, RT60 ``rt60_s``) -> + crowd noise (pink + claps + cheers) at ``snr_db`` dB relative to the
    reverberant music -> phone mic band (4th-order Butterworth HPF 200 Hz, LPF 7 kHz) -> AGC (slow
    sliding-RMS normalisation to RMS 0.25) or, if ``agc`` is False, global normalisation to RMS 0.25
    -> hard clipping at +-``clip_level``.

    Args:
        master: mono master audio (T,) at ``sr``.
        sr: sample rate in Hz.
        offset_s: master time (s) at clip time 0 (may be negative / beyond the end: zeros).
        dur_s: clip length in s.
        seed: RNG seed (noise, IR, crowd events).
        snr_db: music-to-crowd power ratio in dB.
        rt60_s: reverberation time in s.
        agc: apply the sliding AGC.
        clip_level: hard-clipping level (linear full scale).
        drift_ppm: clock drift in ppm (resampling by linear interpolation).

    Returns:
        (round(dur_s * sr),) float32 clip.
    """
    x = _as_mono(master, "master").astype(np.float64)
    rng = np.random.default_rng(seed)
    n = int(round(dur_s * sr))
    ir = _reverb_ir(sr, rt60_s, rng)
    pre = ir.size
    if drift_ppm == 0.0:
        music = _excerpt(x, int(round(offset_s * sr)) - pre, n + pre)
    else:
        pos = offset_s * sr + np.arange(-pre, n, dtype=np.float64) * (1.0 + drift_ppm * 1e-6)
        music = np.interp(pos, np.arange(x.size, dtype=np.float64), x, left=0.0, right=0.0)
    wet = signal.fftconvolve(music, ir, mode="full")[pre:pre + n]
    p_music = float(np.mean(wet * wet))
    crowd = _crowd_noise(n, sr, rng)
    if p_music > 0:
        crowd *= np.sqrt(p_music / 10.0 ** (snr_db / 10.0))
    else:
        crowd *= 0.05
    y = wet + crowd
    sos = [signal.butter(4, 200.0, btype="highpass", fs=sr, output="sos")]
    if 7000.0 < 0.5 * sr:
        sos.append(signal.butter(4, 7000.0, btype="lowpass", fs=sr, output="sos"))
    for s in sos:
        y = signal.sosfilt(s, y)
    if agc:
        y = _agc(y, sr)
    else:
        y = y * (AGC_TARGET_RMS / (np.sqrt(np.mean(y * y)) + _EPS))
    return np.clip(y, -clip_level, clip_level).astype(np.float32)
