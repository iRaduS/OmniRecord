"""Precise tempo / beat-grid estimation from tracker beat times (T15).

The beat tracker emits beats on a 20 ms frame grid, so ``60 / median(diff(beats))`` can only take values
``60 / (0.02 * k)`` (125.0, 130.43, 136.36 BPM, ...): about 5 BPM coarse near 128 BPM. ``fit_beat_grid`` instead
fits a straight line ``t_k = phase + k * period`` through all beats of a track (or of a segment) with a robust
(Huber, IRLS) regression after re-indexing the beats against the median interval, so missed beats (gaps of ~2
periods) and extra beats (gaps of ~0 periods, residual ~period / 2) do not bias the fit. Quantisation error is
then averaged over many beats: the period error falls like ``n ** -1.5``.
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np

HUBER_C = 1.345          # Huber tuning constant (95 % efficiency under Gaussian noise)
OUTLIER_FRAC = 0.25      # beats farther than this fraction of a period from the fitted grid are dropped


class BeatGrid(NamedTuple):
    """Fitted beat grid. ``t_k = phase_s + k * period_s``; grid index 0 is the grid beat nearest the first beat
    used in the fit. ``residual_rms_s``: RMS distance (s) of the inlier beats to the grid; ``n_beats``: inliers."""
    period_s: float
    phase_s: float
    residual_rms_s: float
    n_beats: int

    @property
    def bpm(self) -> float:
        """Tempo (BPM) = 60 / period; 0 if the fit failed."""
        return 60.0 / self.period_s if self.period_s > 0 else 0.0

    def time(self, k: "np.ndarray | float") -> "np.ndarray | float":
        """Fitted time (s) of grid index ``k``."""
        return self.phase_s + np.asarray(k, np.float64) * self.period_s

    def index(self, t: "np.ndarray | float") -> "np.ndarray | float":
        """Fractional grid index of time ``t`` (s)."""
        return (np.asarray(t, np.float64) - self.phase_s) / self.period_s


def _huber_line(x: np.ndarray, y: np.ndarray, iters: int = 30) -> tuple:
    """Huber regression ``y ~ a + b x`` by IRLS with a MAD scale; -> (a, b, residuals)."""
    w = np.ones_like(y)
    a = b = 0.0
    for _ in range(iters):
        sw = w.sum()
        xm, ym = (w * x).sum() / sw, (w * y).sum() / sw
        sxx = (w * (x - xm) ** 2).sum()
        b_new = (w * (x - xm) * (y - ym)).sum() / sxx if sxx > 0 else 0.0
        a_new = ym - b_new * xm
        r = y - a_new - b_new * x
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        s = max(s, 1e-6)
        w = np.minimum(1.0, HUBER_C * s / np.maximum(np.abs(r), 1e-12))
        done = abs(b_new - b) < 1e-12 and abs(a_new - a) < 1e-9
        a, b = a_new, b_new
        if done:
            break
    return a, b, y - a - b * x


def _index_from(t: np.ndarray, d0: float, i0: int) -> tuple:
    """Integer beat indices of ``t[i0:]`` counted from anchor ``t[i0]`` with interval ``d0`` (s); -> (k, t_kept).
    Offsets are taken from the last accepted beat; beats > 1/4 interval off the predicted grid (extra beats) are
    skipped and do not move the anchor; gaps of ~m intervals (missed beats) advance the index by m."""
    ks, ys, k, last = [0.0], [t[i0]], 0, t[i0]
    for ti in t[i0 + 1:]:
        u = (ti - last) / d0
        m = int(np.rint(u))
        if m > 0 and abs(u - m) <= OUTLIER_FRAC:
            k, last = k + m, ti
            ks.append(float(k))
            ys.append(ti)
    return np.asarray(ks), np.asarray(ys)


def fit_beat_grid(beat_times: np.ndarray, start: Optional[float] = None, end: Optional[float] = None,
                  ) -> BeatGrid:
    """Robust linear beat grid of ``beat_times`` (s, ascending) restricted to ``start <= t <= end`` (s, None =
    open). Returns ``BeatGrid(period_s, phase_s, residual_rms_s, n_beats)`` (unpacks as a 4-tuple); with fewer
    than 2 usable beats ``period_s = 0`` (or the single interval's length for exactly 2 beats).

    Method: (1) median inter-beat interval ``d0``; (2) re-index: each interval advances the index by
    ``round(diff / d0)`` (missed beats -> +2, extra beats -> +0 and are dropped); (3) Huber IRLS line of time vs
    index; (4) twice: re-index every beat by rounding its offset to the fitted grid, drop beats > 1/4 period
    off-grid, refit."""
    t = np.asarray(beat_times, np.float64).ravel()
    t = t[np.isfinite(t)]
    if start is not None:
        t = t[t >= start]
    if end is not None:
        t = t[t <= end]
    t = np.sort(t)
    if len(t) < 2:
        return BeatGrid(0.0, float(t[0]) if len(t) else 0.0, 0.0, int(len(t)))
    d = np.diff(t)
    d0 = float(np.median(d[d > 0])) if (d > 0).any() else 0.0
    if d0 <= 0:
        return BeatGrid(0.0, float(t[0]), 0.0, int(len(t)))
    if len(t) == 2:
        return BeatGrid(float(d[0]), float(t[0]), 0.0, 2)
    x, y = max((_index_from(t, d0, i) for i in range(min(4, len(t) - 1))), key=lambda xy: len(xy[0]))
    a, b, r = _huber_line(x, y)
    t0 = t[0]
    for _ in range(2):
        if b <= 0:
            break
        k0 = np.rint((t0 - a) / b)                 # grid index nearest the first beat -> new index 0
        kk = np.rint((t - a) / b) - k0
        res = t - (a + (kk + k0) * b)
        inl = np.abs(res) <= OUTLIER_FRAC * b
        if inl.sum() < 2:
            break
        x, y = kk[inl], t[inl]
        a, b, r = _huber_line(x, y)
    if b <= 0:
        return BeatGrid(d0, float(t[0]), float(np.sqrt(np.mean((d - d0) ** 2))), int(len(t)))
    return BeatGrid(float(b), float(a), float(np.sqrt(np.mean(r ** 2))), int(len(x)))


def segment_grid(beat_times: np.ndarray, i0: int, i1: int, pad: int = 8) -> BeatGrid:
    """Grid fitted over tracker beats ``[i0 - pad, i1 + pad]`` (indices, clipped), re-anchored so that grid index 0
    is the grid beat nearest tracker beat ``i0``: ``phase_s`` is then the fitted time of beat ``i0``."""
    bt = np.asarray(beat_times, np.float64)
    n = len(bt)
    if n == 0:
        return BeatGrid(0.0, 0.0, 0.0, 0)
    i0c, i1c = int(np.clip(i0, 0, n - 1)), int(np.clip(i1, 0, n - 1))
    lo, hi = max(0, i0c - pad), min(n - 1, i1c + pad)
    g = fit_beat_grid(bt[lo:hi + 1])
    if g.period_s <= 0:
        return BeatGrid(g.period_s, float(bt[i0c]), g.residual_rms_s, g.n_beats)
    k = float(np.rint(g.index(bt[i0c])))
    return BeatGrid(g.period_s, float(g.time(k)), g.residual_rms_s, g.n_beats)


def track_bpm(beat_times: np.ndarray, fallback: float = 0.0) -> float:
    """Whole-track fitted tempo (BPM); ``fallback`` if the fit fails."""
    g = fit_beat_grid(beat_times)
    return g.bpm if g.period_s > 0 and np.isfinite(g.period_s) else float(fallback)


def track_period(beat_times: np.ndarray, fallback: float = 0.5) -> float:
    """Whole-track fitted beat period (s); ``fallback`` if the fit fails."""
    g = fit_beat_grid(beat_times)
    return g.period_s if g.period_s > 0 and np.isfinite(g.period_s) else float(fallback)


def on_grid_share(bpm: np.ndarray, step_s: float = 0.02, tol_s: float = 1e-4) -> float:
    """Share of tempi whose inter-beat interval 60 / bpm lies on a ``step_s`` grid (within ``tol_s``)."""
    b = np.asarray(bpm, np.float64)
    b = b[np.isfinite(b) & (b > 0)]
    if not len(b):
        return float("nan")
    ibi = 60.0 / b
    return float(np.mean(np.abs(ibi / step_s - np.rint(ibi / step_s)) * step_s <= tol_s))


RELIABLE_INLIER_SHARE = 0.85   # whole-track grid is trusted for the period when >= this share of beats are inliers
RELIABLE_RESIDUAL_S = 0.025    # ... and their RMS distance to the grid is <= 25 ms


def anchored_grid(beat_times: np.ndarray, i0: int, period_s: float, pad: int = 16) -> BeatGrid:
    """Grid with a given ``period_s`` whose index 0 is the robust (median-offset) position of tracker beat ``i0``,
    estimated from the beats ``i0 - pad`` .. ``i0 + pad``."""
    bt = np.asarray(beat_times, np.float64)
    n = len(bt)
    if n == 0 or period_s <= 0:
        return BeatGrid(float(period_s), float(bt[min(max(i0, 0), n - 1)]) if n else 0.0, 0.0, 0)
    i0 = int(np.clip(i0, 0, n - 1))
    w = bt[max(0, i0 - pad):min(n, i0 + pad + 1)]
    k = np.rint((w - bt[i0]) / period_s)
    r = w - (bt[i0] + k * period_s)
    inl = np.abs(r) <= OUTLIER_FRAC * period_s
    off = float(np.median(r[inl])) if inl.any() else 0.0
    rr = r[inl] - off
    return BeatGrid(float(period_s), float(bt[i0] + off), float(np.sqrt(np.mean(rr ** 2))) if inl.any() else 0.0,
                    int(inl.sum()))


def grid_reliable(beat_times: np.ndarray) -> bool:
    """True if one straight grid describes the whole track: >= 85 % inliers with RMS residual <= 25 ms."""
    g = fit_beat_grid(beat_times)
    n = len(np.asarray(beat_times).ravel())
    return bool(g.period_s > 0 and n > 0 and g.n_beats >= RELIABLE_INLIER_SHARE * n
                and g.residual_rms_s <= RELIABLE_RESIDUAL_S)


def deck_grid(beat_times: np.ndarray, i0: int, i1: int, strategy: str = "hybrid", pad: int = 16,
              wide_pad: int = 64) -> BeatGrid:
    """Beat grid of a deck playing tracker beats ``i0`` .. ``i1``, anchored at ``i0`` (``phase_s`` = fitted time of
    beat ``i0``, robust median offset of the beats within +-``pad``). Period by ``strategy``: ``segment`` = fit over
    ``[i0 - pad, i1 + pad]`` (also its phase); ``track`` = whole-track fit; ``hybrid`` = whole-track fit if it is
    reliable (inlier share >= 0.85 and residual RMS <= 25 ms: a constant-tempo track, where the long baseline averages
    out the tracker's local 20 ms-frame bias), else a fit over ``[i0 - wide_pad, i1 + wide_pad]``."""
    if strategy == "segment":
        return segment_grid(beat_times, i0, i1, pad=pad)
    g = fit_beat_grid(beat_times)
    ok = g.period_s > 0 and (strategy == "track" or (
        g.n_beats >= RELIABLE_INLIER_SHARE * len(beat_times) and g.residual_rms_s <= RELIABLE_RESIDUAL_S))
    if not ok:
        g = segment_grid(beat_times, i0, i1, pad=wide_pad)
    return anchored_grid(beat_times, i0, g.period_s, pad=pad) if g.period_s > 0 else segment_grid(beat_times, i0, i1, pad)
