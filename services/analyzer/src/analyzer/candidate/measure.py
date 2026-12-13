"""Pure measurements for candidate.analyze (docs/SWARM.md §2). No I/O: numbers in, numbers out.

Video arrives as small grayscale frames, audio as mono PCM samples. Everything here is plain
Python so the analyzer needs no numeric library; a 3-minute candidate takes a few seconds.
"""

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field

# -- video ---------------------------------------------------------------------------------------

# Normalized frame difference (in standard deviations per pixel) a cut must reach, and how far
# above the local median it must stand. Light normalization keeps strobes and pyro from counting.
CUT_MIN_DIFF = 0.55
CUT_OVER_MEDIAN = 2.5
MIN_SHOT_S = 0.5
MAX_SHOTS = 140
DARK_BELOW = 0.08


@dataclass(frozen=True)
class FrameStats:
    """One analysis frame: mean light 0–1, share of blown pixels, change from the frame before."""

    exposure: float
    blown: float
    diff: float


def frame_stats(frames: Sequence[bytes], blown_level: int = 250) -> list[FrameStats]:
    """Per-frame light and change. Each frame is normalized to zero mean and unit spread first,
    so a frame that only got brighter or darker (a strobe) barely differs from the one before."""
    out: list[FrameStats] = []
    previous: list[float] | None = None
    for raw in frames:
        n = len(raw)
        if not n:
            continue
        mean = sum(raw) / n
        var = sum((p - mean) ** 2 for p in raw) / n
        spread = max(math.sqrt(var), 4.0)
        norm = [(p - mean) / spread for p in raw]
        diff = (
            sum(abs(a - b) for a, b in zip(norm, previous, strict=False)) / n
            if previous is not None
            else 0.0
        )
        blown = sum(1 for p in raw if p >= blown_level) / n
        out.append(FrameStats(exposure=mean / 255, blown=blown, diff=diff))
        previous = norm
    return out


def detect_cuts(diffs: Sequence[float], fps: float) -> list[tuple[int, float]]:
    """Frame indexes where a new shot starts, with the cut's strength. A cut is a local peak that
    clears an absolute floor and stands well above the median change around it."""
    window = max(2, round(fps))
    min_gap = max(1, round(MIN_SHOT_S * fps))
    peaks: list[tuple[int, float]] = []
    for i in range(1, len(diffs)):
        d = diffs[i]
        if d < CUT_MIN_DIFF:
            continue
        if any(diffs[j] > d for j in range(max(1, i - 2), min(len(diffs), i + 3)) if j != i):
            continue  # not the local peak
        lo, hi = max(1, i - window), min(len(diffs), i + window + 1)
        neighbours = [diffs[j] for j in range(lo, hi) if j != i]
        local = statistics.median(neighbours) if neighbours else 0.0
        if d < CUT_OVER_MEDIAN * max(local, 0.05):
            continue
        peaks.append((i, d))
    # Enforce the minimum shot length: of two cuts too close together, keep the stronger.
    kept: list[tuple[int, float]] = []
    for i, d in peaks:
        if kept and i - kept[-1][0] < min_gap:
            if d > kept[-1][1]:
                kept[-1] = (i, d)
            continue
        kept.append((i, d))
    if len(kept) > MAX_SHOTS - 1:
        strongest = sorted(kept, key=lambda c: -c[1])[: MAX_SHOTS - 1]
        kept = sorted(strongest)
    return kept


def shots_from_cuts(cut_times: Sequence[float], duration_s: float) -> list[tuple[float, float]]:
    """[start, end) spans covering the whole video; slivers shorter than MIN_SHOT_S are merged."""
    edges = [0.0, *sorted(t for t in cut_times if 0 < t < duration_s), duration_s]
    spans: list[tuple[float, float]] = []
    for a, b in zip(edges, edges[1:], strict=False):
        if spans and b - a < MIN_SHOT_S:
            spans[-1] = (spans[-1][0], b)
        elif not spans or a > spans[-1][1] - 1e-9:
            spans.append((a, b))
    if len(spans) > 1 and spans[0][1] - spans[0][0] < MIN_SHOT_S:
        spans[1] = (0.0, spans[1][1])
        spans.pop(0)
    return [(round(a, 3), round(b, 3)) for a, b in spans if b > a]


def percentile_ranks(values: Sequence[float | None]) -> list[float]:
    """0 for the lowest value, 1 for the highest; unknown values sit in the middle."""
    known = sorted(v for v in values if v is not None)
    if len(known) < 2:
        return [0.5 for _ in values]
    out = []
    for v in values:
        if v is None:
            out.append(0.5)
            continue
        below = sum(1 for k in known if k < v)
        equal = sum(1 for k in known if k == v)
        out.append((below + (equal - 1) / 2) / (len(known) - 1))
    return out


@dataclass
class ShotQualityInput:
    exposure: float
    blown: float
    motion: float | None
    blur: float | None


@dataclass
class ShotQualityOut:
    sharpness: float
    exposure: float
    blown_highlights: float
    shake: float
    labels: list[str] = field(default_factory=list)


def shot_quality(shots: Sequence[ShotQualityInput]) -> list[ShotQualityOut]:
    """Sharpness and shake are relative to this video (rank among its shots); light is absolute.
    Labels name only what stands out."""
    sharp = [1 - r for r in percentile_ranks([s.blur for s in shots])]
    shake = percentile_ranks([s.motion for s in shots])
    out = []
    for s, sh, sk in zip(shots, sharp, shake, strict=True):
        labels: list[str] = []
        if len(shots) >= 5:
            if sh >= 0.85:
                labels.append("sharp")
            elif sh <= 0.15:
                labels.append("soft")
            if sk <= 0.15:
                labels.append("steady")
            elif sk >= 0.85:
                labels.append("shaky")
        # Concert footage is dark overall (median light around 0.15): only flag the extremes.
        if s.exposure < DARK_BELOW:
            labels.append("dark")
        elif s.blown > 0.08:
            labels.append("blown-out")
        elif 0.3 <= s.exposure <= 0.65 and s.blown < 0.01:
            labels.append("well-lit")
        out.append(
            ShotQualityOut(
                sharpness=round(sh, 3),
                exposure=round(min(1.0, max(0.0, s.exposure)), 3),
                blown_highlights=round(min(1.0, max(0.0, s.blown)), 3),
                shake=round(sk, 3),
                labels=labels,
            )
        )
    return out


def keyframe_times(start: float, end: float) -> list[float]:
    """One frame for a short shot, two for a longer one, away from the cut itself."""
    length = end - start
    if length < 3:
        return [round(start + length / 2, 3)]
    return [round(start + length / 3, 3), round(start + 2 * length / 3, 3)]


# -- audio ---------------------------------------------------------------------------------------

HOP_S = 0.032
DB_RANGE = 30.0


def rms_db(samples: Sequence[int], start: int, end: int) -> float:
    n = max(1, end - start)
    acc = 0.0
    for i in range(start, end):
        x = samples[i]
        acc += x * x
    rms = math.sqrt(acc / n) / 32768
    return 20 * math.log10(max(rms, 1e-6))


def clipping_ratio(samples: Sequence[int], level: int = 32700) -> float:
    if not samples:
        return 0.0
    return sum(1 for x in samples if x >= level or x <= -level) / len(samples)


def energy_half_sec(levels_db: Sequence[float]) -> list[float]:
    """0.5 s loudness windows on a 30 dB scale ending at this video's loudest window (= 1)."""
    if not levels_db:
        return []
    top = max(levels_db)
    return [round(min(1.0, max(0.0, (v - (top - DB_RANGE)) / DB_RANGE)), 4) for v in levels_db]


def onset_envelope(hop_db: Sequence[float]) -> list[float]:
    """Half-wave rectified rise in loudness from one 32 ms hop to the next."""
    return [0.0] + [max(0.0, b - a) for a, b in zip(hop_db, hop_db[1:], strict=False)]


def _autocorr(env: Sequence[float], lag: int) -> float:
    return sum(env[i] * env[i - lag] for i in range(lag, len(env)))


def estimate_period(
    env: Sequence[float], hop_s: float = HOP_S, bpm_range: tuple[float, float] = (70.0, 180.0)
) -> float | None:
    """The beat period in seconds, from the onset envelope's autocorrelation, with a mild
    preference for tempos near 120 BPM. None when nothing repeats clearly."""
    if len(env) < 64:
        return None
    mean = sum(env) / len(env)
    centred = [e - mean for e in env]
    energy = _autocorr(centred, 0)
    if energy <= 0:
        return None
    lo = max(1, int(60 / (bpm_range[1] * hop_s)))
    hi = min(len(env) // 2, int(math.ceil(60 / (bpm_range[0] * hop_s))))
    best_lag, best_score, best_raw = None, -math.inf, 0.0
    for lag in range(lo, hi + 1):
        raw = _autocorr(centred, lag) / energy
        bpm = 60 / (lag * hop_s)
        weight = math.exp(-0.5 * (math.log2(bpm / 120) / 0.9) ** 2)
        score = raw * weight
        if score > best_score:
            best_lag, best_score, best_raw = lag, score, raw
    if best_lag is None or best_raw < 0.05:
        return None
    # Parabolic refinement around the peak.
    a = _autocorr(centred, best_lag - 1) if best_lag - 1 >= 1 else 0.0
    b = _autocorr(centred, best_lag)
    c = _autocorr(centred, best_lag + 1)
    denom = a - 2 * b + c
    offset = 0.5 * (a - c) / denom if denom else 0.0
    return (best_lag + max(-0.5, min(0.5, offset))) * hop_s


def _hits(env: Sequence[float], times: Sequence[float], hop_s: float) -> float:
    total = 0.0
    for t in times:
        i = int(round(t / hop_s))
        total += max(env[max(0, i - 1) : i + 2], default=0.0)
    return total


def beat_grid(
    env: Sequence[float], period_s: float, start_s: float, end_s: float, hop_s: float = HOP_S
) -> list[float]:
    """Beats from start to end on a fixed period. The period is refined within ±3% together with
    the phase, so the grid lands on the most onset over the whole block instead of drifting."""

    def grid(period: float, offset: float) -> list[float]:
        n = int((end_s - start_s - offset) / period) + 1
        return [
            start_s + offset + k * period
            for k in range(max(0, n))
            if start_s + offset + k * period < end_s
        ]

    best_score, best = -1.0, (period_s, 0.0)
    for d in range(-30, 31, 2):
        period = period_s * (1 + d / 1000)
        for step in range(max(1, int(round(period / hop_s)))):
            score = _hits(env, grid(period, step * hop_s), hop_s)
            if score > best_score:
                best_score, best = score, (period, step * hop_s)
    return [round(t, 3) for t in grid(*best)]


def beats_and_tempo(
    env: Sequence[float], duration_s: float, block_s: float = 20.0, hop_s: float = HOP_S
) -> tuple[float | None, list[float]]:
    """Tempo and beats block by block, since a mix can change songs (and tempo) on the way."""
    overall = estimate_period(env, hop_s)
    if overall is None:
        return None, []
    beats: list[float] = []
    periods: list[float] = []
    t = 0.0
    while t < duration_s - 1e-6:
        end = min(duration_s, t + block_s)
        a, b = int(t / hop_s), int(end / hop_s)
        local = estimate_period(env[a:b], hop_s) if b - a >= 64 else None
        period = local if local and 0.8 < local / overall < 1.25 else overall
        periods.append(period)
        beats.extend(beat_grid(env, period, t, end, hop_s))
        t = end
    beats = sorted(set(beats))
    tempo = 60 / statistics.median(periods)
    return round(tempo, 1), beats


def rises(levels_db: Sequence[float], window_s: float = 0.5) -> list[tuple[float, float]]:
    """Moments where the music jumps up: the next 2 s against the 4 s before, as 0–1 strength
    (12 dB or more is 1). Local peaks at least 8 s apart, strongest first, at most 10."""
    ahead, behind = round(2 / window_s), round(4 / window_s)
    deltas: list[tuple[int, float]] = []
    for i in range(behind, len(levels_db) - ahead):
        before = sum(levels_db[i - behind : i]) / behind
        after = sum(levels_db[i : i + ahead]) / ahead
        deltas.append((i, after - before))
    peaks = [
        (i, d)
        for k, (i, d) in enumerate(deltas)
        if d >= 3 and d >= max(x for _, x in deltas[max(0, k - 4) : k + 5])
    ]
    chosen: list[tuple[int, float]] = []
    for i, d in sorted(peaks, key=lambda p: -p[1]):
        if all(abs(i - j) * window_s >= 8 for j, _ in chosen):
            chosen.append((i, d))
        if len(chosen) == 10:
            break
    return sorted((round(i * window_s, 2), round(min(1.0, d / 12), 3)) for i, d in chosen)


def cuts_on_beat(
    cut_times: Sequence[float], beats: Sequence[float], tolerance: float = 0.1
) -> float:
    """Share of cuts within `tolerance` seconds of a beat."""
    if not cut_times or not beats:
        return 0.0
    ordered = sorted(beats)
    hits = 0
    for t in cut_times:
        lo, hi = 0, len(ordered)
        while lo < hi:
            mid = (lo + hi) // 2
            if ordered[mid] < t:
                lo = mid + 1
            else:
                hi = mid
        near = [ordered[j] for j in (lo - 1, lo) if 0 <= j < len(ordered)]
        if near and min(abs(t - b) for b in near) <= tolerance:
            hits += 1
    return round(hits / len(cut_times), 4)
