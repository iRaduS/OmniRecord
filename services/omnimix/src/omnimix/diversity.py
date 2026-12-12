"""Shot diversity for EDL decoding (T14): constrained re-selection of the shot on each planned segment.

Both planners (``learned``: ``decode_edit`` on the pointer logits; ``rules``: ``rules.rule_edit``) decide the cut
points and score every shot at every beat. Picking the per-beat argmax with only "not the shot on screen" as
memory lets a few shots with a high static score ping-pong for the whole edit (T14 defect: 95 shots from 2 of 27
clips). ``select_shots`` keeps the segment boundaries and re-picks the shot per segment, greedily in time order:

* per-clip cap: at most ``ceil(cap_factor * n_segments / n_usable_clips)`` segments per clip;
* no shot from the clip of either of the previous ``recent`` segments, when the pool allows;
* no reuse of overlapping source seconds of a clip (the source window is placed in an unused part of the shot);
* unused clips get a coverage bonus, used clips a per-use penalty (in units of the per-beat z-scored score);
* anchored shots keep their synced span (their window is fixed by the caller's ``window_fn``).

Constraints are relaxed in tiers only when no candidate satisfies them (recent-2 -> recent-1 -> no recency ->
no cap -> overlap allowed -> keep the planner's shot); the relaxations are counted in the returned stats.
Times in s (source timeline of the clip), beats are output-grid indices.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

Window = Tuple[float, float, float]          # (src_in_s, src_out_s, speed)
WindowFn = Callable[[int, int, int, List[Tuple[float, float]], bool], Optional[Window]]


@dataclass
class DiversityConfig:
    """Knobs of the shot-diversity selector (``enabled = False`` -> planner output unchanged)."""
    enabled: bool = True
    cap_factor: float = 2.0       # per-clip cap = ceil(cap_factor * n_segments / n_usable_clips)
    recent: int = 2               # no clip of the previous ``recent`` segments
    coverage_bonus: float = 1.5   # score bonus (z units) for a clip not used yet
    use_penalty: float = 0.5      # score penalty (z units) per earlier use of the clip


def resolve(div: Union[bool, str, DiversityConfig, None]) -> DiversityConfig:
    """``True``/``"on"``/``None`` -> default config, ``False``/``"off"`` -> disabled, a config -> itself."""
    if isinstance(div, DiversityConfig):
        return div
    if isinstance(div, str):
        assert div in ("on", "off"), div
        return DiversityConfig(enabled=div == "on")
    return DiversityConfig(enabled=div is None or bool(div))


def overlaps(a: float, b: float, used: Sequence[Tuple[float, float]], tol: float = 1e-3) -> bool:
    """True if source interval [a, b] overlaps any interval in ``used`` by more than ``tol`` s."""
    return any(min(b, y) - max(a, x) > tol for x, y in used)


def place_window(lo: float, hi: float, need: float, prefer: float, used: Sequence[Tuple[float, float]],
                 tol: float = 1e-3) -> Optional[float]:
    """Start (s) of a ``need``-s window inside [lo, hi] that avoids ``used``; None if no free gap is long enough.
    In a gap that fits two or more windows the window is packed against the gap edge nearest ``prefer`` (keeps the
    rest of the shot reusable), otherwise it is placed as close to ``prefer`` as possible."""
    gaps, cur = [], lo
    for x, y in sorted(used):
        if y <= cur or x >= hi:
            continue
        if x > cur:
            gaps.append((cur, x))
        cur = max(cur, y)
    if cur < hi:
        gaps.append((cur, hi))
    best = None
    for g0, g1 in gaps:
        if g1 - g0 + tol < need:
            continue
        if g1 - g0 + tol >= 2 * need:
            s = float(g0 if abs(g0 - prefer) <= abs(g1 - need - prefer) else g1 - need)
        else:
            s = float(min(max(prefer, g0), max(g0, g1 - need)))
        if best is None or abs(s - prefer) < abs(best - prefer):
            best = s
    return best


def usable_clips(avail: np.ndarray, clip_of: Sequence[str]) -> List[str]:
    """Clips with at least one shot available at some beat."""
    ok = np.asarray(avail, bool).any(0)
    return sorted({clip_of[j] for j in np.nonzero(ok)[0]})


def clip_cap(n_segments: int, n_usable: int, cap_factor: float = 2.0) -> int:
    """Per-clip cap ceil(cap_factor * n_segments / n_usable) (>= 1)."""
    return max(1, int(math.ceil(cap_factor * n_segments / max(1, n_usable))))


def select_shots(segs: List[list], score: np.ndarray, avail: np.ndarray, clip_of: Sequence[str],
                 window_fn: WindowFn, cfg: DiversityConfig, keep_valid: bool = False
                 ) -> Tuple[List[list], List[Optional[Window]], Dict]:
    """Re-pick the shot of every segment ``[start, end, shot, vt]`` under the diversity constraints.

    score: (Nb, Ns) planner shot scores (unavailable = very negative); avail: (Nb, Ns) bool; clip_of: clip id per
    shot; window_fn(shot, start, end, used_intervals_of_its_clip, strict) -> source window or None (strict = must
    avoid the used intervals). ``keep_valid``: keep the current shot when it satisfies every constraint (repair
    pass). Returns (segments, source window per segment, stats).
    """
    score = np.asarray(score, np.float64)
    avail = np.asarray(avail, bool)
    ns = score.shape[1]
    clip_of = list(clip_of)
    n_usable = len(usable_clips(avail, clip_of))
    cap = clip_cap(len(segs), n_usable, cfg.cap_factor)
    # per-beat z-score over the available shots, so bonuses are in comparable units for both planners
    m = np.where(avail, score, np.nan)
    with np.errstate(all="ignore"):
        mu, sd = np.nanmean(m, 1, keepdims=True), np.nanstd(m, 1, keepdims=True)
    z = np.nan_to_num((score - mu) / np.where(sd > 1e-6, sd, 1.0), nan=-1e3)
    z = np.where(avail, z, -1e3)
    uses: Counter = Counter()
    used_src: Dict[str, List[Tuple[float, float]]] = {}
    recent: List[str] = []
    relax: Counter = Counter()
    out, wins = [], []
    # (previous segments whose clips are blocked, apply cap, avoid used source seconds), in relaxation order
    tiers = [(cfg.recent, True, True), (1, True, True), (0, True, True), (0, False, True),
             (cfg.recent, True, False), (1, False, False), (0, False, False)]
    for s0, s1, sh0, vt in segs:
        full = avail[s0:s1].all(0)
        cand = np.nonzero(full)[0] if full.any() else np.nonzero(avail[s0])[0]
        seg_z = z[s0:s1].mean(0)
        pick, win, tier_used = None, None, None
        if keep_valid and sh0 in set(cand.tolist()):
            c = clip_of[sh0]
            blocked = set(recent[-cfg.recent:]) if cfg.recent else set()
            if uses[c] < cap and c not in blocked:
                w = window_fn(int(sh0), s0, s1, used_src.get(c, []), True)
                if w is not None:
                    pick, win, tier_used = int(sh0), w, 0
        if pick is None:
            for t, (rec, use_cap, strict) in enumerate(tiers):
                blocked = set(recent[-rec:]) if rec else set()
                order = sorted(cand.tolist(), key=lambda j: -(seg_z[j] + cfg.coverage_bonus * (uses[clip_of[j]] == 0)
                                                               - cfg.use_penalty * uses[clip_of[j]]))
                for j in order:
                    c = clip_of[j]
                    if c in blocked or (use_cap and uses[c] >= cap):
                        continue
                    w = window_fn(int(j), s0, s1, used_src.get(c, []), strict)
                    if w is not None:
                        pick, win, tier_used = int(j), w, t
                        break
                if pick is not None:
                    break
        if pick is None:   # nothing placeable at all: keep the planner's shot
            pick, win, tier_used = int(sh0), window_fn(int(sh0), s0, s1, [], False), len(tiers)
        if tier_used:
            relax[tier_used] += 1
        c = clip_of[pick]
        uses[c] += 1
        if win is not None:
            used_src.setdefault(c, []).append((win[0], win[1]))
        recent.append(c)
        out.append([s0, s1, pick, vt])
        wins.append(win)
    names = ["ok", "recent1", "no_recent", "no_cap", "overlap", "overlap_recent1", "overlap_any", "planner_shot"]
    stats = {"enabled": True, "n_segments": len(out), "n_shots_pool": ns, "n_usable_clips": n_usable, "cap": cap,
             "distinct_clips": len(uses), "max_per_clip": max(uses.values()) if uses else 0,
             "relaxations": {names[k]: int(v) for k, v in sorted(relax.items())},
             "per_clip": dict(uses.most_common()), "config": asdict(cfg)}
    return out, wins, stats


def clip_usage(edl: Dict, clip_key: Callable[[Dict], str] = lambda s: s["path"]) -> Dict:
    """Clip-usage statistics of an EDL: distinct clips, max shots per clip, adjacent same-clip cuts."""
    c = [clip_key(s) for s in edl["shots"]]
    u = Counter(c)
    return {"n_shots": len(c), "distinct_clips": len(u), "max_per_clip": max(u.values()) if u else 0,
            "adjacent_same_clip": int(sum(a == b for a, b in zip(c[:-1], c[1:]))),
            "per_clip": dict(u.most_common())}
