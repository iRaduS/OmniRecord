"""Candidate recipes: N distinct edits from one analysed clip pool.

The front of the pipeline (ingest, sync, SigLIP shot features, Qwen3-VL tags) runs once per job. Each candidate then
plans its own EDL with a recipe: planner arm (learned EditMixPlanner + coupler, or the seeded R4-grammar rules
planner), a style that biases shot selection with the clip tags (performer, crowd, pyro, lasers, confetti, energy,
blur, shake, overexposure), pacing (rules planner shot lengths in beats), shot-diversity strength, bridge density and
seed. Candidates that end up showing the same clips at the same beats as an earlier one are re-planned with a new seed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

FEATURES = ("performer", "crowd", "pyro", "lasers", "confetti", "energy", "blur", "shake", "overexposed")
ENERGY = {"low": 0.0, "mid": 0.5, "high": 1.0}


@dataclass(frozen=True)
class Recipe:
    key: str
    label: str
    planner: str
    style: Mapping[str, float] = field(default_factory=dict)
    bridges_per_min: float = 2.0
    min_beats: int = 2
    max_beats: int = 16
    cap_factor: float = 2.0
    coverage_bonus: float = 1.5


RECIPES: Tuple[Recipe, ...] = (
    Recipe("signature", "OmniMix cut", "learned"),
    Recipe("artist", "Artist focus", "learned",
           {"performer": 1.0, "energy": 0.4, "blur": -0.5, "shake": -0.4, "overexposed": -0.3}),
    Recipe("crowd", "Crowd and lights", "rules",
           {"crowd": 0.8, "pyro": 0.7, "lasers": 0.7, "confetti": 0.5, "energy": 0.6}, 3.0, 2, 8),
    Recipe("steady", "Clean and steady", "rules",
           {"blur": -1.0, "shake": -1.0, "overexposed": -0.6, "performer": 0.3}, 1.0, 4, 16),
    Recipe("everyone", "Every fan", "learned", {}, 2.0, cap_factor=1.0, coverage_bonus=3.0),
)


def plan_recipes(n: int, seed: int = 0) -> List[Tuple[Recipe, int]]:
    """``n`` (recipe, seed) pairs: every recipe once, then the list again with new seeds."""
    return [(RECIPES[i % len(RECIPES)], seed + 101 * i) for i in range(n)]


def section_end(beats: Sequence[float], b0: int, target_s: float) -> int:
    """Exclusive end beat so that beats [b0, end) last closest to target_s seconds (beat times in s)."""
    t = np.asarray(beats, np.float64)
    spans = t[b0 + 1:] - t[b0]
    return len(t) if not len(spans) else b0 + 1 + int(np.argmin(np.abs(spans - target_s)))


def fit_end(beats: Sequence[float], b1: int, excess_s: float, min_b1: int) -> int:
    """New exclusive end beat of the last song so the mix loses ``excess_s`` seconds (gains them when negative),
    on the song's beat grid, never before ``min_b1``."""
    t = np.asarray(beats, np.float64)
    end = (t[b1] if b1 < len(t) else t[-1]) - excess_s
    candidates = np.arange(max(1, min_b1), len(t))
    return int(candidates[np.argmin(np.abs(t[candidates] - end))]) if len(candidates) else b1


def shot_features(row: Mapping[str, Any]) -> Dict[str, float]:
    """Tag features of one shot row in [0, 1]: the Qwen3-VL tags when present, else the SigLIP fields."""
    tags: Dict[str, Any] = {}
    raw = row.get("vlm_tags")
    if isinstance(raw, str) and raw:
        try:
            tags = json.loads(raw)
        except ValueError:
            tags = {}
    scene = row.get("scene")

    def flag(name: str, fallback: float) -> float:
        v = tags.get(name)
        return float(v) if isinstance(v, bool) else fallback

    return {
        "performer": flag("performer", float(row.get("artist_visible", 0.0))),
        "crowd": flag("crowd", float(scene == "crowd")),
        "pyro": flag("pyro", float(scene == "pyro")),
        "lasers": flag("lasers", float(scene == "lasers_lights")),
        "confetti": flag("confetti", float(scene == "confetti")),
        "energy": ENERGY.get(tags.get("energy"), 0.5),
        "blur": flag("blur", float(np.clip(row.get("q_blur", 0.0), 0.0, 1.0))),
        "shake": flag("shake", float(np.clip(row.get("q_shake", 0.0), 0.0, 1.0))),
        "overexposed": flag("overexposed", 0.0),
    }


def style_bias(rows: Sequence[Mapping[str, Any]], style: Mapping[str, float], strength: float = 1.0
               ) -> Optional[np.ndarray]:
    """(Ns,) selection bias in z units across the pool, or None for the neutral style."""
    if not style or not rows:
        return None
    feats = np.array([[shot_features(r)[f] for f in FEATURES] for r in rows], np.float64)
    w = np.array([style.get(f, 0.0) for f in FEATURES], np.float64)
    raw = feats @ w
    sd = raw.std()
    return np.zeros(len(rows)) if sd < 1e-6 else strength * (raw - raw.mean()) / sd


def beat_clips(edl: Mapping[str, Any]) -> List[str]:
    """Clip shown on every output beat."""
    out = [""] * int(edl["n_beats"])
    for s in edl["shots"]:
        clip = Path(s["path"]).stem
        for b in range(int(s["start_beat"]), int(s["end_beat"])):
            out[b] = clip
    return out


def overlap(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    """Share of beats on which two EDLs show the same clip (over the shorter one)."""
    ca, cb = beat_clips(a), beat_clips(b)
    n = min(len(ca), len(cb))
    return float(np.mean([x == y for x, y in zip(ca[:n], cb[:n])])) if n else 1.0


def too_similar(edl: Mapping[str, Any], accepted: Sequence[Mapping[str, Any]], threshold: float = 0.6) -> bool:
    return any(overlap(edl, other) >= threshold for other in accepted)
