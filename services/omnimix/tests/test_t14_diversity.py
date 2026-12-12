"""T14: shot-diversity constraints in EDL decoding (both planners) and the clip-aware bridge policy."""
from __future__ import annotations

import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from omnimix import diversity as dv

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "renders" / "preview_full_1357"


def _toy(n_clips: int = 6, per_clip: int = 3, nb: int = 96, seg: int = 4, shot_s: float = 4.0):
    """Toy pool: per_clip consecutive shots (shot_s s each) per clip; clip 0/1 dominate the scores."""
    clip_of = [f"c{c}" for c in range(n_clips) for _ in range(per_clip)]
    ns = len(clip_of)
    rng = np.random.default_rng(0)
    score = rng.normal(0, 0.1, (nb, ns)) + np.array([5.0 if c in ("c0", "c1") else 0.0 for c in clip_of])
    avail = np.ones((nb, ns), bool)
    lo = np.array([shot_s * (j % per_clip) for j in range(ns)])
    segs = [[s, min(nb, s + seg), 0, 0] for s in range(0, nb, seg)]

    def window_fn(sh, s0, s1, used, strict, beat_s=0.5):
        d = (s1 - s0) * beat_s
        a = dv.place_window(lo[sh], lo[sh] + shot_s, d, lo[sh] + 0.5 * (shot_s - d), used) if strict \
            else lo[sh] + 0.5 * (shot_s - d)
        return None if a is None else (a, a + d, 1.0)
    return segs, score, avail, clip_of, window_fn


def _no_overlap(wins_by_clip):
    for ws in wins_by_clip.values():
        ws = sorted(ws)
        for (a0, a1), (b0, b1) in zip(ws[:-1], ws[1:]):
            assert b0 >= a1 - 1e-3, (a0, a1, b0, b1)


def test_place_window_avoids_used():
    assert dv.place_window(0, 3, 2, 0.5, []) == 0.5           # one window fits: centred
    assert dv.place_window(0, 4, 2, 1, []) == 0               # two fit: packed to the nearest edge
    assert dv.place_window(0, 4, 2, 1, [(1, 2)]) == 2
    assert dv.place_window(0, 4, 2, 1, [(1, 3)]) is None
    assert dv.overlaps(0, 1, [(0.5, 2)]) and not dv.overlaps(0, 1, [(1, 2)])


def test_clip_cap_formula():
    assert dv.clip_cap(95, 27) == 8
    assert dv.clip_cap(10, 3) == 7
    assert dv.clip_cap(0, 5) == 1


def test_select_constraints_toy():
    segs, score, avail, clip_of, wf = _toy()
    out, wins, st = dv.select_shots(segs, score, avail, clip_of, wf, dv.DiversityConfig())
    clips = [clip_of[s[2]] for s in out]
    u = Counter(clips)
    assert st["cap"] == dv.clip_cap(len(segs), 6)
    assert max(u.values()) <= st["cap"] and len(u) == 6
    for i in range(2, len(clips)):
        assert clips[i] not in clips[i - 2:i]
    by_clip = {}
    for s, w in zip(out, wins):
        by_clip.setdefault(clip_of[s[2]], []).append((w[0], w[1]))
    _no_overlap(by_clip)
    assert not st["relaxations"]
    assert [s[:2] for s in out] == [s[:2] for s in segs]      # boundaries untouched


def test_select_prefers_unused_and_high_score():
    segs, score, avail, clip_of, wf = _toy()
    out, _, _ = dv.select_shots(segs, score, avail, clip_of, wf, dv.DiversityConfig())
    assert clip_of[out[0][2]] in ("c0", "c1")                  # planner preference kept for the first pick
    plain, _, _ = dv.select_shots(segs, score, avail, clip_of, wf,
                                  dv.DiversityConfig(coverage_bonus=0.0, use_penalty=0.0))
    first = len({clip_of[s[2]] for s in out[:8]})
    assert first == 6 and first > len({clip_of[s[2]] for s in plain[:8]})   # coverage bonus spreads early picks


def test_select_relaxes_on_tiny_pool():
    segs, score, avail, clip_of, wf = _toy(n_clips=2, per_clip=1, nb=40, seg=4, shot_s=100.0)
    out, _, st = dv.select_shots(segs, score, avail, clip_of, wf, dv.DiversityConfig())
    clips = [clip_of[s[2]] for s in out]
    assert all(a != b for a, b in zip(clips[:-1], clips[1:]))  # recent-2 relaxed to recent-1, not dropped
    assert st["relaxations"].get("recent1", 0) > 0


def test_keep_valid_repair_keeps_valid_shots():
    segs, score, avail, clip_of, wf = _toy()
    out, _, _ = dv.select_shots(segs, score, avail, clip_of, wf, dv.DiversityConfig())
    out2, _, st = dv.select_shots(out, score, avail, clip_of, wf, dv.DiversityConfig(), keep_valid=True)
    assert [s[2] for s in out2] == [s[2] for s in out] and not st["relaxations"]


def test_resolve():
    assert dv.resolve("off").enabled is False and dv.resolve("on").enabled and dv.resolve(None).enabled
    assert dv.resolve(False).enabled is False


# ----------------------------------------------------------------------------- demo inputs (T14 acceptance)
def _demo():
    if not (DEMO / "work" / "shots.parquet").exists() or not (DEMO / "edl.json").exists():
        pytest.skip("demo render inputs missing")
    import json
    import pandas as pd
    import omnimix.plan as P
    from omnimix.pipeline.edit import shot_inputs
    rows = pd.read_parquet(DEMO / "work" / "shots.parquet").to_dict("records")
    feats = np.load(DEMO / "work" / "shots_siglip.npy")
    e = json.loads((DEMO / "edl.json").read_text())
    specs = [P.TrackSpec(analysis=t["analysis"], audio=t["audio"], b0=t["b0"], b1=t["b1"], name=t["name"])
             for t in e["tracks"]]
    if not all(Path(s.analysis).exists() for s in specs):
        pytest.skip("demo analysis cache missing")
    shots, meta = shot_inputs(rows, feats)
    return P, specs, shots, meta, feats


class _Log:
    def info(self, m):
        pass

    def warn(self, m):
        pass


@pytest.mark.parametrize("planner", ["rules", "learned"])
def test_demo_edl_diversity(planner):
    P, specs, shots, meta, feats = _demo()
    if planner == "learned" and not (P.DEFAULT_PLANNER_CKPT.exists() and P.DEFAULT_COUPLER_CKPT.exists()):
        pytest.skip("learned checkpoints missing")
    from omnimix.pipeline.edit import bridge_pairs, promote_bridges
    edl = P.plan(specs, shots, meta, planner=planner, device="cpu", diversity="on")
    assert not P.validate_edl(edl)
    assert edl["duration_s"] > 140
    st = edl["diversity"]["final"]
    u = Counter(s["path"] for s in edl["shots"])
    assert len(u) >= min(15, st["n_usable_clips"])
    assert max(u.values()) <= st["cap"] == dv.clip_cap(len(edl["shots"]), st["n_usable_clips"])
    by_clip = {}
    for s in edl["shots"]:
        if not shots["anchored"][s["shot"]]:
            by_clip.setdefault(s["path"], []).append((s["src_in_s"], s["src_out_s"]))
    _no_overlap(by_clip)
    paths = [s["path"] for s in edl["shots"]]
    assert sum(paths[i] in paths[max(0, i - 2):i] for i in range(len(paths))) <= st["relaxations"].get("no_recent", 0) \
        + st["relaxations"].get("recent1", 0) + st["relaxations"].get("no_cap", 0) + st["relaxations"].get("overlap", 0)
    promote_bridges(edl, feats, 2.0, _Log())
    br = bridge_pairs(edl, feats)
    assert br and all(b["clip_a"] != b["clip_b"] for b in br)


def test_demo_diversity_off_is_planner_output():
    P, specs, shots, meta, feats = _demo()
    off = P.plan(specs, shots, meta, planner="rules", device="cpu", diversity="off")
    assert "final" not in off["diversity"] and off["diversity"]["enabled"] is False
    assert off["diversity"]["planner_raw"]["distinct_clips"] < 15   # the collapse the fix addresses


def test_render_help_has_diversity():
    r = subprocess.run([sys.executable, "-m", "omnimix.pipeline.cli", "render", "--help"], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0 and "--diversity" in r.stdout
