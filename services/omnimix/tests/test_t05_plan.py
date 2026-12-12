"""T05: rule planner, EDL schema (rules + learned on held-out R5 episodes), T05 helpers."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from omnimix.core import FX_CONTROLS, MIX_CONTROLS, MIX_TECHNIQUES, SHOT_TYPES, STEMS, VIDEO_TRANSITIONS
from omnimix import rules, t05

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data" / "t05_snapshot"
HELD_OUT = ("e__yt_-Kp3JcQH2xM__00000", "s__0__00001")   # R5 val episodes (one real edit, one synthetic)


def _toy(nb=96, ns=12, seed=0):
    rng = np.random.default_rng(seed)
    music = {"valid": np.ones(nb, bool), "beat_in_bar": np.arange(nb) % 4, "bar_in_phrase": (np.arange(nb) // 4) % 8,
             "section": np.repeat([0, 2, 3, 4, 3], nb // 5 + 1)[:nb], "energy": rng.random((nb, 3)).astype(np.float32)}
    shots = {"feat": rng.normal(size=(ns, 1152)).astype(np.float32), "shot_type": rng.integers(0, len(SHOT_TYPES), ns),
             "source_type": rng.integers(0, 4, ns), "quality": rng.random((ns, 6)).astype(np.float32),
             "artist_visible": rng.random(ns).astype(np.float32), "valid": np.ones(ns, bool)}
    return music, shots, np.ones((nb, ns), bool)


def test_rule_edit_same_structure_as_decode_edit():
    music, shots, avail = _toy()
    segs = rules.rule_edit(music, shots, avail)
    assert segs and all(isinstance(s, tuple) and len(s) == 4 for s in segs)
    assert segs[0][0] == 0 and segs[-1][1] == 96 and segs[-1][3] == -1
    for a, b in zip(segs[:-1], segs[1:]):
        assert a[1] == b[0] and a[2] != b[2]                       # contiguous, a cut changes the shot
        assert 0 <= a[3] < len(VIDEO_TRANSITIONS)
        assert music["beat_in_bar"][b[0]] in (0, 2)                  # cuts on downbeats or half-bars
    lens = [s[1] - s[0] for s in segs[:-1]]
    assert min(lens) >= 1 and max(lens) <= rules.RuleConfig().max_beats


def test_rule_edit_respects_availability():
    music, shots, avail = _toy(nb=40, ns=4)
    avail[:, 0] = False
    for s0, s1, sh, _ in rules.rule_edit(music, shots, avail):
        assert sh != 0


def test_rule_transition_shapes_and_clash():
    ctx = {"section": np.full(16, 3), "energy": np.ones((16, 3), np.float32), "valid": np.ones(16, bool)}
    r = rules.rule_transition(ctx, ctx, 128.0, 128.0, 0, 0, b_drop_in_window=True)
    assert r["template"] == "cut" and r["technique"] in MIX_TECHNIQUES
    assert r["automation"].shape == (2, len(STEMS), len(MIX_CONTROLS), 64)
    assert r["fx"].shape == (len(FX_CONTROLS), 64)
    assert 0.0 <= r["automation"].min() and r["automation"].max() <= 1.0 and 0 <= r["impact_idx"] < 64
    assert rules.rule_transition(ctx, ctx, 128.0, 140.0, 0, 0)["technique"] == "generated_bridge"


def test_hard_negative_nce_within_group():
    z = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    label = torch.tensor([1, 0, 0, 0, 1, 0, 0, 0])
    # perfect sync: each video embedding equals its true audio embedding, negatives orthogonal-ish
    za = z.clone()
    zv = z.clone()
    loss_good = t05.hard_negative_nce(za, zv, label, tau=0.05)
    loss_swapped = t05.hard_negative_nce(za, zv[[1, 0, 2, 3, 5, 4, 6, 7]], label, tau=0.05)
    assert torch.isfinite(loss_good) and loss_good < loss_swapped
    ranks = t05.group_sync_scores(za, zv, label)
    assert [s for _, _, s in ranks] == [4, 4] and all(h == 0 and t == 0 for h, t, _ in ranks)
    tied = t05.group_sync_scores(torch.ones(8, 16), torch.ones(8, 16), label)
    assert all(h == 0 and t == 3 for h, t, _ in tied)         # collapsed embeddings -> all tied


def test_lr_factor_warmup_cosine():
    assert t05.lr_factor(0, 10, 100) == pytest.approx(0.1)
    assert t05.lr_factor(10, 10, 100) == pytest.approx(1.0)
    assert t05.lr_factor(100, 10, 100) == pytest.approx(0.05)


needs_snapshot = pytest.mark.skipif(not (SNAP / "snapshot.json").exists(), reason="T05 data snapshot missing")


@needs_snapshot
@pytest.mark.parametrize("planner", ["rules", "learned"])
def test_plan_valid_edl_on_held_out_episodes(planner):
    from omnimix import plan as planmod
    if planner == "learned" and not (planmod.DEFAULT_PLANNER_CKPT.exists() and planmod.DEFAULT_COUPLER_CKPT.exists()):
        pytest.skip("learned checkpoints missing")
    t05.use_snapshot()
    for eids in (HELD_OUT[:1], HELD_OUT[1:], HELD_OUT):      # each episode alone, then both as a 2-track mix
        tracks, shots, meta = planmod.r5_episode_inputs(eids)
        edl = planmod.plan(tracks, shots, meta, planner=planner, device="cpu")
        assert planmod.validate_edl(edl) == [], planmod.validate_edl(edl)[:3]
        assert edl["planner"] == planner
        assert len(edl["audio_transitions"]) == len(eids) - 1
        bt = np.asarray(edl["beats"]["time_s"])
        cut_t = np.array([c["time_s"] for c in edl["cuts"]])
        assert np.all(np.min(np.abs(cut_t[:, None] - bt[None]), 1) <= 0.07)   # beat-hit by construction


@needs_snapshot
def test_validate_edl_catches_errors():
    from omnimix import plan as planmod
    t05.use_snapshot()
    tracks, shots, meta = planmod.r5_episode_inputs(HELD_OUT)
    edl = planmod.plan(tracks, shots, meta, planner="rules", device="cpu")
    bad = copy.deepcopy(edl)
    bad["cuts"][0]["time_s"] += 0.2
    bad["shots"][-1]["transition_out"] = {"type": "hard_cut"}
    bad["audio_transitions"][0]["automation"]["deck_a"] = [[[2.0]]]
    errs = planmod.validate_edl(bad)
    assert any("off the beat grid" in e for e in errs)
    assert any("last shot" in e for e in errs)
    assert any("automation" in e for e in errs)
