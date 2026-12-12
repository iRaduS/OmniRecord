"""T04 data-layer tests: key utils, R1 automation templates, DSP ramps, loaders vs core.py contracts.

Data-dependent tests skip when the corresponding data set has not been built yet.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from omnimix.core import (FX_CONTROLS, IGNORE, MIX_CONTROLS, STEMS, DifferentiableDJMixer, EditMixPlanner,  # noqa: E402
                          OmniMixConfig, TransitionCoupler, coupler_loss, planner_loss)
from omnimix.data import dsp, r1  # noqa: E402
from omnimix.data.music_utils import (KK_MINOR, camelot_distance, camelot_str, key_name, ks_key,  # noqa: E402
                                      transpose_key)

DATA = ROOT / "data"


def test_camelot_and_keys():
    assert camelot_str(0) == "8B" and camelot_str(12 + 9) == "8A"      # C major, A minor
    assert camelot_distance(0, 7) == 1                                  # C -> G major
    assert camelot_distance(0, 21) == 1                                 # C major -> A minor
    assert camelot_distance(0, 24) == 99                                # unknown never compatible
    assert key_name(transpose_key(21, 2)) == "B minor"
    k, r, _ = ks_key(np.roll(KK_MINOR, 9))
    assert k == 21 and r > 0.99


@pytest.mark.parametrize("template", r1.TEMPLATES)
def test_r1_automation_templates(template):
    for L in r1.TEMPLATE_LENGTHS[template][0]:
        a1, p1 = r1.make_automation(template, L, np.random.default_rng(5))
        a2, p2 = r1.make_automation(template, L, np.random.default_rng(5))
        assert a1.shape == (2, len(STEMS), len(MIX_CONTROLS), r1.P_DEFAULT) and a1.dtype == np.float32
        assert np.array_equal(a1, a2) and p1 == p2                      # seeded -> reproducible
        assert 0.0 <= a1.min() and a1.max() <= 1.0
        assert 0.0 <= p1["impact_pos"] <= 1.0
        assert a1[0, :, 0, 0].mean() > 0.9 and a1[1, :, 0, -1].mean() > 0.6   # A starts, B ends audible


def test_mixer_renders_cut_template():
    torch.manual_seed(0)
    sr, T = 44100, 44100 * 4
    mixer = DifferentiableDJMixer(sample_rate=sr)
    a = torch.randn(1, 4, T) * 0.1
    b = torch.randn(1, 4, T) * 0.1
    auto, p = r1.make_automation("cut", 8, np.random.default_rng(0))
    y = mixer(a, b, torch.from_numpy(auto)[None], beat_sec=0.125)
    assert y.shape == (1, T) and torch.isfinite(y).all()


def test_dsp_ramp_pitch_and_identity():
    sr = 22050
    t = np.arange(sr * 6) / sr
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    tf, pf = dsp.bridge_schedule(2.0, 4.0, 1.05, 2.0)
    y, marks = dsp.render_ramp(x, sr, tf, pf, [2.0, 4.0], device="cpu")
    tail = y[-sr:]
    f = np.fft.rfftfreq(len(tail), 1 / sr)[np.abs(np.fft.rfft(tail * np.hanning(len(tail)))).argmax()]
    assert abs(f / (440 * 2 ** (2 / 12)) - 1) < 0.01
    assert abs(marks[0] - 2.0) < 0.05 and 3.8 < marks[1] < 4.0
    yi, _ = dsp.render_ramp(x, sr, lambda u: np.ones_like(u), lambda u: np.zeros_like(u), (), device="cpu")
    n = min(len(yi), len(x)) - 2048
    assert np.abs(yi[2048:n] - x[2048:n]).max() < 0.05


def _tiny():
    return OmniMixConfig(d_model=64, n_heads=4, n_planner_layers=1, n_coupler_unimodal_layers=1,
                         n_coupler_fused_layers=1, d_embed=32, dropout=0.0)


@pytest.mark.skipif(not (DATA / "r5" / "episodes.parquet").exists(), reason="R5 not built")
def test_planner_loader_r5_forward_backward():
    from omnimix.data.datasets import PlannerDataset, collate_planner
    ds = PlannerDataset("r5", "train")
    assert len(ds) > 0
    b = collate_planner([ds[i] for i in range(min(2, len(ds)))])
    B, Nb = b["music"]["valid"].shape
    assert b["music"]["feat"].shape == (B, Nb, 1024) and b["shots"]["feat"].shape[-1] == 1152
    assert b["targets"]["shot"].dtype == torch.long and b["targets"]["cut"].shape == (B, Nb)
    sh = b["targets"]["shot"]
    assert ((sh == IGNORE) | ((sh >= 0) & (sh < b["shots"]["valid"].shape[1]))).all()
    model = EditMixPlanner(_tiny())
    out = model(b["music"], b["shots"])
    loss, _ = planner_loss(out, b["targets"], b["beat_valid"])
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.skipif(not (DATA / "r1" / "transitions.parquet").exists(), reason="R1 not built")
def test_planner_loader_r1_cues():
    from omnimix.data.datasets import PlannerDataset, collate_planner
    ds = PlannerDataset("r1", "train")
    b = collate_planner([ds[0], ds[min(1, len(ds) - 1)]])
    assert b["targets"]["cue"].shape[-1] == 2 and (b["targets"]["cue"].sum((1, 2)) == 2).all()


@pytest.mark.skipif(not (DATA / "r7" / "synth.parquet").exists(), reason="R7 not built")
def test_coupler_loader_synth_forward_backward():
    from omnimix.data.datasets import CouplerDataset, CouplerFrontEnd, collate_coupler
    ds = CouplerDataset("synth", "train")
    b = collate_coupler([ds[i] for i in range(min(3, len(ds)))])
    B = b["kind"].shape[0]
    assert b["targets"]["automation"].shape == (B, 1, 2, len(STEMS), len(MIX_CONTROLS), 64)
    assert b["targets"]["fx"].shape == (B, 1, len(FX_CONTROLS), 64)
    cfg = _tiny()
    front, cp = CouplerFrontEnd(cfg), TransitionCoupler(cfg)
    ev = front(b)
    assert ev["audio_ctx"].shape[:3] == (B, 1, 32) and ev["video_ctx"].shape[:3] == (B, 1, 6)
    out = cp(ev)
    tg = {k: v for k, v in b["targets"].items() if k != "label"}
    loss, parts = coupler_loss(out, tg, b["valid"])
    loss.backward()
    assert torch.isfinite(loss) and "automation" in parts


@pytest.mark.skipif(not (DATA / "r7" / "real.parquet").exists(), reason="R7 real not built")
def test_coupler_loader_real_labels():
    import pandas as pd
    df = pd.read_parquet(DATA / "r7" / "real.parquet")
    assert set(df.label.unique()) <= {0, 1} and (df[df.label == 0].neg_kind != "none").all()
    shift = df[df.neg_kind == "shift"].offset_beats.abs()
    assert shift.between(1, 4).all()


@pytest.mark.skipif(not (DATA / "r3" / "train.json").exists(), reason="R3 not built")
def test_r3_ace_format_and_ranges():
    import soundfile as sf
    for split in ("train", "val"):
        f = DATA / "r3" / f"{split}.json"
        if not f.exists():
            continue
        samples = json.loads(f.read_text())["samples"]
        for s in samples:
            assert s["lyrics"] == "[Instrumental]" and s["is_instrumental"] is True
            assert {"audio_path", "caption", "bpm", "keyscale", "timesignature", "duration"} <= set(s)
            assert 0.94 <= s["tempo_factor"] <= 1.06 and abs(s["key_shift"]) <= 2
            assert 0 <= s["repaint_start_s"] < s["repaint_end_s"] <= s["duration"] + 1e-3
        for s in samples[:5]:
            y, sr = sf.read(s["audio_path"], dtype="float32", always_2d=True)
            assert y.shape[1] == 2 and np.abs(y).max() < 1.0


@pytest.mark.skipif(not (ROOT / "results" / "T04_r1_rerender" / "metrics.json").exists(), reason="no re-render check")
def test_r1_rerender_check_passed():
    m = json.loads((ROOT / "results" / "T04_r1_rerender" / "metrics.json").read_text())
    assert m["passed"] and m["max_abs_diff"] <= 1e-4
