"""T12: class-balanced / focal vtrans loss, macro-F1, bridge end blend, ACE v2 promotion record (CPU only)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from omnimix.core import IGNORE
from omnimix import t12


def test_balanced_weights_mean_one_per_sample():
    counts = np.array([900, 0, 90, 10, 0, 0, 0, 0])
    w = t12.balanced_weights(counts).numpy()
    assert w[1] == 1.0 and w[4] == 1.0                      # absent classes
    assert np.isclose((w * counts).sum() / counts.sum(), 1.0)
    assert w[3] > w[2] > w[0]


def test_vtrans_loss_modes_reduce_to_ce():
    g = torch.Generator().manual_seed(0)
    lg = torch.randn(2, 5, 8, generator=g)
    y = torch.randint(0, 8, (2, 5), generator=g)
    y[0, 0] = IGNORE
    ce = F.cross_entropy(lg.reshape(-1, 8), y.reshape(-1), ignore_index=IGNORE)
    assert torch.allclose(t12.vtrans_loss(lg, y, "ce"), ce)
    assert torch.allclose(t12.vtrans_loss(lg, y, "balanced", torch.ones(8)), ce, atol=1e-6)
    assert torch.allclose(t12.vtrans_loss(lg, y, "focal", None, gamma=0.0), ce, atol=1e-6)
    assert t12.vtrans_loss(lg, y, "focal", torch.rand(8) + 0.5, gamma=2.0) < ce
    assert float(t12.vtrans_loss(lg, torch.full_like(y, IGNORE), "focal")) == 0.0


def test_planner_loss_t12_ce_matches_core():
    from omnimix.core import planner_loss
    g = torch.Generator().manual_seed(1)
    out = {"vtrans_logits": torch.randn(2, 6, 8, generator=g), "cut_logits": torch.randn(2, 6, generator=g)}
    tgt = {"vtrans": torch.randint(0, 8, (2, 6), generator=g), "cut": (torch.rand(2, 6, generator=g) > 0.5).float()}
    bv = torch.ones(2, 6, dtype=torch.bool)
    a, _ = planner_loss(out, tgt, bv)
    b, _ = t12.planner_loss_t12(out, tgt, bv, mode="ce")
    assert torch.allclose(a, b)
    w = t12.balanced_weights(np.array([10, 1, 1, 1, 1, 1, 1, 1]))
    c, L = t12.planner_loss_t12(out, tgt, bv, mode="balanced", weights=w)
    assert torch.isfinite(c) and torch.allclose(L["vtrans"], t12.vtrans_loss(out["vtrans_logits"], tgt["vtrans"], "balanced", w))


def test_macro_f1():
    r = t12.macro_f1([0, 0, 0, 2], [0, 0, 2, 2])
    assert r["labels"] == ["hard_cut", "dissolve"]
    assert np.isclose(r["per_class"]["hard_cut"]["f1"], 0.8) and np.isclose(r["per_class"]["dissolve"]["f1"], 2 / 3)
    assert np.isclose(r["macro_f1"], (0.8 + 2 / 3) / 2)
    assert r["confusion"][0][2] == 1


def test_end_blend():
    fr = np.zeros((6, 4, 4, 3), np.uint8)
    tg = np.full((4, 4, 3), 255, np.uint8)
    assert t12.end_blend(fr, tg, 0) is fr
    out = t12.end_blend(fr, tg, 2)
    assert out.dtype == np.uint8 and out.shape == fr.shape
    assert (out[:4] == 0).all()
    assert out[4, 0, 0, 0] == 85 and out[5, 0, 0, 0] == 170     # weights 1/3, 2/3
    assert t12.end_blend(fr.astype(np.float32) / 255, tg.astype(np.float32) / 255, 10).shape == fr.shape


def test_ace_promotion_record(tmp_path):
    from omnimix import ace_promotion as ap
    ck = tmp_path / "best"
    ck.mkdir()
    (ck / "lora.safetensors").write_bytes(b"x" * 10)
    rec = tmp_path / "promo.json"
    rec.write_text(json.dumps({"promote": True, "v2_ckpt": str(ck), "v2_sig": ap.file_sig(ck)}))
    assert ap.promoted_v2(rec) == ck
    rec.write_text(json.dumps({"promote": False, "v2_ckpt": str(ck), "v2_sig": ap.file_sig(ck)}))
    assert ap.promoted_v2(rec) is None
    rec.write_text(json.dumps({"promote": True, "v2_ckpt": str(ck), "v2_sig": {"size": 11, "mtime": 0}}))
    assert ap.promoted_v2(rec) is None                       # evaluated file changed -> no promotion
    assert ap.promoted_v2(tmp_path / "missing.json") is None


def test_resolve_run_prefers_best(tmp_path):
    from omnimix.ace_promotion import resolve_run
    assert resolve_run(tmp_path) is None
    for name in ("ckpt_000012", "ckpt_000024"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "lora.safetensors").write_bytes(b"x")
        (tmp_path / name / "DONE").write_text("")
    assert resolve_run(tmp_path).name == "ckpt_000024"
    (tmp_path / "best").mkdir()
    (tmp_path / "best" / "lora.safetensors").write_bytes(b"x")
    assert resolve_run(tmp_path).name == "best"


def test_render_help_has_end_blend():
    r = subprocess.run([sys.executable, "-m", "omnimix.pipeline.cli", "render", "--help"], capture_output=True,
                       text=True, timeout=120, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if r.returncode != 0 and "No module named" in r.stderr:
        pytest.skip("pipeline CLI module not runnable as -m")
    assert r.returncode == 0, r.stderr[-500:]
    assert "--bridge-end-blend" in r.stdout


@pytest.mark.parametrize("n", [0, 4])
def test_render_video_end_blend(tmp_path, monkeypatch, n):
    """render_video with a generated bridge: the blend is applied (n > 0) and recorded; frames are encoded."""
    from omnimix.pipeline import render as rnd
    from omnimix.pipeline.common import RunLog
    H, W = rnd.OUT_H, rnd.OUT_W
    seen = {}

    def fake_shot(sh, proxy, lo, hi):
        return np.full((max(hi - lo, 0), H, W, 3), sh["val"], np.uint8)

    def fake_bridge(mp4, k):
        return np.zeros((k, H, W, 3), np.uint8)

    orig = t12.end_blend

    def spy(frames, target, k):
        out = orig(frames, target, k)
        seen["last"], seen["target"] = int(out[-1, 0, 0, 0]), int(target[0, 0, 0])
        return out

    monkeypatch.setattr(rnd, "_shot_frames", fake_shot)
    monkeypatch.setattr(rnd, "load_bridge_frames", fake_bridge)
    monkeypatch.setattr(t12, "end_blend", spy)
    tl = {"n_frames": 24, "shots": [{"path": "a", "F0": 0, "F1": 12, "val": 50}, {"path": "b", "F0": 12, "F1": 24, "val": 200}],
          "cuts": [{"index": 0, "a": 3, "b": 3, "D": 6, "render": "generated", "type": "generated_bridge"}]}
    info = rnd.render_video({}, tl, [], {0: {"mp4": "x.mp4"}}, tmp_path / "v.mp4", RunLog(None, echo=False),
                            end_blend=n)
    assert info["frames_written"] == 24 and (tmp_path / "v.mp4").exists()
    cut = info["cuts"][0]
    if n:
        assert cut.get("end_blend") == 4 and seen["target"] == 200 and seen["last"] == 160   # 4/5 of the way
    else:
        assert "end_blend" not in cut and not seen
