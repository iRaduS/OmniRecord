"""CPU tests for the T03 L1 training patches (omnimix.patches.videox_l1_train) and the run summary."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "src/third_party/VideoX-Fun"))

from omnimix.patches import videox_l1_train as l1  # noqa: E402


def test_cached_t5_lookup_and_unknown(tmp_path: Path) -> None:
    """Rows come back in the first seq_len positions; unknown captions raise."""
    torch.manual_seed(0)
    e1, e2 = torch.randn(3, 8), torch.randn(1, 8)
    torch.save({"version": 1, "entries": {"a b": {"input_ids": [5, 6, 1], "emb": e1}, "": {"input_ids": [1], "emb": e2}}},
               tmp_path / "c.pt")
    enc = l1.CachedT5Encoder(str(tmp_path / "c.pt"))
    ids = torch.zeros(2, 6, dtype=torch.long)
    mask = torch.zeros(2, 6, dtype=torch.long)
    ids[0, :3] = torch.tensor([5, 6, 1]); mask[0, :3] = 1
    ids[1, :1] = 1; mask[1, :1] = 1
    out = enc(ids, attention_mask=mask)[0]
    assert out.shape == (2, 6, 8) and out.dtype == torch.float32
    assert torch.equal(out[0, :3], e1) and torch.equal(out[1, :1], e2) and out[0, 3:].abs().sum() == 0
    ids[0, 0] = 7
    with pytest.raises(KeyError):
        enc(ids, attention_mask=mask)


def test_bridge_masks_keep_exactly_first_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With p=1 every video mask keeps exactly frames 0 and -1; stats are logged per call."""
    pytest.importorskip("videox_fun")
    import videox_fun.data as vdata
    import videox_fun.data.utils as vutils
    monkeypatch.setenv("OMX_LOG_DIR", str(tmp_path))
    orig = vutils.get_random_mask
    try:
        l1.install_bridge_masks(1.0)
        for _ in range(5):
            m = vdata.get_random_mask((33, 3, 16, 24))
            assert m.shape == (33, 1, 16, 24) and m.dtype == torch.uint8
            assert m[0].max() == 0 and m[-1].max() == 0 and m[1:-1].min() == 1
        vutils.get_random_mask = orig  # install wraps whatever is current
        l1.install_bridge_masks(0.0)
        np.random.seed(0)
        m = vdata.get_random_mask((33, 3, 16, 24))
        assert m.shape == (33, 1, 16, 24)
    finally:
        vutils.get_random_mask = orig
        vdata.get_random_mask = orig
    recs = [json.loads(l) for f in (tmp_path / "mask_stats").glob("*.jsonl") for l in open(f)]
    assert sum(r["src"] == "bridge" and r["first_last_exact"] for r in recs) == 5 and len(recs) == 6
    assert sum(r["src"] == "orig" for r in recs) == 1


def test_l1_summary(tmp_path: Path) -> None:
    """Summary reads step logs and mask stats and projects steps."""
    spec = importlib.util.spec_from_file_location("l1_summary", PROJ / "scripts/v1/l1_summary.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    with open(tmp_path / "steps_rank0.jsonl", "w") as fh:
        for s in range(1, 6):
            fh.write(json.dumps({"step": s, "loss": 0.3, "step_s": None if s == 1 else 5.0, "vae_share": 0.4,
                                 "max_alloc_gib": 14.0, "max_reserved_gib": 15.0}) + "\n")
    (tmp_path / "mask_stats").mkdir()
    with open(tmp_path / "mask_stats" / "pid1.jsonl", "w") as fh:
        for i in range(10):
            fh.write(json.dumps({"src": "bridge" if i < 7 else "orig", "f": 33, "first_last_exact": i < 7}) + "\n")
    s = mod.summarise(str(tmp_path), budget_s=1000.0, ckpt_every=250, ckpt_s=0.0)
    assert s["loss_all_finite"] and s["step_s_median"] == 5.0 and s["projection"]["steps_in_budget"] == 200
    assert s["masks"]["first_last_exact_share"] == 0.7 and s["peak_mem_gib_per_rank"] == {"0": 14.0}
