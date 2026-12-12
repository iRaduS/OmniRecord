"""CPU tests for the T07 tagger (no model weights loaded)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch

from omnimix import tagger as T

ROOT = Path(__file__).resolve().parents[1]


def _train_mod():
    spec = importlib.util.spec_from_file_location("train_tagger", ROOT / "scripts/tagger/train_tagger.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


FULL = {"scene": "crowd", "tod": "night", "camera": "handheld", "performer": False, "crowd": True,
        "energy": "high", "pyro": False, "lasers": True, "confetti": False, "blur": False,
        "overexposed": False, "shake": True}


def test_parse_tags_valid_and_normalised() -> None:
    txt = "```json\n" + json.dumps({**FULL, "lasers": "yes", "scene": "Crowd "}) + "\n```"
    tags, ok = T.parse_tags(txt)
    assert ok and tags["lasers"] is True and tags["scene"] == "crowd"


def test_parse_tags_invalid_and_partial() -> None:
    assert T.parse_tags("no json here") == ({}, False)
    assert T.parse_tags('{"scene": "crowd",') == ({}, False)
    tags, ok = T.parse_tags(json.dumps({"scene": "moon", "tod": "day"}))
    assert not ok and tags == {"tod": "day"}


def test_tags_to_json_roundtrip() -> None:
    s = T.tags_to_json(FULL)
    assert " " not in s and T.parse_tags(s) == (FULL, True)


def test_build_target_masks_only_disagreed_values() -> None:
    tt = _train_mod()
    r = {"agreed": {"scene": "crowd", "pyro": False}, "qwen": FULL, "siglip": {**FULL, "scene": "stage"}}
    tgt, masked = tt.build_target(r)
    assert json.loads(tgt) == FULL and tgt == T.tags_to_json(FULL)
    vals = [tgt[a:b] for a, b in masked]
    assert len(masked) == len(T.FIELDS) - 2 and "crowd" not in vals and "night" in vals and "false" in vals


def test_collate_and_lr() -> None:
    tt = _train_mod()
    b = [{"input_ids": torch.arange(5), "labels": torch.arange(5), "pixel_values_videos": torch.zeros(4, 3),
          "video_grid_thw": torch.tensor([[1, 2, 2]])},
         {"input_ids": torch.arange(3), "labels": torch.arange(3), "pixel_values_videos": torch.zeros(4, 3),
          "video_grid_thw": torch.tensor([[1, 2, 2]])}]
    c = tt.collate(b, pad_id=0)
    assert c["input_ids"].shape == (2, 5) and c["labels"][1, :2].eq(-100).all() and c["attention_mask"].sum() == 8
    assert c["input_ids"][1, 2:].tolist() == [0, 1, 2]
    assert c["pixel_values_videos"].shape == (8, 3) and c["video_grid_thw"].shape == (2, 3)
    assert abs(tt.lr_at(0, 100, 1e-4, 10) - 1e-5) < 1e-12 and abs(tt.lr_at(100, 100, 1e-4, 10) - 1e-5) < 1e-12


def test_find_lora_prefers_final(tmp_path: Path) -> None:
    for d in ("checkpoint-200", "checkpoint-400", "final"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "adapter_model.safetensors").write_bytes(b"x")
    assert T.find_lora(tmp_path).name == "final"
    (tmp_path / "final" / "adapter_model.safetensors").unlink()
    assert T.find_lora(tmp_path).name == "checkpoint-400"


def test_tag_clips_rejects_bad_mode() -> None:
    try:
        T.tag_clips([], mode="nope")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_tail_loss_matches_full_loss() -> None:
    tt = _train_mod()
    torch.manual_seed(0)
    V = 11

    class Toy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(V, V)

        def forward(self, input_ids, attention_mask=None, logits_to_keep=0, use_cache=False, **kw):
            lg = self.emb(input_ids)
            return type("O", (), {"logits": lg[:, -logits_to_keep:] if logits_to_keep else lg})()

    ids = torch.randint(0, V, (2, 9))
    lab = torch.full_like(ids, -100)
    lab[0, 6:] = ids[0, 6:]
    lab[1, 4:] = ids[1, 4:]
    lab[1, 5] = -100
    m = Toy()
    full = m(ids).logits
    ref = torch.nn.functional.cross_entropy(full[:, :-1].reshape(-1, V), lab[:, 1:].reshape(-1), ignore_index=-100)
    got = tt.tail_loss(m, {"input_ids": ids, "labels": lab, "attention_mask": torch.ones_like(ids)})
    assert torch.allclose(ref, got)
