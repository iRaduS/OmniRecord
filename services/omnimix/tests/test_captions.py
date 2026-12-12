"""Tests for omnimix.captions (T03): fixed template, bounded vocabulary, determinism."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from omnimix import captions as C

PROJ = Path(__file__).resolve().parents[1]


def test_vocab_keys() -> None:
    assert list(C.SCENES) == ["crowd", "stage", "dj_booth", "closeup_performer", "drone_aerial", "pyro",
                              "lasers_lights", "confetti", "backstage", "landscape"]
    assert list(C.TIMES) == ["day", "sunset", "night"]
    assert list(C.CAMERAS) == ["handheld", "gimbal", "drone", "static"]
    assert list(C.TRANSITIONS) == ["dissolve", "fade", "flash", "whip"]
    for vocab in (C.SCENES, C.TIMES, C.CAMERAS):
        for phrase, prompts in vocab.values():
            assert phrase and len(prompts) >= 2


def test_unique_count_and_trigger() -> None:
    caps = C.all_captions()
    assert len(caps) == 600
    assert len(set(caps)) == 600 <= 1000
    assert all(c.startswith(C.TRIGGER + ", ") for c in caps)


def test_deterministic_and_bridge_identical() -> None:
    a = C.build_caption("crowd", "night", "handheld", "")
    assert a == C.build_caption("crowd", "night", "handheld")
    assert a == "omx festival footage, a dense crowd dancing with raised hands, at night, handheld camera"
    b = C.build_caption("pyro", "sunset", "drone", "whip")
    assert b.endswith(", whip pan transition")
    assert C.bridge_prompt("pyro", "sunset", "drone", "whip") == b
    assert C.all_captions() == C.all_captions()


def test_unknown_keys_raise() -> None:
    with pytest.raises(KeyError):
        C.build_caption("nope", "day", "static")
    with pytest.raises(KeyError):
        C.build_caption("crowd", "day", "static", "wipe")


def test_negative_prompt_verbatim() -> None:
    src = PROJ / "src/third_party/VideoX-Fun/examples/wan2.2_fun/predict_i2v_5b.py"
    if not src.exists():
        pytest.skip("VideoX-Fun not present")
    tree = ast.parse(src.read_text(encoding="utf-8"))
    vals = [n.value.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "negative_prompt" for t in n.targets)
            and isinstance(n.value, ast.Constant)]
    assert C.NEGATIVE_PROMPT in vals
