"""CPU tests for scripts/eval_audio.py: DSP crossfade + bass swap, low_collision_db, bootstrap, pair selection."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SR = 44_100  # Hz
BPM = 120.0
BAR_S = 240.0 / BPM  # s
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_audio.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("eval_audio_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ea() -> ModuleType:
    return _load()


def _deck(n_bars: int, bass_hz: float, click_hz: float, seed: int) -> np.ndarray:
    """(2, n) synthetic deck at 120 BPM: a constant sine bass + one short high click per beat (float32)."""
    n = int(round(n_bars * BAR_S * SR))
    t = np.arange(n) / SR
    x = 0.4 * np.sin(2 * np.pi * bass_hz * t)
    beat = int(round(60.0 / BPM * SR))
    click = 0.3 * np.sin(2 * np.pi * click_hz * np.arange(400) / SR) * np.hanning(400)
    for i in range(0, n - 400, beat):
        x[i:i + 400] += click
    x += 0.001 * np.random.default_rng(seed).standard_normal(n)
    return np.stack([x, x]).astype(np.float32)


def _preview(ea: ModuleType, bass_swap: bool, bars: int = 8, ctx_bars: int = 4) -> tuple:
    a = _deck(ctx_bars + bars, 60.0, 3000.0, 0)
    b = _deck(bars + ctx_bars, 60.0, 5000.0, 1)
    n_ctx_a = int(round(ctx_bars * BAR_S * SR))
    n_body = int(round(bars * BAR_S * SR))
    tail_a, a_body = a[:, :n_ctx_a], a[:, n_ctx_a:]
    b_body, head_b = b[:, :n_body], b[:, n_body:]
    tr = ea.dsp_transition(a_body, b_body, SR, n_body, bars, bass_swap=bass_swap)
    y = np.concatenate([tail_a, tr, head_b], axis=1)
    s0 = n_ctx_a / SR
    return y, tr, s0, s0 + n_body / SR, a_body, b_body


def test_dsp_crossfade_shape_and_endpoints(ea: ModuleType) -> None:
    y, tr, s0, s1, a_body, b_body = _preview(ea, bass_swap=False)
    assert tr.shape == a_body.shape and tr.dtype == np.float32 and np.isfinite(tr).all()
    k = 2000  # first/last samples: A only at the start, B only at the end (equal-power gains)
    assert np.allclose(tr[:, :k], a_body[:, :k], atol=2e-3)
    assert np.allclose(tr[:, -k:], b_body[:, -k:], atol=2e-3)


def test_bass_swap_lowers_low_collision(ea: ModuleType) -> None:
    y0, _, s0, s1, _, _ = _preview(ea, bass_swap=False)
    y1, _, _, _, _, _ = _preview(ea, bass_swap=True)
    no_swap = ea.low_collision_db(y0, SR, s0, s1)
    swap = ea.low_collision_db(y1, SR, s0, s1)
    assert math.isfinite(no_swap) and math.isfinite(swap)
    assert no_swap > 1.0  # in-phase basses summed under an equal-power fade: ~ +2 dB build-up
    assert swap < 0.0  # one bass at a time
    assert no_swap > swap + 1.5


def test_low_collision_db_zero_for_steady_bass(ea: ModuleType) -> None:
    x = _deck(12, 60.0, 3000.0, 2)
    assert abs(ea.low_collision_db(x, SR, 8.0, 16.0)) < 0.3
    assert math.isnan(ea.low_collision_db(np.zeros((2, SR * 20), np.float32), SR, 8.0, 12.0))


def test_bootstrap_and_pairs_deterministic(ea: ModuleType) -> None:
    b1 = ea.bootstrap_ci([1.0, 2.0, 3.0, float("nan")])
    b2 = ea.bootstrap_ci([1.0, 2.0, 3.0])
    assert b1 == b2 and b1["n"] == 3 and abs(b1["mean"] - 2.0) < 1e-12
    assert b1["ci95"][0] <= 2.0 <= b1["ci95"][1]
    assert ea.bootstrap_ci([])["mean"] is None
    tr = ["t1", "t2", "t3", "t4"]
    p = ea.select_pairs(tr, 5, 0)
    assert p == ea.select_pairs(list(reversed(tr)), 5, 0)
    assert len(p) == len(set(p)) == 5 and all(a != b for a, b in p)
