"""CPU tests for ``omnimix.audio_metrics`` (fixed seeds, no GPU, < 20 s)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from omnimix.audio_metrics import (
    bpm_drift,
    lufs,
    lufs_dip,
    mrstft,
    nan_flag,
    seam_downbeat_hits,
)

SR_MR = 16000  # Hz, for the STFT tests
SR_LU = 44100  # Hz, for the loudness tests


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ mrstft
def _tone_plus_noise(n: int, sr: int, seed: int = 0) -> np.ndarray:
    t = np.arange(n) / sr
    x = 0.5 * np.sin(2 * np.pi * 440.0 * t) + 0.2 * np.sin(2 * np.pi * 1320.0 * t)
    return (x + 0.01 * _rng(seed).standard_normal(n)).astype(np.float32)


def test_mrstft_identity_is_zero() -> None:
    x = _tone_plus_noise(SR_MR, SR_MR)
    assert mrstft(x, x, SR_MR) == 0.0
    stereo = np.stack([x, 0.5 * x])
    assert mrstft(stereo, stereo, SR_MR) == 0.0


def test_mrstft_orders_distortions() -> None:
    x = _tone_plus_noise(SR_MR, SR_MR)
    rng = _rng(1)
    noise = (0.3 * rng.standard_normal(SR_MR)).astype(np.float32)
    small = x + (1e-3 * rng.standard_normal(SR_MR)).astype(np.float32)
    d_noise = mrstft(noise, x, SR_MR)
    d_small = mrstft(small, x, SR_MR)
    assert 0.0 < d_small < d_noise


def test_mrstft_trims_to_shorter_and_handles_short() -> None:
    x = _tone_plus_noise(SR_MR, SR_MR)
    assert mrstft(x, x[: SR_MR // 2], SR_MR) == 0.0
    short = x[:300]  # shorter than the largest FFT -> zero-padded
    assert mrstft(short, short, SR_MR) == 0.0
    with pytest.raises(ValueError):
        mrstft(x, x, SR_MR, fft_sizes=(512,), hops=(128, 256), wins=(512,))


# ------------------------------------------------------------------ loudness
def _stereo_noise(seconds: float, sr: int, seed: int) -> np.ndarray:
    n = int(round(seconds * sr))
    return (0.1 * _rng(seed).standard_normal((2, n))).astype(np.float32)


def test_lufs_basic() -> None:
    x = _stereo_noise(2.0, SR_LU, 0)
    val = lufs(x, SR_LU)
    assert math.isfinite(val) and -40.0 < val < 0.0
    assert math.isnan(lufs(x[:, : int(0.4 * SR_LU)], SR_LU))  # < 0.5 s
    assert lufs(np.zeros((2, SR_LU), np.float32), SR_LU) == -70.0  # silence clamps
    assert abs(lufs(x[0], SR_LU) - lufs(x[:1], SR_LU)) < 1e-6  # (N,) == (1, N)


def test_lufs_dip_quiet_bridge() -> None:
    y = _stereo_noise(12.0, SR_LU, 2)
    gain = 10.0 ** (-10.0 / 20.0)  # -10 dB
    y[:, 4 * SR_LU : 8 * SR_LU] *= gain
    out = lufs_dip(y, SR_LU, 4.0, 8.0, ctx_s=4.0)
    assert set(out) == {"lufs_bridge", "lufs_ctx", "lufs_dip"}
    assert out["lufs_dip"] > 3.0
    assert abs(out["lufs_dip"] - 10.0) < 1.0


def test_lufs_dip_stationary_is_zero() -> None:
    y = _stereo_noise(12.0, SR_LU, 3)
    out = lufs_dip(y, SR_LU, 4.0, 8.0)
    assert abs(out["lufs_dip"]) < 0.5


def test_lufs_dip_one_sided_context() -> None:
    y = _stereo_noise(8.0, SR_LU, 4)
    out = lufs_dip(y, SR_LU, 0.0, 4.0)  # no left context -> only right context counts
    assert math.isfinite(out["lufs_ctx"]) and abs(out["lufs_dip"]) < 0.5


# ------------------------------------------------------------------ bpm drift
def _cosine_ramp_beats(s0: float, s1: float, b0: float, b1: float) -> np.ndarray:
    """Beat times (s) whose instantaneous tempo follows a cosine ramp b0 -> b1 BPM on [s0, s1]."""
    d = s1 - s0
    t = np.linspace(s0, s1, 2_000_001)
    tau = t - s0
    # phase (beats) = integral of bpm(t)/60 dt, with bpm = b0 + (b1-b0)(1-cos(pi u))/2
    phase = (b0 * tau + (b1 - b0) * (tau / 2.0 - d / (2.0 * np.pi) * np.sin(np.pi * tau / d))) / 60.0
    k = np.arange(0, int(np.floor(phase[-1])) + 1)
    return np.interp(k, phase, t)


def test_bpm_drift_cosine_ramp_exact() -> None:
    beats = _cosine_ramp_beats(10.0, 26.0, 120.0, 126.0)
    # beats outside the window must be ignored
    beats = np.concatenate([np.arange(5.0, 10.0, 0.5) - 0.01, beats, 26.3 + np.arange(10) * 60 / 126])
    out = bpm_drift(beats, 10.0, 26.0, 120.0, 126.0, ramp="cosine")
    assert out["n_ibi"] > 20
    assert out["bpm_drift"] < 0.05
    assert 120.0 < out["bpm_measured"] < 126.0


def test_bpm_drift_constant_offset() -> None:
    beats = np.arange(0.0, 40.0, 0.5)  # 120 BPM
    out = bpm_drift(beats, 10.0, 26.0, 126.0, 126.0)
    assert abs(out["bpm_drift"] - 6.0) < 1e-6
    assert abs(out["bpm_measured"] - 120.0) < 1e-6
    lin = bpm_drift(beats, 10.0, 26.0, 120.0, 120.0, ramp="linear")
    assert lin["bpm_drift"] < 1e-6


def test_bpm_drift_octave_folding() -> None:
    beats = np.arange(0.0, 40.0, 0.25)  # 240 BPM
    out = bpm_drift(beats, 10.0, 26.0, 120.0, 120.0)
    assert out["bpm_drift"] < 1e-6
    assert abs(out["bpm_measured"] - 120.0) < 1e-6


def test_bpm_drift_too_few_beats() -> None:
    out = bpm_drift([10.5, 11.0], 10.0, 26.0, 120.0, 126.0)
    assert out["n_ibi"] == 1 and math.isnan(out["bpm_drift"]) and math.isnan(out["bpm_measured"])
    with pytest.raises(ValueError):
        bpm_drift([1.0, 2.0, 3.0], 0.0, 4.0, 120.0, 120.0, ramp="exp")


# ------------------------------------------------------------------ seam downbeats
def test_seam_downbeat_hits() -> None:
    db = np.arange(0.0, 60.0, 2.0)  # 120 BPM in 4/4 -> 2 s bars
    same = seam_downbeat_hits(db, db, 20.0, 36.0, 2.0, 2.0)
    assert same["seam_a_hit"] == 1.0 and same["seam_b_hit"] == 1.0 and same["seam_hit"] == 1.0
    assert same["n_ref_a"] == 3 and same["n_ref_b"] == 3
    shifted = seam_downbeat_hits(db + 0.2, db, 20.0, 36.0, 2.0, 2.0)
    assert shifted["seam_a_hit"] == 0.0 and shifted["seam_b_hit"] == 0.0 and shifted["seam_hit"] == 0.0
    within = seam_downbeat_hits(db + 0.05, db, 20.0, 36.0, 2.0, 2.0)
    assert within["seam_hit"] == 1.0


def test_seam_downbeat_hits_missing_reference() -> None:
    ref = np.array([18.0, 20.0, 22.0])  # nothing near seam B
    out = seam_downbeat_hits(ref, ref, 20.0, 36.0, 2.0, 2.0)
    assert out["seam_a_hit"] == 1.0 and math.isnan(out["seam_b_hit"]) and out["seam_hit"] == 1.0
    assert out["n_ref_b"] == 0
    none = seam_downbeat_hits([], [], 20.0, 36.0, 2.0, 2.0)
    assert math.isnan(none["seam_hit"])


# ------------------------------------------------------------------ nan flag / tracker import
def test_nan_flag() -> None:
    x = np.zeros((2, 100), np.float32)
    assert nan_flag(x) is False
    x[1, 5] = np.nan
    assert nan_flag(x) is True
    assert nan_flag(np.array([0.0, np.inf])) is True


def test_beat_tracker_class_exists() -> None:
    pytest.importorskip("beat_this")
    from omnimix import audio_metrics

    assert callable(getattr(audio_metrics, "BeatTracker", None))
