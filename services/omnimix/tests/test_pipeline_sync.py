"""Tests for omnimix.pipeline.sync (clip-to-master audio synchronisation), CPU only.

Masters: deterministic synthetic EDM-like tracks (128 BPM four-on-the-floor kick + claps on 2/4 +
randomly varying hats + random chord stabs, bass and melody notes, so they are periodic at the beat
level but not exactly repeating) and, if present, the first 150 s of a real track
(``data/raw/a1/ia_TFN110_1.mp3``). Clips are R8 phone captures from ``simulate_phone_capture``
(crowd noise at 3 dB SNR, 1 s RT60 reverb, AGC, hard clipping at 0.5).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

from omnimix.pipeline import sync as S

SR = S.DEFAULT_SR
ROOT = Path(__file__).resolve().parents[1]
REAL_TRACK = ROOT / "data" / "raw" / "a1" / "ia_TFN110_1.mp3"
TOL_S = 0.020  # required offset accuracy (s)


# ----------------------------------------------------------------------------------------------
# Synthetic EDM-like master
# ----------------------------------------------------------------------------------------------
def _add(y: np.ndarray, x: np.ndarray, t_s: float, sr: int) -> None:
    """Add event ``x`` to ``y`` starting at ``t_s`` seconds (truncated at the end)."""
    i = int(round(t_s * sr))
    if i >= y.size:
        return
    j = min(y.size, i + x.size)
    y[i:j] += x[: j - i]


def _tone(freq_hz: float, dur_s: float, sr: int, decay_s: float, n_harm: int = 4) -> np.ndarray:
    """Decaying harmonic tone (saw-like, ``n_harm`` partials)."""
    t = np.arange(int(dur_s * sr)) / sr
    x = sum(np.sin(2 * np.pi * freq_hz * k * t) / k for k in range(1, n_harm + 1) if freq_hz * k < 0.45 * sr)
    return x * np.exp(-t / decay_s)


def synth_edm(seed: int, dur_s: float = 120.0, sr: int = SR, bpm: float = 128.0) -> np.ndarray:
    """Deterministic EDM-like master (mono float32, peak 0.9) with non-periodic elements."""
    rng = np.random.default_rng(seed)
    n = int(dur_s * sr)
    y = np.zeros(n)
    beat = 60.0 / bpm
    six = beat / 4
    # kick: pitch sweep 150 -> 45 Hz + click; clap on beats 2 and 4
    tk = np.arange(int(0.25 * sr)) / sr
    f = 45.0 + 105.0 * np.exp(-tk / 0.03)
    kick = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-tk / 0.12)
    kick[: int(0.003 * sr)] += rng.standard_normal(int(0.003 * sr)) * 0.5
    tc = np.arange(int(0.15 * sr)) / sr
    clap = rng.standard_normal(tc.size) * np.exp(-tc / 0.04) * 0.35
    n_beats = int(dur_s / beat)
    for b in range(n_beats):
        _add(y, kick, b * beat, sr)
        if b % 2 == 1:
            _add(y, clap, b * beat, sr)
    # hats: random 16ths with random velocity, occasional open hat
    th = np.arange(int(0.12 * sr)) / sr
    for k in range(n_beats * 4):
        if rng.random() < (0.85 if k % 2 == 1 else 0.35):
            decay = 0.08 if rng.random() < 0.1 else 0.015
            hat = np.diff(rng.standard_normal(th.size + 1)) * np.exp(-th / decay) * rng.uniform(0.05, 0.2)
            _add(y, hat, k * six, sr)
    # chords (random per bar), stabs on random 16ths, bass on off-beats, melody notes
    scale = np.array([0, 2, 3, 5, 7, 8, 10])
    n_bars = n_beats // 4
    for bar in range(n_bars):
        deg = rng.integers(0, 7)
        root = 220.0 * 2 ** (scale[deg] / 12)
        chord = [root * 2 ** (scale[(deg + s) % 7] / 12 + ((deg + s) // 7)) / 2 ** (scale[deg] / 12)
                 for s in (0, 2, 4)]
        t_bar = bar * 4 * beat
        for k in range(16):
            if rng.random() < 0.3:
                stab = sum(_tone(fr, 0.3, sr, 0.08) for fr in chord) * rng.uniform(0.08, 0.18)
                _add(y, stab, t_bar + k * six, sr)
            if k % 4 == 2:
                _add(y, _tone(root / 4, 0.2, sr, 0.1, n_harm=6) * 0.25, t_bar + k * six, sr)
            if rng.random() < 0.2:
                note = 440.0 * 2 ** ((scale[rng.integers(0, 7)] + 12 * rng.integers(0, 2)) / 12)
                _add(y, _tone(note, six * rng.integers(1, 4), sr, 0.2, n_harm=2) * 0.12, t_bar + k * six, sr)
    y = y / (np.abs(y).max() + 1e-9) * 0.9
    return y.astype(np.float32)


# ----------------------------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def masters() -> Dict[str, np.ndarray]:
    """Three candidate synthetic masters (120 s each)."""
    return {f"syn{s}": synth_edm(s) for s in (1, 2, 3)}


@pytest.fixture(scope="module")
def outsider() -> np.ndarray:
    """A same-tempo synthetic track that is NOT among the candidates."""
    return synth_edm(99)


@pytest.fixture(scope="module")
def real_master() -> np.ndarray:
    """First 150 s of the real track (skips if the file or the decoder is unavailable)."""
    if not REAL_TRACK.exists():
        pytest.skip(f"real track missing: {REAL_TRACK}")
    from omnimix.data.audio_io import load_audio

    y = load_audio(REAL_TRACK, sr=SR, mono=True, duration_s=150.0)
    if y.size < 100 * SR:
        pytest.skip(f"could not decode {REAL_TRACK} (got {y.size} samples)")
    return y


POS_CASES: List[Tuple[str, float, float, int]] = [  # (master id, offset s, duration s, seed)
    ("syn1", 7.30, 12.0, 0),
    ("syn1", 61.17, 20.0, 1),
    ("syn2", 23.91, 15.0, 2),
    ("syn2", 88.04, 18.0, 3),
    ("syn3", 41.55, 16.0, 4),
    ("syn3", 100.62, 14.0, 5),
]
REAL_CASES: List[Tuple[float, float, int]] = [(12.40, 15.0, 10), (57.83, 20.0, 11), (101.26, 12.0, 12),
                                              (128.71, 18.0, 13), (80.05, 16.0, 14)]


# ----------------------------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------------------------
def test_synthetic_offset_and_track(masters: Dict[str, np.ndarray]) -> None:
    """(1a, 2) offset within 20 ms, correct master among 3, anchored, for 6 (offset, seed) cases."""
    clips = {f"c{i}": S.simulate_phone_capture(masters[m], SR, off, dur, seed=seed)
             for i, (m, off, dur, seed) in enumerate(POS_CASES)}
    for c in clips.values():
        assert c.dtype == np.float32 and np.all(np.isfinite(c)) and np.abs(c).max() <= 0.5 + 1e-6
    res = S.sync_clips(clips, masters, SR)
    report = []
    for r, (m, off, dur, seed) in zip(res, POS_CASES):
        err_ms = (r.offset_s - off) * 1e3
        report.append({"clip": r.clip, "true": m, "err_ms": round(err_ms, 2), "conf": round(r.confidence, 2),
                       "second": r.second_track, "second_conf": round(r.second_confidence, 2),
                       "drift_ppm": round(r.drift_ppm, 1)})
        assert r.track == m, report[-1]
        assert abs(err_ms) <= TOL_S * 1e3, report[-1]
        assert r.anchored, report[-1]
        assert r.confidence > r.second_confidence
        json.dumps(r.to_json())
    print("synthetic positives:", report)


def test_real_track_offset(real_master: np.ndarray, masters: Dict[str, np.ndarray]) -> None:
    """(1b) real track: offset within 20 ms for 5 captures; among 4 candidates, anchored => correct.

    The real track is strongly 2-bar looped, so most 3 dB-SNR captures are (correctly) not confident;
    the test requires the offset to be right and that no clip is anchored to a wrong track / offset.
    """
    rf = S.sync_features(real_master, SR)
    cands = dict(masters, real=real_master)
    clips = {f"r{i}": S.simulate_phone_capture(real_master, SR, off, dur, seed=seed)
             for i, (off, dur, seed) in enumerate(REAL_CASES)}
    res = S.sync_clips(clips, cands, SR)
    report = []
    for r, (cid, clip), (off, dur, seed) in zip(res, clips.items(), REAL_CASES):
        o, conf, det = S.estimate_offset(clip, None, SR, master_feats=rf)
        err_ms = (o - off) * 1e3
        report.append({"clip": cid, "err_ms": round(err_ms, 2), "conf_real": round(conf, 2),
                       "chosen": r.track, "conf": round(r.confidence, 2), "anchored": r.anchored})
        assert abs(err_ms) <= TOL_S * 1e3, report[-1]
        if r.anchored:
            assert r.track == "real" and abs(r.offset_s - off) <= TOL_S, report[-1]
    print("real positives:", report)


def test_unrelated_audio_not_anchored(masters: Dict[str, np.ndarray], outsider: np.ndarray) -> None:
    """(3) crowd noise only, a non-candidate track and silence are never anchored."""
    n = int(16.0 * SR)
    rng = np.random.default_rng(7)
    silent_master = np.zeros(int(60 * SR), dtype=np.float32)
    clips: Dict[str, np.ndarray] = {}
    for s in range(3):  # pure crowd noise through the phone chain (silent "master")
        clips[f"crowd{s}"] = S.simulate_phone_capture(silent_master, SR, 5.0, 16.0, seed=100 + s)
    for s, off in enumerate((10.0, 47.3, 83.9)):  # a different track, not among the candidates
        clips[f"other{s}"] = S.simulate_phone_capture(outsider, SR, off, 16.0, seed=200 + s)
    clips["other_clean"] = outsider[int(30 * SR):int(30 * SR) + n]
    clips["white"] = (0.1 * rng.standard_normal(n)).astype(np.float32)
    clips["silence"] = np.zeros(n, dtype=np.float32)
    clips["near_silence"] = (1e-6 * rng.standard_normal(n)).astype(np.float32)
    clips["empty"] = np.zeros(0, dtype=np.float32)
    clips["tiny"] = (0.1 * rng.standard_normal(100)).astype(np.float32)
    res = S.sync_clips(clips, masters, SR)
    confs = {r.clip: round(r.confidence, 2) for r in res}
    print("negatives:", confs)
    for r in res:
        assert not r.anchored, (r.clip, confs)
        assert r.confidence < S.DEFAULT_THRESHOLD
    by_id = {r.clip: r for r in res}
    for k in ("silence", "near_silence", "empty", "tiny"):
        assert by_id[k].track is None and by_id[k].confidence == 0.0, k


def test_long_clip_partial_overlap_and_drift(masters: Dict[str, np.ndarray]) -> None:
    """Clips longer than the master / hanging over its ends do not crash; drift sign is recovered."""
    m = masters["syn1"][: 20 * SR]
    long_clip = S.simulate_phone_capture(m, SR, -5.0, 30.0, seed=21)
    off, conf, det = S.estimate_offset(long_clip, m, SR)
    assert np.isfinite(off) and np.isfinite(conf) and conf >= 0.0
    assert abs(off - (-5.0)) <= TOL_S, (off, conf, det)
    # clip starting 4 s before the master start (75 % overlap)
    clip = S.simulate_phone_capture(masters["syn2"], SR, -4.0, 16.0, seed=22)
    off, conf, det = S.estimate_offset(clip, masters["syn2"], SR)
    assert abs(off + 4.0) <= TOL_S, (off, conf, det)
    # strong drift (2000 ppm = 40 ms over 20 s) is detected with the right sign and rough size
    clip = S.simulate_phone_capture(masters["syn3"], SR, 30.0, 20.0, seed=23, drift_ppm=2000.0)
    off, conf, det = S.estimate_offset(clip, masters["syn3"], SR)
    assert 1000.0 < det["drift_ppm"] < 3000.0, det


def test_speed_20s_clip_vs_five_5min_masters() -> None:
    """A 20 s clip vs five 5-min masters (features included) takes < 10 s on CPU."""
    base = synth_edm(5, dur_s=60.0)
    rng = np.random.default_rng(0)
    masters = {f"m{i}": np.roll(np.tile(base, 5), int(rng.integers(0, base.size))) for i in range(5)}
    clip = S.simulate_phone_capture(masters["m0"], SR, 100.0, 20.0, seed=3)
    t0 = time.perf_counter()
    res = S.sync_clips({"c": clip}, masters, SR)
    dt = time.perf_counter() - t0
    print(f"speed: {dt:.2f} s")
    assert len(res) == 1 and dt < 10.0


def test_input_validation() -> None:
    """Non-finite / bad-shape inputs raise clear errors; to_json is serialisable."""
    with pytest.raises(ValueError, match="NaN"):
        S.sync_features(np.array([0.0, np.nan] * 2000, dtype=np.float32))
    with pytest.raises(ValueError, match="mono"):
        S.sync_features(np.zeros((2, 2, 10), dtype=np.float32))
    r = S.SyncResult("a", None, 0.0, 0.0, 0.0, False, 0.0, 0.0, None, 0.0)
    assert json.loads(json.dumps(r.to_json()))["track"] is None
