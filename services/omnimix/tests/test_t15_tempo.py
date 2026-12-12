"""T15: robust beat-grid fit (omnimix.tempo) and fitted-grid deck-B windows (pipeline.mix)."""
import numpy as np
import pytest

from omnimix.tempo import fit_beat_grid, on_grid_share, segment_grid, track_bpm


def _beats(bpm: float, n: int, seed: int, jitter_s: float = 0.004, quant_s: float = 0.02, p_miss: float = 0.05,
           p_extra: float = 0.03, t0: float = 0.37) -> np.ndarray:
    """Synthetic tracker beats: true grid + Gaussian jitter, missed and extra beats, 20 ms frame quantisation."""
    rng = np.random.default_rng(seed)
    per = 60.0 / bpm
    t = t0 + per * np.arange(n) + rng.normal(0, jitter_s, n)
    t = t[rng.random(n) >= p_miss]
    extra = rng.choice(t[:-1], size=int(p_extra * n), replace=False) + per * rng.uniform(0.3, 0.7, int(p_extra * n))
    t = np.sort(np.r_[t, extra])
    return np.round(t / quant_s) * quant_s


@pytest.mark.parametrize("bpm,seed", [(124.0, 0), (128.0, 1), (126.3, 2), (174.0, 3), (95.5, 4)])
def test_period_error_below_0p1_percent(bpm: float, seed: int) -> None:
    t = _beats(bpm, 400, seed)
    g = fit_beat_grid(t)
    assert abs(g.period_s - 60.0 / bpm) / (60.0 / bpm) < 1e-3
    assert abs(g.bpm - bpm) / bpm < 1e-3
    # the old estimator is stuck on the 20 ms grid
    old = 60.0 / np.median(np.diff(t))
    assert on_grid_share([old]) == 1.0
    # phase: grid index 0 is near the first beat, and grid beats sit on the true grid
    k = np.rint(g.index(0.37))
    assert abs(g.time(k) - 0.37) < 0.01
    assert g.residual_rms_s < 0.02 and g.n_beats > 300


def test_segment_and_short_inputs() -> None:
    t = _beats(128.0, 300, 7)
    g = fit_beat_grid(t, start=t[50], end=t[90])
    assert abs(g.bpm - 128.0) / 128.0 < 3e-3
    assert abs(g.phase_s - t[50]) < 0.03
    gs = segment_grid(t, 100, 132)
    assert abs(gs.phase_s - t[100]) < 0.03 and abs(gs.bpm - 128.0) / 128.0 < 3e-3
    assert fit_beat_grid(np.array([])).period_s == 0.0
    assert fit_beat_grid(np.array([1.0])).period_s == 0.0
    assert fit_beat_grid(np.array([1.0, 1.5])).period_s == pytest.approx(0.5)
    assert track_bpm(np.array([2.0]), fallback=120.0) == 120.0
    assert len(tuple(g)) == 4


def test_tempo_ramp_segment_tracks_local_tempo() -> None:
    per = np.r_[np.full(200, 60 / 124.0), np.full(200, 60 / 128.0)]
    t = np.round(np.r_[0.0, np.cumsum(per)] / 0.02) * 0.02
    assert abs(segment_grid(t, 300, 332).bpm - 128.0) < 0.2
    assert abs(segment_grid(t, 50, 82).bpm - 124.0) < 0.2


def test_deck_b_window_lands_b_beats_on_a_grid() -> None:
    from omnimix.pipeline.mix import deck_b_window
    ta = _beats(128.0, 300, 11, p_miss=0, p_extra=0)
    tb = _beats(124.0, 300, 12, p_miss=0, p_extra=0, t0=0.11)
    ia0, ib0, n = 120, 40, 32
    sa0 = float(ta[ia0])
    dur = float(ta[ia0 + n] - ta[ia0])
    sb0, sb1, ga, gb = deck_b_window(ta, ia0, sa0, tb, ib0, n, dur, mode="fit")
    rate = (sb1 - sb0) / dur
    assert abs(rate - 128.0 / 124.0) < 2e-3
    # B's true beat ib0 + m (time 0.11 + (ib0+m) * pB) maps to output A's true beat ia0 + m (0.37 + (ia0+m) * pA)
    pa, pb = 60 / 128.0, 60 / 124.0
    for m in (0, n):
        out_t = (0.11 + (ib0 + m) * pb - sb0) / rate
        assert abs(out_t - (0.37 + (ia0 + m) * pa - sa0)) < 0.006
    lb0, lb1, _, _ = deck_b_window(ta, ia0, sa0, tb, ib0, n, dur, mode="legacy")
    assert (lb0, lb1) == (float(tb[ib0]), float(tb[ib0 + n]))


def test_extra_first_beat_does_not_break_indexing() -> None:
    t = _beats(128.0, 200, 5, p_miss=0, p_extra=0)
    t = np.r_[t[0] - 0.5 * 60 / 128.0 + 0.01, t]          # spurious off-beat before the first true beat
    g = fit_beat_grid(t)
    assert abs(g.bpm - 128.0) / 128.0 < 1e-3 and g.n_beats >= 195
