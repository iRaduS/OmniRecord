"""CPU tests for the R4/R5 builders (``omnimix.data.r4_r5``); < 20 s."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from omnimix.core import IGNORE, SECTIONS, SHOT_TYPES, VIDEO_TRANSITIONS
from omnimix.data import r4_r5 as R

PROJ = Path(__file__).resolve().parents[1]


def _grid(n: int = 64, ibi: float = 0.5, t0: float = 1.0) -> np.ndarray:
    return t0 + ibi * np.arange(n, dtype=np.float64)


def test_nearest_beat_and_offsets() -> None:
    beats = _grid()
    idx, off = R.nearest_beat(beats, np.array([0.0, 1.02, 1.30, 1.24, 100.0]))
    assert idx.tolist() == [0, 0, 1, 0, 63]
    np.testing.assert_allclose(off[:4], [-1.0, 0.02, -0.2, 0.24], atol=1e-9)
    assert R.on_beat(off).tolist() == [False, True, False, False, False]


def test_chance_rate_and_frac_position() -> None:
    assert R.chance_on_beat_rate(np.array([0.5, 0.5])) == pytest.approx(0.28)
    assert R.chance_on_beat_rate(np.array([0.1])) == 1.0
    pos = R.frac_beat_position(_grid(), np.array([0.5, 1.25, 33.0]))
    np.testing.assert_allclose(pos, [-1.0, 0.5, 64.0])


def test_vtrans_mapping() -> None:
    assert R.vtrans_index("hard", "") == VIDEO_TRANSITIONS.index("hard_cut")
    assert R.vtrans_index("gradual", "fade") == VIDEO_TRANSITIONS.index("dissolve")
    assert R.vtrans_index("gradual", "whip") == VIDEO_TRANSITIONS.index("whip_pan")
    assert R.vtrans_index("gradual", "flash") == VIDEO_TRANSITIONS.index("flash")
    assert R.vtrans_index("gradual", "weird") == VIDEO_TRANSITIONS.index("dissolve")


def _toy_edit() -> tuple:
    beats = _grid(40)  # 1.0 .. 20.5 s
    nb = len(beats)
    ana = {"beats": beats, "downbeats": beats[::4], "beat_in_bar": (np.arange(nb) % 4).astype(np.int8),
           "bar_in_phrase": ((np.arange(nb) // 4) % 8).astype(np.int8),
           "section": np.full(nb, SECTIONS.index("drop"), np.int8),
           "rms_db": np.linspace(-30, -6, nb).astype(np.float32), "drop_beats": np.array([16]),
           "ibi": R.local_ibi(beats), "bpm": 120.0}
    sj = {"video_id": "v", "split": "train", "src": {"duration": 12.0},
          "shots": [{"shot_id": f"v#s{i:03d}", "usable": u, "why": w}
                    for i, (u, w) in enumerate([(True, ""), (False, "short"), (True, ""), (False, "black")])],
          "transitions": [{"kind": "hard", "subtype": "", "start_f": 72, "end_f": 72, "center_s": 3.0},
                          {"kind": "gradual", "subtype": "fade", "start_f": 120, "end_f": 131, "center_s": 5.6},
                          {"kind": "hard", "subtype": "", "start_f": 216, "end_f": 216, "center_s": 9.0}]}
    return sj, ana


def test_cut_rows_seq_and_stats() -> None:
    sj, ana = _toy_edit()
    cuts = R.cut_grammar_rows(sj, ana)
    assert cuts["nearest_beat"].tolist() == [4, 9, 16]
    assert cuts["on_beat_70ms"].tolist() == [True, False, True]
    assert cuts["drop_dist_beats"].tolist() == [-12.0, -7.0, 0.0]
    assert cuts["music_ok"].all()
    np.testing.assert_allclose(cuts["prev_shot_len_beats"].to_numpy(), [6.0, 5.2, 6.8])
    seq = R.build_seq(sj, ana, cuts)
    assert seq["cut"].dtype == np.uint8 and seq["cut"].sum() == 3
    assert seq["vtrans"][9] == VIDEO_TRANSITIONS.index("dissolve")
    assert np.all((seq["cut"] == 1) == (seq["vtrans"] != IGNORE))
    # mid-beat sampling: shot 0 until beat 3, shot 1 (unusable -> IGNORE) from cut beat 4 ...
    assert seq["shot"][3] == 0 and seq["shot"][4] == IGNORE and seq["shot_all"][4] == 1
    assert seq["shot"][9] == 2 and seq["shot"][16] == IGNORE  # black shot
    assert np.all(seq["shot"][23:] == IGNORE)  # after the video end (12 s)
    st = R.edit_stats_row(cuts, sj, ana)
    assert st["n_cuts"] == 3 and st["n_gradual"] == 1
    assert st["cut_on_beat_rate_70ms"] == pytest.approx(2 / 3)
    assert st["gradual_within_2bars_of_drop_rate"] == 1.0


def test_chunks_and_pool() -> None:
    assert R.chunk_ranges(0, 100) == [(0, 100)]
    ch = R.chunk_ranges(10, 600)
    assert ch[0] == (10, 266) and ch[-1][1] == 600 and all(b - a == 256 for a, b in ch)
    assert R.chunk_ranges(0, 20) == []
    rng = np.random.default_rng(0)
    pool = R.build_real_pool([5, 6], [5, 7, 8, 9], [100, 101], list(range(200, 400)), rng, pool_size=20)
    assert len(pool) == 20 and len(set(pool.tolist())) == 20 and pool.dtype == np.int32
    assert {5, 6, 100, 101} <= set(pool.tolist())


def test_degradation_deterministic_and_quality() -> None:
    rng = np.random.default_rng(1)
    img = (rng.random((90, 160, 3)) * 255).astype(np.uint8)
    for kind in R.DEGRADATIONS:
        a, pa = R.degrade(img, kind, "x#s001")
        b, pb = R.degrade(img, kind, "x#s001")
        c, pc = R.degrade(img, kind, "x#s002")
        assert np.array_equal(a, b) and pa == pb and pa["seed"] != pc["seed"]
        assert a.dtype == np.uint8 and a.ndim == 3
    ph, _ = R.degrade(img, "phone", "x#s001")
    assert ph.shape[1] < ph.shape[0]  # 9:16 portrait crop
    q = R.quality_features(img)
    assert 0.0 < q["q_blur"] <= 1.0 and 0.0 <= q["q_exposure"] <= 1.0 and q["q_noise"] > 0.0
    flat = np.full((90, 160, 3), 128, np.uint8)
    assert R.quality_features(flat)["q_blur"] == 1.0 and R.quality_features(flat)["q_noise"] == 0.0
    assert R.to_siglip_u8(img).shape == (384, 384, 3)


def test_rule_based_edit() -> None:
    sec = np.array([SECTIONS.index("build")] * 16 + [SECTIONS.index("drop")] * 32 + [SECTIONS.index("break")] * 32)
    types = np.array([i % len(SHOT_TYPES) for i in range(64)])
    cut, shot, vt = R.rule_based_edit(sec, [16], types, np.linspace(0, 1, 64), np.random.default_rng(0))
    ep = {"pool": np.arange(64, dtype=np.int32), "cut": cut, "shot": shot, "vtrans": vt}
    R.check_episode(ep)
    assert cut[0] == 0 and cut[16] == 1 and vt[16] == VIDEO_TRANSITIONS.index("flash")
    assert np.all(np.diff(np.flatnonzero(cut[16:48])) <= 2 + 0)  # drops cut every 2 beats
    assert set(vt[48:][cut[48:] == 1].tolist()) <= {VIDEO_TRANSITIONS.index("dissolve")}
    assert np.all(shot != IGNORE)
    # no shot reused within 16 beats of leaving the screen
    last: dict = {}
    for b in np.flatnonzero(cut):
        s = int(shot[b])
        assert s not in last or b - last[s] >= 16
        last[int(shot[b - 1])] = b - 1


def test_episode_file_invariants() -> None:
    files = sorted((PROJ / "data/r5/episodes").glob("*.npz"))[:3] if (PROJ / "data/r5/episodes").exists() else []
    if not files:
        pytest.skip("no R5 episodes built yet")
    for f in files:
        with np.load(f) as z:
            R.check_episode({k: z[k] for k in ("pool", "cut", "shot", "vtrans")})


def test_save_npz_if_changed(tmp_path: Path) -> None:
    p = tmp_path / "e.npz"
    a = {"cut": np.zeros(4, np.uint8), "pool": np.arange(3, dtype=np.int32)}
    assert R.save_npz_if_changed(p, **a) is True
    assert R.save_npz_if_changed(p, **a) is False
    assert R.save_npz_if_changed(p, force=True, **a) is True
    b = {"cut": np.ones(4, np.uint8), "pool": np.arange(3, dtype=np.int32)}
    assert R.save_npz_if_changed(p, **b) is True
    with np.load(p) as z:
        assert z["cut"].sum() == 4
