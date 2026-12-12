"""CPU-only tests of omnimix.data.music_analysis (synthetic inputs, no models)."""
import numpy as np

from omnimix.data import music_analysis as ma

CONTRACT_KEYS = {"version", "src_path", "duration_s", "beats", "downbeats", "beat_in_bar", "bar_idx",
                 "bar_in_phrase", "phrase_phase", "bpm", "ibi", "key_idx", "key_conf", "key_margin",
                 "key_method", "lufs", "energy", "rms_db", "bands_db", "onset", "section", "phrase_beats",
                 "phrase_level", "phrase_delta_db", "cue_beats", "cue_kind", "cue_score", "drop_beats",
                 "mert", "mert_frames", "mert_layer", "frac_4beat_bars"}


def _cpu(dur_s: float, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = 1 + int(dur_s * ma.FEAT_SR) // ma.HOP
    t = np.arange(n) * ma.HOP / ma.FEAT_SR
    loud = np.where((t > 64) & (t < 128), 1.0, 0.02)  # loud "drop" on bars 32..63 (phrase grid)
    band = np.stack([loud * 0.5, 0.05 + 0 * t, 0.01 + 0 * t], 1).astype(np.float32)
    band *= rng.uniform(0.9, 1.1, band.shape).astype(np.float32)
    return {"duration_s": dur_s, "lufs": -9.0, "key": (9, 0.7, 0.05), "onset": rng.random(n).astype(np.float32),
            "pow": band.sum(1), "band_pow": band, "cen_num": (band.sum(1) * 1500).astype(np.float32),
            "cen_den": band.sum(1)}


def test_regularise_switch_and_stats():
    raw = np.array([i for i in range(200) if (i < 120 and i % 4 == 1) or (i >= 122 and i % 4 == 3)])
    g = ma.regularise_downbeats(200, raw)
    assert g[0] == 1 and set(g[g < 118] % 4) == {1} and set(g[g >= 123] % 4) == {3}
    beats = np.arange(200) * 0.5
    db, bib, bar, st = ma.bar_grid(beats, beats[raw] + 0.01)
    assert st["downbeat_phase_agreement"] == 1.0 and st["frac_4beat_bars"] > 0.95
    assert bib[0] == 3 and bar[0] == -1 and bib[1] == 0 and bar[1] == 0 and bib.max() <= 3


def test_assemble_contract_and_roundtrip(tmp_path):
    dur = 180.0
    beats = np.arange(0.25, dur - 0.5, 0.5)  # 120 BPM
    downbeats = beats[::4]
    frames = np.random.default_rng(1).standard_normal((int(dur * 25), 1024)).astype(np.float16)
    d = ma.assemble("data/raw/a1/x.mp3", _cpu(dur), beats, downbeats, frames, keep_frames=True)
    assert CONTRACT_KEYS <= set(d) and not ma.check_npz(d)
    assert abs(float(d["bpm"]) - 120.0) < 1e-6 and float(d["frac_4beat_bars"]) == 1.0
    assert d["mert"].shape == (len(beats), 1024) and len(d["drop_beats"]) >= 1
    assert d["cue_beats"][0] == 0 and d["cue_kind"][0] == 0
    p = tmp_path / "x.npz"
    ma.write_npz(p, d)
    with np.load(p, allow_pickle=False) as z:
        r = ma.restructure({k: z[k] for k in z.files})
    np.testing.assert_array_equal(r["section"], d["section"])
    np.testing.assert_array_equal(r["cue_beats"], d["cue_beats"])


def test_assemble_no_beats():
    d = ma.assemble("x", _cpu(40.0), np.zeros(0), np.zeros(0), np.zeros((1000, 1024), np.float16), False)
    assert d["mert"].shape == (0, 1024) and len(d["section"]) == 0 and not ma.check_npz(d)
