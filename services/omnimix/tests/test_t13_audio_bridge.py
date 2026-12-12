"""T13: bridge loudness matching + limiter, ACE checkpoint rule, NaN fallback chain, clash/showcase policy."""
from __future__ import annotations

import csv
import logging
import types
from pathlib import Path

import numpy as np
import pytest

SR = 44_100


def _sine(f: float, amp: float, sec: float, sr: int = SR) -> np.ndarray:
    t = np.arange(int(sec * sr)) / sr
    return np.stack([amp * np.sin(2 * np.pi * f * t)] * 2).astype(np.float32)


def test_match_loudness_raises_quiet_bridge_to_context():
    from omnimix.audio_bridge import match_loudness
    from omnimix.audio_metrics import lufs
    ctx = [_sine(220, 0.3, 4.0), _sine(440, 0.3, 4.0)]
    target = float(np.mean([lufs(c, SR) for c in ctx]))
    y, info = match_loudness(_sine(330, 0.02, 6.0), ctx, SR)
    assert abs(lufs(y, SR) - target) < 0.5
    assert info["gain_db"] > 15 and abs(info["target_lufs"] - target) < 1e-6


def test_limiter_keeps_true_peak_below_ceiling():
    from omnimix.audio_bridge import match_loudness, true_peak_db
    ctx = [_sine(220, 0.95, 4.0)]
    br = _sine(330, 0.3, 6.0)
    br[:, SR:SR + 2000] *= 3.0                       # transient that would clip after the gain
    y, info = match_loudness(br, ctx, SR)
    assert np.isfinite(y).all() and y.shape == br.shape
    assert true_peak_db(y) <= -1.0 + 0.05
    assert info["tp_out_dbtp"] <= -1.0 + 0.05


def test_silent_bridge_gets_no_gain():
    from omnimix.audio_bridge import match_loudness
    y, info = match_loudness(np.zeros((2, SR * 3), np.float32), [_sine(220, 0.3, 4.0)], SR)
    assert info["gain_db"] == 0.0 and np.all(y == 0)


def test_match_flag_default_and_env(monkeypatch):
    from omnimix.audio_bridge import BridgeRequest
    z = np.zeros((2, 10), np.float32)
    assert BridgeRequest(z, z, SR, 1, 120.0, 120.0).match_loudness is True
    monkeypatch.setenv("OMX_BRIDGE_LOUDNESS_MATCH", "0")
    assert BridgeRequest(z, z, SR, 1, 120.0, 120.0).match_loudness is False


def _fake_generator(monkeypatch, outputs):
    """AudioBridgeGenerator without ACE: ``repaint`` returns the next array of ``outputs`` (48 kHz)."""
    import omnimix.ace_lora as al
    from omnimix.audio_bridge import AudioBridgeGenerator
    calls = iter(outputs)
    monkeypatch.setattr(al, "repaint", lambda *a, **k: (next(calls), {"seconds": 0.0}), raising=False)
    g = object.__new__(AudioBridgeGenerator)
    g.handler = types.SimpleNamespace(model=types.SimpleNamespace(decoder=types.SimpleNamespace(modules=lambda: [])))
    g.lora_ckpt, g.lora_error, g._tracker_device = "runs/fake_lora", None, "cpu"
    g._tracker = lambda y, sr: (np.arange(0.0, y.shape[1] / sr, 0.5), np.arange(0.0, y.shape[1] / sr, 2.0))
    return g


def test_nan_falls_back_to_base_then_dsp(monkeypatch, caplog):
    from omnimix.audio_bridge import BridgeRequest, bridge_duration_s
    req = BridgeRequest(_sine(220, 0.3, 4.0), _sine(220, 0.3, 4.0), SR, 1, 120.0, 120.0)
    n48 = int((8.0 + bridge_duration_s(1, 120.0, 120.0)) * 48_000) + 10
    nan48 = np.full((2, n48), np.nan, np.float32)
    ok48 = _sine(330, 0.1, n48 / 48_000, 48_000)
    caplog.set_level(logging.WARNING, logger="omnimix.audio_bridge")
    g = _fake_generator(monkeypatch, [nan48, ok48])
    br, row = g.generate(req, use_lora=True)
    assert row["fallback_to_base"] is True and row["lora"] is None and row["nan"] is False
    assert np.isfinite(br).all() and row["loudness_match"]["gain_db"] > 0
    assert any("base model" in r.message for r in caplog.records)
    g = _fake_generator(monkeypatch, [nan48, nan48])
    br, row = g.generate(req, use_lora=True)
    assert row["nan"] is True and np.all(br == 0)
    assert any("DSP" in r.message for r in caplog.records)


def _write_rescore(path: Path, ck: Path, arm: str, n: int, mr: float, dip: float, gt: float, n_nan: int = 0):
    st = (ck / "lora.safetensors").stat()
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["wid", "arm", "ckpt", "lora_size", "lora_mtime", "mrstft", "mrstft_raw",
                                          "lufs_dip", "gt_lufs_dip", "nan", "ok"])
        if new:
            w.writeheader()
        for i in range(n):
            bad = i < n_nan
            w.writerow({"wid": f"w{i}", "arm": arm, "ckpt": str(ck), "lora_size": st.st_size,
                        "lora_mtime": st.st_mtime, "mrstft": "" if bad else mr, "mrstft_raw": mr,
                        "lufs_dip": "" if bad else dip, "gt_lufs_dip": gt, "nan": bad, "ok": not bad})


def _ck(tmp: Path, name: str) -> Path:
    d = tmp / name
    d.mkdir()
    (d / "lora.safetensors").write_bytes(b"x" * 16)
    return d


def test_ace_choice_rule(tmp_path, monkeypatch):
    import omnimix.ace_choice as ac
    monkeypatch.setattr(ac, "V2_EVAL_FILES", (tmp_path / "none.json",))
    p = tmp_path / "rescore.csv"
    a, b = _ck(tmp_path, "a"), _ck(tmp_path, "b")
    _write_rescore(p, a, "lora", 60, 2.0, 0.7, 0.7, n_nan=1)        # lowest MR-STFT but one NaN -> out
    _write_rescore(p, b, "lora_best", 60, 2.5, 0.9, 0.7)
    rec = ac.evaluate(p)
    assert rec["decision"] == "lora_best" and rec["ckpt"] == str(b)
    assert not rec["candidates"]["lora"]["eligible"] and not rec["candidates"]["v2"]["eligible"]
    p.unlink()
    _write_rescore(p, b, "lora_best", 60, 2.5, 3.0, 0.7)            # dip error 2.3 dB > 1.5 -> out
    assert ac.evaluate(p)["decision"] == "base"
    p.unlink()
    _write_rescore(p, b, "lora_best", 40, 2.5, 0.7, 0.7)            # too few windows -> out
    assert ac.evaluate(p)["decision"] == "base"
    assert ac.evaluate(tmp_path / "missing.csv") is None


def test_ace_choice_v2_enters_when_evaluated(tmp_path, monkeypatch):
    import omnimix.ace_choice as ac
    ev = tmp_path / "T12_ace_promotion.json"
    monkeypatch.setattr(ac, "V2_EVAL_FILES", (ev,))
    p = tmp_path / "rescore.csv"
    b, v2 = _ck(tmp_path, "b"), _ck(tmp_path, "v2")
    _write_rescore(p, b, "lora_best", 60, 2.5, 0.7, 0.7)
    _write_rescore(p, v2, "v2", 60, 2.2, 0.8, 0.7)
    assert ac.evaluate(p)["decision"] == "lora_best"                # no T12 evaluation file yet
    ev.write_text("{}")
    assert ac.evaluate(p)["decision"] == "v2"
    (v2 / "lora.safetensors").write_bytes(b"y" * 32)                # file changed after the re-score -> out
    assert ac.evaluate(p)["decision"] == "lora_best"


def _edl(bpms, keys):
    tracks = [{"bpm": b, "key_idx": k} for b, k in zip(bpms, keys)]
    trs = [{"index": i, "from_track": i, "to_track": i + 1, "technique": "long_blend", "start_s": 10.0 * i,
            "end_s": 10.0 * i + 5, "audio_bridge": {"generate": False, "start_s": None, "end_s": None}}
           for i in range(len(bpms) - 1)]
    return {"tracks": tracks, "audio_transitions": trs}


def test_policy_showcase_when_no_clash():
    from omnimix.pipeline.audio_policy import apply_audio_bridge_policy
    edl = _edl([136.4, 136.4, 136.4], [0, 0, 0])
    out = apply_audio_bridge_policy(edl, "lora", "auto")
    gen = [t for t in edl["audio_transitions"] if t["audio_bridge"]["generate"]]
    assert len(gen) == 1 and gen[0].get("showcase") is True and gen[0]["technique"] == "generated_bridge"
    assert out["showcase"] == gen[0]["index"] and gen[0]["technique_planned"] == "long_blend"


def test_policy_clash_and_dsp():
    from omnimix.pipeline.audio_policy import apply_audio_bridge_policy
    edl = _edl([136.4, 120.0, 121.0], [0, 0, 0])                     # 0->1: ratio 0.88 (clash); 1->2: 0.8 %
    out = apply_audio_bridge_policy(edl, "lora", "auto")
    assert out["clash"] == [0] and out["showcase"] is None and out["bridges"] == [0]
    assert not any(t.get("showcase") for t in edl["audio_transitions"])
    edl = _edl([136.4, 136.4], [0, 0])
    out = apply_audio_bridge_policy(edl, "dsp", "auto")
    assert out["bridges"] == [] and not edl["audio_transitions"][0]["audio_bridge"]["generate"]
    edl = _edl([136.4, 136.4], [0, 0])
    assert apply_audio_bridge_policy(edl, "base", "off")["bridges"] == []


@pytest.mark.parametrize("ka,kb,clash", [(0, 0, False), (0, 6, True)])
def test_clash_info_camelot(ka, kb, clash):
    from omnimix.pipeline.audio_policy import clash_info
    from omnimix.rules import camelot_distance
    c = clash_info({"bpm": 128, "key_idx": ka}, {"bpm": 128, "key_idx": kb})
    assert c["camelot"] == camelot_distance(ka, kb) and c["key_clash"] == (camelot_distance(ka, kb) > 2)
    assert c["clash"] == clash or c["camelot"] <= 2
