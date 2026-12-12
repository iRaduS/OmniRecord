"""T10 tests (CPU, fast): checkpoint resolution / fallback matrix, ablation switches, bridge-eval summary,
tagger hook fallback."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, PROJ / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_fallback_matrix_has_every_component(tmp_path: Path) -> None:
    from omnimix.checkpoints import resolve_all, table, write_matrix
    m = write_matrix(tmp_path / "fm.json")
    assert set(m["components"]) == {"video_lora", "video_adapters", "ace_lora", "planner_coupler", "tagger"}
    for c in m["components"].values():
        assert {"learned", "used", "ckpt", "fallback", "reason", "gate"} <= set(c)
        assert c["learned"] == (c["ckpt"] is not None) or c["gate"].get("status") == "failed" or \
            c is m["components"]["video_adapters"]
    sw = m["pipeline_switches"]
    assert sw["--planner"] in ("learned", "rules") and sw["--video-bridges"] in ("lora", "base")
    assert sw["--adapters"] in ("on", "off") and sw["--audio-bridges"] in ("lora", "base")
    assert sw["--tagger"] in ("lora", "siglip")
    assert json.loads((tmp_path / "fm.json").read_text())["n_components"] == 5
    assert len(table(m)) == 7
    assert resolve_all(gates=False)["gates_enabled"] is False


def test_missing_checkpoints_fall_back(tmp_path: Path, monkeypatch) -> None:
    import omnimix.checkpoints as ck
    monkeypatch.setattr(ck, "PROJ", tmp_path)
    assert ck.find_l1(tmp_path / "runs/L1") is None
    assert ck.find_ace(tmp_path / "runs/ace_lora") is None
    assert ck.find_l2(tmp_path / "runs/L2") is None
    assert ck.find_tagger(tmp_path / "runs/tagger") is None
    (tmp_path / "runs/L1/checkpoint-10").mkdir(parents=True)
    (tmp_path / "runs/L1/checkpoint-10" / ck.KOHYA).write_bytes(b"x")
    (tmp_path / "runs/L1/checkpoint-200").mkdir(parents=True)          # newest but incomplete
    (tmp_path / "runs/L1/checkpoint-9").mkdir(parents=True)
    (tmp_path / "runs/L1/checkpoint-9" / ck.KOHYA).write_bytes(b"x")
    assert ck.find_l1(tmp_path / "runs/L1").name == "checkpoint-10"
    m = ck.resolve_all()
    assert m["pipeline_switches"]["--planner"] == "rules"
    assert m["pipeline_switches"]["--audio-bridges"] == "base"
    assert m["pipeline_switches"]["--adapters"] == "off"
    assert m["pipeline_switches"]["--tagger"] == "siglip"


def test_variant_switches_and_identical_ablation() -> None:
    fs = _load_script("final_steps")
    full = {"--planner": "learned", "--video-bridges": "lora", "--adapters": "off", "--audio-bridges": "lora",
            "--tagger": "siglip"}
    assert fs.variant_switches(full, "no_adapters") == full                # adapters fell back -> identical
    assert fs.variant_switches(full, "rules_planner")["--planner"] == "rules"
    nl = fs.variant_switches(full, "no_lora")
    assert nl["--video-bridges"] == "base" and nl["--audio-bridges"] == "base"
    assert fs.variant_switches(full, "dsp_audio")["--audio-bridges"] == "dsp"
    edl = {"beats": {"time_s": [0.0, 0.5, 1.0]}, "cuts": [{"time_s": 0.51}, {"time_s": 0.8}]}
    assert fs._beat_hit(edl) == 0.5


def test_bridge_summary_paired_ci(tmp_path: Path) -> None:
    eb = _load_script("eval_bridges")
    rng = np.random.default_rng(0)
    rows = []
    for i in range(30):
        for v, off in (("base", 0.0), ("l1", -0.05)):
            r = {k: float("nan") for k in eb.METRICS}
            r.update(variant=v, pair_id=f"p{i}", kind="intra" if i % 2 else "cross",
                     endpoint_lpips=0.3 + off + 0.01 * rng.standard_normal(), seconds=80.0, nan_or_black=0.0)
            rows.append(r)
    s = eb.summarize(rows, tmp_path / "s.json", {})
    d = s["paired"]["l1-base"]["endpoint_lpips"]
    assert d["n"] == 30 and d["ci95"][1] < 0 < 0.06 + d["mean_diff"]
    assert s["expectations"]["l1_endpoint_lpips_le_base"] is True
    assert set(s["by_kind"]["base"]) == {"all", "intra", "cross"}
    lo, hi = eb.boot_ci(np.array([1.0, 2.0, 3.0, np.nan]))
    assert 1.0 <= lo <= hi <= 3.0


def test_tagger_hook_falls_back_to_siglip(tmp_path: Path) -> None:
    from omnimix.pipeline.common import RunLog
    from omnimix.pipeline.tagging import apply_tags
    log = RunLog(None, echo=False)
    rows = [{"clip": "c0", "scene": "crowd", "tod": "night", "camera": "handheld"}]
    info = apply_tags(rows, [], "siglip", log)
    assert info["used"] == "siglip" and rows[0]["tagger"] == "siglip" and rows[0]["scene"] == "crowd"
    if not (PROJ / "src/omnimix/tagger.py").exists():
        info = apply_tags(rows, [], "lora", log)
        assert info["used"] == "siglip" and log.warnings
