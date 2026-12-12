#!/usr/bin/env python
"""T13: check an ``omnimix render`` output for ACE audio bridges and measure their loudness dip in ``mix.wav``.

For every EDL audio transition with ``audio_bridge.generate``: technique, showcase flag, clash measures, how the mix
rendered it (``plan_debug.json -> audio_render.transitions[].rendered_as``), the bridge's loudness-match record and
``audio_metrics.lufs_dip`` of ``mix.wav`` over ``[start_s, end_s)`` (4 s context each side; LU, positive = quieter).
Usage: ``python scripts/t13_render_check.py renders/T13_tiny_full [--out results/T13_render_check.json]``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("render_dir", type=Path)
    ap.add_argument("--out", type=Path, default=PROJ / "results" / "T13_render_check.json")
    a = ap.parse_args(argv)
    import soundfile as sf
    from omnimix.audio_metrics import lufs_dip
    d = a.render_dir if a.render_dir.is_absolute() else PROJ / a.render_dir
    edl = json.loads((d / "edl.json").read_text())
    dbg = json.loads((d / "plan_debug.json").read_text()) if (d / "plan_debug.json").exists() else {}
    rows_dbg = {r["index"]: r for r in (dbg.get("audio_render") or {}).get("transitions", [])}
    y, sr = sf.read(d / "mix.wav", dtype="float32", always_2d=True)
    y = y.T
    out = {"render_dir": str(d.relative_to(PROJ)) if d.is_relative_to(PROJ) else str(d),
           "duration_s": edl.get("duration_s"), "n_transitions": len(edl["audio_transitions"]),
           "policy": dbg.get("audio_bridge_policy"), "ace_lora": (dbg.get("audio_render") or {}).get("ace_lora"),
           "outputs": {f: (d / f).exists() for f in ("aftermovie.mp4", "edl.json", "mix.wav", "plan_debug.json")},
           "transitions": []}
    for tr in edl["audio_transitions"]:
        r = rows_dbg.get(tr["index"], {})
        ld = lufs_dip(y, sr, float(tr["start_s"]), float(tr["end_s"]))
        out["transitions"].append({
            "index": tr["index"], "technique": tr["technique"], "generate": tr["audio_bridge"].get("generate"),
            "showcase": bool(tr.get("showcase")), "clash": tr.get("clash"), "start_s": tr["start_s"],
            "end_s": tr["end_s"], "rendered_as": r.get("rendered_as"),
            "loudness_match": (r.get("ace") or {}).get("loudness_match"),
            "ace_lora": (r.get("ace") or {}).get("lora"), "fallback_to_base": (r.get("ace") or {}).get("fallback_to_base"),
            **{k: (v if isinstance(v, float) and math.isfinite(v) else None) for k, v in ld.items()}})
    out["n_ace_bridges_edl"] = sum(bool(t["generate"]) and t["technique"] == "generated_bridge" for t in out["transitions"])
    out["n_ace_bridges_mix"] = sum(str(t["rendered_as"]).startswith("ace_") for t in out["transitions"])
    a.out.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("n_transitions", "n_ace_bridges_edl", "n_ace_bridges_mix", "outputs")}))
    for t in out["transitions"]:
        print(t["index"], t["technique"], t["showcase"], t["rendered_as"], "dip", t.get("lufs_dip"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
