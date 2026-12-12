#!/usr/bin/env python
"""Collect the T09 numbers (stage timings, fallback matrix, bridge counts/costs, output checks) from the render
folders into ``results/T09/metrics.json`` and copy each run's small JSON files to ``results/T09/<run>/``.

Usage: python scripts/t09_collect_metrics.py RUN_NAME=DIR [RUN_NAME=DIR ...]
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "T09"


def bridge_rows(d: Path) -> list:
    rows = []
    for jl in sorted((d / "work" / "bridges").glob("gpu*/bridges.jsonl")):
        for line in jl.read_text().splitlines():
            r = json.loads(line)
            rows.append({k: r.get(k) for k in ("pair_id", "frames", "height", "width", "seconds", "load_seconds",
                                               "peak_mem_gib", "nonfinite", "black_frames", "psnr_first_db",
                                               "psnr_last_db", "lora", "caption")})
    return rows


def main(argv: list) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {}
    for spec in argv:
        name, d = spec.split("=", 1)
        d = ROOT / d
        dbg = json.loads((d / "plan_debug.json").read_text())
        timing = json.loads((d / "timing.json").read_text())
        edl = json.loads((d / "edl.json").read_text())
        fm = dbg["fallback_matrix"]
        br = bridge_rows(d)
        runs[name] = {
            "dir": str(d.relative_to(ROOT)), "args": dbg["args"], "timing_s": timing,
            "fallback": {k: {"requested": fm[k]["requested"], "used": fm[k]["used"]}
                         for k in ("planner", "video_bridges", "adapters", "audio_bridges")},
            "checkpoints": {"planner": fm["planner"].get("planner"), "coupler": fm["planner"].get("coupler"),
                            "video_lora": fm["video_bridges"].get("lora"), "ace_lora": fm["audio_bridges"].get("lora")},
            "planned_duration_s": dbg["planned_duration_s"], "target_duration_s": dbg["target_duration_s"],
            "n_shots": len(edl["shots"]), "n_cuts": len(edl["cuts"]), "n_beats": edl["n_beats"],
            "video_transitions_drawn": dbg["techniques"]["video"],
            "planner_generated_bridges": sum(1 for s in edl["shots"][:-1]
                                             if s["transition_out"]["type"] == "generated_bridge"
                                             and not s["transition_out"].get("promoted")),
            "promoted_bridges": len(dbg.get("bridge_policy", {}).get("promoted", [])),
            "bridge_count": dbg["bridge_count"],
            "bridge_seconds_mean": round(sum(r["seconds"] for r in br) / len(br), 2) if br else None,
            "bridge_peak_mem_gib_max": max((r["peak_mem_gib"] for r in br), default=None),
            "bridge_rows": br,
            "audio_transitions": dbg["techniques"]["audio"],
            "audio_render": dbg["audio_render"],
            "sync": {"n_clips_with_audio": len(dbg["sync"]), "n_anchored": sum(r["anchored"] for r in dbg["sync"]),
                     "max_confidence": max((r["confidence"] for r in dbg["sync"]), default=None)},
            "n_shot_candidates": dbg["n_shot_candidates"], "n_clips": dbg["n_clips"],
            "output_check": dbg["output_check"], "warnings": dbg["warnings"]}
        dst = OUT / name
        dst.mkdir(exist_ok=True)
        for f in ("plan_debug.json", "timing.json", "edl.json"):
            shutil.copy2(d / f, dst / f)
        shutil.copy2(d / "log.txt", dst / "log.txt")
    (OUT / "metrics.json").write_text(json.dumps(runs, indent=1))
    print(json.dumps({k: {"total_s": v["timing_s"]["total"], "ok": v["output_check"]["ok"],
                          "bridges": v["bridge_count"]} for k, v in runs.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
