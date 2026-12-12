#!/usr/bin/env python
"""Full-size projection of ``scripts/run_final.sh`` from the tiny run's measurements (T10 step 6).

Formula per step (wall seconds on G GPUs, all GPUs idle):
- (a)/(b) render of M minutes: fixed stages (ingest, music analysis, sync, shot analysis, tagging, plan) from the
  tiny ``timing.json`` (warm cache) + mix and final render scaled by M / M_tiny + bridges
  ceil(n_bridges / G) * (s_bridge_704 + load_704); n_bridges = ceil(2 * M) (bridge policy) or, for the rules
  planner, ceil(M * 60 * bpm / 60 / 32) (at most one per 32 beats, T09);
- (c) eval_bridges: per variant ceil(N / G) * s_bridge_480 + load; + scoring N * V * s_score;
- (d) eval_audio: load + n_pairs * (s_dsp + s_ace_base + s_ace_lora) + demo rows;
- (e) reuse (0 s) unless a checkpoint changed.
Inputs are the tiny outputs (``results/final_tiny/*``, ``renders/final_tiny/*``) and T09's 704p numbers
(``reports/T09_pipeline.md``: 144.1 s per 704p bridge, 42 s worker load). Output: ``results/final_projection.json``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List

PROJ = Path("/cluster/vol1/radutv/omni_records")


def fnum(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def mean(xs: List[float]) -> float:
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=2.5)
    ap.add_argument("--triplets", type=int, default=100)
    ap.add_argument("--variants", type=int, default=3, help="bridge variants (base, L1, L1+L2)")
    ap.add_argument("--l2-overhead", type=float, default=1.15, help="assumed L1+L2 / L1 sampling-time ratio")
    ap.add_argument("--audio-pairs", type=int, default=20)
    ap.add_argument("--tiny-renders", type=Path, default=PROJ / "renders/final_tiny")
    ap.add_argument("--tiny-results", type=Path, default=PROJ / "results/final_tiny")
    ap.add_argument("--s-bridge-704", type=float, default=144.1)
    ap.add_argument("--load-704", type=float, default=42.0)
    ap.add_argument("--bpm", type=float, default=136.4)
    ap.add_argument("--out", type=Path, default=PROJ / "results/final_projection.json")
    a = ap.parse_args()
    G = a.gpus
    src: Dict[str, str] = {}
    # ---- renders
    tim = json.loads((a.tiny_renders / "full/timing.json").read_text())
    pdbg = json.loads((a.tiny_renders / "full/plan_debug.json").read_text())
    m_tiny = fnum(pdbg.get("target_duration_s")) / 60
    src["render_timing"] = str(a.tiny_renders / "full/timing.json")
    fixed = sum(tim.get(k, 0.0) for k in ("ingest", "music_analysis", "sync", "shot_analysis", "tagging",
                                            "mix_and_edit_plan"))
    scaled = sum(tim.get(k, 0.0) for k in ("dj_mix", "final_render")) * a.minutes / m_tiny
    br = list(pdbg.get("bridges", {}).values())
    s704 = mean([fnum(b.get("seconds")) for b in br]) if br else a.s_bridge_704
    l704 = mean([fnum(b.get("load_seconds")) for b in br]) if br else a.load_704
    s704 = s704 if s704 == s704 else a.s_bridge_704
    l704 = l704 if l704 == l704 else a.load_704
    n_full = math.ceil(2 * a.minutes)
    n_rules = n_full + math.ceil(a.minutes * a.bpm / 32)
    t_full = fixed + scaled + math.ceil(n_full / G) * (s704 + l704)
    t_rules = fixed + scaled + math.ceil(n_rules / G) * (s704 + l704)
    renders = {"full": t_full, "rules_planner": t_rules, "no_adapters": t_full, "no_lora": t_full + 30,
               "dsp_audio": t_full}
    # ---- eval bridges
    rows = list(csv.DictReader(open(a.tiny_results / "eval_bridges.csv")))
    src["eval_bridges_csv"] = str(a.tiny_results / "eval_bridges.csv")
    s480 = mean([fnum(r["seconds"]) for r in rows])
    load480 = mean([fnum(r["load_seconds"]) for r in rows])
    ebs = json.loads((a.tiny_results / "eval_bridges_summary.json").read_text())
    n_scored = max(len(rows), 1)
    gen_wall = sum(fnum(g.get("wall_s")) for g in ebs.get("generation", []) if g.get("wall_s"))
    score_s = max(fnum(ebs.get("wall_s")) - gen_wall, 0.0) / n_scored
    per_var = math.ceil(a.triplets / G) * s480 + load480 + 15
    t_eb = per_var * (a.variants - 1) + per_var * a.l2_overhead * (a.variants >= 3) \
        + a.triplets * a.variants * score_s / 1.0
    # ---- eval audio
    arows = list(csv.DictReader(open(a.tiny_results / "eval_audio.csv")))
    src["eval_audio_csv"] = str(a.tiny_results / "eval_audio.csv")
    sec = {v: mean([fnum(r["seconds"]) for r in arows if r["variant"] == v and r["source"] == "heldout_pairs"])
           for v in ("dsp", "ace_base", "ace_lora")}
    t_ea = 60 + a.audio_pairs * sum(x for x in sec.values() if x == x) * 1.3 + 30
    steps = {"a_demo": t_full, "c_eval_bridges": t_eb, "b_ablations": sum(v for k, v in renders.items()
                                                                           if k != "full"),
             "d_eval_audio": t_ea, "e_evals": 0.0, "f_summary": 5.0}
    total = sum(steps.values())
    out = {"gpus": G, "minutes": a.minutes, "triplets": a.triplets, "bridge_variants": a.variants,
           "audio_pairs": a.audio_pairs,
           "measured": {"s_per_bridge_480_33f_30steps": s480, "load_s_480": load480, "s_per_bridge_704": s704,
                        "load_s_704": l704, "render_fixed_s": fixed, "render_scaled_s_full": scaled,
                        "score_s_per_bridge": score_s, "audio_s_per_item": sec, "tiny_minutes": m_tiny},
           "assumptions": {"l2_overhead": a.l2_overhead, "bridges_full": n_full, "bridges_rules_planner": n_rules,
                           "gpus_idle": True, "warm_pipeline_cache": True},
           "steps_s": {k: round(v, 1) for k, v in steps.items()}, "renders_s": {k: round(v, 1) for k, v in
                                                                                 renders.items()},
           "total_s": round(total, 1), "total_h": round(total / 3600, 2), "within_4h": total <= 4 * 3600,
           "sources": src}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({"steps_s": out["steps_s"], "total_h": out["total_h"], "measured": out["measured"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
