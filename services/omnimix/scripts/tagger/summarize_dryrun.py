#!/usr/bin/env python
"""Summarise the T07 tagger dry run (runs/tagger_dryrun) into results/T07_tagger_dryrun/*.json.

Numbers: finite-loss steps, s/step (median over steps after the first 3 of each phase, i.e. excluding warm-up
and DataLoader start), peak GiB, resume evidence (``resumed from`` line + step continuity), checkpoint saves,
and the projected schedule for the 90-min wall guard of ``scripts/train_tagger.sh``.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[2]


def main() -> int:
    run = PROJ / "runs/tagger_dryrun"
    recs = [json.loads(l) for l in (run / "train_log.jsonl").read_text().splitlines() if l.strip()]
    la = (PROJ / "logs/T07/dryrun_A.log").read_text()
    lb = (PROJ / "logs/T07/dryrun_B.log").read_text()
    steps = [r["step"] for r in recs]
    finite = [r for r in recs if math.isfinite(r["loss"])]
    a_recs = [r for r in recs if r["step"] <= 12]  # phase A: --stop-at 12
    b_recs = [r for r in recs if r["step"] > 12]   # phase B: resumed from checkpoint-12
    ss = [r["s_step"] for r in a_recs[3:]] + [r["s_step"] for r in b_recs[3:]]
    s_step = float(np.median(ss)) if ss else float("nan")
    load = [float(x) for x in re.findall(r"load (\d+)s", la + lb)]
    saves = re.findall(r"saved (checkpoint-\d+) \(([\d.]+)s\)", la + lb)
    resumed = re.search(r"resumed from (checkpoint-\d+): step (\d+)", lb)
    budget_s = 90 * 60 - (max(load) if load else 60) - 30
    save_s = float(np.mean([float(s) for _, s in saves])) if saves else 5.0
    proj_steps = int(budget_s / (s_step + save_s / 200)) if s_step == s_step else 0
    m = {"n_steps_logged": len(recs), "n_finite_loss_steps": len(finite), "steps": steps,
         "losses": [round(r["loss"], 4) for r in recs], "s_per_step_median": round(s_step, 3),
         "peak_gib": max(r["peak_gib"] for r in recs), "model_load_s": load, "saves": saves,
         "resume": {"line": resumed.group(0) if resumed else None,
                    "continuous": bool(resumed) and b_recs and b_recs[0]["step"] == int(resumed.group(2)) + 1},
         "projection": {"wall_guard_min": 90, "usable_s": budget_s, "projected_steps": proj_steps,
                        "batch": 4, "projected_samples": proj_steps * 4}}
    out = PROJ / "results/T07_tagger_dryrun"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=1, default=str))
    (out / "config.json").write_text(json.dumps({"rank": 16, "alpha": 32, "dropout": 0.05, "lr": 1e-4, "batch": 4,
                                                 "dtype": "fp16 base + fp32 LoRA, autocast, GradScaler",
                                                 "grad_ckpt": True, "phases": "A: 12 steps (save 10,12); B: resume -> 24"},
                                                indent=1))
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=PROJ).stdout.strip()
    (out / "provenance.json").write_text(json.dumps({"script": "scripts/tagger/dryrun_tagger.sh + summarize_dryrun.py",
                                                     "git_head": git, "logs": ["logs/T07/dryrun_A.log",
                                                                               "logs/T07/dryrun_B.log"]}, indent=1))
    print(json.dumps({k: m[k] for k in ("n_finite_loss_steps", "s_per_step_median", "peak_gib", "resume",
                                        "projection")}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
