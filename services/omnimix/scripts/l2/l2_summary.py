#!/usr/bin/env python
"""Summarise an L2 run dir (steps.jsonl, val.jsonl, equiv.json, checkpoints) into summary.json (task T08)."""
import json
import sys
from pathlib import Path

import numpy as np


def main(run: Path) -> dict:
    rows = [json.loads(x) for x in (run / "steps.jsonl").read_text().splitlines()] if (run / "steps.jsonl").exists() else []
    val = [json.loads(x) for x in (run / "val.jsonl").read_text().splitlines()] if (run / "val.jsonl").exists() else []
    st = np.array([r["step_s"] for r in rows]) if rows else np.zeros(0)
    s = {"run": str(run), "n_step_records": len(rows), "distinct_steps": len({r["step"] for r in rows}),
         "last_step": rows[-1]["step"] if rows else 0, "all_finite": all(r["finite"] for r in rows),
         "loss_first10_mean": float(np.mean([r["loss"] for r in rows[:10]])) if rows else None,
         "loss_last10_mean": float(np.mean([r["loss"] for r in rows[-10:]])) if rows else None,
         "step_s_median_after3": float(np.median(st[3:])) if len(st) > 3 else None,
         "max_alloc_gib": max((r["max_alloc_gib"] for r in rows), default=None),
         "max_reserved_gib": max((r["max_reserved_gib"] for r in rows), default=None),
         "gates_last": rows[-1]["gates"] if rows else None,
         "gate_abs_mean_last": rows[-1]["gate_abs_mean"] if rows else None,
         "gates_nonzero_last": int(sum(abs(g) > 0 for g in rows[-1]["gates"])) if rows else 0,
         "val": val, "checkpoints": sorted(p.name for p in run.glob("checkpoint-*") if (p / "done.json").exists()),
         "equiv": json.loads((run / "equiv.json").read_text()) if (run / "equiv.json").exists() else None}
    (run / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: s[k] for k in ("distinct_steps", "last_step", "all_finite", "step_s_median_after3",
                                         "max_alloc_gib", "gate_abs_mean_last", "checkpoints")}))
    return s


if __name__ == "__main__":
    main(Path(sys.argv[1]))
