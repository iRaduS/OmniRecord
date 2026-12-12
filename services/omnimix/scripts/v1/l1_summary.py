"""Summarise an L1 run directory: step logs, speed, memory, VAE share and inpaint-mask statistics.

Reads ``<run>/steps_rank*.jsonl`` and ``<run>/mask_stats/*.jsonl`` written by
``omnimix.patches.videox_l1_train`` and writes ``<run>/summary.json``.

Usage: ``python scripts/v1/l1_summary.py <run_dir> [--budget-s 14100]``
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as stats
from typing import Any, Dict, List


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # torn last line after a kill
    return out


def summarise(run: str, budget_s: float, ckpt_every: int = 250, ckpt_s: float = 60.0) -> Dict[str, Any]:
    """Aggregate a run directory.

    Args:
        run: run directory.
        budget_s: training wall-clock budget (s) used for the step projection.
        ckpt_every: checkpoint interval (steps) assumed in the projection.
        ckpt_s: seconds per checkpoint save assumed in the projection.

    Returns:
        Summary dict (also written to ``<run>/summary.json``).
    """
    res: Dict[str, Any] = {"run_dir": run}
    ranks = {}
    for f in sorted(glob.glob(os.path.join(run, "steps_rank*.jsonl"))):
        ranks[os.path.basename(f)[len("steps_rank"):-len(".jsonl")]] = _read_jsonl(f)
    r0 = ranks.get("0", [])
    res["n_step_records_rank0"] = len(r0)
    res["steps_logged"] = sorted({r["step"] for r in r0})
    losses = [r["loss"] for r in r0]
    res["loss_all_finite"] = bool(losses) and all(math.isfinite(x) for x in losses)
    res["loss_first_last"] = [losses[0], losses[-1]] if losses else None
    # steady-state step time: drop the first record of each launch (dt None) and steps right after a save
    dts = [r["step_s"] for r in r0 if r.get("step_s") is not None]
    shares = [r["vae_share"] for r in r0 if r.get("vae_share") is not None]
    if dts:
        med = stats.median(dts)
        res["step_s_median"] = round(med, 3)
        res["step_s_mean"] = round(sum(dts) / len(dts), 3)
        res["step_s_p90"] = round(sorted(dts)[int(0.9 * (len(dts) - 1))], 3)
        res["vae_share_median"] = round(stats.median(shares), 4) if shares else None
        eff = med + ckpt_s / ckpt_every
        res["projection"] = {"budget_s": budget_s, "assumed_ckpt_s": ckpt_s, "ckpt_every": ckpt_every,
                             "steps_in_budget": int(budget_s / eff)}
    res["peak_mem_gib_per_rank"] = {k: max((r.get("max_alloc_gib") or 0) for r in v) for k, v in ranks.items() if v}
    res["peak_reserved_gib_per_rank"] = {k: max((r.get("max_reserved_gib") or 0) for r in v) for k, v in ranks.items() if v}
    masks: List[Dict[str, Any]] = []
    for f in glob.glob(os.path.join(run, "mask_stats", "*.jsonl")):
        masks += _read_jsonl(f)
    n = len(masks)
    res["masks"] = {"n": n,
                    "bridge_sampler_share": round(sum(m["src"] == "bridge" for m in masks) / n, 4) if n else None,
                    "first_last_exact_share": round(sum(bool(m["first_last_exact"]) for m in masks) / n, 4) if n else None,
                    "frames": sorted({m["f"] for m in masks})}
    g = os.path.join(run, "guard_stop.json")
    if os.path.exists(g):
        res["guard_stop"] = json.load(open(g))
    res["checkpoints"] = sorted(d for d in os.listdir(run) if d.startswith("checkpoint-")) if os.path.isdir(run) else []
    with open(os.path.join(run, "summary.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    ap.add_argument("--budget-s", type=float, default=14100.0)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--ckpt-s", type=float, default=60.0)
    a = ap.parse_args()
    s = summarise(a.run_dir, a.budget_s, a.ckpt_every, a.ckpt_s)
    print(json.dumps({k: v for k, v in s.items() if k != "steps_logged"}, indent=1))
