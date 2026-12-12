#!/usr/bin/env python
"""Counts per T04 data set + analysis sanity statistics -> results/T04_data/{metrics,config,provenance}.json.

Usage: python scripts/t04_counts.py [--out results/T04_data]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"


def jload(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def analysis_stats(s: str) -> dict:
    f = D / "analysis" / s / "index.parquet"
    if not f.exists():
        return {"n": 0}
    df = pd.read_parquet(f)
    out = {"n": len(df), "hours": float(df.duration_s.sum() / 3600),
           "bpm_median": float(df.bpm.median()), "share_bpm_60_200": float(df.bpm.between(60, 200).mean()),
           "share_key_confident": float(df.key_confident.mean()), "lufs_median": float(df.lufs.median()),
           "has_mert": int(df.has_mert.sum()), "has_frames": int(df.has_frames.sum())}
    for c in ("frac_4beat_bars", "frac_4beat_bars_raw", "downbeat_phase_agreement"):
        if c in df:
            out[f"{c}_mean"] = float(df[c].mean())
            out[f"share_{c}_ge_0.9"] = float((df[c] >= 0.9).mean())
    if "n_drops" in df:
        out["share_with_drop"] = float((df.n_drops > 0).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/T04_data")
    a = ap.parse_args()
    m: dict = {"analysis": {s: analysis_stats(s) for s in ("e", "a1", "r")}}
    if (D / "r1" / "transitions.parquet").exists():
        r1 = pd.read_parquet(D / "r1" / "transitions.parquet")
        m["r1"] = {"n": len(r1), "rendered": int(r1.rendered.sum()), "by_split": r1.split.value_counts().to_dict(),
                   "by_template": r1.template.value_counts().to_dict(),
                   "by_length_bars": {int(k): int(v) for k, v in r1.length_bars.value_counts().items()},
                   "n_tracks": int(pd.concat([r1.a_id, r1.b_id]).nunique()),
                   "rerender": jload(ROOT / "results" / "T04_r1_rerender" / "metrics.json")}
    m["r3"] = jload(D / "r3" / "summary.json")
    m["r4"] = jload(D / "r4" / "summary.json")
    m["r5"] = jload(D / "r5" / "summary.json")
    m["r7"] = jload(D / "r7" / "summary.json")
    m["loaders_gpu"] = (jload(ROOT / "results" / "T04_loaders" / "metrics.json") or {}).get("all_ok")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=1, default=str))
    (out / "config.json").write_text(json.dumps({"script": "scripts/t04_counts.py"}, indent=1))
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    (out / "provenance.json").write_text(json.dumps({"git_head": rev, "time": time.ctime(),
                                                     "inputs": "data/analysis/*/index.parquet, data/r{1,3,4,5,7}/"}, indent=1))
    a1 = m["analysis"]
    print("[counts] analysis:", {s: a1[s].get("n", 0) for s in a1})
    for k in ("r1", "r3", "r4", "r5", "r7"):
        v = m.get(k)
        if isinstance(v, dict):
            short = {kk: vv for kk, vv in v.items() if not isinstance(vv, (dict, list))}
            print(f"[counts] {k}:", json.dumps(short, default=str)[:400])
        else:
            print(f"[counts] {k}: not built")
    print("[counts] loaders_gpu all_ok:", m["loaders_gpu"])


if __name__ == "__main__":
    main()
