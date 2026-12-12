#!/usr/bin/env python
"""Build R4 cut grammar (T04): ``data/r4/{cut_grammar,edit_stats}.parquet``, ``seq/<vid>.npz``, ``summary.json``.

Per-edit results are cached in ``data/r4/parts/<vid>.parquet`` (cut rows) + ``seq/<vid>.npz``; an edit is
skipped when both exist and are newer than its shot json and soundtrack npz (unless ``--force``). The
pooled tables and the summary are regenerated from the parts on every run.

Usage: python scripts/build_r4.py [--force] [--max-minutes 30]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
sys.path.insert(0, str(PROJ / "src"))
from omnimix.data import r4_r5 as R  # noqa: E402


def _fresh(out: Path, *deps: Path) -> bool:
    return out.exists() and all(out.stat().st_mtime >= d.stat().st_mtime for d in deps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shots-dir", type=Path, default=PROJ / "data/v1/shots")
    ap.add_argument("--ana-dir", type=Path, default=PROJ / "data/analysis/e")
    ap.add_argument("--out", type=Path, default=PROJ / "data/r4")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=60.0)
    a = ap.parse_args()
    t0 = time.time()
    parts, seqd = a.out / "parts", a.out / "seq"
    n_new = n_skip = n_noana = 0
    for jp in sorted(a.shots_dir.glob("*.json")):
        if time.time() - t0 > a.max_minutes * 60:
            print(f"[r4] time budget reached after {n_new} new edits")
            break
        vid = jp.stem
        ap_ = a.ana_dir / f"{vid}.npz"
        if not ap_.exists():
            n_noana += 1
            continue
        pq, sq = parts / f"{vid}.parquet", seqd / f"{vid}.npz"
        if not a.force and _fresh(pq, jp, ap_) and _fresh(sq, jp, ap_):
            n_skip += 1
            continue
        sj = R.load_shot_json(jp)
        if sj is None:
            continue
        ana = R.load_analysis(ap_)
        if len(ana["beats"]) < 2:
            print(f"[r4] {vid}: < 2 beats, skipped")
            continue
        cuts = R.cut_grammar_rows(sj, ana)
        seq = R.build_seq(sj, ana, cuts)
        stats = R.edit_stats_row(cuts, sj, ana)
        vb0, vb1 = R.video_beat_range(ana["beats"], float(sj["src"]["duration"]))
        stats["n_beats_video"] = vb1 - vb0
        stats["shot_target_valid_frac"] = float(np.mean(seq["shot"][vb0:vb1] != R.IGNORE)) if vb1 > vb0 else np.nan
        stats["shot_all_valid_frac"] = float(np.mean(seq["shot_all"][vb0:vb1] != R.IGNORE)) if vb1 > vb0 else np.nan
        R.save_npz_atomic(sq, **seq)
        R.save_json_atomic(parts / f"{vid}.stats.json", stats)
        R.save_parquet_atomic(pq, cuts)
        n_new += 1
    cut_parts = sorted(parts.glob("*.parquet"))
    if not cut_parts:
        print("[r4] no edits with soundtrack analysis yet")
        return 1
    cuts = pd.concat([pd.read_parquet(p) for p in cut_parts], ignore_index=True)
    stats = pd.DataFrame([json.loads((parts / f"{p.stem}.stats.json").read_text()) for p in cut_parts])
    R.save_parquet_if_changed(a.out / "cut_grammar.parquet", cuts, a.force)
    R.save_parquet_if_changed(a.out / "edit_stats.parquet", stats, a.force)
    summ = R.r4_summary(cuts, stats)
    summ["median_shot_target_valid_frac"] = float(stats["shot_target_valid_frac"].median())
    summ["n_edits_without_analysis"] = n_noana
    summ["built_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    R.save_json_atomic(a.out / "summary.json", summ)
    print(json.dumps({k: v for k, v in summ.items()}, indent=1, default=str))
    print(f"[r4] new {n_new}, cached {n_skip}, no analysis {n_noana}, {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
