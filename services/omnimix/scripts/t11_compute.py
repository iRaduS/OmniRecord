#!/usr/bin/env python3
"""T11: derive compute (GPU-hours per stage) and data counts from logs and manifests.

Writes ``results/T11/compute.json`` (stages, sessions, totals) and ``results/T11/data_counts.json``
(manifest rows and final download status per set and licence tier). Every number in those files is
computed here from the files named in their ``source`` fields; nothing is typed in by hand except the
GPU count of each stage, which comes from the batch launcher logs / SPEC section 5 and is recorded with
its evidence string.

Usage: ``python scripts/t11_compute.py`` (CPU only, < 5 s).
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "results" / "T11"
TS = re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(?:[+-]\d{2}:?\d{2})?")


def _ts(s: str) -> datetime:
    """Parse the first ISO-like timestamp (local EET wall clock) in ``s``."""
    m = TS.search(s)
    if not m:
        raise ValueError(f"no timestamp in {s!r}")
    return datetime.fromisoformat(m.group(1).replace(" ", "T"))


def _line(path: str, pattern: str, last: bool = False) -> str:
    """Return the first (or last) line of ``path`` matching regex ``pattern``."""
    hits = [ln for ln in (PROJ / path).read_text(errors="replace").splitlines() if re.search(pattern, ln)]
    if not hits:
        raise ValueError(f"{pattern!r} not found in {path}")
    return hits[-1] if last else hits[0]


def _stage(name: str, gpus: int, gpu_evidence: str, src: str, start_pat: str, end_pat: str) -> dict:
    """Stage record with wall-clock hours and GPU-hours (= wall hours x GPUs held)."""
    t0, t1 = _ts(_line(src, start_pat)), _ts(_line(src, end_pat, last=True))
    wall_h = (t1 - t0).total_seconds() / 3600
    return {"stage": name, "start": t0.isoformat(), "end": t1.isoformat(), "wall_h": round(wall_h, 3),
            "gpus": gpus, "gpu_h": round(wall_h * gpus, 3), "source": src, "gpu_evidence": gpu_evidence}


def stages() -> list[dict]:
    """Batch stages (training, data stage, final renders/evals) from their launcher logs."""
    chain = "logs/OM_chain.log"
    out = [
        _stage("V1/A1/R downloads (fetch_data.sh)", 0, "CPU only (T02 brief)", "logs/fetch_data.batch.log",
               r"start sets=", r"fetch_data exit"),
        _stage("L1 video LoRA training", 6, "SPEC A2: L1 on GPUs 0-5", "logs/train_l1.batch.log",
               r"train_l1.sh start", r"train_l1 exit"),
        _stage("T04 music/synthetic data stage", 1, "log: 'GPU 7'", "logs/t04_stage.batch.log",
               r"T04 stage start", r"run_t04_stage exit"),
        _stage("ACE-Step LoRA v1 training", 1, "log: 'gpu=6'", "logs/train_ace_lora.batch.log",
               r"train_ace_lora.sh\] start", r"train_ace_lora exit"),
        _stage("ACE-Step LoRA v2 training (not promoted)", 1, "log: 'gpu=7'", "logs/train_ace_lora_v2.batch.log",
               r"train_ace_lora_v2.sh\] start", r"train exit="),
        _stage("ACE v2 promotion test + T13 re-score", 1, "chain log: 'on GPU 0'", chain,
               r"job10: ACE v2 evaluation", r"job10: eval_ace_lora"),
        _stage("L1+L2 preview render", 6, "chain log: 'on GPUs 0,1,2,3,4,5'", chain,
               r"job7: preview start", r"job7: preview render exit"),
        _stage("Tagger LoRA training", 1, "log: 'gpu=6'", "logs/train_tagger.batch.log", r"^start ", r"^end "),
        _stage("Tagger evaluation (val + gold)", 1, "single-GPU eval script (scripts/eval_tagger.sh)", chain,
               r"job4: train_tagger exit", r"job4: eval_tagger exit"),
    ]
    # L2: launcher log is empty; use the trainer's own guard record (elapsed_s) ending at the chain exit line.
    guard = json.loads((PROJ / "runs/L2/guard_stop.json").read_text())
    end = _ts(_line(chain, r"job4: train_l2 exit"))
    wall_h = guard["elapsed_s"] / 3600
    out.append({"stage": "L2 adapter training", "start": None, "end": end.isoformat(), "wall_h": round(wall_h, 3),
                "gpus": 6, "gpu_h": round(wall_h * 6, 3), "source": "runs/L2/guard_stop.json",
                "gpu_evidence": "SPEC A2: L2 on GPUs 0-5; T08 brief gpus '0,1,2,3,4,5'"})
    # Final run: one record per step of run_final.sh.
    gpus_final = {"matrix": 0, "a_demo": 8, "c_eval_bridges": 8, "b_ablations": 8, "d_eval_audio": 1,
                  "e_evals": 8, "f_summary": 0}
    for ln in (PROJ / "logs/final_status.jsonl").read_text().splitlines():
        r = json.loads(ln)
        wall_h = r["wall_s"] / 3600
        g = gpus_final[r["step"]]
        out.append({"stage": f"final run: {r['step']}", "start": None, "end": r["end"], "wall_h": round(wall_h, 3),
                    "gpus": g, "gpu_h": round(wall_h * g, 3), "source": "logs/final_status.jsonl",
                    "gpu_evidence": "logs/final_run.log command lines (--gpus 0..7; d_eval_audio CUDA_VISIBLE_DEVICES=0)"})
    return out


def sessions() -> list[dict]:
    """Claude Code task sessions: wall time from logs/<T>.start/.end, granted GPUs from the chain log."""
    chain = (PROJ / "logs/OM_chain.log").read_text()
    out = []
    for t in ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T12", "T13", "T14", "T15"]:
        m = re.search(rf"om_run_task {t}: attempt 1: brief \S+, \d+ min, budget \S+, gpus '([^']*)'", chain)
        n_gpu = len([g for g in m.group(1).split(",") if g]) if m else 0
        tries = sorted(PROJ.glob(f"logs/{t}_try*.start")) or [PROJ / f"logs/{t}.start"]
        wall = 0.0
        for st in tries:
            en = st.with_suffix(".end")
            if st.exists() and en.exists() and en.read_text().strip():
                wall += (_ts(en.read_text()) - _ts(st.read_text())).total_seconds() / 3600
        out.append({"task": t, "wall_h": round(wall, 3), "granted_gpus": n_gpu,
                    "granted_gpu_h_upper_bound": round(wall * n_gpu, 3),
                    "source": f"logs/{t}[_try*].start/.end + logs/OM_chain.log"})
    return out


def data_counts() -> dict:
    """Manifest rows and final per-id download status by set and tier."""
    sets = {"demo": "demo_pexels", "v1e": "v1e_edits", "a1": "a1_music", "r": "r_mixes"}
    res: dict = {}
    for s, man in sets.items():
        rows = list(csv.DictReader(open(PROJ / f"data/manifests/{man}.csv", newline="")))
        tier = {r["id"]: r["tier"] for r in rows}
        last: dict[str, str] = {}
        for r in csv.DictReader(open(PROJ / f"data/manifests/{s}_status.csv", newline="")):
            last[r["id"]] = r["status"]
        ok_tier: Counter = Counter()
        status_counts: Counter = Counter()
        for i, t in tier.items():
            st = last.get(i, "missing")
            status_counts[st] += 1
            if st in ("ok", "done", "skipped_exists", "exists"):
                ok_tier[t] += 1
        split = defaultdict(int)
        for r in rows:
            split[r.get("split", "")] += 1
        res[s] = {"manifest": f"data/manifests/{man}.csv", "status_file": f"data/manifests/{s}_status.csv",
                  "rows": len(rows), "rows_by_tier": dict(Counter(tier.values())), "rows_by_split": dict(split),
                  "final_status": dict(status_counts), "downloaded_by_tier": dict(ok_tier),
                  "downloaded": sum(ok_tier.values())}
    res["total_rows"] = sum(v["rows"] for v in res.values() if isinstance(v, dict))
    tot: Counter = Counter()
    for k in sets:
        tot.update(res[k]["rows_by_tier"])
    res["total_rows_by_tier"] = dict(tot)
    return res


def main() -> None:
    """Write results/T11/compute.json and results/T11/data_counts.json."""
    OUT.mkdir(parents=True, exist_ok=True)
    st, se = stages(), sessions()
    batch_gpu_h = round(sum(s["gpu_h"] for s in st), 3)
    train = [s for s in st if "training" in s["stage"]]
    final = [s for s in st if s["stage"].startswith("final run")]
    comp = {"stages": st, "sessions": se,
            "totals": {"batch_gpu_h": batch_gpu_h,
                       "training_gpu_h": round(sum(s["gpu_h"] for s in train), 3),
                       "final_run_gpu_h": round(sum(s["gpu_h"] for s in final), 3),
                       "final_run_wall_h": round(sum(s["wall_h"] for s in final), 3),
                       "session_wall_h": round(sum(s["wall_h"] for s in se), 3),
                       "session_granted_gpu_h_upper_bound": round(sum(s["granted_gpu_h_upper_bound"] for s in se), 3)},
            "note": "gpu_h = wall-clock hours x GPUs held by the stage (allocation, not measured utilisation). "
                    "Session GPU-hours are upper bounds (GPU granted for the whole session)."}
    (OUT / "compute.json").write_text(json.dumps(comp, indent=1))
    (OUT / "data_counts.json").write_text(json.dumps(data_counts(), indent=1))
    print(json.dumps(comp["totals"]))


if __name__ == "__main__":
    main()
