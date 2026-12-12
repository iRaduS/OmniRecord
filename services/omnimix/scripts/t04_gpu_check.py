#!/usr/bin/env python
"""T04 acceptance M5: one fp16-autocast forward+backward of EditMixPlanner (R5, R4, R1 batches) and
TransitionCoupler (R7 synth + real batches, via CouplerFrontEnd) on real data, default OmniMixConfig.

Writes results/T04_loaders/{metrics,config,provenance}.json.  Usage: python scripts/t04_gpu_check.py [--batch 4]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from omnimix.core import EditMixPlanner, OmniMixConfig, TransitionCoupler, coupler_loss, planner_loss  # noqa: E402
from omnimix.data.datasets import (AnalysisStore, CouplerDataset, CouplerFrontEnd, PlannerDataset, ShotBank,  # noqa: E402
                                   collate_coupler, collate_planner)


def to(x, dev):
    if isinstance(x, dict):
        return {k: to(v, dev) for k, v in x.items()}
    return x.to(dev) if torch.is_tensor(x) else x


def shapes(d) -> dict:
    return {k: (shapes(v) if isinstance(v, dict) else list(v.shape)) for k, v in d.items() if isinstance(v, dict) or torch.is_tensor(v)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(9.0 / 32)
    cfg = OmniMixConfig()
    store, bank = AnalysisStore(), ShotBank()
    planner = EditMixPlanner(cfg).to(dev)
    front = CouplerFrontEnd(cfg, planner.music_tok, planner.shot_tok).to(dev)
    coupler = TransitionCoupler(cfg).to(dev)
    params = list(planner.parameters()) + list(front.frame_proj.parameters()) + list(coupler.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    res = {"config": "OmniMixConfig() defaults", "precision": "fp16 autocast, fp32 master weights, GradScaler",
           "device": torch.cuda.get_device_name(0), "runs": {}}
    jobs = [("planner_r5", lambda: PlannerDataset("r5", "train", store=store, bank=bank), collate_planner),
            ("planner_r4", lambda: PlannerDataset("r4", "train", store=store, bank=bank), collate_planner),
            ("planner_r1", lambda: PlannerDataset("r1", "train", store=store), collate_planner),
            ("coupler_synth", lambda: CouplerDataset("synth", "train", store, bank), collate_coupler),
            ("coupler_real", lambda: CouplerDataset("real", "train", store, bank), collate_coupler)]
    for name, mk, coll in jobs:
        try:
            ds = mk()
        except Exception as e:  # missing data set -> recorded, not fatal
            res["runs"][name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            continue
        if len(ds) == 0:
            res["runs"][name] = {"ok": False, "error": "empty dataset"}
            continue
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(ds), generator=g)[: a.batch].tolist()
        b = to(coll([ds[i] for i in idx]), dev)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        # dynamic loss scaling: an overflowing first step is skipped and the scale halves; retry the same batch
        for attempt in range(1, 13):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                if name.startswith("planner"):
                    out = planner(b["music"], b["shots"])
                    loss, parts = planner_loss(out, b["targets"], b["beat_valid"])
                else:
                    ev = front(b)
                    out = coupler(ev)
                    tg = {k: v for k, v in b["targets"].items() if k != "label"}
                    loss, parts = coupler_loss(out, tg, b["valid"])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            finite = bool(torch.isfinite(loss)) and bool(torch.isfinite(gn))
            scaler.step(opt)
            scaler.update()
            if finite:
                break
        torch.cuda.synchronize()
        outs_finite = all(bool(torch.isfinite(v.float()).all()) for v in out.values() if torch.is_tensor(v))
        res["runs"][name] = {
            "ok": finite and outs_finite, "outputs_finite": outs_finite, "attempts": attempt,
            "loss_scale": float(scaler.get_scale()), "n_dataset": len(ds), "batch": len(idx), "loss": float(loss),
            "parts": {k: float(v) for k, v in parts.items()}, "grad_norm": float(gn),
            "peak_mem_gib": torch.cuda.max_memory_allocated() / 2 ** 30, "seconds": time.time() - t0,
            "batch_shapes": shapes({k: v for k, v in b.items() if k != "ids"}),
            "out_shapes": {k: list(v.shape) for k, v in out.items() if torch.is_tensor(v)}}
        print(f"[gpu-check] {name}: n={len(ds)} loss={float(loss):.4f} finite={finite} "
              f"peak={res['runs'][name]['peak_mem_gib']:.2f} GiB", flush=True)
    res["all_ok"] = all(r.get("ok") for r in res["runs"].values())
    out = ROOT / "results" / "T04_loaders"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    (out / "config.json").write_text(json.dumps({"batch": a.batch, "seed": 0, "cfg": vars(cfg)}, indent=1))
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    (out / "provenance.json").write_text(json.dumps({"script": "scripts/t04_gpu_check.py", "git_head": rev,
                                                     "torch": torch.__version__, "time": time.ctime()}, indent=1))
    print("[gpu-check] all_ok =", res["all_ok"])


if __name__ == "__main__":
    main()
