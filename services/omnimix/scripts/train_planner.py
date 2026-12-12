#!/usr/bin/env python
"""T05: train ``EditMixPlanner`` with ``planner_loss`` on R5 episodes, R4 edit sequences and R1 transitions.

Default ``OmniMixConfig``; AdamW lr 3e-4, linear warm-up + cosine decay; fp16 autocast + GradScaler;
held-out = manifest ``val`` split (by edit / track, never by window); early stopping on the summed
held-out loss; time box ``--minutes``. Output: ``<out>/best.pt``, ``last.pt``, ``config.json``,
``log.jsonl`` (one row per logged train step / evaluation / event).

Usage: python scripts/train_planner.py --minutes 55 --batch 32 [--probe]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from omnimix.core import EditMixPlanner, OmniMixConfig, count_params, planner_loss
from omnimix import t05
import omnimix.data.datasets as ds

SRC_W = {"r5": 1.0, "r4": 1.0, "r1": 1.0}  # weights of each source's mean loss in the held-out criterion


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/planner")
    ap.add_argument("--minutes", type=float, default=55.0, help="time box incl. evaluations (min)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8, help="evaluations without improvement")
    ap.add_argument("--r1-per-epoch", type=float, default=0.5, help="R1 steps per epoch relative to R5+R4 steps")
    ap.add_argument("--workers", type=int, default=3, help="DataLoader workers per source")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem-cap-gib", type=float, default=14.0)
    ap.add_argument("--probe", action="store_true", help="measure peak memory for a few batch sizes and exit")
    ap.add_argument("--feat-dropout", type=float, default=0.0, help="train-time dropout on MERT / SigLIP inputs")
    ap.add_argument("--vtrans-loss", choices=["ce", "balanced", "focal"], default="ce",
                    help="T12: video-transition head loss (ce = T05 default; balanced = inverse-frequency "
                         "weighted CE; focal = focal loss, alpha = balanced weights ** --vtrans-power)")
    ap.add_argument("--vtrans-power", type=float, default=1.0, help="T12: exponent of the inverse-frequency weights")
    ap.add_argument("--focal-gamma", type=float, default=2.0, help="T12: focal-loss gamma")
    return ap.parse_args()


@torch.no_grad()
def evaluate(model, loaders, dev, loss_fn=planner_loss) -> dict:
    model.eval()
    res = {}
    for src, ld in loaders.items():
        tot, n, parts = 0.0, 0, {}
        for b in ld:
            b = t05.to_device(b, dev)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(b["music"], b["shots"])
            loss, L = loss_fn(out, b["targets"], b["beat_valid"])
            k = len(b["ids"])
            tot += float(loss) * k
            n += k
            for kk, v in L.items():
                parts[kk] = parts.get(kk, 0.0) + float(v) * k
        res[src] = {"loss": tot / max(n, 1), **{kk: v / max(n, 1) for kk, v in parts.items()}, "n": n}
    res["total"] = sum(SRC_W[s] * res[s]["loss"] for s in loaders)
    model.train()
    return res


def probe(args, sets, dev) -> None:
    cfg = OmniMixConfig()
    for bs in (16, 32, 48, 64):
        model = EditMixPlanner(cfg).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        torch.cuda.reset_peak_memory_stats()
        b = ds.collate_planner([sets["r5"][i % len(sets["r5"])] for i in range(bs)])
        b = t05.to_device(b, dev)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(b["music"], b["shots"])
        loss, _ = planner_loss(out, b["targets"], b["beat_valid"])
        loss.backward()
        opt.step()
        print(json.dumps({"batch": bs, "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "loss": float(loss)}))
        del model, opt, out, loss, b
        torch.cuda.empty_cache()


def main() -> None:
    args = parse()
    t0 = time.time()
    torch.set_num_threads(2)
    t05.seed_all(args.seed)
    snap = t05.use_snapshot()
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_cap_gib / 32.0))
    store, bank = ds.AnalysisStore(), ds.ShotBank(ds.DATA / "r5")
    tr, va = t05.planner_sets("train", store, bank), t05.planner_sets("val", store, bank)
    if args.probe:
        probe(args, tr, dev)
        return
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = t05.JsonlLog(out_dir / "log.jsonl")
    cfg = OmniMixConfig()
    model = EditMixPlanner(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler("cuda")
    tl = {s: t05.planner_loader(d, args.batch, True, args.workers, args.seed + i) for i, (s, d) in enumerate(tr.items())}
    vl = {s: t05.planner_loader(d, args.batch, False, max(1, args.workers - 1)) for s, d in va.items()}
    loss_fn, vt_info = planner_loss, {"mode": "ce"}
    if args.vtrans_loss != "ce":  # T12: class counts of the vtrans targets over one pass of the R5 + R4 train sets
        from functools import partial
        from omnimix import t12
        counts = t12.class_counts(b["targets"]["vtrans"] for s in ("r5", "r4") for b in tl[s] if "vtrans" in b["targets"])
        vt_w = t12.balanced_weights(counts, args.vtrans_power)
        loss_fn = partial(t12.planner_loss_t12, mode=args.vtrans_loss, weights=vt_w.to(dev), gamma=args.focal_gamma)
        vt_info = {"mode": args.vtrans_loss, "train_counts": counts.tolist(), "weights": vt_w.tolist(),
                   "power": args.vtrans_power, "gamma": args.focal_gamma}
        print(f"[planner] vtrans {vt_info}", flush=True)
    it = {s: t05.forever(l) for s, l in tl.items()}
    n5, n4 = math.ceil(len(tr["r5"]) / args.batch), math.ceil(len(tr["r4"]) / args.batch)
    n1 = min(math.ceil(len(tr["r1"]) / args.batch), max(1, int(args.r1_per_epoch * (n5 + n4))))
    sizes = {f"{sp}_{s}": len(d) for sp, sets in (("train", tr), ("val", va)) for s, d in sets.items()}
    conf = {"args": vars(args), "cfg": asdict(cfg), "params": count_params(model), "snapshot": snap, "sizes": sizes,
            "vtrans_loss": vt_info,
            "steps_per_epoch": {"r5": n5, "r4": n4, "r1": n1}, "split": "manifest split by edit (E) / track (A1)",
            "precision": "fp16 autocast + GradScaler, fp32 master weights", "device": torch.cuda.get_device_name()}
    (out_dir / "config.json").write_text(json.dumps(conf, indent=1, default=str))
    log(type="start", time_s=0.0, **{"sizes": sizes, "params": conf["params"]})
    rng = random.Random(args.seed)
    total = args.max_steps
    best, bad, step, epoch, stop_reason = float("inf"), 0, 0, 0, "max_steps"
    tstep = time.time()
    while step < args.max_steps:
        sched = ["r5"] * n5 + ["r4"] * n4 + ["r1"] * n1
        rng.shuffle(sched)
        for src in sched:
            b = t05.to_device(next(it[src]), dev)
            fac = t05.lr_factor(step, args.warmup, total)
            for g in opt.param_groups:
                g["lr"] = args.lr * fac
            if args.feat_dropout > 0:
                b["music"]["feat"] = torch.nn.functional.dropout(b["music"]["feat"], args.feat_dropout)
                b["shots"]["feat"] = torch.nn.functional.dropout(b["shots"]["feat"], args.feat_dropout)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(b["music"], b["shots"])
            loss, L = loss_fn(out, b["targets"], b["beat_valid"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            if not math.isfinite(float(loss)):
                log(type="nonfinite_loss", step=step, src=src, loss=float(loss), scale=scaler.get_scale())
            if step == 40:  # time-box the cosine: estimate the reachable step count from the measured speed
                sps = 40 / (time.time() - tstep)
                total = int(min(args.max_steps, sps * (args.minutes * 60 - (time.time() - t0)) * 0.85 + 40))
                log(type="schedule", step=step, steps_per_s=sps, total_steps=total)
            if step % 20 == 0:
                log(type="train", step=step, epoch=epoch, src=src, time_s=time.time() - t0, lr=args.lr * fac,
                    loss=float(loss), grad_norm=float(gn), scale=scaler.get_scale(),
                    **{f"l_{k}": float(v) for k, v in L.items()})
            if step % args.eval_every == 0 or step >= total:
                ev = evaluate(model, vl, dev, loss_fn)
                improved = ev["total"] < best - 1e-4
                if improved:
                    best, bad = ev["total"], 0
                    t05.save_ckpt(out_dir / "best.pt", model, cfg, step=step, val=ev, snapshot=snap)
                else:
                    bad += 1
                log(type="eval", step=step, epoch=epoch, time_s=time.time() - t0, val_total=ev["total"],
                    best=best, bad=bad, improved=improved, peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    **{f"val_{s}": ev[s]["loss"] for s in vl}, val=ev)
                print(f"[planner] step {step} ep {epoch} t={time.time() - t0:.0f}s val {ev['total']:.4f} "
                      f"(best {best:.4f}, bad {bad})", flush=True)
                if bad >= args.patience:
                    stop_reason = "early_stopping"
                elif time.time() - t0 > args.minutes * 60:
                    stop_reason = "time_box"
                elif step >= total:
                    stop_reason = "schedule_end"
                if bad >= args.patience or time.time() - t0 > args.minutes * 60 or step >= total:
                    break
        else:
            epoch += 1
            continue
        break
    t05.save_ckpt(out_dir / "last.pt", model, cfg, step=step, snapshot=snap)
    log(type="stop", reason=stop_reason, step=step, epoch=epoch, best_val_total=best, time_s=time.time() - t0,
        early_stopping={"patience": args.patience, "eval_every": args.eval_every, "bad_evals": bad},
        peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    print(f"[planner] stop: {stop_reason} at step {step}, best val {best:.4f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
