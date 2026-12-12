#!/usr/bin/env python
"""T05: train ``TransitionCoupler`` (+ ``CouplerFrontEnd``) with ``coupler_loss`` on R7.

Batches alternate between
* R7 synthetic events (R1 automation + programmatic video transition; targets technique, length, vtrans,
  automation, fx, impact; in-batch InfoNCE), and
* R7 real-alignment cut groups: the true (audio window, video cut) pair plus its negatives (audio shifted
  by +-1-4 beats, audio swapped from another edit of the same split). ``coupler_loss`` sees the positives
  (vtrans, impact, in-batch InfoNCE); ``t05.hard_negative_nce`` adds a video->audio InfoNCE over every
  audio window of the batch, so each cut must pick its true audio offset among its own shifted copies.
fp16 autocast + GradScaler, AdamW lr 3e-4 + warm-up + cosine, held-out = manifest val split (by edit /
track), early stopping on the summed held-out loss, time box ``--minutes``.
Output: ``<out>/best.pt``, ``last.pt``, ``config.json``, ``log.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from omnimix.core import OmniMixConfig, count_params, coupler_loss
from omnimix import t05
import omnimix.data.datasets as ds


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/coupler")
    ap.add_argument("--minutes", type=float, default=42.0)
    ap.add_argument("--synth-batch", type=int, default=256)
    ap.add_argument("--real-groups", type=int, default=64, help="cut groups per real batch (~4 pairs each)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--hn-weight", type=float, default=0.5, help="weight of the hard-negative sync InfoNCE")
    ap.add_argument("--val-real-groups", type=int, default=800, help="fixed held-out subset of real cut groups")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem-cap-gib", type=float, default=6.0)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--feat-dropout", type=float, default=0.0, help="train-time dropout on input features")
    ap.add_argument("--nce-real-weight", type=float, default=0.5, help="in-batch InfoNCE weight on real batches")
    ap.add_argument("--hn-batch", action="store_true", help="hard negatives = whole batch (v1) instead of own group")
    ap.add_argument("--jitter", type=int, default=0, help="beats of synthetic window-centre jitter (train random, val fixed)")
    return ap.parse_args()


ARGS = None


def _feat_dropout(b: dict, p: float) -> None:
    """Input-feature dropout (train only): MERT per-beat features, SigLIP shot and frame features."""
    if p <= 0:
        return
    b["audio"]["feat"] = torch.nn.functional.dropout(b["audio"]["feat"], p)
    b["shots"]["feat"] = torch.nn.functional.dropout(b["shots"]["feat"], p)
    b["frames"] = torch.nn.functional.dropout(b["frames"], p)


def step_loss(model, b, hn_weight: float, train: bool = False):
    real = int(b["kind"][0, 0]) == 0  # EVENT_KINDS[0] = video_cut (R7 real)
    if real:  # boundary frames exist only for 12 val edits -> masked for every real pair (train = val input)
        b["frames_valid"] = torch.zeros_like(b["frames_valid"])
    if train and ARGS is not None:
        _feat_dropout(b, ARGS.feat_dropout)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(b)
    w = {"nce": ARGS.nce_real_weight} if (real and ARGS is not None) else None
    loss, L = coupler_loss(out, b["targets"], b["valid"], weights=w)
    if real:
        L["hn"] = t05.hard_negative_nce(out["z_audio"][:, 0], out["z_video"][:, 0], b["targets"]["label"][:, 0],
                                        within_group=ARGS is None or not ARGS.hn_batch)
        loss = loss + hn_weight * L["hn"]
    return loss, L, out


@torch.no_grad()
def evaluate(model, loaders, dev, hn_weight) -> dict:
    model.eval()
    res = {}
    for src, ld in loaders.items():
        tot, n, parts = 0.0, 0, {}
        for b in ld:
            b = t05.to_device(b, dev)
            loss, L, _ = step_loss(model, b, hn_weight)
            k = len(b["ids"])
            tot, n = tot + float(loss) * k, n + k
            for kk, v in L.items():
                parts[kk] = parts.get(kk, 0.0) + float(v) * k
        res[src] = {"loss": tot / max(n, 1), **{kk: v / max(n, 1) for kk, v in parts.items()}, "n": n}
    res["total"] = res["synth"]["loss"] + res["real"]["loss"]
    model.train()
    return res


def main() -> None:
    global ARGS
    args = parse()
    ARGS = args
    t0 = time.time()
    torch.set_num_threads(2)
    t05.seed_all(args.seed)
    snap = t05.use_snapshot()
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_cap_gib / 32.0))
    store, bank = ds.AnalysisStore(), ds.ShotBank(ds.DATA / "r5")
    ls, lr_, tr_sizes = t05.coupler_loaders("train", args.synth_batch, args.real_groups, args.workers, True,
                                           store, bank, seed=args.seed,
                                           jitter=args.jitter)
    vs, vr, va_sizes = t05.coupler_loaders("val", args.synth_batch, args.real_groups, 1, False, store, bank,
                                          max_real_groups=args.val_real_groups, seed=args.seed,
                                          jitter=args.jitter, fixed_jitter=True)
    cfg = OmniMixConfig()
    model = t05.CouplerModel(cfg).to(dev)
    if args.probe:
        for name, ld in (("synth", ls), ("real", lr_)):
            torch.cuda.reset_peak_memory_stats()
            b = t05.to_device(next(iter(ld)), dev)
            loss, L, _ = step_loss(model, b, args.hn_weight)
            loss.backward()
            print(json.dumps({"src": name, "B": len(b["ids"]), "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                              "loss": float(loss), **{k: float(v) for k, v in L.items()}}))
        print(json.dumps({"train": tr_sizes, "val": va_sizes, "params": count_params(model)}))
        return
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = t05.JsonlLog(out_dir / "log.jsonl")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler("cuda")
    conf = {"args": vars(args), "cfg": asdict(cfg), "params": count_params(model),
            "params_coupler_only": count_params(model.coupler), "snapshot": snap,
            "sizes": {"train": tr_sizes, "val": va_sizes}, "split": "manifest split by edit (E) / track (A1)",
            "batches": "alternating synth / real-group batches", "precision": "fp16 autocast + GradScaler",
            "device": torch.cuda.get_device_name()}
    (out_dir / "config.json").write_text(json.dumps(conf, indent=1, default=str))
    log(type="start", time_s=0.0, sizes=conf["sizes"], params=conf["params"])
    its = {"synth": t05.forever(ls), "real": t05.forever(lr_)}
    vl = {"synth": vs, "real": vr}
    total = args.max_steps
    best, bad, step, stop_reason = float("inf"), 0, 0, "max_steps"
    tstep = time.time()
    while step < total:
        src = "synth" if step % 2 == 0 else "real"
        b = t05.to_device(next(its[src]), dev)
        fac = t05.lr_factor(step, args.warmup, total)
        for g in opt.param_groups:
            g["lr"] = args.lr * fac
        loss, L, _ = step_loss(model, b, args.hn_weight, train=True)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if not math.isfinite(float(loss)):
            log(type="nonfinite_loss", step=step, src=src, loss=float(loss), scale=scaler.get_scale())
        if step == 40:
            sps = 40 / (time.time() - tstep)
            total = int(min(args.max_steps, sps * (args.minutes * 60 - (time.time() - t0)) * 0.85 + 40))
            log(type="schedule", step=step, steps_per_s=sps, total_steps=total)
        if step % 20 == 0:
            log(type="train", step=step, src=src, time_s=time.time() - t0, lr=args.lr * fac, loss=float(loss),
                grad_norm=float(gn), scale=scaler.get_scale(), **{f"l_{k}": float(v) for k, v in L.items()})
        if step % args.eval_every == 0 or step >= total:
            ev = evaluate(model, vl, dev, args.hn_weight)
            improved = ev["total"] < best - 1e-4
            if improved:
                best, bad = ev["total"], 0
                t05.save_ckpt(out_dir / "best.pt", model, cfg, step=step, val=ev, snapshot=snap)
            else:
                bad += 1
            log(type="eval", step=step, time_s=time.time() - t0, val_total=ev["total"], best=best, bad=bad,
                improved=improved, peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                val_synth=ev["synth"]["loss"], val_real=ev["real"]["loss"], val=ev)
            print(f"[coupler] step {step} t={time.time() - t0:.0f}s val {ev['total']:.4f} (best {best:.4f}, bad {bad})",
                  flush=True)
            if bad >= args.patience:
                stop_reason = "early_stopping"
                break
            if time.time() - t0 > args.minutes * 60:
                stop_reason = "time_box"
                break
            if step >= total:
                stop_reason = "schedule_end"
                break
    t05.save_ckpt(out_dir / "last.pt", model, cfg, step=step, snapshot=snap)
    log(type="stop", reason=stop_reason, step=step, best_val_total=best, time_s=time.time() - t0,
        early_stopping={"patience": args.patience, "eval_every": args.eval_every, "bad_evals": bad},
        peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    print(f"[coupler] stop: {stop_reason} at step {step}, best val {best:.4f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
