#!/usr/bin/env python
"""ACE-Step 1.5 turbo repaint LoRA on cached R3 windows (T06). Resumable, wall-clock guarded.

Data: ``cache/ace_r3/train/*.pt`` from ``scripts/prep_ace_r3.py`` (the exact inference conditioning).
Model: fp16 DiT (eager attention, as ACE-Step picks on V100) + fp32 PEFT LoRA (rank 32) on the
decoder attention (self + cross q/k/v/o) and FFN (gate/up/down) projections; gradient checkpointing;
AdamW lr 1e-4 with linear warm-up then constant; fp16 autocast + GradScaler; grad-norm clip 1.0.
Loss: flow matching (``omnimix.ace_lora.flow_matching_loss``), weight 1 in the repaint range and
``--outside-weight`` outside. ``--precision fp32`` casts the DiT to fp32 (fallback if fp16 NaNs).

Outputs in ``--run-dir`` (default ``runs/ace_lora``): ``loss.jsonl`` (one row per step),
``val.jsonl`` (fixed-noise held-out loss at each checkpoint), ``ckpt_XXXXXX/`` (``lora.safetensors``,
``lora_config.json``, ``state.pt``, ``DONE``) every ``--save-every`` steps keeping ``--keep``
(older ones: optimizer state removed, LoRA moved to ``trash/``), ``best/`` (LoRA with the lowest
held-out loss, ``best.json``), ``train_meta_stepXXXXXX.json``.
Exit codes: 0 ok (max steps or wall-clock guard reached), 3 too many non-finite losses.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
_STOP = {"flag": False}


def _on_signal(signum: int, frame: Any) -> None:  # noqa: ARG001
    _STOP["flag"] = True


def load_cache(split_dir: Path, limit: int = 0) -> List[Dict[str, Any]]:
    """Load cached conditioning windows (CPU tensors) sorted by window id."""
    files = sorted(split_dir.glob("*.pt"))
    if limit:
        files = files[:limit]
    return [torch.load(f, weights_only=False) for f in files]


def to_dev(d: Dict[str, Any], dev: torch.device) -> Dict[str, torch.Tensor]:
    """Move the tensor fields of a cached window to ``dev``."""
    return {k: v.to(dev, non_blocking=True) for k, v in d.items() if isinstance(v, torch.Tensor)}


def save_ckpt(run_dir: Path, decoder: torch.nn.Module, meta: Dict[str, Any], state: Dict[str, Any],
              keep: int) -> Path:
    """Atomically write ``ckpt_<step>``; rotate to keep the newest ``keep`` complete checkpoints."""
    from omnimix.ace_lora import save_lora
    step = int(state["step"])
    final = run_dir / f"ckpt_{step:06d}"
    tmp = run_dir / f".tmp_ckpt_{step:06d}"
    if tmp.exists():
        shutil.move(str(tmp), str(PROJ / "trash" / f"T06_{tmp.name}_{int(time.time())}"))
    save_lora(decoder, tmp, meta)
    torch.save(state, tmp / "state.pt")
    (tmp / "DONE").write_text(json.dumps({"step": step, "time": time.time()}))
    if final.exists():
        shutil.move(str(final), str(PROJ / "trash" / f"T06_{final.name}_{int(time.time())}"))
    os.replace(tmp, final)
    done = sorted(p for p in run_dir.glob("ckpt_*") if (p / "DONE").exists())
    trash = PROJ / "trash" / "T06_ace_lora_ckpts"
    trash.mkdir(parents=True, exist_ok=True)
    for old in done[:-keep]:
        st = old / "state.pt"
        if st.exists():
            st.unlink()  # optimizer state of a rotated checkpoint (file created by this script)
        shutil.move(str(old), str(trash / f"{old.name}_{int(time.time())}"))
    return final


def save_best(run_dir: Path, decoder: torch.nn.Module, meta: Dict[str, Any], step: int, loss: float) -> None:
    """Keep the LoRA with the lowest held-out loss in ``run_dir/best`` (previous best -> trash)."""
    from omnimix.ace_lora import save_lora
    tmp = run_dir / ".tmp_best"
    if tmp.exists():
        shutil.move(str(tmp), str(PROJ / "trash" / f"T06_tmp_best_{int(time.time())}"))
    save_lora(decoder, tmp, meta)
    (tmp / "best.json").write_text(json.dumps({"step": step, "val_loss": loss}))
    (tmp / "DONE").write_text(json.dumps({"step": step}))
    best = run_dir / "best"
    if best.exists():
        shutil.move(str(best), str(PROJ / "trash" / "T06_ace_lora_ckpts" / f"best_{int(time.time())}"))
    os.replace(tmp, best)


@torch.no_grad()
def val_loss(decoder: torch.nn.Module, val: List[Dict[str, Any]], dev: torch.device, mu: float,
             sigma: float, outside_weight: float, amp: bool) -> float:
    """Mean repaint loss on held-out windows with fixed per-window noise/t (seed = index)."""
    from omnimix.ace_lora import flow_matching_loss
    was_training = decoder.training
    decoder.eval()
    losses = []
    for i, d in enumerate(val):
        g = torch.Generator(device=dev).manual_seed(10_000 + i)
        loss, _ = flow_matching_loss(decoder, to_dev(d, dev), mu, sigma, outside_weight, g, amp)
        if torch.isfinite(loss):
            losses.append(float(loss))
    decoder.train(was_training)
    return float(np.mean(losses)) if losses else float("nan")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", default=str(PROJ / "runs" / "ace_lora"))
    ap.add_argument("--cache-dir", default=str(PROJ / "cache" / "ace_r3"))
    ap.add_argument("--max-steps", type=int, default=1_000_000)
    ap.add_argument("--max-wall-s", type=float, default=8100.0, help="wall-clock guard (s), 2 h 15 min")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--outside-weight", type=float, default=0.1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--max-nonfinite", type=int, default=50, help="abort after this many consecutive NaN/Inf losses")
    ap.add_argument("--n-val", type=int, default=24)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-gib", type=float, default=30.0)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    args = ap.parse_args(argv)
    t_start = time.time()
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    from omnimix.ace_lora import flow_matching_loss, inject_lora, latest_checkpoint, load_handler

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (PROJ / "trash").mkdir(exist_ok=True)
    torch.manual_seed(args.seed)
    train = load_cache(Path(args.cache_dir) / "train", args.limit_train)
    val = load_cache(Path(args.cache_dir) / "val", args.n_val) if args.n_val else []
    if not train:
        print("[train] no cached training windows; run scripts/prep_ace_r3.py first", flush=True)
        return 2
    print(f"[train] windows train={len(train)} val={len(val)}", flush=True)

    h, info = load_handler(args.max_gib)
    # Conditioning is cached: free the VAE and the text encoder from the GPU.
    h.vae.to("cpu")
    h.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    model = h.model
    for p in model.parameters():
        p.requires_grad_(False)
    decoder = model.decoder
    amp = args.precision == "fp16"
    if not amp:
        decoder.float()
    params, lora_meta = inject_lora(decoder, rank=args.rank, alpha=args.alpha)
    decoder.to("cuda")
    if not args.no_grad_ckpt:
        decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    decoder.train()
    lora_meta.update(precision=args.precision, base=f"ACE-Step 1.5 {h.model.config.model_type if hasattr(h.model.config, 'model_type') else ''} turbo")
    mu, sigma = float(model.config.timestep_mu), float(model.config.timestep_sigma)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0, eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    dev = torch.device("cuda")

    step, epoch, pos = 0, 0, 0
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(train))
    ck = latest_checkpoint(run_dir)
    resumed_from = None
    if ck is not None:
        from safetensors.torch import load_file
        sd = load_file(str(ck / "lora.safetensors"))
        own = dict(decoder.named_parameters())
        bad = [k for k in own if "lora_" in k and k not in sd] + [k for k in sd if k not in own]
        if bad:
            raise RuntimeError(f"checkpoint {ck} does not match the LoRA layout: {bad[:3]}")
        with torch.no_grad():
            for k, v in sd.items():
                own[k].copy_(v.to(own[k].device, own[k].dtype))
        st = torch.load(ck / "state.pt", weights_only=False)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        step, epoch, pos = int(st["step"]), int(st["epoch"]), int(st["pos"])
        perm = np.asarray(st["perm"])
        if len(perm) != len(train):  # cache grew since the checkpoint: start a fresh epoch order
            perm, pos = np.random.default_rng(args.seed + epoch).permutation(len(train)), 0
        torch.set_rng_state(st["torch_rng"])
        torch.cuda.set_rng_state(st["cuda_rng"])
        resumed_from = str(ck.name)
        print(f"[train] resumed from {ck.name}: step={step} epoch={epoch} pos={pos}", flush=True)

    meta = {"args": vars(args), "handler": info, "lora": lora_meta, "n_train": len(train), "n_val": len(val),
            "train_wids": [d["meta"]["wid"] for d in train][:5000], "resumed_from": resumed_from,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (run_dir / f"train_meta_step{step:06d}.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"[train] lora {lora_meta} handler {info}", flush=True)

    def state() -> Dict[str, Any]:
        return {"step": step, "epoch": epoch, "pos": pos, "perm": perm.tolist(), "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}

    def checkpoint(reason: str) -> None:
        path = save_ckpt(run_dir, decoder, lora_meta, state(), args.keep)
        row = {"step": step, "reason": reason, "ckpt": path.name, "time": time.time()}
        if val:
            row["val_loss"] = val_loss(decoder, val, dev, mu, sigma, args.outside_weight, amp)
            best_p = run_dir / "best" / "best.json"
            best_v = json.loads(best_p.read_text())["val_loss"] if best_p.exists() else float("inf")
            if math.isfinite(row["val_loss"]) and row["val_loss"] < best_v:
                save_best(run_dir, decoder, lora_meta, step, row["val_loss"])
                row["new_best"] = True
        with open(run_dir / "val.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[train] checkpoint {row}", flush=True)

    loss_f = open(run_dir / "loss.jsonl", "a")
    loss_f.write(json.dumps({"event": "start", "step": step, "resumed_from": resumed_from, "time": time.time()}) + "\n")
    torch.cuda.reset_peak_memory_stats()
    n_bad = 0
    last_saved = step
    code = 0
    while step < args.max_steps:
        if _STOP["flag"] or time.time() - t_start > args.max_wall_s:
            print(f"[train] stop ({'signal' if _STOP['flag'] else 'wall-clock guard'}) at step {step}", flush=True)
            break
        t0 = time.perf_counter()
        d = train[int(perm[pos])]
        pos += 1
        if pos >= len(perm):
            epoch, pos = epoch + 1, 0
            perm = np.random.default_rng(args.seed + epoch).permutation(len(train))
        loss, t = flow_matching_loss(decoder, to_dev(d, dev), mu, sigma, args.outside_weight, None, amp)
        if not torch.isfinite(loss):
            n_bad += 1
            opt.zero_grad(set_to_none=True)
            loss_f.write(json.dumps({"step": step, "loss": None, "nonfinite": True, "t": t, "wid": d["meta"]["wid"]}) + "\n")
            loss_f.flush()
            if n_bad >= args.max_nonfinite:
                print(f"[train] {n_bad} consecutive non-finite losses: abort (use --precision fp32)", flush=True)
                code = 3
                break
            continue
        n_bad = 0
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        torch.cuda.synchronize()
        row = {"step": step, "loss": float(loss), "t": round(t, 4), "lr": sched.get_last_lr()[0],
               "scale": float(scaler.get_scale()) if amp else 1.0, "grad_norm": float(gn),
               "skipped": not math.isfinite(float(gn)),  # GradScaler skipped the update (overflow)
               "sec": round(time.perf_counter() - t0, 4), "frames": int(d["target_latents"].shape[0]),
               "epoch": epoch, "wid": d["meta"]["wid"],
               "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
        loss_f.write(json.dumps(row) + "\n")
        if step % 10 == 0 or step <= 3:
            loss_f.flush()
            print(f"[train] step {step} loss {row['loss']:.4f} sec {row['sec']:.3f} peak {row['peak_gib']} GiB", flush=True)
        if step % args.save_every == 0:
            checkpoint("periodic")
            last_saved = step
    if step != last_saved and step > 0:
        checkpoint("final")
    loss_f.write(json.dumps({"event": "end", "step": step, "code": code, "time": time.time(),
                             "wall_s": time.time() - t_start}) + "\n")
    loss_f.close()
    print(f"[train] end step={step} wall={time.time() - t_start:.0f}s code={code}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
