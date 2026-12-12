#!/usr/bin/env python
"""L2 training (task T08): 15 gated cross-attention adapters + coupler on the frozen L1-LoRA'd Wan2.2-Fun-5B-InP.

torchrun DDP (1 sample per GPU), fp16 autocast with fp32 master weights for the trainable parts and dynamic loss
scaling, gradient checkpointing in the frozen DiT, VideoX-Fun inpaint flow-matching loss with the first/last frames
kept (bridge mask). Gradients of the trainable parts are all-reduced manually (the frozen DiT is not wrapped).
Checkpoints ``<out>/checkpoint-<step>/`` hold ``l2_weights.pt`` (adapters + MERT proj + coupler, fp32) and
``train_state.pt`` (optimizer, scaler, RNG); ``done.json`` marks a complete checkpoint; auto-resume from the newest.
Logs: ``<out>/steps.jsonl`` (rank 0: loss, gates, s/step, memory), ``<out>/val.jsonl``, ``<out>/equiv.json``.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "src" / "third_party" / "VideoX-Fun"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=PROJ / "runs" / "L2")
    ap.add_argument("--l1", type=Path, default=PROJ / "runs" / "L1" / "checkpoint-2300")
    ap.add_argument("--coupler", type=Path, default=PROJ / "runs" / "coupler" / "best.pt")
    ap.add_argument("--index", type=Path, default=PROJ / "data" / "l2" / "index.csv")
    ap.add_argument("--music", type=Path, default=PROJ / "data" / "l2" / "music_tokens.npz")
    ap.add_argument("--t5-cache", type=Path, default=PROJ / "data" / "v1" / "text_emb" / "cache.pt")
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--stop-at-step", type=int, default=0, help="stop (with a checkpoint) at this step; 0 = off")
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-coupler", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--text-drop", type=float, default=0.1)
    ap.add_argument("--coupler-anchor", type=float, default=0.1, help="weight of the relative MSE to the frozen T05 coupler tokens")
    ap.add_argument("--guard-s", type=float, default=7200.0, help="wall clock from launch (env L2_T0) to stop + save")
    ap.add_argument("--margin-s", type=float, default=240.0)
    ap.add_argument("--val-n", type=int, default=12)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--equiv-check", action="store_true", help="zero-gate equivalence vs L1 before step 1 (rank 0)")
    return ap.parse_args()


def foreign_on_gpu(phys: str) -> List[str]:
    """PIDs of other users' compute processes on physical GPU ``phys`` (nvidia-smi query)."""
    try:
        uuid = subprocess.run(["nvidia-smi", "-i", phys, "--query-gpu=uuid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30).stdout
        me = os.getuid()
        out = []
        for line in q.splitlines():
            u, pid = [x.strip() for x in line.split(",")[:2]]
            if u == uuid and os.path.exists(f"/proc/{pid}") and os.stat(f"/proc/{pid}").st_uid != me:
                out.append(pid)
        return out
    except Exception:  # noqa: BLE001
        return []


def ckpts(out: Path) -> List[Path]:
    return sorted((p for p in out.glob("checkpoint-*") if (p / "done.json").exists()),
                  key=lambda p: int(p.name.split("-")[1]))


def main() -> int:
    a = parse_args()
    if os.environ.get("L2_DEBUG"):
        import faulthandler
        faulthandler.dump_traceback_later(float(os.environ["L2_DEBUG"]), exit=True)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    lrank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(lrank)
    dev = torch.device("cuda", lrank)
    t_launch = float(os.environ.get("L2_T0", time.time()))
    a.out.mkdir(parents=True, exist_ok=True)
    phys = os.environ.get("CUDA_VISIBLE_DEVICES", str(lrank)).split(",")[lrank]
    foreign = foreign_on_gpu(phys)
    if foreign:
        torch.cuda.set_per_process_memory_fraction(11 / 32, dev)
    seed = a.seed + 1000 * rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    from diffusers import FlowMatchEulerDiscreteScheduler
    from omegaconf import OmegaConf
    from videox_fun.utils import filter_kwargs

    from omnimix import t05
    from omnimix.l2.adapters import L2Conditioner, adapter_param_counts
    from omnimix.l2.data import L2Dataset, collate
    from omnimix.l2.host import fm_loss, inpaint_inputs, l2_noisy, load_host

    t05.use_snapshot()
    t0 = time.time()
    tr, vae, cfg = load_host(dev, a.l1)
    tr.gradient_checkpointing = True
    sched = FlowMatchEulerDiscreteScheduler(**filter_kwargs(FlowMatchEulerDiscreteScheduler,
                                                            OmegaConf.to_container(cfg["scheduler_kwargs"])))
    cond = L2Conditioner().to(dev)
    cond.attach(tr.blocks)
    coupler = t05.load_coupler(a.coupler, str(dev)).train()
    anchor = copy.deepcopy(coupler).eval().requires_grad_(False)
    params_c, params_k = list(cond.parameters()), list(coupler.parameters())
    opt = torch.optim.AdamW([{"params": params_c, "lr": a.lr, "weight_decay": a.wd},
                             {"params": params_k, "lr": a.lr_coupler, "weight_decay": a.wd}], eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 12)
    load_s = time.time() - t0

    ent = torch.load(a.t5_cache, map_location="cpu", weights_only=False)["entries"]
    train = L2Dataset("train", a.index, a.music)
    val = L2Dataset("val", a.index, a.music)
    caps = set(train.rows.caption) | set(val.rows.caption) | {""}
    temb = {c: ent[c]["emb"].to(torch.float16) for c in caps if c in ent}
    del ent
    miss = [c for c in caps if c not in temb]
    if miss:
        raise SystemExit(f"captions missing from the umT5 cache: {miss[:3]}")

    step = 0
    hist = ckpts(a.out)
    if hist:
        ck = hist[-1]
        w = torch.load(ck / "l2_weights.pt", map_location="cpu", weights_only=False)
        cond.load_state_dict(w["cond"])
        coupler.load_state_dict(w["coupler"])
        st = torch.load(ck / "train_state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step = int(w["step"])
        torch.manual_seed(seed + step)
        np.random.seed((seed + step) % 2**31)
        if rank == 0:
            print(f"[L2] resumed from {ck} at step {step}", flush=True)

    def log0(name: str, row: Dict[str, Any]) -> None:
        if rank == 0:
            with open(a.out / name, "a") as f:
                f.write(json.dumps(row) + "\n")

    vt, vs = vae.config.temporal_compression_ratio, vae.config.spatial_compression_ratio
    ps = tr.config.patch_size

    def run_dit(b: Dict[str, Any], gen: torch.Generator, train_mode: bool, idx: int | None = None,
                drop_text: bool = False) -> Dict[str, torch.Tensor]:
        """One forward of coupler + DiT on batch ``b``; returns losses."""
        pix = b["pixels"].to(dev, non_blocking=True).permute(0, 4, 1, 2, 3).to(torch.float16) / 127.5 - 1.0
        ev = t05.to_device(b["event"], dev)
        with torch.no_grad():
            inp = inpaint_inputs(vae, pix)
        lat = inp["latents"]
        B, _, Fl, Hl, Wl = lat.shape
        tpf = (Hl // ps[1]) * (Wl // ps[2])
        seq_len = math.ceil(Hl * Wl / (ps[1] * ps[2]) * Fl)
        with torch.autocast("cuda", dtype=torch.float16):
            co = coupler(ev)
        vtok = co["video_tokens"][:, 0].float()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            vref = anchor(ev)["video_tokens"][:, 0].float()
        anchor_l = ((vtok - vref) ** 2).mean() / (vref ** 2).mean().clamp_min(1e-6)
        cond.set_cond(vtok, torch.ones(B, vtok.shape[1], dtype=torch.bool, device=dev), b["music"].to(dev),
                      b["music_time"].to(dev), b["music_valid"].to(dev), Fl, tpf)
        noise = torch.randn(lat.shape, generator=gen, device=dev, dtype=lat.dtype)
        i = idx if idx is not None else int(torch.randint(0, len(sched.timesteps), (1,), generator=gen, device=dev))
        t = sched.timesteps[i].to(dev).reshape(1).expand(B)
        sigma = sched.sigmas[i].to(dev, lat.dtype)
        noisy, ts, target = l2_noisy(lat, inp, noise, sigma, t, seq_len)
        ctx = [temb["" if drop_text else c].to(dev) for c in b["caption"]]
        with torch.autocast("cuda", dtype=torch.float16), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            pred = tr(x=noisy, context=ctx, t=ts, seq_len=seq_len, y=inp["inpaint_latents"])
        return {"diff": fm_loss(pred, target), "anchor": anchor_l, "pred": pred}

    # ---- zero-gate equivalence vs L1 (hooks off) ----------------------------------------------------------
    if a.equiv_check and rank == 0 and step == 0:
        b = collate([val[0]])
        res = {}
        with torch.no_grad():
            for mode in ("adapters_zero_gate", "l1_no_hooks"):
                if mode == "l1_no_hooks":
                    cond.detach()
                g = torch.Generator(device=dev).manual_seed(123)
                torch.manual_seed(123)
                res[mode] = run_dit(b, g, False, idx=500)["pred"].float()
            cond.attach(tr.blocks)
        d = (res["adapters_zero_gate"] - res["l1_no_hooks"]).abs()
        eq = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()), "tol": 1e-3,
              "passed": bool(d.max() <= 1e-3), "sample": b["sample_id"][0], "timestep_index": 500,
              "all_finite": bool(torch.isfinite(res["l1_no_hooks"]).all()), "dtype": "fp16 autocast",
              "gates": cond.gates(), "params": adapter_param_counts(cond),
              "coupler_params": sum(p.numel() for p in coupler.parameters())}
        (a.out / "equiv.json").write_text(json.dumps(eq, indent=1))
        print("[L2] equivalence", json.dumps({k: eq[k] for k in ("max_abs_diff", "passed", "params")}), flush=True)
        del res, d
    dist.barrier()

    def validate(cur: int) -> None:
        """Fixed-noise val loss with the trained gates and with gates forced to 0 (= L1), all ranks share val-n."""
        cond.eval(), coupler.eval()
        n = min(a.val_n, len(val))
        sums = torch.zeros(3, device=dev)
        saved = [ad.gate.data.clone() for ad in cond.adapters]
        with torch.no_grad():
            for j in range(rank, n, world):
                b = collate([val[j]])
                for k, zero in enumerate((False, True)):
                    if zero:
                        for ad in cond.adapters:
                            ad.gate.data.zero_()
                    g = torch.Generator(device=dev).manual_seed(10_000 + j)
                    sums[k] += run_dit(b, g, False, idx=(97 * j) % 1000)["diff"].float()
                    for ad, s in zip(cond.adapters, saved):
                        ad.gate.data.copy_(s)
                sums[2] += 1
        dist.all_reduce(sums)
        log0("val.jsonl", {"step": cur, "val_loss_l2": float(sums[0] / sums[2]), "val_loss_gate0_l1": float(sums[1] / sums[2]),
                           "n": int(sums[2])})
        cond.train(), coupler.train()

    def save(cur: int) -> None:
        if rank == 0:
            d = a.out / f"checkpoint-{cur}"
            tmp = a.out / f".tmp-checkpoint-{cur}"
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir()
            torch.save({"cond": cond.state_dict(), "coupler": coupler.state_dict(), "step": cur,
                        "cond_cfg": {}, "l1": str(a.l1), "gates": cond.gates()}, tmp / "l2_weights.pt")
            torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict()}, tmp / "train_state.pt")
            (tmp / "done.json").write_text(json.dumps({"step": cur, "time": time.time()}))
            if d.exists():
                shutil.move(str(d), str(PROJ / "trash" / f"L2_{d.name}_{int(time.time())}"))
            tmp.rename(d)
            hist2 = ckpts(a.out)
            for old in hist2[:-a.keep]:
                (PROJ / "trash").mkdir(exist_ok=True)
                shutil.move(str(old), str(PROJ / "trash" / f"L2_{old.name}_{int(time.time())}"))
        dist.barrier()

    sampler_rng = np.random.default_rng(a.seed)
    order: List[int] = []
    epoch = 0
    while len(order) < (a.max_steps + 1) * world:
        order += list(sampler_rng.permutation(len(train)))
        epoch += 1

    my = order[step * world + rank::world][: max(a.max_steps - step, 0) + 1]

    def prefetch(ids: List[int], depth: int = 2):
        """Thread prefetcher (forked DataLoader workers segfault with cv2 after the model is loaded)."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(a.workers, 1)) as ex:
            futs = [ex.submit(lambda i=i: collate([train[i]])) for i in ids[:depth]]
            for k in range(len(ids)):
                if k + depth < len(ids):
                    futs.append(ex.submit(lambda i=ids[k + depth]: collate([train[i]])))
                yield futs[k].result()
                futs[k] = None

    gen = torch.Generator(device=dev).manual_seed(seed + 7 * step)
    if rank == 0:
        print(f"[L2] world={world} train={len(train)} val={len(val)} load_s={load_s:.1f} foreign={foreign} "
              f"start_step={step}", flush=True)
    bad = 0
    stop_flag = torch.zeros(1, device=dev)
    it = prefetch(my)
    while step < a.max_steps:
        t1 = time.time()
        torch.cuda.reset_peak_memory_stats(dev)
        try:
            b = next(it)
        except StopIteration:
            break
        drop = random.random() < a.text_drop
        for gi, gr in enumerate(opt.param_groups):
            base = a.lr if gi == 0 else a.lr_coupler
            gr["lr"] = base * min(1.0, (step + 1) / max(a.warmup, 1))
        out = run_dit(b, gen, True, drop_text=drop)
        loss = out["diff"] + a.coupler_anchor * out["anchor"]
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params_c + params_k]
        flat = torch.cat([g.reshape(-1) for g in grads])
        dist.all_reduce(flat)
        flat /= world
        o = 0
        for p, g in zip(params_c + params_k, grads):
            n = g.numel()
            p.grad = flat[o:o + n].view_as(p).clone()
            o += n
        del flat, grads
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params_c + params_k, a.max_grad_norm)
        scaler.step(opt)
        scaler.update()
        step += 1
        lv = torch.stack([out["diff"].detach().float(), out["anchor"].detach().float()])
        dist.all_reduce(lv)
        lv /= world
        finite = bool(torch.isfinite(lv).all())
        bad = 0 if finite else bad + 1
        el = time.time() - t_launch
        stop_flag.fill_(1.0 if (el > a.guard_s - a.margin_s or bad >= 50 or
                                (a.stop_at_step and step >= a.stop_at_step)) else 0.0)
        dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
        torch.cuda.synchronize(dev)
        log0("steps.jsonl", {"step": step, "loss": float(lv[0]), "loss_anchor": float(lv[1]), "finite": finite,
                             "grad_norm": float(gn), "scale": float(scaler.get_scale()), "text_drop": drop,
                             "lr": opt.param_groups[0]["lr"], "lr_coupler": opt.param_groups[1]["lr"],
                             "gates": [round(g, 7) for g in cond.gates()],
                             "gate_abs_mean": float(np.mean(np.abs(cond.gates()))),
                             "step_s": round(time.time() - t1, 3),
                             "max_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3),
                             "max_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2**30, 3),
                             "sample": b["sample_id"][0], "source": b["source"][0], "time": time.time(),
                             "elapsed_s": round(el, 1)})
        if bad >= 50:
            save(step)
            log0("guard_stop.json", {"step": step, "reason": "50 non-finite steps"})
            break
        if step % a.ckpt_every == 0 or stop_flag.item() > 0 or step >= a.max_steps:
            save(step)
            if step % a.ckpt_every == 0:
                validate(step)
        if stop_flag.item() > 0:
            log0("guard_stop.json", {"step": step, "reason": "guard" if el > a.guard_s - a.margin_s else "stop_at_step",
                                     "elapsed_s": round(el, 1)})
            break
    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # one crashed rank must not leave the others waiting on NCCL
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
