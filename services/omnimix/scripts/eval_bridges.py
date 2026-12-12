#!/usr/bin/env python
"""Video-bridge evaluation (SPEC §7, T10): base vs L1 vs L1+L2 on held-out V1 val triplets.

Triplets (``--stage build``, deterministic, T03 val split = held out by source video):
- ``intra``: one 33-frame intra-shot val window (``data/v1/windows.csv``, type intra, not QA-flagged, cached
  caption). Start = frame 0, end = frame 32, ground-truth middle = frames 1..31.
- ``cross``: last frame of the last window of shot A -> first frame of the first window of the next shot B of
  the same video (as T03's ``val_pairs.json`` cross pairs); no ground truth.
Selection: md5-hash order, round-robin over source videos. PNGs + ``triplets.json`` under ``--work``.

Generation (``--stage generate``): per variant, the pending triplets are sharded over the GPUs in ``--gpus``
(default ``$OMX_GPUS``), one ``scripts/gen_bridges.py`` worker per GPU (``gen_bridges_l2.py --adapters`` for
``l1_l2``); 480x832, 33 frames, 30 steps, identical seed for every variant. Resumable: triplets with a row in the
variant's ``bridges.jsonl`` and an mp4 are skipped. ``--deadline-epoch``: workers are killed at that time.

Scoring (``--stage score``) per (variant, triplet), frames in [0, 1]:
- ``endpoint_lpips_{first,last,mean}`` (LPIPS-alex) and ``endpoint_psnr_*`` (dB): generated first/last frame vs
  the conditioning start/end frames;
- intra only: ``gt_lpips``, ``gt_psnr`` (dB), ``gt_ssim`` = means over the 31 middle frames vs ground truth;
- ``flicker`` = mean |x_{t+1} - x_t| over consecutive frames and pixels; ``gt_flicker``; ``flicker_rel`` =
  flicker / gt_flicker (intra only);
- SigLIP 2 path: unit embeddings f_t of all frames, e_a / e_b of the conditioning frames;
  ``siglip_adj_cos_mean`` / ``_min`` = cos(f_t, f_{t+1}); progress p_t = cos(f_t, e_b) - cos(f_t, e_a);
  ``siglip_progress_mono`` = share of steps with p_{t+1} >= p_t; ``siglip_progress_jerk`` = mean |second
  difference of p|  (lower = smoother);
- ``nan_or_black`` (any non-finite value or black frame, from the generator), ``seconds`` per bridge (sampling
  only; ``load_seconds`` separately).
Outputs: ``results/eval_bridges.csv`` and ``results/eval_bridges_summary.json`` (per variant and kind: mean,
bootstrap 95 % CI over triplets (2000 resamples, seed 0); paired differences l1-base, l1_l2-l1, l1_l2-base on
common triplets).

Usage: ``OMX_GPUS=0,1 python scripts/eval_bridges.py`` (all stages) or ``--n-intra 2 --n-cross 2`` (tiny).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
sys.path.insert(0, str(PROJ / "src"))
VARIANTS = ("base", "l1", "l1_l2")
METRICS = ("endpoint_lpips_first", "endpoint_lpips_last", "endpoint_lpips", "endpoint_psnr_first",
           "endpoint_psnr_last", "endpoint_psnr", "gt_lpips", "gt_psnr", "gt_ssim", "flicker", "gt_flicker",
           "flicker_rel", "siglip_adj_cos_mean", "siglip_adj_cos_min", "siglip_progress_mono",
           "siglip_progress_jerk", "nan_or_black", "seconds")
COLS = ("variant", "pair_id", "kind", "video_id", "ckpt", "seed", "steps", "frames", "height", "width",
        "peak_mem_gib", "load_seconds", "nonfinite", "black_frames") + METRICS + ("mp4",)


def _h(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} eval_bridges {msg}", file=sys.stderr, flush=True)


def read_frames(path: Path, size: Optional[tuple] = None) -> np.ndarray:
    """All frames of a video -> (T, H, W, 3) float32 in [0, 1] (RGB); optional resize to (W, H)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        if size is not None and (fr.shape[1], fr.shape[0]) != tuple(size):
            fr = cv2.resize(fr, tuple(size), interpolation=cv2.INTER_AREA)
        out.append(fr)
    cap.release()
    return np.stack(out).astype(np.float32) / 255.0 if out else np.zeros((0, 1, 1, 3), np.float32)


def save_png(fr: np.ndarray, path: Path) -> None:
    from PIL import Image
    Image.fromarray((np.clip(fr, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


# ============================================================================================= build
def build_triplets(n_intra: int, n_cross: int, work: Path, width: int, height: int) -> List[Dict[str, Any]]:
    """Deterministic held-out triplets (see module doc); reuses ``triplets.json`` if it already has them."""
    import pandas as pd
    out_json = work / "triplets.json"
    if out_json.exists():
        old = json.loads(out_json.read_text())
        meta = old.get("meta", {})
        if meta.get("n_intra") == n_intra and meta.get("n_cross") == n_cross:
            return old["triplets"]
    pdir = work / "pairs"
    pdir.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(PROJ / "data/v1/windows.csv")
    v = w[(w.split == "val") & (w.type == "intra") & (w.qa_flagged == 0) & (w.clip_exists == 1)
          & (w.text_cached == 1) & (w.n_frames == 33)].copy()
    vids = sorted(v.video_id.unique())

    def round_robin(items: List[Dict[str, Any]], n: int, key: str) -> List[Dict[str, Any]]:
        by: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in sorted(items, key=lambda r: _h(key + r["_id"])):
            by[it["video_id"]].append(it)
        order = sorted(by, key=lambda x: _h(key + x))
        sel: List[Dict[str, Any]] = []
        k = 0
        while len(sel) < n and any(len(by[x]) > k for x in order):
            for x in order:
                if len(by[x]) > k and len(sel) < n:
                    sel.append(by[x][k])
            k += 1
        return sel

    intra = round_robin([dict(r, _id=r["window_id"]) for r in v.to_dict("records")], n_intra, "intra")
    cands = []
    for vid in vids:
        g = v[v.video_id == vid]
        shots = sorted(g.shot_a.unique(), key=lambda s: g[g.shot_a == s].t_start_s.min())
        for sa, sb in zip(shots, shots[1:]):
            wa = g[g.shot_a == sa].sort_values("t_start_s").iloc[-1].to_dict()
            wb = g[g.shot_a == sb].sort_values("t_start_s").iloc[0].to_dict()
            cands.append({"_id": wa["window_id"] + "|" + wb["window_id"], "video_id": vid, "wa": wa, "wb": wb})
    cross = round_robin(cands, n_cross, "cross")
    trip: List[Dict[str, Any]] = []
    for i, r in enumerate(intra):
        pid = f"ti_{i:03d}"
        fr = read_frames(PROJ / r["clip_path"], (width, height))
        if len(fr) < 33:
            continue
        a, b = pdir / f"{pid}_a.png", pdir / f"{pid}_b.png"
        save_png(fr[0], a)
        save_png(fr[32], b)
        trip.append({"pair_id": pid, "kind": "intra", "start_image": str(a), "end_image": str(b),
                     "caption": r["caption"], "gt_clip": str(PROJ / r["clip_path"]), "window_id": r["window_id"],
                     "video_id": r["video_id"], "tier": "T1"})
    for i, c in enumerate(cross):
        pid = f"tc_{i:03d}"
        fa = read_frames(PROJ / c["wa"]["clip_path"], (width, height))
        fb = read_frames(PROJ / c["wb"]["clip_path"], (width, height))
        if not len(fa) or not len(fb):
            continue
        a, b = pdir / f"{pid}_a.png", pdir / f"{pid}_b.png"
        save_png(fa[-1], a)
        save_png(fb[0], b)
        trip.append({"pair_id": pid, "kind": "cross", "start_image": str(a), "end_image": str(b),
                     "caption": c["wa"]["caption"], "gt_clip": None, "window_a": c["wa"]["window_id"],
                     "window_b": c["wb"]["window_id"], "video_id": c["video_id"], "tier": "T1"})
    meta = {"n_intra": n_intra, "n_cross": n_cross, "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n_intra_built": sum(t["kind"] == "intra" for t in trip),
            "n_cross_built": sum(t["kind"] == "cross" for t in trip),
            "n_val_videos_intra": len({t["video_id"] for t in trip if t["kind"] == "intra"}),
            "n_val_videos_cross": len({t["video_id"] for t in trip if t["kind"] == "cross"}),
            "source": "data/v1/windows.csv (split=val, T03)"}
    out_json.write_text(json.dumps({"meta": meta, "triplets": trip}, indent=1))
    log(f"built {len(trip)} triplets: {meta}")
    return trip


# ============================================================================================= generate
def done_rows(vdir: Path) -> Dict[str, Dict[str, Any]]:
    """pair_id -> last generator row whose mp4 exists."""
    rows: Dict[str, Dict[str, Any]] = {}
    f = vdir / "bridges.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if Path(r.get("mp4", "")).exists():
                rows[r["pair_id"]] = r
    return rows


_WORKERS: List[subprocess.Popen] = []


def _on_term(signum: int, frame: Any) -> None:
    """SIGTERM/SIGINT: stop the bridge workers too (they share our process group), then exit."""
    for p in _WORKERS:
        if p.poll() is None:
            p.terminate()
    for p in _WORKERS:
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
    sys.exit(128 + signum)


def generate(variant: str, trip: List[Dict[str, Any]], work: Path, gpus: List[int], a: argparse.Namespace,
             ck: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """Run the pending triplets of one variant, one worker per GPU. Returns a status dict."""
    vdir = work / variant
    vdir.mkdir(parents=True, exist_ok=True)
    done = done_rows(vdir)
    pending = [t for t in trip if t["pair_id"] not in done]
    st: Dict[str, Any] = {"variant": variant, "done_before": len(done), "pending": len(pending)}
    if not pending:
        return st
    if a.deadline_epoch and time.time() > a.deadline_epoch - 120:
        st["skipped"] = "deadline"
        return st
    pj = vdir / "pending.json"
    pj.write_text(json.dumps(pending))
    script = PROJ / "scripts" / ("gen_bridges_l2.py" if variant == "l1_l2" else "gen_bridges.py")
    base = [sys.executable, str(script), "--pairs", str(pj), "--out", str(vdir), "--seed", str(a.seed),
            "--steps", str(a.steps), "--frames", str(a.frames), "--height", str(a.height), "--width", str(a.width)]
    if variant in ("l1", "l1_l2"):
        base += ["--lora", str(PROJ / ck["l1"])]
    if variant == "l1_l2":
        base += ["--adapters", str(PROJ / ck["l2"])]
    if a.max_gpu_gib:
        base += ["--mem-cap-gib", str(a.max_gpu_gib)]
    n = min(len(gpus), len(pending))
    procs = []
    t0 = time.time()
    for i in range(n):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpus[i]), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   VIDEOX_ATTENTION_TYPE="SDPA")
        lf = open(vdir / f"worker{i}_gpu{gpus[i]}.log", "a")
        procs.append((subprocess.Popen(base + ["--shard", str(i), "--num-shards", str(n)], env=env, stdout=lf,
                                       stderr=subprocess.STDOUT, cwd=str(PROJ)), lf))
    _WORKERS[:] = [p for p, _ in procs]
    rcs: List[Optional[int]] = [None] * n
    while any(rc is None for rc in rcs):
        time.sleep(5)
        for i, (p, _) in enumerate(procs):
            if rcs[i] is None:
                rcs[i] = p.poll()
        if a.deadline_epoch and time.time() > a.deadline_epoch:
            for i, (p, _) in enumerate(procs):
                if rcs[i] is None:
                    p.terminate()
            for i, (p, _) in enumerate(procs):
                try:
                    rcs[i] = p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    p.kill()
                    rcs[i] = p.wait()
            st["killed_at_deadline"] = True
    for _, lf in procs:
        lf.close()
    st.update(workers=n, gpus=gpus[:n], rcs=rcs, wall_s=round(time.time() - t0, 1),
              done_after=len(done_rows(vdir)))
    log(f"generate {variant}: {st}")
    return st


# ============================================================================================= score
class Scorer:
    """LPIPS-alex + SSIM (torchmetrics) + SigLIP 2 on one device."""

    def __init__(self, device: str) -> None:
        import lpips
        import torch
        self.torch, self.device = torch, device
        self.lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        from omnimix.pipeline.analysis import SigLIP
        self.sig = SigLIP(device)

    def lpips(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """(T, H, W, 3) [0, 1] pairs -> (T,) LPIPS (fp32)."""
        t = self.torch
        out = []
        with t.no_grad():
            for i in range(0, len(x), 8):
                a = t.from_numpy(x[i:i + 8]).permute(0, 3, 1, 2).to(self.device) * 2 - 1
                b = t.from_numpy(y[i:i + 8]).permute(0, 3, 1, 2).to(self.device) * 2 - 1
                out.append(self.lp(a, b).flatten().float().cpu().numpy())
        return np.concatenate(out)

    def ssim(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        from torchmetrics.functional.image import structural_similarity_index_measure as ssim
        t = self.torch
        with t.no_grad():
            a = t.from_numpy(x).permute(0, 3, 1, 2).to(self.device)
            b = t.from_numpy(y).permute(0, 3, 1, 2).to(self.device)
            return ssim(a, b, data_range=1.0, reduction="none").float().cpu().numpy()

    def siglip(self, frames: np.ndarray) -> np.ndarray:
        from omnimix.data.r4_r5 import to_siglip_u8
        u8 = np.stack([to_siglip_u8((f * 255 + 0.5).astype(np.uint8)) for f in frames])
        return np.concatenate([self.sig.image(u8[i:i + 12]) for i in range(0, len(u8), 12)])


def psnr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-frame PSNR (dB) of (T, H, W, 3) arrays in [0, 1]."""
    mse = ((x - y) ** 2).reshape(len(x), -1).mean(1)
    return 10 * np.log10(1.0 / np.maximum(mse, 1e-10))


def score_one(sc: Scorer, t: Dict[str, Any], r: Dict[str, Any], width: int, height: int) -> Dict[str, Any]:
    """Metrics of one generated bridge (see module doc)."""
    from PIL import Image
    g = read_frames(Path(r["mp4"]), (width, height))
    ca = np.asarray(Image.open(t["start_image"]).convert("RGB").resize((width, height)), np.float32)[None] / 255
    cb = np.asarray(Image.open(t["end_image"]).convert("RGB").resize((width, height)), np.float32)[None] / 255
    m: Dict[str, Any] = {k: float("nan") for k in METRICS}
    lf, ll = sc.lpips(g[:1], ca)[0], sc.lpips(g[-1:], cb)[0]
    pf, pl = psnr(g[:1], ca)[0], psnr(g[-1:], cb)[0]
    m.update(endpoint_lpips_first=lf, endpoint_lpips_last=ll, endpoint_lpips=(lf + ll) / 2,
             endpoint_psnr_first=pf, endpoint_psnr_last=pl, endpoint_psnr=(pf + pl) / 2,
             flicker=float(np.abs(np.diff(g, axis=0)).mean()))
    if t["kind"] == "intra" and t.get("gt_clip"):
        gt = read_frames(Path(t["gt_clip"]), (width, height))
        n = min(len(gt), len(g))
        if n >= 3:
            gm, tm = g[1:n - 1], gt[1:n - 1]
            m.update(gt_lpips=float(sc.lpips(gm, tm).mean()), gt_psnr=float(psnr(gm, tm).mean()),
                     gt_ssim=float(sc.ssim(gm, tm).mean()), gt_flicker=float(np.abs(np.diff(gt[:n], axis=0)).mean()))
            m["flicker_rel"] = m["flicker"] / max(m["gt_flicker"], 1e-6)
    e = sc.siglip(np.concatenate([ca, cb, g]))
    ea, eb, f = e[0], e[1], e[2:]
    adj = (f[1:] * f[:-1]).sum(1)
    p = f @ eb - f @ ea
    m.update(siglip_adj_cos_mean=float(adj.mean()), siglip_adj_cos_min=float(adj.min()),
             siglip_progress_mono=float((np.diff(p) >= 0).mean()),
             siglip_progress_jerk=float(np.abs(np.diff(p, n=2)).mean()) if len(p) > 2 else float("nan"))
    m["nan_or_black"] = float(bool(r.get("nonfinite", 0)) or bool(r.get("black_frames", 0)) or not np.isfinite(g).all())
    m["seconds"] = float(r.get("seconds", float("nan")))
    return m


def score(trip: List[Dict[str, Any]], work: Path, variants: List[str], out_csv: Path, device: str,
          ckpts: Dict[str, Optional[str]], a: argparse.Namespace) -> List[Dict[str, Any]]:
    """Score every generated bridge not yet in ``out_csv`` (keyed by variant, pair_id, mp4 mtime)."""
    old: Dict[tuple, Dict[str, Any]] = {}
    if out_csv.exists():
        for r in csv.DictReader(open(out_csv)):
            old[(r["variant"], r["pair_id"], r["mp4"])] = r
    tmap = {t["pair_id"]: t for t in trip}
    rows: List[Dict[str, Any]] = []
    sc: Optional[Scorer] = None
    n_new = 0
    for v in variants:
        for pid, r in sorted(done_rows(work / v).items()):
            if pid not in tmap:
                continue
            key = (v, pid, r["mp4"])
            if key in old and os.path.getmtime(r["mp4"]) <= os.path.getmtime(out_csv):
                rows.append(old[key])
                continue
            if sc is None:
                sc = Scorer(device)
            t = tmap[pid]
            m = score_one(sc, t, r, a.width, a.height)
            rows.append({"variant": v, "pair_id": pid, "kind": t["kind"], "video_id": t["video_id"],
                         "ckpt": ckpts.get(v), "seed": r.get("seed"), "steps": r.get("steps"),
                         "frames": r.get("frames"), "height": r.get("height"), "width": r.get("width"),
                         "peak_mem_gib": r.get("peak_mem_gib"), "load_seconds": r.get("load_seconds"),
                         "nonfinite": r.get("nonfinite"), "black_frames": r.get("black_frames"), **m,
                         "mp4": r["mp4"]})
            n_new += 1
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(COLS))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{r[k]:.6g}" if isinstance(r.get(k), float) else r.get(k)) for k in COLS})
    os.replace(tmp, out_csv)
    log(f"scored {n_new} new, {len(rows)} rows -> {out_csv}")
    return rows


# ============================================================================================= summary
def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> List[float]:
    """Bootstrap 95 % CI of the mean (percentile method)."""
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    mu = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(mu, 2.5)), float(np.percentile(mu, 97.5))]


def summarize(rows: List[Dict[str, Any]], out_json: Path, extra: Dict[str, Any]) -> Dict[str, Any]:
    """Per variant x kind stats and paired differences; written to ``out_json``."""
    def f(v: Any) -> float:
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")
    by: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)
    for r in rows:
        by[r["variant"]][r["pair_id"]] = {**{k: f(r.get(k)) for k in METRICS}, "kind": r["kind"]}
    stats: Dict[str, Any] = {}
    for v, d in by.items():
        for kind in ("all", "intra", "cross"):
            ids = [p for p, m in d.items() if kind == "all" or m["kind"] == kind]
            if not ids:
                continue
            blk = {}
            for k in METRICS:
                x = np.array([d[p][k] for p in ids], float)
                fin = x[np.isfinite(x)]
                if len(fin):
                    blk[k] = {"mean": float(fin.mean()), "ci95": boot_ci(x), "n": int(len(fin))}
            stats.setdefault(v, {})[kind] = blk
    paired: Dict[str, Any] = {}
    for hi, lo in (("l1", "base"), ("l1_l2", "l1"), ("l1_l2", "base")):
        if hi not in by or lo not in by:
            continue
        common = sorted(set(by[hi]) & set(by[lo]))
        blk = {}
        for k in METRICS:
            dlt = np.array([by[hi][p][k] - by[lo][p][k] for p in common], float)
            fin = dlt[np.isfinite(dlt)]
            if len(fin):
                blk[k] = {"mean_diff": float(fin.mean()), "ci95": boot_ci(dlt), "n": int(len(fin)),
                          "share_hi_lower": float((fin < 0).mean())}
        paired[f"{hi}-{lo}"] = blk
    out = {**extra, "metrics": {v: s.get("all", {}) for v, s in stats.items()}, "by_kind": stats,
           "paired": paired, "n_rows": len(rows), "csv": "results/eval_bridges.csv",
           "bootstrap": {"resamples": 2000, "seed": 0, "method": "percentile, over triplets"}}
    for v in ("l1", "l1_l2"):
        if v in out["metrics"] and "base" in out["metrics"]:
            e = out["metrics"][v].get("endpoint_lpips", {}).get("mean")
            b = out["metrics"]["base"].get("endpoint_lpips", {}).get("mean")
            if e is not None and b is not None:
                out.setdefault("expectations", {})[f"{v}_endpoint_lpips_le_base"] = bool(e <= b)
    out_json.write_text(json.dumps(out, indent=1))
    return out


# ============================================================================================= main
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-intra", type=int, default=60)
    ap.add_argument("--n-cross", type=int, default=40)
    ap.add_argument("--variants", default="base,l1,l1_l2")
    ap.add_argument("--gpus", default=os.environ.get("OMX_GPUS", "0,1,2,3,4,5,6,7"))
    ap.add_argument("--stage", choices=("all", "build", "generate", "score"), default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--max-gpu-gib", type=float, default=0.0)
    ap.add_argument("--deadline-epoch", type=float, default=0.0, help="unix time: stop generating after it")
    ap.add_argument("--work", type=Path, default=PROJ / "data/eval_bridges")
    ap.add_argument("--out", type=Path, default=PROJ / "results/eval_bridges.csv")
    ap.add_argument("--summary", type=Path, default=PROJ / "results/eval_bridges_summary.json")
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    os.environ.setdefault("TORCH_HOME", str(PROJ / "cache/torch"))
    gpus = [int(x) for x in a.gpus.split(",") if x.strip()]
    a.work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from omnimix.checkpoints import resolve_all
    m = resolve_all()
    ck = {"base": None, "l1": m["components"]["video_lora"]["ckpt"], "l2": m["components"]["video_adapters"]["ckpt"]}
    ck["l1_l2"] = f"{ck['l1']}+{ck['l2']}" if ck["l2"] else None
    want = [v for v in a.variants.split(",") if v in VARIANTS]
    avail = {"base": True, "l1": ck["l1"] is not None, "l1_l2": bool(m["components"]["video_adapters"]["learned"])}
    variants = [v for v in want if avail[v]]
    skipped = {v: ("no L1 checkpoint" if v == "l1" else "no L2 checkpoint / gen_bridges_l2.py") for v in want
               if not avail[v]}
    for v, why in skipped.items():
        log(f"variant {v} skipped: {why}")
    trip = build_triplets(a.n_intra, a.n_cross, a.work, a.width, a.height)
    gen_status = []
    if a.stage in ("all", "generate"):
        for v in variants:
            gen_status.append(generate(v, trip, a.work, gpus, a, ck))
    if a.stage in ("all", "score"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[0]) if gpus else ""
        import torch
        dev = "cuda" if gpus and torch.cuda.is_available() else "cpu"
        rows = score(trip, a.work, variants, a.out, dev, ck, a)
        extra = {"variants": {v: {"ckpt": ck.get(v), "available": avail[v], "skipped": skipped.get(v)}
                              for v in want},
                 "settings": {"height": a.height, "width": a.width, "frames": a.frames, "steps": a.steps,
                              "seed": a.seed, "gpus": gpus},
                 "triplets": json.loads((a.work / "triplets.json").read_text())["meta"],
                 "generation": gen_status, "fallback_matrix": "results/fallback_matrix.json",
                 "wall_s": round(time.time() - t0, 1)}
        s = summarize(rows, a.summary, extra)
        log("summary: " + json.dumps({v: {k: round(s["metrics"][v][k]["mean"], 4) for k in
                                           ("endpoint_lpips", "endpoint_psnr", "flicker", "seconds")
                                           if k in s["metrics"][v]} for v in s["metrics"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
