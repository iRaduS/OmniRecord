#!/usr/bin/env python
"""Base vs LoRA ACE-Step repaint on held-out R3 windows (T06).

For each selected ``data/r3/val.json`` window (kind ``ramp``, round-robin over source tracks, so the
tracks are disjoint from training) the R3 middle is repainted twice at the same seed and steps:
LoRA adapters disabled (base) and enabled (``--ckpt``, default newest of ``runs/ace_lora``, else of
``runs/ace_lora_dryrun``); plus ``lora_best`` (the run's ``best/`` LoRA, lowest held-out loss on val
windows disjoint from these) when it differs from the newest checkpoint. Metrics at the 44.1 kHz mix rate (``omnimix.audio_metrics``):
MR-STFT of the generated middle vs the ground-truth middle; BPM drift across the bridge against the
R3 cosine tempo path (Beat This!); downbeat hits within ±70 ms near both seams (vs Beat This! on the
ground truth); LUFS dip of the bridge vs 4 s of context per side; NaN flag; seconds per bridge.

Outputs: ``results/ace_lora_eval.csv`` (one row per window × model),
``results/T06_ace_eval/{config,metrics,provenance}.json`` and 6 WAVs in ``results/ace_examples/``
(3 windows × base/LoRA; T0 windows preferred). Stops starting new windows after ``--max-wall-s``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
MIX_SR = 44_100  # Hz


def select_windows(n: int) -> List[Dict[str, Any]]:
    """Held-out windows (``omnimix.ace_lora.select_eval_windows``)."""
    from omnimix.ace_lora import select_eval_windows
    return select_eval_windows(n)


def default_ckpt() -> Optional[Path]:
    """Newest complete checkpoint of the real run, else of the dry run."""
    from omnimix.ace_lora import latest_checkpoint
    for rd in (PROJ / "runs" / "ace_lora", PROJ / "runs" / "ace_lora_dryrun"):
        ck = latest_checkpoint(rd)
        if ck is not None:
            return ck
    return None


def set_lora_enabled(decoder: Any, enabled: bool) -> int:
    """Enable/disable every PEFT LoRA layer of ``decoder``; returns the number of layers touched."""
    n = 0
    for m in decoder.modules():
        if hasattr(m, "enable_adapters") and hasattr(m, "lora_A"):
            m.enable_adapters(enabled)
            n += 1
    return n


def to_mix(y48: np.ndarray, n_ref: int) -> np.ndarray:
    """(C, n) 48 kHz -> (2, n_ref) 44.1 kHz float32 (trim/pad to the ground-truth length)."""
    import torch
    import torchaudio.functional as AF
    y = AF.resample(torch.from_numpy(np.ascontiguousarray(y48)), 48_000, MIX_SR).numpy()
    if y.shape[0] == 1:
        y = np.repeat(y, 2, 0)
    if y.shape[1] < n_ref:
        y = np.pad(y, ((0, 0), (0, n_ref - y.shape[1])))
    return y[:, :n_ref].astype(np.float32)


def metrics_row(gen: np.ndarray, gt: np.ndarray, s: Dict[str, Any], tracker: Any,
                gt_beats: Any) -> Dict[str, Any]:
    """All bridge metrics for one generated window ``gen`` (2, n) vs ground truth ``gt`` at 44.1 kHz."""
    from omnimix.audio_metrics import bpm_drift, lufs_dip, mrstft, nan_flag, seam_downbeat_hits
    s0, s1 = float(s["repaint_start_s"]), float(s["repaint_end_s"])
    a, b = int(round(s0 * MIX_SR)), int(round(s1 * MIX_SR))
    bpm_a = float(s["bpm"])
    bpm_b = float(s.get("bpm_y") or bpm_a)
    row: Dict[str, Any] = {"nan": bool(nan_flag(gen))}
    if row["nan"]:
        return row
    row["mrstft"] = mrstft(gen[:, a:b], gt[:, a:b], MIX_SR)
    beats, dbs = tracker(gen, MIX_SR)
    row.update(bpm_drift(beats, s0, s1, bpm_a, bpm_b))
    row.update(seam_downbeat_hits(dbs, gt_beats[1], s0, s1, 240.0 / bpm_a, 240.0 / bpm_b))
    row.update(lufs_dip(gen, MIX_SR, s0, s1))
    return row


def git_rev() -> str:
    try:
        return subprocess.run(["git", "-C", str(PROJ), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def summarise(rows: List[Dict[str, Any]], models: List[str]) -> Dict[str, Any]:
    """Per-model means/medians and the paired LoRA-vs-base MR-STFT comparison."""
    keys = ["mrstft", "bpm_drift", "seam_a_hit", "seam_b_hit", "seam_hit", "lufs_dip", "seconds"]
    out: Dict[str, Any] = {}
    for model in models:
        rs = [r for r in rows if r["model"] == model]
        m: Dict[str, Any] = {"n": len(rs), "nan_rate": float(np.mean([bool(r["nan"]) for r in rs])) if rs else None}
        for k in keys:
            v = np.array([float(r[k]) for r in rs if r.get(k) not in (None, "") and math.isfinite(float(r[k]))])
            m[f"{k}_mean"] = float(v.mean()) if len(v) else None
            m[f"{k}_median"] = float(np.median(v)) if len(v) else None
            m[f"{k}_n"] = int(len(v))
        out[model] = m
    gt = [r for r in rows if r["model"] == "base"]
    for k in ("gt_lufs_dip", "gt_bpm_drift"):
        v = np.array([float(r[k]) for r in gt if r.get(k) not in (None, "") and math.isfinite(float(r[k]))])
        out[f"ground_truth_{k[3:]}_mean"] = float(v.mean()) if len(v) else None
    base = {r["wid"]: r for r in rows if r["model"] == "base" and r.get("mrstft") not in (None, "")}
    for model in models[1:]:
        lora = {r["wid"]: r for r in rows if r["model"] == model and r.get("mrstft") not in (None, "")}
        common = sorted(set(base) & set(lora))
        if not common:
            continue
        d = np.array([float(lora[w]["mrstft"]) - float(base[w]["mrstft"]) for w in common])
        p = None
        try:
            from scipy.stats import wilcoxon
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        except Exception:  # noqa: BLE001 - scipy optional
            p = None
        key = "paired_mrstft" if model == "lora" else f"paired_mrstft_{model}"
        out[key] = {"n": len(common), "mean_diff_lora_minus_base": float(d.mean()),
                    "median_diff": float(np.median(d)), "frac_lora_better": float(np.mean(d < 0)),
                    "wilcoxon_p": p}
        if model == "lora":
            out["expectation_lora_mrstft_lt_base"] = bool(d.mean() < 0)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=60, help="held-out windows (>= 50)")
    ap.add_argument("--ckpt", default="", help="LoRA checkpoint dir (default: newest)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--csv", default=str(PROJ / "results" / "ace_lora_eval.csv"))
    ap.add_argument("--out-dir", default=str(PROJ / "results" / "T06_ace_eval"))
    ap.add_argument("--examples-dir", default=str(PROJ / "results" / "ace_examples"))
    ap.add_argument("--n-examples", type=int, default=3)
    ap.add_argument("--max-wall-s", type=float, default=1620.0)
    ap.add_argument("--max-gib", type=float, default=30.0)
    ap.add_argument("--no-best", action="store_true", help="skip the best-val-loss LoRA arm")
    args = ap.parse_args(argv)
    t_start = time.time()
    import soundfile as sf
    import torch
    from omnimix.ace_lora import load_handler, load_lora, repaint
    from omnimix.audio_metrics import BeatTracker, bpm_drift, lufs_dip
    from omnimix.captions import audio_bridge_caption, audio_bridge_metas

    ck = Path(args.ckpt) if args.ckpt else default_ckpt()
    if ck is None or not (ck / "lora.safetensors").exists():
        print("[eval] no LoRA checkpoint found", flush=True)
        return 2
    wins = select_windows(args.n)
    print(f"[eval] windows={len(wins)} tracks={len({w['source_track'] for w in wins})} ckpt={ck}", flush=True)
    h, hinfo = load_handler(args.max_gib)
    lmeta = load_lora(h.model.decoder, ck)
    n_layers = set_lora_enabled(h.model.decoder, False)
    lparams = {n: p for n, p in h.model.decoder.named_parameters() if "lora_" in n}
    sets = {"lora": {n: p.detach().clone() for n, p in lparams.items()}}
    names = {"base": "", "lora": ck.name}
    best = ck.parent / "best"
    if not args.no_best and (best / "DONE").exists():
        bstep = json.loads((best / "best.json").read_text())["step"]
        if f"ckpt_{bstep:06d}" != ck.name:
            from safetensors.torch import load_file
            sd = load_file(str(best / "lora.safetensors"))
            sets["lora_best"] = {n: sd[n].to(p.device, p.dtype) for n, p in lparams.items()}
            names["lora_best"] = f"best_step{bstep}"
    models = ["base"] + list(sets)
    active = {"name": "lora"}

    def activate(model: str) -> None:
        set_lora_enabled(h.model.decoder, model != "base")
        if model != "base" and active["name"] != model:
            with torch.no_grad():
                for n, p in lparams.items():
                    p.copy_(sets[model][n])
            active["name"] = model
    tracker = BeatTracker(device="cuda")
    ex_dir = Path(args.examples_dir)
    ex_dir.mkdir(parents=True, exist_ok=True)
    ordered = [w for w in wins if w.get("tier") == "T0"] + [w for w in wins if w.get("tier") != "T0"]
    ex_wids = {Path(w["audio_path"]).stem for w in ordered[:args.n_examples]}
    # Example windows first, so a wall-clock stop still leaves the example WAVs.
    wins = [w for w in wins if Path(w["audio_path"]).stem in ex_wids] + \
           [w for w in wins if Path(w["audio_path"]).stem not in ex_wids]
    rows: List[Dict[str, Any]] = []
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    fields = ["wid", "source_track", "tier", "model", "ckpt", "seed", "steps", "s0", "s1", "bridge_s", "bpm_a",
              "bpm_b", "key_a", "key_b", "mrstft", "bpm_drift", "bpm_measured", "n_ibi", "seam_a_hit",
              "seam_b_hit", "seam_hit", "n_ref_a", "n_ref_b", "lufs_bridge", "lufs_ctx", "lufs_dip",
              "gt_lufs_dip", "gt_bpm_drift", "nan", "seconds", "ok", "error"]
    f_csv = open(args.csv, "w", newline="")
    wr = csv.DictWriter(f_csv, fieldnames=fields, extrasaction="ignore")
    wr.writeheader()
    n_done = 0
    for i, s in enumerate(wins):
        if time.time() - t_start > args.max_wall_s:
            print(f"[eval] wall-clock guard after {i} windows", flush=True)
            break
        wid = Path(s["audio_path"]).stem
        gt, sr = sf.read(s["audio_path"], dtype="float32", always_2d=True)
        gt = gt.T
        if sr != MIX_SR:
            raise RuntimeError(f"{wid}: expected {MIX_SR} Hz, got {sr}")
        gt_b = tracker(gt, MIX_SR)
        s0, s1 = float(s["repaint_start_s"]), float(s["repaint_end_s"])
        bpm_a = float(s["bpm"])
        bpm_b = float(s.get("bpm_y") or bpm_a)
        key_a, key_b = s.get("keyscale") or "", s.get("keyscale_y") or s.get("keyscale") or ""
        cap = audio_bridge_caption(bpm_a, key_a, bpm_b, key_b, s.get("genre") or "electronic")
        metas = audio_bridge_metas(bpm_a, key_a)
        gt_dip = lufs_dip(gt, MIX_SR, s0, s1)["lufs_dip"]
        gt_drift = bpm_drift(gt_b[0], s0, s1, bpm_a, bpm_b)["bpm_drift"]
        for model in models:
            activate(model)
            base_row = {"wid": wid, "source_track": s["source_track"], "tier": s.get("tier"), "model": model,
                        "ckpt": names[model], "seed": args.seed, "steps": args.steps,
                        "s0": s0, "s1": s1, "bridge_s": s1 - s0, "bpm_a": bpm_a, "bpm_b": bpm_b, "key_a": key_a,
                        "key_b": key_b, "gt_lufs_dip": gt_dip, "gt_bpm_drift": gt_drift}
            try:
                y48, info = repaint(h, s["audio_path"], s0, s1, cap, int(metas["bpm"]), metas["keyscale"],
                                    seed=args.seed, steps=args.steps)
                base_row["seconds"] = info["seconds"]
                if y48 is None:
                    base_row.update(ok=False, nan=True, error=str(info.get("error"))[:200])
                else:
                    gen = to_mix(y48, gt.shape[1])
                    base_row.update(metrics_row(gen, gt, s, tracker, gt_b))
                    base_row["ok"] = not base_row["nan"]
                    if wid in ex_wids and not base_row["nan"]:
                        sf.write(str(ex_dir / f"{wid}_{model}.wav"), gen.T, MIX_SR, subtype="PCM_16")
            except Exception as e:  # noqa: BLE001 - record and continue
                base_row.update(ok=False, nan=False, error=f"{type(e).__name__}: {e}"[:200])
            rows.append(base_row)
            wr.writerow(base_row)
            f_csv.flush()
        n_done += 1
        if n_done % 5 == 0 or n_done <= 2:
            last = rows[-len(models):]
            print(f"[eval] {n_done}/{len(wins)} {wid} mrstft " + " ".join(f"{r['model']}={r.get('mrstft')}" for r in last)
                  + f" sec={last[-1].get('seconds')} t={time.time() - t_start:.0f}s", flush=True)
    f_csv.close()
    activate("lora")
    summ = summarise(rows, models)
    summ.update(n_windows=n_done, n_tracks=len({r["source_track"] for r in rows}), ckpt=str(ck),
                lora_layers=n_layers, wall_s=time.time() - t_start)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(summ, indent=1))
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "ckpt": str(ck), "lora": lmeta,
                                                     "handler": hinfo, "mix_sr": MIX_SR,
                                                     "selection": "val.json kind=ramp, sorted by wid, round-robin over source tracks"},
                                                    indent=1, default=str))
    (out_dir / "provenance.json").write_text(json.dumps({
        "script": "scripts/eval_ace_lora.py", "git_rev": git_rev(), "data": "data/r3/val.json",
        "csv": os.path.relpath(args.csv, PROJ), "examples": sorted(p.name for p in ex_dir.glob("*.wav")),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "torch": torch.__version__}, indent=1))
    print(f"[eval] summary {json.dumps(summ)}", flush=True)
    return 0 if n_done else 1


if __name__ == "__main__":
    sys.exit(main())
