#!/usr/bin/env python
"""T12 (I2): pre-declared promotion test of the ACE-Step LoRA v2 against v1 on T06's held-out R3 windows.

Arms: v1 = ``runs/ace_lora`` resolved as T06/T10 do (``best`` else newest complete ckpt); v2 = ``runs/ace_lora_v2``
resolved the same way. Windows: the 60 held-out windows of T06's evaluation, frozen in
``results/T12_ace_eval_windows.json`` (sample dicts, so later growth of ``data/r3/val.json`` cannot change them).
Same repaint request, seed 1234 and 8 turbo steps for both arms (``scripts/eval_ace_lora.py`` settings).
Rule: promote v2 iff >= 50 windows have finite outputs in both arms and mean MR-STFT(v2) < mean MR-STFT(v1).
Writes ``results/T12_ace_v2_eval.csv`` and ``results/T12_ace_promotion.json`` (read by
``omnimix.ace_promotion.promoted_v2``). Run by ``scripts/eval_ace_lora.sh`` when a v2 checkpoint exists.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "scripts"))
WIN_JSON = PROJ / "results" / "T12_ace_eval_windows.json"
T06_CSV = PROJ / "results" / "T06_ace_eval" / "by_ckpt" / "ace_lora_dryrun_ckpt_000040" / "ace_lora_eval.csv"
MIN_PAIRS = 50


def pinned_windows() -> List[Dict[str, Any]]:
    """T06's evaluation windows (by wid, in T06's order), frozen to ``WIN_JSON`` on first use."""
    if WIN_JSON.exists():
        return json.loads(WIN_JSON.read_text())["samples"]
    wids: List[str] = []
    with open(T06_CSV) as f:
        for r in csv.DictReader(f):
            if r["wid"] not in wids:
                wids.append(r["wid"])
    d = json.loads((PROJ / "data" / "r3" / "val.json").read_text())
    by = {Path(s["audio_path"]).stem: s for s in (d["samples"] if isinstance(d, dict) else d)}
    samples = [by[w] for w in wids if w in by]
    WIN_JSON.write_text(json.dumps({"source": str(T06_CSV.relative_to(PROJ)), "n_t06": len(wids),
                                    "n_found": len(samples), "missing": [w for w in wids if w not in by],
                                    "samples": samples}, indent=1))
    return samples


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--max-wall-s", type=float, default=1200.0)
    ap.add_argument("--max-gib", type=float, default=30.0)
    ap.add_argument("--csv", default=str(PROJ / "results" / "T12_ace_v2_eval.csv"))
    ap.add_argument("--out", default=str(PROJ / "results" / "T12_ace_promotion.json"))
    ap.add_argument("--v2-root", default=str(PROJ / "runs" / "ace_lora_v2"))
    args = ap.parse_args(argv)
    args.csv, args.out = str(PROJ / args.csv), str(PROJ / args.out)   # relative paths are relative to the repo
    t0 = time.time()
    import soundfile as sf
    import torch
    from safetensors.torch import load_file
    from eval_ace_lora import MIX_SR, metrics_row, set_lora_enabled, to_mix
    from omnimix.ace_lora import load_handler, load_lora, repaint
    from omnimix.ace_promotion import V1_ROOT, file_sig, resolve_run
    from omnimix.audio_metrics import BeatTracker
    from omnimix.captions import audio_bridge_caption, audio_bridge_metas

    v1, v2 = resolve_run(V1_ROOT), resolve_run(PROJ / args.v2_root)   # absolute --v2-root stays absolute
    rec: Dict[str, Any] = {"rule": f"promote v2 iff >= {MIN_PAIRS} paired finite windows and mean MR-STFT(v2) < v1",
                           "seed": args.seed, "steps": args.steps, "promote": False,
                           "v1_ckpt": str(v1.relative_to(PROJ)) if v1 else None,
                           "v2_ckpt": str(v2.relative_to(PROJ)) if v2 else None}
    if v1 is None or v2 is None:
        rec["reason"] = "missing v1 or v2 checkpoint"
        Path(args.out).write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec), flush=True)
        return 2
    rec["v2_sig"] = file_sig(v2)
    for name, ck in (("v1", v1), ("v2", v2)):
        bj = ck / "best.json"
        rec[f"{name}_best"] = json.loads(bj.read_text()) if bj.exists() else None
    wins = pinned_windows()
    h, hinfo = load_handler(args.max_gib)
    load_lora(h.model.decoder, v1)
    lparams = {n: p for n, p in h.model.decoder.named_parameters() if "lora_" in n}
    sd2 = load_file(str(v2 / "lora.safetensors"))
    if set(sd2) != set(lparams):
        rec["reason"] = f"v2 LoRA keys differ from v1 ({len(sd2)} vs {len(lparams)})"
        Path(args.out).write_text(json.dumps(rec, indent=1))
        return 3
    sets = {"v1": {n: p.detach().clone() for n, p in lparams.items()},
            "v2": {n: sd2[n].to(p.device, p.dtype) for n, p in lparams.items()}}
    set_lora_enabled(h.model.decoder, True)

    def activate(arm: str) -> None:
        with torch.no_grad():
            for n, p in lparams.items():
                p.copy_(sets[arm][n])

    tracker = BeatTracker(device="cuda")
    fields = ["wid", "source_track", "tier", "model", "ckpt", "seed", "steps", "mrstft", "bpm_drift", "seam_hit",
              "lufs_dip", "nan", "seconds", "ok", "error"]
    rows: List[Dict[str, Any]] = []
    with open(args.csv, "w", newline="") as f_csv:
        wr = csv.DictWriter(f_csv, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        for i, s in enumerate(wins):
            if time.time() - t0 > args.max_wall_s:
                print(f"[eval_v2] wall-clock guard after {i} windows", flush=True)
                break
            wid = Path(s["audio_path"]).stem
            gt, sr = sf.read(s["audio_path"], dtype="float32", always_2d=True)
            gt = gt.T
            gt_b = tracker(gt, MIX_SR)
            s0, s1 = float(s["repaint_start_s"]), float(s["repaint_end_s"])
            bpm_a = float(s["bpm"])
            bpm_b = float(s.get("bpm_y") or bpm_a)
            key_a, key_b = s.get("keyscale") or "", s.get("keyscale_y") or s.get("keyscale") or ""
            cap = audio_bridge_caption(bpm_a, key_a, bpm_b, key_b, s.get("genre") or "electronic")
            metas = audio_bridge_metas(bpm_a, key_a)
            for arm, ck in (("v1", v1), ("v2", v2)):
                activate(arm)
                row: Dict[str, Any] = {"wid": wid, "source_track": s["source_track"], "tier": s.get("tier"),
                                       "model": arm, "ckpt": str(ck.relative_to(PROJ)), "seed": args.seed,
                                       "steps": args.steps}
                try:
                    y48, info = repaint(h, s["audio_path"], s0, s1, cap, int(metas["bpm"]), metas["keyscale"],
                                        seed=args.seed, steps=args.steps)
                    row["seconds"] = info["seconds"]
                    if y48 is None:
                        row.update(ok=False, nan=True, error=str(info.get("error"))[:200])
                    else:
                        row.update(metrics_row(to_mix(y48, gt.shape[1]), gt, s, tracker, gt_b))
                        row["ok"] = not row["nan"] and bool(np.isfinite(row.get("mrstft", np.nan)))
                except Exception as e:  # noqa: BLE001 - record and continue
                    row.update(ok=False, nan=False, error=f"{type(e).__name__}: {e}"[:200])
                rows.append(row)
                wr.writerow(row)
                f_csv.flush()
            if i < 2 or (i + 1) % 10 == 0:
                print(f"[eval_v2] {i + 1}/{len(wins)} {wid} " + " ".join(
                    f"{r['model']}={r.get('mrstft')}" for r in rows[-2:]) + f" t={time.time() - t0:.0f}s", flush=True)
    by: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["wid"], {})[r["model"]] = r
    pairs = [(d["v1"], d["v2"]) for d in by.values() if "v1" in d and "v2" in d and d["v1"]["ok"] and d["v2"]["ok"]]
    m1 = np.array([a["mrstft"] for a, _ in pairs], float)
    m2 = np.array([b["mrstft"] for _, b in pairs], float)
    rec.update(n_windows=len(by), n_pairs=len(pairs), wall_s=time.time() - t0, csv=str(Path(args.csv).relative_to(PROJ)),
               windows=str(WIN_JSON.relative_to(PROJ)), handler=hinfo)
    if len(pairs):
        d = m2 - m1
        rec.update(v1_mrstft_mean=float(m1.mean()), v2_mrstft_mean=float(m2.mean()), v1_mrstft_median=float(np.median(m1)),
                   v2_mrstft_median=float(np.median(m2)), diff_mean=float(d.mean()), n_v2_better=int((d < 0).sum()))
        for k in ("bpm_drift", "seam_hit", "lufs_dip"):
            for arm, idx in (("v1", 0), ("v2", 1)):
                v = np.array([p[idx].get(k, np.nan) for p in pairs], float)
                rec[f"{arm}_{k}_mean"] = float(np.nanmean(v)) if np.isfinite(v).any() else None
        try:
            from scipy.stats import wilcoxon
            rec["wilcoxon_p"] = float(wilcoxon(m2, m1).pvalue)
        except Exception:  # noqa: BLE001
            rec["wilcoxon_p"] = None
        rec["promote"] = bool(len(pairs) >= MIN_PAIRS and m2.mean() < m1.mean())
    rec["reason"] = ("v2 mean MR-STFT lower on the pinned windows" if rec["promote"] else
                     "v1 kept: v2 not lower" if len(pairs) >= MIN_PAIRS else f"v1 kept: only {len(pairs)} paired windows")
    rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    Path(args.out).write_text(json.dumps(rec, indent=1, default=str))
    print(f"[eval_v2] {json.dumps({k: rec.get(k) for k in ('n_pairs', 'v1_mrstft_mean', 'v2_mrstft_mean', 'promote')})}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
