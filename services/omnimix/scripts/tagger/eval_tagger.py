#!/usr/bin/env python
"""Tagger evaluation (T07): base Qwen3-VL zero-shot vs LoRA (and SigLIP) on the val windows.

Metrics per mode (``results/<exp>/metrics.json``, predictions in ``predictions.jsonl``):
- per-field accuracy against the **agreement labels** (val fields where Qwen3-VL zero-shot and SigLIP 2
  agree; note: for ``base`` this is ~1.0 by construction, because the labels were made from the same
  base model, prompt and greedy decoding; it is a reproduction check, not an independent accuracy);
- per-field accuracy against SigLIP 2 zero-shot labels (all val windows);
- per-field accuracy on the small hand-labelled gold set ``results/T07_gold/gold.json`` (if present;
  20 val clips labelled by an AI session from 3 frames each);
- JSON validity rate (complete JSON with legal values for all fields) and seconds per clip
  (batched generation wall time / clips; model load excluded and reported separately).

The base model is loaded once; the LoRA is attached with PEFT and disabled for the ``base`` pass.
Usage: python scripts/tagger/eval_tagger.py [--modes base,lora] [--lora runs/tagger/final] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from omnimix import tagger as T

PROJ = T.PROJ


def acc(preds: Dict[str, Dict[str, Any]], labels: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Per-field accuracy of ``preds`` against (possibly partial) ``labels``; missing prediction = wrong."""
    out: Dict[str, Any] = {}
    for f in T.FIELDS:
        pairs = [(preds.get(w, {}).get(f), lab[f]) for w, lab in labels.items() if f in lab]
        out[f] = {"n": len(pairs), "acc": round(float(np.mean([p == g for p, g in pairs])), 4) if pairs else None}
    accs = [v["acc"] for v in out.values() if v["acc"] is not None]
    out["_macro"] = round(float(np.mean(accs)), 4) if accs else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(PROJ / "data/v1/tagger/labels.jsonl"))
    ap.add_argument("--modes", default="base,lora")
    ap.add_argument("--lora", default="")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--exp", default="T07_tagger_eval")
    ap.add_argument("--gold", default=str(PROJ / "results/T07_gold/gold.json"))
    a = ap.parse_args()
    modes = [m for m in a.modes.split(",") if m]
    rows = [json.loads(l) for l in Path(a.labels).read_text().splitlines() if l.strip()]
    val = [r for r in rows if r["split"] == "val"]
    gold: Dict[str, Dict[str, Any]] = {}
    if Path(a.gold).exists():
        gold = {g["window_id"]: g["labels"] for g in json.loads(Path(a.gold).read_text())["items"]}
        known = {r["window_id"] for r in val}
        sel = {r["window_id"]: r for r in rows}
        val += [{"window_id": w, "split": "val", "clip_path": sel[w]["clip_path"] if w in sel else
                 json.loads(Path(a.gold).read_text())["clip_paths"][w], "agreed": {}, "siglip": {}}
                for w in gold if w not in known]
    if a.limit:
        val = val[:a.limit] + [r for r in val[a.limit:] if r["window_id"] in gold]
    lora = Path(a.lora) if a.lora else T.find_lora()
    if "lora" in modes and lora is None:
        print("no LoRA adapter found; evaluating base only", flush=True)
        modes = [m for m in modes if m != "lora"]
    t0 = time.time()
    qt = T.QwenTagger(lora=lora if "lora" in modes else None)
    load_s = time.time() - t0
    clips = []
    for r in val:
        clips.append(T.read_frames(PROJ / r["clip_path"], T.N_FRAMES))
    res: Dict[str, Any] = {"n_val": len(val), "n_gold": len(gold), "load_s": round(load_s, 1),
                           "lora": str(lora.relative_to(PROJ)) if lora and "lora" in modes else None, "modes": {}}
    out_dir = PROJ / "results" / a.exp
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_f = (out_dir / "predictions.jsonl").open("w")
    agreed = {r["window_id"]: r["agreed"] for r in val if r.get("agreed")}
    siglip = {r["window_id"]: r["siglip"] for r in val if r.get("siglip")}
    for mode in modes:
        ctx = qt.model.disable_adapter() if (mode == "base" and qt.lora is not None) else nullcontext()
        preds: Dict[str, Dict[str, Any]] = {}
        n_valid, gen_s = 0, 0.0
        with ctx:
            for i in range(0, len(clips), a.batch):
                tb = time.time()
                texts = qt.generate(clips[i:i + a.batch])
                gen_s += time.time() - tb
                for r, t in zip(val[i:i + a.batch], texts):
                    tags, ok = T.parse_tags(t)
                    preds[r["window_id"]] = tags
                    n_valid += ok
                    pred_f.write(json.dumps({"mode": mode, "window_id": r["window_id"], "raw": t, "tags": tags,
                                             "valid": ok}) + "\n")
        res["modes"][mode] = {
            "json_valid_rate": round(n_valid / max(1, len(val)), 4), "s_per_clip": round(gen_s / max(1, len(val)), 4),
            "acc_vs_agreement": acc(preds, agreed), "acc_vs_siglip": acc(preds, siglip),
            "acc_vs_gold": acc(preds, gold) if gold else None}
        print(mode, json.dumps({k: res["modes"][mode][k] for k in ("json_valid_rate", "s_per_clip")}),
              "agree-macro", res["modes"][mode]["acc_vs_agreement"]["_macro"],
              "gold-macro", (res["modes"][mode]["acc_vs_gold"] or {}).get("_macro"), flush=True)
    pred_f.close()
    if gold:  # SigLIP reference on the gold set (no GPU model needed beyond SigLIP)
        qt.unload()
        g_rows = [r for r in val if r["window_id"] in gold]
        st = T.tag_clips([PROJ / r["clip_path"] for r in g_rows], mode="siglip")
        res["siglip_acc_vs_gold"] = acc({r["window_id"]: s for r, s in zip(g_rows, st)}, gold)
        T.unload()
    res["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=1))
    (out_dir / "config.json").write_text(json.dumps({"modes": modes, "batch": a.batch, "limit": a.limit,
                                                     "frames": T.N_FRAMES, "max_visual_tokens": T.MAX_VISUAL_TOKENS,
                                                     "labels": a.labels, "gold": a.gold}, indent=1))
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=PROJ).stdout.strip()
    (out_dir / "provenance.json").write_text(json.dumps({"script": "scripts/tagger/eval_tagger.py", "git_head": git,
                                                         "seconds": round(time.time() - t0, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
