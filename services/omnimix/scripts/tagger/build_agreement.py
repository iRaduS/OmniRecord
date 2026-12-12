#!/usr/bin/env python
"""R9 step 2 (T07): agreement pseudo-labels = fields where Qwen3-VL zero-shot and SigLIP 2 zero-shot agree.

SigLIP side:
- ``scene`` / ``tod`` / ``camera``: T03's tags (``data/v1/tags.csv``; includes T03's motion "static" rule);
- the other fields: SigLIP 2 zero-shot on T03's cached window embeddings (``data/v1/siglip/windows.npy``,
  mean of the L2-normalised first/middle/last frames) with :data:`omnimix.tagger.EXTRA_CONCEPTS`.

Outputs
- ``data/v1/tagger/labels.jsonl``: ``{window_id, split, clip_path, qwen, siglip, agreed, n_agreed}``;
- ``results/T07_labels/{metrics,config,provenance}.json``: per-field agreement rate, Cohen's kappa, label
  counts, per split.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from omnimix import tagger as T

PROJ = T.PROJ
TD = PROJ / "data" / "v1" / "tagger"
RES = PROJ / "results" / "T07_labels"


def kappa(a: List[Any], b: List[Any]) -> float:
    """Cohen's kappa of two label lists (nan if undefined)."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / n / n
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def main() -> int:
    t0 = time.time()
    sel = pd.read_csv(TD / "selection.csv").set_index("window_id")
    recs = [json.loads(l) for l in (TD / "qwen_zeroshot.jsonl").read_text().splitlines() if l.strip()]
    recs = {r["window_id"]: r for r in recs}  # last record wins
    t03 = pd.read_csv(PROJ / "data" / "v1" / "tags.csv").drop_duplicates("window_id", keep="last").set_index("window_id")
    idx = pd.read_csv(PROJ / "data" / "v1" / "siglip" / "windows_index.csv")
    row_of = {w: i for i, w in enumerate(idx["window_id"])}
    emb = np.load(PROJ / "data" / "v1" / "siglip" / "windows.npy", mmap_mode="r")
    ids = [w for w in recs if w in row_of and w in t03.index and w in sel.index]
    sig = T.SiglipTagger(device="cpu")
    allm = sig.margins(np.asarray(emb, dtype=np.float32))  # corpus = every T03 window
    calib = {f: {"mean": float(allm[f].mean()), "std": float(allm[f].std()), "z": z,
                 "corpus_pos_rate": round(float(((allm[f] - allm[f].mean()) / allm[f].std() > z).mean()), 4)}
             for f, z in T.CALIB_Z.items()}
    T.CALIB_PATH.write_text(json.dumps(calib, indent=1))
    sig.calib = calib
    X = np.asarray(emb[[row_of[w] for w in ids]], dtype=np.float32)
    st_v1 = sig.tags_from_emb(X, calibrated=False)
    st = sig.tags_from_emb(X)
    sig.unload()
    rows: List[Dict[str, Any]] = []
    v1_agree = {f: [] for f in T.CALIB_Z}
    for w, s, s1 in zip(ids, st, st_v1):
        for f in T.CALIB_Z:
            if f in recs[w].get("tags", {}):
                v1_agree[f].append(recs[w]["tags"][f] == s1[f])
        for f in ("scene", "tod", "camera"):
            s[f] = t03.loc[w, f]
        s = {f: s[f] for f in T.FIELDS}
        q = recs[w].get("tags", {})
        agreed = {f: q[f] for f in T.FIELDS if f in q and q[f] == s[f]}
        rows.append({"window_id": w, "split": sel.loc[w, "split"], "clip_path": sel.loc[w, "clip_path"],
                     "qwen_valid": bool(recs[w].get("valid")), "qwen": q, "siglip": s, "agreed": agreed,
                     "n_agreed": len(agreed)})
    with (TD / "labels.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=lambda o: bool(o) if isinstance(o, np.bool_) else str(o)) + "\n")
    m: Dict[str, Any] = {"n_selected": int(len(sel)), "n_qwen_records": len(recs), "n_with_siglip": len(rows),
                         "qwen_json_valid_rate": round(float(np.mean([r["qwen_valid"] for r in rows])), 4)}
    for split in ("all", "train", "val"):
        rr = [r for r in rows if split == "all" or r["split"] == split]
        per: Dict[str, Any] = {}
        for f in T.FIELDS:
            pr = [r for r in rr if f in r["qwen"]]
            a = [r["qwen"][f] for r in pr]
            b = [r["siglip"][f] for r in pr]
            agree = [x == y for x, y in zip(a, b)]
            per[f] = {"n": len(pr), "agreement": round(float(np.mean(agree)), 4) if pr else None,
                      "kappa": round(kappa(a, b), 4) if pr else None,
                      "qwen_dist": dict(Counter(map(str, a))), "siglip_dist": dict(Counter(map(str, b))),
                      "agreed_dist": dict(Counter(str(x) for x, g in zip(a, agree) if g))}
        m[split] = {"n_windows": len(rr), "per_field": per,
                    "mean_fields_agreed": round(float(np.mean([r["n_agreed"] for r in rr])), 3) if rr else None,
                    "windows_with_0_agreed": sum(r["n_agreed"] == 0 for r in rr)}
    m["siglip_v1_plain_softmax_agreement_all"] = {f: round(float(np.mean(v)), 4) for f, v in v1_agree.items() if v}
    m["siglip_calibration"] = calib
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "metrics.json").write_text(json.dumps(m, indent=1))
    (RES / "config.json").write_text(json.dumps({
        "siglip_scene_tod_camera": "data/v1/tags.csv (T03)", "siglip_other_fields": "EXTRA_CONCEPTS on windows.npy",
        "qwen": {"frames": T.N_FRAMES, "max_visual_tokens": T.MAX_VISUAL_TOKENS, "prompt": T.PROMPT,
                 "decoding": "greedy", "dtype": "fp16", "attn": "sdpa"},
        "extra_concepts": {k: {str(v): p for v, p in d.items()} for k, d in T.EXTRA_CONCEPTS.items()}}, indent=1))
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=PROJ).stdout.strip()
    (RES / "provenance.json").write_text(json.dumps({
        "script": "scripts/tagger/build_agreement.py", "git_head": git, "seconds": round(time.time() - t0, 1),
        "inputs": ["data/v1/tagger/selection.csv", "data/v1/tagger/qwen_zeroshot.jsonl", "data/v1/tags.csv",
                   "data/v1/siglip/windows.npy"], "outputs": ["data/v1/tagger/labels.jsonl"],
        "licence_tier": "T1 (V1 footage, research-only)"}, indent=1))
    print(json.dumps({s: {f: m[s]["per_field"][f]["agreement"] for f in T.FIELDS} for s in ("train", "val")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
