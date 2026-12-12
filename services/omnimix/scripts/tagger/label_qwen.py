#!/usr/bin/env python
"""R9 step 1 (T07): sample V1 windows and run Qwen3-VL-8B zero-shot JSON tagging over them.

- Selection (seed 0, held out by source video as in T03): ``--n-train`` train and ``--n-val`` val windows
  from ``data/v1/windows.csv`` (clip_exists == 1, qa_flagged == 0), spread evenly over source videos.
  Written once to ``data/v1/tagger/selection.csv`` (frozen).
- Output (append-only, resumable): ``data/v1/tagger/qwen_zeroshot.jsonl``, one record per window:
  ``{window_id, split, raw, tags, valid, nonfinite, batch_s}``. Val windows are processed first.
- ``--max-min`` wall-clock guard [min]; ``--limit`` for smoke tests.

Usage: python scripts/tagger/label_qwen.py [--n-train 3000 --n-val 300 --batch 16 --max-min 40]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from omnimix import tagger as T

PROJ = T.PROJ
OUT_DIR = PROJ / "data" / "v1" / "tagger"


def select(n_train: int, n_val: int, seed: int = 0) -> pd.DataFrame:
    """Round-robin over source videos (shuffled) so every video contributes; frozen after the first call."""
    sel = OUT_DIR / "selection.csv"
    if sel.exists():
        return pd.read_csv(sel)
    w = pd.read_csv(PROJ / "data" / "v1" / "windows.csv")
    w = w[(w.clip_exists == 1) & (w.qa_flagged == 0)]
    rng = np.random.default_rng(seed)
    parts = []
    for split, n in (("val", n_val), ("train", n_train)):
        d = w[w.split == split].sample(frac=1.0, random_state=seed)
        d = d.assign(_r=d.groupby("video_id").cumcount()).sort_values(["_r", "video_id"]).head(n)
        parts.append(d[["window_id", "video_id", "split", "clip_path"]])
    out = pd.concat(parts, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(sel, index=False)
    print(f"selection: {dict(out.split.value_counts())}, videos {out.video_id.nunique()} (rng {rng.integers(9)})")
    return out


class Clips(Dataset):
    """Decodes ``N_FRAMES`` frames per window (CPU workers)."""

    def __init__(self, rows: pd.DataFrame) -> None:
        self.rows = rows.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows.iloc[i]
        try:
            return r.window_id, r.split, T.read_frames(PROJ / r.clip_path, T.N_FRAMES)
        except Exception as e:  # noqa: BLE001 - unreadable clip is recorded, not fatal
            return r.window_id, r.split, repr(e)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-min", type=float, default=40.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mem-fraction", type=float, default=24 / 32)
    ap.add_argument("--out", default=str(OUT_DIR / "qwen_zeroshot.jsonl"))
    a = ap.parse_args()
    t_start = time.time()
    torch.manual_seed(0)
    sel = select(a.n_train, a.n_val)
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["window_id"] for l in out.read_text().splitlines() if l.strip()}
    todo = sel[~sel.window_id.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"todo {len(todo)} (done {len(done)})", flush=True)
    if todo.empty:
        return 0
    qt = T.QwenTagger(mem_fraction=a.mem_fraction)
    print(f"model loaded in {time.time() - t_start:.0f}s", flush=True)
    dl = DataLoader(Clips(todo), batch_size=a.batch, num_workers=6, collate_fn=lambda b: b, prefetch_factor=2)
    n = 0
    t0 = time.time()
    with out.open("a") as fh:
        for batch in dl:
            ok = [b for b in batch if not isinstance(b[2], str)]
            for wid, split, err in (b for b in batch if isinstance(b[2], str)):
                fh.write(json.dumps({"window_id": wid, "split": split, "raw": "", "tags": {}, "valid": False,
                                     "error": err}) + "\n")
            if ok:
                tb = time.time()
                texts = T.QwenTagger.generate(qt, [b[2] for b in ok])
                dt = time.time() - tb
                for (wid, split, _), txt in zip(ok, texts):
                    tags, valid = T.parse_tags(txt)
                    fh.write(json.dumps({"window_id": wid, "split": split, "raw": txt, "tags": tags, "valid": valid,
                                         "batch_s": round(dt, 3), "batch_n": len(ok)}) + "\n")
            fh.flush()
            n += len(batch)
            el = time.time() - t0
            if n % (a.batch * 10) == 0 or n == len(todo):
                print(f"{n}/{len(todo)} {el / n:.3f}s/clip peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB",
                      flush=True)
            if (time.time() - t_start) / 60 > a.max_min:
                print(f"wall guard hit after {n} clips", flush=True)
                break
    print(f"done {n} clips in {time.time() - t0:.0f}s ({(time.time() - t0) / max(n, 1):.3f}s/clip), "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
