#!/usr/bin/env python
"""Build L2 val bridge pairs (first/last frame PNGs + l2_sample_id) from held-out rows of data/l2/index.csv (T08).

Usage: python scripts/l2/make_val_pairs.py --n-per-source 1 --sources r7_real,r6_gradual --out results/T08/val_pairs
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ / "src"))
from omnimix.l2.data import read_clip  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=PROJ / "data/l2/index.csv")
    ap.add_argument("--sources", default="r7_real,r6_gradual")
    ap.add_argument("--n-per-source", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=PROJ / "results/T08/val_pairs")
    a = ap.parse_args()
    idx = pd.read_csv(a.index, keep_default_na=False)
    a.out.mkdir(parents=True, exist_ok=True)
    pairs = []
    for s in a.sources.split(","):
        sub = idx[(idx.split == "val") & (idx.source == s)].sample(a.n_per_source, random_state=a.seed)
        for r in sub.itertuples():
            fr = read_clip(r.clip_path)
            p0, p1 = a.out / f"{r.sample_id}_start.png", a.out / f"{r.sample_id}_end.png"
            Image.fromarray(fr[0]).save(p0)
            Image.fromarray(fr[-1]).save(p1)
            pairs.append({"pair_id": r.sample_id, "kind": f"l2val_{s}", "start_image": str(p0), "end_image": str(p1),
                          "caption": r.caption, "l2_sample_id": r.sample_id, "video_id": r.video_id})
    (a.out / "pairs.json").write_text(json.dumps(pairs, indent=1))
    print(json.dumps([p["pair_id"] for p in pairs]))


if __name__ == "__main__":
    main()
