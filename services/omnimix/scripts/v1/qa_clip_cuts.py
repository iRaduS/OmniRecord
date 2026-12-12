#!/usr/bin/env python3
"""T03 QA: flag clips of data/v1/windows_base.csv that contain a cut-like jump (heuristic).

For each intra clip: gray 160x90 consecutive |diff| (0-1); flag if max >= 0.12 and max >= 8x (median + 0.01).
Writes data/v1/windows_qa_flags.csv (window_id, max_diff, ratio, argmax_idx, flagged). Usage: qa_clip_cuts.py [workers]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[2]


def one(p: str) -> tuple[float, float, int]:
    """Return (max diff, max/(median+0.01), argmax index) over consecutive frames of clip ``p``."""
    cap = cv2.VideoCapture(str(PROJ / p))
    prev, d = None, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        if prev is not None:
            d.append(float(np.abs(g - prev).mean()))
        prev = g
    a = np.array(d)
    return float(a.max()), float(a.max() / (np.median(a) + 0.01)), int(a.argmax())


if __name__ == "__main__":
    cv2.setNumThreads(1)
    df = pd.read_csv(PROJ / "data/v1/windows_base.csv")
    intra = df[df["type"] == "intra"]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as pool:
        res = pool.map(one, intra["clip_path"].tolist(), chunksize=16)
    out = pd.DataFrame({"window_id": intra["window_id"].values, "max_diff": [r[0] for r in res],
                        "ratio": [r[1] for r in res], "argmax_idx": [r[2] for r in res]})
    out["flagged"] = (out["max_diff"] >= 0.12) & (out["ratio"] >= 8)
    out.to_csv(PROJ / "data/v1/windows_qa_flags.csv", index=False)
    print("intra clips", len(out), "flagged", int(out["flagged"].sum()), f"({out['flagged'].mean():.3%})")
    m = intra.merge(out, on="window_id")
    print("flagged share by split:", m.groupby("split")["flagged"].mean().round(4).to_dict())
    print("flagged argmax idx<=1 or >=30 (edge, likely 1-frame shift):", int(((out.flagged) & ((out.argmax_idx <= 1) | (out.argmax_idx >= 30))).sum()))
