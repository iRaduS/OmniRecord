#!/usr/bin/env python
"""T07 gold set: contact sheets (first/middle/last frame) of the first 20 val windows of the frozen
selection (one per source video), 4 clips per PNG, for hand-labelling. Writes tmp/T07/gold/sheet_*.png
and results/T07_gold/items.json (window ids + clip paths)."""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
import pandas as pd

from omnimix import tagger as T

PROJ = T.PROJ


def main() -> int:
    sel = pd.read_csv(PROJ / "data/v1/tagger/selection.csv")
    g = sel[sel.split == "val"].drop_duplicates("video_id").head(20)
    items = []
    for k in range(0, len(g), 4):
        rows = []
        for j, r in enumerate(g.iloc[k:k + 4].itertuples()):
            fr, *_ = T.read_frames(PROJ / r.clip_path, 9)
            three = [cv2.resize(np.ascontiguousarray(fr[i][:, :, ::-1]), (416, 240)) for i in (0, 4, 8)]
            row = np.concatenate(three, axis=1)
            cv2.putText(row, f"G{k + j:02d}", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
            rows.append(row)
            items.append({"gid": f"G{k + j:02d}", "window_id": r.window_id, "clip_path": r.clip_path})
        cv2.imwrite(str(PROJ / f"tmp/T07/gold/sheet_{k // 4}.png"), np.concatenate(rows, axis=0))
    (PROJ / "results/T07_gold/items.json").write_text(json.dumps(items, indent=1))
    print(len(items))
    return 0


if __name__ == "__main__":
    sys.exit(main())
