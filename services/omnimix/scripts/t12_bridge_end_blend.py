#!/usr/bin/env python
"""T12 (I3): measure the opt-in bridge end-frame blend on held-out val triplets.

Bridges are generated once by ``scripts/eval_bridges.py`` (variant ``l1``, 4 intra + 4 cross val triplets, 480x832,
33 frames, 30 steps, seed 42) into ``--work``; the blend is post-processing (``omnimix.t12.end_blend``), so every N
is scored on the same generated frames. Metrics as ``eval_bridges.score_one``: endpoint PSNR (dB) of the first/last
generated frame vs the start/end conditioning frame (the end conditioning frame is the real first frame of the next
shot), and flicker = mean |x_{t+1} - x_t| over consecutive frames and pixels ([0, 1] scale).
Pre-declared rule (T12 brief): the default becomes the N in {2, 4} with the highest mean endpoint PSNR only if it
improves endpoint PSNR over N = 0 and raises mean flicker by at most 10 %; else the default stays 0.
Output: ``results/T12_bridge_end_blend.json`` (+ per-pair CSV).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "scripts"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, default=PROJ / "data" / "t12_eval_bridges")
    ap.add_argument("--variant", default="l1")
    ap.add_argument("--ns", default="0,2,4")
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--out", type=Path, default=PROJ / "results" / "T12_bridge_end_blend.json")
    a = ap.parse_args()
    from PIL import Image
    from eval_bridges import done_rows, psnr, read_frames
    from omnimix.t12 import end_blend
    ns = [int(x) for x in a.ns.split(",")]
    trip = {t["pair_id"]: t for t in json.loads((a.work / "triplets.json").read_text())["triplets"]}
    rows = done_rows(a.work / a.variant)
    per: List[Dict[str, Any]] = []
    for pid, r in sorted(rows.items()):
        t = trip[pid]
        g = read_frames(Path(r["mp4"]), (a.width, a.height))
        ca = np.asarray(Image.open(t["start_image"]).convert("RGB").resize((a.width, a.height)), np.float32)[None] / 255
        cb = np.asarray(Image.open(t["end_image"]).convert("RGB").resize((a.width, a.height)), np.float32)[None] / 255
        for n in ns:
            gb = end_blend(g, cb[0], n)
            pf, pl = float(psnr(gb[:1], ca)[0]), float(psnr(gb[-1:], cb)[0])
            per.append({"pair_id": pid, "kind": t["kind"], "n": n, "frames": len(g), "endpoint_psnr_first": pf,
                        "endpoint_psnr_last": pl, "endpoint_psnr": (pf + pl) / 2,
                        "flicker": float(np.abs(np.diff(gb, axis=0)).mean()),
                        "flicker_max_step": float(np.abs(np.diff(gb, axis=0)).reshape(len(gb) - 1, -1).mean(1).max())})
    summ: Dict[str, Any] = {}
    for n in ns:
        sub = [p for p in per if p["n"] == n]
        summ[str(n)] = {k: float(np.mean([p[k] for p in sub])) for k in
                        ("endpoint_psnr_first", "endpoint_psnr_last", "endpoint_psnr", "flicker", "flicker_max_step")}
        summ[str(n)]["n_pairs"] = len(sub)
    b0 = summ[str(ns[0])]
    ok = {n: summ[str(n)]["endpoint_psnr"] > b0["endpoint_psnr"] and summ[str(n)]["flicker"] <= 1.10 * b0["flicker"]
          for n in ns if n > 0}
    cands = [n for n, v in ok.items() if v]
    default = max(cands, key=lambda n: summ[str(n)]["endpoint_psnr"]) if cands else 0
    out = {"rule": "default = argmax endpoint PSNR among N>0 that improve endpoint PSNR over N=0 with flicker <= 1.10x",
           "variant": a.variant, "work": str(a.work.relative_to(PROJ)), "n_pairs": len(rows), "summary": summ,
           "passes_rule": {str(k): v for k, v in ok.items()}, "chosen_default": default,
           "flicker_ratio": {str(n): summ[str(n)]["flicker"] / max(b0["flicker"], 1e-9) for n in ns}}
    a.out.write_text(json.dumps(out, indent=1))
    with open(a.out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0]) if per else ["pair_id"])
        w.writeheader()
        w.writerows(per)
    print(json.dumps({k: out[k] for k in ("n_pairs", "summary", "passes_rule", "chosen_default", "flicker_ratio")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
