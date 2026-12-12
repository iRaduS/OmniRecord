#!/usr/bin/env python
"""T12 (I1): compare planner checkpoints on the T05 held-out split with the pre-declared metric.

Metric (declared in the T12 brief, before the retrain was evaluated):
  primary   = macro-F1 of the video-transition classes at the target cuts (teacher-forced cut positions,
              argmax of ``vtrans_logits``; labels = union of target and predicted classes), pooled over all
              held-out planner sets (R5 val real + R5 val synthetic + R4 val);
  guard     = pooled cut F1 (+-1 beat, ``decode_edit`` cuts vs target cuts, same matching as
              ``scripts/eval_planner_coupler.py``) may not fall by more than 0.02 vs the reference.
A candidate wins if primary(candidate) > primary(reference) and the guard holds. With ``--promote`` the best
winner replaces ``runs/planner/best.pt`` (the reference is kept as ``runs/planner/best_t05.pt``).
Output: ``results/T12_planner_compare.json``.
Usage: python scripts/t12_eval_planner.py --ref runs/planner/best.pt --cand runs/planner_t12_bal/best.pt [...] [--promote]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "scripts"))

from omnimix import t05  # noqa: E402
import omnimix.data.datasets as ds  # noqa: E402
from omnimix.core import IGNORE, VIDEO_TRANSITIONS, decode_edit  # noqa: E402
from omnimix.t12 import macro_f1  # noqa: E402
from eval_planner_coupler import match_f1  # noqa: E402

MAX_CUT_F1_DROP = 0.02


@torch.no_grad()
def eval_ckpt(path: Path, loaders: Dict[str, Any], dev: torch.device) -> Dict[str, Any]:
    """Cut F1 and vtrans macro-F1 per held-out set and pooled; vtrans distribution at decoded cuts."""
    model = t05.load_planner(path, str(dev))
    res: Dict[str, Any] = {}
    pool = {"tp": 0, "np": 0, "nt": 0, "yt": [], "yp": [], "dec": []}
    for name, ld in loaders.items():
        tp = npred = ntgt = 0
        yt: List[int] = []
        yp: List[int] = []
        dec_vt: List[int] = []
        for b in ld:
            bd = t05.to_device(b, dev)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(bd["music"], bd["shots"])
            out = {k: v.float() if v.is_floating_point() else v for k, v in out.items()}
            segs = decode_edit(out, bd["beat_valid"])
            vlog = out["vtrans_logits"].cpu().numpy()
            tg = b["targets"]
            for i in range(len(b["ids"])):
                nb = int(b["beat_valid"][i].sum())
                tcut = [j for j in range(1, nb) if tg["cut"][i, j] > 0.5]
                cuts = [s[0] for s in segs[i][1:]]
                a, n_p, n_t = match_f1(cuts, tcut)
                tp, npred, ntgt = tp + a, npred + n_p, ntgt + n_t
                dec_vt += [int(s[3]) for s in segs[i][:-1]]  # transition_out of every segment followed by a cut
                vt_t = tg["vtrans"][i, :nb].numpy()
                for j in tcut:
                    if vt_t[j] != IGNORE:
                        yt.append(int(vt_t[j]))
                        yp.append(int(vlog[i, j].argmax()))
        p, r = tp / max(npred, 1), tp / max(ntgt, 1)
        res[name] = {"cut_f1_1beat": 2 * p * r / max(p + r, 1e-9), "cut_tp": tp, "cut_npred": npred, "cut_ntgt": ntgt,
                     "vtrans": macro_f1(yt, yp),
                     "decoded_vtrans_counts": {VIDEO_TRANSITIONS[c]: int(n) for c, n in
                                               zip(*np.unique(np.asarray(dec_vt, dtype=int), return_counts=True))}}
        for k, v in (("tp", tp), ("np", npred), ("nt", ntgt)):
            pool[k] += v
        pool["yt"] += yt
        pool["yp"] += yp
        pool["dec"] += dec_vt
    p, r = pool["tp"] / max(pool["np"], 1), pool["tp"] / max(pool["nt"], 1)
    res["pooled"] = {"cut_f1_1beat": 2 * p * r / max(p + r, 1e-9), "vtrans": macro_f1(pool["yt"], pool["yp"]),
                     "n_decoded_cuts": len(pool["dec"]),
                     "decoded_non_hard_share": float(np.mean([d != 0 for d in pool["dec"]])) if pool["dec"] else 0.0}
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", default="runs/planner/best.pt")
    ap.add_argument("--cand", nargs="+", required=True)
    ap.add_argument("--out", default="results/T12_planner_compare.json")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--promote", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0)
    snap = t05.use_snapshot()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store, bank = ds.AnalysisStore(), ds.ShotBank(ds.DATA / "r5")
    va = t05.planner_sets("val", store, bank)
    loaders = {}
    for kind in ("real", "synthetic"):
        sub = torch.utils.data.Subset(va["r5"], [i for i, it in enumerate(va["r5"].items) if it["kind"] == kind])
        loaders[f"r5_{kind}"] = torch.utils.data.DataLoader(sub, batch_size=args.batch, shuffle=False, num_workers=4,
                                                            collate_fn=ds.collate_planner)
    loaders["r4"] = torch.utils.data.DataLoader(va["r4"], batch_size=args.batch, shuffle=False, num_workers=4,
                                                collate_fn=ds.collate_planner)
    ref = PROJ / args.ref
    # if a previous --promote already replaced best.pt, the T05 reference lives in best_t05.pt
    if ref.name == "best.pt" and (ref.parent / "best_t05.pt").exists():
        ref = ref.parent / "best_t05.pt"
    out: Dict[str, Any] = {"rule": {"primary": "pooled vtrans macro-F1 at target cuts (higher wins)",
                                    "guard": f"pooled cut F1 (+-1 beat) drop <= {MAX_CUT_F1_DROP}",
                                    "split": "T05 snapshot val (R5 real + R5 synthetic + R4)"},
                           "snapshot": snap, "reference": str(ref.relative_to(PROJ)), "results": {}}
    out["results"]["reference"] = eval_ckpt(ref, loaders, dev)
    r_mf1 = out["results"]["reference"]["pooled"]["vtrans"]["macro_f1"]
    r_cf1 = out["results"]["reference"]["pooled"]["cut_f1_1beat"]
    best_c, best_m = None, r_mf1
    for c in args.cand:
        cp = PROJ / c
        if not cp.exists():
            out["results"][c] = {"error": "missing"}
            continue
        r = eval_ckpt(cp, loaders, dev)
        m, cf = r["pooled"]["vtrans"]["macro_f1"], r["pooled"]["cut_f1_1beat"]
        r["wins"] = bool(m > r_mf1 and cf >= r_cf1 - MAX_CUT_F1_DROP)
        r["delta_macro_f1"], r["delta_cut_f1"] = m - r_mf1, cf - r_cf1
        out["results"][c] = r
        if r["wins"] and m > best_m:
            best_c, best_m = c, m
    out["winner"] = best_c
    out["promoted"] = False
    if args.promote and best_c is not None:
        dst = PROJ / "runs" / "planner" / "best.pt"
        keep = dst.parent / "best_t05.pt"
        if not keep.exists():
            shutil.copy2(dst, keep)
        tmp = dst.with_suffix(".tmp")
        shutil.copy2(PROJ / best_c, tmp)
        tmp.replace(dst)
        out["promoted"] = True
        out["promoted_from"] = best_c
    out["time_s"] = time.time() - t0
    out["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    Path(PROJ / args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"ref_macro_f1": r_mf1, "ref_cut_f1": r_cf1, "winner": best_c, "promoted": out["promoted"],
                      **{c: {k: out["results"][c].get(k) for k in ("delta_macro_f1", "delta_cut_f1", "wins")}
                         for c in args.cand}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
