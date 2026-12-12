"""T14: clip-usage statistics before/after the shot-diversity fix + root-cause diagnostics of the learned planner.

Re-plans the inputs of a pipeline render (``<render>/work/shots.parquet``, ``shots_siglip.npy`` and the EDL's track
specs) with both planners, diversity off/on, applies the pipeline bridge policy and writes the stats JSON.

usage: python scripts/t14_diversity.py --render renders/preview_full_1357 [--after renders/preview_full_t14]
       --out results/T14_diversity.json
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import omnimix.plan as P
from omnimix import diversity as dv
from omnimix.pipeline.edit import bridge_pairs, promote_bridges, shot_inputs


class _Log:
    """Minimal RunLog stand-in (info/warn to a list)."""

    def __init__(self):
        self.lines = []

    def info(self, m):
        self.lines.append(m)

    def warn(self, m):
        self.lines.append("WARN " + m)


def usage(edl: dict, feats: np.ndarray) -> dict:
    u = dv.clip_usage(edl, lambda s: Path(s["path"]).stem)
    br = bridge_pairs(edl, feats)
    u["bridges"] = br
    u["n_bridges_same_clip"] = int(sum(b["clip_a"] == b["clip_b"] for b in br))
    return u


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", default="renders/preview_full_1357")
    ap.add_argument("--after", default=None, help="render dir made with the fix (its edl.json is summarised)")
    ap.add_argument("--out", default="results/T14_diversity.json")
    ap.add_argument("--per-min", type=float, default=2.0)
    a = ap.parse_args()
    rd = Path(a.render)
    rows = pd.read_parquet(rd / "work" / "shots.parquet").to_dict("records")
    feats = np.load(rd / "work" / "shots_siglip.npy")
    edl0 = json.loads((rd / "edl.json").read_text())
    specs = [P.TrackSpec(analysis=t["analysis"], audio=t["audio"], b0=t["b0"], b1=t["b1"], name=t["name"])
             for t in edl0["tracks"]]
    shots, meta = shot_inputs(rows, feats)
    clip_of = np.array([Path(m["path"]).stem for m in meta])
    res = {"inputs": {"render": str(rd), "n_shots_pool": len(meta), "n_clips_pool": int(len(set(clip_of))),
                      "n_anchored_shots": int(np.sum(shots["anchored"])),
                      "shots_per_clip": dict(Counter(clip_of.tolist()).most_common())},
           "before_render_edl": usage(edl0, feats)}

    # root cause: capture the learned pointer logits
    cap = {}
    orig = P.decode_edit

    def spy(out, valid, *k, **kw):
        cap["out"] = {x: v.detach().float().cpu() for x, v in out.items() if torch.is_tensor(v)}
        return orig(out, valid, *k, **kw)
    P.decode_edit = spy
    torch.manual_seed(0)
    np.random.seed(0)
    plans = {}
    for planner in ("learned", "rules"):
        for div in ("off", "on"):
            e = P.plan(specs, shots, meta, planner=planner, device="cuda" if torch.cuda.is_available() else "cpu",
                       diversity=div)
            errs = P.validate_edl(e)
            log = _Log()
            prom = promote_bridges(e, feats, a.per_min, log)
            r = usage(e, feats)
            r.update({"valid": not errs, "errors": errs[:3], "n_promoted": len(prom),
                      "diversity_stats": {k: v for k, v in e["diversity"].items() if k != "first_pass"},
                      "duration_s": e["duration_s"]})
            plans[f"{planner}_{div}"] = r
            if planner == "learned" and div == "off":
                L = cap["out"]["shot_logits"][0].numpy()
                av = cap["out"]["avail"][0].numpy().astype(bool)
                nb = int(cap["out"]["cut_logits"].shape[1])
                L = L[:nb]
                am = L.argmax(1)
                col = np.where(av, L, np.nan)
                colmean = np.nanmean(col, 0)
                resid = col - np.nanmean(col, 1, keepdims=True)
                v_shot = float(np.nanvar(colmean - np.nanmean(colmean)))
                v_beat = float(np.nanvar(resid - colmean[None, :] + np.nanmean(colmean)))
                top = Counter(clip_of[am].tolist()).most_common(3)
                srt = np.sort(L, 1)
                res["root_cause_learned"] = {
                    "n_beats": nb, "argmax_distinct_shots": int(len(set(am.tolist()))),
                    "argmax_distinct_clips": int(len(set(clip_of[am].tolist()))),
                    "argmax_top_clips": top,
                    "argmax_share_top2_clips": round(sum(c for _, c in top[:2]) / nb, 3),
                    "var_per_shot_mean_logit": round(v_shot, 3), "var_beat_dependent_residual": round(v_beat, 3),
                    "share_static_per_shot": round(v_shot / (v_shot + v_beat), 3),
                    "median_top1_minus_top10_logit": round(float(np.median(srt[:, -1] - srt[:, -10])), 3),
                    "decode_edit_memory": "only the shot on screen is excluded at a cut (sc[cur] = -1e4)"}
    P.decode_edit = orig
    res["replans"] = plans
    if a.after:
        ea = json.loads((Path(a.after) / "edl.json").read_text())
        fa = np.load(Path(a.after) / "work" / "shots_siglip.npy")
        res["after_render_edl"] = usage(ea, fa)
        res["after_render_edl"]["diversity_stats"] = {k: v for k, v in ea.get("diversity", {}).items()
                                                      if k != "first_pass"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    s = {k: (v["distinct_clips"], v["max_per_clip"], v["adjacent_same_clip"], v.get("n_bridges_same_clip"),
             v.get("diversity_stats", {}).get("final", {}).get("cap")) for k, v in plans.items()}
    print(json.dumps({"root_cause": res.get("root_cause_learned"), "replans(distinct,max,adj_same,br_same,cap)": s,
                      "before": (res["before_render_edl"]["distinct_clips"], res["before_render_edl"]["max_per_clip"])},
                     default=str))


if __name__ == "__main__":
    main()
