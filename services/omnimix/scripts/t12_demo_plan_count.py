#!/usr/bin/env python
"""T12 (I1): count the video transitions the learned planner proposes on the demo inputs, per planner checkpoint.

Runs the ``omnimix render`` stages up to the EDL (ingest, music analysis, sync, shot analysis, mix + edit plan;
same code and defaults as ``omnimix.pipeline.cli.render``: 2 min, seed 0, SigLIP tags) once per planner checkpoint
(``omnimix.plan.DEFAULT_PLANNER_CKPT`` swapped in-process; the coupler stays ``runs/coupler/best.pt``), and counts
``transition_out`` types before and after the pipeline's bridge policy (``--min-bridges-per-min 2``).
Output: ``results/T12_demo_plan_counts.json``.
Usage: python scripts/t12_demo_plan_count.py --ckpts runs/planner/best_t05.pt runs/planner/best.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--clips", type=Path, default=PROJ / "data" / "demo" / "clips")
    ap.add_argument("--masters", type=Path, default=PROJ / "data" / "demo" / "masters")
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-bridges-per-min", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=PROJ / "results" / "T12_demo_plan_counts.json")
    a = ap.parse_args()
    import numpy as np
    import torch
    import omnimix.plan as planmod
    from omnimix.pipeline import analysis, ingest, mix as mixmod
    from omnimix.pipeline.common import RunLog
    from omnimix.pipeline.edit import make_edl, promote_bridges, shot_inputs
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log = RunLog(None)
    t0 = time.time()
    clips = ingest.ingest(a.clips, log, workers=6, threads=4)
    masters = analysis.analyze_masters(analysis.list_masters(a.masters), device, True, log)
    sync_map = {}
    try:
        from omnimix.data.audio_io import load_audio
        from omnimix.pipeline import sync as syn
        import soundfile as sf
        m_audio = {m["id"]: load_audio(m["audio"], sr=syn.DEFAULT_SR, mono=True) for m in masters}
        c_audio = {}
        for c in clips:
            if c.audio:
                y, _ = sf.read(c.audio, dtype="float32")
                c_audio[c.id] = y if y.ndim == 1 else y.mean(1)
        sync_map = {r.clip: r for r in (syn.sync_clips(c_audio, m_audio, sr=syn.DEFAULT_SR) if c_audio else [])}
    except Exception as e:  # noqa: BLE001
        log.warn(f"sync failed ({e}) -> all clips free")
    rows, feats = analysis.analyze_shots(clips, sync_map, device, log)
    shots, meta = shot_inputs(rows, feats)
    res = {"inputs": {"clips": str(a.clips.relative_to(PROJ)), "masters": str(a.masters.relative_to(PROJ)),
                      "minutes": a.minutes, "seed": a.seed, "n_clips": len(clips), "n_shot_rows": len(rows)},
           "coupler": str(planmod.DEFAULT_COUPLER_CKPT.relative_to(PROJ)), "by_ckpt": {}}
    for ck in a.ckpts:
        planmod.DEFAULT_PLANNER_CKPT = PROJ / ck
        specs, _ = mixmod.choose_mix(masters, a.minutes, a.seed, log)
        edl, used = make_edl(specs, shots, meta, "learned", device, log, a.seed)
        ov = [t["n_beats"] for t in edl["audio_transitions"]]
        specs2, _ = mixmod.choose_mix(masters, a.minutes, a.seed, log, overlap_beats=ov)
        edl2, used2 = make_edl(specs2, shots, meta, used, device, log, a.seed)
        if abs(edl2["duration_s"] - 60 * a.minutes) <= abs(edl["duration_s"] - 60 * a.minutes):
            edl, used = edl2, used2
        before = Counter(s["transition_out"]["type"] for s in edl["shots"][:-1])
        e2 = copy.deepcopy(edl)
        promoted = promote_bridges(e2, feats, a.min_bridges_per_min, log)
        after = Counter(s["transition_out"]["type"] for s in e2["shots"][:-1])
        res["by_ckpt"][ck] = {"planner_used": used, "n_shots": len(edl["shots"]), "duration_s": edl["duration_s"],
                              "planner_transitions": dict(before),
                              "planner_non_hard": int(sum(v for k, v in before.items() if k != "hard_cut")),
                              "after_bridge_policy": dict(after), "n_promoted_by_policy": len(promoted),
                              "audio_techniques": [t["technique"] for t in edl["audio_transitions"]]}
        print(ck, json.dumps(res["by_ckpt"][ck]), flush=True)
    res["time_s"] = time.time() - t0
    res["warnings"] = list(log.warnings)
    a.out.write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
