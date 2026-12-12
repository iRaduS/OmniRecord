"""Edit planning: shot table (``docs/EDL_SCHEMA.md`` section 1) -> EDL via ``omnimix.plan.plan``.

``planner="learned"`` uses ``runs/planner/best.pt`` + ``runs/coupler/best.pt``; when either checkpoint is missing or the
learned planner raises, the pipeline falls back to the rules planner (``rules.py``) and logs a warning.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from omnimix.pipeline.common import RunLog


def shot_inputs(rows: Sequence[Dict[str, Any]], feats: np.ndarray) -> Tuple[Dict[str, np.ndarray], List[dict]]:
    """Shot-table rows + SigLIP features -> (ShotTokenizer fields, per-shot metadata), as ``plan.load_shot_table``."""
    import omnimix.data.datasets as ds
    n = len(rows)

    def col(c, dtype=np.float32):
        return np.asarray([r[c] for r in rows], dtype)
    shots = {"feat": np.asarray(feats, np.float32), "shot_type": col("shot_type", np.int64),
             "source_type": col("source_type", np.int64),
             "quality": np.stack([col(c) for c in ds.QUALITY_COLS], 1),
             "motion": np.stack([col("motion_mag"), col("motion_dir")], 1), "artist_visible": col("artist_visible"),
             "anchored": col("anchored", bool), "track_id": col("track_id", np.int64), "t_start": col("t_start"),
             "t_end": col("t_end"), "valid": np.ones(n, bool)}
    meta = [{"shot_id": r["shot_id"], "path": r["path"], "src_in_s": float(r["src_in_s"]),
             "src_out_s": float(r["src_out_s"])} for r in rows]
    return shots, meta


def resolve_planner(planner: str, log: RunLog) -> Tuple[str, Dict[str, Optional[str]]]:
    """Requested planner -> (planner actually used, checkpoints). Missing checkpoints -> rules + warning."""
    from omnimix.plan import DEFAULT_COUPLER_CKPT, DEFAULT_PLANNER_CKPT
    if planner == "rules":
        return "rules", {"planner": None, "coupler": None}
    miss = [str(p) for p in (DEFAULT_PLANNER_CKPT, DEFAULT_COUPLER_CKPT) if not Path(p).exists()]
    if miss:
        log.warn(f"planner: learned checkpoint(s) missing {miss} -> rules planner")
        return "rules", {"planner": None, "coupler": None}
    return "learned", {"planner": str(DEFAULT_PLANNER_CKPT), "coupler": str(DEFAULT_COUPLER_CKPT)}


def make_edl(tracks: Sequence[Any], shots: Dict[str, np.ndarray], meta: List[dict], planner: str, device: str,
             log: RunLog, seed: int = 0, diversity: Any = "on", shot_bias: Optional[np.ndarray] = None,
             rule_cfg: Any = None, audio_plan: Optional[List[dict]] = None) -> Tuple[Dict[str, Any], str]:
    """Plan + validate. Returns (EDL, planner used). Learned failures fall back to rules (warning).
    ``diversity`` = "on" | "off" | a ``DiversityConfig``: shot-diversity constraints in decoding (``omnimix.diversity``).
    ``shot_bias`` / ``rule_cfg``: per-shot selection bias and rules-planner config (``omnimix.service.recipes``).
    ``audio_plan``: transitions of an earlier plan of the same tracks, reused as they are (``omnimix.plan.plan``)."""
    import torch
    from omnimix import rules
    from omnimix.plan import plan, validate_edl
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = rule_cfg or rules.RuleConfig()
    if hasattr(cfg, "seed"):
        cfg.seed = seed
    used = planner
    try:
        edl = plan(tracks, shots, meta, planner=planner, device=device, rule_cfg=cfg, diversity=diversity,
                   shot_bias=shot_bias, audio_plan=audio_plan)
    except Exception as e:  # noqa: BLE001
        if planner != "learned":
            raise
        log.warn(f"planner: learned planner failed ({type(e).__name__}: {e}) -> rules planner"[:300])
        used = "rules"
        edl = plan(tracks, shots, meta, planner="rules", device=device, rule_cfg=cfg, diversity=diversity,
                   shot_bias=shot_bias, audio_plan=audio_plan)
    errs = validate_edl(edl)
    if errs:
        raise ValueError(f"EDL failed validation: {errs[:5]}")
    dvs = edl.get("diversity", {})
    raw, fin = dvs.get("planner_raw", {}), dvs.get("final", {})
    log.info(f"diversity {getattr(diversity, 'enabled', diversity)}: planner raw {raw.get('distinct_clips')} clips (max {raw.get('max_per_clip')}"
             f"/clip)" + (f" -> {fin.get('distinct_clips')} of {fin.get('n_usable_clips')} usable clips, max "
                          f"{fin.get('max_per_clip')}/clip (cap {fin.get('cap')}), relaxations "
                          f"{fin.get('relaxations')}" if fin else ""))
    return edl, used


def promote_bridges(edl: Dict[str, Any], feats: np.ndarray, per_min: float, log: RunLog,
                    min_gap_beats: int = 16, min_shot_beats: int = 3) -> List[Dict[str, Any]]:
    """Pipeline bridge policy: generated bridges join different clips (T14). Planner bridges between two shots of
    the same clip become hard cuts (``demoted_same_clip``) when the pool has more than one clip. Then, if the plan
    has fewer than ``per_min`` generated bridges per minute, promote hard cuts (not audio-transition impact cuts)
    between shots of >= ``min_shot_beats`` beats, >= ``min_gap_beats`` beats from any other bridge: cross-clip
    cuts only (same-clip cuts only if no cross-clip candidate exists), phrase starts first, then the lowest
    SigLIP cosine. Edits the EDL in place (``transition_out.promoted = true``); returns the promoted cuts."""
    from omnimix.plan import transition_params
    from omnimix.tempo import track_period
    shots = edl["shots"]
    beat_s = track_period(edl["beats"]["time_s"])          # T15: robust grid fit, not the 20 ms-quantised median
    multi_clip = len({s["path"] for s in shots}) > 1
    for i in range(len(shots) - 1):
        a, b = shots[i], shots[i + 1]
        if a["transition_out"]["type"] == "generated_bridge" and a["path"] == b["path"] and multi_clip:
            a["transition_out"] = {"type": "hard_cut", **transition_params("hard_cut", beat_s),
                                   "demoted_same_clip": True}
            edl["cuts"][i]["transition"] = "hard_cut"
            log.info(f"bridge policy: planner bridge at cut {i} joins {Path(a['path']).stem} to itself -> hard cut")
    if per_min <= 0:
        return []
    target = int(np.ceil(per_min * edl["duration_s"] / 60.0))
    bridges = [s["end_beat"] for s in shots[:-1] if s["transition_out"]["type"] == "generated_bridge"]
    if len(bridges) >= target:
        return []
    bib_phrase = {}
    for k, t in enumerate(edl["tracks"]):
        z = np.load(t["analysis"])
        bib_phrase[k] = (np.asarray(z["beat_in_bar"]), np.asarray(z["bar_in_phrase"]))
    impacts = {t["impact_beat"] for t in edl["audio_transitions"]}
    f = np.asarray(feats, np.float32)
    f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)
    cands = []
    for i in range(len(shots) - 1):
        a, b = shots[i], shots[i + 1]
        j = b["start_beat"]
        if a["transition_out"]["type"] not in ("hard_cut", "match_cut") or j in impacts:
            continue
        if min(a["end_beat"] - a["start_beat"], b["end_beat"] - b["start_beat"]) < min_shot_beats:
            continue
        k, sb = edl["beats"]["track"][j], edl["beats"]["src_beat"][j]
        bib, bip = bib_phrase[k]
        phrase = bool(bib[sb] == 0 and bip[sb] == 0) if sb < len(bib) else False
        cos = float(f[a["shot"]] @ f[b["shot"]]) if len(f) else 0.0
        same = a["path"] == b["path"]
        cands.append(((same, not phrase, cos), i, j, cos, phrase, same))
    if any(not c[5] for c in cands):
        cands = [c for c in cands if not c[5]]
    out = []
    for key, i, j, cos, phrase, same in sorted(cands):
        if len(bridges) >= target:
            break
        if any(abs(j - x) < min_gap_beats for x in bridges):
            continue
        shots[i]["transition_out"] = {"type": "generated_bridge", **transition_params("generated_bridge", beat_s),
                                      "promoted": True}
        edl["cuts"][i]["transition"] = "generated_bridge"
        bridges.append(j)
        out.append({"cut": i, "beat": j, "cos": round(cos, 3), "phrase_start": phrase,
                    "clip_a": Path(shots[i]["path"]).stem, "clip_b": Path(shots[i + 1]["path"]).stem,
                    "same_clip": same})
    log.info(f"bridge policy: {len(out)} cuts promoted to generated bridges (target {target} = {per_min}/min, "
             f"planner had {len(bridges) - len(out)})")
    return out


def bridge_pairs(edl: Dict[str, Any], feats: np.ndarray) -> List[Dict[str, Any]]:
    """Every generated bridge of the EDL: cut index, clip A -> clip B, SigLIP cosine of the two shots, promoted."""
    f = np.asarray(feats, np.float32)
    f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)
    sh = edl["shots"]
    return [{"cut": i, "beat": sh[i + 1]["start_beat"], "clip_a": Path(sh[i]["path"]).stem,
             "clip_b": Path(sh[i + 1]["path"]).stem, "cos": round(float(f[sh[i]["shot"]] @ f[sh[i + 1]["shot"]]), 3),
             "promoted": bool(sh[i]["transition_out"].get("promoted", False))}
            for i in range(len(sh) - 1) if sh[i]["transition_out"]["type"] == "generated_bridge"]
