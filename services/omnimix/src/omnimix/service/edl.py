"""OmniMix EDL (``omnimix.edl/1``) + rendered timeline -> the OmniRecord EDL v0.1 uploaded next to each candidate.

Shots are what was actually drawn: a generated bridge that passed QA becomes a ``generated`` shot over its window
[C - a, C + b) and trims its neighbours; a bridge that fell back to a luma fade, like every programmatic transition,
stays a ``cut`` between two fan shots. Fan clips are named ``<clipId>.<ext>`` on download, so a shot's clip id is
its source file stem. Times are seconds on the output timeline; ``srcIn``/``srcOut`` are seconds in the clip.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from omnimix.pipeline.common import FPS


def _src(shot: Mapping[str, Any], f: int) -> float:
    return shot["src_in_s"] + (f - shot["F0"]) / FPS * shot["speed"]


def to_contract(edl: Mapping[str, Any], tl: Mapping[str, Any], bridges: Mapping[int, Mapping[str, Any]],
                track_offset_s: float, recipe: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    generated = {c["index"]: c for c in tl["cuts"] if c["render"] == "generated" and "mp4" in bridges.get(c["index"], {})}
    shots: List[Dict[str, Any]] = []

    def add(kind: str, f0: int, f1: int, transition: str, shot: Optional[Mapping[str, Any]] = None) -> None:
        if f1 <= f0:
            return
        row: Dict[str, Any] = {"n": len(shots) + 1, "start": round(f0 / FPS, 3), "end": round(f1 / FPS, 3),
                               "kind": kind, "clipId": None, "transitionIn": transition}
        if shot is not None:
            src_in = max(0.0, _src(shot, f0))
            row.update(clipId=Path(shot["path"]).stem, srcIn=round(src_in, 3),
                       srcOut=round(max(src_in + 1e-3, _src(shot, f1)), 3))
        shots.append(row)

    start_f = 0
    for i, sh in enumerate(tl["shots"]):
        cut = generated.get(i)
        add("fan", start_f, cut["C"] - cut["a"] if cut else sh["F1"], "cut", sh)
        if cut:
            add("generated", cut["C"] - cut["a"], cut["C"] + cut["b"], "bridge")
            start_f = cut["C"] + cut["b"]
        else:
            start_f = sh["F1"]
    out: Dict[str, Any] = {
        "version": "0.1",
        "durationS": round(float(edl["duration_s"]), 3),
        "fps": FPS,
        "audio": {"source": "track", "trackOffsetS": round(max(0.0, float(track_offset_s)), 3)},
        "shots": shots,
    }
    if recipe:
        out["recipe"] = dict(recipe)
    return out


def clips_used(contract_edl: Mapping[str, Any]) -> List[str]:
    return sorted({s["clipId"] for s in contract_edl["shots"] if s["kind"] == "fan" and s["clipId"]})
