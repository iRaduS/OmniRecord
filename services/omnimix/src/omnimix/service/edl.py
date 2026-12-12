"""OmniMix EDL (``omnimix.edl/1``) + rendered timeline -> the OmniRecord EDL v0.1 uploaded next to each candidate.

Shots are what was actually drawn: a generated bridge that passed QA becomes a ``generated`` shot over its window
[C - a, C + b) and trims its neighbours; a bridge that fell back to a luma fade, like every programmatic transition,
stays a ``cut`` between two fan shots. Fan clips are named ``<clipId>.<ext>`` on download, so a shot's clip id is
its source file stem. Times are seconds on the output timeline; ``srcIn``/``srcOut`` are seconds in the clip.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from omnimix.pipeline.common import FPS


def _src(shot: Mapping[str, Any], f: int) -> float:
    return shot["src_in_s"] + (f - shot["F0"]) / FPS * shot["speed"]


def audio_v2(edl: Mapping[str, Any], beat_times: Sequence[Sequence[float]], track_ids: Sequence[str],
             mix_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The EDL v0.2 ``audio`` block: the song leading on each stretch of the output (its transition to the next song
    included) with its source seconds, and every transition, ``generated`` only if ACE-Step rendered it.
    ``beat_times[k]``: source beat times (s) of EDL track k; ``mix_rows``: ``render_mix`` debug ``transitions``."""
    t = np.asarray(edl["beats"]["time_s"], np.float64)
    owner, src_beat = list(edl["beats"]["track"]), list(edl["beats"]["src_beat"])
    end_of = lambda j: float(t[j + 1]) if j + 1 < len(t) else float(edl["duration_s"])
    tracks = []
    for k, tid in enumerate(track_ids):
        js = [j for j, x in enumerate(owner) if x == k]
        if not js:
            continue
        j0, j1 = js[0], js[-1]
        bt = np.asarray(beat_times[k], np.float64)
        b1 = src_beat[j1] + 1
        src_out = float(bt[b1]) if b1 < len(bt) else float(bt[src_beat[j1]]) + end_of(j1) - float(t[j1])
        tracks.append({"trackId": tid, "start": round(float(t[j0]), 3), "end": round(end_of(j1), 3),
                       "srcIn": round(float(bt[src_beat[j0]]), 3), "srcOut": round(src_out, 3)})
    rendered = {r["index"]: str(r.get("rendered_as", "dsp")) for r in mix_rows}
    transitions = [{"fromTrackId": track_ids[tr["from_track"]], "toTrackId": track_ids[tr["to_track"]],
                    "start": round(float(tr["start_s"]), 3), "end": round(float(tr["end_s"]), 3),
                    "technique": tr["technique"], "generated": rendered.get(tr["index"], "").startswith("ace")}
                   for tr in edl["audio_transitions"]]
    return {"tracks": tracks, "transitions": transitions}


def to_contract(edl: Mapping[str, Any], tl: Mapping[str, Any], bridges: Mapping[int, Mapping[str, Any]],
                audio: Mapping[str, Any], recipe: Optional[Mapping[str, str]] = None,
                version: str = "0.1") -> Dict[str, Any]:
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
    out: Dict[str, Any] = {"version": version, "durationS": round(float(edl["duration_s"]), 3), "fps": FPS,
                           "audio": dict(audio), "shots": shots}
    if recipe:
        out["recipe"] = dict(recipe)
    return out


def clips_used(contract_edl: Mapping[str, Any]) -> List[str]:
    return sorted({s["clipId"] for s in contract_edl["shots"] if s["kind"] == "fan" and s["clipId"]})
