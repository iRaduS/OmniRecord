"""T13: which track changes get an ACE-Step audio bridge (EDL technique ``generated_bridge``).

SPEC §1 asks for generated audio bridges where tracks clash. A track change clashes if the Camelot distance of the
two keys is > ``MAX_CAMELOT`` (2) or the tempo ratio B/A is outside 1 +- ``TEMPO_TOL`` (6 %), the same thresholds as
``omnimix.rules.RuleConfig`` (the planner already forces ``generated_bridge`` there; this pass makes it explicit and
records the clash measures). If the mix has no clash and ``showcase == "auto"``, exactly one track change gets an
ACE bridge anyway, marked ``"showcase": true`` (the most clashing one by
``max(camelot / MAX_CAMELOT, |ratio - 1| / TEMPO_TOL)``, ties -> the earliest). With ``audio_bridges == "dsp"`` the
EDL is left as planned (the ``dsp_audio`` ablation stays DSP only; ``pipeline.mix`` never calls ACE then).
"""
from __future__ import annotations

from typing import Any, Dict, List

MAX_CAMELOT = 2
TEMPO_TOL = 0.06


def clash_info(track_a: Dict[str, Any], track_b: Dict[str, Any]) -> Dict[str, Any]:
    """Camelot distance, tempo ratio B/A and clash flag of a track change (EDL ``tracks`` entries)."""
    from omnimix.rules import camelot_distance
    ka, kb = int(track_a.get("key_idx", -1)), int(track_b.get("key_idx", -1))
    ba, bb = float(track_a.get("bpm", 0) or 0), float(track_b.get("bpm", 0) or 0)
    cam = camelot_distance(ka, kb) if 0 <= ka < 24 and 0 <= kb < 24 else None
    ratio = bb / ba if ba > 0 and bb > 0 else None
    key_clash = cam is not None and cam > MAX_CAMELOT
    tempo_clash = ratio is not None and abs(ratio - 1.0) > TEMPO_TOL
    score = max((cam or 0) / MAX_CAMELOT, abs((ratio or 1.0) - 1.0) / TEMPO_TOL)
    return {"camelot": cam, "tempo_ratio": round(ratio, 5) if ratio else None, "key_clash": key_clash,
            "tempo_clash": tempo_clash, "clash": key_clash or tempo_clash, "score": round(score, 4)}


def _make_bridge(tr: Dict[str, Any]) -> None:
    if tr["technique"] != "generated_bridge":
        tr["technique_planned"] = tr["technique"]
    tr["technique"] = "generated_bridge"
    tr["audio_bridge"] = {**tr.get("audio_bridge", {}), "generate": True, "start_s": tr["start_s"],
                          "end_s": tr["end_s"]}


def apply_audio_bridge_policy(edl: Dict[str, Any], audio_bridges: str, showcase: str = "auto",
                              log: Any = None) -> Dict[str, Any]:
    """Annotate every audio transition with ``clash`` and set ACE bridges (in place). Returns a debug summary."""
    trs: List[Dict[str, Any]] = edl.get("audio_transitions", [])
    tracks = edl.get("tracks", [])
    for tr in trs:
        tr["clash"] = clash_info(tracks[tr["from_track"]], tracks[tr["to_track"]])
    out: Dict[str, Any] = {"audio_bridges": audio_bridges, "showcase_mode": showcase, "clash": [], "showcase": None,
                           "bridges": []}
    if audio_bridges == "dsp" or not trs:
        out["bridges"] = [tr["index"] for tr in trs if tr["audio_bridge"].get("generate")]
        return out
    for tr in trs:
        if tr["clash"]["clash"]:
            _make_bridge(tr)
            out["clash"].append(tr["index"])
    if not any(tr["audio_bridge"].get("generate") for tr in trs) and showcase == "auto":
        best = max(trs, key=lambda t: (t["clash"]["score"], -t["index"]))
        _make_bridge(best)
        best["showcase"] = True
        out["showcase"] = best["index"]
        if log is not None:
            log.info(f"audio bridges: no key/tempo clash -> ACE showcase bridge on track change {best['index']} "
                     f"(camelot {best['clash']['camelot']}, tempo ratio {best['clash']['tempo_ratio']})")
    out["bridges"] = [tr["index"] for tr in trs if tr["audio_bridge"].get("generate")]
    return out
