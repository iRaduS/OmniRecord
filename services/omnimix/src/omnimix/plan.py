"""OmniMix planning API: music analysis + shot features -> edit decision list (EDL, ``docs/EDL_SCHEMA.md``).

``plan(tracks, shots, planner="learned" | "rules")``
  1. per track junction, decide the audio transition length (learned: ``TransitionCoupler`` on the deck A/B
     beat contexts, audio only; rules: ``rules.rule_transition``);
  2. build the output beat grid: track k plays its beats [b0, b1); track k+1's first n_k beats play under track
     k's last n_k beats (B beat-matched to A), so the output tempo follows A inside a transition;
  3. plan the video edit on that grid (learned: ``EditMixPlanner`` + ``decode_edit``; rules: ``rules.rule_edit``);
  4. per audio transition (learned: coupler again, now with the outgoing / incoming shot tokens) take technique,
     automation (2 decks x 4 stems x 6 controls x 64 points), FX curves, impact point and the video transition,
     and force a cut on the impact beat (snapped to a downbeat within +-2 beats);
  5. emit the EDL (shots with source in/out times, cuts on the beat grid, transitions with parameters and bridge
     durations, audio transitions with automation curves).
Times in s on the OUTPUT timeline unless a field says ``src``; beats are output-grid indices.

CLI: ``python -m omnimix.plan --tracks a.npz:0:256 b.npz:32:300 --shots shots.parquet --shot-feats f.npy
     --planner learned --out edl.json``  or  ``--r5-episodes <eid> [<eid> ...]`` for held-out R5 episodes.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from omnimix.core import (EVENT_KINDS, FX_CONTROLS, MIX_CONTROLS, MIX_LENGTHS_BARS, MIX_TECHNIQUES, STEMS,
                          VIDEO_TRANSITIONS, decode_edit, shot_availability)
from omnimix import diversity as dv
from omnimix import rules
from omnimix.tempo import segment_grid, track_bpm, track_period
import omnimix.data.datasets as ds

EDL_VERSION = "omnimix.edl/1"
ROOT = ds.ROOT
P = 64
FPS = 24
DEFAULT_PLANNER_CKPT = ROOT / "runs" / "planner" / "best.pt"
DEFAULT_COUPLER_CKPT = ROOT / "runs" / "coupler" / "best.pt"


@dataclass
class TrackSpec:
    """One track of the mix: its analysis npz (``data/analysis/<set>/<item>.npz`` layout), the audio file for
    the renderer and the beat range [b0, b1) to use (b1 = None -> to the end)."""
    analysis: str
    audio: str = ""
    b0: int = 0
    b1: Optional[int] = None
    name: str = ""


# ----------------------------------------------------------------------------- inputs
def _store_for(npz: Path) -> Tuple[ds.AnalysisStore, str, str]:
    npz = Path(npz)
    return ds.AnalysisStore(npz.parent.parent), npz.parent.name, npz.stem


def load_shot_table(parquet: str, feat_npy: str) -> Tuple[Dict[str, np.ndarray], List[dict]]:
    """Shot table (``docs/EDL_SCHEMA.md`` section 1) -> (ShotTokenizer fields, per-shot metadata)."""
    import pandas as pd
    df = pd.read_parquet(parquet).reset_index(drop=True)
    feat = np.load(feat_npy).astype(np.float32)
    n = len(df)

    def col(c, default=0.0, dtype=np.float32):
        return df[c].to_numpy(dtype) if c in df else np.full(n, default, dtype)
    shots = {"feat": feat, "shot_type": col("shot_type", 7, np.int64), "source_type": col("source_type", 3, np.int64),
             "quality": np.stack([col(c) for c in ds.QUALITY_COLS], 1),
             "motion": np.stack([col("motion_mag"), col("motion_dir")], 1), "artist_visible": col("artist_visible"),
             "anchored": col("anchored", False, bool), "track_id": col("track_id", -1, np.int64),
             "t_start": col("t_start"), "t_end": col("t_end"), "valid": np.ones(n, bool)}
    meta = [{"shot_id": str(r.get("shot_id", i)), "path": str(r.get("path", "")),
             "src_in_s": float(r.get("src_in_s", 0.0)), "src_out_s": float(r.get("src_out_s", r.get("duration_s", 4.0)))}
            for i, r in enumerate(df.to_dict("records"))]
    return shots, meta


def shots_from_bank(rows: Sequence[int], bank: Optional[ds.ShotBank] = None) -> Tuple[Dict[str, np.ndarray], List[dict]]:
    """R5 shot-bank rows (e.g. an episode's pool) -> (ShotTokenizer fields, metadata); invalid rows dropped."""
    bank = bank or ds.ShotBank(ds.DATA / "r5")
    rows = np.asarray([r for r in rows if r >= 0], np.int64)
    shots = bank.shots(rows)
    df = bank.df.set_index("bank_idx").loc[rows]
    meta = [{"shot_id": f"{r.shot_id}" + ("" if r.origin == "real" else f"#{r.degradation}"), "path": str(r.video_id),
             "src_in_s": 0.0, "src_out_s": float(r.duration_s) if np.isfinite(r.duration_s) else 4.0}
            for r in df.itertuples()]
    return shots, meta


# ----------------------------------------------------------------------------- helpers
def _ctx(track: TrackSpec, centre: int, half: int = 8) -> Dict[str, np.ndarray]:
    st, s, it = _store_for(Path(track.analysis))
    return st.music(s, it, centre + np.arange(-half, half))


def _ana(track: TrackSpec) -> dict:
    z = np.load(track.analysis)
    beats = z["beats"].astype(np.float64)
    ibi = np.diff(beats, append=beats[-1] + (beats[-1] - beats[-2] if len(beats) > 1 else 0.5))  # s to the next beat
    return {"beats": beats, "ibi": ibi, "bpm": track_bpm(beats, float(z["bpm"])), "bpm_median": float(z["bpm"]),
            "key": int(z["key_idx"]), "drop_beats": z["drop_beats"], "beat_in_bar": z["beat_in_bar"]}


def _coupler_batch(a: dict, b: dict, shots: Optional[Dict[str, np.ndarray]], s_out: int, s_in: int) -> dict:
    """One coupler event (E = 1) in the ``collate_coupler`` layout; shot feats stand in for boundary frames."""
    h = 8
    audio = {k: np.concatenate([a[k], b[k]]) for k in ds.MUSIC_KEYS}
    if shots is None:
        sh = ds._empty_shot()
        sh = {k: np.concatenate([v, v]) for k, v in sh.items()}
        frames, fv = np.zeros((4, 1152), np.float32), np.zeros(4, bool)
    else:
        sh = {k: np.asarray(v)[[s_out, s_in]] for k, v in shots.items()}
        frames = np.asarray(shots["feat"], np.float32)[[s_out, s_out, s_in, s_in]]
        fv = np.ones(4, bool)
    item = {"audio": audio, "audio_side": np.r_[np.zeros(2 * h), np.ones(2 * h)].astype(np.int64),
            "audio_rel_beat": np.r_[np.arange(-h, h), np.arange(-h, h)].astype(np.float32), "shots": sh,
            "frames": frames, "frames_valid": fv, "frames_rel": np.array([-6, -2, 2, 6], np.float32) * 16 / (P - 1),
            "frames_side": np.array([0, 0, 1, 1]), "kind": EVENT_KINDS.index("audio_video_transition"),
            "targets": {"technique": 0, "length": 0, "vtrans": 0, "label": 1,
                        "automation": np.zeros((2, len(STEMS), len(MIX_CONTROLS), P), np.float32),
                        "automation_mask": False, "fx": np.zeros((len(FX_CONTROLS), P), np.float32), "fx_mask": False,
                        "impact": np.zeros(P, np.float32)}, "id": "event"}
    return ds.collate_coupler([item])


@torch.no_grad()
def _run_coupler(model, batch: dict, device: str) -> Dict[str, np.ndarray]:
    from omnimix import t05
    b = t05.to_device(batch, torch.device(device))
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        out = model(b)
    return {k: v[0, 0].float().cpu().numpy() for k, v in out.items()
            if k not in ("audio_tokens", "video_tokens")} | {
        "video_tokens": out["video_tokens"][0, 0].float().cpu().numpy(),
        "audio_tokens": out["audio_tokens"][0, 0].float().cpu().numpy()}


def _bridge_frames(sec: float) -> int:
    """Frames of a generated video bridge (Wan VAE: 4k + 1 frames at 24 fps), 17..49."""
    k = int(round((sec * FPS - 1) / 4))
    return int(min(49, max(17, 4 * k + 1)))


def transition_params(name: str, beat_s: float, fx: Optional[np.ndarray] = None) -> dict:
    """Render parameters of a video transition (durations in s on the output timeline, centred on the cut)."""
    p: dict = {"duration_s": 0.0}
    if name == "dissolve":
        p["duration_s"] = round(beat_s, 4)
    elif name == "flash":
        p["duration_s"] = round(0.25 * beat_s, 4)
    elif name in ("whip_pan", "zoom_blur", "glitch"):
        p["duration_s"] = round(0.5 * beat_s, 4)
    elif name == "generated_bridge":
        frames = _bridge_frames(min(2.0, max(0.75, 4 * beat_s / 2)))
        p.update({"duration_s": round(frames / FPS, 4), "bridge_frames": frames, "bridge_fps": FPS})
    if fx is not None:
        p["fx"] = {"controls": list(FX_CONTROLS), "points": int(fx.shape[-1]),
                   "values": np.round(fx, 4).tolist()}
    return p


def _with_bias(score: np.ndarray, avail: np.ndarray, bias: Optional[np.ndarray]) -> np.ndarray:
    """(Nb, Ns) shot scores + a per-shot bias scaled by each beat's score spread over the available shots."""
    if bias is None:
        return score
    with np.errstate(all="ignore"):
        sd = np.nan_to_num(np.nanstd(np.where(avail, score, np.nan), 1, keepdims=True), nan=0.0)
    return score + np.asarray(bias, np.float64)[None, :] * np.where(sd > 1e-6, sd, 1.0)


# ----------------------------------------------------------------------------- main API
def plan(tracks: Sequence[TrackSpec], shots: Dict[str, np.ndarray], shot_meta: List[dict], planner: str = "learned",
         planner_ckpt: Optional[str] = None, coupler_ckpt: Optional[str] = None, device: Optional[str] = None,
         rule_cfg: Optional[rules.RuleConfig] = None, return_tokens: bool = False,
         diversity: "bool | str | dv.DiversityConfig | None" = True,
         shot_bias: Optional[np.ndarray] = None, audio_plan: Optional[Sequence[dict]] = None) -> dict:
    """Plan an edit + DJ mix. ``planner`` = "learned" (checkpoints in runs/) or "rules" (no model).
    ``diversity`` (default on): shot-diversity constraints on the decoded segments (``omnimix.diversity``).
    ``shot_bias``: optional (Ns,) per-shot bias in units of the per-beat score spread, added before shot selection.
    ``audio_plan``: the ``audio_transitions`` of an earlier plan of the same tracks; reused as they are (lengths,
    technique, automation, FX, impact cut, video transition), so several edits share one mix."""
    assert planner in ("learned", "rules"), planner
    div = dv.resolve(diversity)
    t_start = time.time()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rcfg = rule_cfg or rules.RuleConfig()
    anas = [_ana(t) for t in tracks]
    rng_b = []
    for t, a in zip(tracks, anas):
        b1 = len(a["beats"]) if t.b1 is None else min(int(t.b1), len(a["beats"]))
        rng_b.append((max(0, int(t.b0)), b1))
    pm = cm = None
    if planner == "learned":
        from omnimix import t05
        pm = t05.load_planner(Path(planner_ckpt or DEFAULT_PLANNER_CKPT), device)
        cm = t05.load_coupler(Path(coupler_ckpt or DEFAULT_COUPLER_CKPT), device)

    # 1. transition length per junction (audio context only)
    junc = []
    for k in range(len(tracks) - 1):
        (a0, a1), (b0, b1) = rng_b[k], rng_b[k + 1]
        ca, cb = _ctx(tracks[k], a1 - 8), _ctx(tracks[k + 1], b0 + 8)
        A, B = anas[k], anas[k + 1]
        b_drop = bool(np.isin(B["drop_beats"], np.arange(b0, b0 + 16)).any())
        rt = rules.rule_transition(ca, cb, A["bpm"], B["bpm"], A["key"], B["key"], b_drop, rcfg)
        if cm is not None:
            o = _run_coupler(cm, _coupler_batch(ca, cb, None, 0, 0), device)
            length = int(MIX_LENGTHS_BARS[int(o["length_logits"].argmax())])
        else:
            length = int(rt["length_bars"])
        n = int(min(4 * length, (a1 - a0) // 2, (b1 - b0) // 2))
        n = max(4, n - n % 4)
        if audio_plan is not None:
            n, length = int(audio_plan[k]["n_beats"]), int(audio_plan[k]["length_bars"])
        junc.append({"rule": rt, "n": n, "length_bars": length})

    # 2. output beat grid
    src: List[Tuple[int, int]] = []          # (track, source beat) per output beat
    seg_bounds, trans_out = [], []
    for k, (b0, b1) in enumerate(rng_b):
        start = b0 + (junc[k - 1]["n"] if k > 0 else 0)
        if k > 0:
            trans_out.append((len(src) - junc[k - 1]["n"], len(src)))
        s0 = len(src)
        src += [(k, j) for j in range(start, b1)]
        seg_bounds.append((s0, len(src)))
    nb = len(src)
    ibi = np.array([anas[k]["ibi"][j] for k, j in src], np.float64)
    t_out = np.r_[0.0, np.cumsum(ibi)[:-1]]
    duration = float(t_out[-1] + ibi[-1]) if nb else 0.0
    parts = []
    for k, (b0, b1) in enumerate(rng_b):
        js = np.array([j for kk, j in src if kk == k], np.int64)
        st, s, it = _store_for(Path(tracks[k].analysis))
        parts.append(st.music(s, it, js))
    music = {key: np.concatenate([p[key] for p in parts]) for key in ds.MUSIC_KEYS}
    music["time_sec"] = t_out.astype(np.float32)
    mt = {k: torch.from_numpy(np.asarray(v))[None] for k, v in music.items()}
    st_ = {k: torch.from_numpy(np.asarray(v))[None] for k, v in shots.items()}
    avail = shot_availability(mt, st_)[0].numpy()
    clip_of = [m["path"] for m in shot_meta]

    def window_fn(sh: int, s0: int, s1: int, used: List[Tuple[float, float]], strict: bool):
        """Source window (src_in_s, src_out_s, speed) of shot ``sh`` on output beats [s0, s1); None if ``strict``
        and it cannot avoid the clip's ``used`` source intervals. Anchored shots: synced span, speed 1; free shots
        longer than the segment: a window (centred if free); shorter: the whole shot slowed (>= 0.5x)."""
        m = shot_meta[sh]
        d = float(t_out[s1 - 1] + ibi[s1 - 1] - t_out[s0])
        lo, hi = m["src_in_s"], m["src_out_s"]
        L = max(1e-3, hi - lo)
        if bool(shots["anchored"][sh]):
            k, j = src[s0]
            a = lo + float(anas[k]["beats"][j]) - float(shots["t_start"][sh])
            w = (a, min(hi, a + d), 1.0)
        elif L >= d:
            pref = lo + 0.5 * (L - d)
            a = dv.place_window(lo, hi, d, pref, used) if strict else pref
            return None if a is None else (a, a + d, 1.0)
        else:
            speed = max(0.5, L / d)
            w = (lo, min(hi, lo + d * speed), speed)
        return None if strict and dv.overlaps(w[0], w[1], used) else w

    div_stats: Dict[str, object] = {"enabled": div.enabled}

    def select(sg: List[list], score: np.ndarray, keep_valid: bool) -> Tuple[List[list], list]:
        sg2, wins, st = dv.select_shots(sg, score, avail, clip_of, window_fn, div, keep_valid=keep_valid)
        div_stats["first_pass" if not keep_valid else "final"] = st
        return sg2, wins

    # 3. video edit
    if pm is not None:
        from omnimix import t05
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            out = pm(t05.to_device(mt, torch.device(device)), t05.to_device(st_, torch.device(device)))
        out = {k: v.float() if v.is_floating_point() else v for k, v in out.items()}
        segs = [list(s) for s in decode_edit(out, mt["valid"].to(device))[0]]
        shot_score = _with_bias(out["shot_logits"][0].cpu().numpy(), avail, shot_bias)
        div_stats["planner_raw"] = dv.clip_usage({"shots": [{"path": clip_of[s[2]]} for s in segs]})
        if div.enabled:
            segs = select(segs, shot_score, False)[0]
    else:
        shot_score = rules.static_scores(music, shots, rcfg)
        shot_score = np.where(avail, _with_bias(shot_score, avail, shot_bias), -1e4)

        def rule_select(sg: List[list]) -> List[list]:
            div_stats["planner_raw"] = dv.clip_usage({"shots": [{"path": clip_of[s[2]]} for s in sg]})
            return select(sg, shot_score, False)[0] if div.enabled else sg
        segs = [list(s) for s in rules.rule_edit(music, shots, avail, rcfg, select=rule_select)]

    # 4. audio transitions + coupling (impact -> cut)
    bib = music["beat_in_bar"]
    audio_tr = []
    for k, (j0, j1) in enumerate(trans_out):
        n = j1 - j0
        A, B = anas[k], anas[k + 1]
        a_src0, b_src0 = src[j0][1], rng_b[k + 1][0]
        rt = junc[k]["rule"]
        seg_at = lambda j: next(s for s in segs if s[0] <= j < s[1])
        if cm is not None:
            ca, cb = _ctx(tracks[k], a_src0 + n // 2), _ctx(tracks[k + 1], b_src0 + n // 2)
            s_out, s_in = seg_at(max(j0 - 1, 0))[2], seg_at(min(j1, nb - 1))[2]
            if s_in == s_out:
                alt = shot_score[min(j1, nb - 1)].copy()
                alt[s_out] = -1e9
                s_in = int(alt.argmax())
            o = _run_coupler(cm, _coupler_batch(ca, cb, shots, s_out, s_in), device)
            tech = MIX_TECHNIQUES[int(o["technique_logits"].argmax())]
            if rt["technique"] == "generated_bridge":   # tempo/key clash: hard rule for both arms (R1 has no
                tech = "generated_bridge"                # clashing pairs, so the coupler never learned this case)
            auto, fx = o["automation"], o["fx_curves"]
            imp_idx = int(o["impact_logits"].argmax())
            vt = VIDEO_TRANSITIONS[int(o["vtrans_logits"].argmax())]
            tokens = o if return_tokens else None
        else:
            tech, auto, fx, imp_idx, vt, tokens = rt["technique"], rt["automation"], rt["fx"], rt["impact_idx"], rt["vtrans"], None
        imp = int(round(j0 + imp_idx / (P - 1) * n))
        imp = int(min(max(imp, 1), nb - 1))
        near = [j for j in range(max(1, imp - 2), min(nb, imp + 3)) if bib[j] == 0]
        cut_at = min(near, key=lambda j: abs(j - imp)) if near else imp
        if audio_plan is not None:
            ap = audio_plan[k]
            tech, vt, cut_at = ap["technique"], ap["video_transition"], int(ap["impact_beat"])
            auto = np.asarray([ap["automation"]["deck_a"], ap["automation"]["deck_b"]], np.float32)
            fx = np.asarray(ap["fx"]["values"], np.float32)
        segs = _force_cut(segs, cut_at, shot_score, VIDEO_TRANSITIONS.index(vt))
        bridge = tech == "generated_bridge"
        gA, gB = segment_grid(A["beats"], a_src0, a_src0 + n), segment_grid(B["beats"], b_src0, b_src0 + n)  # T15
        tr = {"index": k, "from_track": k, "to_track": k + 1, "technique": tech, "length_bars": n // 4, "n_beats": n,
              "start_beat": j0, "end_beat": j1, "start_s": round(float(t_out[j0]), 4),
              "end_s": round(float(t_out[j1 - 1] + ibi[j1 - 1]), 4),
              "deck_a": {"track": k, "src_start_s": round(float(A["beats"][a_src0]), 4),
                         "src_end_s": round(float(A["beats"][min(a_src0 + n, len(A['beats']) - 1)]), 4),
                         "bpm_fit": round(gA.bpm, 3)},
              "deck_b": {"track": k + 1, "src_start_s": round(float(B["beats"][b_src0]), 4),
                         "src_end_s": round(float(B["beats"][min(b_src0 + n, len(B['beats']) - 1)]), 4),
                         "bpm_fit": round(gB.bpm, 3)},
              "tempo_ratio_b": round(gB.period_s / gA.period_s, 5) if gA.period_s > 0 and gB.period_s > 0 else 1.0,
              "impact_beat": cut_at, "impact_s": round(float(t_out[cut_at]), 4), "video_transition": vt,
              "audio_bridge": {"generate": bridge, "start_s": round(float(t_out[j0]), 4) if bridge else None,
                               "end_s": round(float(t_out[j1 - 1] + ibi[j1 - 1]), 4) if bridge else None},
              "automation": {"stems": list(STEMS), "controls": list(MIX_CONTROLS), "points": P,
                             "deck_a": np.round(auto[0], 4).tolist(), "deck_b": np.round(auto[1], 4).tolist()},
              "fx": {"controls": list(FX_CONTROLS), "points": P, "values": np.round(fx, 4).tolist()},
              "source": audio_plan[k]["source"] if audio_plan is not None else planner}
        if tokens is not None:
            tr["_tokens"] = {"video_tokens": tokens["video_tokens"], "audio_tokens": tokens["audio_tokens"]}
        audio_tr.append(tr)

    # 5. EDL (diversity repair pass: forced impact cuts may have split segments / moved cuts)
    wins: list = [None] * len(segs)
    if div.enabled:
        segs, wins = select(segs, shot_score, True)
    beat_s = track_period(t_out, 0.5) if nb > 1 else 0.5      # T15: robust grid fit of the output beats
    shots_out, cuts = [], []
    for i, (s0, s1, sh, vt) in enumerate(segs):
        t0, t1 = float(t_out[s0]), float(t_out[s1 - 1] + ibi[s1 - 1])
        m = shot_meta[sh]
        d, L = t1 - t0, max(1e-3, m["src_out_s"] - m["src_in_s"])
        src_in, src_out, speed = wins[i] or window_fn(sh, s0, s1, [], False)
        vname = VIDEO_TRANSITIONS[vt] if vt >= 0 else None
        fx = next((np.asarray(a["fx"]["values"]) for a in audio_tr if a["impact_beat"] == s1), None)
        shots_out.append({"index": i, "shot": int(sh), "shot_id": m["shot_id"], "path": m["path"],
                          "start_beat": int(s0), "end_beat": int(s1), "t_in_s": round(t0, 4), "t_out_s": round(t1, 4),
                          "src_in_s": round(src_in, 4), "src_out_s": round(src_out, 4), "speed": round(speed, 4),
                          "hold_last_frame": bool(L < d * 0.5),
                          "transition_out": None if vname is None else {"type": vname,
                                                                        **transition_params(vname, beat_s, fx)}})
        if i > 0:
            cuts.append({"beat": int(s0), "time_s": round(float(t_out[s0]), 4), "on_downbeat": bool(bib[s0] == 0),
                         "transition": shots_out[i - 1]["transition_out"]["type"]})
    edl = {"schema": EDL_VERSION, "planner": planner, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "fps": FPS, "duration_s": round(duration, 4), "n_beats": nb,
           "beats": {"time_s": np.round(t_out, 4).tolist(), "downbeat": (bib[:nb] == 0).tolist(),
                     "track": [k for k, _ in src], "src_beat": [j for _, j in src]},
           "tracks": [{"index": k, "name": t.name or Path(t.analysis).stem, "analysis": str(t.analysis), "audio": t.audio,
                       "bpm": round(anas[k]["bpm"], 3), "bpm_median": round(anas[k]["bpm_median"], 3), "key_idx": anas[k]["key"], "b0": rng_b[k][0], "b1": rng_b[k][1],
                       "out_start_beat": seg_bounds[k][0], "out_end_beat": seg_bounds[k][1]} for k, t in enumerate(tracks)],
           "shots": shots_out, "cuts": cuts, "audio_transitions": audio_tr,
           "models": {"planner": str(planner_ckpt or DEFAULT_PLANNER_CKPT) if planner == "learned" else "rules",
                      "coupler": str(coupler_ckpt or DEFAULT_COUPLER_CKPT) if planner == "learned" else "rules"},
           "diversity": div_stats, "plan_time_s": round(time.time() - t_start, 3)}
    return edl


def _force_cut(segs: List[list], j: int, shot_score: np.ndarray, vt_idx: int) -> List[list]:
    """Make beat ``j`` a cut whose outgoing transition is ``vt_idx``: move the nearest cut within +-2 beats there,
    else split the segment containing ``j`` (the new part gets the best other shot at ``j``)."""
    starts = [s[0] for s in segs]
    if j in starts:
        i = starts.index(j)
        segs[i - 1][3] = vt_idx
        return segs
    near = [i for i in range(1, len(segs)) if abs(segs[i][0] - j) <= 2 and segs[i - 1][0] < j < segs[i][1]]
    if near:
        i = min(near, key=lambda q: abs(segs[q][0] - j))
        segs[i - 1][1] = j
        segs[i][0] = j
        segs[i - 1][3] = vt_idx
        return segs
    i = next(q for q, s in enumerate(segs) if s[0] < j < s[1])
    s0, s1, sh, vt = segs[i]
    alt = shot_score[j].copy()
    alt[sh] = -1e9
    new = int(alt.argmax()) if alt.max() > -1e3 else sh
    return segs[:i] + [[s0, j, sh, vt_idx], [j, s1, new, vt]] + segs[i + 1:]


# ----------------------------------------------------------------------------- validation
def validate_edl(edl: dict, tol_s: float = 0.07) -> List[str]:
    """Schema + consistency checks (``docs/EDL_SCHEMA.md``); returns a list of problems (empty = valid)."""
    err = []
    for k in ("schema", "planner", "fps", "duration_s", "n_beats", "beats", "tracks", "shots", "cuts",
              "audio_transitions"):
        if k not in edl:
            err.append(f"missing key {k}")
    if err:
        return err
    if edl["schema"] != EDL_VERSION:
        err.append("schema version")
    bt = np.asarray(edl["beats"]["time_s"], np.float64)
    if len(bt) != edl["n_beats"] or (len(bt) > 1 and np.any(np.diff(bt) <= 0)):
        err.append("beat grid not strictly increasing / wrong length")
    sh = edl["shots"]
    if not sh:
        err.append("no shots")
        return err
    if sh[0]["start_beat"] != 0 or sh[-1]["end_beat"] != edl["n_beats"]:
        err.append("shots do not cover the beat grid")
    for a, b in zip(sh[:-1], sh[1:]):
        if a["end_beat"] != b["start_beat"] or abs(a["t_out_s"] - b["t_in_s"]) > 1e-3:
            err.append(f"gap/overlap between shots {a['index']} and {b['index']}")
        if a["transition_out"] is None or a["transition_out"]["type"] not in VIDEO_TRANSITIONS:
            err.append(f"bad transition_out on shot {a['index']}")
    for s in sh:
        if s["end_beat"] <= s["start_beat"] or s["src_out_s"] < s["src_in_s"]:
            err.append(f"empty shot {s['index']}")
    if sh[-1]["transition_out"] is not None:
        err.append("last shot must have transition_out = null")
    if len(edl["cuts"]) != len(sh) - 1:
        err.append("cuts != shots - 1")
    for c in edl["cuts"]:
        if len(bt) and np.min(np.abs(bt - c["time_s"])) > tol_s:
            err.append(f"cut at {c['time_s']} s off the beat grid")
    for t in edl["audio_transitions"]:
        if t["technique"] not in MIX_TECHNIQUES:
            err.append(f"bad technique {t['technique']}")
        for d in ("deck_a", "deck_b"):
            a = np.asarray(t["automation"][d])
            if a.shape != (len(STEMS), len(MIX_CONTROLS), P) or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
                err.append(f"automation {d} of transition {t['index']} has shape {a.shape} or out-of-range values")
        if not (0 <= t["start_beat"] <= t["impact_beat"] <= t["end_beat"] + 2):
            err.append(f"impact outside transition {t['index']}")
        if t["impact_beat"] not in [c["beat"] for c in edl["cuts"]]:
            err.append(f"no cut at impact of transition {t['index']}")
    return err


# ----------------------------------------------------------------------------- held-out helpers + CLI
def r5_episode_inputs(eids: Sequence[str], snapshot: bool = True):
    """Tracks + shots of one or more R5 episodes (pool rows unioned; tracks in the given order)."""
    import pandas as pd
    base = ROOT / "data" / ("t05_snapshot" if snapshot else "") / "r5"
    ep = pd.read_parquet(base / "episodes.parquet").set_index("eid")
    tracks, rows = [], []
    for e in eids:
        r = ep.loc[e]
        tracks.append(TrackSpec(analysis=str(ROOT / "data" / "analysis" / r.music_set / f"{r.music_item}.npz"),
                                b0=int(r.b0), b1=int(r.b1), name=f"{r.music_set}:{r.music_item}"))
        p = Path(str(r.path))
        z = np.load(p if p.is_absolute() else ROOT / p)
        rows += [int(x) for x in z["pool"] if x >= 0 and int(x) not in rows]
    bank = ds.ShotBank(base)
    shots, meta = shots_from_bank(rows, bank)
    return tracks, shots, meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tracks", nargs="*", default=[], help="analysis.npz[:b0[:b1]] in mix order")
    ap.add_argument("--audio", nargs="*", default=[], help="audio files, same order as --tracks")
    ap.add_argument("--shots", help="shot table parquet (docs/EDL_SCHEMA.md)")
    ap.add_argument("--shot-feats", help="(N, 1152) SigLIP 2 features .npy, rows = shot table rows")
    ap.add_argument("--r5-episodes", nargs="*", default=[], help="held-out R5 episode ids instead of tracks/shots")
    ap.add_argument("--planner", choices=("learned", "rules"), default="learned")
    ap.add_argument("--planner-ckpt", default=None)
    ap.add_argument("--coupler-ckpt", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--diversity", choices=("on", "off"), default="on", help="shot-diversity constraints (T14)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.r5_episodes:
        tracks, shots, meta = r5_episode_inputs(a.r5_episodes)
    else:
        tracks = []
        for i, s in enumerate(a.tracks):
            f = s.split(":")
            tracks.append(TrackSpec(analysis=f[0], audio=a.audio[i] if i < len(a.audio) else "",
                                    b0=int(f[1]) if len(f) > 1 else 0, b1=int(f[2]) if len(f) > 2 else None))
        shots, meta = load_shot_table(a.shots, a.shot_feats)
    edl = plan(tracks, shots, meta, a.planner, a.planner_ckpt, a.coupler_ckpt, a.device, diversity=a.diversity)
    errs = validate_edl(edl)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(edl, indent=1))
    print(json.dumps({"out": a.out, "valid": not errs, "errors": errs[:5], "shots": len(edl["shots"]),
                      "cuts": len(edl["cuts"]), "audio_transitions": len(edl["audio_transitions"]),
                      "duration_s": edl["duration_s"]}))


if __name__ == "__main__":
    main()
