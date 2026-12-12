"""R4 cut grammar and R5 shot bank / episode builders (T04).

Contract: ``docs/T04_DATA_FORMATS.md`` §2 (R4) and §3 (R5). Vocabularies and ``IGNORE`` come from
``omnimix.core``. Inputs: T03 shot lists ``data/v1/shots/<vid>.json`` (frames on a 24-fps analysis
timeline, times in seconds of the source video), T03 SigLIP shot embeddings ``data/v1/siglip/shots.npy``
and music analyses ``data/analysis/<set>/<item>.npz`` (§1).

Units: times in seconds (``*_s``), beat positions/distances in beats (``*_beat(s)``), RMS in dBFS.
All randomness is seeded from ``stable_seed`` (crc32 of the identifying strings), so every output is
reproducible and incremental runs extend rather than reshuffle earlier results.
"""
from __future__ import annotations

import json
import math
import os
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from omnimix.core import IGNORE, SECTIONS, SHOT_TYPES, SOURCE_TYPES, VIDEO_TRANSITIONS

ANALYSIS_FPS: float = 24.0  # T03 analysis timeline, frames/s
ON_BEAT_TOL_S: float = 0.07  # on-beat tolerance, s (+-70 ms)
DROP_NEAR_BEATS: int = 8  # "within 2 bars" of a drop, beats
SIGLIP_RES: int = 384
EMB_DIM: int = 1152
DEGRADATIONS: Tuple[str, ...] = ("phone", "drone", "stage")
DEG_SOURCE_TYPE: Dict[str, int] = {"none": SOURCE_TYPES.index("pro_camera"),
                                   "phone": SOURCE_TYPES.index("phone"),
                                   "drone": SOURCE_TYPES.index("drone"),
                                   "stage": SOURCE_TYPES.index("pro_camera")}

#: T03 zero-shot ``scene`` labels (``windows.csv``) -> SHOT_TYPES name. Listed with
#: ``pd.read_csv('data/v1/windows.csv').scene.value_counts()`` on 12 Dec 2026 (10 labels).
SCENE_TO_SHOT_TYPE: Dict[str, str] = {
    "closeup_performer": "artist_close",
    "crowd": "crowd",
    "backstage": "other",
    "dj_booth": "dj_booth",
    "stage": "stage_wide",
    "drone_aerial": "drone",
    "pyro": "lights_pyro",
    "landscape": "other",
    "lasers_lights": "lights_pyro",
    "confetti": "lights_pyro",
}
ARTIST_VISIBLE_TYPES: Tuple[str, ...] = ("artist_close", "dj_booth", "stage_close")
#: T03 ``why`` values of non-usable shots that still show real content (embedded with ``--embed-short``).
EXTRA_REAL_WHY: Tuple[str, ...] = ("short", "static")

#: T03 gradual-transition subtype -> VIDEO_TRANSITIONS name (hard cuts -> hard_cut; unknown gradual -> dissolve).
GRADUAL_SUBTYPE_TO_VTRANS: Dict[str, str] = {
    "fade": "dissolve", "dissolve": "dissolve", "crossfade": "dissolve",
    "flash": "flash", "white": "flash", "whip": "whip_pan", "zoom": "zoom_blur", "glitch": "glitch",
}

#: Synthetic editor: preferred shot types per section name (missing -> any shot).
SECTION_SHOT_PREF: Dict[str, Tuple[str, ...]] = {
    "drop": ("lights_pyro", "crowd", "stage_wide"),
    "build": ("stage_close", "artist_close", "dj_booth"),
    "break": ("drone", "other"), "intro": ("drone", "other"), "outro": ("drone", "other"),
}


# =============================================================================== generic helpers
def stable_seed(*parts: Any) -> int:
    """Deterministic 32-bit seed from the string forms of ``parts`` (crc32)."""
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) & 0xFFFFFFFF


def _atomic(path: Path, write_fn: Callable[[Path], None]) -> None:
    """Write via ``write_fn(tmp)`` then rename onto ``path`` (no torn files on a crash)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    write_fn(tmp)
    os.replace(tmp, path)


def save_npz_atomic(path: Path, **arrays: Any) -> None:
    """``np.savez`` (uncompressed) atomically."""
    def _w(tmp: Path) -> None:
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
    _atomic(path, _w)


def save_npz_if_changed(path: Path, force: bool = False, **arrays: np.ndarray) -> bool:
    """Write ``arrays`` atomically unless ``path`` already holds identical arrays (and not ``force``).

    Returns True if the file was (re)written. Keeps reruns idempotent without leaving stale files.
    """
    path = Path(path)
    if path.exists() and not force:
        try:
            with np.load(path, allow_pickle=False) as z:
                if set(z.files) == set(arrays) and all(
                        z[k].dtype == np.asarray(v).dtype and np.array_equal(z[k], v) for k, v in arrays.items()):
                    return False
        except (OSError, ValueError):
            pass
    save_npz_atomic(path, **arrays)
    return True


def save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    """``np.save`` atomically."""
    def _w(tmp: Path) -> None:
        with open(tmp, "wb") as fh:
            np.save(fh, arr)
    _atomic(path, _w)


def save_parquet_atomic(path: Path, df: pd.DataFrame) -> None:
    """``DataFrame.to_parquet`` atomically (pyarrow, no index)."""
    _atomic(path, lambda tmp: df.to_parquet(tmp, index=False))


def save_parquet_if_changed(path: Path, df: pd.DataFrame, force: bool = False) -> bool:
    """Write ``df`` atomically unless ``path`` holds an equal frame (parquet bytes are not reproducible)."""
    path = Path(path)
    if path.exists() and not force:
        try:
            old = pd.read_parquet(path)
            if old.equals(df.reset_index(drop=True)) and old.dtypes.equals(df.dtypes):
                return False
        except (OSError, ValueError):
            pass
    save_parquet_atomic(path, df)
    return True


def save_npy_if_changed(path: Path, arr: np.ndarray, force: bool = False) -> bool:
    """Write ``arr`` atomically unless ``path`` holds an identical array."""
    path = Path(path)
    if path.exists() and not force:
        old = np.load(path, mmap_mode="r")
        if old.dtype == arr.dtype and old.shape == arr.shape and np.array_equal(old, arr):
            return False
    save_npy_atomic(path, arr)
    return True


def save_json_atomic(path: Path, obj: Any) -> None:
    """Pretty JSON atomically (NaN -> null)."""
    def _clean(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not math.isfinite(float(o)) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        return o
    _atomic(path, lambda tmp: Path(tmp).write_text(json.dumps(_clean(obj), indent=1)))


def load_analysis(path: Path) -> Dict[str, np.ndarray]:
    """Load the §1 keys used here from a music-analysis npz (missing optional keys -> empty/None)."""
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in ("beats", "downbeats", "beat_in_bar", "bar_in_phrase", "section",
                                  "rms_db", "drop_beats", "ibi") if k in z.files}
        out["bpm"] = float(z["bpm"]) if "bpm" in z.files else float("nan")
        out["energy"] = z["energy"] if "energy" in z.files else None
    beats = np.asarray(out["beats"], np.float64)
    nb = len(beats)
    out["beats"] = beats
    out["downbeats"] = np.asarray(out.get("downbeats", np.zeros(0)), np.float64)
    out["drop_beats"] = np.asarray(out.get("drop_beats", np.zeros(0)), np.int64)
    if "ibi" not in out:
        out["ibi"] = local_ibi(beats)
    for k, fill in (("beat_in_bar", 0), ("bar_in_phrase", 0), ("section", SECTIONS.index("unknown"))):
        if k not in out:
            out[k] = np.full(nb, fill, np.int8)
    if "rms_db" not in out:
        out["rms_db"] = np.full(nb, np.nan, np.float32)
    return out


def load_shot_json(path: Path) -> Optional[Dict[str, Any]]:
    """T03 shot list, or None if skipped / still being written."""
    d = json.loads(Path(path).read_text())
    if d.get("skipped") or d.get("done") is False:
        return None
    return d


# =============================================================================== beat helpers
def local_ibi(beats: np.ndarray) -> np.ndarray:
    """Local inter-beat interval per beat, s (last = previous); float32 (Nb,)."""
    beats = np.asarray(beats, np.float64)
    if len(beats) < 2:
        return np.full(len(beats), 0.5, np.float32)
    d = np.diff(beats)
    return np.concatenate([d, d[-1:]]).astype(np.float32)


def nearest_beat(beats: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Nearest beat index and signed offset ``t - beats[idx]`` (s) for each time in ``t``.

    ``beats`` must be sorted and non-empty.
    """
    beats = np.asarray(beats, np.float64)
    t = np.atleast_1d(np.asarray(t, np.float64))
    if len(beats) == 0:
        raise ValueError("nearest_beat: empty beat grid")
    j = np.clip(np.searchsorted(beats, t), 1, max(1, len(beats) - 1))
    if len(beats) == 1:
        idx = np.zeros(len(t), np.int64)
    else:
        left, right = beats[j - 1], beats[j]
        idx = np.where(np.abs(t - left) <= np.abs(right - t), j - 1, j).astype(np.int64)
    return idx, t - beats[idx]


def frac_beat_position(beats: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Continuous beat position of times ``t`` (beats); linear inside the grid, extrapolated with the edge IBI."""
    beats = np.asarray(beats, np.float64)
    t = np.atleast_1d(np.asarray(t, np.float64))
    if len(beats) < 2:
        return np.full(len(t), np.nan)
    pos = np.interp(t, beats, np.arange(len(beats), dtype=np.float64))
    ibi0, ibi1 = beats[1] - beats[0], beats[-1] - beats[-2]
    pos = np.where(t < beats[0], (t - beats[0]) / ibi0, pos)
    pos = np.where(t > beats[-1], len(beats) - 1 + (t - beats[-1]) / ibi1, pos)
    return pos


def on_beat(offsets_s: np.ndarray, tol_s: float = ON_BEAT_TOL_S) -> np.ndarray:
    """Boolean mask ``|offset| <= tol_s``."""
    return np.abs(np.asarray(offsets_s, np.float64)) <= tol_s


def chance_on_beat_rate(ibi_s: np.ndarray, tol_s: float = ON_BEAT_TOL_S) -> float:
    """Expected on-beat rate of uniformly random cut times: mean over cuts of ``min(1, 2*tol/IBI)``."""
    ibi_s = np.asarray(ibi_s, np.float64)
    if len(ibi_s) == 0:
        return float("nan")
    return float(np.mean(np.minimum(1.0, 2.0 * tol_s / np.maximum(ibi_s, 1e-6))))


def vtrans_index(kind: str, subtype: str) -> int:
    """VIDEO_TRANSITIONS index of a T03 transition (hard -> hard_cut; gradual via GRADUAL_SUBTYPE_TO_VTRANS)."""
    if kind == "hard":
        return VIDEO_TRANSITIONS.index("hard_cut")
    if kind == "gradual":
        return VIDEO_TRANSITIONS.index(GRADUAL_SUBTYPE_TO_VTRANS.get((subtype or "").lower(), "dissolve"))
    return IGNORE


def terciles(values: np.ndarray) -> Tuple[float, float]:
    """33rd/67th percentiles of the finite values (NaN, NaN if fewer than 3)."""
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return float("nan"), float("nan")
    return float(np.percentile(v, 100 / 3)), float(np.percentile(v, 200 / 3))


def tercile_of(x: np.ndarray, edges: Tuple[float, float]) -> np.ndarray:
    """0/1/2 tercile labels of ``x`` given ``edges``; -1 where x or edges are not finite."""
    x = np.asarray(x, np.float64)
    lo, hi = edges
    out = np.where(x < lo, 0, np.where(x < hi, 1, 2)).astype(np.int8)
    bad = ~np.isfinite(x) | (not (math.isfinite(lo) and math.isfinite(hi)))
    return np.where(bad, -1, out).astype(np.int8)


# =============================================================================== R4
def transition_table(shot_json: Dict[str, Any]) -> pd.DataFrame:
    """Transitions of one edit: ``cut_idx, t_s, kind, subtype, dur_s`` (t_s = T03 centre time, s)."""
    rows = []
    for i, tr in enumerate(shot_json.get("transitions", [])):
        kind = tr["kind"]
        dur = 0.0 if kind == "hard" else (int(tr["end_f"]) - int(tr["start_f"]) + 1) / ANALYSIS_FPS
        rows.append({"cut_idx": i, "t_s": float(tr["center_s"]), "kind": kind,
                     "subtype": tr.get("subtype") or "", "dur_s": dur})
    return pd.DataFrame(rows, columns=["cut_idx", "t_s", "kind", "subtype", "dur_s"])


def video_beat_range(beats: np.ndarray, duration_s: float) -> Tuple[int, int]:
    """[b0, b1) indices of beats inside [0, duration_s)."""
    beats = np.asarray(beats, np.float64)
    return int(np.searchsorted(beats, 0.0, "left")), int(np.searchsorted(beats, duration_s, "left"))


def cut_grammar_rows(shot_json: Dict[str, Any], ana: Dict[str, np.ndarray]) -> pd.DataFrame:
    """One R4 ``cut_grammar`` row per transition of the edit (see module docs / brief for columns)."""
    tr = transition_table(shot_json)
    beats = ana["beats"]
    vid, split = shot_json["video_id"], shot_json.get("split", "")
    cols = ["video_id", "split", "cut_idx", "t_s", "kind", "subtype", "dur_s", "nearest_beat",
            "beat_offset_s", "on_beat_70ms", "on_downbeat_70ms", "beat_in_bar", "bar_in_phrase", "section",
            "rms_db", "energy_tercile", "drop_dist_beats", "prev_shot_len_s", "prev_shot_len_beats", "music_ok"]
    if tr.empty or len(beats) < 2:
        return pd.DataFrame(columns=cols)
    t = tr["t_s"].to_numpy()
    idx, off = nearest_beat(beats, t)
    if len(ana["downbeats"]):
        _, doff = nearest_beat(ana["downbeats"], t)
    else:
        doff = np.full(len(t), np.inf)
    vb0, vb1 = video_beat_range(beats, float(shot_json["src"]["duration"]))
    edges = terciles(ana["rms_db"][vb0:vb1])
    rms = ana["rms_db"][idx].astype(np.float64)
    drops = np.asarray(ana["drop_beats"], np.int64)
    if len(drops):
        dd = idx[:, None] - drops[None, :]
        drop_dist = dd[np.arange(len(idx)), np.argmin(np.abs(dd), axis=1)].astype(np.float64)
    else:
        drop_dist = np.full(len(idx), np.nan)
    prev_t = np.concatenate([[0.0], t[:-1]])
    pos = frac_beat_position(beats, t)
    prev_pos = frac_beat_position(beats, prev_t)
    df = pd.DataFrame({
        "video_id": vid, "split": split, "cut_idx": tr["cut_idx"].to_numpy(np.int32), "t_s": t,
        "kind": tr["kind"].to_numpy(), "subtype": tr["subtype"].to_numpy(), "dur_s": tr["dur_s"].to_numpy(),
        "nearest_beat": idx.astype(np.int32), "beat_offset_s": off,
        "on_beat_70ms": on_beat(off), "on_downbeat_70ms": on_beat(doff),
        "beat_in_bar": ana["beat_in_bar"][idx].astype(np.int8),
        "bar_in_phrase": ana["bar_in_phrase"][idx].astype(np.int8),
        "section": ana["section"][idx].astype(np.int8), "rms_db": rms,
        "energy_tercile": tercile_of(rms, edges), "drop_dist_beats": drop_dist,
        "prev_shot_len_s": t - prev_t, "prev_shot_len_beats": pos - prev_pos,
        "music_ok": (t >= beats[0]) & (t <= beats[-1]),
    })
    return df[cols]


def _nanrate(mask: np.ndarray) -> float:
    return float(np.mean(mask)) if len(mask) else float("nan")


def edit_stats_row(cuts: pd.DataFrame, shot_json: Dict[str, Any], ana: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """One R4 ``edit_stats`` row. Rates use music_ok cuts; shot lengths use cuts whose previous cut is also music_ok."""
    beats = ana["beats"]
    vb0, vb1 = video_beat_range(beats, float(shot_json["src"]["duration"]))
    ok = cuts[cuts["music_ok"]] if len(cuts) else cuts
    ibi_at = ana["ibi"][ok["nearest_beat"].to_numpy(np.int64)] if len(ok) else np.zeros(0)
    prev_ok = np.concatenate([[False], cuts["music_ok"].to_numpy(bool)[:-1]]) if len(cuts) else np.zeros(0, bool)
    sl = cuts[cuts["music_ok"].to_numpy(bool) & prev_ok] if len(cuts) else cuts
    out: Dict[str, Any] = {
        "video_id": shot_json["video_id"], "split": shot_json.get("split", ""), "bpm": float(ana["bpm"]),
        "n_cuts": int(len(cuts)), "n_hard": int((cuts["kind"] == "hard").sum()) if len(cuts) else 0,
        "n_gradual": int((cuts["kind"] == "gradual").sum()) if len(cuts) else 0,
        "n_cuts_music_ok": int(len(ok)),
        "cut_on_beat_rate_70ms": _nanrate(ok["on_beat_70ms"].to_numpy(bool)) if len(ok) else float("nan"),
        "chance_on_beat_rate": chance_on_beat_rate(ibi_at),
        "on_downbeat_rate": _nanrate(ok["on_downbeat_70ms"].to_numpy(bool)) if len(ok) else float("nan"),
        "shots_per_bar": (len(ok) / ((vb1 - vb0) / 4.0)) if vb1 > vb0 else float("nan"),
        "median_shot_beats": float(np.median(sl["prev_shot_len_beats"])) if len(sl) else float("nan"),
        "median_shot_s": float(np.median(sl["prev_shot_len_s"])) if len(sl) else float("nan"),
    }
    for k, name in enumerate(("low", "mid", "high")):
        v = sl.loc[sl["energy_tercile"] == k, "prev_shot_len_beats"] if len(sl) else []
        out[f"median_shot_beats_{name}"] = float(np.median(v)) if len(v) else float("nan")
    n_drops = int(len(ana["drop_beats"]))
    near = (np.abs(ok["drop_dist_beats"].to_numpy(np.float64)) <= DROP_NEAR_BEATS) if len(ok) else np.zeros(0, bool)
    grad = (ok["kind"] == "gradual").to_numpy(bool) if len(ok) else np.zeros(0, bool)
    out["gradual_within_2bars_of_drop_rate"] = (_nanrate(near[grad]) if (n_drops and grad.any()) else float("nan"))
    out["any_within_2bars_of_drop_rate"] = _nanrate(near) if (n_drops and len(ok)) else float("nan")
    out["n_drops"] = n_drops
    return out


def shot_bounds(shot_json: Dict[str, Any]) -> np.ndarray:
    """Shot i covers [bounds[i], bounds[i+1]) s; boundaries are T03 transition centres (len = n_shots + 1)."""
    shots = shot_json["shots"]
    centres = [float(t["center_s"]) for t in shot_json.get("transitions", [])]
    if len(centres) != len(shots) - 1:
        raise ValueError(f"{shot_json['video_id']}: {len(shots)} shots but {len(centres)} transitions")
    return np.asarray([0.0] + centres + [float(shot_json["src"]["duration"])], np.float64)


def beat_shot_assignment(beats: np.ndarray, ibi: np.ndarray, bounds: np.ndarray,
                         valid: np.ndarray) -> np.ndarray:
    """Shot index on screen in each beat (sampled at mid-beat, ``beat + ibi/2``); IGNORE if invalid/outside.

    Sampling at mid-beat makes the incoming shot the target at a cut's nearest beat (|offset| <= IBI/2).
    """
    tm = np.asarray(beats, np.float64) + 0.5 * np.asarray(ibi, np.float64)
    k = np.searchsorted(bounds, tm, "right") - 1
    inside = (k >= 0) & (k < len(bounds) - 1) & (tm >= 0.0)
    kk = np.clip(k, 0, len(bounds) - 2)
    ok = inside & np.asarray(valid, bool)[kk]
    return np.where(ok, kk, IGNORE).astype(np.int32)


def build_seq(shot_json: Dict[str, Any], ana: Dict[str, np.ndarray], cuts: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Beat-grid planner supervision (§2 ``seq/<vid>.npz``).

    ``cut`` uint8, ``cut_offset_s`` float32 (NaN where no cut), ``shot`` int32 (usable shots only),
    ``shot_all`` int32 (extra: any non-black shot), ``vtrans`` int16, ``shot_ids`` str. When two cuts
    map to one beat, the one with the smaller |offset| wins.
    """
    beats, ibi = ana["beats"], ana["ibi"]
    nb = len(beats)
    cut = np.zeros(nb, np.uint8)
    off = np.full(nb, np.nan, np.float32)
    vt = np.full(nb, IGNORE, np.int16)
    for r in cuts[cuts["music_ok"]].itertuples(index=False) if len(cuts) else []:
        b = int(r.nearest_beat)
        if cut[b] and abs(off[b]) <= abs(r.beat_offset_s):
            continue
        cut[b], off[b], vt[b] = 1, r.beat_offset_s, vtrans_index(r.kind, r.subtype)
    shots = shot_json["shots"]
    bounds = shot_bounds(shot_json)
    usable = np.asarray([bool(s.get("usable")) for s in shots])
    non_black = np.asarray([s.get("why") not in ("black",) for s in shots])
    return {"cut": cut, "cut_offset_s": off, "vtrans": vt,
            "shot": beat_shot_assignment(beats, ibi, bounds, usable),
            "shot_all": beat_shot_assignment(beats, ibi, bounds, non_black),
            "shot_ids": np.asarray([s["shot_id"] for s in shots], dtype=str)}


def r4_summary(cuts: pd.DataFrame, stats: pd.DataFrame) -> Dict[str, Any]:
    """Pooled R4 numbers over all edits (music_ok cuts)."""
    ok = cuts[cuts["music_ok"].astype(bool)]
    prev_ok = cuts.groupby("video_id")["music_ok"].shift(1, fill_value=False).astype(bool)
    sl = cuts[cuts["music_ok"].astype(bool) & prev_ok]
    near = np.abs(ok["drop_dist_beats"].to_numpy(np.float64)) <= DROP_NEAR_BEATS
    has_drop = np.isfinite(ok["drop_dist_beats"].to_numpy(np.float64))
    grad = (ok["kind"] == "gradual").to_numpy(bool)
    out: Dict[str, Any] = {
        "n_edits": int(len(stats)), "n_cuts": int(len(cuts)), "n_cuts_music_ok": int(len(ok)),
        "n_hard": int((cuts["kind"] == "hard").sum()), "n_gradual": int((cuts["kind"] == "gradual").sum()),
        "pooled_cut_on_beat_rate_70ms": float(ok["on_beat_70ms"].mean()),
        "pooled_chance_on_beat_rate": float(np.nansum(stats["chance_on_beat_rate"] * stats["n_cuts_music_ok"])
                                            / max(1, stats["n_cuts_music_ok"].sum())),
        "pooled_on_downbeat_rate_70ms": float(ok["on_downbeat_70ms"].mean()),
        "median_shot_beats": float(sl["prev_shot_len_beats"].median()),
        "median_shot_s": float(sl["prev_shot_len_s"].median()),
        "median_edit_shots_per_bar": float(stats["shots_per_bar"].median()),
        "median_edit_on_beat_rate": float(stats["cut_on_beat_rate_70ms"].median()),
        "median_edit_chance_rate": float(stats["chance_on_beat_rate"].median()),
        "n_edits_with_drops": int((stats["n_drops"] > 0).sum()),
        "gradual_within_2bars_of_drop_rate": float(near[grad & has_drop].mean()) if (grad & has_drop).any() else None,
        "any_within_2bars_of_drop_rate": float(near[has_drop].mean()) if has_drop.any() else None,
        "on_beat_rate_by_kind": {k: float(g["on_beat_70ms"].mean()) for k, g in ok.groupby("kind")},
    }
    for k, name in enumerate(("low", "mid", "high")):
        v = sl.loc[sl["energy_tercile"] == k, "prev_shot_len_beats"]
        out[f"median_shot_beats_{name}_energy"] = float(v.median()) if len(v) else None
    # diagnostic: mode of the signed hard-cut offset (10 ms bins, +-250 ms) and the on-beat rate around it
    o = ok.loc[ok["kind"] == "hard", "beat_offset_s"].to_numpy(np.float64)
    if len(o):
        h, e = np.histogram(o, bins=np.arange(-0.25, 0.2501, 0.01))
        mode = float(e[np.argmax(h)] + 0.005)
        out["hard_cut_offset_mode_s"] = mode
        out["hard_cut_offset_median_s"] = float(np.median(o))
        out["on_beat_rate_70ms_around_mode"] = float(np.mean(np.abs(o - mode) <= ON_BEAT_TOL_S))
    return out


# =============================================================================== R5: shot table / types
def shot_table(shot_jsons: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    """All T03 shots: ``shot_id, video_id, split, local_idx, start_s, end_s, usable, why, motion``."""
    rows = []
    for d in shot_jsons:
        for i, s in enumerate(d["shots"]):
            rows.append({"shot_id": s["shot_id"], "video_id": d["video_id"], "split": d.get("split", ""),
                         "local_idx": i, "start_s": float(s["start_s"]), "end_s": float(s["end_s"]),
                         "usable": bool(s.get("usable")), "why": s.get("why") or "",
                         "motion": float(s.get("motion") or 0.0)})
    return pd.DataFrame(rows)


def shot_types_from_windows(windows: pd.DataFrame, shot_ids: Sequence[str], feats: np.ndarray
                            ) -> Tuple[np.ndarray, np.ndarray]:
    """SHOT_TYPES index per shot from T03 window ``scene`` tags.

    Majority vote over windows touching the shot (intra windows weight 2, gradual windows weight 1, both
    sides); shots without any window get the type of their most cosine-similar tagged shot (``feats``
    rows aligned with ``shot_ids``). Returns (type_idx int8, method str array: window|knn|none).
    """
    other = SHOT_TYPES.index("other")
    votes: Dict[str, Dict[int, float]] = {}
    for r in windows[["type", "shot_a", "shot_b", "scene"]].itertuples(index=False):
        t = SHOT_TYPES.index(SCENE_TO_SHOT_TYPE.get(str(r.scene), "other"))
        w = 2.0 if r.type == "intra" else 1.0
        for s in {r.shot_a, r.shot_b}:
            if isinstance(s, str) and s:
                votes.setdefault(s, {}).setdefault(t, 0.0)
                votes[s][t] += w
    types = np.full(len(shot_ids), other, np.int8)
    method = np.full(len(shot_ids), "none", dtype=object)
    for i, s in enumerate(shot_ids):
        if s in votes:
            v = votes[s]
            types[i] = max(sorted(v), key=lambda k: v[k])
            method[i] = "window"
    tagged = method == "window"
    if tagged.any() and (~tagged).any():
        f = feats.astype(np.float32)
        f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-8
        sim = f[~tagged] @ f[tagged].T
        types[~tagged] = types[tagged][np.argmax(sim, axis=1)]
        method[~tagged] = "knn"
    return types, method.astype(str)


# =============================================================================== R5: frames, degradation, quality
def resize_long_side(img: np.ndarray, max_side: int = 640) -> np.ndarray:
    """Down-scale (INTER_AREA) so that max(h, w) <= max_side; never up-scales."""
    import cv2
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def read_frame_at(cap: Any, t_s: float, crop: Optional[Sequence[int]] = None) -> Optional[np.ndarray]:
    """RGB uint8 frame at ``t_s`` from an open ``cv2.VideoCapture`` (seek by time), cropped [x, y, w, h]."""
    import cv2
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_s) * 1000.0)
    ok, bgr = cap.read()
    if not ok or bgr is None:
        return None
    if crop:
        x, y, w, h = (int(v) for v in crop)
        bgr = bgr[y:y + h, x:x + w]
    return resize_long_side(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 640)


def jpeg_roundtrip(img: np.ndarray, quality: int) -> np.ndarray:
    """RGB uint8 -> JPEG (quality 1..100) -> RGB uint8."""
    import cv2
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _motion_blur(img: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    import cv2
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def degrade_phone(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Phone look: 9:16 centre crop, hand-shake affine jitter + motion blur, auto-exposure gain, noise, JPEG 10-30."""
    import cv2
    h, w = img.shape[:2]
    cw = min(w, int(round(h * 9 / 16)))
    x0 = (w - cw) // 2
    im = img[:, x0:x0 + cw].copy()
    h, w = im.shape[:2]
    tx, ty = rng.uniform(-0.04, 0.04, 2)
    rot, scale = rng.uniform(-4.0, 4.0), rng.uniform(1.0, 1.08)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rot, scale)
    m[:, 2] += (tx * w, ty * h)
    im = cv2.warpAffine(im, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    blur_len = int(rng.integers(3, 16)) | 1
    blur_ang = float(rng.uniform(0, 180))
    im = _motion_blur(im, blur_len, blur_ang)
    gain = float(rng.uniform(0.6, 1.6))
    sigma = float(rng.uniform(2.0, 8.0))
    x = im.astype(np.float32) * gain + rng.normal(0.0, sigma, im.shape).astype(np.float32)
    im = np.clip(x, 0, 255).astype(np.uint8)
    q = int(rng.integers(10, 31))
    im = jpeg_roundtrip(im, q)
    shake = float(math.hypot(tx, ty) + blur_len / max(h, w))
    return im, {"crop_9_16": [int(x0), int(cw)], "tx": float(tx), "ty": float(ty), "rot_deg": float(rot),
                "scale": float(scale), "blur_len_px": blur_len, "blur_angle_deg": blur_ang, "gain": gain,
                "noise_sigma_255": sigma, "jpeg_q": q, "shake_amp": shake}


def degrade_drone(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Drone/wide look: zoom-out (down-scale 0.6-0.8, reflect pad), slight rotation, haze + contrast loss, JPEG 40-60."""
    import cv2
    h, w = img.shape[:2]
    s = float(rng.uniform(0.6, 0.8))
    sw, sh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    top, left = (h - sh) // 2, (w - sw) // 2
    im = cv2.copyMakeBorder(small, top, h - sh - top, left, w - sw - left, cv2.BORDER_REFLECT)
    rot = float(rng.uniform(-3.0, 3.0))
    im = cv2.warpAffine(im, cv2.getRotationMatrix2D((w / 2, h / 2), rot, 1.0), (w, h), borderMode=cv2.BORDER_REFLECT)
    haze = float(rng.uniform(0.08, 0.25))
    contrast = float(rng.uniform(0.75, 0.92))
    x = im.astype(np.float32)
    x = (x - x.mean()) * contrast + x.mean()
    x = x * (1 - haze) + 220.0 * haze
    im = np.clip(x, 0, 255).astype(np.uint8)
    q = int(rng.integers(40, 61))
    return jpeg_roundtrip(im, q), {"scale": s, "rot_deg": rot, "haze": haze, "contrast": contrast, "jpeg_q": q,
                                   "shake_amp": 0.0}


def degrade_stage(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Stage/telephoto look: centre crop 0.5-0.7 up-scaled back, mild gaussian blur, JPEG 60-80."""
    import cv2
    h, w = img.shape[:2]
    c = float(rng.uniform(0.5, 0.7))
    cw, ch = max(1, round(w * c)), max(1, round(h * c))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    im = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_CUBIC)
    sig = float(rng.uniform(0.5, 1.5))
    im = cv2.GaussianBlur(im, (0, 0), sig)
    q = int(rng.integers(60, 81))
    return jpeg_roundtrip(im, q), {"crop_frac": c, "blur_sigma_px": sig, "jpeg_q": q, "shake_amp": 0.0}


DEGRADERS: Dict[str, Callable[[np.ndarray, np.random.Generator], Tuple[np.ndarray, Dict[str, Any]]]] = {
    "phone": degrade_phone, "drone": degrade_drone, "stage": degrade_stage}


def degrade(img: np.ndarray, kind: str, shot_id: str, base_seed: int = 0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply degradation ``kind`` with a per-(shot, kind) seed; params include the seed."""
    seed = stable_seed(base_seed, shot_id, kind)
    out, params = DEGRADERS[kind](img, np.random.default_rng(seed))
    params["seed"] = int(seed)
    return out, params


def noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer (1996) fast noise std estimate of a grey image in [0, 1] units."""
    import cv2
    g = gray.astype(np.float64)
    h, w = g.shape
    if h < 3 or w < 3:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    r = cv2.filter2D(g, -1, k)[1:-1, 1:-1]
    return float(math.sqrt(math.pi / 2) * np.abs(r).sum() / (6.0 * (w - 2) * (h - 2)))


def quality_features(img: np.ndarray, lap_ref: float = 100.0) -> Dict[str, float]:
    """Frame quality: ``q_blur`` = 1/(1+LapVar/lap_ref) in (0,1] (higher = blurrier; grey resized to 384 px wide),
    ``q_exposure`` = |mean luma - 0.5|*2 in [0,1], ``q_noise`` = Immerkaer sigma in [0,1] luma units."""
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    g = cv2.resize(g, (384, max(1, round(h * 384 / w))), interpolation=cv2.INTER_AREA)
    lv = float(cv2.Laplacian(g.astype(np.float64), cv2.CV_64F).var())
    return {"q_blur": 1.0 / (1.0 + lv / lap_ref), "q_exposure": abs(float(g.mean()) / 255.0 - 0.5) * 2.0,
            "q_noise": noise_sigma(g / 255.0)}


def to_siglip_u8(img: np.ndarray) -> np.ndarray:
    """RGB uint8 -> 384x384 uint8 by PIL bilinear squash resize (as T03 ``tag_siglip.to_uint8_384``)."""
    from PIL import Image
    return np.asarray(Image.fromarray(img).convert("RGB").resize((SIGLIP_RES, SIGLIP_RES),
                                                                 resample=Image.BILINEAR), dtype=np.uint8)


class SigLIPImageEncoder:
    """SigLIP 2 vision tower in fp16 on one GPU (same preprocessing/pooling as T03 ``tag_siglip.SigLIPEncoder``)."""

    def __init__(self, model_dir: Path, device: str = "cuda:0", mem_fraction: Optional[float] = None) -> None:
        import torch
        from transformers import AutoModel
        if mem_fraction is not None and device.startswith("cuda"):
            torch.cuda.set_per_process_memory_fraction(mem_fraction, torch.device(device))
        model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, attn_implementation="sdpa")
        model.eval().requires_grad_(False)
        self.vision = model.vision_model.to(device=device, dtype=torch.float16)
        del model
        self.device = device

    def __call__(self, u8: np.ndarray) -> np.ndarray:
        """uint8 [B,384,384,3] -> L2-normalised float32 [B,1152]."""
        import torch
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(u8)).to(self.device).permute(0, 3, 1, 2).float()
            x = ((x / 255.0 - 0.5) / 0.5).half()
            e = self.vision(pixel_values=x).pooler_output.float()
            if not torch.isfinite(e).all():
                raise FloatingPointError("non-finite SigLIP image embedding")
            return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


# =============================================================================== R5: episodes
def chunk_ranges(b0: int, b1: int, size: int = 256, hop: int = 192, min_len: int = 32) -> List[Tuple[int, int]]:
    """Cover [b0, b1) with chunks of <= ``size`` beats at ``hop``; the last chunk is end-aligned. Drops < min_len."""
    n = b1 - b0
    if n < min_len:
        return []
    if n <= size:
        return [(b0, b1)]
    starts = list(range(b0, b1 - size + 1, hop))
    if starts[-1] + size < b1:
        starts.append(b1 - size)
    return [(s, s + size) for s in starts]


def build_real_pool(pos_bank: Sequence[int], other_same_edit: Sequence[int], degraded_of_pos: Sequence[int],
                    distractors: Sequence[int], rng: np.random.Generator, pool_size: int = 160,
                    n_other: int = 2) -> np.ndarray:
    """Pool of bank indices: positives + <= n_other same-edit shots + hard negatives + distractors, shuffled.

    Positives are always kept; hard negatives are truncated, distractors fill up to ``pool_size``.
    """
    pos = list(dict.fromkeys(int(p) for p in pos_bank))
    oth = [int(x) for x in other_same_edit if int(x) not in set(pos)]
    oth = list(rng.permutation(oth)[:n_other]) if oth else []
    pool = pos + [int(x) for x in oth]
    room = max(0, pool_size - len(pool))
    neg = [int(x) for x in degraded_of_pos][:room]
    pool += neg
    room = max(0, pool_size - len(pool))
    taken = set(pool)
    dis = [int(x) for x in distractors if int(x) not in taken]
    if room and dis:
        pool += [int(x) for x in rng.choice(dis, size=min(room, len(dis)), replace=False)]
    return np.asarray(rng.permutation(pool), np.int32)


def section_run_left(section: np.ndarray) -> np.ndarray:
    """Beats remaining in the current constant-section run, including the current beat (>= 1)."""
    s = np.asarray(section)
    left = np.ones(len(s), np.int64)
    for i in range(len(s) - 2, -1, -1):
        if s[i] == s[i + 1]:
            left[i] = left[i + 1] + 1
    return left


def base_cut_period(section_name: str, beats_left: int) -> int:
    """Rule-editor cut period, beats: drop 2, build 4 (2 in its last bar), intro/break/outro 8, else 4."""
    if section_name == "drop":
        return 2
    if section_name == "build":
        return 2 if beats_left <= 4 else 4
    if section_name in ("intro", "break", "outro"):
        return 8
    return 4


def rule_based_edit(section: np.ndarray, drop_local: Iterable[int], pool_types: np.ndarray,
                    pool_qblur: np.ndarray, rng: np.random.Generator, min_reuse_beats: int = 16
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic edit on a beat segment -> (cut uint8, shot int32 pool idx, vtrans int16).

    Period from ``base_cut_period`` + jitter (period >= 8: -4/0/+4 beats w.p. .25/.5/.25; period 4: +0/+4
    w.p. .7/.3; period 2: none). Cuts are forced at drop downbeats (vtrans ``flash``); cuts in breaks use
    ``dissolve``; otherwise ``hard_cut``. Shot choice: section-preferred types, not on screen within
    ``min_reuse_beats``, uniformly among the sharper half (lower q_blur). ``cut[0] = 0`` (episode start).
    """
    n = len(section)
    names = [SECTIONS[int(s)] if 0 <= int(s) < len(SECTIONS) else "unknown" for s in section]
    left = section_run_left(section)
    drops = set(int(d) for d in drop_local if 0 <= int(d) < n)
    cut = np.zeros(n, np.uint8)
    shot = np.full(n, IGNORE, np.int32)
    vt = np.full(n, IGNORE, np.int16)
    last_seen = np.full(len(pool_types), -10 ** 9, np.int64)
    pref_idx = {k: {SHOT_TYPES.index(t) for t in v} for k, v in SECTION_SHOT_PREF.items()}

    def period(b: int) -> int:
        p = base_cut_period(names[b], int(left[b]))
        if p >= 8:
            p += int(rng.choice([-4, 0, 4], p=[0.25, 0.5, 0.25]))
        elif p == 4:
            p += int(rng.choice([0, 4], p=[0.7, 0.3]))
        return max(2, p)

    def choose(b: int, cur: int) -> int:
        free = [p for p in range(len(pool_types)) if p != cur and b - last_seen[p] >= min_reuse_beats]
        pref = pref_idx.get(names[b])
        cand = [p for p in free if pref is None or int(pool_types[p]) in pref] or free
        if not cand:
            cand = [p for p in range(len(pool_types)) if p != cur] or [cur]
        cand = sorted(cand, key=lambda p: (float(pool_qblur[p]), p))
        return int(rng.choice(cand[:max(1, math.ceil(len(cand) / 2))]))

    cur = choose(0, -1)
    next_cut = period(0)
    last_cut = 0
    for b in range(n):
        if b > 0 and (b >= next_cut or (b in drops and b - last_cut >= 2)):
            last_seen[cur] = b - 1
            cur = choose(b, cur)
            cut[b] = 1
            vt[b] = VIDEO_TRANSITIONS.index("flash" if b in drops else
                                            ("dissolve" if names[b] == "break" else "hard_cut"))
            last_cut, next_cut = b, b + period(b)
        shot[b] = cur
    return cut, shot, vt


def check_episode(ep: Dict[str, np.ndarray]) -> None:
    """Raise ValueError if an episode dict violates the §3 invariants."""
    nb = len(ep["cut"])
    if not (len(ep["shot"]) == len(ep["vtrans"]) == nb):
        raise ValueError("cut/shot/vtrans length mismatch")
    if ep["pool"].dtype != np.int32 or ep["cut"].dtype != np.uint8 or ep["shot"].dtype != np.int32 \
            or ep["vtrans"].dtype != np.int16:
        raise ValueError("wrong dtypes")
    s = ep["shot"]
    if np.any((s != IGNORE) & ((s < 0) | (s >= len(ep["pool"])))):
        raise ValueError("shot index outside pool")
    v = ep["vtrans"]
    if np.any((ep["cut"] == 1) & ((v < 0) | (v >= len(VIDEO_TRANSITIONS)))):
        raise ValueError("cut without valid vtrans")
    if np.any((ep["cut"] == 0) & (v != IGNORE)):
        raise ValueError("vtrans outside cut beats")
