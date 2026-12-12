#!/usr/bin/env python
"""SPEC §7 audio evaluation: DSP vs ACE-Step base vs ACE-Step LoRA transitions (T10).

Part A (``source=demo``): for every existing render dir in ``--demo-dirs`` (``mix.wav``, ``edl.json``,
``plan_debug.json`` written by ``omnimix.pipeline``), each ``edl.json["audio_transitions"][i]`` is scored on
the rendered mix over ``[start_s, end_s]`` (seams = start_s, end_s; ``item_id = <dirname>:t<i>``). The
variant label is ``plan_debug.json -> fallback_matrix.audio_bridges.used`` (dsp / base -> ace_base /
lora -> ace_lora); ``rendered_by`` is ``plan_debug.json -> audio_render.transitions[i].rendered_as``
(what ``omnimix.pipeline.mix.render_mix`` actually did). The planned tempo is the EDL output beat grid
(``edl["beats"]["time_s"]``; deck B is stretched onto deck A's beats inside a transition, so it is constant).

Part B (``source=heldout_pairs``): ``--n-pairs`` seeded pairs of distinct held-out A1 tracks (the source
tracks of ``omnimix.ace_lora.select_eval_windows`` = ``data/r3/val.json`` kind ``ramp``, the T06 held-out
selection; minus the demo masters in ``data/demo/masters``). Seams / bars / tempo path exactly as
``scripts/gen_audio_bridge.py`` (A ends on the A downbeat nearest 60 % of A, B starts on the B downbeat
nearest 30 s, 8 bars of context each side, cosine tempo ramp ``omnimix.audio_bridge.bridge_duration_s``).
Variants, all scored on the preview ``[8 bars of A | transition | 8 bars of B]``:

* ``dsp``: beat-matched equal-power crossfade over the bridge span: the ``bars`` bars of A after the seam and
  the ``bars`` bars of B before its seam (analysis downbeats) are each time-stretched (librosa phase vocoder)
  onto the span, i.e. B runs on A's beat grid; bass swap at the middle downbeat (20-150 Hz of A removed after
  it, of B before it). numpy/scipy/librosa only (:func:`dsp_transition`).
* ``ace_base`` / ``ace_lora``: ``omnimix.audio_bridge.AudioBridgeGenerator`` (ACE-Step 1.5 repaint, fp16 DiT on
  V100) with adapters off / on; the model is loaded once and reused for every pair.

Metrics (``omnimix.audio_metrics``; all at 44.1 kHz): ``downbeat_hit_start/end`` (1 if a Beat This! downbeat lies
within ±70 ms of the seam, via ``seam_downbeat_hits`` with the seam as reference), ``downbeat_hit`` (mean),
``bpm_drift`` (BPM, vs the planned tempo path), ``lufs_dip`` (LU, 4 s context), ``low_collision_db``
(:func:`low_collision_db`, dB), ``seconds`` (wall time to produce the transition; NaN for demo rows).

Resumable: rows keyed by ``(source, item_id, variant)`` already in ``--out`` are skipped (``--retry-failed``
recomputes rows with ok=False); rows are appended as they finish. ``--deadline-epoch`` > 0: no new row is
started after that unix time. The summary JSON is always rebuilt from the whole CSV.

Example: python scripts/eval_audio.py --n-pairs 20 --bars 8 --seed 0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
MIX_SR = 44_100  # Hz
LOW_BAND_HZ: Tuple[float, float] = (20.0, 150.0)
SEAM_TOL_S = 0.07  # s, downbeat hit tolerance
CTX_S = 4.0  # s, context for lufs_dip / low_collision_db
VARIANTS = ("dsp", "ace_base", "ace_lora")
VARIANT_OF_USED = {"dsp": "dsp", "base": "ace_base", "lora": "ace_lora"}
FIELDS = ["source", "item_id", "variant", "track_a", "track_b", "s0", "s1", "bars", "bpm_a", "bpm_b", "rendered_by",
          "downbeat_hit_start", "downbeat_hit_end", "downbeat_hit", "bpm_drift", "bpm_target_a", "bpm_target_b",
          "bpm_measured", "lufs_dip", "low_collision_db", "seconds", "nan", "ok", "error", "wav", "time"]
METRICS = ["downbeat_hit_start", "downbeat_hit_end", "downbeat_hit", "bpm_drift", "lufs_dip", "low_collision_db",
           "seconds", "nan"]
NUMERIC = set(METRICS) | {"s0", "s1", "bpm_a", "bpm_b", "bpm_target_a", "bpm_target_b", "bpm_measured"}
NAN = float("nan")


# ---------------------------------------------------------------------------------------------
# DSP transition + low-band metric (CPU, numpy/scipy)
# ---------------------------------------------------------------------------------------------
def _mono(y: np.ndarray) -> np.ndarray:
    """(C, n) or (n,) -> (n,) float64 mono downmix."""
    y = np.asarray(y, np.float64)
    return y.mean(axis=0) if y.ndim == 2 else y


def lowband(x: np.ndarray, sr: int, band: Tuple[float, float] = LOW_BAND_HZ, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass ``band`` (Hz) along the last axis (sosfiltfilt; same shape, float32)."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(order, [band[0], band[1]], btype="bandpass", fs=sr, output="sos")
    x = np.asarray(x, np.float64)
    if x.shape[-1] < 64:
        return np.zeros_like(x, np.float32)
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def low_collision_db(y: np.ndarray, sr: int, s0: float, s1: float, ctx_s: float = CTX_S,
                     band: Tuple[float, float] = LOW_BAND_HZ) -> float:
    """Low-band (20-150 Hz) build-up of the transition, dB.

    ``10 log10(P(s0..s1) / max(P(s0-ctx_s..s0), P(s1..s1+ctx_s)))`` where P is the mean power (energy per
    sample) of the band-passed mono downmix. > 0: more bass in the transition than in the louder context
    (two basslines colliding); NaN if the span or both contexts are empty or the contexts are silent.

    Args:
        y: audio (C, n) or (n,) at ``sr`` Hz.
        sr: sample rate (Hz).
        s0, s1: transition start / end (s), s1 > s0.
        ctx_s: context length on each side (s).
        band: pass band (Hz).
    """
    m = _mono(y)
    if not np.all(np.isfinite(m)) or not s1 > s0:
        return NAN
    lo = lowband(m, sr, band).astype(np.float64)
    n = lo.shape[-1]

    def power(t0: float, t1: float) -> float:
        i0, i1 = int(np.clip(round(t0 * sr), 0, n)), int(np.clip(round(t1 * sr), 0, n))
        return float(np.mean(lo[i0:i1] ** 2)) if i1 - i0 >= int(0.25 * sr) else NAN

    p_tr = power(s0, s1)
    ctx = [p for p in (power(s0 - ctx_s, s0), power(s1, s1 + ctx_s)) if math.isfinite(p)]
    if not math.isfinite(p_tr) or not ctx or max(ctx) <= 1e-20:
        return NAN
    return float(10.0 * math.log10(max(p_tr, 1e-20) / max(ctx)))


def stretch_to(x: np.ndarray, n_out: int) -> np.ndarray:
    """Time-stretch (C, T) to (C, n_out) samples with librosa's phase vocoder (pitch kept), float32."""
    import librosa
    x = np.asarray(x, np.float32)
    T = x.shape[-1]
    if T == 0 or n_out <= 0:
        return np.zeros(x.shape[:-1] + (max(n_out, 0),), np.float32)
    rate = T / n_out
    y = x if abs(rate - 1.0) < 1e-3 else librosa.effects.time_stretch(np.ascontiguousarray(x), rate=rate)
    y = np.nan_to_num(np.asarray(y, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if y.shape[-1] >= n_out:
        return np.ascontiguousarray(y[..., :n_out])
    return np.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, n_out - y.shape[-1])])


def dsp_transition(a_body: np.ndarray, b_body: np.ndarray, sr: int, n_out: int, bars: int,
                   bass_swap: bool = True, swap_fade_s: float = 0.02,
                   band: Tuple[float, float] = LOW_BAND_HZ) -> np.ndarray:
    """Beat-matched equal-power crossfade with an optional bass swap -> (2, n_out) float32.

    ``a_body``: the ``bars`` bars of deck A after the seam; ``b_body``: the ``bars`` bars of deck B before its
    seam (both (2, T) at ``sr`` Hz, starting/ending on downbeats). Both are time-stretched onto ``n_out``
    samples, so their beats coincide (B follows A's grid). Gains: A ``cos(pi/2 u)``, B ``sin(pi/2 u)``,
    u in [0, 1] over the span. Bass swap at the middle downbeat (bar ``bars // 2``, or the span middle for
    ``bars < 2``): the ``band`` of A is removed after it and the ``band`` of B before it (``swap_fade_s`` s
    linear swap ramp).
    """
    a = stretch_to(_stereo(a_body), n_out)
    b = stretch_to(_stereo(b_body), n_out)
    u = (np.arange(n_out, dtype=np.float64) + 0.5) / max(n_out, 1)
    ga, gb = np.cos(0.5 * np.pi * u), np.sin(0.5 * np.pi * u)
    if bass_swap:
        mid = int(round(n_out * ((bars // 2) / bars if bars >= 2 else 0.5)))
        f = max(1, int(swap_fade_s * sr))
        w = np.clip((np.arange(n_out) - (mid - f / 2)) / f, 0.0, 1.0)  # 0 before the swap, 1 after
        a = a - lowband(a, sr, band) * w[None].astype(np.float32)
        b = b - lowband(b, sr, band) * (1.0 - w)[None].astype(np.float32)
    return (a * ga[None] + b * gb[None]).astype(np.float32)


def _stereo(x: np.ndarray) -> np.ndarray:
    """Any (n,), (1, n), (2, n) or (n, 2) -> (2, n) float32."""
    x = np.asarray(x, np.float32)
    if x.ndim == 1:
        x = np.stack([x, x])
    if x.shape[0] not in (1, 2) and x.shape[-1] in (1, 2):
        x = x.T
    if x.shape[0] == 1:
        x = np.repeat(x, 2, 0)
    return np.ascontiguousarray(x[:2])


# ---------------------------------------------------------------------------------------------
# metrics on a scored signal
# ---------------------------------------------------------------------------------------------
def score(y: np.ndarray, sr: int, s0: float, s1: float, bpm_start: float, bpm_end: float, tracker: Any,
          ramp: str = "cosine") -> Dict[str, Any]:
    """All per-row metrics of ``y`` (2, n) with the transition at [s0, s1] s (see module docstring)."""
    from omnimix.audio_metrics import bpm_drift, lufs_dip, nan_flag, seam_downbeat_hits
    out: Dict[str, Any] = {k: NAN for k in ("downbeat_hit_start", "downbeat_hit_end", "downbeat_hit", "bpm_drift",
                                            "bpm_measured", "lufs_dip", "low_collision_db")}
    out["nan"] = bool(nan_flag(y))
    if out["nan"]:
        return out
    beats, dbs = tracker(y, sr)
    h = seam_downbeat_hits(dbs, np.array([s0, s1]), s0, s1, 0.0, 0.0, tol=SEAM_TOL_S)
    out.update(downbeat_hit_start=h["seam_a_hit"], downbeat_hit_end=h["seam_b_hit"], downbeat_hit=h["seam_hit"])
    d = bpm_drift(beats, s0, s1, bpm_start, bpm_end, ramp=ramp)
    out.update(bpm_drift=d["bpm_drift"], bpm_measured=d["bpm_measured"])
    out["lufs_dip"] = lufs_dip(y, sr, s0, s1, ctx_s=CTX_S)["lufs_dip"]
    out["low_collision_db"] = low_collision_db(y, sr, s0, s1, ctx_s=CTX_S)
    return out


# ---------------------------------------------------------------------------------------------
# CSV / resume
# ---------------------------------------------------------------------------------------------
def read_rows(path: Path) -> List[Dict[str, str]]:
    """All rows of an existing CSV (empty list if missing)."""
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _truthy(v: Any) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


class RowWriter:
    """Appends rows to ``path`` (header written once; flushes after every row)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        if not new:
            with open(path, newline="") as f:
                header = next(csv.reader(f), [])
            if header != FIELDS:
                raise SystemExit(f"[eval_audio] {path} has a different header; use a new --out")
        self.f = open(path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            self.w.writeheader()
            self.f.flush()

    def write(self, row: Dict[str, Any]) -> None:
        r = {k: row.get(k, NAN if k in NUMERIC else "") for k in FIELDS}
        for k, v in r.items():
            if isinstance(v, (float, np.floating)):
                r[k] = "nan" if not math.isfinite(float(v)) else f"{float(v):.6g}"
        self.w.writerow(r)
        self.f.flush()

    def close(self) -> None:
        self.f.close()


# ---------------------------------------------------------------------------------------------
# shared GPU models (lazy)
# ---------------------------------------------------------------------------------------------
class Models:
    """Lazily created Beat This! tracker and ACE-Step generator (loaded once, base + LoRA)."""

    def __init__(self, lora_dir: Optional[Path], max_gpu_gib: float) -> None:
        self.lora_dir = lora_dir
        self.max_gpu_gib = max_gpu_gib
        self._tracker: Any = None
        self._gen: Any = None
        self.gen_error: Optional[str] = None
        self.load_wall_s: Optional[float] = None
        self.gen_info: Dict[str, Any] = {}

    def cap(self) -> None:
        """Cap this process at ``max_gpu_gib`` / 32 of the GPU (shared V100-32GB)."""
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(min(1.0, self.max_gpu_gib / 32.0), 0)

    @property
    def tracker(self) -> Any:
        if self._tracker is None:
            import torch
            from omnimix.audio_metrics import BeatTracker
            self.cap()
            self._tracker = BeatTracker(device="cuda" if torch.cuda.is_available() else "cpu")
        return self._tracker

    def gen(self) -> Any:
        """The AudioBridgeGenerator (None if loading failed; error in ``gen_error``)."""
        if self._gen is None and self.gen_error is None:
            t0 = time.perf_counter()
            try:
                from omnimix.audio_bridge import AudioBridgeGenerator
                self.cap()
                g = AudioBridgeGenerator(lora_ckpt=self.lora_dir, max_gib=self.max_gpu_gib)
                self.cap()  # load_handler sets its own cap (max_gib / total); keep ours (max_gib / 32)
                g._tracker = self.tracker  # share one Beat This! model
                self._gen = g
                self.gen_info = {**g.info, "lora_ckpt": g.lora_ckpt, "lora_error": g.lora_error}
            except Exception as e:  # noqa: BLE001 - recorded in every ACE row
                self.gen_error = f"ACE-Step load failed: {type(e).__name__}: {e}"[:300]
            self.load_wall_s = round(time.perf_counter() - t0, 2)
            print(f"[eval_audio] ACE-Step load {self.load_wall_s}s info={json.dumps(self.gen_info, default=str)}"
                  f" err={self.gen_error}", flush=True)
        return self._gen


def resolve_lora(arg: str) -> Optional[Path]:
    """``auto``: runs/ace_lora/best if it has lora.safetensors, else newest runs/ace_lora/ckpt_* with it;
    ``none``: None; else the given dir (None if it has no lora.safetensors)."""
    if arg in ("none", ""):
        return None
    if arg == "auto":
        root = PROJ / "runs" / "ace_lora"
        if (root / "best" / "lora.safetensors").exists():
            return root / "best"
        cks = sorted(p for p in root.glob("ckpt_*") if (p / "lora.safetensors").exists())
        return cks[-1] if cks else None
    p = Path(arg) if Path(arg).is_absolute() else PROJ / arg
    return p if (p / "lora.safetensors").exists() else None


# ---------------------------------------------------------------------------------------------
# Part A: rendered demos
# ---------------------------------------------------------------------------------------------
def demo_items(dirs: Sequence[str]) -> List[Dict[str, Any]]:
    """One item per EDL audio transition of every existing render dir."""
    items: List[Dict[str, Any]] = []
    for d in dirs:
        p = Path(d) if Path(d).is_absolute() else PROJ / d
        if not (p / "edl.json").exists() or not (p / "mix.wav").exists():
            print(f"[eval_audio] WARN demo dir missing or incomplete, skipped: {d}", flush=True)
            continue
        edl = json.loads((p / "edl.json").read_text())
        pdbg = json.loads((p / "plan_debug.json").read_text()) if (p / "plan_debug.json").exists() else {}
        used = (((pdbg.get("fallback_matrix") or {}).get("audio_bridges") or {}).get("used")) or "dsp"
        variant = VARIANT_OF_USED.get(str(used), str(used))
        rendered = {int(t["index"]): str(t.get("rendered_as", "")) for t in
                    ((pdbg.get("audio_render") or {}).get("transitions") or [])}
        bt = np.asarray(edl["beats"]["time_s"], np.float64)
        tracks = edl.get("tracks") or []
        for i, tr in enumerate(edl.get("audio_transitions") or []):
            idx = int(tr.get("index", i))
            j0, j1 = int(tr["start_beat"]), int(tr["end_beat"])
            grid = np.diff(bt[j0:min(j1 + 1, len(bt))])
            bpm_plan = float(60.0 / np.median(grid)) if grid.size else NAN
            ta, tb = tracks[tr["from_track"]], tracks[tr["to_track"]]
            items.append({"source": "demo", "item_id": f"{p.name}:t{idx}", "variant": variant, "dir": p,
                          "track_a": ta.get("name", ""), "track_b": tb.get("name", ""),
                          "s0": float(tr["start_s"]), "s1": float(tr["end_s"]), "bars": int(tr["length_bars"]),
                          "bpm_a": float(ta.get("bpm", NAN)), "bpm_b": float(tb.get("bpm", NAN)),
                          "bpm_plan": bpm_plan, "rendered_by": rendered.get(idx, ""),
                          "technique": tr.get("technique"), "impact_s": tr.get("impact_s")})
    return items


def run_demo_item(it: Dict[str, Any], models: Models) -> Dict[str, Any]:
    """Score one rendered transition on a crop of ``mix.wav`` (8 bars of context per side)."""
    import soundfile as sf
    row: Dict[str, Any] = {k: it[k] for k in ("source", "item_id", "variant", "track_a", "track_b", "s0", "s1", "bars",
                                              "bpm_a", "bpm_b", "rendered_by")}
    row.update(bpm_target_a=it["bpm_plan"], bpm_target_b=it["bpm_plan"], seconds=NAN,
               wav=os.path.relpath(it["dir"] / "mix.wav", PROJ))
    info = sf.info(str(it["dir"] / "mix.wav"))
    sr = int(info.samplerate)
    ctx = max(CTX_S, 8 * 240.0 / it["bpm_plan"]) if math.isfinite(it["bpm_plan"]) else 16.0
    c0 = max(0.0, it["s0"] - ctx)
    c1 = min(info.duration, it["s1"] + ctx)
    y, _ = sf.read(str(it["dir"] / "mix.wav"), start=int(c0 * sr), stop=int(c1 * sr), dtype="float32", always_2d=True)
    row.update(score(_stereo(y.T), sr, it["s0"] - int(c0 * sr) / sr, it["s1"] - int(c0 * sr) / sr,
                     it["bpm_plan"], it["bpm_plan"], models.tracker))
    row["ok"] = not row["nan"]
    return row


# ---------------------------------------------------------------------------------------------
# Part B: held-out pairs
# ---------------------------------------------------------------------------------------------
def heldout_tracks() -> List[str]:
    """Held-out A1 track ids (T06 selection), minus the demo masters, with audio + analysis present."""
    from omnimix.ace_lora import select_eval_windows
    masters = {p.stem for p in (PROJ / "data" / "demo" / "masters").glob("*") if p.is_file()}
    tr = sorted({w["source_track"] for w in select_eval_windows(10 ** 6)})
    return [t for t in tr if t not in masters and (PROJ / "data" / "raw" / "a1" / f"{t}.mp3").exists()
            and (PROJ / "data" / "analysis" / "a1" / f"{t}.npz").exists()]


def select_pairs(tracks: Sequence[str], n: int, seed: int) -> List[Tuple[str, str]]:
    """``n`` deterministic ordered pairs (A != B) drawn without replacement (numpy default_rng(seed))."""
    allp = [(a, b) for a in sorted(tracks) for b in sorted(tracks) if a != b]
    perm = np.random.default_rng(seed).permutation(len(allp))
    return [allp[i] for i in perm[:n]]


def _downbeat_after(ana: Optional[Dict[str, Any]], t: float, bars: int, bpm: float, sign: int) -> float:
    """Time (s) of the downbeat ``bars`` bars after (sign=+1) / before (sign=-1) the downbeat ``t``
    (analysis downbeats; nominal ``bars * 240 / bpm`` if unavailable)."""
    nominal = t + sign * bars * 240.0 / bpm
    if ana is None or "downbeats" not in ana:
        return nominal
    db = np.sort(np.asarray(ana["downbeats"], float))
    i = int(np.argmin(np.abs(db - t)))
    j = i + sign * bars
    return float(db[j]) if 0 <= j < len(db) else nominal


def prepare_pair(a: str, b: str, bars: int, ctx_bars: int = 8) -> Dict[str, Any]:
    """Seams, tempo/key path and audio for one pair (same as scripts/gen_audio_bridge.py defaults)."""
    sys.path.insert(0, str(PROJ / "scripts"))
    from gen_audio_bridge import nearest_downbeat, resolve_track  # noqa: E402 - reuse the T06 logic
    from omnimix.audio_bridge import bridge_duration_s
    from omnimix.data.audio_io import load_audio
    from omnimix.data.music_utils import ace_keyscale
    pa, ana_a = resolve_track(a)
    pb, ana_b = resolve_track(b)
    bpm_a = float(ana_a["bpm"]) if ana_a is not None else 120.0
    bpm_b = float(ana_b["bpm"]) if ana_b is not None else bpm_a
    key_a = ace_keyscale(int(ana_a["key_idx"])) if ana_a is not None else ""
    key_b = ace_keyscale(int(ana_b["key_idx"])) if ana_b is not None else ""
    ctx_a, ctx_b = ctx_bars * 240.0 / bpm_a, ctx_bars * 240.0 / bpm_b
    dur_a = float(ana_a["duration_s"]) if ana_a is not None else 0.0
    dur_b = float(ana_b["duration_s"]) if ana_b is not None else 0.0
    a_end = nearest_downbeat(ana_a, 0.6 * dur_a, ctx_a, dur_a)
    b_start = nearest_downbeat(ana_b, 30.0, 0.0, max(0.0, dur_b - ctx_b))
    tail_a = load_audio(pa, MIX_SR, mono=False, offset_s=max(0.0, a_end - ctx_a), duration_s=min(ctx_a, a_end))
    head_b = load_audio(pb, MIX_SR, mono=False, offset_s=b_start, duration_s=ctx_b)
    a_body_end = _downbeat_after(ana_a, a_end, bars, bpm_a, +1)
    b_body_start = max(0.0, _downbeat_after(ana_b, b_start, bars, bpm_b, -1))
    a_body = load_audio(pa, MIX_SR, mono=False, offset_s=a_end, duration_s=max(0.0, a_body_end - a_end))
    b_body = load_audio(pb, MIX_SR, mono=False, offset_s=b_body_start, duration_s=max(0.0, b_start - b_body_start))
    return {"pa": pa, "pb": pb, "bpm_a": bpm_a, "bpm_b": bpm_b, "key_a": key_a, "key_b": key_b,
            "a_end": a_end, "b_start": b_start, "tail_a": _stereo(tail_a), "head_b": _stereo(head_b),
            "a_body": _stereo(a_body), "b_body": _stereo(b_body), "bars": bars,
            "dur": bridge_duration_s(bars, bpm_a, bpm_b)}


def run_pair_variant(pr: Dict[str, Any], variant: str, models: Models, item_dir: Path, ace_seed: int,
                     steps: int) -> Dict[str, Any]:
    """Produce and score one variant of one pair; returns the metric part of the row."""
    import soundfile as sf
    sr = MIX_SR
    n_br = int(round(pr["dur"] * sr))
    s0 = pr["tail_a"].shape[1] / sr
    s1 = s0 + n_br / sr
    row: Dict[str, Any] = {"s0": s0, "s1": s1, "bpm_target_a": pr["bpm_a"], "bpm_target_b": pr["bpm_b"]}
    if variant == "dsp":
        if pr["a_body"].shape[1] == 0 or pr["b_body"].shape[1] == 0:
            return {**row, "ok": False, "nan": False, "error": "could not decode the deck bodies"}
        t0 = time.perf_counter()
        tr = dsp_transition(pr["a_body"], pr["b_body"], sr, n_br, pr["bars"], bass_swap=True)
        row["seconds"] = time.perf_counter() - t0
        y = np.concatenate([pr["tail_a"], tr, pr["head_b"]], axis=1)
        row["rendered_by"] = "dsp"
    else:
        gen = models.gen()
        if gen is None:
            return {**row, "ok": False, "nan": False, "error": models.gen_error}
        if variant == "ace_lora" and gen.lora_ckpt is None:
            err = "no LoRA checkpoint" if models.lora_dir is None else f"LoRA load failed: {gen.lora_error}"
            return {**row, "ok": False, "nan": False, "error": err}
        from omnimix.audio_bridge import BridgeRequest
        req = BridgeRequest(tail_a=pr["tail_a"], head_b=pr["head_b"], sr=sr, n_bars=pr["bars"], bpm_a=pr["bpm_a"],
                            bpm_b=pr["bpm_b"], key_a=pr["key_a"], key_b=pr["key_b"], seed=ace_seed, steps=steps)
        _, info = gen.generate(req, use_lora=(variant == "ace_lora"))
        row["seconds"] = info.get("seconds", NAN)
        y = info.get("full_context")
        if info.get("lora"):
            row["rendered_by"] = "ace_lora"
        else:
            row["rendered_by"] = "ace_base" + (" (lora fallback)" if info.get("fallback_to_base") else "")
        if y is None:
            return {**row, "ok": False, "nan": True, "error": "ACE-Step repaint returned no finite audio"}
        s0, s1 = float(info["s0"]), float(info["s1"])
        row.update(s0=s0, s1=s1)
    row.update(score(y, sr, s0, s1, pr["bpm_a"], pr["bpm_b"], models.tracker))
    row["ok"] = not row["nan"]
    item_dir.mkdir(parents=True, exist_ok=True)
    wav = item_dir / f"preview_{variant}.wav"
    sf.write(str(wav), np.clip(y, -1, 1).T, sr, subtype="PCM_16")
    row["wav"] = os.path.relpath(wav, PROJ)
    return row


# ---------------------------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------------------------
def _f(v: Any) -> float:
    """CSV cell -> float (NaN for blanks / text; bools -> 0/1)."""
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return float(v.strip().lower() == "true")
    try:
        return float(v)
    except (TypeError, ValueError):
        return NAN


def bootstrap_ci(x: Iterable[float], n_boot: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """Mean and percentile-bootstrap 95 % CI of the finite values of ``x``."""
    v = np.array([float(t) for t in x], np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, (n_boot, v.size))].mean(axis=1)
    return {"n": int(v.size), "mean": float(v.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}


def summarise(rows: List[Dict[str, str]], csv_path: Path, t06_csv: Path, demo_dirs: Sequence[str]) -> Dict[str, Any]:
    """Per (source, variant) means + bootstrap CIs, paired differences on heldout_pairs, T06 R3 block."""
    last: Dict[Tuple[str, str, str], Dict[str, str]] = {}
    for r in rows:  # keep the last row per key (--retry-failed appends a newer one)
        last[(r["source"], r["item_id"], r["variant"])] = r
    rows = list(last.values())
    out: Dict[str, Any] = {"csv": os.path.relpath(csv_path, PROJ) if csv_path.is_relative_to(PROJ) else str(csv_path),
                           "n_rows": len(rows), "groups": {}, "paired_heldout": {}}
    for src, var in sorted({(r["source"], r["variant"]) for r in rows}):
        rs = [r for r in rows if r["source"] == src and r["variant"] == var]
        ok = [r for r in rs if _truthy(r["ok"])]
        g: Dict[str, Any] = {"source_file": out["csv"], "n": len(rs), "n_ok": len(ok),
                             "errors": sorted({r["error"] for r in rs if r.get("error")})[:5]}
        if src == "demo":
            g["demo_dirs"] = sorted({r["item_id"].split(":")[0] for r in rs})
            g["rendered_by"] = {k: sum(r["rendered_by"] == k for r in rs) for k in sorted({r["rendered_by"] for r in rs})}
        for m in METRICS:
            g[m] = bootstrap_ci([_f(r[m]) for r in (rs if m == "nan" else ok)])
        out["groups"][f"{src}/{var}"] = g
    hp = {(r["item_id"], r["variant"]): r for r in rows if r["source"] == "heldout_pairs" and _truthy(r["ok"])}
    for a, b in (("ace_lora", "ace_base"), ("ace_lora", "dsp"), ("ace_base", "dsp")):
        items = sorted({i for i, v in hp if v == a} & {i for i, v in hp if v == b})
        blk: Dict[str, Any] = {"source_file": out["csv"], "n_items": len(items)}
        for m in METRICS:
            if m == "nan":
                continue
            blk[m] = bootstrap_ci([_f(hp[(i, a)][m]) - _f(hp[(i, b)][m]) for i in items])
        out["paired_heldout"][f"{a}-{b}"] = blk
    t06: Dict[str, Any] = {"source_file": os.path.relpath(t06_csv, PROJ) if t06_csv.is_relative_to(PROJ) else str(t06_csv),
                           "exists": t06_csv.exists()}
    if t06_csv.exists():
        trs = read_rows(t06_csv)
        for model in sorted({r.get("model", "") for r in trs}):
            rs = [r for r in trs if r.get("model") == model]
            t06[model] = {"n": len(rs), **{f"{k}_mean": (lambda v: float(np.mean(v)) if v else None)(
                [x for x in (_f(r.get(k)) for r in rs) if math.isfinite(x)])
                for k in ("mrstft", "bpm_drift", "seam_hit", "lufs_dip", "seconds")}}
    out["t06_r3"] = t06
    out["demo_dirs_requested"] = list(demo_dirs)
    return out


# ---------------------------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--bars", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="pair-selection seed")
    ap.add_argument("--ace-seed", type=int, default=1234, help="ACE-Step sampling seed (gen_audio_bridge default)")
    ap.add_argument("--steps", type=int, default=8, help="ACE-Step turbo steps")
    ap.add_argument("--variants", default="dsp,ace_base,ace_lora")
    ap.add_argument("--demo-dirs", default="renders/final/full,renders/final/no_lora,renders/final/dsp_audio")
    ap.add_argument("--out", default="results/eval_audio.csv")
    ap.add_argument("--summary", default="results/eval_audio_summary.json")
    ap.add_argument("--work", default="data/eval_audio")
    ap.add_argument("--t06-csv", default="results/ace_lora_eval.csv")
    ap.add_argument("--ace-lora", default="auto", help="auto | none | <checkpoint dir>")
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    ap.add_argument("--max-gpu-gib", type=float, default=12.0)
    ap.add_argument("--retry-failed", action="store_true", help="recompute rows with ok=False")
    args = ap.parse_args(argv)
    t_start = time.time()
    np.random.seed(args.seed)

    def P(s: str) -> Path:
        return Path(s) if Path(s).is_absolute() else PROJ / s
    out_csv, summ_path, work = P(args.out), P(args.summary), P(args.work)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = [v for v in variants if v not in VARIANTS]
    if bad:
        raise SystemExit(f"[eval_audio] unknown variants {bad}; choose from {VARIANTS}")
    demo_dirs = [d.strip() for d in args.demo_dirs.split(",") if d.strip()]
    lora_dir = resolve_lora(args.ace_lora) if "ace_lora" in variants else None
    if "ace_lora" in variants and lora_dir is None:
        print(f"[eval_audio] WARN no LoRA checkpoint for --ace-lora {args.ace_lora}; ace_lora rows -> ok=False",
              flush=True)
    existing = read_rows(out_csv)
    done = {(r["source"], r["item_id"], r["variant"]) for r in existing
            if not (args.retry_failed and not _truthy(r.get("ok")))}
    models = Models(lora_dir, args.max_gpu_gib)
    wr = RowWriter(out_csv)
    n_new = n_skip = 0
    stopped = False

    def past_deadline() -> bool:
        return args.deadline_epoch > 0 and time.time() > args.deadline_epoch

    def emit(row: Dict[str, Any]) -> None:
        nonlocal n_new
        row["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        wr.write(row)
        n_new += 1
        print(f"[eval_audio] {row['source']} {row['item_id']} {row['variant']} ok={row.get('ok')} "
              f"hit={row.get('downbeat_hit')} drift={_fmt(row.get('bpm_drift'))} dip={_fmt(row.get('lufs_dip'))} "
              f"low={_fmt(row.get('low_collision_db'))} sec={_fmt(row.get('seconds'))} err={row.get('error') or ''}",
              flush=True)

    try:
        # Part A
        for it in demo_items(demo_dirs):
            if (it["source"], it["item_id"], it["variant"]) in done:
                n_skip += 1
                continue
            if past_deadline():
                stopped = True
                break
            try:
                row = run_demo_item(it, models)
            except Exception as e:  # noqa: BLE001 - record and continue
                row = {k: it[k] for k in ("source", "item_id", "variant", "track_a", "track_b", "s0", "s1", "bars",
                                          "bpm_a", "bpm_b", "rendered_by")}
                row.update(ok=False, nan=False, error=f"{type(e).__name__}: {e}"[:300])
            emit(row)
        # Part B
        tracks = heldout_tracks() if args.n_pairs > 0 and not stopped else []
        pairs = select_pairs(tracks, args.n_pairs, args.seed) if tracks else []
        print(f"[eval_audio] held-out tracks={len(tracks)} pairs={len(pairs)} lora={lora_dir}", flush=True)
        for a, b in pairs:
            if stopped:
                break
            item_id = f"{a}__{b}"
            todo = [v for v in variants if ("heldout_pairs", item_id, v) not in done]
            n_skip += len(variants) - len(todo)
            if not todo:
                continue
            pr: Optional[Dict[str, Any]] = None
            prep_err = ""
            try:
                pr = prepare_pair(a, b, args.bars)
                if pr["tail_a"].shape[1] == 0 or pr["head_b"].shape[1] == 0:
                    prep_err, pr = "could not decode the tracks", None
            except Exception as e:  # noqa: BLE001
                prep_err = f"prepare: {type(e).__name__}: {e}"[:300]
            for v in todo:
                if past_deadline():
                    stopped = True
                    break
                base = {"source": "heldout_pairs", "item_id": item_id, "variant": v, "track_a": a, "track_b": b,
                        "bars": args.bars, "bpm_a": pr["bpm_a"] if pr else NAN, "bpm_b": pr["bpm_b"] if pr else NAN}
                if pr is None:
                    emit({**base, "ok": False, "nan": False, "error": prep_err})
                    continue
                try:
                    res = run_pair_variant(pr, v, models, work / item_id, args.ace_seed, args.steps)
                except Exception as e:  # noqa: BLE001
                    res = {"ok": False, "nan": False, "error": f"{type(e).__name__}: {e}"[:300]}
                emit({**base, **res})
    finally:
        wr.close()
    if stopped:
        print("[eval_audio] deadline reached: no new rows started", flush=True)
    summ = summarise(read_rows(out_csv), out_csv, P(args.t06_csv), demo_dirs)
    summ["run"] = {"args": vars(args), "lora_dir": str(lora_dir) if lora_dir else None, "new_rows": n_new,
                   "skipped_rows": n_skip, "stopped_by_deadline": stopped, "wall_s": round(time.time() - t_start, 2),
                   "ace_load_wall_s": models.load_wall_s, "ace_info": models.gen_info, "ace_error": models.gen_error,
                   "script": "scripts/eval_audio.py", "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    prev_runs: List[Dict[str, Any]] = []
    if summ_path.exists():  # keep the history of earlier (resumed) runs, e.g. their ACE load times
        try:
            prev = json.loads(summ_path.read_text())
            prev_runs = list(prev.get("runs") or ([prev["run"]] if prev.get("run") else []))
        except (OSError, ValueError):
            prev_runs = []
    summ["runs"] = prev_runs + [summ["run"]]
    summ_path.parent.mkdir(parents=True, exist_ok=True)
    summ_path.write_text(json.dumps(summ, indent=1, default=str))
    print(f"[eval_audio] new={n_new} skipped={n_skip} rows={summ['n_rows']} wall={summ['run']['wall_s']}s "
          f"summary={summ_path}", flush=True)
    return 0


def _fmt(v: Any) -> str:
    try:
        return f"{float(v):.3g}"
    except (TypeError, ValueError):
        return str(v)


if __name__ == "__main__":
    sys.exit(main())
