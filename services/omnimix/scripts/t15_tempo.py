"""T15: fitted tempo (omnimix.tempo) vs the 20 ms-quantised median-interval tempo; bpm_fit index columns; deck-A vs
deck-B beat-phase drift of every DJ blend of the full-variant demo EDL, legacy vs fitted beatmatching.

Drift: deck A (native) and deck B (window from ``pipeline.mix.transition_windows``, stretched with the mix stage's
phase vocoder ``pipeline.mix._stretch``) are rendered over each overlap (mono, 22.05 kHz); onset envelopes
(librosa, hop 64 = 2.9 ms) are cross-correlated in the first and the last bar (4 output beats) of the overlap over
lags of +-0.2 beat (parabolic peak interpolation). lag > 0: deck B late. drift = lag(last bar) - lag(first bar).

Usage: python scripts/t15_tempo.py [--edl renders/preview_full_t14/edl.json] [--write-index]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np

from omnimix.tempo import fit_beat_grid, on_grid_share

PROJ = Path(__file__).resolve().parents[1]
SR_M = 22050
HOP = 64


def _env(y: np.ndarray) -> np.ndarray:
    import librosa
    return librosa.onset.onset_strength(y=np.ascontiguousarray(y, np.float32), sr=SR_M, hop_length=HOP,
                                        n_fft=1024).astype(np.float64)


def _lag(ea: np.ndarray, eb: np.ndarray, f0: int, f1: int, max_lag: int) -> tuple:
    """Lag (frames, fractional) maximising the normalised correlation of ea[f0:f1] and eb[f0+lag:f1+lag]."""
    a = ea[f0:f1] - ea[f0:f1].mean()
    best, cs = None, []
    for L in range(-max_lag, max_lag + 1):
        lo, hi = f0 + L, f1 + L
        if lo < 0 or hi > len(eb):
            cs.append(-np.inf)
            continue
        b = eb[lo:hi] - eb[lo:hi].mean()
        cs.append(float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)))
    cs = np.asarray(cs)
    i = int(np.argmax(cs))
    frac = 0.0
    if 0 < i < len(cs) - 1 and np.isfinite(cs[i - 1]) and np.isfinite(cs[i + 1]):
        den = cs[i - 1] - 2 * cs[i] + cs[i + 1]
        frac = 0.5 * (cs[i - 1] - cs[i + 1]) / den if den < 0 else 0.0
    return i - max_lag + frac, float(cs[i])


def _theil_sen(x: np.ndarray, y: np.ndarray) -> float:
    """Median pairwise slope."""
    sl = [(y[j] - y[i]) / (x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x)) if x[j] != x[i]]
    return float(np.median(sl)) if sl else 0.0


def drift_table(edl_path: Path, pad: Optional[int] = None, strategy: Optional[str] = None) -> list:
    from omnimix.data.audio_io import load_audio
    from omnimix.pipeline.mix import _stretch, transition_windows
    edl = json.loads(edl_path.read_text())
    tracks = edl["tracks"]
    beats = [np.load(PROJ / t["analysis"] if not Path(t["analysis"]).is_absolute() else t["analysis"])["beats"]
             .astype(np.float64) for t in tracks]
    audio = [load_audio(str(PROJ / t["audio"]) if not Path(t["audio"]).is_absolute() else t["audio"], sr=SR_M,
                        mono=True) for t in tracks]
    bt = np.asarray(edl["beats"]["time_s"], np.float64)

    def excerpt(k: int, s0: float, s1: float) -> np.ndarray:
        a = audio[k]
        i0, i1 = int(round(s0 * SR_M)), int(round(s1 * SR_M))
        seg = a[max(0, i0):max(0, i1)]
        seg = np.pad(seg, (max(0, -i0), 0))
        return np.pad(seg, (0, max(0, (i1 - i0) - len(seg))))

    rows = []
    wins = {m: transition_windows(edl, beats, mode=m, pad=pad, strategy=strategy)[0] for m in ("legacy", "fit")}
    for k, tr in enumerate(edl["audio_transitions"]):
        j0, j1 = int(tr["start_beat"]), int(tr["end_beat"])
        t_end = float(bt[j1]) if j1 < len(bt) else float(edl["duration_s"])
        dur = t_end - float(bt[j0])
        n_out = int(round(dur * SR_M))
        b0, b1 = 0.0, float(bt[j0 + 4] - bt[j0])                     # first bar (output s from overlap start)
        l0, l1 = float(bt[j1 - 4] - bt[j0]), dur                     # last bar
        beat = dur / int(tr["n_beats"])
        max_lag = int(round(0.2 * beat * SR_M / HOP))
        row = {"index": tr["index"], "technique": tr["technique"], "n_beats": int(tr["n_beats"]),
               "tracks": [tracks[tr["from_track"]]["name"], tracks[tr["to_track"]]["name"]],
               "overlap_s": round(dur, 3)}
        for mode in ("legacy", "fit"):
            w = wins[mode][k]
            # one beat of context before/after both decks (same linear time map) keeps the STFT / phase-vocoder
            # edge effects out of the first and last bar; frames are then counted from the overlap start
            rate = (w["sb1"] - w["sb0"]) / dur
            ya = excerpt(tr["from_track"], w["sa0"] - beat, w["sa0"] + dur + beat)
            yb = _stretch(excerpt(tr["to_track"], w["sb0"] - beat * rate, w["sb1"] + beat * rate)[None],
                          len(ya))[0]
            ea, eb = _env(ya), _env(yb)
            fps = SR_M / HOP
            m0 = int(round(beat * fps))
            lf, cf = _lag(ea, eb, m0 + int(b0 * fps), m0 + int(b1 * fps), max_lag)
            ll, cl = _lag(ea, eb, m0 + int(l0 * fps), m0 + int(l1 * fps), max_lag)
            bars = []
            for q in range(int(tr["n_beats"]) // 4):
                q0, q1 = float(bt[j0 + 4 * q] - bt[j0]), (float(bt[j0 + 4 * q + 4] - bt[j0]) if j0 + 4 * q + 4 < len(bt)
                                                         else dur)
                bars.append(_lag(ea, eb, m0 + int(q0 * fps), m0 + int(q1 * fps), max_lag)[0] * 1e3 / fps)
            slope = _theil_sen(np.arange(len(bars)), np.asarray(bars))
            row[mode] = {"lag_first_ms": round(1e3 * lf / fps, 2), "lag_last_ms": round(1e3 * ll / fps, 2),
                         "drift_ms": round(1e3 * (ll - lf) / fps, 2), "abs_drift_ms": round(1e3 * abs(ll - lf) / fps, 2),
                         "xcorr_first": round(cf, 3), "xcorr_last": round(cl, 3),
                         "stretch_b": round((w["sb1"] - w["sb0"]) / dur, 5), "bpm_a_fit": round(w["ga"].bpm, 3),
                         "bpm_b_fit": round(w["gb"].bpm, 3), "window_mode": w["mode"],
                         "src_offset_b_ms": round(1e3 * w["offset_b_s"], 2),
                         "lag_per_bar_ms": [round(v, 2) for v in bars],
                         "abs_drift_ms_theilsen_all_bars": round(abs(slope) * (len(bars) - 1), 2)}
        row["no_worse"] = bool(row["fit"]["abs_drift_ms"] <= row["legacy"]["abs_drift_ms"])
        rows.append(row)
    return rows


def tempo_rows(npzs: list) -> list:
    out = []
    for p in npzs:
        with np.load(p) as z:
            b, old = z["beats"].astype(np.float64), float(z["bpm"])
        g = fit_beat_grid(b)
        out.append({"item": Path(p).stem, "bpm_old": round(old, 3), "bpm_fit": round(g.bpm, 3),
                    "delta_bpm": round(g.bpm - old, 3), "residual_rms_ms": round(1e3 * g.residual_rms_s, 2),
                    "n_beats": int(len(b)), "n_inliers": g.n_beats})
    return out


def write_index(set_name: str) -> dict:
    """Insert/refresh a ``bpm_fit`` column right after ``bpm`` (backup of the old index in trash/)."""
    import pandas as pd
    p = PROJ / "data" / "analysis" / set_name / "index.parquet"
    df = pd.read_parquet(p)
    bk = PROJ / "trash" / "T15_index_backup" / f"{set_name}_index.parquet"
    bk.parent.mkdir(parents=True, exist_ok=True)
    if not bk.exists():
        shutil.copy2(p, bk)
    fits = []
    for rel, old in zip(df["npz"], df["bpm"]):
        q = PROJ / rel if not Path(rel).is_absolute() else Path(rel)
        try:
            with np.load(q) as z:
                g = fit_beat_grid(z["beats"])
            fits.append(g.bpm if g.period_s > 0 else float(old))
        except Exception:  # noqa: BLE001
            fits.append(float("nan"))
    if "bpm_fit" in df.columns:
        df = df.drop(columns="bpm_fit")
    df.insert(int(df.columns.get_loc("bpm")) + 1, "bpm_fit", np.asarray(fits, np.float64))
    tmp = p.with_name(f"index.tmp{os.getpid()}.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, p)
    return {"set": set_name, "n": int(len(df)), "n_nan": int(np.isnan(df["bpm_fit"]).sum()),
            "distinct_bpm": int(df["bpm"].round(2).nunique()), "distinct_bpm_fit": int(df["bpm_fit"].round(2).nunique()),
            "share_on_20ms_grid_bpm": round(on_grid_share(df["bpm"].to_numpy()), 4),
            "share_on_20ms_grid_bpm_fit": round(on_grid_share(df["bpm_fit"].to_numpy()), 4),
            "median_abs_delta_bpm": round(float(np.nanmedian(np.abs(df["bpm_fit"] - df["bpm"]))), 3),
            "p95_abs_delta_bpm": round(float(np.nanpercentile(np.abs(df["bpm_fit"] - df["bpm"]), 95)), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--edl", default="renders/preview_full_t14/edl.json")
    ap.add_argument("--write-index", action="store_true")
    ap.add_argument("--out", default="results/T15_tempo.json")
    ap.add_argument("--variants", action="store_true",
                    help="only compare grid strategies / pads -> results/T15_tempo_variants.json")
    a = ap.parse_args()
    if a.variants:
        var = []
        for strat, pad in (("segment", 0), ("segment", 4), ("segment", 8), ("segment", 16), ("track", 16),
                           ("hybrid", 16)):
            rows = drift_table(PROJ / a.edl, pad=pad, strategy=strat)
            var.append({"strategy": strat, "pad": pad,
                        "abs_drift_ms_legacy": [r["legacy"]["abs_drift_ms"] for r in rows],
                        "abs_drift_ms_fit": [r["fit"]["abs_drift_ms"] for r in rows],
                        "abs_drift_ms_theilsen_fit": [r["fit"]["abs_drift_ms_theilsen_all_bars"] for r in rows],
                        "window_mode": [r["fit"]["window_mode"] for r in rows],
                        "bpm_a_b": [[r["fit"]["bpm_a_fit"], r["fit"]["bpm_b_fit"]] for r in rows]})
        (PROJ / "results/T15_tempo_variants.json").write_text(json.dumps(
            {"note": "hybrid = default; chosen after these comparisons on the same 3 blends (selection bias)",
             "edl": a.edl, "variants": var}, indent=1))
        print(json.dumps(var))
        return
    t0 = time.time()
    import pandas as pd
    a1 = pd.read_parquet(PROJ / "data/analysis/a1/index.parquet")
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(a1), size=min(30, len(a1)), replace=False).tolist())
    a1_rows = tempo_rows([PROJ / a1["npz"].iloc[i] for i in pick])
    edl = json.loads((PROJ / a.edl).read_text())
    demo_rows = tempo_rows([PROJ / t["analysis"] for t in edl["tracks"]])
    a1_all = tempo_rows([PROJ / r for r in a1["npz"]])
    idx = [write_index(s) for s in ("a1", "e", "r")] if a.write_index else []
    drift = drift_table(PROJ / a.edl)
    fit = np.array([r["bpm_fit"] for r in a1_all])
    res = {
        "task": "T15", "edl": a.edl,
        "method": {"fit": "omnimix.tempo.fit_beat_grid (re-index vs median interval, Huber IRLS, 2 re-index passes)",
                   "grid_test": "60/bpm within 0.1 ms of a multiple of 20 ms (chance ~1 %)",
                   "drift": "onset-envelope xcorr (hop 64 @ 22.05 kHz), first vs last bar of each overlap, +-0.2 beat"},
        "demo_masters": demo_rows,
        "a1_sample30": a1_rows,
        "a1_all": {"n": len(a1_all),
                   "share_on_20ms_grid_old": round(on_grid_share([r["bpm_old"] for r in a1_all]), 4),
                   "share_on_20ms_grid_fit": round(on_grid_share(fit), 4),
                   "share_fit_at_120_or_125": round(float(np.mean(np.isin(np.round(fit, 2), [120.0, 125.0]))), 4),
                   "share_on_20ms_grid_fit_excl_integer_bpm": round(on_grid_share(
                       fit[~np.isclose(fit, np.round(fit), atol=1e-3)]), 4),
                   "distinct_old": len({r["bpm_old"] for r in a1_all}),
                   "distinct_fit_0.01": len({round(r["bpm_fit"], 2) for r in a1_all}),
                   "median_residual_rms_ms": round(float(np.median([r["residual_rms_ms"] for r in a1_all])), 2),
                   "median_abs_delta_bpm": round(float(np.median([abs(r["delta_bpm"]) for r in a1_all])), 3)},
        "sample30_summary": {"share_on_20ms_grid_old": round(on_grid_share([r["bpm_old"] for r in a1_rows]), 4),
                             "share_on_20ms_grid_fit": round(on_grid_share([r["bpm_fit"] for r in a1_rows]), 4),
                             "median_residual_rms_ms": round(float(np.median([r["residual_rms_ms"] for r in a1_rows])), 2),
                             "median_abs_delta_bpm": round(float(np.median([abs(r["delta_bpm"]) for r in a1_rows])), 3)},
        "index_columns": idx,
        "blends": drift,
        "drift_summary": {"n_blends": len(drift),
                          "abs_drift_ms_legacy": [r["legacy"]["abs_drift_ms"] for r in drift],
                          "abs_drift_ms_fit": [r["fit"]["abs_drift_ms"] for r in drift],
                          "abs_drift_ms_theilsen_legacy": [r["legacy"]["abs_drift_ms_theilsen_all_bars"] for r in drift],
                          "abs_drift_ms_theilsen_fit": [r["fit"]["abs_drift_ms_theilsen_all_bars"] for r in drift],
                          "all_no_worse": bool(all(r["no_worse"] for r in drift))},
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJ, capture_output=True, text=True).stdout.strip(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "wall_s": round(time.time() - t0, 1)}
    out = PROJ / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("a1_all", "sample30_summary", "drift_summary")}, indent=None))
    print(json.dumps(demo_rows))
    print(json.dumps(idx))


if __name__ == "__main__":
    main()
