#!/usr/bin/env python
"""T04 music analysis CLI -> data/analysis/<set>/<item_id>.npz + index.parquet.

Contract: docs/T04_DATA_FORMATS.md section 1; rules: src/omnimix/data/music_analysis.py.

Usage (from the repo root, after ``source env/activate.sh``)::

    python scripts/analyze_music.py --sets e,a1,r [--limit N] [--max-minutes M] [--no-frames]
        [--no-mert] [--workers 12] [--log logs/T04_analysis.log] [--gpu-mem-gib 4.5]

Sets: ``e`` = data/raw/v1/*.mp4 (edit soundtracks), ``a1`` = data/raw/a1/*.mp3,
``r`` = data/raw/r/*.{m4a,mp3} (processed shortest first; never stores ``mert_frames``).
Incremental + idempotent: items with an existing npz are skipped; items that decode to
< 30 s are listed in ``data/analysis/<set>/failed.json`` and skipped unless
``--retry-failed``. ``--max-minutes`` stops submitting new items after M minutes; the
index is always rebuilt from the npz files at the end.

Index column ``key_confident`` = key_conf >= 0.6 and key_margin >= 0.02 (thresholds
``KEY_CONF_MIN``/``KEY_MARGIN_MIN`` in music_analysis). Extra columns (beyond the contract):
``frac_4beat_bars_raw``, ``downbeat_phase_agreement`` (see the 4/4 regularisation in
music_analysis) and ``beats_ok`` = n_beats >= 16 (items with fewer beats are still written,
with empty structure arrays). ``--redo-structure`` recomputes only the downbeat grid and the
structure of existing npz files that lack ``downbeats_raw`` (all with ``--force-structure``)
from the stored Beat This! beats/downbeats and per-beat features (no GPU work).

Pipeline: a spawn ProcessPool (``--workers``, CPU: decode, STFT/onset/chroma/LUFS,
Beat This! log-mel) feeds the main process, which runs Beat This! final0 (fp16 autocast)
and MERT-v2-FullSong (fp16, SDPA) on the GPU, pools per beat and writes the npz.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from omnimix.tempo import track_bpm  # T15: fitted (not 20 ms-quantised) tempo

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from omnimix.data import music_analysis as ma  # noqa: E402
from omnimix.data.audio_io import probe_duration  # noqa: E402
from omnimix.data.music_utils import camelot_str, key_name  # noqa: E402

BEAT_CKPT = REPO / "models/teamup-tech__Beat-This-weights/final0.ckpt"
MERT_DIR = REPO / "models/m-a-p__MERT-v2-FullSong"
OUT_ROOT = REPO / "data/analysis"
SET_SRC = {"e": ("data/raw/v1", ("*.mp4",)), "a1": ("data/raw/a1", ("*.mp3",)),
           "r": ("data/raw/r", ("*.m4a", "*.mp3"))}
SET_MANIFEST = {"e": "v1e_edits.csv", "a1": "a1_music.csv", "r": "r_mixes.csv"}
FRAMES_SETS = {"e", "a1"}
log = logging.getLogger("analyze_music")


def _worker_init() -> None:
    import torch
    torch.set_num_threads(1)


def _cpu_job(path: str, need_mert: bool):
    """Worker entry: returns ('ok', feats) or ('skip'|'error', reason)."""
    try:
        return "ok", ma.cpu_features(path, need_mert_audio=need_mert)
    except ma.SkipItem as e:
        return "skip", str(e)
    except Exception as e:  # noqa: BLE001
        return "error", f"{type(e).__name__}: {e}"


def _restructure_job(path: str):
    """Worker entry for --redo-structure: recompute downbeat-dependent keys of one npz."""
    try:
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        d = ma.restructure(d)
        errs = ma.check_npz(d)
        if errs:
            return "error", "; ".join(errs)
        ma.write_npz(Path(path), d)
        return "ok", (float(d["frac_4beat_bars"]), float(d["frac_4beat_bars_raw"]),
                      float(d["downbeat_phase_agreement"]))
    except Exception as e:  # noqa: BLE001
        return "error", f"{type(e).__name__}: {e}"


def discover(set_name: str) -> List[Path]:
    """Source files of a set (top level only, no .part/.txt), r sorted by duration."""
    d, pats = SET_SRC[set_name]
    files = sorted({p for pat in pats for p in (REPO / d).glob(pat) if p.is_file()})
    if set_name == "r":
        with cf.ThreadPoolExecutor(16) as ex:
            durs = list(ex.map(probe_duration, files))
        files = [f for _, f in sorted(zip([d if np.isfinite(d) else 1e9 for d in durs], files),
                                      key=lambda x: (x[0], x[1].name))]
    return files


def load_tiers(set_name: str) -> Dict[str, str]:
    p = REPO / "data/manifests" / SET_MANIFEST[set_name]
    if not p.exists():
        return {}
    with open(p, newline="", encoding="utf-8") as f:
        return {r["id"]: r.get("tier", "") for r in csv.DictReader(f)}


def build_index(set_name: str) -> "object":
    """Rebuild data/analysis/<set>/index.parquet from the npz files; returns the DataFrame."""
    import pandas as pd

    out_dir = OUT_ROOT / set_name
    tiers = load_tiers(set_name)
    rows = []
    for p in sorted(out_dir.glob("*.npz")):
        try:
            with np.load(p, allow_pickle=False) as z:
                ki = int(z["key_idx"])
                kc, km = float(z["key_conf"]), float(z["key_margin"])
                nb = int(len(z["beats"]))
                rows.append({
                    "item_id": p.stem, "set": set_name, "src_path": str(z["src_path"]),
                    "npz": str(p.relative_to(REPO)), "duration_s": float(z["duration_s"]), "n_beats": nb,
                    "bpm": float(z["bpm"]), "bpm_fit": float(track_bpm(z["beats"], float(z["bpm"]))), "key_idx": ki, "key_name": ma_key_name(ki), "camelot": camelot_str(ki),
                    "key_conf": kc, "key_margin": km, "key_confident": ma.key_confident(kc, km, ki),
                    "lufs": float(z["lufs"]), "frac_4beat_bars": float(z["frac_4beat_bars"]),
                    "frac_4beat_bars_raw": float(z["frac_4beat_bars_raw"]) if "frac_4beat_bars_raw" in z.files
                    else float("nan"),
                    "downbeat_phase_agreement": float(z["downbeat_phase_agreement"])
                    if "downbeat_phase_agreement" in z.files else float("nan"),
                    "n_drops": int(len(z["drop_beats"])), "n_cues": int(len(z["cue_beats"])),
                    "has_mert": "mert" in z.files, "has_frames": "mert_frames" in z.files,
                    "tier": tiers.get(p.stem, ""),
                    "analysed_at": datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds"),
                    "beats_ok": nb >= ma.MIN_BEATS,
                })
        except Exception as e:  # noqa: BLE001
            log.warning("index: cannot read %s: %s", p, e)
    df = pd.DataFrame(rows)
    if len(df):
        tmp = out_dir / "index.parquet.tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, out_dir / "index.parquet")
    return df


def ma_key_name(ki: int) -> str:
    try:
        return key_name(ki)
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="e,a1,r")
    ap.add_argument("--limit", type=int, default=0, help="max items analysed per set this run (0 = all)")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="wall-clock guard (0 = none)")
    ap.add_argument("--no-frames", action="store_true", help="never store mert_frames")
    ap.add_argument("--no-mert", action="store_true", help="skip MERT entirely")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--log", default="logs/T04_analysis.log")
    ap.add_argument("--gpu-mem-gib", type=float, default=4.5, help="per-process GPU memory cap (GiB of 32)")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--redo-structure", action="store_true",
                    help="recompute the downbeat grid/structure of existing npz files lacking downbeats_raw "
                         "(from stored beats + per-beat features; beat_this output and MERT unchanged)")
    ap.add_argument("--force-structure", action="store_true", help="with --redo-structure: redo all npz files")
    args = ap.parse_args(argv)

    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stderr), logging.FileHandler(REPO / args.log)):
        h.setFormatter(fmt)
        log.addHandler(h)
    t_start = time.time()
    deadline = t_start + args.max_minutes * 60 if args.max_minutes > 0 else float("inf")
    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    for s in sets:
        if s not in SET_SRC:
            ap.error(f"unknown set {s}")
    workers = max(1, min(args.workers, 24))
    pool = cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_worker_init)

    import torch
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gib / 32.0), 0)
    beat = ma.BeatTracker(str(BEAT_CKPT), device="cuda", float16=True)
    mert = None if args.no_mert else ma.MertEncoder(str(MERT_DIR), device="cuda")
    log.info("models loaded in %.1f s; gpu alloc %.2f GiB", time.time() - t_start,
             torch.cuda.memory_allocated() / 2**30)

    summary = {}
    stopped = False
    for s in sets:
        t_set = time.time()
        out_dir = OUT_ROOT / s
        out_dir.mkdir(parents=True, exist_ok=True)
        failed_p = out_dir / "failed.json"
        failed = json.loads(failed_p.read_text()) if failed_p.exists() else {}
        files = discover(s)
        todo = [f for f in files if not (out_dir / f"{f.stem}.npz").exists()
                and (args.retry_failed or f.stem not in failed)]
        if args.limit:
            todo = todo[: args.limit]
        if args.redo_structure:
            t_rs = time.time()
            redo = []
            for p in sorted(out_dir.glob("*.npz")):
                if args.force_structure:
                    redo.append(p)
                    continue
                with np.load(p, allow_pickle=False) as z:
                    if "downbeats_raw" not in z.files:
                        redo.append(p)
            n_rs = 0
            for p, (status, res) in zip(redo, pool.map(_restructure_job, [str(p) for p in redo], chunksize=2)):
                if status == "ok":
                    n_rs += 1
                else:
                    log.warning("redo-structure %s: %s", p.name, res)
            log.info("set %s: redo-structure %d/%d npz in %.1f s: %s", s, n_rs, len(redo), time.time() - t_rs,
                     " ".join(p.stem for p in redo))
        log.info("set %s: %d files, %d to do", s, len(files), len(todo))
        keep_frames = (s in FRAMES_SETS) and not args.no_frames
        n_ok, audio_s, n_fail = 0, 0.0, 0
        inflight: Dict[cf.Future, Path] = {}
        it = iter(todo)
        max_inflight = workers + 2

        def submit_more() -> None:
            nonlocal stopped
            while len(inflight) < max_inflight:
                if time.time() > deadline:
                    stopped = True
                    return
                f = next(it, None)
                if f is None:
                    return
                inflight[pool.submit(_cpu_job, str(f), mert is not None)] = f

        submit_more()
        while inflight:
            done, _ = cf.wait(list(inflight), return_when=cf.FIRST_COMPLETED)
            for fut in done:
                f = inflight.pop(fut)
                rel = str(f.relative_to(REPO))
                try:
                    status, res = fut.result()
                except Exception as e:  # noqa: BLE001  (e.g. worker crash)
                    status, res = "error", f"{type(e).__name__}: {e}"
                if status != "ok":
                    n_fail += 1
                    log.warning("%s %s: %s", status, rel, res)
                    if status == "skip":
                        failed[f.stem] = res
                        failed_p.write_text(json.dumps(failed, indent=1))
                    continue
                try:
                    t0 = time.time()
                    b, d = beat(res.pop("spect"))
                    t1 = time.time()
                    frames = mert(res.pop("y24")) if mert is not None else None
                    t2 = time.time()
                    npz = ma.assemble(rel, res, b, d, frames, keep_frames=keep_frames)
                    errs = ma.check_npz(npz)
                    if errs:
                        raise ValueError("; ".join(errs))
                    ma.write_npz(out_dir / f"{f.stem}.npz", npz)
                    n_ok += 1
                    audio_s += res["duration_s"]
                    log.info("ok %s dur=%.0fs nb=%d bpm=%.1f key=%s(%.2f,%.3f) drops=%d beat=%.2fs mert=%.2fs",
                             f.stem, res["duration_s"], len(b), float(npz["bpm"]), ma_key_name(int(npz["key_idx"])),
                             float(npz["key_conf"]), float(npz["key_margin"]), len(npz["drop_beats"]),
                             t1 - t0, t2 - t1)
                except Exception as e:  # noqa: BLE001
                    n_fail += 1
                    log.exception("error %s: %s", rel, e)
                    torch.cuda.empty_cache()
            submit_more()
        df = build_index(s)
        wall = time.time() - t_set
        st = {"n_items": int(len(df)), "n_analysed_run": n_ok, "n_failed_run": n_fail, "wall_s": round(wall, 1),
              "items_per_min": round(n_ok / max(wall, 1e-9) * 60, 2),
              "audio_h_per_min": round(audio_s / 3600 / max(wall, 1e-9) * 60, 3)}
        if len(df):
            bpm = df["bpm"].to_numpy()
            st.update({"median_bpm": round(float(np.median(bpm)), 2),
                       "share_bpm_60_200": round(float(np.mean((bpm >= 60) & (bpm <= 200))), 3),
                       "mean_frac_4beat_bars": round(float(df["frac_4beat_bars"].mean()), 3),
                       "median_frac_4beat_bars": round(float(df["frac_4beat_bars"].median()), 3),
                       "mean_frac_4beat_bars_raw": round(float(df["frac_4beat_bars_raw"].mean()), 3),
                       "mean_downbeat_phase_agreement": round(float(df["downbeat_phase_agreement"].mean()), 3),
                       "share_frac4_ge_0.9": round(float((df["frac_4beat_bars"] >= 0.9).mean()), 3),
                       "share_key_confident": round(float(df["key_confident"].mean()), 3),
                       "share_beats_ok": round(float(df["beats_ok"].mean()), 3),
                       "total_audio_h": round(float(df["duration_s"].sum()) / 3600, 2)})
        summary[s] = st
        log.info("summary %s: %s", s, json.dumps(st))
        if stopped:
            log.info("max-minutes reached; not starting further sets")
            for s2 in sets[sets.index(s) + 1:]:
                build_index(s2) if (OUT_ROOT / s2).exists() else None
            break
    pool.shutdown(wait=True, cancel_futures=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    log.info("gpu peak allocated %.2f GiB, reserved peak %.2f GiB, mert fp32 fallbacks %d, total wall %.1f s",
             peak, torch.cuda.max_memory_reserved() / 2**30, mert.n_fp32_fallbacks if mert else 0,
             time.time() - t_start)
    print(json.dumps({"summary": summary, "gpu_peak_alloc_gib": round(peak, 2),
                      "mert_fp32_fallbacks": mert.n_fp32_fallbacks if mert else 0}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
