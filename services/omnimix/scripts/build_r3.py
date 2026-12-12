#!/usr/bin/env python
"""Build R3 self-supervised audio bridges for the ACE-Step-1.5 LoRA (docs/DATA_RECIPES.md R3).

Variant 1 (``ramp``), from one A1 track: X | M | Y = bars [i, i+8) | [i+8, i+16) | [i+16, i+24), i on the
8-bar phrase grid. Y gets a random tempo factor F in [0.94, 1.06] and key shift S in {-2..2} semitones;
the target M is rendered with a cosine ramp from (1, 0) to (F, S) (``dsp.render_ramp``: one pass over
X|M|Y, so the joins are seamless). The repaint region is M on the output timeline.
Variant 2 (``r1_middle``): rendered R1 transitions (vocals muted) with the middle 2/4/8 bars masked,
centred on the transition's impact bar.

Instrumental only: each track is separated once with HTDemucs; if the vocals stem holds > 2 % of
the energy the window is built from drums + bass + other (flag ``vocals_removed``).
No clipping: windows whose peak exceeds 0.99 are scaled to 0.99 (``gain`` logged).

Outputs (data/r3/): audio/<wid>.flac (stereo 44.1 kHz, 16-bit; ACE-Step resamples to 48 kHz),
windows.parquet (all metadata), train.json / val.json ({"samples": [...]} in the ACE-Step-1.5
training_v2 dataset-JSON format: audio_path, caption, lyrics, bpm, keyscale, timesignature, duration,
genre, is_instrumental, custom_tag + OmniMix fields repaint_start_s / repaint_end_s / ...).

Usage: python scripts/build_r3.py [--max-tracks N] [--per-track 8] [--variants 2] [--max-minutes 30] [--seed 7]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from omnimix.data import dsp  # noqa: E402
from omnimix.data.audio_io import load_audio  # noqa: E402
from omnimix.data.music_utils import ace_keyscale, manifest_info, transpose_key  # noqa: E402

SR = 44100
OUT = ROOT / "data" / "r3"
AN = ROOT / "data" / "analysis" / "a1"
VOCAL_MAX = 0.02
PEAK_MAX = 0.99


def genres() -> dict:
    f = ROOT / "data" / "manifests" / "a1_music.csv"
    with open(f, newline="") as fh:
        return {r["id"]: (r.get("genres") or "electronic").replace("|", ", ") for r in csv.DictReader(fh)}


def seed_of(*p) -> int:
    return int(hashlib.md5("|".join(map(str, p)).encode()).hexdigest()[:8], 16)


def caption(gen: str, bpm0: float, bpm1: float, k0: int, k1: int) -> str:
    return (f"instrumental electronic dance music, {gen}, DJ transition bridge, tempo ramp "
            f"{bpm0:.0f} to {bpm1:.0f} BPM, {ace_keyscale(k0) or 'unknown key'} to {ace_keyscale(k1) or 'unknown key'}")


def write(path: Path, y: np.ndarray) -> tuple[float, int]:
    """Write stereo FLAC with peak control; returns (gain, n_clipped_samples)."""
    peak = float(np.abs(y).max())
    g = min(1.0, PEAK_MAX / max(peak, 1e-9))
    y = y * g
    sf.write(path, y.T, SR, subtype="PCM_16")
    return g, int((np.abs(y) >= 1.0).sum())


def ramp_windows(max_tracks: int, per_track: int, seed: int, deadline: float, rows: list, done: set,
                 variants: int = 1) -> None:
    from omnimix.data.stems import StemSeparator, vocal_share
    idx = pd.read_parquet(AN / "index.parquet")
    idx = idx[(idx.n_beats >= 128) & idx.bpm.between(60, 200)].copy()
    idx["split"] = [manifest_info("a1", i)[0] for i in idx.item_id]
    idx = idx[idx.split.isin(["train", "val"])]
    idx["order"] = [seed_of(seed, i) for i in idx.item_id]   # hash order: train and val interleaved
    idx = idx.sort_values("order")
    done_tracks = {r["source_track"] for r in rows if r["kind"] == "ramp"}
    todo = [r for r in idx.itertuples() if r.item_id not in done_tracks][:max_tracks]
    if not todo:
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(3.5 / 32)
    sep = StemSeparator(dev)
    gen = genres()
    for n_tr, tr in enumerate(todo):
        if time.time() > deadline:
            print("[r3] time guard hit")
            break
        z = np.load(AN / f"{tr.item_id}.npz", allow_pickle=False)
        beats, bib, bar_idx = z["beats"], z["beat_in_bar"], z["bar_idx"]
        phase = int(z["phrase_phase"]) if "phrase_phase" in z else 0
        dl = beats[bib == 0]
        dl_bar = bar_idx[bib == 0]
        # bar k start = downbeat with bar_idx k; only use runs of 24 consecutive bars
        bar_t = dict(zip(dl_bar.tolist(), dl.tolist()))
        starts = [b for b in sorted(bar_t) if (b - phase) % 8 == 0 and all((b + j) in bar_t for j in range(25))]
        if not starts:
            continue
        rng = np.random.default_rng(seed_of(seed, tr.item_id))
        if len(starts) > per_track:
            starts = sorted(rng.choice(starts, per_track, replace=False).tolist())
        full = load_audio(ROOT / tr.src_path, SR, mono=False)
        if full.shape[-1] < SR * 30:
            continue
        stems = sep(full)
        vs = vocal_share(stems)
        src = stems[[0, 1, 3]].sum(0) if vs > VOCAL_MAX else full   # STEMS: drums, bass, vocals, other
        split, tier = manifest_info("a1", tr.item_id)
        for b, v in [(b, v) for b in starts for v in range(variants)]:
            wid = f"r3_{tr.item_id}_b{b:03d}" + (f"_v{v}" if v else "")
            F = float(rng.uniform(0.94, 1.06))
            S = int(rng.choice([-2, -1, 0, 1, 2], p=[0.2, 0.25, 0.1, 0.25, 0.2]))
            if wid in done:
                continue
            tx0, tm0, tm1, ty1 = bar_t[b], bar_t[b + 8], bar_t[b + 16], bar_t[b + 24]
            pad = 0.5
            i0, i1 = int(max(0, (tx0 - pad)) * SR), int(min(src.shape[-1], (ty1 + pad) * SR))
            x = src[:, i0:i1]
            off = i0 / SR
            tf, pf = dsp.bridge_schedule(tm0 - off, tm1 - off, F, float(S))
            y, marks = dsp.render_ramp(x, SR, tf, pf, [tx0 - off, tm0 - off, tm1 - off, ty1 - off], dev)
            if not np.isfinite(y).all():
                continue
            s0, s3 = int(round(marks[0] * SR)), int(round(marks[3] * SR))
            y = y[:, s0:s3]
            path = OUT / "audio" / f"{wid}.flac"
            g, nclip = write(path, y)
            bpm_x = 60.0 * 32 / (tm0 - tx0)           # local tempo of X (8 bars = 32 beats)
            bpm_y = 60.0 * 32 / (ty1 - tm1) * F
            kx = int(tr.key_idx)
            ky = transpose_key(kx, S)
            rows.append(dict(
                wid=wid, kind="ramp", split=split, tier=tier, source_track=tr.item_id, bar0=int(b),
                audio_path=str(path), duration_s=y.shape[-1] / SR,
                repaint_start_s=float(marks[1] - marks[0]), repaint_end_s=float(marks[2] - marks[0]),
                tempo_factor=F, key_shift=S, bpm_x=bpm_x, bpm_y=bpm_y, key_x=kx, key_y=ky, ramp="cosine",
                src_t0_s=float(tx0), src_t1_s=float(ty1), vocal_share=vs, vocals_removed=bool(vs > VOCAL_MAX),
                gain=g, n_clipped=nclip, peak_out=float(np.abs(y).max() * g),
                caption=caption(gen.get(tr.item_id, "electronic"), bpm_x, bpm_y, kx, ky)))
            done.add(wid)
        if n_tr % 10 == 0:
            print(f"[r3] track {n_tr + 1}/{len(todo)} windows={len(rows)}", flush=True)
            save(rows)


def r1_middles(rows: list, done: set, seed: int) -> None:
    """Masked middles (2/4/8 bars) of rendered R1 transitions (instrumental renders)."""
    f = ROOT / "data" / "r1" / "transitions.parquet"
    if not f.exists():
        return
    df = pd.read_parquet(f)
    df = df[df.rendered & (df.instr_path != "")]
    for r in df.itertuples():
        wid = f"r3m_{r.tid}"
        if wid in done or not (ROOT / r.instr_path).exists():
            continue
        y, sr = sf.read(ROOT / r.instr_path, dtype="float32")
        rng = np.random.default_rng(seed_of(seed, r.tid))
        m = int(rng.choice([m for m in (2, 4, 8) if m <= r.length_bars // 2] or [2]))
        bar_s = 4 * r.beat_sec
        c_bar = int(round(r.impact_beat / 4))
        b0 = int(np.clip(c_bar - m // 2, 0, r.length_bars - m))
        path = OUT / "audio" / f"{wid}.flac"
        g, nclip = write(path, np.stack([y, y]))
        bpm = 60.0 / r.beat_sec
        rows.append(dict(
            wid=wid, kind="r1_middle", split=r.split, tier=r.tier, source_track=r.a_id, bar0=b0,
            audio_path=str(path), duration_s=len(y) / sr, repaint_start_s=b0 * bar_s, repaint_end_s=(b0 + m) * bar_s,
            tempo_factor=1.0, key_shift=0, bpm_x=bpm, bpm_y=bpm, key_x=int(r.key_a), key_y=int(r.key_b),
            ramp=f"r1:{r.template}", src_t0_s=float(r.a_t0_s), src_t1_s=float(r.a_t0_s + r.win_s),
            vocal_share=0.0, vocals_removed=True, gain=g, n_clipped=nclip, peak_out=float(np.abs(y).max() * g),
            caption=(f"instrumental electronic dance music, DJ mix transition, {r.template.replace('_', ' ')}, "
                     f"{bpm:.0f} BPM, {ace_keyscale(int(r.key_a)) or 'unknown key'} into "
                     f"{ace_keyscale(int(r.key_b)) or 'unknown key'}")))
        done.add(wid)


def save(rows: list) -> None:
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "windows.tmp.parquet", index=False)
    (OUT / "windows.tmp.parquet").replace(OUT / "windows.parquet")
    for split in ("train", "val"):
        sub = df[df.split == split]
        samples = [dict(audio_path=r.audio_path, filename=Path(r.audio_path).name, caption=r.caption,
                        lyrics="[Instrumental]", bpm=int(round(r.bpm_x)), keyscale=ace_keyscale(int(r.key_x)),
                        timesignature="4", duration=round(float(r.duration_s), 3), genre="electronic",
                        is_instrumental=True, custom_tag="omx_bridge",
                        repaint_start_s=round(float(r.repaint_start_s), 4), repaint_end_s=round(float(r.repaint_end_s), 4),
                        kind=r.kind, tempo_factor=round(float(r.tempo_factor), 5), key_shift=int(r.key_shift),
                        bpm_y=round(float(r.bpm_y), 2), keyscale_y=ace_keyscale(int(r.key_y)),
                        source_track=r.source_track, tier=r.tier) for r in sub.itertuples()]
        tmp = OUT / f"{split}.tmp.json"
        tmp.write_text(json.dumps({"samples": samples}, indent=0))
        tmp.replace(OUT / f"{split}.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-tracks", type=int, default=100000)
    ap.add_argument("--per-track", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--variants", type=int, default=1, help="random (F, S) ramps per window (shares one Demucs pass)")
    a = ap.parse_args()
    t0 = time.time()
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(OUT / "windows.parquet").to_dict("records") if (OUT / "windows.parquet").exists() else []
    rows = [r for r in rows if Path(r["audio_path"]).exists()]
    done = {r["wid"] for r in rows}
    r1_middles(rows, done, a.seed)
    ramp_windows(a.max_tracks, a.per_track, a.seed, t0 + 60 * a.max_minutes, rows, done, a.variants)
    save(rows)
    df = pd.DataFrame(rows)
    rr = df[df.kind == "ramp"] if len(df) else df
    summ = {"n_windows": len(df), "by_kind": df.kind.value_counts().to_dict() if len(df) else {},
            "by_split": df.split.value_counts().to_dict() if len(df) else {},
            "n_tracks": int(df.source_track.nunique()) if len(df) else 0,
            "tempo_factor_range": [float(rr.tempo_factor.min()), float(rr.tempo_factor.max())] if len(rr) else None,
            "key_shift_range": [int(rr.key_shift.min()), int(rr.key_shift.max())] if len(rr) else None,
            "n_clipped_samples_total": int(df.n_clipped.sum()) if len(df) else 0,
            "max_peak_out": float(df.peak_out.max()) if len(df) else None,
            "share_vocals_removed": float(df.vocals_removed.mean()) if len(df) else None,
            "hours": float(df.duration_s.sum() / 3600) if len(df) else 0.0}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
