#!/usr/bin/env python
"""Build R1 synthetic DJ transitions from the A1 analyses (incremental, idempotent).

Outputs (data/r1/):
  transitions.parquet   one row per transition (source pointers, cues, tempo ratio, template, seed, ...)
  automation.npy        float32 (N, 2, 4, 6, 64), row-aligned with transitions.parquet
  audio/<tid>.flac      rendered mix (mono 44.1 kHz, 24-bit) for the rendered subset (val first)
  audio_instr/<tid>.flac  same transition with the vocals stems muted (input to R3 masked middles)
results/T04_r1_rerender/metrics.json: re-render check (max |re-render - stored|, threshold 1e-4).

Usage: python scripts/build_r1.py [--per-track 6] [--render-val 60] [--render-train 60] [--check 12]
                                  [--max-minutes 30] [--seed 1234]
"""
from __future__ import annotations

import argparse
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
from omnimix.core import STEMS, DifferentiableDJMixer  # noqa: E402
from omnimix.data import r1  # noqa: E402
from omnimix.data.music_utils import camelot_distance, manifest_info  # noqa: E402

OUT = ROOT / "data" / "r1"
AN = ROOT / "data" / "analysis" / "a1"
_cache: dict = {}


def analysis(item_id: str) -> dict:
    if item_id not in _cache:
        z = np.load(AN / f"{item_id}.npz", allow_pickle=False)
        _cache[item_id] = {k: z[k] for k in ("beats", "phrase_beats", "cue_beats", "cue_kind", "cue_score",
                                             "drop_beats")}
    return _cache[item_id]


def stable_seed(*parts) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def eligible_tracks() -> pd.DataFrame:
    idx = pd.read_parquet(AN / "index.parquet")
    idx = idx[(idx.n_beats >= 96) & idx.bpm.between(60, 200) & (idx.key_idx < 24) & idx.npz.notna()].copy()
    idx["split"] = [manifest_info("a1", i)[0] for i in idx.item_id]
    idx["tier"] = [manifest_info("a1", i)[1] for i in idx.item_id]
    idx = idx[idx.split.isin(["train", "val"])]
    idx["path"] = [str(ROOT / p) if not str(p).startswith("/") else p for p in idx.src_path]
    return idx.sort_values("item_id").reset_index(drop=True)


def plan(per_track: int, seed: int) -> None:
    """Add transitions for every eligible deck-A track that has fewer than ``per_track``."""
    tr = eligible_tracks()
    old = pd.read_parquet(OUT / "transitions.parquet") if (OUT / "transitions.parquet").exists() else None
    old_auto = np.load(OUT / "automation.npy") if old is not None else None
    have = old.groupby("a_id").size().to_dict() if old is not None else {}
    rows, autos = [], []
    by_id = tr.set_index("item_id")
    for _, a in tr.iterrows():
        need = per_track - have.get(a.item_id, 0)
        if need <= 0:
            continue
        rng = np.random.default_rng(stable_seed(seed, a.item_id, have.get(a.item_id, 0)))
        cand = tr[(tr.split == a.split) & (tr.item_id != a.item_id)]
        cand = cand[[r1.compatible(a.bpm, b.bpm, int(a.key_idx), int(b.key_idx)) for b in cand.itertuples()]]
        if not len(cand):
            continue
        k = have.get(a.item_id, 0)
        for attempt in range(need * 4):
            if need <= 0:
                break
            b = by_id.loc[cand.item_id.iloc[int(rng.integers(len(cand)))]]
            tmpl = str(rng.choice(r1.TEMPLATES, p=[r1.TEMPLATE_PROBS[t] for t in r1.TEMPLATES]))
            lens, probs = r1.TEMPLATE_LENGTHS[tmpl]
            L = int(rng.choice(lens, p=probs))
            tseed = stable_seed(seed, a.item_id, k, attempt)
            auto, prm = r1.make_automation(tmpl, L, np.random.default_rng(tseed))
            nbt = 4 * L
            an_a, an_b = analysis(a.item_id), analysis(b.name)
            a0 = r1.choose_window(an_a, "out", nbt, rng)
            drop_at = int(round(prm["impact_pos"] * nbt)) if tmpl == "cut" else None
            b0 = r1.choose_window(an_b, "in", nbt, rng, drop_at_beat=drop_at)
            if a0 is None or b0 is None:
                continue
            ba, bb = an_a["beats"], an_b["beats"]
            win_s = float(ba[a0 + nbt] - ba[a0])
            rate_b = float(bb[b0 + nbt] - bb[b0]) / win_s
            if not (0.94 <= rate_b <= 1.06) or win_s <= 0:
                continue
            rows.append(dict(
                tid=f"r1_{a.item_id}_{k:02d}", split=a.split, tier="T0" if (a.tier == "T0" and b.tier == "T0") else "T1",
                a_id=a.item_id, b_id=b.name, a_path=a.path, b_path=b.path,
                bpm_a=float(a.bpm), bpm_b=float(b.bpm), key_a=int(a.key_idx), key_b=int(b.key_idx),
                camelot_dist=int(camelot_distance(int(a.key_idx), int(b.key_idx))),
                template=tmpl, technique=r1.technique_index(tmpl), length_bars=L, length_idx=r1.length_index(L),
                a_out_beat=int(a0), b_in_beat=int(b0), n_beats=nbt, a_t0_s=float(ba[a0]), b_t0_s=float(bb[b0]),
                win_s=win_s, beat_sec=win_s / nbt, rate_b=rate_b, n_samples=int(round(win_s * r1.SR)),
                impact_pos=prm["impact_pos"], impact_beat=int(round(prm["impact_pos"] * nbt)),
                b_drop_at_impact=bool(drop_at is not None and (b0 + drop_at) in set(map(int, an_b["drop_beats"]))),
                params=json.dumps(prm), seed=int(tseed), rendered=False, audio_path="", instr_path="",
                out_gain=np.nan, peak=np.nan, vocal_share_a=np.nan, vocal_share_b=np.nan))
            autos.append(auto)
            k += 1
            need -= 1
    if not rows:
        print("[r1] plan: nothing new")
        return
    new = pd.DataFrame(rows)
    df = pd.concat([old, new], ignore_index=True) if old is not None else new
    auto = np.concatenate([old_auto, np.stack(autos)]) if old is not None else np.stack(autos)
    save(df, auto)
    print(f"[r1] plan: +{len(new)} transitions, total {len(df)}")


def save(df: pd.DataFrame, auto: np.ndarray) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert len(df) == len(auto)
    df.to_parquet(OUT / "transitions.tmp.parquet", index=False)
    np.save(OUT / "automation.tmp.npy", auto)
    (OUT / "transitions.tmp.parquet").replace(OUT / "transitions.parquet")
    (OUT / "automation.tmp.npy").replace(OUT / "automation.npy")


def render(n_val: int, n_train: int, n_check: int, deadline: float) -> None:
    from omnimix.data.stems import StemSeparator, vocal_share
    df = pd.read_parquet(OUT / "transitions.parquet")
    auto = np.load(OUT / "automation.npy")
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(3.5 / 32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sep = StemSeparator(dev)
    mixer = DifferentiableDJMixer().to(dev)
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    (OUT / "audio_instr").mkdir(parents=True, exist_ok=True)
    todo = []
    for split, n in (("val", n_val), ("train", n_train)):
        sub = df[(df.split == split)]
        done = int(sub.rendered.sum())
        # spread over templates: order by (rank within template, tid)
        cand = sub[~sub.rendered].copy()
        cand["rk"] = cand.groupby("template").cumcount()
        todo += list(cand.sort_values(["rk", "tid"]).index[: max(0, n - done)])
    t_last_save = time.time()
    for j, i in enumerate(todo):
        if time.time() > deadline:
            print("[r1] render: time guard hit")
            break
        row = df.loc[i].to_dict()
        y, sa, sb = r1.render_transition(row, auto[i], sep, mixer, dev, return_stems=True)
        if not np.isfinite(y).all():
            print("[r1] non-finite render", row["tid"])
            continue
        peak = float(np.abs(y).max())
        g = float(min(1.0, 0.95 / max(peak, 1e-9)))
        # instrumental version from the same stems (vocals muted)
        sa2, sb2 = sa.copy(), sb.copy()
        sa2[STEMS.index("vocals")] = 0
        sb2[STEMS.index("vocals")] = 0
        with torch.no_grad():
            yi = mixer(torch.from_numpy(sa2)[None].to(dev), torch.from_numpy(sb2)[None].to(dev),
                       torch.from_numpy(auto[i])[None].to(dev), beat_sec=float(row["beat_sec"]))[0].cpu().numpy()
        gi = float(min(1.0, 0.95 / max(float(np.abs(yi).max()), 1e-9)))
        ap = OUT / "audio" / f"{row['tid']}.flac"
        ip = OUT / "audio_instr" / f"{row['tid']}.flac"
        sf.write(ap, y * g, r1.SR, subtype="PCM_24")
        sf.write(ip, yi * gi, r1.SR, subtype="PCM_24")
        df.loc[i, ["rendered", "audio_path", "instr_path", "out_gain", "peak", "vocal_share_a", "vocal_share_b"]] = [
            True, str(ap.relative_to(ROOT)), str(ip.relative_to(ROOT)), g, peak, vocal_share(sa), vocal_share(sb)]
        df.loc[i, "instr_gain"] = gi
        if time.time() - t_last_save > 60:
            save(df, auto)
            t_last_save = time.time()
        if j % 10 == 0:
            print(f"[r1] rendered {j + 1}/{len(todo)} {row['tid']} {row['template']} {row['length_bars']} bars", flush=True)
    save(df, auto)
    # re-render check from the logged parameters (fresh decode -> stretch -> Demucs -> mixer)
    if n_check <= 0:
        return
    ren = df[df.rendered]
    pick = ren.sample(min(n_check, len(ren)), random_state=0) if len(ren) else ren
    diffs = []
    for i, row in pick.iterrows():
        y = r1.render_transition(row.to_dict(), auto[i], sep, mixer, dev) * float(row.out_gain)
        ref, _ = sf.read(ROOT / row.audio_path, dtype="float32")
        diffs.append(float(np.abs(y - ref).max()))
    res = {"n_checked": len(diffs), "max_abs_diff": max(diffs) if diffs else None,
           "per_item": dict(zip(pick.tid.tolist(), diffs)), "threshold": 1e-4,
           "passed": bool(diffs) and max(diffs) <= 1e-4, "flac_subtype": "PCM_24",
           "note": "re-render = fresh ffmpeg decode + librosa phase-vocoder stretch + HTDemucs (deterministic cuDNN) + DifferentiableDJMixer; compared with the stored 24-bit FLAC"}
    d = ROOT / "results" / "T04_r1_rerender"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(res, indent=1))
    print(f"[r1] re-render check: n={res['n_checked']} max_abs_diff={res['max_abs_diff']} passed={res['passed']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-track", type=int, default=6)
    ap.add_argument("--render-val", type=int, default=60)
    ap.add_argument("--render-train", type=int, default=60)
    ap.add_argument("--check", type=int, default=12)
    ap.add_argument("--max-minutes", type=float, default=30)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    plan(a.per_track, a.seed)
    if not a.no_render:
        render(a.render_val, a.render_train, a.check, t0 + 60 * a.max_minutes)
    df = pd.read_parquet(OUT / "transitions.parquet")
    summ = {"n_transitions": len(df), "by_split": df.split.value_counts().to_dict(),
            "by_template": df.template.value_counts().to_dict(), "by_length": df.length_bars.value_counts().to_dict(),
            "n_rendered": int(df.rendered.sum()), "n_tracks_a": int(df.a_id.nunique()),
            "n_tracks": int(pd.concat([df.a_id, df.b_id]).nunique()),
            "camelot_dist": df.camelot_dist.value_counts().to_dict(),
            "rate_b_range": [float(df.rate_b.min()), float(df.rate_b.max())]}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, default=str))


if __name__ == "__main__":
    main()
