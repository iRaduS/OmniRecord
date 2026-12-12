#!/usr/bin/env python
"""Build R7 coupling pairs for TransitionCoupler / coupler_loss (incremental).

Synthetic (data/r7/synth.parquet, synth_fx.npy (N,4,64) f32, synth_frames.npy (N,4,1152) f16):
  one event per R1 transition: audio = A's and B's analysis beats around the impact
  (loader: ``CouplerDataset``), video = an outgoing and an incoming V1 shot (R5 bank rows of T03
  intra windows) + 4 SigLIP 2 frames of a programmatic video transition rendered between the
  outgoing clip's last frame and the incoming clip's first frame (src/omnimix/data/r7.py rule book).
  Targets: technique, length, vtrans, automation (R1, exact), fx curves, impact.
Real alignment (data/r7/real.parquet, real_frames.npy): every music-aligned cut of the E edits
  (R4) is a positive at its true beat; negatives shift the audio window by +-1..4 beats or swap
  the audio with another edit's cut of the same split. Frames at cut -0.3/-0.1/+0.1/+0.3 s.
Beat-local music windows for the L2 adapters (music_local.parquet: one row per positive event with
  side0/side1 = "<set>:<item>" and window start times t0_s/t1_s; the 25 Hz MERT frames are NOT duplicated:
  ``omnimix.data.datasets.music_local(side, t0_s)`` gathers (50, 1024) f16 = [-1, +1) s around the event from
  data/analysis/<set>/<item>.npz:mert_frames. For synthetic events side1 points at deck B's SOURCE time
  (before the tempo stretch).): 25 Hz MERT frames over [-1.0, +1.0) s around the event (side 0 = A /
  soundtrack, side 1 = B); the adapters apply the +-0.3 s window themselves (GatedCrossAttnAdapter.window).

Usage: python scripts/build_r7.py [--max-minutes 20] [--real-frames-videos 1000] [--seed 11]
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from omnimix.core import VIDEO_TRANSITIONS  # noqa: E402
from omnimix.data import r7  # noqa: E402

OUT = ROOT / "data" / "r7"
SIGLIP = str(ROOT / "models" / "google__siglip2-so400m-patch16-384")
ML_FRAMES, ML_HZ, ML_PRE = 50, 25.0, 1.0
_npz: dict = {}


def seed_of(*p) -> int:
    return int(hashlib.md5("|".join(map(str, p)).encode()).hexdigest()[:8], 16)


def npz(set_name: str, item: str, keys=("beats", "section")) -> dict | None:
    k = (set_name, item)
    if k not in _npz:
        f = ROOT / "data" / "analysis" / set_name / f"{item}.npz"
        if not f.exists():
            _npz[k] = None
        else:
            z = np.load(f, allow_pickle=False)
            _npz[k] = {kk: z[kk] for kk in keys if kk in z}
        if len(_npz) > 512:
            _npz.pop(next(iter(_npz)))
    return _npz[k]


def music_local(set_name: str, item: str, t_s: float) -> np.ndarray:
    """(50, 1024) f16 MERT frames over [t - 1.0, t + 1.0) s (zeros where unavailable)."""
    z = npz(set_name, item)
    out = np.zeros((ML_FRAMES, 1024), np.float16)
    if z is None or "mert_frames" not in z:
        return out
    f = z["mert_frames"]
    i0 = int(round((t_s - ML_PRE) * ML_HZ))
    lo, hi = max(0, i0), min(len(f), i0 + ML_FRAMES)
    if hi > lo:
        out[lo - i0:hi - i0] = f[lo:hi]
    return out


def append_npy(path: Path, arr: np.ndarray) -> None:
    if path.exists():
        arr = np.concatenate([np.load(path), arr])
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(path)


def append_parquet(path: Path, df: pd.DataFrame) -> pd.DataFrame:
    if path.exists():
        df = pd.concat([pd.read_parquet(path), df], ignore_index=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return df


def shot_pools(bank: pd.DataFrame) -> dict:
    """split -> list of (bank_idx, clip_path) for T03 intra windows whose shot is in the bank."""
    win = pd.read_csv(ROOT / "data" / "v1" / "windows.csv", usecols=["window_id", "split", "type", "shot_a", "clip_path"],
                      keep_default_na=False)
    win = win[(win.type == "intra")]
    real = bank[bank.origin == "real"].drop_duplicates("shot_id").set_index("shot_id")
    win = win[win.shot_a.isin(real.index)]
    win["bank_idx"] = real.loc[win.shot_a, "bank_idx"].to_numpy()
    win = win[[(ROOT / p).exists() for p in win.clip_path]]
    return {s: list(zip(g.bank_idx.astype(int), g.clip_path, g.window_id)) for s, g in win.groupby("split")}


def build_synth(enc, seed: int, deadline: float) -> None:
    r1f = ROOT / "data" / "r1" / "transitions.parquet"
    bankf = ROOT / "data" / "r5" / "bank.parquet"
    if not r1f.exists() or not bankf.exists():
        print("[r7] synth: missing R1 or R5 bank, skipped")
        return
    r1df = pd.read_parquet(r1f)
    auto = np.load(ROOT / "data" / "r1" / "automation.npy", mmap_mode="r")
    old = pd.read_parquet(OUT / "synth.parquet") if (OUT / "synth.parquet").exists() else None
    done = set(old.tid) if old is not None else set()
    pools = shot_pools(pd.read_parquet(bankf))
    rows, fxs, frames, mls = [], [], [], []
    # row offsets come from the arrays themselves (a run killed between two appends leaves orphan rows,
    # never misaligned pointers: the parquet is always written last)
    nlen = lambda f: len(np.load(OUT / f, mmap_mode="r")) if (OUT / f).exists() else 0
    n_fx0, n_fr0 = nlen("synth_fx.npy"), nlen("synth_frames.npy")
    for i, r in r1df.iterrows():
        if r.tid in done:
            continue
        if time.time() > deadline:
            print("[r7] synth: time guard hit")
            break
        pool = pools.get(r.split) or pools.get("train")
        if not pool:
            break
        rng = np.random.default_rng(seed_of(seed, r.tid))
        za = npz("a1", r.a_id)
        if za is None:
            continue
        ca = int(r.a_out_beat + r.impact_beat)
        cb = int(r.b_in_beat + r.impact_beat)
        sec_a = int(za["section"][min(ca, len(za["section"]) - 1)])
        vt, rule = r7.rule_vtrans(r.template, sec_a, rng)
        fx, prm = r7.fx_curves(vt, r.template, np.asarray(auto[i]), float(r.impact_pos), int(r.n_beats), rng)
        o, inc = pool[int(rng.integers(len(pool)))], pool[int(rng.integers(len(pool)))]
        fa, fb = r7.read_frame(str(ROOT / o[1]), last=True), r7.read_frame(str(ROOT / inc[1]), last=False)
        ok = fa is not None and fb is not None
        if ok:
            if fb.shape != fa.shape:
                import cv2
                fb = cv2.resize(fb, (fa.shape[1], fa.shape[0]))
            k0 = int(round(float(r.impact_pos) * (r7.P - 1)))
            frs = [r7.render_frame(fa, fb, vt, fx, int(np.clip(k0 + d, 0, r7.P - 1)), float(r.impact_pos),
                                   int(r.n_beats), rng) for d in r7.FRAME_OFFSETS]
            frames.append(frs)
        else:
            frames.append(None)
        zb = npz("a1", r.b_id)
        t_a = float(za["beats"][min(ca, len(za["beats"]) - 1)])
        t_b = float(zb["beats"][min(cb, len(zb["beats"]) - 1)]) if zb is not None else 0.0
        rows.append(dict(eid=f"r7s_{r.tid}", tid=r.tid, r1_row=int(i), split=r.split, tier=r.tier, a_id=r.a_id,
                         b_id=r.b_id, a_center_beat=ca, b_center_beat=cb, n_beats=int(r.n_beats),
                         impact_pos=float(r.impact_pos), impact_idx=int(round(float(r.impact_pos) * (r7.P - 1))),
                         technique=int(r.technique), length_idx=int(r.length_idx),
                         vtrans=VIDEO_TRANSITIONS.index(vt), vtrans_name=vt, rule=rule, fx_params=json.dumps(prm),
                         template=r.template, shot_out=int(o[0]), shot_in=int(inc[0]), win_out=o[2], win_in=inc[2],
                         frames_ok=ok, t_a_s=t_a, t_b_s=t_b))
        fxs.append(fx)
    if not rows:
        print("[r7] synth: nothing new")
        return
    emb = np.zeros((len(rows), len(r7.FRAME_OFFSETS), 1152), np.float16)
    flat = [(j, f) for j, frs in enumerate(frames) if frs is not None for f in frs]
    for s in range(0, len(flat), 64):
        chunk = flat[s:s + 64]
        e = enc([f for _, f in chunk])
        for (j, _), (q, v) in zip(chunk, enumerate(e)):
            emb[j, (s + q) % len(r7.FRAME_OFFSETS)] = v
    df = pd.DataFrame(rows)
    df["frame_row"] = np.arange(n_fr0, n_fr0 + len(df))
    df["fx_row"] = np.arange(n_fx0, n_fx0 + len(df))
    append_npy(OUT / "synth_fx.npy", np.stack(fxs))
    append_npy(OUT / "synth_frames.npy", emb)
    append_parquet(OUT / "music_local.parquet", pd.DataFrame(
        {"eid": df.eid, "side0": "a1:" + df.a_id, "t0_s": df.t_a_s - ML_PRE, "side1": "a1:" + df.b_id, "t1_s": df.t_b_s - ML_PRE}))
    append_parquet(OUT / "synth.parquet", df)
    print(f"[r7] synth: +{len(df)} events")


def build_real(seed: int, deadline: float) -> None:
    """Real-alignment rows (no frames yet; ``build_real_frames`` fills them per video)."""
    cg_f = ROOT / "data" / "r4" / "cut_grammar.parquet"
    bankf = ROOT / "data" / "r5" / "bank.parquet"
    if not cg_f.exists() or not bankf.exists():
        print("[r7] real: missing R4 or R5 bank, skipped")
        return
    cg = pd.read_parquet(cg_f)
    cg = cg[cg.music_ok].reset_index(drop=True)
    bank = pd.read_parquet(bankf)
    real_bank = bank[bank.origin == "real"].drop_duplicates("shot_id").set_index("shot_id")["bank_idx"]
    old = pd.read_parquet(OUT / "real.parquet") if (OUT / "real.parquet").exists() else None
    done_v = set(old.video_id) if old is not None else set()
    rows = []
    by_split = {s: g[["video_id", "nearest_beat"]].to_numpy() for s, g in cg.groupby("split")}
    for vid, sub in cg.groupby("video_id"):
        if vid in done_v:
            continue
        if time.time() > deadline:
            print("[r7] real: time guard hit")
            break
        sj = json.loads((ROOT / "data" / "v1" / "shots" / f"{vid}.json").read_text())
        shots = sorted(sj["shots"], key=lambda s: s["start_s"])
        st = np.array([s["start_s"] for s in shots])
        z = npz("e", vid, keys=("beats",))
        if z is None:
            continue
        beats = z["beats"]
        ibi = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.5
        other = by_split[sub.split.iloc[0]]
        other = other[other[:, 0] != vid]
        for c in sub.itertuples():
            rng = np.random.default_rng(seed_of(seed, vid, c.cut_idx))
            j = int(np.searchsorted(st, c.t_s - 1e-3))
            if j <= 0 or j >= len(shots):
                continue
            bo = int(real_bank.get(shots[j - 1]["shot_id"], -1))
            bi = int(real_bank.get(shots[j]["shot_id"], -1))
            vt = int(VIDEO_TRANSITIONS.index("hard_cut") if c.kind == "hard" else VIDEO_TRANSITIONS.index("dissolve"))
            base = dict(video_id=vid, split=c.split, cut_idx=int(c.cut_idx), t_cut_s=float(c.t_s), kind_cut=c.kind,
                        shot_out=bo, shot_in=bi, frame_row=-1, frames_ok=False, vtrans=vt)
            nb = int(c.nearest_beat)
            pos = (8 + float(c.beat_offset_s) / ibi) / 16.0      # impact over a 16-beat window, P = 64
            rows.append(dict(base, eid=f"r7r_{vid}_{c.cut_idx:04d}_p", label=1, neg_kind="none", offset_beats=0,
                             audio_item=vid, center_beat=nb, impact_idx=int(np.clip(round(pos * 63), 0, 63))))
            for off in rng.choice([-4, -3, -2, -1, 1, 2, 3, 4], 2, replace=False):
                if 0 <= nb + off < len(beats):
                    rows.append(dict(base, eid=f"r7r_{vid}_{c.cut_idx:04d}_s{int(off):+d}", label=0, neg_kind="shift",
                                     offset_beats=int(off), audio_item=vid, center_beat=nb + int(off), impact_idx=-1))
            if len(other):
                o = other[int(rng.integers(len(other)))]
                rows.append(dict(base, eid=f"r7r_{vid}_{c.cut_idx:04d}_x", label=0, neg_kind="swap", offset_beats=0,
                                 audio_item=str(o[0]), center_beat=int(o[1]), impact_idx=-1))
    if not rows:
        print("[r7] real: no new rows")
        return
    df = pd.DataFrame(rows)
    pos = df[df.label == 1]
    # real positives: pointers only (frames live in data/analysis/e/<vid>.npz:mert_frames; datasets.music_local())
    append_parquet(OUT / "music_local.parquet", pd.DataFrame(
        {"eid": pos.eid, "side0": "e:" + pos.video_id, "t0_s": pos.t_cut_s - ML_PRE, "side1": "", "t1_s": np.nan}))
    append_parquet(OUT / "real.parquet", df)
    print(f"[r7] real: +{len(df)} pairs ({int(df.label.sum())} positives)")


def stream_frames(path: str, times: list, fps: float = 25.0, size: int = 384) -> dict:
    """{t: RGB uint8 (size, size, 3)} for the requested times, decoding the video once with ffmpeg."""
    import subprocess
    want = {}
    for t in times:
        want.setdefault(max(0, int(round(t * fps))), []).append(t)
    last = max(want) if want else -1
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-an", "-vf", f"fps={fps},scale={size}:{size}:flags=bilinear",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = size * size * 3
    out, k = {}, 0
    while k <= last:
        buf = proc.stdout.read(n)
        if len(buf) < n:
            break
        if k in want:
            fr = np.frombuffer(buf, np.uint8).reshape(size, size, 3)
            for t in want[k]:
                out[t] = fr
        k += 1
    proc.kill()
    proc.wait()
    return out


def build_real_frames(enc, deadline: float, max_videos: int) -> None:
    """SigLIP frames at cut -0.3/-0.1/+0.1/+0.3 s for videos without frames (val first)."""
    f = OUT / "real.parquet"
    if not f.exists():
        return
    df = pd.read_parquet(f)
    todo = df[df.frame_row < 0].groupby("video_id").split.first().sort_values(ascending=False)  # 'val' > 'train'
    nf0 = len(np.load(OUT / "real_frames.npy", mmap_mode="r")) if (OUT / "real_frames.npy").exists() else 0
    embs, nv = [], 0
    offs = (-0.3, -0.1, 0.1, 0.3)
    for vid in todo.index[:max_videos]:
        if time.time() > deadline:
            print("[r7] real frames: time guard hit")
            break
        cuts = df[(df.video_id == vid)].drop_duplicates("cut_idx")[["cut_idx", "t_cut_s"]].to_numpy()
        frs = stream_frames(str(ROOT / "data" / "raw" / "v1" / f"{vid}.mp4"), [t + d for _, t in cuts for d in offs])
        good = [(int(ci), t) for ci, t in cuts if all((t + d) in frs for d in offs)]
        if not good:
            continue
        imgs = [frs[t + d] for _, t in good for d in offs]
        e = np.concatenate([enc(imgs[s:s + 64]) for s in range(0, len(imgs), 64)]).reshape(len(good), 4, -1)
        row_of = {ci: nf0 + sum(len(x) for x in embs) + q for q, (ci, _) in enumerate(good)}
        embs.append(e)
        m = df.video_id == vid
        df.loc[m, "frame_row"] = [row_of.get(int(c), -1) for c in df.loc[m, "cut_idx"]]
        df.loc[m, "frames_ok"] = df.loc[m, "frame_row"] >= 0
        nv += 1
    if embs:
        append_npy(OUT / "real_frames.npy", np.concatenate(embs))
        tmp = OUT / "real.tmp.parquet"
        df.to_parquet(tmp, index=False)
        tmp.replace(f)
    print(f"[r7] real frames: +{nv} videos, rows with frames {int(df.frames_ok.sum())}/{len(df)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-minutes", type=float, default=20)
    ap.add_argument("--real-frames-videos", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(3.5 / 32)
    enc = r7.SigLIPImages(SIGLIP, dev)
    build_synth(enc, a.seed, t0 + 60 * a.max_minutes * 0.5)
    build_real(a.seed, t0 + 60 * a.max_minutes)
    build_real_frames(enc, t0 + 60 * a.max_minutes, a.real_frames_videos)
    summ = {}
    for name in ("synth", "real"):
        f = OUT / f"{name}.parquet"
        if f.exists():
            d = pd.read_parquet(f)
            summ[name] = {"n": len(d), "by_split": d.split.value_counts().to_dict(),
                          "by_vtrans": d.vtrans.map(lambda v: VIDEO_TRANSITIONS[v]).value_counts().to_dict(),
                          "frames_ok": int(d.frames_ok.sum())}
            if name == "synth":
                summ[name]["by_rule"] = d.rule.value_counts().to_dict()
            else:
                summ[name]["by_label"] = d.label.value_counts().to_dict()
                summ[name]["by_neg_kind"] = d.neg_kind.value_counts().to_dict()
    if (OUT / "music_local.parquet").exists():
        summ["music_local_windows"] = len(pd.read_parquet(OUT / "music_local.parquet"))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, default=str))


if __name__ == "__main__":
    main()
