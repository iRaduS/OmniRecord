#!/usr/bin/env python
"""Build R5 (T04): shot bank (real + degraded SigLIP 2 features) and planner episodes (real + synthetic).

Stages (``--stage bank|episodes|all``):
* bank: real rows = every T03 shot with a SigLIP row (``data/v1/siglip``), source_type pro_camera; for usable
  shots selected for degradation (all val + the first ``--max-degraded`` train shots in crc32 order; -1 = all)
  the middle frame is decoded (cv2, seek by time, T03 crop, long side <= 640) and degraded 3x
  (phone/drone/stage, seeded per shot) and embedded with SigLIP 2 (fp16). Quality features for real rows come
  from their middle frame. Work is cached append-only in ``data/r5/parts/`` (``real_q.parquet``,
  ``deg_index.parquet`` + ``deg_feat.npy``), so bank_idx of existing rows never changes when more shots
  are degraded later (real rows first in shots_index order, then degraded rows in store order).
* episodes: real episodes from R4 seqs and ``--n-synth`` synthetic rule-edited episodes on A1 analyses
  (splits/tiers from ``music_utils.manifest_info``; demo_test excluded). Everything is recomputed
  deterministically (seconds); an episode npz is rewritten only if its content changed (or ``--force``).
  Rerun this stage after the bank or the A1 analyses grow: real pools depend on the degraded rows and the
  synthetic track draw depends on the set of analysed A1 tracks.

Usage: python scripts/build_r5.py --stage all [--max-degraded 600] [--n-synth 400] [--max-minutes 40]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
sys.path.insert(0, str(PROJ / "src"))
from omnimix.core import IGNORE, SHOT_TYPES  # noqa: E402
from omnimix.data import r4_r5 as R  # noqa: E402
from omnimix.data.music_utils import manifest_info  # noqa: E402

DEG_COLS = ["shot_id", "degradation", "deg_params", "q_blur", "q_exposure", "q_noise", "shake_amp"]
RQ_COLS = ["shot_id", "frame_ok", "q_blur", "q_exposure", "q_noise"]


# ----------------------------------------------------------------------------------- bank workers
def _video_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Decode middle frames of one video's shots; real quality + degraded frames (SigLIP-ready uint8)."""
    import cv2
    cv2.setNumThreads(1)
    real, deg = [], []
    cap = cv2.VideoCapture(str(PROJ / job["path"]))
    try:
        if not cap.isOpened():
            return {"video_id": job["video_id"], "real": [], "deg": [], "error": "cannot open"}
        for s in sorted(job["shots"], key=lambda r: r["mid_s"]):
            img = R.read_frame_at(cap, s["mid_s"], job["crop"])
            if img is None:
                real.append({"shot_id": s["shot_id"], "frame_ok": False, "q_blur": np.nan,
                             "q_exposure": np.nan, "q_noise": np.nan})
                continue
            if s["need_real"]:
                real.append({"shot_id": s["shot_id"], "frame_ok": True, **R.quality_features(img)})
            if s.get("need_emb"):  # --embed-short: undegraded middle frame of a shot T03 did not embed
                deg.append({"shot_id": s["shot_id"], "degradation": "none",
                            "deg_params": json.dumps({"feat": "mid_frame", "t_s": round(s["mid_s"], 4)}),
                            **R.quality_features(img), "shake_amp": 0.0, "u8": R.to_siglip_u8(img)})
            if s["need_deg"]:
                for kind in R.DEGRADATIONS:
                    d, p = R.degrade(img, kind, s["shot_id"])
                    deg.append({"shot_id": s["shot_id"], "degradation": kind, "deg_params": json.dumps(p),
                                **R.quality_features(d), "shake_amp": float(p["shake_amp"]),
                                "u8": R.to_siglip_u8(d)})
    finally:
        cap.release()
    return {"video_id": job["video_id"], "real": real, "deg": deg, "error": ""}


def _load_store(d: Path) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    rq = pd.read_parquet(d / "real_q.parquet") if (d / "real_q.parquet").exists() else pd.DataFrame(columns=RQ_COLS)
    di = pd.read_parquet(d / "deg_index.parquet") if (d / "deg_index.parquet").exists() else pd.DataFrame(columns=DEG_COLS)
    df = np.load(d / "deg_feat.npy") if (d / "deg_feat.npy").exists() else np.zeros((0, R.EMB_DIM), np.float16)
    if len(df) > len(di):  # crash between the two renames: drop orphan feature rows
        df = df[: len(di)]
    if len(df) < len(di):
        raise RuntimeError(f"deg store corrupt: {len(df)} feats < {len(di)} rows")
    return rq, df, di


def _save_store(d: Path, rq: pd.DataFrame, df: np.ndarray, di: pd.DataFrame) -> None:
    R.save_parquet_atomic(d / "real_q.parquet", rq)
    R.save_npy_atomic(d / "deg_feat.npy", df.astype(np.float16))
    R.save_parquet_atomic(d / "deg_index.parquet", di)


def stage_bank(a: argparse.Namespace, t0: float) -> None:
    out, parts = a.out, a.out / "parts"
    idx = pd.read_csv(PROJ / "data/v1/siglip/shots_index.csv")
    jsons = {p.stem: R.load_shot_json(p) for p in sorted((PROJ / "data/v1/shots").glob("*.json"))}
    jsons = {k: v for k, v in jsons.items() if v is not None}
    st = R.shot_table(jsons.values()).set_index("shot_id")
    idx = idx[idx["shot_id"].isin(st.index)].reset_index(drop=True)
    feat = np.load(PROJ / "data/v1/siglip/shots.npy")[idx["row"].to_numpy()]
    win = pd.read_csv(PROJ / "data/v1/windows.csv", usecols=["type", "shot_a", "shot_b", "scene"])
    rq, dfeat, di = _load_store(parts)
    have_rq = set(rq["shot_id"])
    have_deg = set(di.loc[di["degradation"] != "none", "shot_id"])
    have_emb = set(di.loc[di["degradation"] == "none", "shot_id"])
    in_idx = set(idx["shot_id"])
    extra = st[st["why"].isin(R.EXTRA_REAL_WHY) & ~st.index.isin(in_idx)] if a.embed_short else st.iloc[:0]
    usable = st.loc[idx["shot_id"], "usable"].to_numpy(bool)
    val_ids = [s for s, sp, u in zip(idx["shot_id"], idx["split"], usable) if sp != "train" and u]
    tr_ids = sorted([s for s, sp, u in zip(idx["shot_id"], idx["split"], usable) if sp == "train" and u],
                    key=lambda s: zlib.crc32(s.encode()))
    sel = set(val_ids) | set(tr_ids if a.max_degraded < 0 else tr_ids[: a.max_degraded])
    jobs = []
    todo_ids = pd.concat([idx[["shot_id", "video_id"]], extra.reset_index()[["shot_id", "video_id"]]])
    for vid, g in todo_ids.groupby("video_id", sort=True):
        shots = []
        for s in g["shot_id"]:
            nr, nd = s not in have_rq, (s in sel and s not in have_deg)
            ne = s not in in_idx and s not in have_emb
            if nr or nd or ne:
                r = st.loc[s]
                shots.append({"shot_id": s, "mid_s": 0.5 * (r.start_s + r.end_s), "need_real": nr,
                              "need_deg": nd, "need_emb": ne})
        if shots:
            jobs.append({"video_id": vid, "path": jsons[vid]["src"]["path"], "crop": jsons[vid].get("crop"),
                         "shots": shots})
    n_deg_todo = sum(s["need_deg"] or s["need_emb"] for j in jobs for s in j["shots"])
    print(f"[bank] selected for degradation {len(sel)} (val {len(val_ids)}); todo: {len(jobs)} videos, "
          f"{n_deg_todo} shots to degrade/embed (extra real candidates {len(extra)}), {sum(s['need_real'] for j in jobs for s in j['shots'])} real q")
    enc = None
    t_dec = t_emb = 0.0
    if jobs:
        ctx = get_context("fork")
        with ctx.Pool(a.workers) as pool:  # forked before CUDA is initialised
            if n_deg_todo:
                te = time.time()
                enc = R.SigLIPImageEncoder(PROJ / "models/google__siglip2-so400m-patch16-384", "cuda:0",
                                           mem_fraction=a.gpu_mem_frac)
                t_emb += time.time() - te
            new_rq: List[dict] = []
            new_di: List[dict] = []
            new_f: List[np.ndarray] = []
            buf: List[dict] = []
            n_done = 0
            td = time.time()

            def flush_emb(final: bool = False) -> None:
                nonlocal buf, t_emb
                while len(buf) >= a.batch or (final and buf):
                    b, buf = buf[: a.batch], buf[a.batch:]
                    te = time.time()
                    e = enc(np.stack([r.pop("u8") for r in b]))
                    t_emb += time.time() - te
                    new_f.append(e.astype(np.float16))
                    new_di.extend(b)

            for res in pool.imap_unordered(_video_job, jobs):
                if res["error"]:
                    print(f"[bank] {res['video_id']}: {res['error']}")
                new_rq.extend(res["real"])
                buf.extend(res["deg"])
                flush_emb()
                n_done += 1
                if n_done % 10 == 0 or n_done == len(jobs):
                    flush_emb(final=True)
                    rq = pd.concat([rq, pd.DataFrame(new_rq, columns=RQ_COLS)], ignore_index=True) if new_rq else rq
                    if new_di:
                        di = pd.concat([di, pd.DataFrame(new_di, columns=DEG_COLS)], ignore_index=True)
                        dfeat = np.concatenate([dfeat] + new_f, axis=0)
                    new_rq, new_di, new_f = [], [], []
                    _save_store(parts, rq, dfeat, di)
                    print(f"[bank] {n_done}/{len(jobs)} videos, deg rows {len(di)}, {time.time() - t0:.0f} s")
                if time.time() - t0 > a.max_minutes * 60:
                    print("[bank] time budget reached; stopping (store flushed)")
                    pool.terminate()
                    break
            flush_emb(final=True)
            if new_rq or new_di:
                rq = pd.concat([rq, pd.DataFrame(new_rq, columns=RQ_COLS)], ignore_index=True) if new_rq else rq
                if new_di:
                    di = pd.concat([di, pd.DataFrame(new_di, columns=DEG_COLS)], ignore_index=True)
                    dfeat = np.concatenate([dfeat] + new_f, axis=0)
                _save_store(parts, rq, dfeat, di)
            t_dec = time.time() - td  # pool wall time (decode/degrade overlapped with embedding)
    # ---- assemble bank: T03 rows (shots_index order), then the append-only store (extra real + degraded)
    rq = rq.drop_duplicates("shot_id", keep="last").set_index("shot_id")
    ex_mask = (di["degradation"] == "none").to_numpy()
    all_ids = idx["shot_id"].tolist() + di.loc[ex_mask, "shot_id"].tolist()
    all_feat = np.concatenate([feat, dfeat[ex_mask]], axis=0)
    stype, smethod = R.shot_types_from_windows(win, all_ids, all_feat)
    print(f"[bank] shot_type via windows {int((smethod == 'window').sum())}, knn {int((smethod == 'knn').sum())}")
    tmap = dict(zip(all_ids, stype.tolist()))
    mmap = dict(zip(all_ids, smethod.tolist()))
    real = pd.DataFrame({"shot_id": idx["shot_id"], "origin": "real", "degradation": "none",
                         "deg_params": json.dumps({"feat": "t03_5frame_mean"}), "shake_amp": 0.0})
    for q in ("q_blur", "q_exposure", "q_noise"):
        real[q] = rq.reindex(real["shot_id"])[q].to_numpy(np.float64)
    dg = di.copy()
    dg["origin"] = np.where(ex_mask, "real", "degraded")
    bank = pd.concat([real, dg], ignore_index=True)
    sid = bank["shot_id"]
    bank["video_id"] = st.loc[sid, "video_id"].to_numpy()
    bank["split"] = st.loc[sid, "split"].to_numpy()
    bank["usable"] = st.loc[sid, "usable"].to_numpy(bool)
    bank["shot_type"] = sid.map(tmap).astype(np.int8)
    bank["shot_type_method"] = sid.map(mmap)
    bank["source_type"] = bank["degradation"].map(R.DEG_SOURCE_TYPE).astype(np.int64)
    mot = st.loc[sid, "motion"].to_numpy(np.float64)
    bank["motion_mag"] = mot
    bank["q_shake"] = mot + bank["shake_amp"].to_numpy(np.float64)
    bank["duration_s"] = (st.loc[sid, "end_s"] - st.loc[sid, "start_s"]).to_numpy()
    n_ex = int(ex_mask.sum())
    real = bank[bank["origin"] == "real"]
    dg = bank[bank["origin"] == "degraded"]
    bank = bank.drop(columns=["shake_amp"])
    bank["q_aesthetic"] = 0.0  # placeholder (no aesthetic model run)
    bank["q_vqa"] = 0.0  # placeholder (no VQA model run)
    bank["motion_dir"] = 0.0
    bank["artist_visible"] = bank["shot_type"].isin([SHOT_TYPES.index(t) for t in R.ARTIST_VISIBLE_TYPES]).astype(np.int8)
    bank.insert(0, "bank_idx", np.arange(len(bank), dtype=np.int64))
    cols = ["bank_idx", "shot_id", "video_id", "split", "origin", "degradation", "deg_params", "shot_type",
            "source_type", "q_blur", "q_shake", "q_exposure", "q_noise", "q_aesthetic", "q_vqa", "motion_mag",
            "motion_dir", "artist_visible", "duration_s", "usable", "shot_type_method"]
    bank = bank[cols]
    bf = np.concatenate([feat.astype(np.float16), dfeat.astype(np.float16)], axis=0)
    assert len(bf) == len(bank) and np.isfinite(bf.astype(np.float32)).all()
    R.save_npy_if_changed(out / "bank_feat.npy", bf, a.force)
    R.save_parquet_if_changed(out / "bank.parquet", bank, a.force)
    print(f"[bank] wrote {len(bank)} rows (real {len(real)} incl. {n_ex} extra mid-frame, degraded {len(dg)}); decode/degrade/embed wall "
          f"{t_dec:.0f} s (of which model load+embed {t_emb:.0f} s)")
    a._timings["bank_pool_wall_s"] = round(t_dec, 1)
    a._timings["bank_embed_s"] = round(t_emb, 1)


# ----------------------------------------------------------------------------------- episodes
def _ep_row(eid, kind, mset, item, split, tier, b0, b1, ep, path, bank_n) -> Dict[str, Any]:
    return {"eid": eid, "kind": kind, "music_set": mset, "music_item": item, "split": split, "tier": tier,
            "b0": int(b0), "b1": int(b1), "n_beats": int(b1 - b0), "n_pool": int(len(ep["pool"])),
            "path": str(path.relative_to(PROJ)), "n_cuts": int(ep["cut"].sum()),
            "shot_valid_frac": float(np.mean(ep["shot"] != IGNORE)), "bank_n_rows": int(bank_n)}


def real_episodes(a: argparse.Namespace, bank: pd.DataFrame) -> List[Dict[str, Any]]:
    rows = []
    real = bank[bank["origin"] == "real"]
    sid2bank = dict(zip(real["shot_id"], real["bank_idx"]))
    deg_by_shot = bank[bank["origin"] == "degraded"].groupby("shot_id")["bank_idx"].apply(list).to_dict()
    by_vid = real.groupby("video_id")["bank_idx"].apply(list).to_dict()
    for sp in sorted((PROJ / "data/r4/seq").glob("*.npz")):
        vid = sp.stem
        ap = PROJ / "data/analysis/e" / f"{vid}.npz"
        jp = PROJ / "data/v1/shots" / f"{vid}.json"
        if not ap.exists() or not jp.exists():
            continue
        split, tier = manifest_info("e", vid)
        if split == "demo_test":
            continue
        with np.load(sp) as z:
            seq = {k: z[k] for k in z.files}
        beats = R.load_analysis(ap)["beats"]
        dur = float(json.loads(jp.read_text())["src"]["duration"])
        vb0, vb1 = R.video_beat_range(beats, dur)
        dis = real.loc[(real["split"] == split) & (real["video_id"] != vid), "bank_idx"].to_numpy()
        ids = seq["shot_ids"]
        for b0, b1 in R.chunk_ranges(vb0, vb1, 256, 192):
            loc = seq["shot" if a.shot_targets == "usable" else "shot_all"][b0:b1]
            pos_sid = [str(ids[k]) for k in dict.fromkeys(loc[loc != IGNORE].tolist())]
            pos = [sid2bank[s] for s in pos_sid if s in sid2bank]
            rng = np.random.default_rng(R.stable_seed("real", vid, b0, a.seed))
            neg = [d for s in pos_sid for d in deg_by_shot.get(s, [])]
            pool = R.build_real_pool(pos, by_vid.get(vid, []), neg, dis, rng, a.pool_size)
            p_of = {int(b): i for i, b in enumerate(pool)}
            shot = np.full(b1 - b0, IGNORE, np.int32)
            for j, k in enumerate(loc):
                if k != IGNORE:
                    bi = sid2bank.get(str(ids[k]))
                    shot[j] = p_of.get(int(bi), IGNORE) if bi is not None else IGNORE
            ep = {"pool": pool.astype(np.int32), "cut": seq["cut"][b0:b1].astype(np.uint8), "shot": shot,
                  "vtrans": seq["vtrans"][b0:b1].astype(np.int16)}
            R.check_episode(ep)
            eid = f"e__{vid}__{b0:05d}"
            path = a.out / "episodes" / f"{eid}.npz"
            a._n_written += R.save_npz_if_changed(path, a.force, **ep)
            rows.append(_ep_row(eid, "real", "e", vid, split, tier, b0, b1, ep, path, len(bank)))
    return rows


def synth_episodes(a: argparse.Namespace, bank: pd.DataFrame, t0: float) -> List[Dict[str, Any]]:
    tracks: Dict[str, List[Tuple[str, Path, str]]] = {"train": [], "val": []}
    for p in sorted((PROJ / "data/analysis/a1").glob("*.npz")):
        split, tier = manifest_info("a1", p.stem)
        if split in tracks:
            tracks[split].append((p.stem, p, tier))
    all_tracks = tracks["train"] + tracks["val"]
    print(f"[synth] A1 tracks: train {len(tracks['train'])}, val {len(tracks['val'])} (demo_test excluded)")
    if not all_tracks:
        return []
    real = bank[bank["origin"] == "real"]
    pools = {sp: real.loc[real["split"] == sp, "bank_idx"].to_numpy() for sp in ("train", "val")}
    btype = bank["shot_type"].to_numpy()
    bblur = bank["q_blur"].fillna(1.0).to_numpy()
    cache: Dict[str, Dict[str, np.ndarray]] = {}
    rows = []
    for i in range(a.n_synth):
        if time.time() - t0 > a.max_minutes * 60:
            print(f"[synth] time budget reached at {i}")
            break
        rng = np.random.default_rng(R.stable_seed("synth", a.seed, i))
        for _ in range(20):
            item, path_a, tier = all_tracks[int(rng.integers(len(all_tracks)))]
            split = manifest_info("a1", item)[0]
            if item not in cache:
                cache[item] = R.load_analysis(path_a)
            ana = cache[item]
            L = int(rng.integers(128, 257))
            nb = len(ana["beats"])
            starts = np.flatnonzero((ana["beat_in_bar"] == 0) & (np.arange(nb) + L <= nb))
            if len(starts) and len(pools[split]) >= 64:
                break
        else:
            print(f"[synth] episode {i}: no eligible track after 20 draws")
            continue
        b0 = int(rng.choice(starts))
        b1 = b0 + L
        n_pool = int(rng.integers(64, 129))
        pool = rng.choice(pools[split], size=min(n_pool, len(pools[split])), replace=False).astype(np.int32)
        cut, shot, vt = R.rule_based_edit(ana["section"][b0:b1], ana["drop_beats"] - b0, btype[pool],
                                          bblur[pool], rng)
        ep = {"pool": pool, "cut": cut, "shot": shot, "vtrans": vt}
        R.check_episode(ep)
        eid = f"s__{a.seed}__{i:05d}"
        path = a.out / "episodes" / f"{eid}.npz"
        a._n_written += R.save_npz_if_changed(path, a.force, **ep)
        rows.append(_ep_row(eid, "synthetic", "a1", item, split, tier, b0, b1, ep, path, len(bank)))
    return rows


def stage_episodes(a: argparse.Namespace, t0: float) -> None:
    bank = pd.read_parquet(a.out / "bank.parquet")
    te = time.time()
    rows = real_episodes(a, bank)
    a._timings["real_episodes_s"] = round(time.time() - te, 1)
    te = time.time()
    rows += synth_episodes(a, bank, t0)
    a._timings["synth_episodes_s"] = round(time.time() - te, 1)
    eps = pd.DataFrame(rows)
    if eps.empty:
        print("[episodes] none built")
        return
    R.save_parquet_if_changed(a.out / "episodes.parquet", eps, a.force)
    # episode files no longer referenced (e.g. the beat grid changed -> new chunk starts) go to trash/, not rm
    keep = {Path(p).name for p in eps["path"]}
    stale = [p for p in sorted((a.out / "episodes").glob("*.npz")) if p.name not in keep]
    if stale:
        tdir = PROJ / "trash" / f"r5_stale_episodes_{time.strftime('%Y%m%d_%H%M%S')}"
        tdir.mkdir(parents=True, exist_ok=True)
        for p in stale:
            os.replace(p, tdir / p.name)
        print(f"[episodes] moved {len(stale)} stale episode files to {tdir.relative_to(PROJ)}")
    a._timings["n_stale_episode_files_moved"] = len(stale)
    summ = {
        "bank_rows": int(len(bank)),
        "bank_by_origin": bank.groupby(["origin", "degradation"]).size().rename("n").reset_index()
        .assign(k=lambda d: d.origin + "/" + d.degradation).set_index("k")["n"].to_dict(),
        "bank_real_by_split": bank[bank.origin == "real"].split.value_counts().to_dict(),
        "bank_shot_type_real": {SHOT_TYPES[int(k)]: int(v) for k, v in
                                bank[bank.origin == "real"].shot_type.value_counts().items()},
        "bank_shot_type_method": bank[bank.origin == "real"].shot_type_method.value_counts().to_dict(),
        "episodes_by_kind_split": eps.groupby(["kind", "split"]).size().rename("n").reset_index()
        .assign(k=lambda d: d.kind + "/" + d.split).set_index("k")["n"].to_dict(),
        "mean_pool": eps.groupby("kind").n_pool.mean().to_dict(),
        "mean_n_beats": eps.groupby("kind").n_beats.mean().to_dict(),
        "cut_rate_per_beat": (eps.groupby("kind").n_cuts.sum() / eps.groupby("kind").n_beats.sum()).to_dict(),
        "mean_shot_valid_frac": eps.groupby("kind").shot_valid_frac.mean().to_dict(),
        "notes": ["q_aesthetic and q_vqa are 0 placeholders", "motion_dir = 0 placeholder",
                  "q_shake: real = T03 motion; degraded = T03 motion + shake_amp param"],
    }
    if (a.out / "summary.json").exists():
        old = json.loads((a.out / "summary.json").read_text())
        summ["timings_s"] = {**old.get("timings_s", {}), **a._timings}
    else:
        summ["timings_s"] = a._timings
    summ["built_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    R.save_json_atomic(a.out / "summary.json", summ)
    print(json.dumps(summ, indent=1, default=str))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["bank", "episodes", "all"], default="all")
    ap.add_argument("--out", type=Path, default=PROJ / "data/r5")
    ap.add_argument("--max-degraded", type=int, default=600, help="train shots to degrade (val: all); -1 = all")
    ap.add_argument("--embed-short", action="store_true",
                    help="also embed the middle frame of T03 'short'/'static' shots (no T03 features) as real rows")
    ap.add_argument("--shot-targets", choices=["usable", "all"], default="usable",
                    help="real-episode shot targets: R4 'shot' (usable shots) or 'shot_all' (any non-black shot "
                         "present in the bank)")
    ap.add_argument("--n-synth", type=int, default=400)
    ap.add_argument("--pool-size", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--gpu-mem-frac", type=float, default=4.5 / 32)
    ap.add_argument("--force", action="store_true",
                    help="rewrite bank/episode files even if identical; the cached SigLIP/degradation store in "
                         "<out>/parts is always reused (move it to trash/ to recompute embeddings)")
    ap.add_argument("--max-minutes", type=float, default=60.0)
    a = ap.parse_args()
    a._timings = {}
    a._n_written = 0
    t0 = time.time()
    if a.stage in ("bank", "all"):
        stage_bank(a, t0)
        a._timings["bank_total_s"] = round(time.time() - t0, 1)
    if a.stage in ("episodes", "all"):
        stage_episodes(a, t0)
    print(f"[r5] episode npz files (re)written: {a._n_written}")
    print(f"[r5] done in {time.time() - t0:.0f} s; timings {a._timings}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
