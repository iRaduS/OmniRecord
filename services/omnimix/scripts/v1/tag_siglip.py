#!/usr/bin/env python
"""SigLIP 2 embeddings + zero-shot tags + captions for the v1 window/shot set (T03).

Incremental and idempotent: windows/shots already present in the index CSVs are skipped;
new ones are appended (atomic tmp+rename, flushed every ``--flush-every`` items).
``tags.csv`` is fully regenerated on every run from the stored window embeddings (cheap).

Window embedding: frames 0, 16, 32 of the 33-frame clip (first/middle/last for other
lengths), SigLIP image features L2-normalised per frame, then averaged (the mean is stored
WITHOUT re-normalisation, so ``scale * <mean, t> + bias`` equals the mean of the per-frame
logits). Shot embedding: up to 5 frames at the centres of 5 equal sub-intervals of
[start_s, end_s], decoded from the source video with the json crop, same pooling.

Zero-shot tags (scores = softmax over the labels of one vocabulary of the mean per-frame
SigLIP logits, prompt-ensembled text embeddings):
* scene = argmax over captions.SCENES, tod = argmax over captions.TIMES.
* camera = argmax over captions.CAMERAS with two rules:
  1. motion < ``--static-motion`` (0.006, windows_base.csv "motion" column) -> "static"
     (camera_score then reports SigLIP's softmax score of "static"; missing motion -> no rule).
  2. "drone" only if p_scene(drone_aerial) >= ``--drone-min`` (0.25); otherwise the best
     non-drone camera is used. If scene == drone_aerial and rule 1 does not apply, camera =
     "drone".
* caption = captions.build_caption(scene, tod, camera, transition_kind).

Preprocessing equals SiglipImageProcessor (PIL bilinear resize to 384x384 squash,
rescale 1/255, normalise mean=std=0.5); done in DataLoader workers as uint8, normalised on GPU.
Vision tower in fp16 (V100), text tower in fp32.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
sys.path.insert(0, str(PROJ / "src"))
from omnimix import captions as C  # noqa: E402

RES = 384
EMB_DIM = 1152
WIN_IDX_COLS = ["row", "window_id", "video_id", "split"]
SHOT_IDX_COLS = ["row", "shot_id", "video_id", "split", "start_s", "end_s", "n_frames_used"]
TAG_COLS = ["window_id", "scene", "scene_score", "tod", "tod_score", "camera", "camera_score", "caption"]


# ----------------------------------------------------------------------------------- I/O helpers
def atomic_write_bytes(path: Path, write_fn) -> None:
    """Write via ``write_fn(tmp_path)`` then ``os.replace`` onto ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    write_fn(tmp)
    os.replace(tmp, path)


def load_store(npy: Path, idx: Path, cols: List[str]) -> Tuple[np.ndarray, pd.DataFrame]:
    """Load an (embeddings, index) pair; repairs a crash between the two renames."""
    if not idx.exists():
        return np.zeros((0, EMB_DIM), np.float16), pd.DataFrame(columns=cols)
    df = pd.read_csv(idx, keep_default_na=False)
    emb = np.load(npy) if npy.exists() else np.zeros((0, EMB_DIM), np.float16)
    if emb.shape[0] > len(df):  # npy written, index not yet: drop the orphan rows
        emb = emb[: len(df)]
    if emb.shape[0] < len(df):
        raise RuntimeError(f"{npy}: {emb.shape[0]} rows < {len(df)} index rows (corrupt store)")
    return emb, df


def save_store(npy: Path, idx: Path, emb: np.ndarray, df: pd.DataFrame) -> None:
    """Atomically save embeddings first, then the index (the index defines what is done)."""
    assert emb.shape[0] == len(df)
    df = df.copy()
    df["row"] = np.arange(len(df))
    atomic_write_bytes(npy, lambda p: np.save(open(p, "wb"), emb.astype(np.float16)))
    atomic_write_bytes(idx, lambda p: df.to_csv(p, index=False))


def read_csv_safe(path: Path) -> pd.DataFrame:
    """Read a CSV that may be appended to concurrently (skips a torn last line)."""
    return pd.read_csv(path, keep_default_na=False, on_bad_lines="skip", dtype=str)


def to_uint8_384(img: Image.Image) -> np.ndarray:
    """PIL bilinear squash-resize to 384x384 (as SiglipImageProcessor, resample=2) -> uint8 HWC."""
    return np.asarray(img.convert("RGB").resize((RES, RES), resample=Image.BILINEAR), dtype=np.uint8)


# ----------------------------------------------------------------------------------- datasets
class WindowFrames(Dataset):
    """Item = (window_id, uint8 [3,384,384,3] or None, error str)."""

    def __init__(self, rows: List[Dict[str, str]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        try:
            want = int(float(r.get("n_frames") or 33))
            with av.open(str(PROJ / r["clip_path"])) as c:
                s = c.streams.video[0]
                s.codec_context.thread_count = 2
                frames = [f.to_image() for f in c.decode(s)]
            n = len(frames)
            if n < want:
                return r["window_id"], None, f"incomplete clip: {n} < {want} frames"
            idx = [0, 16, 32] if n == 33 else [0, n // 2, n - 1]
            return r["window_id"], np.stack([to_uint8_384(frames[k]) for k in idx]), ""
        except Exception as e:  # noqa: BLE001
            return r["window_id"], None, f"{type(e).__name__}: {e}"


def shot_times(start: float, end: float, fps: float, kmax: int) -> List[float]:
    """Centres of k equal sub-intervals of [start, end] (s); k = min(kmax, #frames in shot)."""
    dur = max(end - start, 1e-6)
    k = max(1, min(kmax, int(math.floor(dur * fps))))
    return [start + (i + 0.5) * dur / k for i in range(k)]


class VideoShotFrames(Dataset):
    """Item = one source video: (video_id, [(shot dict, uint8 [k,384,384,3])], error str)."""

    def __init__(self, jobs: List[dict], kmax: int, seek_gap_s: float = 6.0) -> None:
        self.jobs, self.kmax, self.seek_gap_s = jobs, kmax, seek_gap_s

    def __len__(self) -> int:
        return len(self.jobs)

    def __getitem__(self, i: int):
        job = self.jobs[i]
        try:
            fps = float(job["fps"]) or 25.0
            crop = job["crop"]
            targets: List[Tuple[float, int, int]] = []
            per_shot_t = []
            for si, sh in enumerate(job["shots"]):
                ts = shot_times(float(sh["start_s"]), float(sh["end_s"]), fps, self.kmax)
                per_shot_t.append(ts)
                targets += [(t, si, k) for k, t in enumerate(ts)]
            targets.sort()
            imgs: Dict[Tuple[int, int], np.ndarray] = {}
            half = 0.5 / fps
            with av.open(str(PROJ / job["path"])) as c:
                s = c.streams.video[0]
                s.codec_context.thread_count = 2
                tb = s.time_base
                gen, last_t, last_img = None, -1e9, None
                for t, si, k in targets:
                    if last_img is not None and abs(last_t - t) <= half:
                        imgs[(si, k)] = last_img
                        continue
                    if gen is None or t - last_t > self.seek_gap_s or t < last_t:
                        c.seek(int(max(0.0, t - 0.5) / tb), stream=s, backward=True)
                        gen = c.decode(s)
                    got = None
                    for f in gen:
                        if f.time is None:
                            continue
                        last_t = float(f.time)
                        if last_t >= t - half:
                            got = f
                            break
                    if got is None:
                        if last_img is None:
                            raise RuntimeError(f"no frame decoded near t={t:.2f}s")
                        imgs[(si, k)] = last_img
                        continue
                    im = got.to_image()
                    if crop:
                        x, y, w, h = (int(v) for v in crop)
                        im = im.crop((x, y, x + w, y + h))
                    last_img = to_uint8_384(im)
                    imgs[(si, k)] = last_img
            out = []
            for si, sh in enumerate(job["shots"]):
                out.append((sh, np.stack([imgs[(si, k)] for k in range(len(per_shot_t[si]))])))
            return job["video_id"], out, ""
        except Exception as e:  # noqa: BLE001
            return job["video_id"], None, f"{type(e).__name__}: {e}"


def _collate_list(batch):
    return batch


# ----------------------------------------------------------------------------------- model
class SigLIPEncoder:
    """SigLIP 2 with fp16 vision tower and fp32 text tower on one GPU."""

    def __init__(self, model_dir: Path, device: torch.device) -> None:
        from transformers import AutoModel, AutoTokenizer
        self.device = device
        model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, attn_implementation="sdpa")
        model.eval().requires_grad_(False)
        model.vision_model.to(device=device, dtype=torch.float16)
        model.text_model.to(device=device, dtype=torch.float32)
        self.model = model
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.scale = float(model.logit_scale.exp().item())
        self.bias = float(model.logit_bias.item())

    @torch.no_grad()
    def image_emb(self, u8: np.ndarray) -> torch.Tensor:
        """uint8 [B,384,384,3] -> L2-normalised fp32 [B,1152] on CPU."""
        x = torch.from_numpy(u8).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float()
        x = ((x / 255.0 - 0.5) / 0.5).half()
        e = self.model.get_image_features(pixel_values=x).float()
        if not torch.isfinite(e).all():
            raise FloatingPointError("non-finite SigLIP image embedding")
        return torch.nn.functional.normalize(e, dim=-1).cpu()

    @torch.no_grad()
    def label_emb(self, vocab) -> torch.Tensor:
        """Prompt-ensembled text embeddings [n_labels,1152] fp32 (normalise, mean, renormalise)."""
        out = []
        for _, (_, prompts) in vocab.items():
            t = self.tok(prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            e = self.model.get_text_features(input_ids=t.input_ids.to(self.device)).float()
            e = torch.nn.functional.normalize(e, dim=-1).mean(0)
            out.append(torch.nn.functional.normalize(e, dim=0))
        e = torch.stack(out).cpu()
        assert torch.isfinite(e).all()
        return e


# ----------------------------------------------------------------------------------- tagging
def tag_windows(emb: np.ndarray, idx: pd.DataFrame, base: pd.DataFrame, lab: Dict[str, torch.Tensor],
                scale: float, bias: float, static_motion: float, drone_min: float) -> pd.DataFrame:
    """Zero-shot tags + caption for every stored window that is still in windows_base.csv."""
    meta = base.drop_duplicates("window_id", keep="last").set_index("window_id")
    keep = idx["window_id"].isin(meta.index).to_numpy()
    e = torch.from_numpy(emb[keep].astype(np.float32))
    ids = idx["window_id"].to_numpy()[keep]
    probs = {k: torch.softmax(e @ v.T * scale + bias, dim=-1).numpy() for k, v in lab.items()}
    scenes, times, cams = list(C.SCENES), list(C.TIMES), list(C.CAMERAS)
    i_drone_scene, i_drone_cam, i_static = scenes.index("drone_aerial"), cams.index("drone"), cams.index("static")
    rows = []
    for j, wid in enumerate(ids):
        ps, pt, pc = probs["scene"][j], probs["tod"][j], probs["camera"][j]
        si, ti = int(ps.argmax()), int(pt.argmax())
        m = meta.loc[wid]
        try:
            motion = float(m.get("motion", "nan"))
        except ValueError:
            motion = float("nan")
        if motion == motion and motion < static_motion:
            ci = i_static
        elif si == i_drone_scene:
            ci = i_drone_cam
        else:
            pc2 = pc.copy()
            if ps[i_drone_scene] < drone_min:
                pc2[i_drone_cam] = -1.0
            ci = int(pc2.argmax())
        kind = (m.get("transition_kind", "") or "").strip()
        if kind not in C.TRANSITIONS:
            kind = ""
        rows.append({"window_id": wid, "scene": scenes[si], "scene_score": round(float(ps[si]), 4),
                     "tod": times[ti], "tod_score": round(float(pt[ti]), 4),
                     "camera": cams[ci], "camera_score": round(float(pc[ci]), 4),
                     "caption": C.build_caption(scenes[si], times[ti], cams[ci], kind)})
    return pd.DataFrame(rows, columns=TAG_COLS)


# ----------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=PROJ / "data/v1", help="holds windows_base.csv and shots/")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: <data-dir> (siglip/ + tags.csv)")
    ap.add_argument("--model", type=Path, default=PROJ / "models/google__siglip2-so400m-patch16-384")
    ap.add_argument("--batch-images", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shot-frames", type=int, default=5)
    ap.add_argument("--static-motion", type=float, default=0.006)
    ap.add_argument("--drone-min", type=float, default=0.25)
    ap.add_argument("--flush-every", type=int, default=1024, help="windows (or 20x fewer videos) per flush")
    ap.add_argument("--no-shots", action="store_true")
    ap.add_argument("--summary-json", type=Path, default=PROJ / "results/T03/tag_siglip_last_run.json")
    args = ap.parse_args()
    out = args.out_dir or args.data_dir
    sdir = out / "siglip"
    w_npy, w_idx = sdir / "windows.npy", sdir / "windows_index.csv"
    s_npy, s_idx = sdir / "shots.npy", sdir / "shots_index.csv"
    torch.manual_seed(0)
    dev = torch.device("cuda:0")
    t_all = time.time()
    summ: dict = {"data_dir": str(args.data_dir), "out_dir": str(out)}

    # ---- pending windows
    base_csv = args.data_dir / "windows_base.csv"
    base = read_csv_safe(base_csv) if base_csv.exists() else pd.DataFrame(columns=["window_id", "clip_path"])
    base = base[(base["window_id"] != "") & (base["clip_path"] != "")]
    wemb, widx = load_store(w_npy, w_idx, WIN_IDX_COLS)
    done_w = set(widx["window_id"])
    pend = [r for r in base.drop_duplicates("window_id", keep="last").to_dict("records")
            if r["window_id"] not in done_w and (PROJ / r["clip_path"]).is_file()]
    # ---- pending shots
    jobs, n_shots_pending = [], 0
    s_emb, s_df = load_store(s_npy, s_idx, SHOT_IDX_COLS)
    done_s = set(s_df["shot_id"])
    sh_dir = args.data_dir / "shots"
    if not args.no_shots and sh_dir.is_dir():
        for jp in sorted(sh_dir.glob("*.json")):
            try:
                j = json.loads(jp.read_text())
            except Exception as e:  # noqa: BLE001  (file being written)
                print(f"[shots] skip unreadable {jp.name}: {e}")
                continue
            if j.get("skipped") or j.get("done") is False:  # skipped video, or shot list still being written
                continue
            todo = [s for s in j.get("shots", []) if s.get("usable") and s["shot_id"] not in done_s]
            if not todo:
                continue
            src = j["src"]
            jobs.append({"video_id": j["video_id"], "split": j.get("split", ""), "path": src["path"],
                         "fps": src.get("fps", 25.0), "crop": j.get("crop"), "shots": todo})
            n_shots_pending += len(todo)
    print(f"[plan] windows: {len(widx)} done, {len(pend)} pending | shots: {len(s_df)} done, "
          f"{n_shots_pending} pending in {len(jobs)} videos")

    enc = SigLIPEncoder(args.model, dev)
    lab = {"scene": enc.label_emb(C.SCENES), "tod": enc.label_emb(C.TIMES), "camera": enc.label_emb(C.CAMERAS)}
    torch.cuda.reset_peak_memory_stats(dev)

    # ---- windows
    t0, n_new_w, errs_w = time.time(), 0, []
    if pend:
        dl = DataLoader(WindowFrames(pend), batch_size=max(1, args.batch_images // 3), num_workers=args.workers,
                        collate_fn=_collate_list, prefetch_factor=4 if args.workers else None)
        meta = {r["window_id"]: r for r in pend}
        new_e, new_rows = [], []
        for batch in dl:
            ok = [(w, a) for w, a, err in batch if a is not None]
            errs_w += [(w, err) for w, a, err in batch if a is None]
            if ok:
                e = enc.image_emb(np.concatenate([a for _, a in ok])).view(len(ok), 3, -1).mean(1)
                new_e.append(e.numpy().astype(np.float16))
                new_rows += [{"window_id": w, "video_id": meta[w]["video_id"], "split": meta[w]["split"]} for w, _ in ok]
            if len(new_rows) >= args.flush_every:
                wemb = np.concatenate([wemb] + new_e)
                widx = pd.concat([widx, pd.DataFrame(new_rows)], ignore_index=True)
                save_store(w_npy, w_idx, wemb, widx)
                n_new_w += len(new_rows)
                print(f"[windows] {len(widx)} stored ({n_new_w / (time.time() - t0):.1f} win/s)")
                new_e, new_rows = [], []
        if new_rows:
            wemb = np.concatenate([wemb] + new_e)
            widx = pd.concat([widx, pd.DataFrame(new_rows)], ignore_index=True)
            save_store(w_npy, w_idx, wemb, widx)
            n_new_w += len(new_rows)
    dt_w = time.time() - t0
    for w, err in errs_w[:10]:
        print(f"[windows] skipped {w}: {err}")
    summ["windows"] = {"new": n_new_w, "total_stored": len(widx), "skipped_errors": len(errs_w),
                       "seconds": round(dt_w, 2), "win_per_s": round(n_new_w / dt_w, 2) if n_new_w else None}

    # ---- shots
    t1, n_new_s, n_frames_s, errs_s = time.time(), 0, 0, []
    if jobs:
        dl = DataLoader(VideoShotFrames(jobs, args.shot_frames), batch_size=1, num_workers=min(args.workers, len(jobs)),
                        collate_fn=_collate_list, prefetch_factor=2)
        vmeta = {j["video_id"]: j for j in jobs}
        new_e, new_rows, n_vid = [], [], 0
        for [(vid, items, err)] in dl:
            if items is None:
                errs_s.append((vid, err))
                continue
            allf = np.concatenate([a for _, a in items])
            embs = torch.cat([enc.image_emb(allf[i:i + args.batch_images])
                              for i in range(0, len(allf), args.batch_images)])
            o = 0
            for sh, a in items:
                k = len(a)
                new_e.append(embs[o:o + k].mean(0, keepdim=True).numpy().astype(np.float16))
                o += k
                n_frames_s += k
                new_rows.append({"shot_id": sh["shot_id"], "video_id": vid, "split": vmeta[vid]["split"],
                                 "start_s": sh["start_s"], "end_s": sh["end_s"], "n_frames_used": k})
            n_vid += 1
            if n_vid % max(1, args.flush_every // 20) == 0:
                s_emb = np.concatenate([s_emb] + new_e)
                s_df = pd.concat([s_df, pd.DataFrame(new_rows)], ignore_index=True)
                save_store(s_npy, s_idx, s_emb, s_df)
                n_new_s += len(new_rows)
                print(f"[shots] {len(s_df)} stored ({n_vid}/{len(jobs)} videos)")
                new_e, new_rows = [], []
        if new_rows:
            s_emb = np.concatenate([s_emb] + new_e)
            s_df = pd.concat([s_df, pd.DataFrame(new_rows)], ignore_index=True)
            save_store(s_npy, s_idx, s_emb, s_df)
            n_new_s += len(new_rows)
    for v, err in errs_s[:10]:
        print(f"[shots] skipped video {v}: {err}")
    dt_s = time.time() - t1
    summ["shots"] = {"new": n_new_s, "frames": n_frames_s, "total_stored": len(s_df),
                     "videos_failed": len(errs_s), "seconds": round(dt_s, 2)}

    # ---- tags (regenerated from all stored window embeddings)
    tags = tag_windows(wemb, widx, base, lab, enc.scale, enc.bias, args.static_motion, args.drone_min)
    atomic_write_bytes(out / "tags.csv", lambda p: tags.to_csv(p, index=False))
    hist = Counter(tags["caption"])
    summ["tags"] = {"n": len(tags), "unique_captions": len(hist),
                    "scene_counts": dict(Counter(tags["scene"])), "tod_counts": dict(Counter(tags["tod"])),
                    "camera_counts": dict(Counter(tags["camera"])), "top10": hist.most_common(10)}
    summ["peak_gpu_mem_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 3)
    summ["finite_check"] = bool(np.isfinite(wemb.astype(np.float32)).all() and np.isfinite(s_emb.astype(np.float32)).all())
    summ["total_seconds"] = round(time.time() - t_all, 1)
    print(f"[done] windows stored {len(widx)} (+{n_new_w}, {summ['windows']['win_per_s']} win/s), "
          f"shots stored {len(s_df)} (+{n_new_s}), tags {len(tags)}, unique captions {len(hist)}, "
          f"peak GPU {summ['peak_gpu_mem_gib']} GiB, finite={summ['finite_check']}")
    print(f"[tags] scenes {summ['tags']['scene_counts']} | tod {summ['tags']['tod_counts']} | "
          f"camera {summ['tags']['camera_counts']}")
    for cap, n in hist.most_common(10):
        print(f"  {n:6d}  {cap}")
    atomic_write_bytes(args.summary_json, lambda p: Path(p).write_text(json.dumps(summ, indent=1, ensure_ascii=False)))
    return 0 if summ["finite_check"] else 1


if __name__ == "__main__":
    sys.exit(main())
