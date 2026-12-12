"""Music and shot analysis for the render pipeline.

Music: T04's analyser (``omnimix.data.music_analysis``: decode + frame features + key + LUFS on the CPU, Beat This!
beats/downbeats and MERT-v2 per-beat features on the GPU) -> one npz per master in the T04 layout
``cache/pipeline/analysis/<set>/<stem>.npz`` (``<set>`` = ``m`` with MERT, ``m_nomert`` with zero MERT features, used
by the rules planner on CPU-only runs). Cached by file name + size.

Shots: per clip proxy, hard cuts from grey-histogram / pixel differences, shots split into candidate segments of at
most ``max_seg_s`` s; per segment the R5 quality features (``r4_r5.quality_features``: q_blur, q_exposure, q_noise),
camera shake and global motion from phase correlation, SigLIP 2 so400m features (mean of 3 L2-normalised frames, T03
preprocessing) and SigLIP zero-shot tags (scene / time of day / camera, ``captions`` vocabulary) -> shot type and the
video-bridge caption.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from omnimix.pipeline.common import CACHE, FPS, PROJ, RunLog, atomic_replace, run
from omnimix.tempo import track_bpm

BEAT_CKPT = PROJ / "models/teamup-tech__Beat-This-weights/final0.ckpt"
MERT_DIR = PROJ / "models/m-a-p__MERT-v2-FullSong"
SIGLIP_DIR = PROJ / "models/google__siglip2-so400m-patch16-384"
SHOT_CACHE_V = "v1"
AUDIO_EXT = (".mp3", ".flac", ".wav", ".m4a", ".ogg", ".aac")
# captions.SCENES key -> core.SHOT_TYPES index (crowd, drone, stage_wide, stage_close, artist_close, dj_booth,
# lights_pyro, other)
SCENE_TO_SHOT = {"crowd": 0, "drone_aerial": 1, "stage": 2, "closeup_performer": 4, "dj_booth": 5, "pyro": 6,
                 "lasers_lights": 6, "confetti": 6}


# ============================================================================== music
def list_masters(masters_dir: Path) -> List[Path]:
    files = sorted(p for p in Path(masters_dir).iterdir() if p.suffix.lower() in AUDIO_EXT and p.is_file())
    if not files:
        raise FileNotFoundError(f"no audio masters in {masters_dir}")
    return files


def analyze_masters(files: Sequence[Path], device: str, use_mert: bool, log: RunLog) -> List[Dict[str, Any]]:
    """Analyse (or load from cache) every master. Returns [{id, audio, npz, bpm, key_idx, duration_s}]."""
    from omnimix.data import music_analysis as ma
    set_name = "m" if use_mert else "m_nomert"
    root = CACHE / "analysis"
    (root / set_name).mkdir(parents=True, exist_ok=True)
    beat = mert = None
    out = []
    for f in files:
        st = Path(f).stat()
        item = f"{Path(f).stem}_{hashlib.md5(f'{Path(f).name}|{st.st_size}'.encode()).hexdigest()[:8]}"
        npz = root / set_name / f"{item}.npz"
        if not npz.exists():
            if beat is None:
                beat = ma.BeatTracker(str(BEAT_CKPT), device=device, float16=device.startswith("cuda"))
                if use_mert:
                    mert = ma.MertEncoder(str(MERT_DIR), device=device)
            res = ma.cpu_features(str(f), need_mert_audio=use_mert)
            b, d = beat(res.pop("spect"))
            frames = mert(res.pop("y24")) if mert is not None else None
            res.pop("y24", None)
            z = ma.assemble(str(f), res, b, d, frames, keep_frames=False)
            if mert is None:
                z["mert"] = np.zeros((len(z["beats"]), 1024), np.float16)
            errs = ma.check_npz(z)
            if errs:
                raise ValueError(f"analysis of {f}: {errs}")
            tmp = npz.with_name(f"{item}.tmp{np.random.randint(1e9)}.npz")
            ma.write_npz(tmp, z)
            atomic_replace(tmp, npz)
            log.info(f"music analysis {Path(f).name}: bpm {track_bpm(z['beats'], float(z['bpm'])):.2f}, {len(z['beats'])} beats, "
                     f"key {int(z['key_idx'])}, {len(z['drop_beats'])} drops")
        z = np.load(npz)
        out.append({"id": item, "name": Path(f).stem, "audio": str(f), "npz": str(npz), "bpm": track_bpm(z["beats"], float(z["bpm"])), "bpm_median": float(z["bpm"]),
                    "key_idx": int(z["key_idx"]), "duration_s": float(z["duration_s"]), "n_beats": len(z["beats"])})
    del beat, mert
    _free_cuda()
    return out


def _free_cuda() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


# ============================================================================== shots
def read_frames(path: str, w: int, h: int, start_s: float = 0.0, n: Optional[int] = None, fps: int = FPS,
                gray: bool = False, speed: float = 1.0) -> np.ndarray:
    """Decode frames (uint8 (n, h, w, 3) or (n, h, w) grey) at ``fps`` from ``start_s`` (accurate seek);
    ``speed`` < 1 = slow motion (each source second spans 1/speed output seconds)."""
    vf = []
    if abs(speed - 1.0) > 1e-3:
        vf.append(f"setpts={1.0 / speed:.6f}*PTS")
    vf += [f"fps={fps}", f"scale={w}:{h}:flags=area"]
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if start_s > 0:
        cmd += ["-ss", f"{start_s:.4f}"]
    cmd += ["-i", path, "-vf", ",".join(vf)]
    if n is not None:
        cmd += ["-frames:v", str(int(n))]
    cmd += ["-f", "rawvideo", "-pix_fmt", "gray" if gray else "rgb24", "-"]
    buf = run(cmd, timeout=1800).stdout
    c = 1 if gray else 3
    k = len(buf) // (w * h * c)
    a = np.frombuffer(buf[: k * w * h * c], np.uint8)
    return a.reshape(k, h, w) if gray else a.reshape(k, h, w, 3)


def detect_shots(gray: np.ndarray, thr: float = 0.35, min_len: int = 12) -> List[Tuple[int, int]]:
    """Hard cuts from 32-bin grey-histogram L1 distance + mean abs pixel difference; returns [(f0, f1)) frames."""
    n = len(gray)
    if n < 2:
        return [(0, n)]
    h = np.stack([np.bincount((g >> 3).ravel(), minlength=32) for g in gray]).astype(np.float64)
    h /= h.sum(1, keepdims=True)
    dh = 0.5 * np.abs(np.diff(h, axis=0)).sum(1)
    dp = np.abs(np.diff(gray.astype(np.float32), axis=0)).mean((1, 2)) / 255.0
    score = dh + 2.0 * dp
    med = np.array([np.median(score[max(0, i - 12): i + 12]) for i in range(len(score))])
    cuts = [i + 1 for i in range(len(score)) if score[i] > max(thr, 4.0 * med[i] + 0.1)]
    bounds, last = [0], 0
    for c in cuts:
        if c - last >= min_len and n - c >= min_len:
            bounds.append(c)
            last = c
    bounds.append(n)
    return list(zip(bounds[:-1], bounds[1:]))


def global_motion(gray: np.ndarray) -> np.ndarray:
    """(n-1, 2) frame-to-frame translation (px at the analysis width) by phase correlation."""
    import cv2
    win = cv2.createHanningWindow(gray.shape[1:][::-1], cv2.CV_64F)
    out = []
    for a, b in zip(gray[:-1], gray[1:]):
        (dx, dy), _ = cv2.phaseCorrelate(a.astype(np.float64), b.astype(np.float64), win)
        out.append((dx, dy))
    return np.asarray(out, np.float64).reshape(-1, 2)


class SigLIP:
    """SigLIP 2 so400m: fp16 vision tower, fp32 text tower (T03 ``tag_siglip.SigLIPEncoder`` conventions)."""

    def __init__(self, device: str) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        m = AutoModel.from_pretrained(str(SIGLIP_DIR), dtype=torch.float32, attn_implementation="sdpa")
        m.eval().requires_grad_(False)
        vdt = torch.float16 if device.startswith("cuda") else torch.float32
        m.vision_model.to(device=device, dtype=vdt)
        m.text_model.to(device=device, dtype=torch.float32)
        self.m, self.tok, self.device, self.vdt = m, AutoTokenizer.from_pretrained(str(SIGLIP_DIR)), device, vdt

    def image(self, u8: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(u8)).to(self.device).permute(0, 3, 1, 2).float()
            x = ((x / 255.0 - 0.5) / 0.5).to(self.vdt)
            e = self.m.vision_model(pixel_values=x).pooler_output.float()
            if not torch.isfinite(e).all():
                raise FloatingPointError("non-finite SigLIP embedding")
            return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()

    def labels(self, vocab) -> np.ndarray:
        import torch
        out = []
        with torch.no_grad():
            for _, (_, prompts) in vocab.items():
                t = self.tok(prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
                e = self.m.get_text_features(input_ids=t.input_ids.to(self.device)).float()
                e = torch.nn.functional.normalize(e, dim=-1).mean(0)
                out.append(torch.nn.functional.normalize(e, dim=0))
        return torch.stack(out).cpu().numpy()


def analyze_shots(clips: Sequence[Any], sync: Dict[str, Any], device: str, log: RunLog, max_seg_s: float = 8.0,
                  edge_s: float = 0.2) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Candidate segments of every clip -> (rows of the shot table, (N, 1152) float32 SigLIP features).

    ``sync`` maps clip id -> SyncResult-like object (``anchored``, ``offset_s``, ``track`` = analysis item id of the master).
    """
    from omnimix import captions
    from omnimix.data.datasets import track_int
    from omnimix.data.r4_r5 import quality_features, to_siglip_u8
    sig = None
    try:
        sig = SigLIP(device)
        lab = {k: sig.labels(v) for k, v in (("scene", captions.SCENES), ("tod", captions.TIMES),
                                              ("camera", captions.CAMERAS))}
    except Exception as e:  # noqa: BLE001 - fall back to zero features + "other"
        log.warn(f"SigLIP 2 unavailable ({type(e).__name__}: {e}); shot features = 0, tags = defaults"[:300])
        lab = {}
    scene_keys, tod_keys, cam_keys = list(captions.SCENES), list(captions.TIMES), list(captions.CAMERAS)
    rows: List[Dict[str, Any]] = []
    feats: List[np.ndarray] = []
    aw, ah = 160, 88
    sdir = CACHE / "shots"
    sdir.mkdir(parents=True, exist_ok=True)
    for c in clips:
        cj, cf_ = sdir / f"{Path(c.proxy).stem}_{SHOT_CACHE_V}{'' if sig else '_nosig'}.json", None
        cf_ = cj.with_suffix(".npy")
        if cj.exists() and cf_.exists():
            crow, cfeat = json.loads(cj.read_text()), np.load(cf_)
            for row, f in zip(crow, cfeat):
                _apply_sync(row, sync.get(c.id), track_int)
                rows.append(row)
                feats.append(f)
            continue
        n_before = len(rows)
        gray = read_frames(c.proxy, aw, ah, gray=True)
        n = len(gray)
        if n < 12:
            log.warn(f"shots: clip {c.id} too short ({n} frames), skipped")
            continue
        mv = global_motion(gray)
        for (f0, f1) in detect_shots(gray):
            e = int(round(edge_s * FPS))
            u0, u1 = f0 + (e if f0 > 0 else 0), f1 - (e if f1 < n else 0)
            if u1 - u0 < 12:
                continue
            nseg = int(np.ceil((u1 - u0) / (max_seg_s * FPS)))
            edges = np.linspace(u0, u1, nseg + 1).round().astype(int)
            for s0, s1 in zip(edges[:-1], edges[1:]):
                idx = [s0, (s0 + s1) // 2, s1 - 1]
                imgs = [read_frames(c.proxy, 640, 352, start_s=i / FPS, n=1)[0] for i in idx]
                q = [quality_features(im) for im in imgs]
                m = mv[s0:max(s0 + 1, s1 - 1)]
                jitter = m - np.stack([np.convolve(m[:, k], np.ones(9) / 9, mode="same") for k in range(2)], 1)
                row: Dict[str, Any] = {
                    "shot_id": f"{c.id}@{s0 / FPS:.2f}", "clip": c.id, "path": c.path, "proxy": c.proxy,
                    "src_in_s": round(s0 / FPS, 4), "src_out_s": round(s1 / FPS, 4),
                    "q_blur": float(np.mean([x["q_blur"] for x in q])),
                    "q_shake": float(min(1.0, np.sqrt((jitter ** 2).sum(1)).mean() / 4.0)),
                    "q_exposure": float(np.mean([x["q_exposure"] for x in q])),
                    "q_noise": float(np.mean([x["q_noise"] for x in q])), "q_aesthetic": 0.0, "q_vqa": 0.0,
                    "motion_mag": float(min(1.0, np.sqrt((m ** 2).sum(1)).mean() / 8.0)),
                    "motion_dir": float(np.arctan2(m[:, 1].mean(), m[:, 0].mean()) / np.pi),
                    "artist_visible": 0.0, "anchored": False, "track_id": -1, "t_start": 0.0, "t_end": 0.0,
                    "shot_type": 7, "source_type": 3, "scene": "crowd", "tod": "night", "camera": "handheld"}
                if sig is not None:
                    emb = sig.image(np.stack([to_siglip_u8(im) for im in imgs]))
                    f = emb.mean(0)
                    f = f / max(np.linalg.norm(f), 1e-8)
                    probs = {k: _softmax(emb @ lab[k].T * 10.0).mean(0) for k in lab}
                    row["scene"] = scene_keys[int(probs["scene"].argmax())]
                    row["tod"] = tod_keys[int(probs["tod"].argmax())]
                    row["camera"] = cam_keys[int(probs["camera"].argmax())]
                    row["shot_type"] = SCENE_TO_SHOT.get(row["scene"], 7)
                    row["source_type"] = 1 if row["scene"] == "drone_aerial" or row["camera"] == "drone" else 3
                    row["artist_visible"] = float(sum(probs["scene"][scene_keys.index(k)]
                                                      for k in ("closeup_performer", "dj_booth") if k in scene_keys))
                else:
                    f = np.zeros(1152, np.float32)
                rows.append(row)
                feats.append(np.asarray(f, np.float32))
        tmp = cj.with_suffix(f".tmp{np.random.randint(1e9)}")
        tmp.write_text(json.dumps(rows[n_before:]))
        atomic_replace(tmp, cj)
        tmpn = cf_.with_name(cf_.stem + f".tmp{np.random.randint(1e9)}.npy")
        np.save(tmpn, np.stack(feats[n_before:]) if len(rows) > n_before else np.zeros((0, 1152), np.float32))
        atomic_replace(tmpn, cf_)
        for row in rows[n_before:]:
            _apply_sync(row, sync.get(c.id), track_int)
    del sig
    _free_cuda()
    log.info(f"shots: {len(rows)} candidate segments from {len(clips)} clips "
             f"({sum(r['anchored'] for r in rows)} anchored)")
    return rows, (np.stack(feats) if feats else np.zeros((0, 1152), np.float32))


def _apply_sync(row: Dict[str, Any], s: Any, track_int) -> None:
    """Mark a segment anchored (track id + synced span in master seconds) if its clip is confidently synced."""
    if s is not None and getattr(s, "anchored", False) and getattr(s, "track", None):
        row.update(anchored=True, track_id=track_int(s.track), t_start=round(s.offset_s + row["src_in_s"], 4),
                   t_end=round(s.offset_s + row["src_out_s"], 4), source_type=0)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)
