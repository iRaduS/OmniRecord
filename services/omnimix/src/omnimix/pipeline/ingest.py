"""Ingest: ffprobe every event clip, normalise it to a 1280x704 / 24 fps CFR proxy (rotation applied by
ffmpeg's autorotate, cover-scaled and centre-cropped) and extract its camera audio (mono 22.05 kHz) for sync.

Proxies live in ``cache/pipeline/clips/`` keyed by file name + size + mtime, so ablation renders share them.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

from omnimix.pipeline.common import CACHE, FPS, OUT_H, OUT_W, RunLog, atomic_replace, ffprobe, run

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi")
SYNC_SR = 22050


@dataclass
class ClipInfo:
    """One ingested clip. Times in s; ``proxy`` is the normalised video, ``audio`` the camera audio wav."""
    id: str
    path: str
    proxy: str
    audio: Optional[str]
    width: int
    height: int
    rotation: int
    fps: float
    duration: float
    has_audio: bool

    def to_json(self) -> dict:
        return asdict(self)


def _key(p: Path) -> str:
    st = p.stat()
    return hashlib.md5(f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:10]


def _one(p: Path, cache: Path, threads: int) -> ClipInfo:
    info = ffprobe(p)
    if not info["has_video"]:
        raise ValueError(f"{p.name}: no video stream")
    k = _key(p)
    proxy = cache / f"{p.stem}_{k}.mp4"
    if not proxy.exists():
        tmp = proxy.with_suffix(f".tmp{abs(hash(str(proxy))) % 10**6}.mp4")
        vf = (f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase:flags=bicubic,"
              f"crop={OUT_W}:{OUT_H},fps={FPS},setsar=1,format=yuv420p")
        run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(p), "-vf", vf, "-an", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "16", "-g", "24", "-threads", str(threads), str(tmp)], timeout=1800)
        atomic_replace(tmp, proxy)
    audio = None
    if info["has_audio"]:
        wav = cache / f"{p.stem}_{k}.wav"
        if not wav.exists():
            tmp = wav.with_suffix(f".tmp{abs(hash(str(wav))) % 10**6}.wav")
            run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(p), "-vn", "-ac", "1", "-ar", str(SYNC_SR),
                 "-c:a", "pcm_s16le", str(tmp)], timeout=600)
            atomic_replace(tmp, wav)
        audio = str(wav)
    pinfo = ffprobe(proxy)
    return ClipInfo(id=p.stem, path=str(p), proxy=str(proxy), audio=audio, width=info["width"],
                    height=info["height"], rotation=info["rotation"], fps=round(info["fps"], 3),
                    duration=float(pinfo["video_duration"] or pinfo["duration"]), has_audio=info["has_audio"])


def ingest(clips_dir: Path, log: RunLog, workers: int = 6, threads: int = 4) -> List[ClipInfo]:
    """Normalise every video in ``clips_dir`` (sorted by name); unreadable clips are skipped with a warning."""
    files = sorted(p for p in Path(clips_dir).iterdir() if p.suffix.lower() in VIDEO_EXT and p.is_file())
    if not files:
        raise FileNotFoundError(f"no video clips in {clips_dir}")
    cache = CACHE / "clips"
    cache.mkdir(parents=True, exist_ok=True)
    out: List[ClipInfo] = []
    with cf.ThreadPoolExecutor(max(1, workers)) as ex:
        futs = {ex.submit(_one, p, cache, threads): p for p in files}
        for f in cf.as_completed(futs):
            try:
                out.append(f.result())
            except Exception as e:  # noqa: BLE001 - one bad clip must not stop the render
                log.warn(f"ingest: skipped {futs[f].name}: {type(e).__name__}: {e}"[:300])
    out.sort(key=lambda c: c.id)
    rot = sum(c.rotation != 0 for c in out)
    portrait = sum((c.height > c.width) != (c.rotation in (90, 270)) for c in out)
    log.info(f"ingest: {len(out)}/{len(files)} clips, {sum(c.duration for c in out):.1f} s total, "
             f"{sum(c.has_audio for c in out)} with audio, {rot} rotated, {portrait} portrait (centre-cropped)")
    return out
