"""Shared helpers of the ``omnimix`` render pipeline: paths, run log with warnings, stage timer, ffprobe.

Output format of the pipeline (ARCHITECTURE section 7): 1280x704, 24 fps, H.264 CRF 18 + AAC 320 kbit/s.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

PROJ = Path(os.environ.get("PROJ", "/cluster/vol1/radutv/omni_records"))
CACHE = Path(os.environ.get("OMNIMIX_CACHE", str(PROJ / "cache" / "pipeline")))   # shared by renders
OUT_W, OUT_H, FPS = 1280, 704, 24
SR = 44100                     # mix sample rate (Hz)
TARGET_LUFS = -14.0            # EBU R128 integrated loudness of the final mix (LUFS)


class RunLog:
    """Line log to ``log.txt`` (and stderr) + collected warnings + per-stage wall times (s)."""

    def __init__(self, path: Optional[Path] = None, echo: bool = True) -> None:
        self.path, self.echo = path, echo
        self.warnings: List[str] = []
        self.timing: Dict[str, float] = {}
        self._fh = open(path, "a", encoding="utf-8") if path else None

    def info(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} INFO {msg}"
        if self._fh:
            self._fh.write(line + "\n")
            self._fh.flush()
        if self.echo:
            print(line, file=sys.stderr, flush=True)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        line = f"{time.strftime('%H:%M:%S')} WARNING {msg}"
        if self._fh:
            self._fh.write(line + "\n")
            self._fh.flush()
        print(line, file=sys.stderr, flush=True)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time a stage (s, wall clock); times of repeated names add up."""
        t0 = time.time()
        self.info(f"stage {name} ...")
        try:
            yield
        finally:
            dt = time.time() - t0
            self.timing[name] = round(self.timing.get(name, 0.0) + dt, 2)
            self.info(f"stage {name} done in {dt:.1f} s")

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def run(cmd: List[str], timeout: float = 3600, check: bool = True, **kw: Any) -> subprocess.CompletedProcess:
    """Run a command (no shell), capture output; raise with the stderr tail on failure."""
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, **kw)
    if check and p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed rc={p.returncode}: {p.stderr.decode(errors='replace')[-800:]}")
    return p


def ffprobe(path: Path | str) -> Dict[str, Any]:
    """Stream summary: width, height, rotation (deg), fps, duration (s), has_audio, has_video, nb_frames."""
    p = run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], timeout=120)
    d = json.loads(p.stdout or b"{}")
    out: Dict[str, Any] = {"has_video": False, "has_audio": False, "width": 0, "height": 0, "rotation": 0,
                           "fps": 0.0, "duration": float(d.get("format", {}).get("duration", 0) or 0),
                           "video_start": None, "audio_start": None, "video_duration": None,
                           "audio_duration": None, "nb_frames": None}
    for s in d.get("streams", []):
        if s.get("codec_type") == "video" and not out["has_video"]:
            out["has_video"] = True
            out["width"], out["height"] = int(s.get("width", 0)), int(s.get("height", 0))
            rot = s.get("tags", {}).get("rotate")
            for sd in s.get("side_data_list", []) or []:
                if "rotation" in sd:
                    rot = sd["rotation"]
            out["rotation"] = int(float(rot)) % 360 if rot is not None else 0
            num, den = (s.get("avg_frame_rate") or "0/1").split("/")
            out["fps"] = float(num) / float(den) if float(den) else 0.0
            out["video_start"] = float(s.get("start_time", 0) or 0)
            out["video_duration"] = float(s["duration"]) if s.get("duration") else None
            out["nb_frames"] = int(s["nb_frames"]) if s.get("nb_frames") else None
            out["codec_video"] = s.get("codec_name")
        elif s.get("codec_type") == "audio" and not out["has_audio"]:
            out["has_audio"] = True
            out["audio_start"] = float(s.get("start_time", 0) or 0)
            out["audio_duration"] = float(s["duration"]) if s.get("duration") else None
            out["codec_audio"] = s.get("codec_name")
            out["audio_bitrate"] = int(s["bit_rate"]) if s.get("bit_rate") else None
    return out


def atomic_replace(tmp: Path, final: Path) -> None:
    """Rename ``tmp`` to ``final`` (same directory; safe when several renders share a cache)."""
    os.replace(tmp, final)


def to_jsonable(x: Any) -> Any:
    """numpy scalars/arrays -> python (for json.dumps)."""
    import numpy as np
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x
