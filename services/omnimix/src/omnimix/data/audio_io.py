"""Deterministic audio decoding for the T04 data builders.

All decoding goes through one ffmpeg call so that every builder (analysis, R1
rendering, R3 windows) sees bit-identical samples for the same (path, offset,
duration, sample rate) request -- the R1 re-render check depends on this.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

FFMPEG = "ffmpeg"


def load_audio(path: str | Path, sr: int = 44100, mono: bool = True,
               offset_s: float = 0.0, duration_s: Optional[float] = None) -> np.ndarray:
    """Decode ``path`` to float32 PCM.

    Args:
        path: any ffmpeg-readable file (mp3, m4a, mp4 soundtrack, wav, flac).
        sr: output sample rate in Hz.
        mono: downmix to one channel (returns (T,)); else stereo (2, T).
        offset_s: start time in seconds (output seek; consistent with the full decode).
        duration_s: length in seconds; None = to the end.

    Returns:
        float32 array in [-1, 1], shape (T,) or (2, T). Empty array if nothing decodes.
    """
    ch = 1 if mono else 2
    # output seek (-ss after -i): decodes from the start and discards, so excerpts are sample-identical
    # to slices of the full decode used by the analysis (input seek shifted mp3s by the decoder delay)
    cmd = [FFMPEG, "-nostdin", "-v", "error", "-i", str(path)]
    if offset_s > 0:
        cmd += ["-ss", f"{offset_s:.6f}"]
    if duration_s is not None:
        cmd += ["-t", f"{duration_s:.6f}"]
    cmd += ["-vn", "-ac", str(ch), "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False).stdout
    x = np.frombuffer(out, dtype=np.float32).copy()
    if mono:
        return x
    return x[: len(x) // 2 * 2].reshape(-1, 2).T.copy()


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Zero-pad or truncate the last axis of ``x`` to exactly ``n`` samples."""
    if x.shape[-1] >= n:
        return x[..., :n]
    pad = [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])]
    return np.pad(x, pad)


def probe_duration(path: str | Path) -> float:
    """Container duration in seconds via ffprobe (nan if unknown)."""
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]
    try:
        return float(subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    check=False).stdout.strip())
    except ValueError:
        return float("nan")
