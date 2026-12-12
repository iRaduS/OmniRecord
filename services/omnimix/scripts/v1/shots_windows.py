#!/usr/bin/env python3
"""T03: shot detection + 33-frame / 24 fps training windows from festival aftermovies.

Per video (incremental, idempotent, atomic outputs):
  1. ffprobe (w, h, fps, duration); decode a 24 fps / 160x90 RGB analysis stream (frame i <-> t = i / 24 s).
  2. Black-bar / aspect analysis on ~60 full-res keyframes -> active area; skip vertical / pillarboxed /
     split-screen videos; otherwise centre-crop the active area to 832:480 (source pixels, even numbers).
  3. Transitions on the cropped analysis frames: hard cuts (PySceneDetect AdaptiveDetector logic re-implemented
     on numpy features + transient-flash rejection) and gradual transitions (twin comparison on HSV histograms,
     plus fade-to-black / white-out luma runs; subtypes fade|flash|whip|dissolve).
  4. Shots = intervals between transitions; first 3 s / last 8 s excluded; black / near-static shots unusable.
  5. Windows: 33 frames @ 24 fps, "intra" (inside one usable shot) and "gradual" (centred on a gradual
     transition, never containing a hard cut). Clips are re-encoded with ffmpeg (accurate seek) and verified with
     ffprobe (-count_frames).

Outputs (all relative to $PROJ):
  data/v1/shots/<video_id>.json         per-video shots / transitions (written last, done=true)
  data/v1/windows_parts/<video_id>.csv  per-video windows
  data/v1/clips/<window_id>.mp4         832x480, 24 fps, 33 frames, h264 yuv420p, no audio
  data/v1/windows_base.csv              concatenation of all parts (rebuilt atomically at the end of every run)

Frame convention (everything on the 24 fps analysis timeline): ``start_f`` / ``end_f`` are INCLUSIVE frame indices.
A hard cut at frame t means a new shot starts at frame t (cut between t-1 and t): start_f == end_f == t,
center_s = t / 24.  A gradual transition occupies frames start_f..end_f (they belong to neither shot),
center_s = (start_f + end_f + 1) / 2 / 24.  Shot ``end_s`` = (end_f + 1) / 24.  Luma / motion values are on 0-1.

Usage: python scripts/v1/shots_windows.py [--workers 12] [--limit N] [--only id1,id2] [--force]
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)

# --------------------------------------------------------------------------------------------- constants
PROJ = Path(os.environ.get("PROJ", Path(__file__).resolve().parents[2]))
VERSION = 1
FPS = 24                       # analysis / output frame rate [frames/s]
WIN = 33                       # window length [frames]
AW, AH = 160, 90               # analysis resolution [px]
OUT_W, OUT_H = 832, 480        # output resolution [px]
HEAD_S, TAIL_S = 3.0, 8.0      # excluded head / tail of each video [s]
BLACK_LUMA = 0.06              # mean luma (0-1) below which a frame is black / a row is bar
BRIGHT_LUMA = 0.85             # mean luma above which a frame is a white-out
STATIC_MOTION = 0.004          # mean |consecutive luma diff| (0-1) below which a shot / window is near-static
MIN_ASPECT = 1.5               # active-area aspect (source px) below which the video is skipped
BAR_SAMPLES = 60               # keyframes sampled for black-bar detection
BAR_MAXSIDE = 640              # long side of the keyframes used for bar detection [px]
BAR_INSET_PX = 2               # extra inset inside the detected active area [source px]
# hard cuts (PySceneDetect AdaptiveDetector: content diff vs. rolling average of +-2 neighbours)
CUT_ADAPTIVE = 3.0             # adaptive_threshold
CUT_MIN_CONTENT = 15.0         # min_content_val (0-255 scale, mean |HSV diff|)
CUT_NEIGH = 2                  # rolling-average half window [frames]
CUT_MIN_GAP = 3                # keep only the strongest candidate within this many frames
CUT_FLASH_RATIO = 0.5          # reject candidate if frame t+2 (or t-3) looks like t-1 (or t): transient flash
# gradual transitions: twin comparison on blurred 32x18 RGB thumbnails (mean |diff| in 0-1).  Candidate when the
# long diff |T[t+k]-T[t-k]| is large while no single consecutive diff in the window dominates it (hard cuts excluded).
THUMB_W, THUMB_H = 32, 18      # thumbnail size [px]
GRAD_K = 6                     # half window of the long comparison [frames]
GRAD_L = 0.15                  # long diff above which a transition is a candidate
GRAD_RATIO = 3.0               # long diff must exceed this * max consecutive diff in the window (not a jump)
GRAD_SPAN_FRAC = 0.5           # span = contiguous frames around the centre with consecutive diff >= frac * max
GRAD_PLATEAU = 0.6             # mean consecutive diff 6 frames before / after the span must be <= this * inside
GRAD_MIN_LEN, GRAD_MAX_LEN = 4, 36   # span length [frames]
FADE_MAX_LEN = 36              # max dark-run length that is still a fade [frames]
FLASH_MAX_LEN = 12             # max bright-run length that is still a white-out [frames]
RUN_CONTENT_CHANGE = 0.20      # hist diff across a dark / bright run required to call it a transition
RAMP_MAX = 12                  # max frames of luma ramp attached to a dark / bright run
WHIP_LAP_RATIO = 0.4           # whip: min Laplacian variance in span < ratio * context median
WHIP_CONTENT = 12.0            # ... and mean content diff (0-255) in span above this
# windows
MARGIN_HARD, MARGIN_GRAD = 2, 4  # intra-window margin to a hard / gradual boundary [frames]
GRAD_WIN_MARGIN = 2            # gradual window starts / ends >= this many frames outside the span
MAX_INTRA_PER_SHOT = 4
FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
SEEK_BIAS_S = 0.2 / FPS         # seek 0.2 frame late: empirically gives clip frame k == analysis frame f0+k (tmp/t03_check/align2.py)
CSV_COLS = ["window_id", "video_id", "split", "type", "transition_kind", "shot_a", "shot_b", "frame_start",
            "t_start_s", "t_end_s", "n_frames", "motion", "clip_path", "width", "height", "src_w", "src_h",
            "src_fps", "crop"]
THRESHOLDS = {k: v for k, v in dict(globals()).items()
              if k.isupper() and isinstance(v, (int, float)) and k not in ("VERSION",)}

D_SHOTS = PROJ / "data/v1/shots"
D_PARTS = PROJ / "data/v1/windows_parts"
D_CLIPS = PROJ / "data/v1/clips"
BASE_CSV = PROJ / "data/v1/windows_base.csv"
LOG_PATH = PROJ / "logs/T03_shots_windows.log"
TRASH = PROJ / "trash/t03_stale"
LOG = logging.getLogger("t03")


# --------------------------------------------------------------------------------------------- helpers
def setup_logging() -> None:
    """Log to logs/T03_shots_windows.log (append) and stderr."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    if LOG.handlers:
        return
    fmt = logging.Formatter("%(asctime)s %(process)d %(levelname)s %(message)s")
    for h in (logging.FileHandler(LOG_PATH), logging.StreamHandler(sys.stderr)):
        h.setFormatter(fmt)
        LOG.addHandler(h)


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file + rename (kill-safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    """Run a subprocess capturing stdout/stderr (bytes) with a timeout [s]."""
    return subprocess.run(cmd, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)


def parse_rate(s: str) -> float:
    """Parse an ffprobe rational such as '24000/1001' to float."""
    a, _, b = s.partition("/")
    return float(a) / float(b) if b and float(b) else float(a)


def probe(path: Path) -> dict[str, Any]:
    """ffprobe the first video stream: width, height [px], fps [1/s], duration [s]."""
    r = run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,avg_frame_rate,r_frame_rate,duration:format=duration", "-of", "json", str(path)], 60)
    j = json.loads(r.stdout)
    st = j["streams"][0]
    dur = st.get("duration")
    dur = float(dur) if dur not in (None, "N/A") else float(j["format"]["duration"])
    return {"w": int(st["width"]), "h": int(st["height"]), "fps": round(parse_rate(st["avg_frame_rate"]), 4),
            "duration": round(dur, 3)}


def decode_analysis(path: Path) -> np.ndarray:
    """Decode the whole video to a (N, 90, 160, 3) uint8 RGB array at exactly 24 fps (frame i <-> t = i/24 s)."""
    cmd = [FFMPEG, "-nostdin", "-v", "error", "-threads", "1", "-i", str(path), "-an", "-sn", "-vf",
           f"fps={FPS},scale={AW}:{AH}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = run(cmd, 900)
    n = len(r.stdout) // (AW * AH * 3)
    if r.returncode != 0 or n < FPS * 10:
        raise RuntimeError(f"analysis decode failed rc={r.returncode} n={n} {r.stderr[-300:]!r}")
    return np.frombuffer(r.stdout, np.uint8, n * AW * AH * 3).reshape(n, AH, AW, 3)


def luma01(rgb: np.ndarray) -> np.ndarray:
    """Rec.601 luma in 0-1 of an (..., 3) uint8 RGB array."""
    x = rgb.astype(np.float32)
    return (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]) / 255.0


# --------------------------------------------------------------------------------------------- bars / crop
def keyframes_hi(path: Path, w: int, h: int) -> np.ndarray | None:
    """Up to BAR_SAMPLES evenly chosen keyframes, long side <= BAR_MAXSIDE, as (n, H, W, 3) uint8 (or None)."""
    s = min(1.0, BAR_MAXSIDE / max(w, h))
    W, H = max(2, int(w * s) // 2 * 2), max(2, int(h * s) // 2 * 2)
    cmd = [FFMPEG, "-nostdin", "-v", "error", "-threads", "1", "-skip_frame", "nokey", "-i", str(path), "-an",
           "-vsync", "vfr", "-frames:v", "600", "-vf", f"scale={W}:{H}:flags=area", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-"]
    try:
        r = run(cmd, 240)
    except subprocess.TimeoutExpired:
        return None
    n = len(r.stdout) // (W * H * 3)
    if n < 8:
        return None
    fr = np.frombuffer(r.stdout, np.uint8, n * W * H * 3).reshape(n, H, W, 3)
    idx = np.unique(np.linspace(0, n - 1, min(n, BAR_SAMPLES)).round().astype(int))
    return fr[idx]


def _first_last(mask: np.ndarray) -> tuple[int, int] | None:
    nz = np.flatnonzero(mask)
    return (int(nz[0]), int(nz[-1])) if len(nz) else None


def _interior_dark_band(mask: np.ndarray, lo: int, hi: int) -> bool:
    """True if >= 2 consecutive inactive entries exist strictly inside the 5%-trimmed interval [lo, hi]."""
    pad = max(2, int(0.05 * (hi - lo + 1)))
    seg = ~mask[lo + pad: hi - pad + 1]
    run = best = 0
    for v in seg:
        run = run + 1 if v else 0
        best = max(best, run)
    return best >= 2


def find_active_area(path: Path, info: dict, fallback: np.ndarray) -> dict[str, Any]:
    """Active (non-bar) rectangle in SOURCE pixels (x0, y0, x1, y1; x1/y1 exclusive) + skip reason or None.

    Rows / columns are active if the 90th percentile (over the other axis) of the time-averaged luma of ~60
    keyframes exceeds BLACK_LUMA.  A persistent dark band inside the active area flags a split screen.
    """
    fr = keyframes_hi(path, info["w"], info["h"])
    src = "keyframes"
    if fr is None:
        fr, src = fallback, "analysis"
    m = luma01(fr).mean(axis=0)                       # (H, W) time-mean luma
    H, W = m.shape
    rows = np.percentile(m, 90, axis=1) > BLACK_LUMA
    cols = np.percentile(m, 90, axis=0) > BLACK_LUMA
    rr, cc = _first_last(rows), _first_last(cols)
    if rr is None or cc is None:
        return {"rect": None, "skip": "no_active_area", "src": src}
    sx, sy = info["w"] / W, info["h"] / H
    x0 = int(math.ceil(cc[0] * sx)) + BAR_INSET_PX if cc[0] > 0 else 0
    x1 = int(math.floor((cc[1] + 1) * sx)) - BAR_INSET_PX if cc[1] < W - 1 else info["w"]
    y0 = int(math.ceil(rr[0] * sy)) + BAR_INSET_PX if rr[0] > 0 else 0
    y1 = int(math.floor((rr[1] + 1) * sy)) - BAR_INSET_PX if rr[1] < H - 1 else info["h"]
    rect = (x0, y0, x1, y1)
    aw, ah = x1 - x0, y1 - y0
    skip = None
    if aw < 64 or ah < 64:
        skip = "active_area_too_small"
    elif aw / ah < MIN_ASPECT:
        skip = f"aspect<{MIN_ASPECT}"
    elif _interior_dark_band(cols, cc[0], cc[1]) or _interior_dark_band(rows, rr[0], rr[1]):
        skip = "split_screen_band"
    return {"rect": rect, "skip": skip, "src": src, "aspect": round(aw / max(ah, 1), 4)}


def centre_crop(rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Centre-crop ``rect`` to aspect OUT_W/OUT_H in source pixels, even x/y/w/h. Returns (x, y, w, h)."""
    x0, y0, x1, y1 = rect
    aw, ah = x1 - x0, y1 - y0
    ar = OUT_W / OUT_H
    if aw / ah > ar:
        cw, ch = int(ah * ar) // 2 * 2, ah // 2 * 2
    else:
        cw, ch = aw // 2 * 2, int(aw / ar) // 2 * 2
    x = (x0 + (aw - cw) // 2) // 2 * 2
    y = (y0 + (ah - ch) // 2) // 2 * 2
    return x, y, cw, ch


# --------------------------------------------------------------------------------------------- features
def compute_features(fr: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame features of (N, h, w, 3) RGB frames: hist (N,256), luma, mad (to previous), content (0-255), lap, thumb."""
    n = len(fr)
    hist = np.zeros((n, 256), np.float32)
    luma = np.zeros(n, np.float32)
    mad = np.zeros(n, np.float32)
    content = np.zeros(n, np.float32)
    lap = np.zeros(n, np.float32)
    thumb = np.zeros((n, THUMB_H, THUMB_W, 3), np.float32)
    prev_hsv = prev_g = None
    for i in range(n):
        f = np.ascontiguousarray(fr[i])
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        hist[i] = h / max(h.sum(), 1.0)
        luma[i] = g.mean() / 255.0
        lap[i] = cv2.Laplacian(g, cv2.CV_32F).var()
        thumb[i] = cv2.GaussianBlur(cv2.resize(f, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA), (0, 0), 1.0) / 255.0
        if prev_hsv is not None:
            content[i] = np.abs(hsv.astype(np.int16) - prev_hsv).mean()
            mad[i] = np.abs(g.astype(np.int16) - prev_g).mean() / 255.0
        prev_hsv, prev_g = hsv.astype(np.int16), g.astype(np.int16)
    return {"hist": hist, "luma": luma, "mad": mad, "content": content, "lap": lap, "thumb": thumb}


def hd(hist: np.ndarray, i: int, j: int) -> float:
    """Histogram distance 0.5*L1 in [0, 1] between frames i and j."""
    return float(0.5 * np.abs(hist[i] - hist[j]).sum())


# --------------------------------------------------------------------------------------------- transitions
@dataclass
class Trans:
    """One transition on the analysis timeline (inclusive frame indices)."""
    kind: str          # "hard" | "gradual"
    subtype: str       # "" | fade | flash | whip | dissolve
    start_f: int
    end_f: int

    def as_json(self) -> dict[str, Any]:
        c = self.start_f if self.kind == "hard" else (self.start_f + self.end_f + 1) / 2
        return {"kind": self.kind, "subtype": self.subtype, "start_f": self.start_f, "end_f": self.end_f,
                "center_s": round(c / FPS, 4)}


def detect_hard_cuts(ft: dict[str, np.ndarray]) -> list[int]:
    """Hard-cut frames t (first frame of the new shot): AdaptiveDetector logic + transient-flash rejection."""
    c, hist = ft["content"], ft["hist"]
    n = len(c)
    nb = np.full((2 * CUT_NEIGH, n), np.nan, np.float32)
    k = 0
    for o in list(range(-CUT_NEIGH, 0)) + list(range(1, CUT_NEIGH + 1)):
        if o < 0:
            nb[k, -o:] = c[:n + o]
        else:
            nb[k, :n - o] = c[o:]
        k += 1
    with np.errstate(all="ignore"):
        avg = np.nanmean(nb, axis=0)
    ratio = c / np.maximum(avg, 1e-3)
    cand = np.flatnonzero((ratio >= CUT_ADAPTIVE) & (c >= CUT_MIN_CONTENT))
    cand = cand[cand >= 1]
    ok = []
    for t in cand:
        d_ab = hd(hist, t - 1, t)
        after = hd(hist, t - 1, min(t + 2, n - 1))
        before = hd(hist, max(t - 3, 0), t)
        if after < CUT_FLASH_RATIO * d_ab or before < CUT_FLASH_RATIO * d_ab:
            continue                               # transient flash: frame t+2 resembles t-1 (or t-3 resembles t)
        ok.append(int(t))
    keep: list[int] = []
    for t in ok:                                   # non-maximum suppression within CUT_MIN_GAP
        if keep and t - keep[-1] < CUT_MIN_GAP:
            if c[t] > c[keep[-1]]:
                keep[-1] = t
        else:
            keep.append(t)
    return keep


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (a, b) index runs where ``mask`` is True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


def detect_gradual(ft: dict[str, np.ndarray], hard: list[int]) -> list[Trans]:
    """Gradual transitions: twin comparison + dark / bright luma runs; merged, subtyped, hard-cut free."""
    hist, luma, lap, content = ft["hist"], ft["luma"], ft["lap"], ft["content"]
    n = len(luma)
    hard_set = set(hard)
    thumb = ft["thumb"]
    d1 = np.zeros(n, np.float32)
    d1[1:] = np.abs(thumb[1:] - thumb[:-1]).mean(axis=(1, 2, 3))
    k = GRAD_K
    long_d = np.zeros(n, np.float32)
    long_d[k:n - k] = np.abs(thumb[2 * k:] - thumb[:n - 2 * k]).mean(axis=(1, 2, 3))
    near_hard = np.zeros(n, bool)
    for t in hard:
        near_hard[max(t - k - 2, 0): t + k + 3] = True
    cand = np.zeros(n, bool)
    for t in range(k, n - k):
        if long_d[t] >= GRAD_L and not near_hard[t] and GRAD_RATIO * d1[t - k + 1: t + k + 1].max() <= long_d[t]:
            cand[t] = True
    spans: list[tuple[int, int]] = []              # inclusive transition frames
    for ra, rb in _runs(cand):
        c = (ra + rb) // 2
        seg = d1[max(c - k, 1): c + k + 1]
        thr = GRAD_SPAN_FRAC * float(seg.max())
        s0 = e0 = c
        while s0 - 1 >= 1 and d1[s0 - 1] >= thr and c - s0 < GRAD_MAX_LEN:
            s0 -= 1
        while e0 + 1 < n and d1[e0 + 1] >= thr and e0 - c < GRAD_MAX_LEN:
            e0 += 1
        if not GRAD_MIN_LEN <= e0 - s0 + 1 <= GRAD_MAX_LEN:
            continue
        inside = float(d1[s0:e0 + 1].mean())
        before, after = d1[max(s0 - 6, 1): s0], d1[e0 + 1: e0 + 7]
        if len(before) < 3 or len(after) < 3:
            continue
        if before.mean() <= GRAD_PLATEAU * inside and after.mean() <= GRAD_PLATEAU * inside:
            spans.append((s0, e0))
    hints: list[tuple[int, int, str]] = [(a, b, "") for a, b in spans]
    # dark runs (fade to / from black) and bright runs (white-out flash) that carry a content change
    for lo_hi, kind, maxlen in (((None, BLACK_LUMA), "fade", FADE_MAX_LEN), ((BRIGHT_LUMA, None), "flash", FLASH_MAX_LEN)):
        mask = luma < BLACK_LUMA if kind == "fade" else luma > BRIGHT_LUMA
        for a, b in _runs(mask):
            if b - a + 1 > maxlen or a < 4 or b > n - 5:
                continue
            ra = a
            while ra > 0 and a - ra < RAMP_MAX and abs(luma[ra - 1] - luma[ra]) > 0.01 and \
                    (luma[ra - 1] > luma[ra] if kind == "fade" else luma[ra - 1] < luma[ra]):
                ra -= 1
            rb = b
            while rb < n - 1 and rb - b < RAMP_MAX and abs(luma[rb + 1] - luma[rb]) > 0.01 and \
                    (luma[rb + 1] > luma[rb] if kind == "fade" else luma[rb + 1] < luma[rb]):
                rb += 1
            if hd(hist, max(ra - 1, 0), min(rb + 1, n - 1)) >= RUN_CONTENT_CHANGE:
                hints.append((ra, rb, kind))
    hints.sort()
    merged: list[list[Any]] = []
    for a, b, k in hints:                           # union of overlapping spans
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2].add(k)
        else:
            merged.append([a, b, {k}])
    out: list[Trans] = []
    for a, b, ks in merged:
        if b - a + 1 > GRAD_MAX_LEN or b - a + 1 < GRAD_MIN_LEN - 1:
            continue
        if any(a - 1 <= t <= b + 1 for t in hard):
            continue                                # a hard cut sits on / next to the span: not a clean gradual
        lseg = luma[a:b + 1]
        if "fade" in ks or lseg.min() < BLACK_LUMA:
            sub = "fade"
        elif "flash" in ks or lseg.max() > BRIGHT_LUMA:
            sub = "flash"
        else:
            ctx = np.concatenate([lap[max(a - 24, 0):max(a - 2, 0)], lap[min(b + 2, n):min(b + 24, n)]])
            if len(ctx) >= 6 and lap[a:b + 1].min() < WHIP_LAP_RATIO * np.median(ctx) \
                    and content[a:b + 1].mean() >= WHIP_CONTENT:
                sub = "whip"
            else:
                sub = "dissolve"
        out.append(Trans("gradual", sub, int(a), int(b)))
    return out


def build_shots(vid: str, n: int, trans: list[Trans], ft: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Shots between consecutive transitions (inclusive frame ranges), with usability flags.

    Every shot dict also carries ``left`` / ``right`` = the bounding transition kind ("hard" | "gradual" | None)
    (stripped before JSON export by ``export_shot``).
    """
    head_f, tail_f = int(HEAD_S * FPS), int(TAIL_S * FPS)
    vlo, vhi = head_f, n - 1 - tail_f                 # valid (usable) frame range, inclusive
    raw: list[tuple[int, int, str | None, str | None]] = []
    cur, left = 0, None
    for tr in sorted(trans, key=lambda t: t.start_f):
        a_end = tr.start_f - 1
        if a_end >= cur:
            raw.append((cur, a_end, left, tr.kind))
        cur = tr.start_f if tr.kind == "hard" else tr.end_f + 1
        left = tr.kind
    if cur <= n - 1:
        raw.append((cur, n - 1, left, None))
    luma, mad = ft["luma"], ft["mad"]
    shots = []
    for k, (a, b, lk, rk) in enumerate(raw):
        ml = MARGIN_GRAD if lk == "gradual" else MARGIN_HARD
        mr = MARGIN_GRAD if rk == "gradual" else MARGIN_HARD
        u0, u1 = max(a + ml, vlo), min(b - mr, vhi)
        usable_len = u1 - u0 + 1
        black = float((luma[a:b + 1] < BLACK_LUMA).mean())
        motion = float(mad[a + 1:b + 1].mean()) if b > a else 0.0
        why = ""
        if usable_len <= 0 and (b < vlo or a > vhi):
            why = "head_tail"
        elif usable_len < WIN:
            why = "short"
        elif black >= 0.1:
            why = "black"
        elif motion < STATIC_MOTION:
            why = "static"
        shots.append({"shot_id": f"{vid}#s{k:03d}", "start_s": round(a / FPS, 4), "end_s": round((b + 1) / FPS, 4),
                      "start_f": a, "end_f": b, "usable": why == "", "why": why, "motion": round(motion, 5),
                      "black_frac": round(black, 3), "left": lk, "right": rk, "u0": u0, "u1": u1})
    return shots


def export_shot(s: dict[str, Any]) -> dict[str, Any]:
    """JSON view of a shot (drops internal bookkeeping)."""
    d = {k: v for k, v in s.items() if k not in ("left", "right", "u0", "u1")}
    d["bound_left"], d["bound_right"] = s["left"], s["right"]
    return d


# --------------------------------------------------------------------------------------------- windows
@dataclass
class Win:
    """A planned 33-frame window."""
    wtype: str          # intra | gradual
    kind: str           # transition subtype for gradual, "" for intra
    f0: int             # first frame (analysis timeline)
    shot_a: str
    shot_b: str
    motion: float


def plan_windows(vid: str, n: int, shots: list[dict], trans: list[Trans], ft: dict[str, np.ndarray],
                 stats: dict[str, int]) -> list[Win]:
    """Plan intra and gradual windows (see module docstring); counts rejection reasons in ``stats``."""
    luma, mad = ft["luma"], ft["mad"]
    black = luma < BLACK_LUMA
    vlo, vhi = int(HEAD_S * FPS), n - 1 - int(TAIL_S * FPS)
    hard = [t.start_f for t in trans if t.kind == "hard"]
    grads = [t for t in trans if t.kind == "gradual"]
    wins: list[Win] = []

    def motion_of(f0: int) -> float:
        return float(mad[f0 + 1: f0 + WIN].mean())

    for s in shots:
        if not s["usable"]:
            continue
        u0, u1 = s["u0"], s["u1"]
        length = u1 - u0 + 1
        k = min(MAX_INTRA_PER_SHOT, length // WIN)
        gap = (length - WIN * k) / (k + 1)
        for i in range(k):
            f0 = int(round(u0 + gap * (i + 1) + WIN * i))
            if black[f0:f0 + WIN].any():
                stats["rej_black"] += 1
                continue
            m = motion_of(f0)
            if m < STATIC_MOTION:
                stats["rej_static"] += 1
                continue
            wins.append(Win("intra", "", f0, s["shot_id"], s["shot_id"], m))
    by_end = {s["end_f"]: s for s in shots}
    by_start = {s["start_f"]: s for s in shots}
    for tr in grads:
        c = (tr.start_f + tr.end_f) // 2
        f0 = c - WIN // 2
        f1 = f0 + WIN - 1
        if f0 > tr.start_f - GRAD_WIN_MARGIN or f1 < tr.end_f + GRAD_WIN_MARGIN:
            stats["rej_grad_too_long"] += 1
            continue
        if f0 < vlo or f1 > vhi:
            stats["rej_grad_head_tail"] += 1
            continue
        if any(f0 - 1 <= t <= f1 + 1 for t in hard):
            stats["rej_grad_hard_cut"] += 1
            continue
        if any(o is not tr and o.start_f <= f1 and o.end_f >= f0 for o in grads):
            stats["rej_grad_other_grad"] += 1
            continue
        if luma[f0:f1 + 1].mean() < BLACK_LUMA:
            stats["rej_black"] += 1
            continue
        m = motion_of(f0)
        if m < STATIC_MOTION:
            stats["rej_static"] += 1
            continue
        sa, sb = by_end.get(tr.start_f - 1), by_start.get(tr.end_f + 1)
        if sa is None or sb is None:
            stats["rej_grad_no_shots"] += 1
            continue
        wins.append(Win("gradual", tr.subtype, f0, sa["shot_id"], sb["shot_id"], m))
    return wins


# --------------------------------------------------------------------------------------------- clips
def probe_clip(path: Path) -> bool:
    """ffprobe -count_frames check: 33 frames, 832x480, r_frame_rate 24/1."""
    try:
        r = run([FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                 "stream=nb_read_frames,width,height,r_frame_rate", "-of", "json", str(path)], 60)
        st = json.loads(r.stdout)["streams"][0]
        return (int(st["nb_read_frames"]) == WIN and st["width"] == OUT_W and st["height"] == OUT_H
                and st["r_frame_rate"] == f"{FPS}/1")
    except Exception:                                # noqa: BLE001 - any parse / ffprobe failure = bad clip
        return False


def extract_clip(src: Path, f0: int, crop: tuple[int, int, int, int], out: Path) -> bool:
    """Frame-accurate extraction of 33 frames starting at analysis frame ``f0``; verified; True on success."""
    x, y, cw, ch = crop
    t0 = max(0.0, f0 / FPS + SEEK_BIAS_S)
    tmp = out.with_name(out.stem + f".tmp{os.getpid()}.mp4")
    for _ in range(2):
        cmd = [FFMPEG, "-nostdin", "-v", "error", "-y", "-threads", "1", "-ss", f"{t0:.4f}", "-i", str(src),
               "-vf", f"fps={FPS},crop={cw}:{ch}:{x}:{y},scale={OUT_W}:{OUT_H}:flags=bicubic,setsar=1",
               "-frames:v", str(WIN), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
               "-pix_fmt", "yuv420p", "-threads", "1", str(tmp)]
        try:
            run(cmd, 180)
        except subprocess.TimeoutExpired:
            continue
        if tmp.exists() and probe_clip(tmp):
            os.replace(tmp, out)
            return True
    if tmp.exists():
        tmp.unlink()
    return False


# --------------------------------------------------------------------------------------------- per video
def is_done(vid: str) -> bool:
    """Idempotency check: shots json done (v1) + parts csv + all its clips present."""
    js, parts = D_SHOTS / f"{vid}.json", D_PARTS / f"{vid}.csv"
    if not js.exists() or not parts.exists():
        return False
    try:
        j = json.loads(js.read_text())
        if not (j.get("done") is True and j.get("version") == VERSION):
            return False
        df = pd.read_csv(parts, dtype=str, keep_default_na=False)
        return all((PROJ / p).exists() for p in df["clip_path"])
    except Exception:                                # noqa: BLE001
        return False


def stash_stale(vid: str) -> None:
    """Move leftovers of an earlier unfinished / outdated run of this video into trash/."""
    TRASH.mkdir(parents=True, exist_ok=True)
    for p in list(D_CLIPS.glob(f"{vid}__*")) + [D_PARTS / f"{vid}.csv", D_SHOTS / f"{vid}.json"]:
        if p.exists():
            os.replace(p, TRASH / f"{int(time.time())}_{p.name}")


def process_video(task: tuple[str, str, str]) -> dict[str, Any]:
    """Full pipeline for one video; never raises (errors are returned). task = (video_id, split, rel_path)."""
    vid, split, rel = task
    t_start = time.time()
    res: dict[str, Any] = {"video_id": vid, "split": split, "status": "ok", "skipped": None, "n_windows": 0}
    setup_logging()
    try:
        if is_done(vid):
            res["status"] = "cached"
            return res
        stash_stale(vid)
        src = PROJ / rel
        info = probe(src)
        fr = decode_analysis(src)
        n = len(fr)
        t_dec = time.time() - t_start
        area = find_active_area(src, info, fr)
        js: dict[str, Any] = {"version": VERSION, "done": True, "video_id": vid, "split": split,
                              "src": {"path": rel, **info}, "frame_convention": "inclusive, 24 fps analysis timeline",
                              "n_frames": n, "crop": None, "active_area": area["rect"], "skipped": area["skip"],
                              "shots": [], "transitions": [], "thresholds": THRESHOLDS}
        rows: list[dict[str, Any]] = []
        stats: dict[str, int] = {k: 0 for k in ("rej_black", "rej_static", "rej_grad_too_long", "rej_grad_head_tail",
                                                "rej_grad_hard_cut", "rej_grad_other_grad", "rej_grad_no_shots",
                                                "rej_clip_failed")}
        if area["skip"] is None:
            x, y, cw, ch = centre_crop(area["rect"])
            js["crop"] = [x, y, cw, ch]
            # analysis region = crop rectangle in 160x90 coordinates
            ax0, ax1 = int(round(x / info["w"] * AW)), int(round((x + cw) / info["w"] * AW))
            ay0, ay1 = int(round(y / info["h"] * AH)), int(round((y + ch) / info["h"] * AH))
            ft = compute_features(fr[:, ay0:ay1, ax0:ax1])
            hard = detect_hard_cuts(ft)
            grads = detect_gradual(ft, hard)
            trans = sorted([Trans("hard", "", t, t) for t in hard] + grads, key=lambda t: (t.start_f, t.end_f))
            shots = build_shots(vid, n, trans, ft)
            wins = plan_windows(vid, n, shots, trans, ft, stats)
            cnt = {"intra": 0, "gradual": 0}
            for w in sorted(wins, key=lambda w: (w.wtype, w.f0)):
                wid = f"{vid}__{'intra' if w.wtype == 'intra' else 'grad'}_{cnt[w.wtype]:03d}"
                out = D_CLIPS / f"{wid}.mp4"
                D_CLIPS.mkdir(parents=True, exist_ok=True)
                if not extract_clip(src, w.f0, (x, y, cw, ch), out):
                    LOG.warning("%s: clip extraction failed f0=%d", wid, w.f0)
                    stats["rej_clip_failed"] += 1
                    continue
                cnt[w.wtype] += 1
                rows.append({"window_id": wid, "video_id": vid, "split": split, "type": w.wtype,
                             "transition_kind": w.kind, "shot_a": w.shot_a, "shot_b": w.shot_b,
                             "frame_start": w.f0, "t_start_s": round(w.f0 / FPS, 5),
                             "t_end_s": round((w.f0 + WIN) / FPS, 5), "n_frames": WIN, "motion": round(w.motion, 5),
                             "clip_path": f"data/v1/clips/{wid}.mp4", "width": OUT_W, "height": OUT_H,
                             "src_w": info["w"], "src_h": info["h"], "src_fps": info["fps"],
                             "crop": f"{x}:{y}:{cw}:{ch}"})
            js["shots"] = [export_shot(s) for s in shots]
            js["transitions"] = [t.as_json() for t in trans]
            js["window_rejects"] = stats
            js["motion_stats"] = {"mad_p10": float(np.percentile(ft["mad"], 10)), "mad_p50": float(np.median(ft["mad"])),
                                  "mad_p90": float(np.percentile(ft["mad"], 90))}
            res["win_motion"] = [r["motion"] for r in rows]
            res["n_hard"], res["n_grad"] = len(hard), len(grads)
            res["sub"] = {k: sum(1 for g in grads if g.subtype == k) for k in ("fade", "flash", "whip", "dissolve")}
        res["skipped"] = area["skip"]
        res["n_windows"] = len(rows)
        js["elapsed_s"] = round(time.time() - t_start, 2)
        js["decode_s"] = round(t_dec, 2)
        # parts csv first, then the json (json done=true is the last write)
        D_PARTS.mkdir(parents=True, exist_ok=True)
        tmp = D_PARTS / f"{vid}.csv.tmp{os.getpid()}"
        pd.DataFrame(rows, columns=CSV_COLS).to_csv(tmp, index=False, quoting=csv.QUOTE_MINIMAL)
        os.replace(tmp, D_PARTS / f"{vid}.csv")
        atomic_write_text(D_SHOTS / f"{vid}.json", json.dumps(js, indent=1))
        res["elapsed_s"] = round(time.time() - t_start, 2)
        LOG.info("%s [%s] n=%d frames, windows=%d, skipped=%s, %.1fs", vid, split, n, len(rows), area["skip"],
                 res["elapsed_s"])
    except Exception as e:                           # noqa: BLE001 - per-video isolation
        res["status"] = "error"
        res["error"] = f"{type(e).__name__}: {e}"
        LOG.error("%s failed: %s\n%s", vid, e, traceback.format_exc())
    return res


# --------------------------------------------------------------------------------------------- driver
def select_videos(only: list[str] | None, limit: int | None) -> list[tuple[str, str, str]]:
    """(video_id, split, rel_path) for status==ok manifest rows whose file exists, sorted by id."""
    st = pd.read_csv(PROJ / "data/manifests/v1e_status.csv")
    ed = pd.read_csv(PROJ / "data/manifests/v1e_edits.csv")[["id", "split"]]
    df = st[st["status"] == "ok"].merge(ed, on="id", how="left").sort_values("id")
    out = []
    for r in df.itertuples():
        p = str(r.path)
        if "/_test/" in p or "/demo/" in p or not (PROJ / p).exists():
            continue
        if r.split not in ("train", "val"):
            LOG.warning("%s: no train/val split in v1e_edits.csv, skipped", r.id)
            continue
        if only and r.id not in only:
            continue
        out.append((r.id, r.split, p))
    return out[:limit] if limit else out


def rebuild_base() -> pd.DataFrame:
    """Concatenate all windows_parts/*.csv into windows_base.csv (atomic)."""
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(D_PARTS.glob("*.csv"))]
    frames = [f for f in frames if len(f)]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=CSV_COLS)
    df = df[CSV_COLS]
    tmp = BASE_CSV.with_name(BASE_CSV.name + f".tmp{os.getpid()}")
    BASE_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(tmp, index=False)
    os.replace(tmp, BASE_CSV)
    return df


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", type=str, default=None, help="comma separated video ids")
    ap.add_argument("--force", action="store_true", help="reprocess selected videos even if done")
    a = ap.parse_args()
    setup_logging()
    t0 = time.time()
    vids = select_videos(a.only.split(",") if a.only else None, a.limit)
    if a.force:
        TRASH.mkdir(parents=True, exist_ok=True)
        for v, _, _ in vids:                         # json gone => is_done() false; stash_stale moves clips / parts
            js = D_SHOTS / f"{v}.json"
            if js.exists():
                os.replace(js, TRASH / f"{int(time.time())}_{v}.json")
    LOG.info("T03 start: %d videos, %d workers", len(vids), a.workers)
    results = []
    if a.workers <= 1:
        results = [process_video(t) for t in vids]
    else:
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(process_video, vids, chunksize=1):
                results.append(r)
    df = rebuild_base()
    # ------------------------------------------------------------- summary
    done = [r for r in results if r["status"] == "ok"]
    cached = [r for r in results if r["status"] == "cached"]
    errs = [r for r in results if r["status"] == "error"]
    print(f"\nvideos selected={len(vids)} processed={len(done)} cached={len(cached)} errors={len(errs)}")
    for r in errs:
        print("  ERROR", r["video_id"], r["error"])
    reasons: dict[str, int] = {}
    sub: dict[str, int] = {}
    nh = ng = 0
    for v, _, _ in vids:
        jp = D_SHOTS / f"{v}.json"
        if not jp.exists():
            continue
        j = json.loads(jp.read_text())
        if j["skipped"]:
            reasons[j["skipped"]] = reasons.get(j["skipped"], 0) + 1
        for t in j["transitions"]:
            if t["kind"] == "gradual":
                sub[t["subtype"]] = sub.get(t["subtype"], 0) + 1
                ng += 1
            else:
                nh += 1
    print("skipped videos by reason:", reasons or "none")
    print(f"transitions (all selected videos): hard={nh} gradual={ng} subtypes={sub}")
    if len(df):
        print("windows_base.csv (all parts) windows by type x split:")
        print(df.groupby(["type", "split"]).size().unstack(fill_value=0).to_string())
        print("total windows:", len(df), " videos with windows:", df["video_id"].nunique())
    mot = [m for r in done for m in r.get("win_motion", [])]
    if mot:
        print("window motion percentiles (this run) p1/p5/p25/p50/p75/p95:",
              np.round(np.percentile(mot, [1, 5, 25, 50, 75, 95]), 4).tolist())
    el = [r["elapsed_s"] for r in done if "elapsed_s" in r]
    if el:
        print(f"per-video time: mean={np.mean(el):.1f}s max={np.max(el):.1f}s (processed videos)")
    print(f"total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
