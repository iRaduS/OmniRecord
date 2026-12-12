#!/usr/bin/env python3
"""T08: build the L2 (video-bridge generator) training index: clips + per-clip music tokens.

One index row per 33-frame / 24 fps / 832x480 training clip, from three sources:
  r6_intra / r6_gradual  V1 windows (data/v1/windows.csv), existing clips reused (no re-encoding).
  r7_real                R7 real positive cuts re-cut from the raw source video with the exact V1 ffmpeg recipe
                         (scripts/v1/shots_windows.py::extract_clip): frame 16 sits at t_cut_s, exactly one cut per clip.
  r7_synth               R7 synthetic events (hard_cut / dissolve / flash) rendered from two V1 intra clips
                         (win_out | win_in), transition centred at frame 16.

Outputs (relative to $PROJ):
  data/l2/index.csv          one row per clip (columns in INDEX_COLS), paths absolute
  data/l2/music_tokens.npz   tokens (N, 8, 1024) fp16, time (N, 8) float32 [s, clip frame 0 = 0 s], valid (N, 8) bool;
                             row order = index.csv; beats c-4 .. c+3 (c = centre beat; synth: side-0 beats c0-4..c0-1 then
                             side-1 beats c1..c1+3, time = beat time - side centre-beat time + 16/24 s)
  data/l2/summary.json       counts, drops, unique videos, wall time
  data/l2/clips/*.mp4        newly written clips (r7r_*, r7s_*)

Idempotent / resumable: a clip that already exists and passes the ffprobe frame check (33 frames, 832x480, 24 fps)
is skipped; every run rebuilds index / tokens / summary deterministically (seed 0) from the inputs.

Usage: python scripts/l2/build_l2_index.py [--workers 20] [--limit-real-train 1500] [--limit-real-val 120]
       [--limit-synth-train 800] [--limit-synth-val 60] [--no-synth]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

PROJ = Path(os.environ.get("PROJ", Path(__file__).resolve().parents[2]))
DATA = PROJ / "data"
L2 = DATA / "l2"
CLIPS = L2 / "clips"
LOG_PATH = PROJ / "logs/T08_build_l2_index.log"
SEED = 0
FPS = 24                    # clip frame rate [frames/s]
WIN = 33                    # frames per clip
CENTRE_F = 16               # centre frame index (transition / cut position)
OUT_W, OUT_H = 832, 480     # clip size [px]
MIN_GAP_S = 0.75            # min distance of any other transition to the cut [s]
EDGE_S = 1.0                # min distance of a cut to the start / end of the source video [s]
MIN_BEATS = 8               # min beats in the "e" analysis for E windows
HALF = 4                    # music window half width [beats]: beats c-4 .. c+3
SYNTH_KINDS = ("hard_cut", "dissolve", "flash")
FLASH_ALPHA = {0: 1.0, 1: 0.6, 2: 0.3, 3: 0.1}   # white flash alpha vs |frame - 16|
DISSOLVE_F0, DISSOLVE_F1 = 12, 20                 # crossfade frames (inclusive)
FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
INDEX_COLS = ["sample_id", "source", "split", "video_id", "clip_path", "caption", "t_start_s", "centre_s", "shot_a",
              "shot_b", "side0_set", "side0_item", "side0_beat", "side1_set", "side1_item", "side1_beat", "vtrans"]
LOG = logging.getLogger("t08")
_SW: Any = None             # lazily imported scripts/v1/shots_windows.py (per process)


# --------------------------------------------------------------------------------------------- helpers
def setup_logging() -> None:
    """Log to logs/T08_build_l2_index.log (append) and stderr."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    if LOG.handlers:
        return
    fmt = logging.Formatter("%(asctime)s %(process)d %(levelname)s %(message)s")
    for h in (logging.FileHandler(LOG_PATH), logging.StreamHandler(sys.stderr)):
        h.setFormatter(fmt)
        LOG.addHandler(h)


def sw() -> Any:
    """Import scripts/v1/shots_windows.py once per process (ffmpeg recipe + probe_clip, reused verbatim)."""
    global _SW
    if _SW is None:
        spec = importlib.util.spec_from_file_location("t03_shots_windows", PROJ / "scripts/v1/shots_windows.py")
        mod = importlib.util.module_from_spec(spec)          # type: ignore[arg-type]
        sys.modules["t03_shots_windows"] = mod               # required by @dataclass inside the module
        spec.loader.exec_module(mod)                         # type: ignore[union-attr]
        _SW = mod
    return _SW


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV through tmp + rename."""
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def sample_even(groups: dict[str, list], cap: int, rng: np.random.Generator) -> list:
    """Round-robin sample of at most ``cap`` items across groups (videos): one item per group per round, items and
    group order shuffled with ``rng``; groups with fewer items simply run out (their quota goes to the others)."""
    keys = sorted(groups)
    pools = {k: [groups[k][i] for i in rng.permutation(len(groups[k]))] for k in keys}
    out: list = []
    while len(out) < cap and any(pools.values()):
        for k in [keys[i] for i in rng.permutation(len(keys))]:
            if pools[k] and len(out) < cap:
                out.append(pools[k].pop())
    return out


# --------------------------------------------------------------------------------------------- clip workers
def clip_ok(path: Path) -> bool:
    """True if the clip exists and passes the frame check (33 frames, 832x480, 24 fps) via ffprobe -count_frames."""
    return path.exists() and sw().probe_clip(path)


def job_real(a: tuple[str, str, int, list[int], str]) -> tuple[str, str]:
    """Extract one r7_real clip. a = (sample_id, src_path, f0, crop[x,y,w,h], out_path). Returns (sample_id, status)."""
    sid, src, f0, crop, out = a
    outp = Path(out)
    try:
        if clip_ok(outp):
            return sid, "skipped"
        ok = sw().extract_clip(Path(src), f0, tuple(crop), outp)       # type: ignore[arg-type]
        return sid, "ok" if ok else "extract_failed"
    except Exception as e:                                             # noqa: BLE001
        return sid, f"error:{type(e).__name__}:{str(e)[:80]}"


def decode_rgb(path: Path) -> np.ndarray:
    """Decode a clip to (33, 480, 832, 3) uint8 RGB."""
    r = subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-threads", "1", "-i", str(path), "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "-"], capture_output=True, timeout=120, stdin=subprocess.DEVNULL)
    n = len(r.stdout) // (OUT_W * OUT_H * 3)
    if r.returncode != 0 or n != WIN:
        raise RuntimeError(f"decode {path.name}: rc={r.returncode} n={n}")
    return np.frombuffer(r.stdout, np.uint8, n * OUT_W * OUT_H * 3).reshape(n, OUT_H, OUT_W, 3)


def compose(kind: str, fo: np.ndarray, fi: np.ndarray) -> np.ndarray:
    """33-frame composite with the transition centred at frame 16 (see module docstring). uint8 (33, H, W, 3)."""
    out = fo.copy()
    out[CENTRE_F:] = fi[CENTRE_F:]                                    # hard cut at frame 16 (frames 0-15 out, 16-32 in)
    if kind == "dissolve":                                            # linear crossfade over frames 12..20, alpha 0.1..0.9
        n = DISSOLVE_F1 - DISSOLVE_F0 + 1
        for k in range(DISSOLVE_F0, DISSOLVE_F1 + 1):
            a = (k - DISSOLVE_F0 + 1) / (n + 1)
            out[k] = np.rint((1 - a) * fo[k].astype(np.float32) + a * fi[k].astype(np.float32)).astype(np.uint8)
        out[:DISSOLVE_F0], out[DISSOLVE_F1 + 1:] = fo[:DISSOLVE_F0], fi[DISSOLVE_F1 + 1:]
    elif kind == "flash":                                             # white flash, alpha 1.0/0.6/0.3/0.1 at |k-16| = 0..3
        for d, a in FLASH_ALPHA.items():
            for k in {CENTRE_F - d, CENTRE_F + d}:
                out[k] = np.rint((1 - a) * out[k].astype(np.float32) + a * 255.0).astype(np.uint8)
    elif kind != "hard_cut":
        raise ValueError(kind)
    return out


def job_synth(a: tuple[str, str, str, str, str]) -> tuple[str, str]:
    """Render one r7_synth clip. a = (sample_id, kind, win_out_clip, win_in_clip, out_path)."""
    sid, kind, co, ci, out = a
    outp = Path(out)
    tmp = outp.with_name(outp.stem + f".tmp{os.getpid()}.mp4")
    try:
        if clip_ok(outp):
            return sid, "skipped"
        frames = compose(kind, decode_rgb(Path(co)), decode_rgb(Path(ci)))
        cmd = [FFMPEG, "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUT_W}x{OUT_H}",
               "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
               "-pix_fmt", "yuv420p", "-threads", "1", str(tmp)]
        subprocess.run(cmd, input=frames.tobytes(), capture_output=True, timeout=180)
        if tmp.exists() and sw().probe_clip(tmp):
            os.replace(tmp, outp)
            return sid, "ok"
        return sid, "encode_failed"
    except Exception as e:                                             # noqa: BLE001
        return sid, f"error:{type(e).__name__}:{str(e)[:80]}"
    finally:
        if tmp.exists():
            tmp.unlink()


# --------------------------------------------------------------------------------------------- candidates
class Ctx:
    """Shared read-only inputs."""

    def __init__(self) -> None:
        import torch
        from omnimix.data import datasets as ds
        self.torch = torch
        self.store = ds.AnalysisStore(max_items=1024)
        self.bank = ds.ShotBank(DATA / "r5")
        bdf = self.bank.df.set_index("bank_idx")
        self.bank_shot = bdf["shot_id"].to_dict()
        self.by_shot = self.bank.by_shot
        self.cache = set(torch.load(DATA / "v1/text_emb/cache.pt", weights_only=False)["entries"])
        self.win = pd.read_csv(DATA / "v1/windows.csv")
        self.win_by_id = self.win.set_index("window_id")
        self.have_e = {p.stem for p in (DATA / "analysis/e").glob("*.npz")}
        self.have_a1 = {p.stem for p in (DATA / "analysis/a1").glob("*.npz")}

    def shot_key(self, shot_id: Any) -> str:
        """String that is a key of ShotBank.by_shot, or '' (missing)."""
        s = str(shot_id) if isinstance(shot_id, str) else ""
        return s if s in self.by_shot.index else ""

    def shot_from_bank_idx(self, idx: int) -> str:
        """R7 shot_out / shot_in (bank_idx int, -1 = none) -> by_shot key or ''."""
        if idx < 0:
            return ""
        s = self.bank_shot.get(int(idx))
        return s if s is not None and s in self.by_shot.index and int(self.by_shot[s]) == int(idx) else ""

    def centre_beat(self, set_name: str, item: str, centre_s: float) -> int:
        """Index of the beat nearest to ``centre_s`` [s]."""
        return int(np.argmin(np.abs(self.store.get(set_name, item)["beats"] - centre_s)))


def row_template() -> dict[str, Any]:
    """Empty index row."""
    r: dict[str, Any] = {c: "" for c in INDEX_COLS}
    r.update(t_start_s=np.nan, centre_s=np.nan, side0_beat=-1, side1_beat=-1)
    return r


def build_r6(cx: Ctx, drops: Counter) -> list[dict[str, Any]]:
    """Source (a): V1 windows with existing clips (intra / gradual)."""
    out: list[dict[str, Any]] = []
    for r in cx.win.sort_values("window_id").itertuples():
        if r.clip_exists != 1:
            drops["r6:clip_exists=0"] += 1
        elif r.text_cached != 1 or r.caption not in cx.cache:
            drops["r6:caption_not_cached"] += 1
        elif r.qa_flagged != 0:
            drops["r6:qa_flagged"] += 1
        elif r.video_id not in cx.have_e:
            drops["r6:no_e_analysis"] += 1
        elif not (PROJ / r.clip_path).exists():
            drops["r6:clip_file_missing"] += 1
        elif len(cx.store.get("e", r.video_id)["beats"]) < MIN_BEATS:
            drops["r6:e_analysis<8_beats"] += 1
        else:
            t0 = float(r.t_start_s)
            c = t0 + CENTRE_F / FPS
            b = cx.centre_beat("e", r.video_id, c)
            row = row_template()
            row.update(sample_id=r.window_id, source=f"r6_{r.type}", split=r.split, video_id=r.video_id,
                       clip_path=str(PROJ / r.clip_path), caption=r.caption, t_start_s=t0, centre_s=c,
                       shot_a=cx.shot_key(r.shot_a), shot_b=cx.shot_key(r.shot_b), side0_set="e",
                       side0_item=r.video_id, side0_beat=b, side1_set="e", side1_item=r.video_id, side1_beat=b,
                       vtrans="gradual" if r.type == "gradual" else "")
            out.append(row)
    return out


def build_r7_real(cx: Ctx, drops: Counter, caps: dict[str, int], rng: np.random.Generator
                  ) -> tuple[list[dict[str, Any]], list[tuple]]:
    """Source (b): candidate rows (capped, even over videos) + extraction jobs."""
    real = pd.read_parquet(DATA / "r7/real.parquet")
    pos = real[real.label == 1].sort_values(["video_id", "cut_idx"])
    cap_pool: dict[str, dict[str, list]] = {"train": defaultdict(list), "val": defaultdict(list)}
    win = cx.win[(cx.win.text_cached == 1)].copy()
    win["centre"] = (win.t_start_s + win.t_end_s) / 2
    for vid, g in pos.groupby("video_id"):
        sj = DATA / "v1/shots" / f"{vid}.json"
        if not sj.exists():
            drops["r7r:no_shots_json"] += len(g)
            continue
        js = json.load(open(sj))
        src = PROJ / js["src"]["path"]
        crop = js.get("crop")
        if not src.exists() or not crop:
            drops["r7r:raw_video_unavailable"] += len(g)
            continue
        if vid not in cx.have_e:
            drops["r7r:no_e_analysis"] += len(g)
            continue
        dur = min(float(js["src"]["duration"]), js["n_frames"] / FPS)
        others = np.array(sorted(set(float(t["center_s"]) for t in js["transitions"]) | set(g.t_cut_s.astype(float))))
        wv = win[win.video_id == vid]
        if wv.empty:
            drops["r7r:no_cached_caption_window"] += len(g)
            continue
        for r in g.itertuples():
            t = float(r.t_cut_s)
            f0 = int(round(t * FPS)) - CENTRE_F
            dd = np.abs(others - t)
            dd = dd[dd > 1e-3]                                         # exclude the cut itself
            if t < EDGE_S or t > dur - EDGE_S or f0 < 0:
                drops["r7r:near_video_edge"] += 1
            elif dd.size and dd.min() < MIN_GAP_S:
                drops["r7r:neighbour_cut<0.75s"] += 1
            else:
                cap_pool[r.split][vid].append((r, src, f0, crop, wv))
    rows: list[dict[str, Any]] = []
    jobs: list[tuple] = []
    for split in ("train", "val"):
        elig = sum(len(v) for v in cap_pool[split].values())
        picked = sample_even(cap_pool[split], caps[split], rng)
        drops[f"r7r:not_sampled(cap {caps[split]},{split})"] += elig - len(picked)
        LOG.info("r7_real %s: eligible=%d videos=%d picked=%d", split, elig, len(cap_pool[split]), len(picked))
        for r, src, f0, crop, wv in sorted(picked, key=lambda x: (x[0].video_id, x[0].cut_idx)):
            sid = f"r7r_{r.video_id}_{int(r.cut_idx):04d}"
            clip = CLIPS / f"{sid}.mp4"
            t0 = f0 / FPS
            j = int(np.argmin(np.abs(wv.centre.to_numpy() - float(r.t_cut_s))))
            cap_text = wv.caption.iloc[j]
            assert cap_text in cx.cache
            b = cx.centre_beat("e", r.video_id, float(r.t_cut_s))
            row = row_template()
            row.update(sample_id=sid, source="r7_real", split=split, video_id=r.video_id, clip_path=str(clip),
                       caption=cap_text, t_start_s=t0, centre_s=t0 + CENTRE_F / FPS,
                       shot_a=cx.shot_from_bank_idx(int(r.shot_out)), shot_b=cx.shot_from_bank_idx(int(r.shot_in)),
                       side0_set="e", side0_item=r.video_id, side0_beat=b, side1_set="e", side1_item=r.video_id,
                       side1_beat=b, vtrans="gradual" if r.kind_cut == "gradual" else "hard_cut")
            rows.append(row)
            jobs.append((sid, str(src), f0, list(crop), str(clip)))
    return rows, jobs


def build_r7_synth(cx: Ctx, drops: Counter, caps: dict[str, int], rng: np.random.Generator
                   ) -> tuple[list[dict[str, Any]], list[tuple]]:
    """Source (c): candidate rows (capped, balanced over the three transition kinds) + render jobs."""
    syn = pd.read_parquet(DATA / "r7/synth.parquet")
    syn = syn[syn.vtrans_name.isin(SYNTH_KINDS)].sort_values("eid")
    w = cx.win_by_id
    pool: dict[str, dict[str, list]] = {"train": defaultdict(list), "val": defaultdict(list)}
    for r in syn.itertuples():
        wo, wi = r.win_out, r.win_in
        if wo not in w.index or wi not in w.index or w.clip_exists[wo] != 1 or w.clip_exists[wi] != 1 \
                or not (PROJ / w.clip_path[wo]).exists() or not (PROJ / w.clip_path[wi]).exists():
            drops["r7s:win_clip_missing"] += 1
        elif w.qa_flagged[wo] != 0 or w.qa_flagged[wi] != 0:
            drops["r7s:win_qa_flagged"] += 1
        elif w.text_cached[wi] != 1 or w.caption[wi] not in cx.cache:
            drops["r7s:caption_not_cached"] += 1
        elif r.a_id not in cx.have_a1 or r.b_id not in cx.have_a1:
            drops["r7s:no_a1_analysis"] += 1
        elif w.split[wo] != r.split or w.split[wi] != r.split:
            drops["r7s:holdout_violation(video split != event split)"] += 1
        else:
            na = len(cx.store.get("a1", r.a_id)["beats"])
            nb = len(cx.store.get("a1", r.b_id)["beats"])
            if not (0 <= r.a_center_beat < na and 0 <= r.b_center_beat < nb):
                drops["r7s:centre_beat_out_of_range"] += 1
            else:
                pool[r.split][r.vtrans_name].append(r)
    rows: list[dict[str, Any]] = []
    jobs: list[tuple] = []
    for split in ("train", "val"):
        elig = sum(len(v) for v in pool[split].values())
        picked = sample_even(pool[split], caps[split], rng)                  # balanced over transition kinds
        drops[f"r7s:not_sampled(cap {caps[split]},{split})"] += elig - len(picked)
        LOG.info("r7_synth %s: eligible=%d (%s) picked=%d", split, elig,
                 {k: len(v) for k, v in pool[split].items()}, len(picked))
        for r in sorted(picked, key=lambda x: x.eid):
            clip = CLIPS / f"{r.eid}.mp4"
            row = row_template()
            row.update(sample_id=r.eid, source="r7_synth", split=split, video_id=str(w.video_id[r.win_out]),
                       clip_path=str(clip), caption=w.caption[r.win_in],
                       shot_a=cx.shot_from_bank_idx(int(r.shot_out)), shot_b=cx.shot_from_bank_idx(int(r.shot_in)),
                       side0_set="a1", side0_item=r.a_id, side0_beat=int(r.a_center_beat), side1_set="a1",
                       side1_item=r.b_id, side1_beat=int(r.b_center_beat), vtrans=r.vtrans_name)
            rows.append(row)
            jobs.append((r.eid, r.vtrans_name, str(PROJ / w.clip_path[r.win_out]), str(PROJ / w.clip_path[r.win_in]),
                         str(clip)))
    return rows, jobs


# --------------------------------------------------------------------------------------------- music tokens
def music_tokens(cx: Ctx, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """tokens (N, 8, 1024) fp16, time (N, 8) f32, valid (N, 8) bool via omnimix.core.gather_windows."""
    import torch
    from omnimix.core import gather_windows
    N = len(df)
    tok = np.zeros((N, 2 * HALF, 1024), np.float16)
    tim = np.zeros((N, 2 * HALF), np.float32)
    val = np.zeros((N, 2 * HALF), bool)
    tcache: dict[tuple[str, str], Any] = {}

    def window(set_name: str, item: str, c: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(tokens (8,1024) f32, beat times (8,) s, ok (8,) bool, centre-beat time [s]) for beats c-4 .. c+3."""
        d = cx.store.get(set_name, item)
        key = (set_name, item)
        if key not in tcache:
            if len(tcache) > 64:
                tcache.clear()
            tcache[key] = torch.from_numpy(d["mert"].astype(np.float32))
        n = d["mert"].shape[0]
        win, rel, ok = gather_windows(tcache[key][None], centers=torch.tensor([[c]]), half_width=HALF,
                                      valid=torch.ones(1, n, dtype=torch.bool))
        idx = np.clip(c + rel[0, 0].numpy().astype(np.int64), 0, len(d["beats"]) - 1)
        ok_np = ok[0, 0].numpy()
        bt = np.where(ok_np, d["beats"][idx], 0.0)
        return win[0, 0].numpy() * ok_np[:, None], bt, ok_np, float(d["beats"][min(max(c, 0), len(d["beats"]) - 1)])

    for i, r in enumerate(df.itertuples()):
        if r.source == "r7_synth":
            w0, t0, ok0, c0 = window(r.side0_set, r.side0_item, int(r.side0_beat))
            w1, t1, ok1, c1 = window(r.side1_set, r.side1_item, int(r.side1_beat))
            sh = CENTRE_F / FPS
            tok[i] = np.concatenate([w0[:HALF], w1[HALF:]]).astype(np.float16)
            tim[i] = np.concatenate([np.where(ok0[:HALF], t0[:HALF] - c0 + sh, 0.0),
                                     np.where(ok1[HALF:], t1[HALF:] - c1 + sh, 0.0)])
            val[i] = np.concatenate([ok0[:HALF], ok1[HALF:]])
        else:
            w0, t0, ok0, _ = window(r.side0_set, r.side0_item, int(r.side0_beat))
            tok[i] = w0.astype(np.float16)
            tim[i] = np.where(ok0, t0 - float(r.t_start_s), 0.0)
            val[i] = ok0
    assert np.isfinite(tok.astype(np.float32)).all() and np.isfinite(tim).all(), "non-finite music tokens / times"
    return {"tokens": tok, "time": tim, "valid": val}



def _gray(path: str) -> np.ndarray:
    """Decode a clip to (n, 60, 104) float32 gray (n = 33 expected)."""
    r = subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-i", path, "-vf", "scale=104:60,format=gray", "-f",
                        "rawvideo", "-"], capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, 60, 104).astype(np.float32)


def alignment_check(df: pd.DataFrame, cx: "Ctx", n: int = 100) -> dict[str, Any]:
    """Sanity checks on a seeded sample of clips (104x60 gray).

    r7_real hard cuts: largest consecutive-frame difference is between frames 15 and 16 ("exact") / within one frame
    ("within1").  r7_synth: frames far from the transition (0-9 and 23-32) match win_out / win_in within 5 gray levels,
    and the centre frames match the recipe (hard_cut: frame 15 = out, 16 = in; dissolve: frame 16 = 0.5 out + 0.5 in
    within 8 levels; flash: frame 16 brighter than 240)."""
    rng = np.random.default_rng(SEED)
    out: dict[str, Any] = {}
    g = df[(df.source == "r7_real") & (df.vtrans == "hard_cut")]
    ex = w1 = tot = 0
    for p in g.clip_path.iloc[rng.permutation(len(g))[:n]]:
        x = _gray(p)
        if len(x) != WIN:
            continue
        k = int(np.argmax(np.abs(np.diff(x, axis=0)).mean((1, 2))))
        tot, ex, w1 = tot + 1, ex + int(k == CENTRE_F - 1), w1 + int(abs(k - (CENTRE_F - 1)) <= 1)
    out["r7_real_hard"] = {"checked": tot, "exact": ex, "within1": w1}
    syn = pd.read_parquet(DATA / "r7/synth.parquet").set_index("eid")
    w = cx.win_by_id
    for kind in SYNTH_KINDS:
        g = df[(df.source == "r7_synth") & (df.vtrans == kind)]
        far = ctr = tot = 0
        for r in g.iloc[rng.permutation(len(g))[:n // 2]].itertuples():
            o, i, c = (_gray(str(PROJ / w.clip_path[syn.win_out[r.sample_id]])),
                       _gray(str(PROJ / w.clip_path[syn.win_in[r.sample_id]])), _gray(r.clip_path))
            if not (len(o) == len(i) == len(c) == WIN):
                continue
            tot += 1
            far += int(np.abs(c[:10] - o[:10]).mean() < 5 and np.abs(c[23:] - i[23:]).mean() < 5) \
                if kind != "flash" else int(np.abs(c[:12] - o[:12]).mean() < 5 and np.abs(c[21:] - i[21:]).mean() < 5)
            if kind == "hard_cut":
                ctr += int(np.abs(c[15] - o[15]).mean() < 5 and np.abs(c[16] - i[16]).mean() < 5)
            elif kind == "dissolve":
                ctr += int(np.abs(c[16] - 0.5 * (o[16] + i[16])).mean() < 8)
            else:
                ctr += int(c[16].mean() > 240)
        out[f"r7_synth_{kind}"] = {"checked": tot, "far_frames_match_sources": far, "centre_frames_match_recipe": ctr}
    return out


# --------------------------------------------------------------------------------------------- main
def run_pool(fn: Any, jobs: list[tuple], workers: int, name: str) -> dict[str, str]:
    """Run ``jobs`` through ``fn`` in a process pool; returns {sample_id: status}."""
    res: dict[str, str] = {}
    t0 = time.time()
    if not jobs:
        return res
    with Pool(min(workers, len(jobs))) as p:
        for k, (sid, st) in enumerate(p.imap_unordered(fn, jobs, chunksize=4), 1):
            res[sid] = st
            if k % 200 == 0 or k == len(jobs):
                LOG.info("%s: %d/%d done (%.0fs) %s", name, k, len(jobs), time.time() - t0, dict(Counter(res.values())))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit-real-train", type=int, default=1500)
    ap.add_argument("--limit-real-val", type=int, default=120)
    ap.add_argument("--limit-synth-train", type=int, default=800)
    ap.add_argument("--limit-synth-val", type=int, default=60)
    ap.add_argument("--no-synth", action="store_true", help="skip part (c)")
    a = ap.parse_args()
    assert a.workers <= 24
    setup_logging()
    t_start = time.time()
    rng = np.random.default_rng(SEED)
    CLIPS.mkdir(parents=True, exist_ok=True)
    cx = Ctx()
    drops: Counter = Counter()
    rows = build_r6(cx, drops)
    LOG.info("r6 rows: %d", len(rows))
    r_rows, r_jobs = build_r7_real(cx, drops, {"train": a.limit_real_train, "val": a.limit_real_val}, rng)
    s_rows, s_jobs = ([], []) if a.no_synth else build_r7_synth(
        cx, drops, {"train": a.limit_synth_train, "val": a.limit_synth_val}, rng)
    st_r = run_pool(job_real, r_jobs, a.workers, "r7_real")
    st_s = run_pool(job_synth, s_jobs, a.workers, "r7_synth")
    status = Counter(v.split(":")[0] if v.startswith("error") else v for v in list(st_r.values()) + list(st_s.values()))
    for v in sorted({v for v in list(st_r.values()) + list(st_s.values()) if v.startswith("error")})[:5]:
        LOG.warning("job error sample: %s", v)
    LOG.info("clip job status: %s", dict(status))
    for src, strows, st in (("r7r", r_rows, st_r), ("r7s", s_rows, st_s)):
        for r in strows:
            s = st.get(r["sample_id"], "missing")
            if s in ("ok", "skipped"):
                rows.append(r)
            else:
                drops[f"{src}:clip_{s.split(':')[0]}"] += 1
    df = pd.DataFrame(rows, columns=INDEX_COLS)
    assert df.sample_id.is_unique, "duplicate sample_id"
    assert df.caption.isin(cx.cache).all(), "caption not in the umT5 cache"
    assert df.clip_path.map(lambda p: Path(p).exists()).all()
    # hold-out by source video (synth: win_out and win_in videos)
    vsplit: dict[str, set[str]] = defaultdict(set)
    for r in df.itertuples():
        vsplit[r.video_id].add(r.split)
    syn_in = pd.read_parquet(DATA / "r7/synth.parquet").set_index("eid").win_in
    for r in df[df.source == "r7_synth"].itertuples():
        vsplit[str(cx.win_by_id.video_id[syn_in[r.sample_id]])].add(r.split)
    bad = {v: s for v, s in vsplit.items() if len(s) > 1}
    assert not bad, f"hold-out violated for videos: {list(bad)[:5]}"
    # music tokens
    mt = music_tokens(cx, df)
    # shot-id sanity
    for c in ("shot_a", "shot_b"):
        assert df[c].map(lambda s: s == "" or s in cx.by_shot.index).all()
    L2.mkdir(parents=True, exist_ok=True)
    tmp_npz = L2 / "music_tokens.tmp.npz"
    np.savez(tmp_npz, **mt)
    os.replace(tmp_npz, L2 / "music_tokens.npz")
    atomic_csv(df, L2 / "index.csv")
    cap_tr = df[(df.source == "r7_real")].caption.str.contains("transition")
    summary = {
        "counts_source_split": {s: {sp: int(((df.source == s) & (df.split == sp)).sum()) for sp in ("train", "val")}
                                for s in sorted(df.source.unique())},
        "total_rows": int(len(df)), "rows_by_split": df.split.value_counts().to_dict(),
        "unique_videos_by_split": {sp: int(df[df.split == sp].video_id.nunique()) for sp in ("train", "val")},
        "unique_videos_incl_synth_win_in": {sp: sum(1 for s in vsplit.values() if s == {sp}) for sp in ("train", "val")},
        "synth_vtrans_counts": {f"{k[0]}/{k[1]}": int(v) for k, v in
                                df[df.source == "r7_synth"].groupby(["split", "vtrans"]).size().items()},
        "r7_real_vtrans_counts": df[df.source == "r7_real"].vtrans.value_counts().to_dict(),
        "drops_by_reason": dict(sorted(drops.items())),
        "clip_job_status": dict(status),
        "total_clips_in_index": int(len(df)),
        "new_clips_in_data_l2_clips": int(sum(Path(p).parent == CLIPS for p in df.clip_path)),
        "reused_v1_clips": int(sum(Path(p).parent != CLIPS for p in df.clip_path)),
        "r7_real_captions_mentioning_transition": int(cap_tr.sum()),
        "r7_real_hardcut_with_transition_caption": int((cap_tr & (df[df.source == "r7_real"].vtrans == "hard_cut")).sum()),
        "shot_a_missing": int((df.shot_a == "").sum()), "shot_b_missing": int((df.shot_b == "").sum()),
        "rows_with_valid_beat_abs_time_gt_6s": int(((np.abs(mt["time"]) > 6) & mt["valid"]).any(1).sum()),
        "alignment_check": alignment_check(df, cx),
        "music_valid_fraction": float(mt["valid"].mean()), "music_rows_all_valid": int(mt["valid"].all(1).sum()),
        "time_range_s": [float(mt["time"][mt["valid"]].min()), float(mt["time"][mt["valid"]].max())],
        "seed": SEED, "caps": {"real_train": a.limit_real_train, "real_val": a.limit_real_val,
                                "synth_train": a.limit_synth_train, "synth_val": a.limit_synth_val},
        "wall_time_s": round(time.time() - t_start, 1),
    }
    tmp = L2 / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1, default=str))
    os.replace(tmp, L2 / "summary.json")
    LOG.info("done: %d rows in %.0fs", len(df), time.time() - t_start)


if __name__ == "__main__":
    main()
