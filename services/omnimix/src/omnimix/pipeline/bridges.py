"""Transitions: cut geometry on the 24 fps output timeline, generated video bridges and programmatic transitions.

Geometry: shot ``i`` owns output frames [F0_i, F1_i) (F = round(t * 24)); the transition after it is centred on the
cut frame C = F1_i and occupies [C - a, C + b) with a = D // 2, b = D - a (D frames). Programmatic transitions blend
the outgoing shot (read past its out point) with the incoming one (read before its in point). A generated bridge
(Wan2.2-Fun-5B-InP via ``scripts/gen_bridges.py``, base or base + the newest L1 LoRA in ``runs/L1``) replaces that
window: it is conditioned on the outgoing shot's frame at C - a and the incoming shot's frame at C + b - 1, so its
first and last frames continue the real footage. Bridges run as one worker process per GPU (``--gpus``, sharded).
QA: a bridge with non-finite values or black frames, or a failed worker, falls back to a luma fade.

Programmatic transitions (uint8 RGB numpy, t in (0, 1) across the window): ``dissolve``, ``luma_fade`` (luma-keyed
wipe, also the generated-bridge fallback), ``flash`` (white flash peaking at the cut), ``zoom_blur`` (zoom-in/out with
radial blur), ``whip_pan`` (horizontal push with motion blur), ``glitch`` (freeze/stutter + RGB split);
``hard_cut``/``match_cut`` have D = 0.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from omnimix.pipeline.common import FPS, OUT_H, OUT_W, PROJ, RunLog, run

KOHYA = "lora_diffusion_pytorch_model_compatible_with_comfyui.safetensors"
BRIDGE_RES = {480: (480, 832), 704: (704, 1280)}


# ============================================================================== geometry
def timeline(edl: Dict[str, Any], video_bridges: str, log: Optional[RunLog] = None) -> Dict[str, Any]:
    """Frame geometry of shots and cuts. ``render`` per cut: generated | <programmatic name> | hard_cut."""
    n_frames = int(round(edl["duration_s"] * FPS))
    shots = []
    for i, s in enumerate(edl["shots"]):
        f0 = int(round(s["t_in_s"] * FPS))
        f1 = n_frames if i == len(edl["shots"]) - 1 else int(round(s["t_out_s"] * FPS))
        shots.append({"index": i, "F0": f0, "F1": f1, "path": s["path"], "src_in_s": s["src_in_s"],
                      "src_out_s": s["src_out_s"], "speed": s["speed"], "shot": s["shot"]})
    cuts = []
    b_prev = 0
    for i, s in enumerate(edl["shots"][:-1]):
        tr = s["transition_out"]
        typ = tr["type"]
        D = int(tr.get("bridge_frames", 0)) if typ == "generated_bridge" else int(round(tr["duration_s"] * FPS))
        render = typ
        if typ == "generated_bridge" and video_bridges == "none":
            render = "luma_fade"
        if typ in ("hard_cut", "match_cut"):
            D, render = 0, "hard_cut"
        C = shots[i]["F1"]
        len_a = shots[i]["F1"] - shots[i]["F0"] - b_prev
        len_b = shots[i + 1]["F1"] - shots[i + 1]["F0"]
        a, b = D // 2, D - D // 2
        if D and (a > len_a or b > len_b // 2):
            a2, b2 = min(a, max(0, len_a)), min(b, len_b // 2)
            if log:
                log.info(f"cut {i}: {render} window {D} frames shrunk to {a2 + b2} (short shots)")
            if render == "generated_bridge":
                render = "luma_fade"
            a, b, D = a2, b2, a2 + b2
        if D == 0:
            render = "hard_cut"
        if render == "generated_bridge":
            render = "generated"
        cuts.append({"index": i, "C": C, "D": D, "a": a, "b": b, "type": typ, "render": render})
        b_prev = b
    return {"n_frames": n_frames, "shots": shots, "cuts": cuts}


def src_time(shot: Dict[str, Any], f: int) -> float:
    """Source time (s) of output frame ``f`` for a shot (may lie outside its in/out points)."""
    return shot["src_in_s"] + (f - shot["F0"]) / FPS * shot["speed"]


# ============================================================================== programmatic transitions
def _smooth(t: np.ndarray) -> np.ndarray:
    return t * t * (3 - 2 * t)


def _zoom(img: np.ndarray, s: float) -> np.ndarray:
    import cv2
    if s <= 1.0001:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, s)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def transition_frames(kind: str, A: np.ndarray, B: np.ndarray, seed: int = 0) -> np.ndarray:
    """Blend D frames of the outgoing shot ``A`` and the incoming ``B`` (uint8 (D, H, W, 3)) -> (D, H, W, 3)."""
    import cv2
    D = len(A)
    t = (np.arange(D) + 0.5) / D
    out = np.empty_like(A)
    Af, Bf = A.astype(np.float32), B.astype(np.float32)
    rng = np.random.default_rng(seed)
    for i in range(D):
        ti = float(t[i])
        if kind == "dissolve":
            o = Af[i] * (1 - ti) + Bf[i] * ti
        elif kind == "luma_fade":
            y = cv2.cvtColor(A[i], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            y = cv2.GaussianBlur(y, (0, 0), 6)
            m = np.clip((ti * 1.5 - y * 0.5 - 0.25) / 0.25 + 0.5, 0, 1)[..., None]
            o = Af[i] * (1 - m) + Bf[i] * m
        elif kind == "flash":
            base = Af[i] if ti < 0.5 else Bf[i]
            w = (1 - abs(2 * ti - 1)) ** 0.6
            o = base + (255.0 - base) * w
        elif kind == "zoom_blur":
            base = A[i] if ti < 0.5 else B[i]
            w = 1 - abs(2 * ti - 1)
            s = 1 + 0.35 * w if ti < 0.5 else 1 + 0.35 * w
            o = np.mean([_zoom(base, s * (1 + 0.04 * k * w)).astype(np.float32) for k in range(4)], 0)
        elif kind == "whip_pan":
            W = A.shape[2]
            x = int(round(_smooth(np.array(ti)) * W))
            o = np.concatenate([Af[i][:, x:], Bf[i][:, :x]], 1) if x > 0 else Af[i].copy()
            k = int(1 + 60 * (1 - abs(2 * ti - 1)))
            o = cv2.blur(o, (k, 1)) if k > 1 else o
        elif kind == "glitch":
            src = Af if ti < 0.5 else Bf
            j = (i // 3) * 3                                   # stutter: hold every 3rd frame
            o = src[min(j, D - 1)].copy()
            sh = int(rng.integers(4, 18))
            o[..., 0] = np.roll(o[..., 0], sh, 1)
            o[..., 2] = np.roll(o[..., 2], -sh, 1)
            if rng.random() < 0.4:
                y0 = int(rng.integers(0, o.shape[0] - 40))
                o[y0:y0 + 40] = np.roll(o[y0:y0 + 40], int(rng.integers(-60, 60)), 1)
        else:                                                  # unknown -> dissolve
            o = Af[i] * (1 - ti) + Bf[i] * ti
        out[i] = np.clip(o, 0, 255).astype(np.uint8)
    return out


# ============================================================================== generated bridges
def l1_checkpoint() -> Optional[Path]:
    """Newest L1 checkpoint dir in runs/L1 with the kohya LoRA file, or None."""
    cks = [p for p in (PROJ / "runs" / "L1").glob("checkpoint-*") if (p / KOHYA).exists()]
    return max(cks, key=lambda p: int(p.name.split("-")[-1])) if cks else None


def l2_checkpoint() -> Optional[Path]:
    """L2 adapter checkpoint (T08 output) usable by ``scripts/gen_bridges_l2.py``, or None."""
    root = PROJ / "runs" / "L2"
    if not (PROJ / "scripts" / "gen_bridges_l2.py").exists():
        return None
    cks = sorted((p for p in root.glob("checkpoint-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[-1]))
    return cks[-1] if cks else None


def resolve_video(video_bridges: str, adapters: str, log: RunLog) -> Dict[str, Any]:
    """Requested switches -> what is actually used (missing checkpoints -> fallback + warning)."""
    used: Dict[str, Any] = {"video_bridges": video_bridges, "lora": None, "adapters": "off", "adapter_ckpt": None}
    if video_bridges == "lora":
        ck = l1_checkpoint()
        if ck is None:
            log.warn("video bridges: no L1 checkpoint with a LoRA file in runs/L1 -> base Wan2.2-Fun-5B-InP")
            used["video_bridges"] = "base"
        else:
            used["lora"] = str(ck)
    if adapters == "on":
        if video_bridges == "none":
            log.warn("adapters: --adapters on has no effect with --video-bridges none")
        elif used["video_bridges"] != "lora":
            log.warn("adapters: the L2 adapters sit on the LoRA'd model; no LoRA in use -> adapters off")
        else:
            ck2 = l2_checkpoint()
            if ck2 is None:
                log.warn("adapters: no L2 adapter checkpoint (runs/L2/checkpoint-*) with scripts/gen_bridges_l2.py "
                         "-> adapters off")
            else:
                used.update(adapters="on", adapter_ckpt=str(ck2))
    return used


def pick_caption(scene: str, tod: str, camera: str) -> str:
    """Bridge prompt from the T03 vocabulary, restricted to captions with a cached fp32 umT5 embedding."""
    import pandas as pd
    from omnimix.captions import build_caption
    want = build_caption(scene, tod, camera)
    try:
        df = pd.read_csv(PROJ / "data/v1/windows.csv", usecols=["caption", "text_cached"])
        cached = df[df["text_cached"].astype(str).isin(["1", "True", "true"])]["caption"].value_counts()
    except Exception:  # noqa: BLE001
        return want
    if want in cached.index or cached.empty:
        return want
    parts = want.split(", ")                  # [trigger, scene phrase, time phrase, camera phrase]
    for k in (2, 1):                          # same scene + time of day, then same scene
        hits = [c for c in cached.index if c.split(", ")[1:1 + k] == parts[1:1 + k] and "transition" not in c]
        if hits:
            return hits[0]
    return str(cached.index[0])


def frame_at(path: str, t: float, out_png: Path) -> None:
    """Grab the proxy frame at source time ``t`` (s, clamped to the clip) as PNG."""
    from omnimix.pipeline.common import ffprobe
    dur = float(ffprobe(path)["video_duration"] or 0)
    t = min(max(0.0, t), max(0.0, dur - 1.5 / FPS))
    run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{t:.4f}", "-i", path, "-frames:v", "1", str(out_png)])


def generate_bridges(edl: Dict[str, Any], tl: Dict[str, Any], rows: Sequence[Dict[str, Any]], used: Dict[str, Any],
                     res: int, gpus: Sequence[int], seed: int, steps: int, work: Path, log: RunLog,
                     mem_cap_gib: float = 0.0, timeout_s: float = 4 * 3600) -> Dict[int, Dict[str, Any]]:
    """Generate every ``render == generated`` cut. Returns cut index -> bridge row (``mp4`` or ``fallback``)."""
    jobs = [c for c in tl["cuts"] if c["render"] == "generated"]
    out: Dict[int, Dict[str, Any]] = {}
    if not jobs:
        return out
    bdir = work / "bridges"
    bdir.mkdir(parents=True, exist_ok=True)
    proxy = {r["path"]: r["proxy"] for r in rows}
    tags = {r["shot_id"]: r for r in rows}
    pairs = []
    for c in jobs:
        sa, sb = tl["shots"][c["index"]], tl["shots"][c["index"] + 1]
        ea, eb = edl["shots"][c["index"]], edl["shots"][c["index"] + 1]
        pa, pb = bdir / f"cut{c['index']:03d}_start.png", bdir / f"cut{c['index']:03d}_end.png"
        frame_at(proxy.get(sa["path"], sa["path"]), src_time(sa, c["C"] - c["a"]), pa)
        frame_at(proxy.get(sb["path"], sb["path"]), src_time(sb, c["C"] + c["b"] - 1), pb)
        r = tags.get(ea["shot_id"], {})
        cap = pick_caption(r.get("scene", "crowd"), r.get("tod", "night"), r.get("camera", "handheld"))
        pairs.append({"pair_id": f"cut{c['index']:03d}", "kind": "pipeline", "start_image": str(pa),
                      "end_image": str(pb), "caption": cap, "frames": c["D"]})
    (bdir / "pairs.json").write_text(json.dumps(pairs, indent=1))
    H, W = BRIDGE_RES[res]
    frames = sorted({p["frames"] for p in pairs})
    script = "gen_bridges_l2.py" if used["adapters"] == "on" else "gen_bridges.py"
    procs = []
    t0 = time.time()
    for fr in frames:
        sub = [p for p in pairs if p["frames"] == fr]
        pj = bdir / f"pairs_{fr}.json"
        pj.write_text(json.dumps(sub, indent=1))
        n_sh = min(len(gpus), len(sub))
        for i in range(n_sh):
            cmd = [sys.executable, str(PROJ / "scripts" / script), "--pairs", str(pj), "--shard", str(i),
                   "--num-shards", str(n_sh), "--frames", str(fr), "--height", str(H), "--width", str(W),
                   "--steps", str(steps), "--seed", str(seed), "--out", str(bdir / f"gpu{gpus[i]}")]
            if used["lora"]:
                cmd += ["--lora", used["lora"]]
            if used["adapters"] == "on":
                cmd += ["--adapters", used["adapter_ckpt"]]
            if mem_cap_gib:
                cmd += ["--mem-cap-gib", str(mem_cap_gib)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpus[i]))
            lf = open(bdir / f"worker_gpu{gpus[i]}_{fr}.log", "w")
            procs.append((subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=str(PROJ)), lf,
                          gpus[i]))
            # several frame groups on one GPU would compete for memory: run groups sequentially per GPU
        if len(frames) > 1:
            for p, lf, g in procs:
                _wait(p, lf, g, t0 + timeout_s, log)
            procs = []
    for p, lf, g in procs:
        _wait(p, lf, g, t0 + timeout_s, log)
    rows_by_pair: Dict[str, Dict[str, Any]] = {}
    for jl in bdir.glob("gpu*/bridges.jsonl"):
        for line in jl.read_text().splitlines():
            try:
                r = json.loads(line)
                rows_by_pair[r["pair_id"]] = r
            except Exception:  # noqa: BLE001
                pass
    for c, p in zip(jobs, pairs):
        r = rows_by_pair.get(p["pair_id"])
        if r is None or r.get("nonfinite", 1) or r.get("black_frames", 1) or not Path(r.get("mp4", "")).exists():
            log.warn(f"bridge {p['pair_id']}: missing or failed QA ({'no row' if r is None else 'nan/black'}) "
                     "-> luma fade")
            out[c["index"]] = {"fallback": "luma_fade", "row": r, "caption": p["caption"]}
        else:
            out[c["index"]] = {"mp4": r["mp4"], "row": r, "caption": p["caption"]}
    log.info(f"video bridges: {sum('mp4' in v for v in out.values())}/{len(jobs)} generated in "
             f"{time.time() - t0:.0f} s on GPUs {list(gpus)} at {H}x{W}, {steps} steps")
    return out


def _wait(p: subprocess.Popen, lf, gpu: int, deadline: float, log: RunLog) -> None:
    try:
        p.wait(timeout=max(1.0, deadline - time.time()))
    except subprocess.TimeoutExpired:
        log.warn(f"bridge worker on GPU {gpu} timed out -> terminated")
        p.terminate()
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    lf.close()
    if p.returncode not in (0, None):
        log.warn(f"bridge worker on GPU {gpu} exited rc={p.returncode} (see its log in work/bridges)")


def load_bridge_frames(mp4: str, n: int) -> np.ndarray:
    """Bridge video -> (n, 704, 1280, 3) uint8: cover-scaled to the output size, padded/cropped to n frames."""
    vf = (f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase:flags=bicubic,crop={OUT_W}:{OUT_H}")
    buf = run(["ffmpeg", "-nostdin", "-v", "error", "-i", mp4, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-"]).stdout
    k = len(buf) // (OUT_W * OUT_H * 3)
    fr = np.frombuffer(buf[: k * OUT_W * OUT_H * 3], np.uint8).reshape(k, OUT_H, OUT_W, 3)
    if k == 0:
        raise ValueError(f"no frames in {mp4}")
    if k < n:
        fr = np.concatenate([fr, np.repeat(fr[-1:], n - k, 0)])
    return fr[:n]
