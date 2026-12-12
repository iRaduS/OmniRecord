"""Final assembly: EDL + clip proxies + transitions/bridges -> 1280x704 / 24 fps H.264 (CRF 18) video, muxed with
the mix as AAC 320 kbit/s. Frames are streamed shot by shot into one ffmpeg encoder (raw RGB on stdin), so memory
holds at most one shot plus a transition window.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from omnimix.pipeline.analysis import read_frames
from omnimix.pipeline.bridges import load_bridge_frames, src_time, transition_frames
from omnimix.pipeline.common import FPS, OUT_H, OUT_W, RunLog, ffprobe, run


def _shot_frames(shot: Dict[str, Any], proxy: str, f_lo: int, f_hi: int) -> np.ndarray:
    """Output frames [f_lo, f_hi) of a shot read from its proxy (held at the clip edges)."""
    n = f_hi - f_lo
    if n <= 0:
        return np.zeros((0, OUT_H, OUT_W, 3), np.uint8)
    t0 = src_time(shot, f_lo)
    pre = 0
    if t0 < 0:
        pre = int(np.ceil(-t0 / shot["speed"] * FPS))
        t0 = 0.0
    fr = read_frames(proxy, OUT_W, OUT_H, start_s=t0, n=n - pre, speed=shot["speed"])
    if len(fr) == 0:
        fr = read_frames(proxy, OUT_W, OUT_H, start_s=max(0.0, t0 - 1.0), n=1)
    if len(fr) == 0:
        fr = np.zeros((1, OUT_H, OUT_W, 3), np.uint8)
    if pre:
        fr = np.concatenate([np.repeat(fr[:1], pre, 0), fr])
    if len(fr) < n:
        fr = np.concatenate([fr, np.repeat(fr[-1:], n - len(fr), 0)])
    return fr[:n]


def render_video(edl: Dict[str, Any], tl: Dict[str, Any], rows: Sequence[Dict[str, Any]],
                 bridges: Dict[int, Dict[str, Any]], out_mp4: Path, log: RunLog, seed: int = 0,
                 threads: int = 8, end_blend: int = 0) -> Dict[str, Any]:
    """Write the silent video; returns per-cut render info (what was actually drawn).
    ``end_blend`` N > 0 (T12, opt-in): the last N frames of each generated bridge are crossfaded toward the real
    frame that follows the bridge (``omnimix.t12.end_blend``)."""
    proxy = {r["path"]: r["proxy"] for r in rows}
    enc = subprocess.Popen(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{OUT_W}x{OUT_H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast",
                            "-crf", "18", "-pix_fmt", "yuv420p", "-threads", str(threads), "-r", str(FPS),
                            str(out_mp4)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    written = 0
    drawn = []
    cuts = {c["index"]: c for c in tl["cuts"]}
    prev_tail = None          # outgoing shot frames for the window of the previous cut [C - a, C + b)
    try:
        for i, sh in enumerate(tl["shots"]):
            p = proxy.get(sh["path"], sh["path"])
            cin = cuts.get(i - 1)
            cout = cuts.get(i)
            a_in, b_in = (cin["a"], cin["b"]) if cin else (0, 0)
            a_out, b_out = (cout["a"], cout["b"]) if cout else (0, 0)
            fr = _shot_frames(sh, p, sh["F0"] - a_in, sh["F1"] + b_out)   # indices relative to F0 - a_in
            off = sh["F0"] - a_in
            if cin is not None and cin["D"] > 0:                       # window of the incoming transition
                B = fr[0:cin["D"]]
                kind = cin["render"]
                info = {"cut": cin["index"], "type": cin["type"], "frames": cin["D"], "drawn": kind}
                if kind == "generated":
                    br = bridges.get(cin["index"], {})
                    if "mp4" in br:
                        try:
                            W = load_bridge_frames(br["mp4"], cin["D"])
                            if end_blend > 0 and len(fr):
                                try:   # a blend failure keeps the unblended bridge
                                    from omnimix.t12 import end_blend as _end_blend
                                    W = _end_blend(W, fr[min(cin["D"], len(fr) - 1)], end_blend)
                                    info["end_blend"] = int(end_blend)
                                except Exception as e:  # noqa: BLE001
                                    log.warn(f"cut {cin['index']}: end blend failed ({e}) -> unblended bridge")
                        except Exception as e:  # noqa: BLE001
                            log.warn(f"cut {cin['index']}: bridge unreadable ({e}) -> luma fade")
                            W = transition_frames("luma_fade", prev_tail, B, seed + i)
                            info["drawn"] = "luma_fade (bridge unreadable)"
                    else:
                        W = transition_frames("luma_fade", prev_tail, B, seed + i)
                        info["drawn"] = "luma_fade (bridge fallback)"
                else:
                    W = transition_frames(kind, prev_tail, B, seed + i)
                enc.stdin.write(np.ascontiguousarray(W).tobytes())
                written += len(W)
                drawn.append(info)
            elif cin is not None:
                drawn.append({"cut": cin["index"], "type": cin["type"], "frames": 0, "drawn": "hard_cut"})
            body = fr[(sh["F0"] + b_in) - off:(sh["F1"] - a_out) - off]
            enc.stdin.write(np.ascontiguousarray(body).tobytes())
            written += len(body)
            prev_tail = fr[(sh["F1"] - a_out) - off:(sh["F1"] + b_out) - off]
        enc.stdin.close()
        err = enc.stderr.read().decode(errors="replace")
        rc = enc.wait(timeout=3600)
    except BaseException:
        enc.kill()
        enc.wait()
        raise
    if rc != 0:
        raise RuntimeError(f"ffmpeg encoder failed rc={rc}: {err[-600:]}")
    if written != tl["n_frames"]:
        log.warn(f"render: wrote {written} frames, planned {tl['n_frames']}")
    return {"frames_written": written, "frames_planned": tl["n_frames"], "cuts": drawn}


def mux(video: Path, wav: Path, out: Path) -> None:
    """Video (copied) + mix (AAC 320 kbit/s, 44.1 kHz) -> mp4 with faststart."""
    run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(video), "-i", str(wav), "-map", "0:v:0", "-map",
         "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-ar", "44100", "-movflags", "+faststart",
         str(out)], timeout=3600)


def check_output(out: Path, planned_s: float) -> Dict[str, Any]:
    """ffprobe checks: both streams present, durations vs plan (frames), A/V start offset (frames)."""
    info = ffprobe(out)
    vd = info["video_duration"] or info["duration"]
    ad = info["audio_duration"] or info["duration"]
    res = {"has_video": info["has_video"], "has_audio": info["has_audio"], "width": info["width"],
           "height": info["height"], "fps": info["fps"], "video_duration_s": vd, "audio_duration_s": ad,
           "planned_s": planned_s, "video_vs_plan_frames": round((vd - planned_s) * FPS, 3),
           "audio_vs_plan_frames": round((ad - planned_s) * FPS, 3),
           "av_start_offset_frames": round(((info["audio_start"] or 0) - (info["video_start"] or 0)) * FPS, 3),
           "codec_video": info.get("codec_video"), "codec_audio": info.get("codec_audio"),
           "audio_bitrate": info.get("audio_bitrate")}
    res["ok"] = bool(res["has_video"] and res["has_audio"] and abs(res["video_vs_plan_frames"]) <= 1.0
                     and abs(res["av_start_offset_frames"]) <= 1.0 and abs(res["audio_vs_plan_frames"]) <= 1.0)
    return res
