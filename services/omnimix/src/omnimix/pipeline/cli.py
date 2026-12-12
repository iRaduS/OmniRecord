"""``omnimix`` console script.

    omnimix render --clips DIR --masters DIR --minutes 2 --out OUT_DIR --planner {learned,rules}
                   --video-bridges {lora,base,none} --adapters {on,off} --audio-bridges {lora,base,dsp}
                   --bridge-res {480,704} --gpus 7 --seed 0

Stages (ARCHITECTURE sections 3-7): ingest -> clip-to-master sync -> music + shot analysis -> mix plan (track order,
beat ranges) -> edit plan (planner EDL; coupler for the transitions) -> DJ mix render (Demucs stems +
DifferentiableDJMixer, ACE-Step audio bridges) -> video bridges (Wan2.2-Fun-5B-InP workers, one per GPU) +
programmatic transitions -> final render. Every learned part falls back (with a logged warning) when its checkpoint
is missing: planner -> rules, video LoRA -> base, adapters -> off, ACE LoRA -> base, failed bridges -> DSP / luma fade.

``--gpus`` takes physical GPU indices (PCI bus order; e.g. ``7`` or ``0,1,2``) or ``none`` for CPU only; in-process
models (Beat This!, MERT, SigLIP 2, Demucs, ACE-Step) use the first one. ``--check`` only resolves the switches and
checkpoints (fallback matrix) and exits.

Outputs in OUT_DIR: aftermovie.mp4, edl.json, mix.wav, plan_debug.json, timing.json, log.txt (+ work/).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="omnimix", description="OmniMix: event clips + audio masters -> aftermovie")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render an aftermovie", description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    r.add_argument("--clips", type=Path, required=True, help="folder of event clips (mp4/mov/...)")
    r.add_argument("--masters", type=Path, required=True, help="folder of clean audio masters (mp3/flac/wav)")
    r.add_argument("--minutes", type=float, default=2.0, help="target length in minutes (1-5; any > 0 accepted)")
    r.add_argument("--out", type=Path, required=True, help="output folder")
    r.add_argument("--planner", choices=("learned", "rules"), default="learned")
    r.add_argument("--video-bridges", choices=("lora", "base", "none"), default="lora")
    r.add_argument("--adapters", choices=("on", "off"), default="on")
    r.add_argument("--audio-bridges", choices=("lora", "base", "dsp"), default="lora")
    r.add_argument("--tagger", choices=("lora", "base", "siglip"), default="siglip",
                   help="clip tags for shot selection/bridge prompts: T07 Qwen3-VL tagger (LoRA/base) or SigLIP 2 "
                        "zero-shot (fallback); see omnimix.pipeline.tagging")
    r.add_argument("--bridge-res", type=int, choices=(480, 704), default=480)
    r.add_argument("--gpus", default="", help="physical GPU indices, comma separated; 'none' = CPU only; "
                                              "default: CUDA_VISIBLE_DEVICES or CPU")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--bridge-steps", type=int, default=30, help="Wan sampler steps per bridge")
    r.add_argument("--bridge-end-blend", type=int, default=4, metavar="N",
                   help="T12: crossfade the last N generated bridge frames toward the real next-shot frame "
                        "(default 4 = passed the pre-declared rule, results/T12_bridge_end_blend.json; 0 = off)")
    r.add_argument("--diversity", choices=("on", "off"), default="on",
                   help="shot diversity in EDL decoding: per-clip cap, no clip of the previous 2 shots, no reuse of "
                        "source seconds, coverage bonus (T14)")
    r.add_argument("--min-bridges-per-min", type=float, default=2.0,
                   help="bridge policy: promote dissimilar phrase-start hard cuts to generated bridges until this many "
                        "per minute (0 = planner decisions only)")
    r.add_argument("--stems", choices=("demucs", "none"), default="demucs", help="stem separation for the DJ mixer")
    r.add_argument("--audio-showcase", choices=("auto", "off"), default="auto",
                   help="T13: if no track change clashes (Camelot > 2 or tempo ratio outside +-6 %%), give exactly one "
                        "an ACE bridge marked showcase (auto); ignored with --audio-bridges dsp")
    r.add_argument("--bridge-loudness", choices=("match", "off"), default="match",
                   help="T13: gain ACE bridges to the context LUFS with a -1 dBTP limiter (match) or not (off)")
    r.add_argument("--max-gpu-gib", type=float, default=0.0, help="per-process GPU memory cap (0 = none, or 11 GiB "
                                                                     "automatically when another user is on the GPU)")
    r.add_argument("--cpu-threads", type=int, default=16)
    r.add_argument("--check", action="store_true", help="resolve switches/checkpoints, print the fallback matrix, exit")
    return ap


def _gpus(spec: str) -> List[int]:
    if spec.strip().lower() in ("none", "cpu", "-1"):
        return []
    if not spec.strip():
        env = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        return [int(x) for x in env.split(",") if x.strip().lstrip("-").isdigit() and int(x) >= 0]
    return [int(x) for x in spec.split(",") if x.strip()]


def _foreign_on(gpus: List[int]) -> List[str]:
    """Other users' compute processes on the given physical GPUs (best effort)."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=30).stdout
        uu = {l.split(",")[1].strip(): int(l.split(",")[0]) for l in q.splitlines() if "," in l}
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout
        me = os.environ.get("USER", "")
        out = []
        for l in apps.splitlines():
            u, pid = [x.strip() for x in l.split(",")[:2]]
            if uu.get(u) in gpus:
                owner = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
                if owner and owner != me:
                    out.append(f"gpu{uu[u]}:pid{pid}:{owner}")
        return out
    except Exception:  # noqa: BLE001
        return []


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    gpus = _gpus(a.gpus)
    if gpus:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[0])      # in-process models; bridge workers get their own
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("VIDEOX_ATTENTION_TYPE", "SDPA")
    os.environ.setdefault("ACESTEP_USE_FLASH_ATTENTION", "0")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    return render(a, gpus)


def render(a: argparse.Namespace, gpus: List[int]) -> int:
    import numpy as np
    import torch
    from omnimix.pipeline.common import RunLog, to_jsonable
    from omnimix.pipeline import bridges as vb
    from omnimix.pipeline.edit import resolve_planner

    a.out.mkdir(parents=True, exist_ok=True)
    log = RunLog(None if a.check else a.out / "log.txt")
    t_all = time.time()
    torch.set_num_threads(max(1, min(a.cpu_threads, 24)))
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if gpus and torch.cuda.is_available() else "cpu"
    if gpus and device == "cpu":
        log.warn(f"GPUs {gpus} requested but CUDA is unavailable -> CPU")
    foreign = _foreign_on(gpus) if gpus else []
    cap = a.max_gpu_gib or (11.0 if foreign else 0.0)
    if foreign:
        log.warn(f"other users' processes on the granted GPUs {foreign} -> memory cap 11 GiB")
    if device == "cuda" and cap:
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap / (torch.cuda.get_device_properties(0).total_memory
                                                                   / 2**30)), 0)
    log.info(f"omnimix render: {vars(a)} gpus={gpus} device={device} cap={cap or None}")

    # ---- switches -> what is actually used (fallback matrix)
    planner_used, ckpts = resolve_planner(a.planner, log)
    vused = vb.resolve_video(a.video_bridges, a.adapters, log)
    if a.video_bridges != "none" and device == "cpu":
        log.warn("video bridges need a GPU -> none (luma fades)")
        vused.update(video_bridges="none", lora=None, adapters="off")
    from omnimix.pipeline.mix import ace_lora_dir
    ace = None
    audio_used = a.audio_bridges
    if a.audio_bridges != "dsp" and device == "cpu":
        log.warn("audio bridges need a GPU -> dsp")
        audio_used = "dsp"
    if audio_used == "lora":
        ace = ace_lora_dir(log)
        if ace is None:
            log.warn("audio bridges: no ACE-Step LoRA checkpoint in runs/ace_lora -> base")
            audio_used = "base"
    matrix = {"planner": {"requested": a.planner, "used": planner_used, **ckpts},
              "video_bridges": {"requested": a.video_bridges, "used": vused["video_bridges"], "lora": vused["lora"]},
              "adapters": {"requested": a.adapters, "used": vused["adapters"], "ckpt": vused["adapter_ckpt"]},
              "audio_bridges": {"requested": a.audio_bridges, "used": audio_used, "lora": str(ace) if ace else None},
              "device": device, "gpus": gpus, "warnings": list(log.warnings)}
    if a.check:
        from omnimix.pipeline.tagging import resolve_tagger
        t_used, t_ck = resolve_tagger(getattr(a, "tagger", "siglip") if device == "cuda" else "siglip", log)
        matrix["tagger"] = {"requested": getattr(a, "tagger", "siglip"), "used": t_used,
                            "ckpt": str(t_ck) if t_ck else None}
        matrix["warnings"] = list(log.warnings)
        print(json.dumps(matrix, indent=1))
        return 0
    work = a.out / "work"
    work.mkdir(exist_ok=True)
    debug: Dict[str, Any] = {"args": {k: str(v) for k, v in vars(a).items()}, "fallback_matrix": matrix}

    from omnimix.pipeline import analysis, ingest, mix as mixmod, render as rnd
    from omnimix.pipeline.edit import bridge_pairs, make_edl, promote_bridges, shot_inputs

    with log.stage("ingest"):
        clips = ingest.ingest(a.clips, log, workers=6, threads=4)
    use_mert = planner_used == "learned" or device == "cuda"
    with log.stage("music_analysis"):
        try:
            masters = analysis.analyze_masters(analysis.list_masters(a.masters), device, use_mert, log)
        except Exception as e:  # noqa: BLE001 - MERT failure: rules planner without MERT
            if not use_mert:
                raise
            log.warn(f"music analysis with MERT failed ({type(e).__name__}: {e}) -> no MERT, rules planner"[:300])
            planner_used = matrix["planner"]["used"] = "rules"
            masters = analysis.analyze_masters(analysis.list_masters(a.masters), device, False, log)
    with log.stage("sync"):
        sync_map: Dict[str, Any] = {}
        try:
            from omnimix.data.audio_io import load_audio
            from omnimix.pipeline import sync as syn
            import soundfile as sf
            m_audio = {m["id"]: load_audio(m["audio"], sr=syn.DEFAULT_SR, mono=True) for m in masters}
            c_audio = {}
            for c in clips:
                if c.audio:
                    y, sr = sf.read(c.audio, dtype="float32")
                    c_audio[c.id] = y if y.ndim == 1 else y.mean(1)
            res = syn.sync_clips(c_audio, m_audio, sr=syn.DEFAULT_SR) if c_audio else []
            sync_map = {r.clip: r for r in res}
            n_anch = sum(r.anchored for r in res)
            log.info(f"sync: {len(res)} clips with audio, {n_anch} anchored, {len(clips) - n_anch} free")
        except Exception as e:  # noqa: BLE001
            log.warn(f"sync failed ({type(e).__name__}: {e}) -> all clips free"[:300])
        debug["sync"] = [r.to_json() for r in sync_map.values()]
    with log.stage("shot_analysis"):
        rows, feats = analysis.analyze_shots(clips, sync_map, device, log)
        if not rows:
            raise RuntimeError("no usable shots")
    with log.stage("tagging"):
        from omnimix.pipeline.tagging import apply_tags
        tag_req = getattr(a, "tagger", "siglip")
        if tag_req != "siglip" and device == "cpu":
            log.warn("tagger: Qwen3-VL needs a GPU -> siglip")
            tag_req = "siglip"
        debug["tagger"] = apply_tags(rows, clips, tag_req, log)
        matrix["tagger"] = {"requested": getattr(a, "tagger", "siglip"), "used": debug["tagger"]["used"],
                            "ckpt": debug["tagger"]["ckpt"]}
        import pandas as pd
        pd.DataFrame(rows).to_parquet(work / "shots.parquet")
        np.save(work / "shots_siglip.npy", feats)
    shots, meta = shot_inputs(rows, feats)

    with log.stage("mix_and_edit_plan"):
        specs, mdbg = mixmod.choose_mix(masters, a.minutes, a.seed, log)
        div_flag = getattr(a, "diversity", "on")
        edl, used = make_edl(specs, shots, meta, planner_used, device, log, a.seed, div_flag)
        ov = [t["n_beats"] for t in edl["audio_transitions"]]
        specs2, mdbg2 = mixmod.choose_mix(masters, a.minutes, a.seed, log, overlap_beats=ov)
        edl2, used2 = make_edl(specs2, shots, meta, used, device, log, a.seed, div_flag)
        if abs(edl2["duration_s"] - 60 * a.minutes) <= abs(edl["duration_s"] - 60 * a.minutes):
            edl, used, mdbg = edl2, used2, mdbg2
        if used != planner_used:
            matrix["planner"]["used"] = used
        log.info(f"EDL: {edl['planner']} planner, {edl['duration_s']:.2f} s ({edl['n_beats']} beats), "
                 f"{len(edl['shots'])} shots, {len(edl['audio_transitions'])} audio transitions; techniques "
                 f"{[t['technique'] for t in edl['audio_transitions']]}")
        promoted = promote_bridges(edl, feats, a.min_bridges_per_min, log)
        debug["bridge_policy"] = {"min_per_min": a.min_bridges_per_min, "promoted": promoted,
                                  "bridges": bridge_pairs(edl, feats)}
        debug["diversity"] = edl.get("diversity")
        from omnimix.pipeline.audio_policy import apply_audio_bridge_policy
        debug["audio_bridge_policy"] = apply_audio_bridge_policy(edl, audio_used, getattr(a, "audio_showcase", "auto"),
                                                                 log)
        if getattr(a, "bridge_loudness", "match") == "off":
            os.environ["OMX_BRIDGE_LOUDNESS_MATCH"] = "0"
    tl = vb.timeline(edl, vused["video_bridges"], log)
    for c in tl["cuts"]:
        edl["shots"][c["index"]]["transition_out"]["render"] = c["render"]
    (a.out / "edl.json").write_text(json.dumps(to_jsonable(edl), indent=1))

    with log.stage("dj_mix"):
        y, adbg = mixmod.render_mix(edl, audio_used, a.stems, device, log, a.seed, max_gib=cap or 30.0)
        import soundfile as sf
        sf.write(a.out / "mix.wav", y.T, mixmod.SR, subtype="PCM_24")
        log.info(f"mix: {y.shape[1] / mixmod.SR:.2f} s, loudness {adbg['loudness']}")
    with log.stage("video_bridges"):
        n_gen = sum(c["render"] == "generated" for c in tl["cuts"])
        brs = {}
        if n_gen:
            brs = vb.generate_bridges(edl, tl, rows, vused, a.bridge_res, gpus, a.seed, a.bridge_steps, work, log,
                                      mem_cap_gib=cap)
    with log.stage("final_render"):
        vinfo = rnd.render_video(edl, tl, rows, brs, work / "video.mp4", log, a.seed,
                                 threads=max(1, min(a.cpu_threads, 16)),
                                 end_blend=getattr(a, "bridge_end_blend", 0))
        rnd.mux(work / "video.mp4", a.out / "mix.wav", a.out / "aftermovie.mp4")
        chk = rnd.check_output(a.out / "aftermovie.mp4", edl["duration_s"])
        log.info(f"output check: {chk}")
        if not chk["ok"]:
            log.warn(f"output check failed: {chk}")

    bridge_rows = {str(k): {kk: vv for kk, vv in v.items() if kk != "row"} | (
        {"seconds": v["row"].get("seconds"), "load_seconds": v["row"].get("load_seconds"),
         "peak_mem_gib": v["row"].get("peak_mem_gib"), "psnr_first_db": v["row"].get("psnr_first_db"),
         "psnr_last_db": v["row"].get("psnr_last_db")} if v.get("row") else {}) for k, v in brs.items()}
    debug.update({
        "masters": masters, "mix": mdbg, "n_clips": len(clips), "clips": [c.to_json() for c in clips],
        "n_shot_candidates": len(rows),
        "beats": {"time_s": edl["beats"]["time_s"], "downbeat": edl["beats"]["downbeat"],
                  "track": edl["beats"]["track"]},
        "cuts": [{**c, "drawn": next((d["drawn"] for d in vinfo["cuts"] if d["cut"] == i), None)}
                 for i, c in enumerate(edl["cuts"])],
        "techniques": {"audio": [{k: t[k] for k in ("index", "technique", "length_bars", "start_s", "end_s",
                                                      "impact_s", "video_transition", "tempo_ratio_b", "source")}
                                 for t in edl["audio_transitions"]],
                       "video": {k: sum(1 for c in tl["cuts"] if c["render"] == k)
                                 for k in sorted({c["render"] for c in tl["cuts"]})}},
        "audio_render": adbg, "video_render": vinfo, "bridges": bridge_rows,
        "bridge_count": {"planned_generated": n_gen, "generated_ok": sum("mp4" in v for v in brs.values())},
        "output_check": chk, "planned_duration_s": edl["duration_s"], "target_duration_s": 60 * a.minutes,
        "warnings": log.warnings})
    debug["fallback_matrix"]["warnings"] = log.warnings
    (a.out / "plan_debug.json").write_text(json.dumps(to_jsonable(debug), indent=1))
    timing = dict(log.timing, total=round(time.time() - t_all, 2))
    (a.out / "timing.json").write_text(json.dumps(timing, indent=1))
    log.info(f"done: {a.out / 'aftermovie.mp4'} in {timing['total']:.0f} s; timing {timing}")
    log.close()
    return 0 if chk["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
