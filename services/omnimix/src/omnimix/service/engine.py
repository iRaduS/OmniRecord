"""One OmniRecord job: ``python -m omnimix.service.engine <attempt_dir>``.

Reads ``request.json`` and ``options.json`` (GPUs, bridge settings, candidate indices to skip because an earlier run
of this attempt already uploaded them), downloads the inputs, analyses the clip pool once (ingest, sync, music
analysis, SigLIP shot table, Qwen3-VL tags) and renders one candidate per recipe (``omnimix.service.recipes``).
A candidate's final encode runs in a background thread while the next candidate plans and generates its bridges.

Writes one JSON object per line on stdout for the runner: ``stage``, ``candidate``, ``candidate_failed``, ``done``,
``error``. Everything else goes to ``log.txt`` in the attempt folder.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from omnimix.service.contract import EXT_BY_MIME, JobRequest
from omnimix.service.transfer import TransferError, fetch, object_id


class JobError(RuntimeError):
    def __init__(self, code: str, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.code, self.retryable = code, retryable


class Emitter:
    def __init__(self) -> None:
        self._lock = threading.Lock()

    def __call__(self, kind: str, **data: Any) -> None:
        with self._lock:
            sys.stdout.write(json.dumps({"type": kind, **data}) + "\n")
            sys.stdout.flush()


class Engine:
    def __init__(self, job_dir: Path, req: JobRequest, opts: Dict[str, Any], emit: Emitter) -> None:
        self.dir, self.req, self.opts, self.emit = job_dir, req, opts, emit
        self.n = req.output.candidates
        self.skip = set(opts.get("skip", []))

    def stage(self, stage: str, progress: float, candidate: Optional[int] = None) -> None:
        self.emit("stage", stage=stage, progress=round(min(max(progress, 0.0), 0.999), 4), candidate=candidate)

    def download_inputs(self) -> Tuple[Path, Path]:
        req, base = self.req, self.dir / "in"
        masters, clips = base / "masters", base / "clips"
        cache = Path(os.environ.get("OMNIMIX_CACHE", str(self.dir / "cache"))) / "inputs"
        track = masters / f"track-{object_id(req.track.url)[:16]}.{EXT_BY_MIME[req.track.mime.lower()]}"
        try:
            fetch(req.track.url, track, cache, req.track.sha256)
        except TransferError as e:
            raise JobError("track_unavailable", f"could not download the track ({e})", e.retryable) from e
        failed: List[str] = []

        def one(c) -> None:
            try:
                fetch(c.url, clips / f"{c.clipId}.{EXT_BY_MIME[c.mime.lower()]}", cache, c.sha256)
            except TransferError:
                failed.append(str(c.clipId))

        with cf.ThreadPoolExecutor(8) as ex:
            list(ex.map(one, req.clips))
        if len(failed) == len(req.clips):
            raise JobError("clips_unavailable", "none of the clips could be downloaded", True)
        return clips, masters

    def run(self) -> int:
        t0 = time.time()
        gpus: List[int] = list(self.opts["gpus"])
        self.stage("downloading", 0.01)
        clips_dir, masters_dir = self.download_inputs()

        import numpy as np
        import soundfile as sf
        import torch
        from omnimix.pipeline import analysis, ingest, mix as mixmod, render as rnd
        from omnimix.pipeline import bridges as vb
        from omnimix.pipeline.audio_policy import apply_audio_bridge_policy
        from omnimix.pipeline.cli import _foreign_on
        from omnimix.pipeline.common import OUT_H, OUT_W, RunLog, run, to_jsonable
        from omnimix.pipeline.edit import make_edl, promote_bridges, resolve_planner, shot_inputs
        from omnimix.pipeline.tagging import apply_tags
        from omnimix import rules
        from omnimix.diversity import DiversityConfig
        from omnimix.service.edl import clips_used, to_contract
        from omnimix.service.recipes import plan_recipes, section_end, style_bias, too_similar

        log = RunLog(self.dir / "log.txt", echo=False)
        torch.set_num_threads(16)
        device = "cuda" if gpus and torch.cuda.is_available() else "cpu"
        cap = 11.0 if gpus and _foreign_on(gpus) else 0.0
        if device == "cuda" and cap:
            log.warn("another user's process is on a granted GPU -> memory cap 11 GiB")
            torch.cuda.set_per_process_memory_fraction(cap / (torch.cuda.get_device_properties(0).total_memory / 2**30))
        planner_used, _ = resolve_planner("learned", log)
        vused = vb.resolve_video("lora", "on", log)
        audio_used = "lora" if device == "cuda" else "dsp"
        if device != "cuda":
            vused.update(video_bridges="none", lora=None, adapters="off")
        elif mixmod.ace_lora_dir(log) is None:
            audio_used = "base"

        self.stage("analyzing", 0.05)
        clips = ingest.ingest(clips_dir, log, workers=6, threads=4)
        if not clips:
            raise JobError("no_usable_clips", "no clip could be decoded", False)
        masters = analysis.analyze_masters(analysis.list_masters(masters_dir), device, True, log)
        sync_map: Dict[str, Any] = {}
        try:
            from omnimix.data.audio_io import load_audio
            from omnimix.pipeline import sync as syn
            m_audio = {m["id"]: load_audio(m["audio"], sr=syn.DEFAULT_SR, mono=True) for m in masters}
            c_audio = {}
            for c in clips:
                if c.audio:
                    y, _ = sf.read(c.audio, dtype="float32")
                    c_audio[c.id] = y if y.ndim == 1 else y.mean(1)
            sync_map = {r.clip: r for r in (syn.sync_clips(c_audio, m_audio, sr=syn.DEFAULT_SR) if c_audio else [])}
            log.info(f"sync: {sum(r.anchored for r in sync_map.values())} of {len(clips)} clips anchored")
        except Exception as e:  # noqa: BLE001
            log.warn(f"sync failed ({type(e).__name__}: {e}) -> all clips free"[:300])
        rows, feats = analysis.analyze_shots(clips, sync_map, device, log)
        if not rows:
            raise JobError("no_usable_clips", "no usable shot in the clip pool", False)
        self.stage("tagging", 0.15)
        apply_tags(rows, clips, "lora" if device == "cuda" else "siglip", log)
        shots, meta = shot_inputs(rows, feats)

        track_s = masters[0]["duration_s"]
        minutes = max(0.25, min(self.req.output.targetDurationS, track_s - 2.0)) / 60.0
        specs, mdbg = mixmod.choose_mix(masters, minutes, 0, log)
        if len(specs) == 1:
            specs[0].b1 = section_end(np.load(specs[0].analysis)["beats"], specs[0].b0, 60.0 * minutes)
        track_offset = float(mdbg["order"][0]["src_start_s"])

        accepted: List[Dict[str, Any]] = []
        contract_edls: Dict[int, Dict[str, Any]] = {}
        pool = cf.ThreadPoolExecutor(1)
        pending: Optional[cf.Future] = None

        def plan(recipe, seed: int) -> Dict[str, Any]:
            bias = style_bias(rows, recipe.style)
            div = DiversityConfig(cap_factor=recipe.cap_factor, coverage_bonus=recipe.coverage_bonus)
            planner = recipe.planner if planner_used == "learned" else "rules"
            for attempt in range(3):
                s = seed + 1000 * attempt
                cfg = rules.RuleConfig(seed=s, min_beats=recipe.min_beats, max_beats=recipe.max_beats)
                edl, used = make_edl(specs, shots, meta, planner, device, log, s, div, bias, cfg)
                if not too_similar(edl, accepted):
                    break
                log.info(f"recipe {recipe.key}: plan with seed {s} too close to an earlier candidate -> re-plan")
                planner = "rules"
            edl["recipe"] = {"key": recipe.key, "label": recipe.label, "planner": used, "seed": s}
            return edl

        def mix(edl: Dict[str, Any], seed: int) -> Path:
            key = json.dumps({"t": [(t["audio"], t["b0"], t["b1"]) for t in edl["tracks"]],
                              "x": [(t["start_beat"], t["technique"]) for t in edl["audio_transitions"]]},
                             sort_keys=True)
            wav = self.dir / "mix" / f"{hashlib.md5(key.encode()).hexdigest()[:12]}.wav"
            if not wav.exists():
                y, _ = mixmod.render_mix(edl, audio_used, "demucs", device, log, seed, max_gib=cap or 30.0)
                wav.parent.mkdir(exist_ok=True)
                tmp = wav.with_name(f".{wav.name}.part.wav")
                sf.write(tmp, y.T, mixmod.SR, subtype="PCM_24")
                os.replace(tmp, wav)
            return wav

        def finish(i: int, edl: Dict[str, Any], tl: Dict[str, Any], brs: Dict[int, Any], wav: Path,
                   cdir: Path, seed: int) -> None:
            try:
                rnd.render_video(edl, tl, rows, brs, cdir / "video.mp4", log, seed, threads=16, end_blend=4)
                video = cdir / "candidate.mp4"
                run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(cdir / "video.mp4"), "-i", str(wav),
                     "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
                     "-ac", "2", "-movflags", "+faststart", str(video)])
                chk = rnd.check_output(video, edl["duration_s"])
                if not chk["ok"]:
                    log.warn(f"candidate {i}: output check failed {chk}")
                cedl = to_contract(edl, tl, brs, track_offset, {"key": edl["recipe"]["key"],
                                                                "label": edl["recipe"]["label"]})
                (cdir / "candidate.edl.json").write_text(json.dumps(cedl))
                contract_edls[i] = cedl
                (cdir / "video.mp4").unlink(missing_ok=True)
                self.emit("candidate", index=i, video=str(video), edl=str(cdir / "candidate.edl.json"),
                          durationS=round(float(chk["video_duration_s"] or edl["duration_s"]), 3), width=OUT_W,
                          height=OUT_H, recipe=edl["recipe"], bridges=sum("mp4" in b for b in brs.values()))
            except Exception as e:  # noqa: BLE001
                log.warn(f"candidate {i} failed in the final render: {type(e).__name__}: {e}"[:400])
                self.emit("candidate_failed", index=i, message=f"{type(e).__name__}: {e}"[:300])

        span = 0.75 / self.n
        try:
            for i, (recipe, seed) in enumerate(plan_recipes(self.n)):
                base = 0.25 + span * i
                if i in self.skip:
                    continue
                self.stage("planning", base, i)
                edl = plan(recipe, seed)
                accepted.append(edl)
                promote_bridges(edl, feats, recipe.bridges_per_min, log)
                apply_audio_bridge_policy(edl, audio_used, "auto", log)
                tl = vb.timeline(edl, vused["video_bridges"], log)
                for c in tl["cuts"]:
                    edl["shots"][c["index"]]["transition_out"]["render"] = c["render"]
                cdir = self.dir / "candidates" / str(i)
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / "omnimix.edl.json").write_text(json.dumps(to_jsonable(edl)))
                wav = mix(edl, seed)
                self.stage("bridging", base + span * 0.2, i)
                brs: Dict[int, Any] = {}
                if any(c["render"] == "generated" for c in tl["cuts"]):
                    brs = vb.generate_bridges(edl, tl, rows, vused, int(self.opts["bridge_res"]), gpus, seed,
                                              int(self.opts["bridge_steps"]), cdir, log, mem_cap_gib=cap)
                self.stage("rendering", base + span * 0.7, i)
                if pending is not None:
                    pending.result()
                pending = pool.submit(finish, i, edl, tl, brs, wav, cdir, seed)
            if pending is not None:
                pending.result()
        finally:
            pool.shutdown(wait=True)
        used = sorted({c for e in contract_edls.values() for c in clips_used(e)})
        self.emit("done", stats={"clipsUsed": len(used), "gpuSeconds": round((time.time() - t0) * max(1, len(gpus)))},
                  modelVersion=self.opts.get("model_version"), warnings=log.warnings[-20:])
        log.close()
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    job_dir = Path(args[0])
    opts = json.loads((job_dir / "options.json").read_text())
    gpus = list(opts["gpus"])
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[0]) if gpus else ""
    os.environ.setdefault("VIDEOX_ATTENTION_TYPE", "SDPA")
    os.environ.setdefault("ACESTEP_USE_FLASH_ATTENTION", "0")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    emit = Emitter()
    try:
        req = JobRequest.model_validate_json((job_dir / "request.json").read_text())
        return Engine(job_dir, req, opts, emit).run()
    except JobError as e:
        emit("error", code=e.code, message=str(e)[:500], retryable=e.retryable)
    except Exception as e:  # noqa: BLE001
        (job_dir / "traceback.txt").write_text(traceback.format_exc())
        emit("error", code="engine_error", message=f"{type(e).__name__}: {e}"[:500], retryable=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
