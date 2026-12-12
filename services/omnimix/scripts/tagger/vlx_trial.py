#!/usr/bin/env python
"""T07 time-boxed inference trial of two research VLMs on a V100 (sm_70).

Models (local, inference only, "OmAI Model License v1.0"):

* ``decide``: ``models/omlab__VLX-Decide-1.0-2B`` via its bundled runtime
  (``vlx_decide.VLXDecide.from_pretrained`` -> ``vlx_decide.inference.Decider``;
  ``vlx_decide/model.py::build_model`` defaults to bf16, so this script wraps it
  to pass ``dtype=torch.float16``; attention is SDPA in ``load_backbone``).
  Ten val windows are concatenated into one video and passed as ``segment``
  candidates (``choice``) and as per-segment ``subject`` (``noul`` / ``score``).
* ``seek``: ``models/omlab__VLX-Seek-1.5-10B`` via
  ``src/third_party/VLX-Seek/vlx_seek_worker.py::VLXSeekWorker``. Its CUDA
  defaults (``vlx_seek/hardware.py``: bf16 + flash_attention_2) are replaced by
  fp16 + SDPA by patching the names imported into
  ``vlx_seek/models/vlx_seek_1_5/builder.py``. Proposals come from OmDet-Turbo
  (``models/omlab__omdet-turbo-swin-tiny-hf``), never from the GPL WeDetect.

Units: times in seconds (s), memory in GiB, video times in seconds.
Output: merges ``results/T07_vlx/vlx_trial.json`` (keys env/decide/seek/notes).

Run (GPU 6 only)::

    CUDA_VISIBLE_DEVICES=6 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 \
        .venv-vlx/bin/python -I scripts/tagger/vlx_trial.py --model decide
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

PROJ = Path(__file__).resolve().parents[2]
OUT_DIR = PROJ / "results" / "T07_vlx"
OUT_JSON = OUT_DIR / "vlx_trial.json"
TMP = PROJ / "tmp" / "T07"
GPU_FLAG = TMP / "gpu6_free_for_vlx"
DECIDE_DIR = PROJ / "models" / "omlab__VLX-Decide-1.0-2B"
SEEK_DIR = PROJ / "models" / "omlab__VLX-Seek-1.5-10B"
SEEK_REPO = PROJ / "src" / "third_party" / "VLX-Seek"
OMDET_DIR = PROJ / "models" / "omlab__omdet-turbo-swin-tiny-hf"
SEED = 0

CHOICE_Q = "Which segment is the best shot to cut to on a high-energy drop of a festival aftermovie?"
QUALITY_Q = "Is this shot sharp, well exposed and stable?"
QUALITY_LEVELS = ["poor", "acceptable", "good"]
SEEK_QUERIES = ["pyrotechnics", "DJ", "crowd hands up"]
OMDET_LABELS = ["person", "fire", "fireworks", "stage", "DJ", "hands"]
OMDET_THRESHOLD = 0.2
OMDET_TOPK = 30
OMDET_JSON = TMP / "omdet_boxes.json"


# ----------------------------------------------------------------------------- helpers
def log(msg: str) -> None:
    """Print a timestamped line (flushes; the caller tees to results/T07_vlx/logs)."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def merge_json(key: str, value: Any) -> None:
    """Set ``key`` in ``vlx_trial.json`` (read-modify-write, keeps other keys)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if OUT_JSON.exists():
        data = json.loads(OUT_JSON.read_text())
    if key == "notes":
        notes = list(data.get("notes", []))
        notes += [n for n in value if n not in notes]
        data["notes"] = notes
    else:
        data[key] = value
    OUT_JSON.write_text(json.dumps(data, indent=2, default=str))


def exc_record(exc: BaseException) -> str:
    """Exact error: type, message and the last traceback frame (file:line)."""
    tb = traceback.extract_tb(exc.__traceback__)
    where = f" @ {tb[-1].filename}:{tb[-1].lineno} ({tb[-1].name})" if tb else ""
    return f"{type(exc).__name__}: {str(exc)[:1500]}{where}"


def all_finite(obj: Any) -> bool:
    """True if every float nested in ``obj`` is finite (NaN/Inf check on outputs)."""
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(all_finite(v) for v in obj)
    return True


def module_version(name: str) -> str:
    """Installed version of ``name`` or the exact import error."""
    try:
        mod = importlib.import_module(name)
        return str(getattr(mod, "__version__", "imported (no __version__)"))
    except BaseException as exc:  # noqa: BLE001 - record any import failure
        return "ERROR " + exc_record(exc)


def env_info() -> dict[str, Any]:
    """Python / torch / transformers / fla / causal_conv1d versions and GPU facts."""
    import torch

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_arch_list": torch.cuda.get_arch_list(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "transformers": module_version("transformers"),
        "fla": module_version("fla"),
        "causal_conv1d": module_version("causal_conv1d"),
        "triton": module_version("triton"),
        "timm": module_version("timm"),
        "cv2": module_version("cv2"),
    }
    try:
        from transformers.utils import import_utils as iu

        info["hf_is_fla_available"] = bool(iu.is_flash_linear_attention_available())
        info["hf_is_causal_conv1d_available"] = bool(iu.is_causal_conv1d_available())
    except BaseException as exc:  # noqa: BLE001
        info["hf_kernel_probe"] = "ERROR " + exc_record(exc)
    return info


def gpu_guard() -> dict[str, Any]:
    """Apply the 7/32 per-process cap while GPU 6 is shared (flag file absent).

    Returns the cap state and the compute processes nvidia-smi lists on physical GPU 6.
    """
    import torch

    free = GPU_FLAG.exists()
    state: dict[str, Any] = {"flag_file_present": free, "memory_fraction": None}
    if not free:
        torch.cuda.set_per_process_memory_fraction(7 / 32, 0)
        state["memory_fraction"] = 7 / 32
    else:
        torch.cuda.set_per_process_memory_fraction(30 / 32, 0)
        state["memory_fraction"] = 30 / 32
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", "6", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        state["gpu6_compute_apps"] = out.splitlines()
    except BaseException as exc:  # noqa: BLE001
        state["gpu6_compute_apps"] = "ERROR " + exc_record(exc)
    return state


# ----------------------------------------------------------------------------- inputs
def select_windows(n: int = 10) -> list[dict[str, str]]:
    """First window (by window_id) of each of the first ``n`` val video_ids with a clip on disk."""
    with open(PROJ / "data" / "v1" / "windows.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "val" and r["clip_exists"] == "1"]
    rows.sort(key=lambda r: r["window_id"])
    chosen: list[dict[str, str]] = []
    seen: set[str] = set()
    for r in rows:
        if r["video_id"] in seen:
            continue
        seen.add(r["video_id"])
        chosen.append({k: r[k] for k in ("window_id", "video_id", "clip_path", "caption")})
        if len(chosen) == n:
            break
    return chosen


def probe(path: Path) -> tuple[int, float]:
    """(frame count, fps) of the first video stream via ffprobe (counts decoded frames)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,r_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60, check=True,
    ).stdout
    st = json.loads(out)["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    return int(st["nb_read_frames"]), float(num) / float(den)


def prepare_inputs() -> tuple[list[dict[str, Any]], Path]:
    """Write windows.json, the concatenated video and middle frames; return (segments, video path).

    Each segment dict has window_id, video_id, clip_path, n_frames, fps, start_s, end_s, mid_frame.
    """
    TMP.mkdir(parents=True, exist_ok=True)
    (TMP / "frames").mkdir(exist_ok=True)
    wins = select_windows(10)
    segs: list[dict[str, Any]] = []
    t = 0.0
    fps0 = None
    for w in wins:
        clip = PROJ / w["clip_path"]
        n, fps = probe(clip)
        fps0 = fps0 or fps
        dur = n / fps0
        mid = TMP / "frames" / f"{w['window_id']}.png"
        if not mid.exists():
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vf", f"select=eq(n\\,{n // 2})",
                 "-frames:v", "1", str(mid)], check=True, timeout=120,
            )
        segs.append({**w, "n_frames": n, "fps": fps, "start_s": round(t, 4), "end_s": round(t + dur, 4),
                     "mid_frame": str(mid.relative_to(PROJ))})
        t += dur
    video = TMP / "vlx_concat.mp4"
    if not video.exists():
        cmd = ["ffmpeg", "-v", "error", "-y"]
        for s in segs:
            cmd += ["-i", str(PROJ / s["clip_path"])]
        filt = "".join(f"[{i}:v:0]fps={fps0},setpts=PTS-STARTPTS[v{i}];" for i in range(len(segs)))
        filt += "".join(f"[v{i}]" for i in range(len(segs))) + f"concat=n={len(segs)}:v=1:a=0[out]"
        cmd += ["-filter_complex", filt, "-map", "[out]", "-c:v", "libx264", "-crf", "16",
                "-pix_fmt", "yuv420p", "-r", str(fps0), str(video)]
        subprocess.run(cmd, check=True, timeout=300)
    n_tot, fps_tot = probe(video)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "windows.json").write_text(json.dumps({
        "selection": "data/v1/windows.csv: split=='val' & clip_exists=='1', sorted by window_id, "
                     "first window of each of the first 10 distinct video_ids",
        "concat_video": str(video.relative_to(PROJ)),
        "concat_frames": n_tot, "concat_fps": fps_tot,
        "windows": segs,
    }, indent=2))
    return segs, video


# ----------------------------------------------------------------------------- decide
def kernel_report() -> dict[str, str]:
    """Which gated-delta / causal-conv implementation transformers' qwen3_5 bound at import.

    transformers 5.17 resolves these in ``integrations/hub_kernels.py::use_kernel_func_from_hub_with_fallback``
    (package -> torch fallback); the chosen callable is the ``implementation`` closure variable.
    """
    import inspect

    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    rep: dict[str, str] = {}
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn",
                 "causal_conv1d_update"):
        fn = getattr(mq, name, None)
        try:
            impl = inspect.getclosurevars(fn).nonlocals.get("implementation", fn)
        except (TypeError, ValueError):
            impl = fn
        rep[name] = f"{getattr(impl, '__module__', '?')}.{getattr(impl, '__name__', type(impl).__name__)}"
    return rep


def run_decide(segs: list[dict[str, Any]], video: Path) -> dict[str, Any]:
    """Load VLX-Decide-1.0-2B in fp16 and run choice / noul / score over the 10 segments."""
    import torch

    torch.manual_seed(SEED)
    res: dict[str, Any] = {"loaded": False, "error": None, "load_s": None, "outputs": [],
                           "s_per_call": {}, "peak_mem_gib": None, "dtype": "float16", "attn": "sdpa"}
    res["gpu_guard"] = gpu_guard()
    try:
        sys.path.insert(0, str(DECIDE_DIR))
        import vlx_decide.inference as inf  # model-bundled runtime

        orig_build = inf.build_model

        def build_fp16(source: Any, device: str = "cpu", dtype: Any = None) -> Any:
            return orig_build(source, device=device, dtype=torch.float16)

        inf.build_model = build_fp16
        from vlx_decide import VLXDecide

        t0 = time.perf_counter()
        model = VLXDecide.from_pretrained(str(DECIDE_DIR), device="cuda:0", batch_size=8, verify="size")
        torch.cuda.synchronize()
        res["load_s"] = round(time.perf_counter() - t0, 2)
        res["loaded"] = True
        res["kernels"] = kernel_report()
        res["param_dtypes"] = sorted({str(p.dtype) for p in model.model.parameters()})
        log(f"decide loaded in {res['load_s']} s; kernels={res['kernels']}")
    except BaseException as exc:  # noqa: BLE001
        res["error"] = exc_record(exc)
        log("decide load failed: " + res["error"])
        traceback.print_exc()
        return res

    keys = [f"s{i}" for i in range(len(segs))]
    seg_of = {k: {"segment": {"video": 0, "start": s["start_s"], "end": s["end_s"]}} for k, s in zip(keys, segs)}
    calls: dict[str, dict[str, Any]] = {
        "choice_drop": {"choice_drop": {"type": "choice", "render": "text", "instructions": CHOICE_Q,
                                        "criteria": seg_of}},
        "noul_quality": {f"q_{k}": {"type": "noul", "render": "text", "subject": seg_of[k],
                                    "instructions": QUALITY_Q} for k in keys},
        "score_quality": {f"sc_{k}": {"type": "score", "render": "text", "subject": seg_of[k],
                                      "instructions": QUALITY_Q, "criteria": QUALITY_LEVELS} for k in keys},
    }
    # Same choice with the option order reversed (s9..s0): a direct probe of position bias.
    calls["choice_drop_reversed"] = {"choice_drop": {**calls["choice_drop"]["choice_drop"],
                                                     "criteria": {k: seg_of[k] for k in reversed(keys)}}}
    order = ["choice_drop", "choice_drop_repeat", "choice_drop_reversed", "noul_quality", "score_quality"]
    for name in order:
        qs = calls["choice_drop" if name == "choice_drop_repeat" else name]
        record = {"videos": [str(video)], "state": "", "questions": qs}
        # Each question is one example carrying the whole video; batches of 8 OOM under the 7/32 cap.
        model.batch_size = 1 if (len(qs) > 1 and not GPU_FLAG.exists()) else 8
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.decide(record)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            res["s_per_call"][name] = round(dt, 3)
            fin = all_finite(out)
            entry: dict[str, Any] = {"call": name, "n_questions": len(qs), "batch_size": model.batch_size,
                                     "s": round(dt, 3), "finite": fin, "result": out}
            if name.startswith("choice"):
                ch = out.get("choice_drop", {}).get("choice")
                if ch in keys:
                    entry["chosen_window_id"] = segs[keys.index(ch)]["window_id"]
            res["outputs"].append(entry)
            log(f"decide {name}: {dt:.2f} s finite={fin}")
            if not fin:
                res.setdefault("nan_inf", []).append(name)
        except BaseException as exc:  # noqa: BLE001
            err = exc_record(exc)
            res["outputs"].append({"call": name, "error": err})
            res["error"] = res["error"] or err
            log(f"decide {name} failed: {err}")
            traceback.print_exc()
    res["segment_map"] = {k: {"window_id": s["window_id"], "start_s": s["start_s"], "end_s": s["end_s"]}
                          for k, s in zip(keys, segs)}
    res["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    del model
    torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------- seek
def omdet_boxes(segs: list[dict[str, Any]]) -> dict[str, Any]:
    """OmDet-Turbo proposals per middle frame: pixel [x1,y1,x2,y2], top-30 by score (fp32 model)."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, OmDetTurboForObjectDetection

    class _NoHubRepo:
        """Offline stand-in: transformers 5.17 backbone_utils.py:348 asks the Hub whether the timm name
        'swin_tiny_patch4_window7_224' is a repo; answering False selects the local timm_backbone config."""

        def repo_exists(self, *_a: Any, **_k: Any) -> bool:
            return False

    try:  # transformers >= 5 only; 4.57 has no transformers.backbone_utils and never calls the Hub here
        import transformers.backbone_utils as bu

        bu.hf_api = _NoHubRepo  # type: ignore[assignment]
    except ImportError:
        pass
    proc = AutoProcessor.from_pretrained(str(OMDET_DIR))
    det = OmDetTurboForObjectDetection.from_pretrained(str(OMDET_DIR), dtype=torch.float32)
    # transformers 4.57 + timm 1.0.32: the non-persistent shifted-window 'attn_mask' buffers of the timm swin
    # blocks stay on 'meta' after loading ("Cannot copy out of meta tensor" on .to()); recompute them with
    # timm's own SwinTransformerBlock._init_buffers (timm/models/swin_transformer.py).
    for mod in det.modules():
        am = getattr(mod, "attn_mask", None)
        if isinstance(am, torch.Tensor) and am.is_meta and hasattr(mod, "_init_buffers"):
            mod._init_buffers()
    det = det.to("cuda:0").eval()
    out: dict[str, Any] = {}
    for s in segs:
        img = Image.open(PROJ / s["mid_frame"]).convert("RGB")
        t0 = time.perf_counter()
        inputs = proc(images=img, text=OMDET_LABELS, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            o = det(**inputs)
        r = proc.post_process_grounded_object_detection(
            o, text_labels=[OMDET_LABELS], target_sizes=[(img.height, img.width)],
            threshold=OMDET_THRESHOLD, nms_threshold=0.5)[0]
        order = torch.argsort(r["scores"], descending=True)[:OMDET_TOPK]
        boxes = [[round(float(v), 1) for v in r["boxes"][i].tolist()] for i in order]
        labels = [r["text_labels"][i] if "text_labels" in r else r.get("classes", [None] * len(order))[i]
                  for i in order.tolist()]
        out[s["window_id"]] = {"boxes": boxes, "labels": labels,
                               "scores": [round(float(r["scores"][i]), 3) for i in order],
                               "s": round(time.perf_counter() - t0, 3), "size": [img.width, img.height]}
    del det
    torch.cuda.empty_cache()
    return out


def run_seek(segs: list[dict[str, Any]], max_new_tokens: int, cpu_load_check: bool = False) -> dict[str, Any]:
    """OmDet-Turbo proposals + VLX-Seek-1.5-10B detection of 3 queries on 10 middle frames (fp16, SDPA).

    With ``cpu_load_check`` and the GPU flag absent, only loads the model on CPU (no inference) and returns.
    """
    import torch

    torch.manual_seed(SEED)
    res: dict[str, Any] = {"loaded": False, "error": None, "load_s": None, "outputs": [],
                           "s_per_call": None, "peak_mem_gib": None, "dtype": "float16", "attn": "sdpa",
                           "task": "detection (template 'Detect all the instances of: {}.')",
                           "proposals": "OmDet-Turbo swin-tiny, threshold 0.2, NMS 0.5, top<=30"}
    res["gpu_guard"] = gpu_guard()
    try:
        if OMDET_JSON.exists():
            cached = json.loads(OMDET_JSON.read_text())
            res["omdet"] = cached["frames"]
            res["omdet_env"] = cached["env"]
        else:
            res["omdet"] = omdet_boxes(segs)
        log("omdet boxes per frame: " + str({k: len(v["boxes"]) for k, v in res["omdet"].items()}))
    except BaseException as exc:  # noqa: BLE001
        res["error"] = "OmDet-Turbo: " + exc_record(exc)
        log(res["error"])
        traceback.print_exc()
        return res
    device = "cuda:0"
    if not GPU_FLAG.exists():
        if not cpu_load_check:
            res["error"] = f"not loaded on GPU: {GPU_FLAG.relative_to(PROJ)} absent (GPU 6 shared, 7/32 cap)"
            log(res["error"])
            return res
        device = "cpu"  # load-path check only (no inference): catches code/config errors before the GPU frees
    res["device"] = device
    try:
        sys.path.insert(0, str(SEEK_REPO))
        import vlx_seek.hardware as hw
        import vlx_seek.models.vlx_seek_1_5.builder as builder

        def attn_sdpa(device: Any) -> str:
            return "sdpa"

        def dtype_fp16(device: Any) -> Any:
            return torch.float16

        for m in (hw, builder):
            m.attention_implementation = attn_sdpa
            m.inference_dtype = dtype_fp16
        from vlx_seek_worker import VLXSeekWorker

        t0 = time.perf_counter()
        worker = VLXSeekWorker(model_path=str(SEEK_DIR), device=device)
        if device != "cpu":
            torch.cuda.synchronize()
        res["load_s"] = round(time.perf_counter() - t0, 2)
        res["loaded"] = True
        res["kernels"] = kernel_report()
        res["param_dtypes"] = sorted({str(p.dtype) for p in worker.model.parameters()})
        res["attn_impl_config"] = str(getattr(worker.model.config, "_attn_implementation", None))
        res["meta_tensors"] = [n for n, t in list(worker.model.named_parameters()) + list(worker.model.named_buffers())
                               if t.is_meta][:20]
        res["n_params_b"] = round(sum(p.numel() for p in worker.model.parameters()) / 1e9, 3)
        log(f"seek loaded on {device} in {res['load_s']} s; kernels={res['kernels']}; "
            f"meta={len(res['meta_tensors'])}; dtypes={res['param_dtypes']}")
    except BaseException as exc:  # noqa: BLE001
        res["error"] = exc_record(exc)
        log("seek load failed: " + res["error"])
        traceback.print_exc()
        return res
    if device == "cpu":
        res["note"] = "CPU load-path check only; no inference (GPU 6 not yet free)"
        del worker
        return res

    nonfinite = {"count": 0}

    def hook(_m: Any, _i: Any, o: Any) -> None:
        if not torch.isfinite(o).all():
            nonfinite["count"] += 1

    handle = worker.model.lm_head.register_forward_hook(hook) if hasattr(worker.model, "lm_head") else None
    from PIL import Image

    times: list[float] = []
    for s in segs:
        prop = res["omdet"][s["window_id"]]
        img = Image.open(PROJ / s["mid_frame"]).convert("RGB")
        for q in SEEK_QUERIES:
            entry: dict[str, Any] = {"window_id": s["window_id"], "query": q, "n_proposals": len(prop["boxes"])}
            if not prop["boxes"]:
                entry["error"] = "no OmDet-Turbo proposals above threshold; skipped"
                res["outputs"].append(entry)
                continue
            try:
                before = nonfinite["count"]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                o = worker.detect(img, prop["boxes"], q, temperature=0.0, max_new_tokens=max_new_tokens)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                times.append(dt)
                entry.update({"s": round(dt, 3), "answer": o["answer"], "regions": o["result_bbox_list"] or None,
                              "prompt_tokens": o["prompt_tokens"], "completion_tokens": o["completion_tokens"],
                              "finite_logits": nonfinite["count"] == before})
                log(f"seek {s['window_id']} '{q}': {dt:.2f} s -> {o['answer'][:120]!r}")
            except BaseException as exc:  # noqa: BLE001
                entry["error"] = exc_record(exc)
                log(f"seek {s['window_id']} '{q}' failed: {entry['error']}")
                traceback.print_exc()
                res["error"] = res["error"] or entry["error"]
            res["outputs"].append(entry)
            merge_json("seek", res)  # incremental save
    if handle is not None:
        handle.remove()
    res["s_per_call"] = round(sum(times) / len(times), 3) if times else None
    res["s_per_call_first"] = round(times[0], 3) if times else None
    res["n_nonfinite_lm_head_calls"] = nonfinite["count"]
    res["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    del worker
    torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------- main
def main() -> None:
    """Parse args, prepare inputs, run the selected model trial, merge results into vlx_trial.json."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=["decide", "seek", "prep", "omdet"], required=True,
                    help="which trial to run ('prep' only writes windows.json / concat video / frames; "
                         "'omdet' writes OmDet-Turbo proposals to tmp/T07/omdet_boxes.json and may run "
                         "under the main .venv, whose transformers 4.57.6 loads the swin backbone correctly)")
    ap.add_argument("--max-new-tokens", type=int, default=96, help="VLX-Seek generation budget (tokens)")
    ap.add_argument("--cpu-load-check", action="store_true",
                    help="seek only: if the GPU-6 flag file is absent, load VLX-Seek on CPU (no inference)")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    segs, video = prepare_inputs()
    log(f"{len(segs)} windows; concat {video} ends at {segs[-1]['end_s']} s")
    if args.model == "prep":
        return
    import torch

    guard = gpu_guard()  # memory cap right after import, before any model touches the GPU
    log(f"gpu guard: {guard}")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    if args.model == "omdet":
        import transformers

        frames = omdet_boxes(segs)
        OMDET_JSON.write_text(json.dumps({"env": {"python": platform.python_version(), "torch": torch.__version__,
                                                  "transformers": transformers.__version__,
                                                  "interpreter": sys.executable, "gpu_guard": guard},
                                          "frames": frames}, indent=1))
        log("omdet boxes per frame: " + str({k: len(v["boxes"]) for k, v in frames.items()}))
        return
    merge_json("env", env_info())
    if args.model == "decide":
        merge_json("decide", run_decide(segs, video))
    elif args.cpu_load_check and not GPU_FLAG.exists():
        merge_json("seek_cpu_load_check", run_seek(segs, args.max_new_tokens, cpu_load_check=True))
    else:
        merge_json("seek", run_seek(segs, args.max_new_tokens))
    log("done; max_memory_allocated GiB=%.3f" % (torch.cuda.max_memory_allocated() / 2**30))


if __name__ == "__main__":
    main()
