#!/usr/bin/env python
"""T01 smoke test: one Wan2.2-Fun-5B-InP start+end-frame bridge in fp16 on one V100.

Mirrors VideoX-Fun ``examples/wan2.2_fun/predict_i2v_5b.py`` (same classes, config
``config/wan2.2/wan_civitai_5b.yaml``, ``get_image_to_video_latent`` with start AND end
image, ``Wan2_2FunInpaintPipeline.__call__``) with these V100 changes:

* ``weight_dtype = torch.float16`` for DiT and VAE (never bf16);
* umT5 runs once in fp32 (GPU, or CPU with ``--t5-device cpu``) and its embeddings are
  cached via ``omnimix.patches.videox_t5_cache`` (the pipeline never sees an fp32 encoder);
* ``VIDEOX_ATTENTION_TYPE=SDPA`` and every DiT forward runs under
  ``sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)`` (no FlashAttention on sm_70);
* placement is explicit (DiT + VAE resident on the GPU, encoder freed) instead of the
  script default ``sequential_cpu_offload``; TeaCache off unless ``--teacache``.

Outputs (``--out-dir``, default ``results/smoke``): ``bridge.mp4`` (24 fps),
``bridge_start.png``/``bridge_end.png`` (conditioning), ``bridge_first.png``/``bridge_last.png``
(generated endpoints) and ``bridge.json`` (timings in s, memory in GiB, NaN/black checks,
endpoint PSNR in dB). Exit code: 0 ok, 1 failed, 2 weights missing.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJ = Path(os.environ.get("PROJ", Path(__file__).resolve().parents[1]))
DEFAULT_MODEL = PROJ / "models" / "alibaba-pai__Wan2.2-Fun-5B-InP"
DEFAULT_VIDEOX = PROJ / "src" / "third_party" / "VideoX-Fun"
REQUIRED_FILES = [
    "config.json",
    "diffusion_pytorch_model.safetensors",
    "Wan2.2_VAE.pth",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "google/umt5-xxl/tokenizer_config.json",
    "google/umt5-xxl/spiece.model",
]
NEG_PROMPT = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
              "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
              "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
PROMPT = ("A night-time music festival: a crowd in front of a large stage with colourful beams of light, "
          "smoke and confetti, smooth handheld camera movement, cinematic aftermovie shot.")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line interface."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL,
                    help="HF snapshot of alibaba-pai/Wan2.2-Fun-5B-InP (path must contain 'Wan2.2-Fun' for TeaCache lookup)")
    ap.add_argument("--videox-dir", type=Path, default=DEFAULT_VIDEOX, help="VideoX-Fun checkout")
    ap.add_argument("--config", default="config/wan2.2/wan_civitai_5b.yaml", help="config path relative to --videox-dir")
    ap.add_argument("--out-dir", type=Path, default=PROJ / "results" / "smoke")
    ap.add_argument("--start-image", type=Path, default=None, help="start frame (any size; resized)")
    ap.add_argument("--end-image", type=Path, default=None, help="end frame")
    ap.add_argument("--clip", type=Path, default=None,
                    help="video clip; its first and last frames become start/end (used if no images are given)")
    ap.add_argument("--height", type=int, default=480, help="pixels, multiple of 32")
    ap.add_argument("--width", type=int, default=832, help="pixels, multiple of 32")
    ap.add_argument("--num-frames", type=int, default=33, help="frames; rounded to 4k+1")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--steps", type=int, default=30, help="sampling steps")
    ap.add_argument("--guidance", type=float, default=6.0, help="CFG scale")
    ap.add_argument("--sampler", choices=["Flow", "Flow_Unipc", "Flow_DPM++"], default="Flow")
    ap.add_argument("--shift", type=float, default=5.0, help="used by Flow_Unipc / Flow_DPM++ only")
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--negative-prompt", default=NEG_PROMPT)
    ap.add_argument("--t5-device", choices=["cuda", "cpu"], default="cuda",
                    help="where the fp32 umT5 encodes the two prompts (cuda needs ~23 GiB briefly)")
    ap.add_argument("--vae-dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--teacache", type=float, default=0.0, help="TeaCache threshold; 0 disables")
    ap.add_argument("--no-strict-sdpa", action="store_true",
                    help="do not force the memory-efficient SDPA backend around DiT forwards")
    ap.add_argument("--mem-cap-gib", type=float, default=None,
                    help="cap this process on the GPU (default: 11 GiB if another user's process is on it, else none)")
    ap.add_argument("--timeout-s", type=int, default=1800, help="internal watchdog (s)")
    ap.add_argument("--tag", default="bridge", help="output file stem")
    return ap.parse_args(argv)


def check_weights(model_dir: Path) -> List[str]:
    """Return the required weight files that are missing (empty list = all present)."""
    missing = [f for f in REQUIRED_FILES if not (model_dir / f).is_file()]
    if not missing and any(model_dir.rglob("*.incomplete")):
        missing.append("*.incomplete present (download unfinished)")
    return missing


def foreign_gpu_processes() -> List[Dict[str, str]]:
    """Compute processes of other users on the visible GPU(s), via nvidia-smi + ps."""
    out: List[Dict[str, str]] = []
    try:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30).stdout
        bus = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
        idx_of = {b.split(",")[1].strip(): b.split(",")[0].strip() for b in bus.strip().splitlines() if b}
        me = os.environ.get("USER", "")
        for line in q.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            gidx = idx_of.get(parts[0], "?")
            if vis and gidx not in vis.split(","):
                continue
            user = subprocess.run(["ps", "-o", "user=", "-p", parts[1]], capture_output=True, text=True).stdout.strip()
            if user != me:
                out.append({"gpu": gidx, "pid": parts[1], "user": user or "unknown", "mem": parts[2]})
    except Exception as e:  # nvidia-smi missing etc.
        out.append({"error": repr(e)})
    return out


def synth_pair(h: int, w: int, seed: int) -> Tuple["Image.Image", "Image.Image"]:
    """Two deterministic 'stage light' images (start/end) when no footage exists yet."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    rng = np.random.default_rng(seed)
    imgs = []
    for k in range(2):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base = np.stack([0.05 + 0.10 * yy / h, 0.02 + 0.05 * xx / w, 0.12 + 0.20 * (1 - yy / h)], -1)
        img = Image.fromarray((base * 255).astype(np.uint8))
        d = ImageDraw.Draw(img, "RGBA")
        for b in range(6):
            x0 = w * (0.1 + 0.15 * b + 0.08 * k)
            col = tuple(int(c) for c in rng.integers(80, 255, 3)) + (110,)
            d.polygon([(x0, 0), (x0 + 30, 0), (x0 + 160 * (b - 2.5) / 2.5 + 200 * k, h), (x0 - 60 + 200 * k, h)], fill=col)
        for _ in range(120):  # crowd silhouettes
            cx, cy = rng.uniform(0, w), rng.uniform(0.75 * h, 1.05 * h)
            r = rng.uniform(8, 22)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(5, 5, 10, 255))
        imgs.append(img.filter(ImageFilter.GaussianBlur(1.2)))
    return imgs[0], imgs[1]


def frames_from_clip(clip: Path) -> Tuple["Image.Image", "Image.Image"]:
    """First and last decodable frames of a video (OpenCV)."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(clip))
    frames = []
    ok, fr = cap.read()
    while ok:
        frames.append(fr)
        ok, fr = cap.read()
    cap.release()
    if len(frames) < 2:
        raise RuntimeError(f"could not decode two frames from {clip}")
    to_pil = lambda a: Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))
    return to_pil(frames[0]), to_pil(frames[-1])


def psnr(a, b) -> float:
    """PSNR in dB between two float arrays in [0, 1]."""
    import numpy as np

    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def run(args: argparse.Namespace, res: Dict[str, Any]) -> None:
    """Load models, generate one bridge, fill ``res`` with measurements."""
    os.environ.setdefault("VIDEOX_ATTENTION_TYPE", "SDPA")
    sys.path.insert(0, str(args.videox_dir))
    import numpy as np
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from omegaconf import OmegaConf
    from PIL import Image
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from videox_fun.models import AutoencoderKLWan, AutoencoderKLWan3_8, AutoTokenizer, Wan2_2Transformer3DModel, WanT5EncoderModel
    from videox_fun.models.cache_utils import get_teacache_coefficients
    from videox_fun.pipeline import Wan2_2FunInpaintPipeline
    from videox_fun.utils import (FlowDPMSolverMultistepScheduler, FlowUniPCMultistepScheduler, filter_kwargs,
                                  get_image_to_video_latent, save_videos_grid)

    from omnimix.patches.videox_t5_cache import encode_prompts, install_prompt_cache

    t_all = time.time()
    assert torch.cuda.is_available(), "CUDA not available"
    device = torch.device("cuda:0")
    res["gpu"] = {"name": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
                  "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    foreign = foreign_gpu_processes()
    res["foreign_gpu_processes"] = foreign
    cap = args.mem_cap_gib if args.mem_cap_gib else (11.0 if any("pid" in f for f in foreign) else None)
    if cap:
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), 0)
    res["mem_cap_gib"] = cap
    weight_dtype = torch.float16
    vae_dtype = torch.float16 if args.vae_dtype == "fp16" else torch.float32
    res["dtypes"] = {"dit": "float16", "vae": args.vae_dtype, "t5": "float32", "autocast": "float16"}
    torch.manual_seed(args.seed)

    cfg = OmegaConf.load(str(args.videox_dir / args.config))
    model_dir = str(args.model_dir)
    tk = cfg["text_encoder_kwargs"]

    # --- inputs -----------------------------------------------------------------------------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.start_image and args.end_image:
        im0, im1 = Image.open(args.start_image).convert("RGB"), Image.open(args.end_image).convert("RGB")
        res["input"] = {"kind": "images", "start": str(args.start_image), "end": str(args.end_image)}
    elif args.clip:
        im0, im1 = frames_from_clip(args.clip)
        res["input"] = {"kind": "clip", "clip": str(args.clip)}
    else:
        im0, im1 = synth_pair(args.height, args.width, args.seed)
        res["input"] = {"kind": "synthetic"}
    p0, p1 = args.out_dir / f"{args.tag}_start.png", args.out_dir / f"{args.tag}_end.png"
    im0.resize((args.width, args.height)).save(p0)
    im1.resize((args.width, args.height)).save(p1)

    # --- umT5 in fp32, encode once, free ------------------------------------------------------------
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(model_dir, tk.get("tokenizer_subpath", "tokenizer")))
    t5 = WanT5EncoderModel.from_pretrained(os.path.join(model_dir, tk.get("text_encoder_subpath", "text_encoder")),
                                           additional_kwargs=OmegaConf.to_container(tk), low_cpu_mem_usage=True,
                                           torch_dtype=torch.float32).eval()
    t5_dev = torch.device("cuda:0") if args.t5_device == "cuda" else torch.device("cpu")
    t5.to(t5_dev)
    cache = encode_prompts(Wan2_2FunInpaintPipeline, tokenizer, t5, [args.prompt, args.negative_prompt], t5_dev)
    del t5
    torch.cuda.empty_cache()
    res["t5"] = {"device": args.t5_device, "seconds": round(time.time() - t0, 2),
                 "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                 "embed_tokens": {k[0][:24]: int(v.shape[0]) for k, v in cache.items()},
                 "embed_absmax": max(float(v.abs().max()) for v in cache.values())}
    torch.cuda.reset_peak_memory_stats()

    # --- DiT + VAE (fp16) exactly as predict_i2v_5b.py -------------------------------------------------
    t0 = time.time()
    tak = cfg["transformer_additional_kwargs"]
    transformer = Wan2_2Transformer3DModel.from_pretrained(
        os.path.join(model_dir, tak.get("transformer_low_noise_model_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(tak), low_cpu_mem_usage=True, torch_dtype=weight_dtype)
    vae_cls = {"AutoencoderKLWan": AutoencoderKLWan, "AutoencoderKLWan3_8": AutoencoderKLWan3_8}[
        cfg["vae_kwargs"].get("vae_type", "AutoencoderKLWan")]
    vae = vae_cls.from_pretrained(os.path.join(model_dir, cfg["vae_kwargs"].get("vae_subpath", "vae")),
                                  additional_kwargs=OmegaConf.to_container(cfg["vae_kwargs"])).to(vae_dtype)
    sched_cls = {"Flow": FlowMatchEulerDiscreteScheduler, "Flow_Unipc": FlowUniPCMultistepScheduler,
                 "Flow_DPM++": FlowDPMSolverMultistepScheduler}[args.sampler]
    if args.sampler in ("Flow_Unipc", "Flow_DPM++"):
        cfg["scheduler_kwargs"]["shift"] = 1
    scheduler = sched_cls(**filter_kwargs(sched_cls, OmegaConf.to_container(cfg["scheduler_kwargs"])))
    from omnimix.patches.videox_t5_cache import TextEncoderStub
    pipeline = Wan2_2FunInpaintPipeline(transformer=transformer, transformer_2=None, vae=vae, tokenizer=tokenizer,
                                        text_encoder=TextEncoderStub(weight_dtype, "cpu"), scheduler=scheduler)
    transformer.to(device)
    vae.to(device)
    install_prompt_cache(pipeline, cache, weight_dtype, device)
    res["load_seconds"] = round(time.time() - t0, 2)
    res["dit_params_M"] = round(sum(p.numel() for p in transformer.parameters()) / 1e6, 1)
    res["dit_dtypes"] = sorted({str(p.dtype) for p in transformer.parameters()})
    res["bf16_params"] = int(sum(p.numel() for m in (transformer, vae) for p in m.parameters() if p.dtype == torch.bfloat16))

    if not args.no_strict_sdpa:
        _fwd = transformer.forward

        def _fwd_eff(*a, **kw):
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return _fwd(*a, **kw)
        transformer.forward = _fwd_eff
    if args.teacache > 0:
        coeff = get_teacache_coefficients(model_dir)
        res["teacache_coefficients_found"] = coeff is not None
        if coeff is not None:
            transformer.enable_teacache(coeff, args.steps, args.teacache, num_skip_start_steps=5, offload=False)

    # --- sample -------------------------------------------------------------------------------------
    tcr = vae.config.temporal_compression_ratio
    video_length = int((args.num_frames - 1) // tcr * tcr) + 1
    res["video_length"] = video_length
    res["latent_frames"] = (video_length - 1) // tcr + 1
    res["dit_tokens"] = res["latent_frames"] * (args.height // 32) * (args.width // 32)
    boundary = tak.get("boundary", 0.900)
    with torch.no_grad():
        input_video, input_video_mask, _clip = get_image_to_video_latent(
            str(p0), str(p1), video_length=video_length, sample_size=[args.height, args.width])
        generator = torch.Generator(device=device).manual_seed(args.seed)
        torch.cuda.synchronize()
        t0 = time.time()
        sample = pipeline(args.prompt, num_frames=video_length, negative_prompt=args.negative_prompt,
                          height=args.height, width=args.width, generator=generator, guidance_scale=args.guidance,
                          num_inference_steps=args.steps, boundary=boundary, video=input_video,
                          mask_video=input_video_mask, shift=args.shift).videos
        torch.cuda.synchronize()
    res["sample_seconds"] = round(time.time() - t0, 2)
    res["seconds_per_step"] = round(res["sample_seconds"] / args.steps, 3)
    res["max_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["max_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)

    # --- checks + save ------------------------------------------------------------------------------
    v = sample.float()
    n_nonfinite = int((~torch.isfinite(v)).sum())
    frames = v[0].permute(1, 2, 3, 0).clamp(0, 1).numpy()  # T,H,W,C in [0,1]
    luma = frames.mean(axis=(1, 2, 3))
    ref0 = np.asarray(Image.open(p0), dtype=np.float32) / 255.0
    ref1 = np.asarray(Image.open(p1), dtype=np.float32) / 255.0
    res["checks"] = {
        "shape": list(sample.shape), "nonfinite_values": n_nonfinite,
        "mean_luma_min": round(float(luma.min()), 4), "mean_luma_max": round(float(luma.max()), 4),
        "black_frames(<0.02)": int((luma < 0.02).sum()),
        "frame_std_min": round(float(frames.reshape(frames.shape[0], -1).std(1).min()), 4),
        "psnr_first_vs_start_db": round(psnr(frames[0], ref0), 2),
        "psnr_last_vs_end_db": round(psnr(frames[-1], ref1), 2),
    }
    Image.fromarray((frames[0] * 255).astype(np.uint8)).save(args.out_dir / f"{args.tag}_first.png")
    Image.fromarray((frames[-1] * 255).astype(np.uint8)).save(args.out_dir / f"{args.tag}_last.png")
    mp4 = args.out_dir / f"{args.tag}.mp4"
    save_videos_grid(sample, str(mp4), fps=args.fps)
    res["video_path"] = str(mp4.relative_to(PROJ)) if mp4.is_relative_to(PROJ) else str(mp4)
    res["total_seconds"] = round(time.time() - t_all, 2)
    ok = n_nonfinite == 0 and res["checks"]["black_frames(<0.02)"] == 0 and mp4.is_file()
    res["status"] = "ok" if ok else "failed"
    if not ok:
        res["error"] = "NaN/Inf or black frames in output" if mp4.is_file() else "video not written"


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point; always writes ``<out-dir>/<tag>.json``."""
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / f"{args.tag}.json"
    res: Dict[str, Any] = {"smoke": "bridge", "status": "started", "args": {k: str(v) for k, v in vars(args).items()},
                           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    missing = check_weights(args.model_dir)
    if missing:
        res.update(status="skipped_missing_weights", missing=missing)
        out_json.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return 2

    def _alarm(signum, frame):  # noqa: ANN001
        raise TimeoutError(f"smoke_bridge exceeded --timeout-s={args.timeout_s}")
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(args.timeout_s)
    try:
        import torch
        import diffusers
        import transformers
        res["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
                           "diffusers": diffusers.__version__, "transformers": transformers.__version__}
        vx = args.videox_dir
        res["videox_commit"] = subprocess.run(["git", "-C", str(vx), "rev-parse", "HEAD"], capture_output=True,
                                              text=True).stdout.strip()
        run(args, res)
    except BaseException as e:  # noqa: BLE001 - we always want the JSON
        res["status"] = "failed"
        res["error"] = repr(e)
        res["traceback"] = traceback.format_exc()[-4000:]
    finally:
        signal.alarm(0)
        res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        out_json.write_text(json.dumps(res, indent=2))
        print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=2))
        if "traceback" in res:
            print(res["traceback"], file=sys.stderr)
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
