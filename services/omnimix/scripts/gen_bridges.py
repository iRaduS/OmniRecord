"""Generate start->end video bridges with Wan2.2-Fun-5B-InP (base, or base + an L1 LoRA), fp16 on V100.

Inputs: ``--pairs data/v1/val_pairs.json`` (rows with ``pair_id, start_image, end_image, caption``) or
``--start-image A --end-image B [--prompt P]``. 33 frames, 480x832, 24 fps by default.

- DiT + VAE in fp16, PyTorch SDPA (memory-efficient backend), Flow sampler (as T01's smoke test).
- umT5 embeddings memoised (STACK_BRIEF pitfall): prompts are looked up in the fp32 cache
  ``data/v1/text_emb/cache.pt``; missing prompts are encoded once with an fp32 umT5 (then freed);
  ``pipeline._get_t5_prompt_embeds`` is memoised and the encoder replaced by a stub
  (``omnimix.patches.videox_t5_cache``), so latents/autocast stay fp16.
- LoRA: ``--lora`` = an L1 checkpoint dir (uses its kohya-format
  ``lora_diffusion_pytorch_model_compatible_with_comfyui.safetensors``) or a .safetensors file; merged
  with VideoX-Fun ``merge_lora`` at ``--lora-weight``.
- Output: ``<out>/<pair_id>.mp4`` (+ first/last PNG) and one JSON row per bridge in ``<out>/bridges.jsonl``
  (seconds, peak memory, non-finite count, black-frame count, endpoint PSNR).

Usage::

    CUDA_VISIBLE_DEVICES=0 python scripts/gen_bridges.py --pairs data/v1/val_pairs.json --limit 2 \
        --lora runs/L1/checkpoint-1000 --out results/bridges/l1 --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJ = Path("/cluster/vol1/radutv/omni_records")
VX = PROJ / "src/third_party/VideoX-Fun"
KOHYA = "lora_diffusion_pytorch_model_compatible_with_comfyui.safetensors"


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, help="val_pairs.json")
    ap.add_argument("--kinds", default="", help="comma list of pair kinds to keep (intra,cross,demo); default all")
    ap.add_argument("--limit", type=int, default=0, help="max pairs (after --kinds), 0 = all")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--start-image", type=Path)
    ap.add_argument("--end-image", type=Path)
    ap.add_argument("--prompt", default="", help="prompt for --start/--end (default: captions.bridge_prompt crowd/night)")
    ap.add_argument("--lora", type=Path, default=None, help="L1 checkpoint dir or kohya .safetensors")
    ap.add_argument("--lora-weight", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=6.0)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--t5-cache", type=Path, default=PROJ / "data/v1/text_emb/cache.pt")
    ap.add_argument("--model-dir", type=Path, default=PROJ / "models/alibaba-pai__Wan2.2-Fun-5B-InP")
    ap.add_argument("--mem-cap-gib", type=float, default=0.0, help="0 = auto (11 GiB if a foreign process is on the GPU)")
    return ap.parse_args(argv)


def foreign_processes_on_gpu0() -> List[str]:
    """PIDs of other users' compute processes on the first visible GPU (best effort)."""
    try:
        import torch
        uuid = "GPU-" + str(torch.cuda.get_device_properties(0).uuid)
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
        pids = [l.split(",")[1].strip() for l in out.splitlines() if l.startswith(uuid)]
        mine = set(subprocess.run(["pgrep", "-u", os.environ.get("USER", "")], capture_output=True, text=True).stdout.split())
        return [p for p in pids if p not in mine]
    except Exception:  # noqa: BLE001
        return []


def load_pairs(a: argparse.Namespace) -> List[Dict[str, Any]]:
    """Pairs to render (sharded)."""
    if a.pairs:
        pairs = json.load(open(a.pairs))
        if a.kinds:
            keep = set(a.kinds.split(","))
            pairs = [p for p in pairs if p.get("kind") in keep]
    else:
        sys.path.insert(0, str(PROJ / "src"))
        from omnimix.captions import bridge_prompt
        pairs = [{"pair_id": "pair", "kind": "images", "start_image": str(a.start_image), "end_image": str(a.end_image),
                  "caption": a.prompt or bridge_prompt("crowd", "night", "handheld")}]
    if a.limit:
        pairs = pairs[: a.limit]
    return pairs[a.shard:: a.num_shards]


def main(argv: List[str] | None = None) -> int:
    """Render all requested bridges; exit 0 if every bridge is finite and non-black."""
    a = parse_args(argv)
    os.environ.setdefault("VIDEOX_ATTENTION_TYPE", "SDPA")
    sys.path.insert(0, str(VX))
    sys.path.insert(0, str(PROJ / "src"))
    import numpy as np
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from omegaconf import OmegaConf
    from PIL import Image
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from videox_fun.models import AutoencoderKLWan3_8, AutoTokenizer, Wan2_2Transformer3DModel, WanT5EncoderModel
    from videox_fun.pipeline import Wan2_2FunInpaintPipeline
    from videox_fun.utils import filter_kwargs, get_image_to_video_latent, merge_lora, save_videos_grid

    from omnimix.captions import NEGATIVE_PROMPT
    from omnimix.patches.videox_t5_cache import TextEncoderStub, encode_prompts, install_prompt_cache

    pairs = load_pairs(a)
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    foreign = foreign_processes_on_gpu0()
    cap = a.mem_cap_gib or (11.0 if foreign else 0.0)
    if cap:
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap / (torch.cuda.get_device_properties(0).total_memory / 2**30)), 0)
    dt = torch.float16
    cfg = OmegaConf.load(str(VX / "config/wan2.2/wan_civitai_5b.yaml"))
    tk, tak = cfg["text_encoder_kwargs"], cfg["transformer_additional_kwargs"]
    md = str(a.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(md, tk.get("tokenizer_subpath", "tokenizer")))

    # ---- umT5 embeddings: fp32 cache, encode only what is missing --------------------------------
    t0 = time.time()
    want = list(dict.fromkeys([p["caption"] for p in pairs] + [NEGATIVE_PROMPT]))
    cache: Dict = {}
    if a.t5_cache.exists():
        ent = torch.load(a.t5_cache, map_location="cpu", weights_only=False)["entries"]
        cache = {(c, 512): ent[c]["emb"].float() for c in want if c in ent}
    missing = [c for c in want if (c, 512) not in cache]
    if missing:
        t5 = WanT5EncoderModel.from_pretrained(os.path.join(md, tk.get("text_encoder_subpath", "text_encoder")),
                                               additional_kwargs=OmegaConf.to_container(tk), low_cpu_mem_usage=True,
                                               torch_dtype=torch.float32).eval().to(device)
        cache.update(encode_prompts(Wan2_2FunInpaintPipeline, tokenizer, t5, missing, device))
        del t5
        torch.cuda.empty_cache()
    t5_info = {"cached": len(want) - len(missing), "encoded": len(missing), "seconds": round(time.time() - t0, 1)}

    # ---- DiT + VAE fp16, optional LoRA merge ---------------------------------------------------------
    t0 = time.time()
    transformer = Wan2_2Transformer3DModel.from_pretrained(
        os.path.join(md, tak.get("transformer_low_noise_model_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(tak), low_cpu_mem_usage=True, torch_dtype=dt)
    vae = AutoencoderKLWan3_8.from_pretrained(os.path.join(md, cfg["vae_kwargs"].get("vae_subpath", "vae")),
                                              additional_kwargs=OmegaConf.to_container(cfg["vae_kwargs"])).to(dt)
    scheduler = FlowMatchEulerDiscreteScheduler(**filter_kwargs(FlowMatchEulerDiscreteScheduler,
                                                                 OmegaConf.to_container(cfg["scheduler_kwargs"])))
    pipe = Wan2_2FunInpaintPipeline(transformer=transformer, transformer_2=None, vae=vae, tokenizer=tokenizer,
                                    text_encoder=TextEncoderStub(dt, "cpu"), scheduler=scheduler)
    transformer.to(device)
    vae.to(device)
    install_prompt_cache(pipe, cache, dt, device)
    lora_file = None
    if a.lora:
        lora_file = a.lora / KOHYA if a.lora.is_dir() else a.lora
        pipe = merge_lora(pipe, str(lora_file), a.lora_weight, device=device, dtype=dt)
    _fwd = transformer.forward

    def _fwd_eff(*x: Any, **kw: Any):
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return _fwd(*x, **kw)
    transformer.forward = _fwd_eff
    load_s = round(time.time() - t0, 1)

    tcr = vae.config.temporal_compression_ratio
    n_frames = int((a.frames - 1) // tcr * tcr) + 1
    boundary = tak.get("boundary", 0.900)
    ok_all = True
    with open(a.out / "bridges.jsonl", "a") as log:
        for p in pairs:
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                vid, mask, _ = get_image_to_video_latent(p["start_image"], p["end_image"], video_length=n_frames,
                                                         sample_size=[a.height, a.width])
                gen = torch.Generator(device=device).manual_seed(a.seed)
                torch.cuda.synchronize()
                t1 = time.time()
                out = pipe(p["caption"], num_frames=n_frames, negative_prompt=NEGATIVE_PROMPT, height=a.height,
                           width=a.width, generator=gen, guidance_scale=a.guidance, num_inference_steps=a.steps,
                           boundary=boundary, video=vid, mask_video=mask, shift=a.shift).videos
                torch.cuda.synchronize()
                secs = time.time() - t1
            v = out.float()
            nonfinite = int((~torch.isfinite(v)).sum())
            fr = v[0].permute(1, 2, 3, 0).clamp(0, 1).numpy()
            luma = fr.mean(axis=(1, 2, 3))
            r0 = np.asarray(Image.open(p["start_image"]).convert("RGB").resize((a.width, a.height)), np.float32) / 255
            r1 = np.asarray(Image.open(p["end_image"]).convert("RGB").resize((a.width, a.height)), np.float32) / 255

            def psnr(x: np.ndarray, y: np.ndarray) -> float:
                return float(10 * np.log10(1.0 / max(float(((x - y) ** 2).mean()), 1e-10)))
            mp4 = a.out / f"{p['pair_id']}.mp4"
            save_videos_grid(out, str(mp4), fps=a.fps)
            Image.fromarray((fr[0] * 255).astype(np.uint8)).save(a.out / f"{p['pair_id']}_first.png")
            Image.fromarray((fr[-1] * 255).astype(np.uint8)).save(a.out / f"{p['pair_id']}_last.png")
            row = {"pair_id": p["pair_id"], "kind": p.get("kind"), "caption": p["caption"], "mp4": str(mp4),
                   "lora": str(lora_file) if lora_file else None, "lora_weight": a.lora_weight if lora_file else 0.0,
                   "seed": a.seed, "steps": a.steps, "guidance": a.guidance, "frames": n_frames,
                   "height": a.height, "width": a.width, "seconds": round(secs, 2),
                   "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   "nonfinite": nonfinite, "black_frames": int((luma < 0.02).sum()),
                   "has_nan": nonfinite > 0, "has_black": bool((luma < 0.02).any()),
                   "psnr_first_db": round(psnr(fr[0], r0), 2), "psnr_last_db": round(psnr(fr[-1], r1), 2),
                   "load_seconds": load_s, "t5": t5_info, "mem_cap_gib": cap or None, "foreign_pids": foreign}
            ok_all &= (nonfinite == 0 and row["black_frames"] == 0)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps({k: row[k] for k in ("pair_id", "seconds", "peak_mem_gib", "nonfinite", "black_frames",
                                                   "psnr_first_db", "psnr_last_db")}), flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
