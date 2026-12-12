"""Frozen host for L2: Wan2.2-Fun-5B-InP DiT (fp16) + L1 LoRA merged in memory + Wan2.2 VAE (task T08)."""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

PROJ = Path(__file__).resolve().parents[3]
VX = PROJ / "src" / "third_party" / "VideoX-Fun"
MODEL_DIR = PROJ / "models" / "alibaba-pai__Wan2.2-Fun-5B-InP"
KOHYA = "lora_diffusion_pytorch_model_compatible_with_comfyui.safetensors"
L1_CKPT = PROJ / "runs" / "L1" / "checkpoint-2300"     # T08 step 1 choice (see reports/T08_adapters.md)
CFG = "config/wan2.2/wan_civitai_5b.yaml"


def _vx() -> None:
    os.environ.setdefault("VIDEOX_ATTENTION_TYPE", "SDPA")
    if str(VX) not in sys.path:
        sys.path.insert(0, str(VX))


def load_host(device: torch.device, l1_ckpt: Optional[Path] = L1_CKPT, model_dir: Path = MODEL_DIR,
              lora_weight: float = 1.0) -> Tuple[Any, Any, Any]:
    """Return (transformer fp16 frozen eval, vae fp16 frozen eval, omegaconf cfg) on ``device``."""
    _vx()
    from omegaconf import OmegaConf
    from videox_fun.models import AutoencoderKLWan3_8, Wan2_2Transformer3DModel
    from videox_fun.utils import merge_lora

    cfg = OmegaConf.load(str(VX / CFG))
    tak = cfg["transformer_additional_kwargs"]
    dt = torch.float16
    tr = Wan2_2Transformer3DModel.from_pretrained(
        os.path.join(model_dir, tak.get("transformer_low_noise_model_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(tak), low_cpu_mem_usage=True, torch_dtype=dt)
    vae = AutoencoderKLWan3_8.from_pretrained(os.path.join(model_dir, cfg["vae_kwargs"].get("vae_subpath", "vae")),
                                              additional_kwargs=OmegaConf.to_container(cfg["vae_kwargs"])).to(dt)
    tr.to(device)
    vae.to(device)
    if l1_ckpt is not None:
        f = Path(l1_ckpt) / KOHYA if Path(l1_ckpt).is_dir() else Path(l1_ckpt)
        merge_lora(types.SimpleNamespace(transformer=tr), str(f), lora_weight, device=device, dtype=dt,
                   transformer_only=True)
    for m in (tr, vae):
        m.requires_grad_(False)
        m.eval()
    return tr, vae, cfg


def inpaint_inputs(vae: Any, pixels: torch.Tensor, keep: Tuple[int, ...] = (0, -1)) -> Dict[str, torch.Tensor]:
    """VideoX-Fun ``train_lora.py`` inpaint conditioning for the first/last-frame bridge mask.

    pixels (B, C, F, H, W) in [-1, 1] fp16. Returns latents, inpaint_latents (mask + masked-video latents) and
    mask_conditions, exactly as the upstream training loop builds them (``resize_mask`` copied below).
    """
    B, C, Fr, H, W = pixels.shape
    mask = torch.ones(B, 1, Fr, H, W, device=pixels.device, dtype=pixels.dtype)
    for k in keep:
        mask[:, :, k] = 0
    masked = torch.where(mask.bool(), torch.zeros_like(pixels), pixels)          # inpaint_mask_fill_value = 0
    latents = vae.encode(pixels)[0].sample()
    m = torch.cat([torch.repeat_interleave(mask[:, :, 0:1], repeats=4, dim=2), mask[:, :, 1:]], dim=2)
    m = m.view(B, m.shape[2] // 4, 4, H, W).transpose(1, 2)
    mask_conditions = F.interpolate(m[:, :1], size=latents.size()[-3:], mode="trilinear",
                                    align_corners=True).to(pixels.dtype)
    mlat = _resize_mask(1 - m, latents)
    mask_latents = vae.encode(masked)[0].sample()
    return {"latents": latents, "inpaint_latents": torch.cat([mlat, mask_latents], dim=1),
            "mask_conditions": mask_conditions}


def _resize_mask(mask: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
    """Copy of VideoX-Fun ``train_lora.resize_mask`` (process_first_frame_only=True)."""
    ls = list(latent.size()[2:])
    first = F.interpolate(mask[:, :, 0:1], size=[1] + ls[1:], mode="trilinear", align_corners=False)
    if ls[0] - 1 > 0:
        rest = F.interpolate(mask[:, :, 1:], size=[ls[0] - 1] + ls[1:], mode="trilinear", align_corners=False)
        return torch.cat([first, rest], dim=2)
    return first


def l2_noisy(latents: torch.Tensor, inp: Dict[str, torch.Tensor], noise: torch.Tensor, sigma: torch.Tensor,
             t: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flow-matching noisy latents + per-token timesteps for the 5B model (upstream ``is_5b`` branch).

    Returns (noisy_latents, timesteps (B, seq_len), target = noise - latents)."""
    noisy = (1.0 - sigma) * latents + sigma * noise
    target = noise - latents
    mc = inp["mask_conditions"].clone()
    mc[:, :, 1:] = 1
    B = latents.shape[0]
    if not mc[:, :, 0].any():
        noisy = (1 - mc) * inp["inpaint_latents"][:, -latents.shape[1]:] + mc * noisy
        tt = (mc[:, 0, :, ::2, ::2] * t[:, None, None, None]).flatten(1)
        ts = torch.cat([tt, tt.new_ones(B, seq_len - tt.size(1)) * t[:, None]], dim=1)
    else:
        ts = mc.new_ones(B, seq_len) * t[:, None]
    return noisy, ts, target


def fm_loss(pred: torch.Tensor, target: torch.Tensor, threshold: float = 50.0) -> torch.Tensor:
    """Upstream ``custom_mse_loss`` with weighting 'none' (fp32)."""
    pred, target = pred.float(), target.float()
    m = ((pred - target).abs() <= threshold).float()
    return (F.mse_loss(pred, target, reduction="none") * m).mean()


def load_l2(path: Path, device: torch.device, coupler_fallback: Path = PROJ / "runs" / "coupler" / "best.pt"):
    """Load an L2 checkpoint dir (``l2_weights.pt``) -> (L2Conditioner, CouplerModel, meta), eval mode."""
    from omnimix import t05
    from omnimix.l2.adapters import L2Conditioner

    sd = torch.load(Path(path) / "l2_weights.pt", map_location="cpu", weights_only=False)
    cond = L2Conditioner(**sd.get("cond_cfg", {}))
    cond.load_state_dict(sd["cond"])
    coupler = t05.load_coupler(coupler_fallback, "cpu")
    coupler.load_state_dict(sd["coupler"])
    return cond.to(device).eval(), coupler.to(device).eval(), {k: sd[k] for k in ("step", "cond_cfg") if k in sd}
