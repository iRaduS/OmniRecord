"""L2 bridge adapters: 15 ``GatedCrossAttnAdapter`` after every 2nd Wan2.2 DiT block (task T08).

Condition per bridge (one sample):
- 8 coupler ``video_tokens`` (512-d, no time axis): always visible to every host token;
- 8 beat-local MERT per-beat tokens (1024-d -> 512 by ``music_proj``) with times in seconds relative to the
  clip's first frame: visible to a host token only within +-``window`` (0.3 s) of its latent-frame time.

Both go through one adapter set (``d_cond`` 512). ``core.GatedCrossAttnAdapter`` applies its time window to all
keys, which would hide the time-less coupler tokens, so ``GlobalLocalGatedAdapter`` subclasses it with the same
parameters and only masks the music keys. The host DiT and the L1 LoRA stay frozen; hooks come from
``core.attach_adapters`` (no edits to the vendored VideoX-Fun code).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from omnimix.core import HOST_BACKBONES, GatedCrossAttnAdapter, attach_adapters, build_bridge_adapters

FPS = 24.0
T_STRIDE = 4          # Wan2.2 VAE temporal compression
N_GLOBAL = 8          # coupler video tokens (Kv)
D_COND = 512          # coupler d_model
D_MERT = 1024


class GlobalLocalGatedAdapter(GatedCrossAttnAdapter):
    """``GatedCrossAttnAdapter`` with ``n_global`` always-visible keys before the time-windowed keys.

    Same parameters as the parent; ``k_time`` (B, Lk - n_global) covers only the windowed keys (s).
    A conditioning batch of 1 is broadcast to the host batch (classifier-free guidance doubles it).
    """

    def forward(self, h: torch.Tensor, cond: torch.Tensor, cond_valid: Optional[torch.Tensor] = None,
                q_time: Optional[torch.Tensor] = None, k_time: Optional[torch.Tensor] = None,
                n_global: int = 0) -> torch.Tensor:
        B = h.shape[0]
        if cond.shape[0] != B:
            cond = cond.expand(B, -1, -1)
            cond_valid = None if cond_valid is None else cond_valid.expand(B, -1)
            q_time = None if q_time is None else q_time.expand(B, -1)
            k_time = None if k_time is None else k_time.expand(B, -1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=h.is_cuda):
            c = self.proj(cond)
        Lq, Lk = h.shape[1], c.shape[1]
        allow = (cond_valid if cond_valid is not None else c.new_ones(B, Lk, dtype=torch.bool))[:, None, :]
        allow = allow.expand(B, Lq, Lk)
        if self.window is not None and q_time is not None and k_time is not None:
            qt = q_time[:, :Lq]
            if qt.shape[1] < Lq:                         # padded host tokens: give them the last time
                qt = torch.cat([qt, qt[:, -1:].expand(B, Lq - qt.shape[1])], 1)
            local = (qt[:, :, None] - k_time[:, None, :]).abs() <= self.window
            allow = torch.cat([allow[..., :n_global], allow[..., n_global:] & local], -1)
        # fp32 adapter weights on an fp16 host: autocast (norms stay fp32) also outside training
        with torch.autocast("cuda", dtype=torch.float16, enabled=h.is_cuda):
            upd = self.up(self.attn(self.down(self.norm(h)), c, allow=allow))
        return h + torch.tanh(self.gate).to(h.dtype) * upd.to(h.dtype)


def latent_frame_times(n_latent: int) -> torch.Tensor:
    """Centre time (s) of each latent frame: frame 0 -> 0, latent i >= 1 covers frames 4i-3..4i."""
    t = (torch.arange(n_latent, dtype=torch.float32) * T_STRIDE - 1.5) / FPS
    t[0] = 0.0
    return t


class L2Conditioner(nn.Module):
    """Trainable L2 head: 15 adapters + MERT projection + token-type embedding (coupler is separate)."""

    def __init__(self, backbone: str = "wan2.2-fun-5b-inp", every: int = 2, d_inner: int = 512,
                 n_heads: int = 8, window: float = 0.3):
        super().__init__()
        hb = HOST_BACKBONES[backbone]
        idx, ref = build_bridge_adapters(**hb, d_cond=D_COND, every=every, d_inner=d_inner, n_heads=n_heads,
                                         window=window)
        self.block_idx: List[int] = idx
        self.adapters = nn.ModuleList([GlobalLocalGatedAdapter(hb["d_host"], D_COND, d_inner, n_heads, window)
                                       for _ in idx])
        assert sum(p.numel() for p in self.adapters.parameters()) == sum(p.numel() for p in ref.parameters())
        self.music_proj = nn.Sequential(nn.LayerNorm(D_MERT), nn.Linear(D_MERT, D_COND))
        self.type_emb = nn.Parameter(torch.zeros(2, D_COND))
        self._cond: Dict[str, torch.Tensor] = {}
        self.handles: list = []

    def attach(self, blocks: Sequence[nn.Module]) -> None:
        """Register forward hooks on the host blocks (``blocks[i]`` for i in ``block_idx``)."""
        self.detach()
        self.handles = attach_adapters([blocks[i] for i in self.block_idx], self.adapters, lambda: self._cond)

    def detach(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def set_cond(self, video_tokens: torch.Tensor, video_valid: torch.Tensor, music: torch.Tensor,
                 music_time: torch.Tensor, music_valid: torch.Tensor, n_latent: int, tokens_per_frame: int) -> None:
        """Set the condition for the next transformer call.

        video_tokens (B, 8, 512), video_valid (B, 8) bool; music (B, M, 1024) MERT per-beat tokens,
        music_time (B, M) s relative to the clip's first frame, music_valid (B, M) bool;
        n_latent latent frames x tokens_per_frame host tokens per latent frame.
        """
        m = self.music_proj(music.float())
        cond = torch.cat([video_tokens.float() + self.type_emb[0], m + self.type_emb[1]], 1)
        valid = torch.cat([video_valid.bool(), music_valid.bool()], 1)
        qt = latent_frame_times(n_latent).to(cond.device).repeat_interleave(tokens_per_frame)[None]
        self._cond = {"cond": cond, "cond_valid": valid, "q_time": qt.expand(cond.shape[0], -1),
                      "k_time": music_time.float(), "n_global": video_tokens.shape[1]}

    def gates(self) -> List[float]:
        return [float(torch.tanh(a.gate.detach()).item()) for a in self.adapters]


def adapter_param_counts(cond: L2Conditioner) -> Dict[str, int]:
    """Trainable parameter counts of the L2 head (excl. coupler)."""
    n_ad = sum(p.numel() for p in cond.adapters.parameters())
    return {"adapters": n_ad, "per_adapter": n_ad // len(cond.adapters), "n_adapters": len(cond.adapters),
            "music_proj": sum(p.numel() for p in cond.music_proj.parameters()), "type_emb": cond.type_emb.numel(),
            "total_head": sum(p.numel() for p in cond.parameters())}
