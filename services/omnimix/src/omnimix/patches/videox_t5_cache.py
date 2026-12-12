"""Prompt-embedding cache for VideoX-Fun Wan pipelines (fp32 umT5, fp16 DiT on V100).

Why: ``Wan2_2FunInpaintPipeline.__call__`` sets its latent/autocast dtype from
``self.text_encoder.dtype`` (pipeline_wan2_2_fun_inpaint.py, ``weight_dtype =
self.text_encoder.dtype``), so an fp32 umT5 inside the pipeline would turn the whole DiT
run into fp32. Passing ``prompt_embeds`` tensors is also unsafe: the pipeline builds
``negative_prompt_embeds + prompt_embeds`` (list concatenation for the lists returned by
``_get_t5_prompt_embeds``, but an elementwise add for tensors).

What this module does instead:
1. ``encode_prompts`` runs VideoX-Fun's own ``_get_t5_prompt_embeds`` (unbound, on a
   namespace holding tokenizer + text encoder) with the encoder in fp32, on GPU or CPU.
2. ``install_prompt_cache`` memoises ``pipeline._get_t5_prompt_embeds`` with those
   embeddings (cast to the DiT dtype) and swaps ``pipeline.text_encoder`` for a
   parameter-light ``TextEncoderStub`` that reports the DiT dtype/device, so the 11 GB
   encoder never has to sit on the GPU during sampling.
"""
from __future__ import annotations

import types
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn

CacheKey = Tuple[str, int]


class TextEncoderStub(nn.Module):
    """Stand-in for the umT5 encoder after its outputs were cached.

    Exposes ``dtype`` and ``device`` (what the pipeline and diffusers'
    ``_execution_device`` read) and refuses to run a forward pass.
    """

    def __init__(self, dtype: torch.dtype, device: torch.device | str) -> None:
        super().__init__()
        self.register_buffer("_probe", torch.zeros(1, dtype=dtype, device=device), persistent=False)

    @property
    def dtype(self) -> torch.dtype:  # type: ignore[override]
        return self._probe.dtype

    @property
    def device(self) -> torch.device:
        return self._probe.device

    def forward(self, *args, **kwargs):  # noqa: D401
        raise RuntimeError("TextEncoderStub: prompt not in cache; encode it with encode_prompts() first")


@torch.no_grad()
def encode_prompts(pipeline_cls: type, tokenizer, text_encoder: nn.Module, prompts: Iterable[str],
                   device: torch.device | str, max_sequence_length: int = 512) -> Dict[CacheKey, torch.Tensor]:
    """Encode each unique prompt once with VideoX-Fun's ``_get_t5_prompt_embeds``.

    Args:
        pipeline_cls: the VideoX-Fun pipeline class (e.g. ``Wan2_2FunInpaintPipeline``).
        tokenizer: umT5 tokenizer.
        text_encoder: ``WanT5EncoderModel`` already on ``device`` in the desired compute dtype
            (fp32 recommended on V100).
        prompts: prompt strings (duplicates are encoded once).
        device: device the encoder runs on.
        max_sequence_length: token budget (VideoX-Fun default 512).

    Returns:
        ``{(prompt, max_sequence_length): embedding [L_tokens, 4096] fp32 on CPU}``.

    Raises:
        FloatingPointError: if any embedding contains NaN/Inf.
    """
    ns = types.SimpleNamespace(tokenizer=tokenizer, text_encoder=text_encoder, _execution_device=torch.device(device))
    cache: Dict[CacheKey, torch.Tensor] = {}
    for p in dict.fromkeys(prompts):
        out = pipeline_cls._get_t5_prompt_embeds(ns, p, 1, max_sequence_length, torch.device(device), torch.float32)
        emb = out[0].detach().float().cpu()
        if not torch.isfinite(emb).all():
            raise FloatingPointError(f"non-finite umT5 embedding for prompt {p[:60]!r}")
        cache[(p, max_sequence_length)] = emb
    return cache


def install_prompt_cache(pipeline, cache: Dict[CacheKey, torch.Tensor], dtype: torch.dtype,
                         device: torch.device | str) -> None:
    """Memoise ``pipeline._get_t5_prompt_embeds`` and replace the text encoder by a stub.

    Args:
        pipeline: a VideoX-Fun Wan pipeline instance.
        cache: output of :func:`encode_prompts`.
        dtype: DiT compute dtype (``torch.float16`` on V100); becomes ``pipeline.text_encoder.dtype``.
        device: execution device of the DiT.
    """
    def _cached(self_, prompt=None, num_videos_per_prompt: int = 1, max_sequence_length: int = 512,
                device=None, dtype=None) -> List[torch.Tensor]:  # noqa: ANN001
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        dev = device if device is not None else self_._execution_device
        dt = dtype if dtype is not None else self_.text_encoder.dtype
        out: List[torch.Tensor] = []
        for p in prompts:
            key = (p, max_sequence_length)
            if key not in cache:
                raise KeyError(f"prompt not cached: {p[:60]!r}")
            out.extend([cache[key].to(device=dev, dtype=dt)] * num_videos_per_prompt)
        return out

    pipeline._get_t5_prompt_embeds = types.MethodType(_cached, pipeline)
    stub = TextEncoderStub(dtype, device)
    # diffusers' register_modules keeps the attribute and config in sync; plain setattr is enough here
    pipeline.text_encoder = stub
