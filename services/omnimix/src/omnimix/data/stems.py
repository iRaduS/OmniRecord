"""Demucs v4 (HTDemucs) stem separation for the excerpts R1/R3 use.

Weights: ``models/KeighBee__demucs`` (HF mirror of the 4-source ``htdemucs`` model, 41,984,456
parameters, loads strictly into ``demucs.htdemucs.HTDemucs`` with its ``config.json``). The
official host (dl.fbaipublicfiles.com) is not on the project's network allowlist.

Runs in fp32 (the model contains STFTs; it is small), deterministic cuDNN, no random shifts,
so separating the same samples twice on the same GPU gives the same stems.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from omnimix.core import STEMS

DEMUCS_DIR = Path(__file__).resolve().parents[3] / "models" / "KeighBee__demucs"


class StemSeparator:
    """Mono or stereo 44.1 kHz audio -> stems in ``core.STEMS`` order (drums, bass, vocals, other)."""

    sample_rate = 44100

    def __init__(self, device: str = "cuda", model_dir: Path = DEMUCS_DIR):
        from demucs.htdemucs import HTDemucs
        import safetensors.torch as st

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
        self.model = HTDemucs(**cfg)
        self.model.load_state_dict(st.load_file(str(Path(model_dir) / "model.safetensors")), strict=True)
        self.model.eval().to(device)
        self.device = device
        self.order = [cfg["sources"].index(s) for s in STEMS]

    @torch.no_grad()
    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: (T,) mono or (2, T) stereo float32 at 44.1 kHz.

        Returns float32 stems (4, T) for mono input or (4, 2, T) for stereo input.
        """
        from demucs.apply import apply_model

        mono = x.ndim == 1
        wav = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        wav = wav[None].repeat(2, 1) if mono else wav
        ref = wav.mean(0)
        mu, sd = ref.mean(), ref.std().clamp_min(1e-8)
        out = apply_model(self.model, ((wav - mu) / sd)[None], shifts=0, split=True, overlap=0.25,
                          progress=False, device=self.device, num_workers=0)[0]
        out = (out * sd + mu / out.shape[0]).cpu().numpy()[self.order]  # (4, 2, T)
        return out.mean(1) if mono else out


def vocal_share(stems: np.ndarray) -> float:
    """Energy share of the vocals stem (0..1) for stems in STEMS order, (4, T) or (4, 2, T)."""
    e = (stems.astype(np.float64) ** 2).reshape(stems.shape[0], -1).sum(1)
    return float(e[STEMS.index("vocals")] / max(e.sum(), 1e-12))
