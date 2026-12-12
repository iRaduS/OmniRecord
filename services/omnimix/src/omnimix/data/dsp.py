"""GPU phase-vocoder DSP for R1 (constant time stretch) and R3 (smooth tempo/pitch ramps).

Tempo and pitch are separated the classic way: a phase-vocoder time stretch by f / p followed by
varispeed resampling by p = 2^(semitones / 12) gives tempo factor f and pitch shift s. Both
stages accept time-varying factors, expressed as functions of the SOURCE position, so one pass
over X|M|Y renders "X unchanged -> smooth ramp across M -> constant (f, s) on Y" seamlessly.
Everything runs in fp32 (torch.stft/istft), deterministic for a given device.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence, Tuple

import numpy as np
import torch

N_FFT, HOP = 2048, 512


def _pv(spec: torch.Tensor, steps: torch.Tensor, hop: int = HOP) -> torch.Tensor:
    """Phase vocoder on (C, F, N) complex spec at fractional input frame positions ``steps`` (K,)."""
    Fq = spec.shape[-2]
    adv = torch.linspace(0, math.pi * hop, Fq, device=spec.device, dtype=torch.float32)[:, None]
    steps = steps.clamp(0, spec.shape[-1] - 1)
    alpha = (steps % 1.0)[None, None]
    s = torch.nn.functional.pad(spec, [0, 2])
    s0 = s.index_select(-1, steps.long())
    s1 = s.index_select(-1, steps.long() + 1)
    ph = s1.angle() - s0.angle() - adv
    ph = ph - 2 * math.pi * torch.round(ph / (2 * math.pi)) + adv
    ph = torch.cat([spec[..., :1].angle(), ph[..., :-1]], -1)
    mag = alpha * s1.abs() + (1 - alpha) * s0.abs()
    acc = torch.remainder(torch.cumsum(ph.double(), -1), 2 * math.pi).float()  # fp64: phases reach ~1e6 rad
    return torch.polar(mag, acc)


def _invert_cumulative(rate_at: np.ndarray, n_out: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Given the read rate per input step (len M), return (input positions per output step, out->in map).

    The output index of input position m is n(m) = sum_{j<m} 1 / rate_j.
    """
    n_of_m = np.concatenate([[0.0], np.cumsum(1.0 / rate_at)])
    total = int(np.floor(n_of_m[-1]))
    n = np.arange(total if n_out is None else n_out, dtype=np.float64)
    pos = np.interp(n, n_of_m, np.arange(len(n_of_m), dtype=np.float64))
    return pos, n_of_m


def render_ramp(x: np.ndarray, sr: int, tempo_fn: Callable[[np.ndarray], np.ndarray],
                pitch_fn: Callable[[np.ndarray], np.ndarray], marks_s: Sequence[float] = (),
                device: str = "cuda") -> Tuple[np.ndarray, np.ndarray]:
    """Time-varying tempo/pitch rendering.

    Args:
        x: (C, T) or (T,) float32 source audio.
        sr: sample rate, Hz.
        tempo_fn: source time (s, array) -> tempo factor f (>1 = faster).
        pitch_fn: source time (s, array) -> pitch shift in semitones.
        marks_s: source times (s) to map onto the output timeline (e.g. M start/end).

    Returns:
        (y float32 with x's channel layout, output times of ``marks_s`` in s).
    """
    mono = x.ndim == 1
    xt = torch.from_numpy(np.atleast_2d(x).astype(np.float32)).to(device)
    win = torch.hann_window(N_FFT, device=device)
    spec = torch.stft(xt, N_FFT, HOP, window=win, return_complex=True)          # (C, F, N)
    N = spec.shape[-1]
    t_frames = np.arange(N) * HOP / sr
    r1 = tempo_fn(t_frames) / 2.0 ** (pitch_fn(t_frames) / 12.0)              # PV read rate per input frame
    steps, k_of_m = _invert_cumulative(r1)                                     # input frame per output frame
    y1 = torch.istft(_pv(spec, torch.from_numpy(steps).float().to(device)), N_FFT, HOP, window=win)
    # varispeed by p: read rate per y1 sample = p(source time of that sample)
    L1 = y1.shape[-1]
    src_frame_of_y1 = np.interp(np.arange(L1) / HOP, np.arange(len(steps)), steps)
    p = 2.0 ** (pitch_fn(src_frame_of_y1 * HOP / sr) / 12.0)
    pos, n_of_m = _invert_cumulative(p)
    pos_t = torch.from_numpy(pos).to(device)
    i0 = pos_t.floor().long().clamp(0, L1 - 1)
    i1 = (i0 + 1).clamp(0, L1 - 1)
    fr = (pos_t - i0.double()).float()[None]
    y = (y1[:, i0] * (1 - fr) + y1[:, i1] * fr).cpu().numpy().astype(np.float32)
    # map marks: source s -> input frame -> output frame (PV) -> y1 sample -> output sample
    m_frames = np.asarray(marks_s, dtype=np.float64) * sr / HOP
    k = np.interp(m_frames, np.arange(len(k_of_m)), k_of_m)                  # PV output frame
    n = np.interp(k * HOP, np.arange(len(n_of_m)), n_of_m)                   # final sample
    return (y[0] if mono else y), n / sr


def stretch_const(x: np.ndarray, rate: float, device: str = "cuda") -> np.ndarray:
    """Key-preserving constant time stretch (rate > 1 = faster) on the GPU."""
    if abs(rate - 1.0) < 1e-9:
        return x.astype(np.float32).copy()
    y, _ = render_ramp(x, 44100, lambda t: np.full_like(t, rate), lambda t: np.zeros_like(t), (), device)
    return y


def smoothstep(u: np.ndarray) -> np.ndarray:
    """Cosine ease 0 -> 1 on u in [0, 1] (zero slope at both ends)."""
    u = np.clip(u, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * u)


def bridge_schedule(m0: float, m1: float, tempo: float, semis: float):
    """(tempo_fn, pitch_fn): identity before m0, cosine ramp across [m0, m1], constant after."""
    def tempo_fn(t):
        return 1.0 + (tempo - 1.0) * smoothstep((np.asarray(t) - m0) / (m1 - m0))

    def pitch_fn(t):
        return semis * smoothstep((np.asarray(t) - m0) / (m1 - m0))
    return tempo_fn, pitch_fn
