"""R7 audio-video transition coupling: editor rule book, FX curves and programmatic video transitions.

Rule book (docs/DATA_RECIPES.md R7; a prior with stochastic deviations, not ground truth):
  cut (drop)        -> hard_cut or flash on the impact downbeat
  filter sweep      -> zoom_blur, zoom/blur curves tied to the sweeping deck's filter cutoff
  echo-out          -> glitch (freeze/stutter: VIDEO_TRANSITIONS has no 'freeze'; glitch is the closest class)
  bass swap         -> hard_cut on the swap beat (or whip_pan)
  long blend/break  -> dissolve
With probability ``p_dev`` (default 0.2) the video transition is drawn uniformly instead (``rule='deviation'``).

FX curves (FX_CONTROLS = zoom_motion, flash, blur, shake), P points over the transition window, in [0, 1].
Frames are rendered on two boundary frames (A = last frame of the outgoing shot, B = first frame of
the incoming one) at window positions ``FRAME_OFFSETS`` (curve points relative to the impact).
"""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from omnimix.core import FX_CONTROLS, MIX_CONTROLS, VIDEO_TRANSITIONS

P = 64
ZOOM, FLASH, BLUR, SHAKE = (FX_CONTROLS.index(c) for c in FX_CONTROLS)
FILT, ECHO = MIX_CONTROLS.index("filter"), MIX_CONTROLS.index("echo_send")
SYNTH_VTRANS = ("hard_cut", "flash", "dissolve", "zoom_blur", "whip_pan", "glitch")
FRAME_OFFSETS = (-6, -2, 2, 6)   # curve points around the impact (P = 64 over the window)


def rule_vtrans(template: str, section_a: int, rng: np.random.Generator, p_dev: float = 0.2) -> Tuple[str, str]:
    """(video transition name, 'rule' | 'deviation') for an R1 template."""
    if rng.random() < p_dev:
        return str(rng.choice(SYNTH_VTRANS)), "deviation"
    from omnimix.core import SECTIONS
    if section_a == SECTIONS.index("break"):
        return "dissolve", "rule"
    if template == "cut":
        return ("flash" if rng.random() < 0.4 else "hard_cut"), "rule"
    if template.startswith("filter_sweep"):
        return "zoom_blur", "rule"
    if template == "echo_out":
        return "glitch", "rule"
    if template == "bass_swap":
        return ("whip_pan" if rng.random() < 0.3 else "hard_cut"), "rule"
    return "dissolve", "rule"


def fx_curves(vtrans: str, template: str, automation: np.ndarray, impact_pos: float, n_beats: int,
              rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, float]]:
    """(4, P) FX curves in [0, 1] for a video transition, tied to the audio automation where the rules say so."""
    t = np.linspace(0, 1, P)
    u = 1.0 / n_beats
    fx = np.zeros((len(FX_CONTROLS), P), np.float32)
    prm: Dict[str, float] = {}
    if vtrans == "flash":
        tau = float(rng.uniform(0.5, 2.0)) * u
        fx[FLASH] = np.where(t >= impact_pos, np.exp(-(t - impact_pos) / tau), np.exp(-(impact_pos - t) / (0.25 * u)))
        prm["tau_beats"] = tau / u
    elif vtrans == "zoom_blur":
        deck = 1 if template == "filter_sweep_in" else 0
        f = automation[deck, :, FILT].mean(0)
        z = np.clip(np.abs(f - 0.5) * 2, 0, 1)
        if z.max() < 1e-3:   # deviation onto a template without a sweep: ramp into the impact
            z = np.clip(1 - np.abs(t - impact_pos) / (4 * u), 0, 1)
        fx[ZOOM], fx[BLUR] = z, 0.7 * z
        prm["tied_to"] = float(deck)
    elif vtrans == "whip_pan":
        w = float(rng.uniform(0.5, 1.5)) * u
        tri = np.clip(1 - np.abs(t - impact_pos) / w, 0, 1)
        fx[ZOOM], fx[BLUR] = tri, 0.8 * tri
        prm["width_beats"] = w / u
    elif vtrans == "glitch":
        e = automation[0, :, ECHO].mean(0)
        if e.max() < 1e-3:
            e = np.clip(1 - np.abs(t - impact_pos) / (2 * u), 0, 1)
        beat_phase = (t / u) % 1.0
        fx[SHAKE] = np.clip(e * (beat_phase < 0.25), 0, 1)
        fx[BLUR] = 0.3 * e
    elif vtrans == "dissolve":
        fx[BLUR] = 0.1 * np.clip(1 - np.abs(t - impact_pos) / (4 * u), 0, 1)
    return np.clip(fx, 0, 1).astype(np.float32), prm


def dissolve_alpha(t: float, impact_pos: float, n_beats: int) -> float:
    """B's opacity at window position t: 2-bar dissolve centred on the impact, else a cut at the impact."""
    d = 8.0 / n_beats
    return float(np.clip((t - (impact_pos - d / 2)) / d, 0, 1))


def render_frame(a: np.ndarray, b: np.ndarray, vtrans: str, fx: np.ndarray, k: int, impact_pos: float,
                 n_beats: int, rng: np.random.Generator) -> np.ndarray:
    """One output frame (uint8 HxWx3) of a programmatic transition at curve point k."""
    t = k / (P - 1)
    al = dissolve_alpha(t, impact_pos, n_beats) if vtrans == "dissolve" else float(t >= impact_pos)
    img = (1 - al) * a.astype(np.float32) + al * b.astype(np.float32)
    H, W = img.shape[:2]
    z, fl, bl, sh = (float(fx[c, k]) for c in (ZOOM, FLASH, BLUR, SHAKE))
    if vtrans == "whip_pan" and z > 0:
        L = max(1, int(80 * z))
        ker = np.zeros((1, L), np.float32)
        ker[0, :] = 1.0 / L
        img = cv2.filter2D(img, -1, ker)
        img = np.roll(img, int((1 if t < impact_pos else -1) * 0.3 * W * z), axis=1)
    elif z > 0:
        s = 1 + 0.6 * z
        M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, s)
        img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    if bl > 0.01:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=1 + 10 * bl)
    if sh > 0.01:
        dx, dy = (rng.uniform(-1, 1, 2) * 25 * sh).astype(int)
        img = np.roll(img, (dy, dx), axis=(0, 1))
        img[..., 0] = np.roll(img[..., 0], int(12 * sh), axis=1)
        img[..., 2] = np.roll(img[..., 2], -int(12 * sh), axis=1)
    if fl > 0:
        img = img * (1 - fl) + 255.0 * fl
    return np.clip(img, 0, 255).astype(np.uint8)


def read_frame(path: str, last: bool) -> np.ndarray | None:
    """First or last decodable frame of a short clip (RGB uint8)."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if last and n > 2:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n - 2)
    ok, fr, out = True, None, None
    while ok:
        ok, fr = cap.read()
        if ok:
            out = fr
            if not last:
                break
    cap.release()
    return None if out is None else cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def read_frame_at(path: str, t_s: float) -> np.ndarray | None:
    """Frame at time t_s (s) of a video (RGB uint8), long side resized to <= 640."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_s) * 1000.0)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        return None
    h, w = fr.shape[:2]
    s = min(1.0, 640 / max(h, w))
    if s < 1:
        fr = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)


class SigLIPImages:
    """SigLIP 2 so400m vision tower (fp16) with T03's preprocessing (bilinear squash to 384, [-1, 1])."""

    def __init__(self, model_dir: str, device: str = "cuda"):
        import torch
        from transformers import AutoModel
        m = AutoModel.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="sdpa")
        self.vision = m.vision_model.eval().requires_grad_(False).to(device=device, dtype=torch.float16)
        self.model = m
        self.device = device

    def __call__(self, frames: list) -> np.ndarray:
        import torch
        from PIL import Image
        u8 = np.stack([np.asarray(Image.fromarray(f).resize((384, 384), resample=Image.BILINEAR)) for f in frames])
        x = torch.from_numpy(u8).to(self.device).permute(0, 3, 1, 2).float()
        x = ((x / 255.0 - 0.5) / 0.5).half()
        with torch.no_grad():
            e = self.model.get_image_features(pixel_values=x).float()
        if not torch.isfinite(e).all():
            raise FloatingPointError("non-finite SigLIP embedding")
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float16)


__all__ = ["rule_vtrans", "fx_curves", "render_frame", "read_frame", "read_frame_at", "SigLIPImages",
           "SYNTH_VTRANS", "FRAME_OFFSETS", "P"]
