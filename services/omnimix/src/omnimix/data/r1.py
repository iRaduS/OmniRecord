"""R1 synthetic DJ transitions with logged mixer automation (docs/DATA_RECIPES.md R1).

A transition is fully described by one parquet row (source pointers, cue beats, tempo ratio,
template, seed, output gain) plus its automation tensor (2 decks, 4 stems, 6 controls, P points)
in ``DifferentiableDJMixer`` units ([0, 1]; EQ 0 dB = 26/32; filter 0.5 = off). Audio is
re-rendered on demand by :func:`render_transition`:

  deck A = A[a_t0_s, a_t0_s + win_s)                     (output timeline = A's tempo)
  deck B = B[b_t0_s, b_t0_s + win_s * rate_b) time-stretched by rate_b = bpm_a / bpm_b
           (GPU phase vocoder, key preserved), so B's beat grid lands on A's
  stems  = HTDemucs of each deck excerpt (STEMS order)
  mix    = DifferentiableDJMixer(stems_a, stems_b, automation, beat_sec = 60 / bpm_a) * out_gain

Templates (-> MIX_TECHNIQUES): bass_swap, long_blend (eq_blend); filter_sweep_out, filter_sweep_in
(filter_sweep); echo_out (echo_out); cut (cut_on_drop). Every time point is quantised to the beat
grid of the window (bars for swaps/cuts), and each draw adds smooth jitter of +-0.01 to the
gain/EQ curves.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from omnimix.core import MIX_CONTROLS, MIX_LENGTHS_BARS, MIX_TECHNIQUES, STEMS
from omnimix.data.audio_io import fit_length, load_audio
from omnimix.data.music_utils import camelot_distance

SR = 44100
P_DEFAULT = 64
EQN = 26.0 / 32.0  # 0 dB on the mixer's (-26, +6) dB EQ scale
TEMPLATES = ("bass_swap", "filter_sweep_out", "filter_sweep_in", "echo_out", "cut", "long_blend")
TEMPLATE_TECHNIQUE = {"bass_swap": "eq_blend", "long_blend": "eq_blend", "filter_sweep_out": "filter_sweep",
                      "filter_sweep_in": "filter_sweep", "echo_out": "echo_out", "cut": "cut_on_drop"}
TEMPLATE_PROBS = {"bass_swap": 0.28, "filter_sweep_out": 0.14, "filter_sweep_in": 0.12,
                  "echo_out": 0.14, "cut": 0.14, "long_blend": 0.18}
TEMPLATE_LENGTHS = {"bass_swap": ((8, 16, 32), (0.3, 0.5, 0.2)), "filter_sweep_out": ((8, 16), (0.4, 0.6)),
                    "filter_sweep_in": ((8, 16), (0.4, 0.6)), "echo_out": ((8, 16), (0.6, 0.4)),
                    "cut": ((8,), (1.0,)), "long_blend": ((16, 32), (0.4, 0.6))}
G, LO, MID, HI, FILT, ECHO = (MIX_CONTROLS.index(c) for c in MIX_CONTROLS)
BASS = STEMS.index("bass")


def _ramp(t: np.ndarray, t0: float, t1: float, v0: float, v1: float) -> np.ndarray:
    """Piecewise-linear: v0 before t0, v1 after t1, linear in between."""
    if t1 <= t0:
        return np.where(t < t0, v0, v1).astype(np.float64)
    return v0 + (v1 - v0) * np.clip((t - t0) / (t1 - t0), 0.0, 1.0)


def make_automation(template: str, length_bars: int, rng: np.random.Generator,
                    P: int = P_DEFAULT) -> Tuple[np.ndarray, Dict[str, float]]:
    """Draw one automation tensor (2, S, C, P) in [0, 1] from a DJ template.

    Returns (automation float32, params). ``params['impact_pos']`` in [0, 1] is where the hit
    lands (bass swap / cut / echo drop-in / filter opening), quantised to a bar.
    """
    nb = 4 * length_bars                     # beats in the window
    u = 1.0 / nb                             # one beat in window units
    bar = lambda k: float(np.clip(4 * k * u, 0.0, 1.0))
    t = np.linspace(0.0, 1.0, P)
    S, C = len(STEMS), len(MIX_CONTROLS)
    a = np.zeros((2, S, C, P))
    a[0, :, G], a[1, :, G] = 1.0, 0.0
    a[:, :, LO:HI + 1] = EQN
    a[:, :, FILT] = 0.5
    p: Dict[str, float] = {}
    L = length_bars
    if template == "bass_swap":
        ks = int(rng.integers(max(1, L // 4), max(2, 3 * L // 4) + 1))
        ts = bar(ks)
        tin = bar(int(rng.integers(1, ks + 1)))
        gb = float(rng.uniform(0.9, 1.0))
        a[1, :, G] = _ramp(t, 0.0, tin, 0.0, gb)
        a[1, :, LO] = _ramp(t, ts - u, ts, 0.0, EQN)
        a[0, :, LO] = _ramp(t, ts - u, ts, EQN, 0.0)
        tout0 = float(rng.uniform(ts, max(ts, 0.85)))
        a[0, :, G] = _ramp(t, tout0, 1.0, 1.0, 0.0)
        if rng.random() < 0.5:
            a[0, :, HI] = _ramp(t, ts, 1.0, EQN, 0.5 * EQN)
        if rng.random() < 0.5:                       # stem-aware swap: bass stems swap gains too
            a[1, BASS, G] = np.where(t < ts, 0.0, a[1, BASS, G])
            a[0, BASS, G] = np.where(t < ts, a[0, BASS, G], 0.0)
            p["stem_swap"] = 1.0
        p.update(ts=ts, tin=tin, tout0=tout0, gb=gb)
        impact = ts
    elif template == "filter_sweep_out":
        f0 = float(rng.uniform(0.0, 0.3))
        f1 = float(rng.uniform(0.6, 0.9))
        fmax = float(rng.uniform(0.85, 1.0))
        ts = bar(int(rng.integers(max(1, L // 2), max(2, 7 * L // 8) + 1)))
        a[0, :, FILT] = _ramp(t, f0, f1, 0.5, fmax)
        a[0, :, G] = _ramp(t, f1, 1.0, 1.0, 0.0)
        b1 = float(rng.uniform(0.25, ts)) if ts > 0.25 else ts
        a[1, :, G] = _ramp(t, 0.0, b1, 0.0, 1.0)
        a[1, :, LO] = _ramp(t, ts - u, ts, 0.0, EQN)
        p.update(f0=f0, f1=f1, fmax=fmax, ts=ts, b1=b1)
        impact = ts
    elif template == "filter_sweep_in":
        fmin = float(rng.uniform(0.0, 0.15))
        ts = bar(int(rng.integers(max(1, L // 2), max(2, 7 * L // 8) + 1)))
        a[1, :, FILT] = _ramp(t, 0.0, ts, fmin, 0.5)
        a[1, :, G] = _ramp(t, 0.0, 0.125, 0.0, 1.0)
        tend = min(1.0, ts + float(rng.choice([4, 8])) * u)
        a[0, :, G] = _ramp(t, ts, tend, 1.0, 0.0)
        a[0, :, LO] = _ramp(t, ts - u, ts, EQN, 0.0)
        p.update(fmin=fmin, ts=ts, tend=tend)
        impact = ts
    elif template == "echo_out":
        te = bar(int(rng.integers(max(1, 3 * L // 8), max(2, 3 * L // 4) + 1)))
        e = float(rng.uniform(0.5, 1.0))
        lead = float(rng.choice([1, 2, 4])) * u
        a[0, :, ECHO] = _ramp(t, te - lead, te - 0.5 * u, 0.0, e)
        a[0, :, G] = _ramp(t, te - 0.5 * u, te, 1.0, 0.0)
        a[1, :, G] = _ramp(t, te - 0.5 * u, te, 0.0, 1.0)
        p.update(te=te, echo=e, lead=lead)
        impact = te
    elif template == "cut":
        tc = bar(int(rng.integers(2, max(3, L - 1))))
        a[0, :, G] = _ramp(t, tc - 0.5 * u, tc, 1.0, 0.0)
        a[1, :, G] = _ramp(t, tc - 0.5 * u, tc, 0.0, 1.0)
        if rng.random() < 0.4:
            a[0, :, FILT] = _ramp(t, max(0.0, tc - 8 * u), tc, 0.5, float(rng.uniform(0.65, 0.8)))
            p["hpf_build"] = 1.0
        p.update(tc=tc)
        impact = tc
    elif template == "long_blend":
        c0 = float(rng.uniform(0.0, 0.25))
        c1 = float(rng.uniform(0.75, 1.0))
        x = np.clip((t - c0) / (c1 - c0), 0, 1)
        a[0, :, G] = np.cos(0.5 * math.pi * x)
        a[1, :, G] = np.sin(0.5 * math.pi * x)
        ts = bar(int(rng.integers(max(1, 3 * L // 8), max(2, 5 * L // 8) + 1)))
        a[1, :, LO] = _ramp(t, ts - 4 * u, ts, 0.0, EQN)
        a[0, :, LO] = _ramp(t, ts - 4 * u, ts, EQN, 0.0)
        a[0, :, HI] = _ramp(t, c0, c1, EQN, 0.6 * EQN)
        a[1, :, HI] = _ramp(t, c0, c1, 0.6 * EQN, EQN)
        p.update(c0=c0, c1=c1, ts=ts)
        impact = ts
    else:
        raise ValueError(template)
    # smooth jitter on gains and EQ (not on filter/echo, whose 'off' values must stay exact)
    k = np.ones(7) / 7.0
    for d in range(2):
        for c in (G, LO, MID, HI):
            nz = np.convolve(rng.normal(0.0, 0.01, P + 6), k, mode="valid")[:P]
            active = a[d, :, c] > 1e-6
            a[d, :, c] = np.where(active, a[d, :, c] + nz[None], a[d, :, c])
    p["impact_pos"] = float(impact)
    return np.clip(a, 0.0, 1.0).astype(np.float32), p


def impact_curve(impact_pos: float, P: int = P_DEFAULT) -> np.ndarray:
    """(P,) {0,1} target for ``coupler_loss['impact']``: 1 at the point nearest the hit."""
    y = np.zeros(P, np.float32)
    y[int(round(impact_pos * (P - 1)))] = 1.0
    return y


def choose_window(an: Dict[str, np.ndarray], role: str, n_beats: int, rng: np.random.Generator,
                  drop_at_beat: Optional[int] = None) -> Optional[int]:
    """Pick the start beat of an ``n_beats`` window on a phrase/cue boundary.

    role 'out' (deck A): mix-out cues in the second half; role 'in' (deck B): mix-in cues in the
    first half. With ``drop_at_beat`` (deck B of a cut), start so a drop lands that many beats in.
    Returns a beat index whose window [b, b + n_beats] lies inside the beat grid, or None.
    """
    beats = an["beats"]
    nb = len(beats)
    if nb < n_beats + 8:
        return None
    if drop_at_beat is not None and len(an["drop_beats"]):
        cands = [int(d) - drop_at_beat for d in an["drop_beats"] if 0 <= int(d) - drop_at_beat and int(d) - drop_at_beat + n_beats < nb]
        if cands:
            return int(rng.choice(cands))
    cb = np.asarray(an["cue_beats"], int)
    kind = np.asarray(an["cue_kind"], int)
    score = np.asarray(an["cue_score"], float)
    ok = (cb >= 0) & (cb + n_beats < nb)
    if role == "out":
        ok &= (kind != 0) & (cb >= nb * 0.4)
    else:
        ok &= (kind != 1) & (cb <= nb * 0.6)
    if not ok.any():  # fall back to any phrase boundary that fits
        pb = np.asarray(an["phrase_beats"], int)
        pb = pb[(pb >= 0) & (pb + n_beats < nb)]
        if not len(pb):
            return None
        pb = pb[pb >= nb * 0.4] if role == "out" and (pb >= nb * 0.4).any() else pb
        return int(rng.choice(pb))
    w = np.maximum(score[ok], 0.05)
    return int(rng.choice(cb[ok], p=w / w.sum()))


def compatible(bpm_a: float, bpm_b: float, key_a: int, key_b: int, max_tempo: float = 0.06,
               max_camelot: int = 2) -> bool:
    """Tempo within +-6 % (B is stretched to A) and Camelot distance <= 2."""
    return abs(bpm_a / bpm_b - 1.0) <= max_tempo and camelot_distance(key_a, key_b) <= max_camelot


def stretch(x: np.ndarray, rate: float) -> np.ndarray:
    """Key-preserving time stretch (phase vocoder, ``dsp.stretch_const``; GPU if available). rate > 1 = faster."""
    from omnimix.data.dsp import stretch_const
    return stretch_const(x, rate, "cuda" if torch.cuda.is_available() else "cpu")


def load_decks(row: Dict, sr: int = SR) -> Tuple[np.ndarray, np.ndarray]:
    """Deck A and time-stretched deck B excerpts, both exactly n_samples long (mono float32)."""
    n = int(row["n_samples"])
    a = fit_length(load_audio(row["a_path"], sr, True, float(row["a_t0_s"]), n / sr + 0.05), n)
    rate = float(row["rate_b"])
    b_src = load_audio(row["b_path"], sr, True, float(row["b_t0_s"]), n / sr * rate + 0.5)
    b = fit_length(stretch(b_src, rate), n)
    return a, b


@torch.no_grad()
def render_transition(row: Dict, automation: np.ndarray, separator, mixer, device: str = "cuda",
                      drop_vocals: bool = False, decks: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                      return_stems: bool = False):
    """Render one logged transition (mono float32, n_samples) before ``out_gain``.

    ``separator`` maps (T,) -> (4, T) stems (or None: whole mix as the 'other' stem).
    ``drop_vocals`` zeroes the vocals stem of both decks (instrumental R3 targets).
    """
    a, b = decks if decks is not None else load_decks(row)
    if separator is not None:
        sa, sb = separator(a), separator(b)
    else:
        sa = np.zeros((len(STEMS), len(a)), np.float32)
        sb = np.zeros_like(sa)
        sa[STEMS.index("other")], sb[STEMS.index("other")] = a, b
    if drop_vocals:
        sa[STEMS.index("vocals")] = 0.0
        sb[STEMS.index("vocals")] = 0.0
    ta = torch.from_numpy(np.ascontiguousarray(sa))[None].to(device)
    tb = torch.from_numpy(np.ascontiguousarray(sb))[None].to(device)
    au = torch.from_numpy(automation)[None].to(device)
    y = mixer(ta, tb, au, beat_sec=float(row["beat_sec"]))[0].float().cpu().numpy()
    return (y, sa, sb) if return_stems else y


def technique_index(template: str) -> int:
    return MIX_TECHNIQUES.index(TEMPLATE_TECHNIQUE[template])


def length_index(length_bars: int) -> int:
    return MIX_LENGTHS_BARS.index(int(length_bars))


__all__ = ["TEMPLATES", "TEMPLATE_TECHNIQUE", "make_automation", "impact_curve", "choose_window",
           "compatible", "stretch", "load_decks", "render_transition", "technique_index", "length_index",
           "EQN", "SR", "P_DEFAULT"]
