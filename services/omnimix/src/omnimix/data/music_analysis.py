"""Music analysis for T04 (contract: ``docs/T04_DATA_FORMATS.md`` section 1).

One npz per item in ``data/analysis/<set>/<item_id>.npz`` plus ``index.parquet``.
The work is split into

* :func:`cpu_features` (runs in a worker process): ffmpeg decode via
  :func:`omnimix.data.audio_io.load_audio`, frame-level STFT features at 22050 Hz
  (n_fft 2048, hop 512, Hann, centred with zero padding), librosa onset strength,
  CQT chroma + Krumhansl-Kessler key (:func:`omnimix.data.music_utils.ks_key`),
  pyloudnorm integrated loudness on stereo 44.1 kHz, the Beat This! log-mel
  spectrogram (CPU) and the 24 kHz mono waveform for MERT.
* :class:`BeatTracker` / :class:`MertEncoder` (GPU, main process): Beat This!
  ``final0`` (local checkpoint, fp16 autocast, minimal post-processing, no DBN) and
  MERT-v2-FullSong (fp16 weights, SDPA attention, last hidden state).
* :func:`assemble` (pure numpy): per-beat pooling and the rule-based structure.

Rules (all thresholds in dB unless noted)
-----------------------------------------
Per-beat features: beat i covers ``[beats[i], beats[i+1])`` (last beat: ``+ ibi``);
frame-level features (frame t centred at ``t*512/22050`` s) are averaged over the
frames whose centre falls in that interval (nearest frame if none).
``rms_db = 10 log10(mean power)``; band powers use the Parseval-normalised one-sided
power spectrum split at 200 Hz and 2500 Hz, so the three bands sum to the RMS power.
The centroid is power-weighted over the beat. ``energy`` = [clip((rms_db+60)/60, 0, 1.5),
clip(onset/p95(onset), 0, 1.5), clip(log2(centroid_hz/500)/5, 0, 1.5)].
Floor for all dB values: -100 dB.

Bars: the Beat This! downbeats are stored unchanged as ``downbeats_raw``; they are snapped
to the nearest beat (<= 70 ms) and regularised to a 4/4 grid (:func:`regularise_downbeats`:
phase = beat index mod 4 by majority vote of the raw downbeats in 16-bar windows, hop 8 bars,
switched only when a new phase wins two consecutive windows); ``downbeats`` = the grid
beats. Bar b spans the beats from its grid downbeat to the next one; all bar/phrase/section/
cue/drop fields use the grid. ``frac_4beat_bars`` is measured on the grid,
``frac_4beat_bars_raw`` on the snapped raw downbeats, ``downbeat_phase_agreement`` = share of
raw downbeats landing on a grid downbeat.
``beat_in_bar`` = min(position since the downbeat, 3) so that 0 marks downbeats only
(pickup beats count backwards mod 4). Bar-level energies are the dB of the mean
per-beat power (overall RMS and the low band).

Phrase phase p in 0..7: maximises the mean |Delta E| at bars b = p (mod 8), where
``E = (rms_bar_db + low_bar_db)/2`` and ``Delta E_b = mean(E[b:b+2]) - mean(E[b-2:b])``
(ties -> smallest p; p = 0 if fewer than 16 bars). Phrase boundaries: bars p, p+8, ...;
``phrase_level`` 32/16/8 if (b-p) is a multiple of 32/16/8; ``phrase_delta_db`` =
mean rms_bar_db over the 4 bars after minus the 4 bars before (0 at bar 0).

Drops: boundary b (4 <= b <= n_bars-4) where mean(low[b:b+4]) - mean(low[b-4:b]) >= 6 dB
and min(low[b:b+4]) >= 60th percentile of the bar low-band energies.

Sections per beat (``core.SECTIONS``), assigned in this order (later overrides):
1. ``intro``: leading bars before the first bar with rms_bar >= track median, limited
   to bars starting in the first 25 % of the track (pickup beats follow bar 0);
   ``outro``: trailing bars after the last such bar, limited to the last 25 %.
2. ``break``: bars (not intro/outro) with low band < 30th percentile.
3. ``build``: the 8 bars before a drop (overrides intro/break, not outro).
4. ``drop``: from a drop until the next phrase boundary whose low band falls >= 4 dB
   (same 4-bar comparison), at most 32 bars, at most up to the next drop.
5. everything else ``unknown``. (``verse``/``chorus`` are never emitted by these rules.)

Cue candidates: all phrase boundaries; kind 0 (mix-in) if the boundary time is in the
first 40 % of the track, 1 (mix-out) in the last 40 %, 2 elsewhere;
``score = level/32 + |phrase_delta_db|/12``. Bar 0 (first downbeat) is always a mix-in cue
(score 1 if not a boundary); the last boundary with >= 32 bars after it is always a
mix-out cue (kind 1, or 2 if it was already a mix-in cue).

Key: ``key_method = 'ks_cqt'``: librosa ``chroma_cqt`` (22050 Hz, hop 512), mean over the
track weighted by frame RMS, then ``ks_key``. The index column ``key_confident`` is
``key_conf >= KEY_CONF_MIN (0.6) and key_margin >= KEY_MARGIN_MIN (0.02)``.

MERT: 24 kHz mono, chunks of <= 300 s (7500 frames) with 20 s overlap (the frames of
each overlap are split at its midpoint), so frame k always covers [k/25, (k+1)/25) s.
``mert_layer = 24`` = output of the last (24th) Conformer block = ``last_hidden_state``.
If the fp16 output contains NaN/Inf, the item is recomputed in fp32 with 60-s chunks.
LUFS is clamped to >= -70 LUFS (BS.1770 absolute gate; pyloudnorm returns -inf on silence).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from omnimix.core import SECTIONS
from omnimix.data.audio_io import load_audio
from omnimix.data.music_utils import KEY_UNKNOWN, ks_key

VERSION = 1
FEAT_SR = 22050          # Hz, frame features + Beat This! input
HOP = 512                # samples at FEAT_SR
N_FFT = 2048
LUFS_SR = 44100
MERT_SR = 24000
MERT_FPS = 25
MERT_HOP = MERT_SR // MERT_FPS       # 960 samples
MERT_CHUNK_FRAMES = 7500             # 300 s
MERT_OVERLAP_FRAMES = 500            # 20 s
MERT_LAYER = 24
MIN_AUDIO_S = 30.0
MIN_BEATS = 16
KEY_CONF_MIN = 0.6
KEY_MARGIN_MIN = 0.02
DB_FLOOR = -100.0
BAND_EDGES_HZ = (200.0, 2500.0)
SEC = {name: i for i, name in enumerate(SECTIONS)}


class SkipItem(Exception):
    """Raised for items that cannot be analysed (e.g. < 30 s of decodable audio)."""


def _db(p: np.ndarray) -> np.ndarray:
    """Power -> dB with a -100 dB floor."""
    return np.maximum(10.0 * np.log10(np.maximum(p, 1e-10)), DB_FLOOR)


# --------------------------------------------------------------------------- CPU stage
def frame_features(y: np.ndarray, sr: int = FEAT_SR, n_fft: int = N_FFT, hop: int = HOP,
                   block: int = 4096) -> Dict[str, np.ndarray]:
    """Blockwise (memory-bounded) STFT features of a mono signal.

    Returns per-frame (T = 1 + len(y)//hop) float32 arrays: ``pow`` (mean-square power),
    ``band_pow`` (T, 3), ``cen_num`` (sum f*P, Hz*power), ``cen_den`` (sum P),
    ``mel_db`` (128, T) log-power mel spectrogram (ref = max) for onset strength.
    """
    import librosa

    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)  # periodic Hann (= scipy 'hann')
    norm = 2.0 / (n_fft * float((win ** 2).sum()))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    b0 = freqs < BAND_EDGES_HZ[0]
    b1 = (freqs >= BAND_EDGES_HZ[0]) & (freqs < BAND_EDGES_HZ[1])
    b2 = freqs >= BAND_EDGES_HZ[1]
    mel_fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=128).astype(np.float32)
    yp = np.pad(y.astype(np.float32), (n_fft // 2, n_fft // 2))
    n_frames = 1 + len(y) // hop
    out_pow = np.empty(n_frames, np.float32)
    out_band = np.empty((n_frames, 3), np.float32)
    out_num = np.empty(n_frames, np.float32)
    out_den = np.empty(n_frames, np.float32)
    mel = np.empty((128, n_frames), np.float32)
    fr = freqs.astype(np.float32)
    for s in range(0, n_frames, block):
        e = min(n_frames, s + block)
        seg = yp[s * hop: (e - 1) * hop + n_fft]
        if len(seg) < (e - s - 1) * hop + n_fft:
            seg = np.pad(seg, (0, (e - s - 1) * hop + n_fft - len(seg)))
        frames = np.lib.stride_tricks.sliding_window_view(seg, n_fft)[::hop][: e - s]
        P = np.abs(np.fft.rfft(frames * win, axis=1)).astype(np.float32) ** 2  # (F, bins)
        out_band[s:e, 0] = P[:, b0].sum(1) * norm
        out_band[s:e, 1] = P[:, b1].sum(1) * norm
        out_band[s:e, 2] = P[:, b2].sum(1) * norm
        out_pow[s:e] = out_band[s:e].sum(1)
        out_num[s:e] = P @ fr
        out_den[s:e] = P.sum(1)
        mel[:, s:e] = mel_fb @ P.T
    mel_db = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    return {"pow": out_pow, "band_pow": out_band, "cen_num": out_num, "cen_den": out_den,
            "mel_db": mel_db}


def cpu_features(path: str, need_mert_audio: bool = True) -> Dict[str, Any]:
    """Worker stage: decode + frame features + key + LUFS + Beat This! spectrogram.

    Raises :class:`SkipItem` if fewer than ``MIN_AUDIO_S`` seconds decode.
    """
    import librosa
    import pyloudnorm
    import torch
    from beat_this.preprocessing import LogMelSpect

    y = load_audio(path, sr=FEAT_SR, mono=True)
    dur = len(y) / FEAT_SR
    if dur < MIN_AUDIO_S:
        raise SkipItem(f"decoded {dur:.1f} s < {MIN_AUDIO_S} s")
    if not np.isfinite(y).all():
        y = np.nan_to_num(y)
    ff = frame_features(y)
    onset = librosa.onset.onset_strength(S=ff.pop("mel_db"), sr=FEAT_SR, hop_length=HOP)
    n = len(ff["pow"])
    onset = np.pad(onset, (0, max(0, n - len(onset))))[:n].astype(np.float32)
    # key
    chroma = librosa.feature.chroma_cqt(y=y, sr=FEAT_SR, hop_length=HOP)
    m = min(chroma.shape[1], n)
    w = np.sqrt(ff["pow"][:m]).astype(np.float64)
    cm = (chroma[:, :m] * w).sum(1) / max(w.sum(), 1e-12) if w.sum() > 1e-9 else chroma.mean(1)
    key_idx, key_conf, key_margin = ks_key(cm)
    # loudness
    st = load_audio(path, sr=LUFS_SR, mono=False)
    try:
        lufs = float(pyloudnorm.Meter(LUFS_SR).integrated_loudness(st.T.astype(np.float64)))
    except Exception:  # too short / degenerate
        lufs = float("-inf")
    if not np.isfinite(lufs):
        lufs = -70.0
    lufs = max(lufs, -70.0)
    del st
    # Beat This! spectrogram on CPU (same LogMelSpect as beat_this.inference.Audio2Frames)
    with torch.inference_mode():
        spect = LogMelSpect(device="cpu")(torch.from_numpy(y)).numpy().astype(np.float32)
    out = {"duration_s": float(dur), "lufs": lufs, "key": (int(key_idx), float(key_conf), float(key_margin)),
           "onset": onset, "spect": spect, **ff}
    if need_mert_audio:
        y24 = load_audio(path, sr=MERT_SR, mono=True)
        out["y24"] = np.nan_to_num(y24)
    return out


# --------------------------------------------------------------------------- GPU stage
class BeatTracker:
    """Beat This! final0 from a local checkpoint (beat_this/inference.py:Spect2Frames)."""

    def __init__(self, checkpoint_path: str, device: str = "cuda", float16: bool = True):
        from beat_this.inference import Spect2Frames
        from beat_this.model.postprocessor import Postprocessor

        self.s2f = Spect2Frames(checkpoint_path=checkpoint_path, device=device, float16=float16)
        self.post = Postprocessor(type="minimal")
        self.device = device

    def __call__(self, spect: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(T, 128) log-mel at 50 fps -> (beats, downbeats) in seconds (float64)."""
        import torch

        x = torch.from_numpy(spect).to(self.device)
        b, d = self.s2f(x)
        if not (torch.isfinite(b).all() and torch.isfinite(d).all()):
            self.s2f.float16 = False
            try:
                b, d = self.s2f(x)
            finally:
                self.s2f.float16 = True
        beats, downbeats = self.post(b, d)
        return np.asarray(beats, np.float64), np.asarray(downbeats, np.float64)


class MertEncoder:
    """MERT-v2-FullSong (modeling_mert2.MERT2Model), fp16 weights, SDPA attention."""

    def __init__(self, model_dir: str, device: str = "cuda"):
        import torch
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float16,
                                               attn_implementation="sdpa").to(device).eval()
        self.device = device
        self.n_fp32_fallbacks = 0

    def _run(self, y: np.ndarray, chunk: int, overlap: int) -> np.ndarray:
        import torch

        T = len(y) // MERT_HOP
        out = np.zeros((T, self.model.config.hidden_size), np.float16)
        if T == 0:
            return out
        if T <= chunk:
            starts = [0]
        else:
            starts = list(range(0, T - chunk, chunk - overlap)) + [T - chunk]
        dtype = next(self.model.parameters()).dtype
        for j, s in enumerate(starts):
            L = min(chunk, T - s)
            seg = torch.from_numpy(y[s * MERT_HOP:(s + L) * MERT_HOP]).to(self.device, torch.float32)[None]
            with torch.inference_mode():
                h = self.model(seg.to(dtype) if dtype == torch.float32 else seg).last_hidden_state[0]
            h = h[:L].float()
            if not torch.isfinite(h).all():
                raise FloatingPointError("non-finite MERT output")
            a = 0 if j == 0 else (s + starts[j - 1] + chunk) // 2
            b = T if j == len(starts) - 1 else (starts[j + 1] + s + chunk) // 2
            out[a:b] = h[a - s:b - s].clamp(-65000, 65000).half().cpu().numpy()
        return out

    def __call__(self, y24: np.ndarray) -> np.ndarray:
        """24 kHz mono float32 -> (T25, 1024) float16 frames (T25 = len//960)."""
        import torch

        try:
            return self._run(y24, MERT_CHUNK_FRAMES, MERT_OVERLAP_FRAMES)
        except FloatingPointError:
            self.n_fp32_fallbacks += 1
            self.model.float()
            try:
                return self._run(y24, 1500, 250)
            finally:
                self.model.half()
                torch.cuda.empty_cache()


# --------------------------------------------------------------------------- assembly
def _intervals(beats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    nb = len(beats)
    if nb == 0:
        return np.zeros(0, np.float32), np.zeros(0)
    if nb == 1:
        ibi = np.array([0.5], np.float32)
    else:
        d = np.diff(beats)
        ibi = np.concatenate([d, d[-1:]]).astype(np.float32)
    return ibi, beats + ibi


def _pool_frames(times: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Frame index ranges [a, b) whose times fall in [start, end); empty -> nearest frame."""
    a = np.searchsorted(times, starts, side="left")
    b = np.searchsorted(times, ends, side="left")
    empty = b <= a
    near = np.clip(np.searchsorted(times, starts), 0, len(times) - 1)
    a = np.where(empty, near, a)
    b = np.where(empty, near + 1, b)
    a = np.clip(a, 0, len(times) - 1)
    b = np.clip(b, a + 1, len(times))
    return a, b


def _seg_mean(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cs = np.concatenate([np.zeros((1,) + x.shape[1:], np.float64), np.cumsum(x, axis=0, dtype=np.float64)])
    n = (b - a).reshape((-1,) + (1,) * (x.ndim - 1))
    return (cs[b] - cs[a]) / n


def map_downbeats(beats: np.ndarray, downbeats: np.ndarray, tol: float = 0.07) -> np.ndarray:
    """Beat indices (unique, sorted) of the downbeats lying within ``tol`` s of a beat."""
    if len(beats) == 0 or len(downbeats) == 0:
        return np.zeros(0, np.int64)
    j = np.clip(np.searchsorted(beats, downbeats), 1, max(len(beats) - 1, 1))
    j0 = np.clip(j - 1, 0, len(beats) - 1)
    j1 = np.clip(j, 0, len(beats) - 1)
    near = np.where(np.abs(beats[j0] - downbeats) <= np.abs(beats[j1] - downbeats), j0, j1)
    ok = np.abs(beats[near] - downbeats) <= tol
    return np.unique(near[ok].astype(np.int64))


def frac_4beat(db: np.ndarray) -> float:
    """Share of bars between consecutive downbeat beat indices that have exactly 4 beats."""
    return float(np.mean(np.diff(db) == 4)) if len(db) >= 2 else 0.0


def regularise_downbeats(nb: int, raw_idx: np.ndarray, win_bars: int = 16, hop_bars: int = 8
                         ) -> np.ndarray:
    """4/4 grid of downbeat beat indices from the raw (model) downbeat beat indices.

    The phase (beat index mod 4) is the majority vote of the raw downbeats in sliding
    windows of ``win_bars`` bars (hop ``hop_bars``; ties -> smallest phase; windows
    without raw downbeats abstain). The initial phase is the first window's winner; the
    phase switches only when a new phase wins two consecutive windows, at the first raw
    downbeat with the new phase inside the first of those windows. Downbeats are then
    every 4 beats from each switch point (so bars only deviate from 4 beats at switches).
    """
    if nb == 0:
        return np.zeros(0, np.int64)
    W, H = 4 * win_bars, 4 * hop_bars
    starts = list(range(0, max(nb - W, 0) + 1, H))
    if starts[-1] + W < nb:
        starts.append(nb - W)
    winners: List[Optional[int]] = []
    for s in starts:
        v = raw_idx[(raw_idx >= s) & (raw_idx < s + W)]
        winners.append(int(np.argmax(np.bincount(v % 4, minlength=4))) if len(v) else None)
    cur = next((w for w in winners if w is not None), 0)
    switches = [(0, cur)]
    for k, w in enumerate(winners):
        if w is None or w == cur or k + 1 >= len(winners) or winners[k + 1] != w:
            continue
        s = starts[k]
        cand = raw_idx[(raw_idx >= s) & (raw_idx < s + W) & (raw_idx % 4 == w)]
        sp = int(cand[0]) if len(cand) else s + (w - s) % 4
        if sp <= switches[-1][0]:
            sp = switches[-1][0] + 1 + (w - switches[-1][0] - 1) % 4
        switches.append((sp, w))
        cur = w
    grid: List[int] = []
    for j, (sp, ph) in enumerate(switches):
        end = switches[j + 1][0] if j + 1 < len(switches) else nb
        grid.extend(range(sp + (ph - sp) % 4, end, 4))
    return np.unique(np.asarray(grid, np.int64))


def bar_grid(beats: np.ndarray, downbeats_raw: np.ndarray, tol: float = 0.07
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Regularised downbeat beat indices, beat_in_bar (int8), bar_idx (int32) and stats
    ``frac_4beat_bars`` (regularised), ``frac_4beat_bars_raw``, ``downbeat_phase_agreement``
    (share of raw downbeats that land on a regularised downbeat; unmapped ones count as misses)."""
    nb = len(beats)
    stats = {"frac_4beat_bars": 0.0, "frac_4beat_bars_raw": 0.0, "downbeat_phase_agreement": 0.0}
    if nb == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int8), np.zeros(0, np.int32), stats
    raw = map_downbeats(beats, downbeats_raw, tol)
    db = regularise_downbeats(nb, raw)
    if len(db) == 0:
        db = np.arange(0, nb, 4, dtype=np.int64)
    stats["frac_4beat_bars_raw"] = frac_4beat(raw)
    stats["frac_4beat_bars"] = frac_4beat(db)
    stats["downbeat_phase_agreement"] = float(np.isin(raw, db).sum() / len(downbeats_raw)) \
        if len(downbeats_raw) else 0.0
    idx = np.arange(nb)
    j = np.searchsorted(db, idx, side="right") - 1  # last downbeat <= i
    bib = np.empty(nb, np.int64)
    bar = np.empty(nb, np.int64)
    after = j >= 0
    bib[after] = np.minimum(idx[after] - db[j[after]], 3)
    bar[after] = j[after]
    d = db[0] - idx[~after]
    bib[~after] = (-d) % 4
    bar[~after] = -((d + 3) // 4)
    return db, bib.astype(np.int8), bar.astype(np.int32), stats


def _mean_range(x: np.ndarray, a: int, b: int) -> float:
    a, b = max(a, 0), min(b, len(x))
    return float(x[a:b].mean()) if b > a else float("nan")


def structure(beats: np.ndarray, db: np.ndarray, bar_idx: np.ndarray, beat_pow: np.ndarray,
              beat_low: np.ndarray, duration_s: float) -> Dict[str, Any]:
    """Phrases, drops, sections and cues from per-beat powers (see module docstring)."""
    nb = len(beats)
    nbar = len(db)
    section = np.full(nb, SEC["unknown"], np.int8)
    empty = {"phrase_phase": 0, "phrase_beats": np.zeros(0, np.int32), "phrase_level": np.zeros(0, np.int8),
             "phrase_delta_db": np.zeros(0, np.float32), "cue_beats": np.zeros(0, np.int32),
             "cue_kind": np.zeros(0, np.int8), "cue_score": np.zeros(0, np.float32),
             "drop_beats": np.zeros(0, np.int32), "section": section}
    if nb < MIN_BEATS or nbar < 2:
        return empty
    ends = np.concatenate([db[1:], [nb]])
    rms_bar = _db(np.array([beat_pow[a:b].mean() for a, b in zip(db, ends)]))
    low_bar = _db(np.array([beat_low[a:b].mean() for a, b in zip(db, ends)]))
    E = 0.5 * (rms_bar + low_bar)
    # phrase phase
    phase = 0
    if nbar >= 16:
        scores = np.zeros(8)
        for p in range(8):
            vals = [abs(_mean_range(E, b, b + 2) - _mean_range(E, b - 2, b))
                    for b in range(p, nbar - 1, 8) if b >= 2]
            scores[p] = np.mean(vals) if vals else 0.0
        phase = int(np.argmax(scores))
    bounds = np.arange(phase, nbar, 8)
    level = np.where((bounds - phase) % 32 == 0, 32, np.where((bounds - phase) % 16 == 0, 16, 8)).astype(np.int8)

    def delta(x: np.ndarray, b: int) -> float:
        if b <= 0:
            return 0.0
        v = _mean_range(x, b, b + 4) - _mean_range(x, b - 4, b)
        return 0.0 if not np.isfinite(v) else v

    pdelta = np.array([delta(rms_bar, b) for b in bounds], np.float32)
    # drops
    p60, p30 = np.percentile(low_bar, 60), np.percentile(low_bar, 30)
    drops = [int(b) for b in bounds if 4 <= b <= nbar - 4 and delta(low_bar, b) >= 6.0
             and low_bar[b:b + 4].min() >= p60]
    # sections per bar
    bar_sec = np.full(nbar, SEC["unknown"], np.int64)
    bar_t = beats[db]
    loud = np.where(rms_bar >= np.median(rms_bar))[0]
    is_io = np.zeros(nbar, bool)
    if len(loud):
        for b in range(0, loud[0]):
            if bar_t[b] < 0.25 * duration_s:
                bar_sec[b] = SEC["intro"]
                is_io[b] = True
        for b in range(loud[-1] + 1, nbar):
            if bar_t[b] >= 0.75 * duration_s:
                bar_sec[b] = SEC["outro"]
                is_io[b] = True
    brk = (low_bar < p30) & ~is_io
    bar_sec[brk] = SEC["break"]
    for d in drops:
        for b in range(max(0, d - 8), d):
            if bar_sec[b] != SEC["outro"]:
                bar_sec[b] = SEC["build"]
    for k, d in enumerate(drops):
        nxt = drops[k + 1] if k + 1 < len(drops) else nbar
        end = min(d + 32, nxt, nbar)
        for b in bounds:
            if d < b < end and delta(low_bar, int(b)) <= -4.0:
                end = int(b)
                break
        bar_sec[d:end] = SEC["drop"]
    # map bars -> beats (pickup beats follow bar 0 only if it is intro)
    pos = bar_idx >= 0
    section[pos] = bar_sec[np.clip(bar_idx[pos], 0, nbar - 1)]
    if bar_sec[0] == SEC["intro"]:
        section[~pos] = SEC["intro"]
    # cues
    cues: Dict[int, List[float]] = {}
    for b, lv, dl in zip(bounds, level, pdelta):
        frac = bar_t[b] / max(duration_s, 1e-6)
        kind = 0 if frac < 0.4 else (1 if frac > 0.6 else 2)
        cues[int(b)] = [kind, float(lv) / 32.0 + abs(float(dl)) / 12.0]
    if 0 not in cues:
        cues[0] = [0, 1.0]
    else:
        cues[0][0] = 0 if cues[0][0] == 0 else 2
    out_b = [int(b) for b in bounds if nbar - b >= 32]
    if out_b:
        b = out_b[-1]
        cues[b][0] = 1 if cues[b][0] == 1 else 2
    cb = sorted(cues)
    return {"phrase_phase": phase,
            "phrase_beats": db[bounds].astype(np.int32), "phrase_level": level,
            "phrase_delta_db": pdelta,
            "cue_beats": db[np.asarray(cb, np.int64)].astype(np.int32),
            "cue_kind": np.asarray([cues[b][0] for b in cb], np.int8),
            "cue_score": np.asarray([cues[b][1] for b in cb], np.float32),
            "drop_beats": db[np.asarray(drops, np.int64)].astype(np.int32) if drops else np.zeros(0, np.int32),
            "section": section}


def grid_and_structure(beats: np.ndarray, downbeats_raw: np.ndarray, beat_pow: np.ndarray,
                       beat_low: np.ndarray, duration_s: float) -> Dict[str, Any]:
    """npz keys that depend on the downbeats: regularised grid, bar/phrase fields, sections,
    cues, drops and the downbeat statistics. ``downbeats_raw`` = Beat This! output (s)."""
    beats = np.asarray(beats, np.float64)
    downbeats_raw = np.asarray(downbeats_raw, np.float64)
    db, bib, bar_idx, stats = bar_grid(beats, downbeats_raw)
    st = structure(beats, db, bar_idx, beat_pow, beat_low, duration_s)
    phase = int(st["phrase_phase"])
    return {
        "downbeats": beats[db] if len(beats) else np.zeros(0, np.float64), "downbeats_raw": downbeats_raw,
        "beat_in_bar": bib, "bar_idx": bar_idx,
        "bar_in_phrase": ((bar_idx.astype(np.int64) - phase) % 8).astype(np.int8),
        "phrase_phase": np.int64(phase), "section": st["section"],
        "phrase_beats": st["phrase_beats"], "phrase_level": st["phrase_level"],
        "phrase_delta_db": st["phrase_delta_db"],
        "cue_beats": st["cue_beats"], "cue_kind": st["cue_kind"], "cue_score": st["cue_score"],
        "drop_beats": st["drop_beats"],
        "frac_4beat_bars": np.float64(stats["frac_4beat_bars"]),
        "frac_4beat_bars_raw": np.float64(stats["frac_4beat_bars_raw"]),
        "downbeat_phase_agreement": np.float64(stats["downbeat_phase_agreement"]),
    }


def restructure(d: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute the downbeat-dependent keys of a loaded npz dict from its stored beats,
    raw downbeats (``downbeats_raw``, or ``downbeats`` for files written before it existed)
    and per-beat rms/low-band dB. Per-beat features and MERT are kept unchanged."""
    d = dict(d)
    raw = d["downbeats_raw"] if "downbeats_raw" in d else d["downbeats"]
    p = np.power(10.0, d["rms_db"].astype(np.float64) / 10.0)
    low = np.power(10.0, d["bands_db"][:, 0].astype(np.float64) / 10.0) if len(d["bands_db"]) else np.zeros(0)
    d.update(grid_and_structure(d["beats"], raw, p, low, float(d["duration_s"])))
    return d


def assemble(src_path: str, cpu: Dict[str, Any], beats: np.ndarray, downbeats: np.ndarray,
             mert_frames: Optional[np.ndarray], keep_frames: bool) -> Dict[str, Any]:
    """Build the npz dict of the contract from CPU features, beats and MERT frames."""
    beats = np.asarray(beats, np.float64)
    downbeats = np.asarray(downbeats, np.float64)
    nb = len(beats)
    ibi, ends = _intervals(beats)
    n = len(cpu["pow"])
    ftimes = np.arange(n) * HOP / FEAT_SR
    if nb:
        a, b = _pool_frames(ftimes, beats, ends)
        p = _seg_mean(cpu["pow"], a, b)
        bp = _seg_mean(cpu["band_pow"], a, b)
        on = _seg_mean(cpu["onset"], a, b)
        cnum = _seg_mean(cpu["cen_num"], a, b)
        cden = _seg_mean(cpu["cen_den"], a, b)
        cen = cnum / np.maximum(cden, 1e-20)
    else:
        p = np.zeros(0); bp = np.zeros((0, 3)); on = np.zeros(0); cen = np.zeros(0)
    rms_db = _db(p).astype(np.float32)
    bands_db = _db(bp).astype(np.float32)
    p95 = float(np.percentile(on, 95)) if nb else 1.0
    energy = np.stack([np.clip((rms_db + 60.0) / 60.0, 0, 1.5),
                       np.clip(on / max(p95, 1e-6), 0, 1.5),
                       np.clip(np.log2(np.maximum(cen, 1e-3) / 500.0) / 5.0, 0, 1.5)], axis=1).astype(np.float32) \
        if nb else np.zeros((0, 3), np.float32)
    key_idx, key_conf, key_margin = cpu["key"]
    out: Dict[str, Any] = {
        "version": np.int64(VERSION), "src_path": np.array(src_path), "duration_s": np.float64(cpu["duration_s"]),
        "beats": beats,
        "bpm": np.float64(60.0 / np.median(np.diff(beats))) if nb >= 2 else np.float64(0.0),
        "ibi": ibi.astype(np.float32),
        "key_idx": np.int64(key_idx), "key_conf": np.float64(key_conf), "key_margin": np.float64(key_margin),
        "key_method": np.array("ks_cqt"), "lufs": np.float64(cpu["lufs"]),
        "energy": energy, "rms_db": rms_db, "bands_db": bands_db, "onset": on.astype(np.float32),
    }
    out.update(grid_and_structure(beats, downbeats, p, bp[:, 0] if nb else np.zeros(0), cpu["duration_s"]))
    if mert_frames is not None:
        T = len(mert_frames)
        if nb and T:
            ft = (np.arange(T) + 0.5) / MERT_FPS
            a, b = _pool_frames(ft, beats, ends)
            out["mert"] = _seg_mean(mert_frames.astype(np.float32), a, b).astype(np.float16)
        else:
            out["mert"] = np.zeros((nb, mert_frames.shape[1] if mert_frames.ndim == 2 else 1024), np.float16)
        out["mert_layer"] = np.int64(MERT_LAYER)
        if keep_frames:
            out["mert_frames"] = mert_frames.astype(np.float16)
    return out


def write_npz(path: Path, d: Dict[str, Any]) -> None:
    """Atomic npz write (tmp file + rename), uncompressed."""
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        np.savez(f, **d)
    os.replace(tmp, path)
    now = time.time()
    os.utime(path, (now, now))  # client clock (the NFS server clock is skewed)


def check_npz(d: Dict[str, Any]) -> List[str]:
    """Return a list of contract violations (shape/dtype/finite) for a loaded npz dict."""
    errs = []
    nb = len(d["beats"])
    want = {"beat_in_bar": (np.int8, (nb,)), "bar_idx": (np.int32, (nb,)), "bar_in_phrase": (np.int8, (nb,)),
            "ibi": (np.float32, (nb,)), "energy": (np.float32, (nb, 3)), "rms_db": (np.float32, (nb,)),
            "bands_db": (np.float32, (nb, 3)), "onset": (np.float32, (nb,)), "section": (np.int8, (nb,))}
    if "mert" in d:
        want["mert"] = (np.float16, (nb, 1024))
    for k, (dt, sh) in want.items():
        v = d[k]
        if v.dtype != dt or v.shape != sh:
            errs.append(f"{k}: {v.dtype}{v.shape} != {np.dtype(dt)}{sh}")
        if v.dtype.kind == "f" and not np.isfinite(v).all():
            errs.append(f"{k}: non-finite")
    if "mert_frames" in d and not np.isfinite(d["mert_frames"]).all():
        errs.append("mert_frames: non-finite")
    return errs


def key_confident(conf: float, margin: float, key_idx: int) -> bool:
    """Index flag: KS correlation >= 0.6 and margin >= 0.02 (and a known key)."""
    return bool(key_idx != KEY_UNKNOWN and conf >= KEY_CONF_MIN and margin >= KEY_MARGIN_MIN)
