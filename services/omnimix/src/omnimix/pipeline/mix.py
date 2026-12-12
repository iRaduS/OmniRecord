"""Mix planning and DJ-mix rendering.

``choose_mix``: subset + order of the masters by tempo / Camelot compatibility and a rising energy arc (exhaustive over
permutations, <= 5 tracks), then per track a phrase-aligned beat range [b0, b1) of maximal energy (drop bonus) so the
output lasts about ``minutes``.

``render_mix``: the EDL's output beat grid -> stereo 44.1 kHz audio. Outside transitions each track plays at its own
tempo (the grid follows it). Inside transition k deck A plays natively, deck B's first ``n`` beats are time-stretched
(phase vocoder) to deck A's beats, both are split into Demucs v4 stems and mixed by ``core.DifferentiableDJMixer``
with the EDL automation (2 decks x 4 stems x 6 controls x 64 points, beat-synchronous echo at deck A's beat). Where the
EDL asks for an audio bridge (``technique = generated_bridge``) and ``audio_bridges != dsp``, ACE-Step 1.5 repaints the
overlap (``audio_bridge.AudioBridgeGenerator``; LoRA from ``runs/ace_lora``), falling back to the DSP mix on NaN or
failure. The result is loudness-normalised to -14 LUFS (pyloudnorm, BS.1770) with a soft limiter above -0.5 dBFS.
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from omnimix.pipeline.common import PROJ, SR, TARGET_LUFS, RunLog
from omnimix.tempo import BeatGrid, deck_grid, grid_reliable, track_bpm, track_period

XF = 512   # crossfade (samples) at every region seam, ~11.6 ms


# ============================================================================== selection
def _energy(z) -> np.ndarray:
    e = np.asarray(z["energy"], np.float64)
    return e[:, :2].mean(1) if e.ndim == 2 and len(e) else np.zeros(len(z["beats"]))


def _phrase_starts(z) -> np.ndarray:
    bib, bip = np.asarray(z["beat_in_bar"]), np.asarray(z["bar_in_phrase"])
    s = np.where((bib == 0) & (bip == 0))[0]
    return s if len(s) else np.where(bib == 0)[0]


def choose_mix(masters: Sequence[Dict[str, Any]], minutes: float, seed: int, log: RunLog,
               overlap_beats: Optional[Sequence[int]] = None, max_tracks: int = 5,
               n_tracks: Optional[int] = None) -> Tuple[List[Any], Dict[str, Any]]:
    """-> (TrackSpecs in mix order, debug). ``overlap_beats``: measured transition lengths of a first plan pass.
    ``n_tracks``: use exactly this many tracks (capped by the usable ones) instead of about one per 40 s."""
    from omnimix.plan import TrackSpec
    from omnimix.data.music_utils import camelot_distance
    rng = np.random.default_rng(seed)
    target = 60.0 * float(minutes)
    zs = {m["id"]: np.load(m["npz"]) for m in masters}
    usable = [m for m in masters if len(zs[m["id"]]["beats"]) >= 48 and m["bpm"] > 0]
    if not usable:
        raise ValueError("no master with >= 48 beats")
    n_tr = int(min(len(usable), max_tracks, max(1 if len(usable) == 1 else 2, round(target / 40.0))))
    if n_tracks:
        n_tr = int(min(len(usable), n_tracks))
    mean_e = {m["id"]: float(_energy(zs[m["id"]]).mean()) for m in usable}
    bpm = {m["id"]: track_bpm(zs[m["id"]]["beats"], m["bpm"]) for m in usable}   # T15: fitted, not 20 ms-quantised

    def pair_cost(a, b) -> float:
        tempo = abs(math.log(bpm[b["id"]] / bpm[a["id"]])) / 0.06
        return tempo + camelot_distance(a["key_idx"], b["key_idx"]) / 2.0

    best, best_c = None, float("inf")
    for perm in itertools.permutations(usable, n_tr):
        c = sum(pair_cost(a, b) for a, b in zip(perm[:-1], perm[1:]))
        c += sum(max(0.0, mean_e[a["id"]] - mean_e[b["id"]]) * 4.0 for a, b in zip(perm[:-1], perm[1:]))
        c += 1e-6 * rng.random()
        if c < best_c:
            best, best_c = perm, c
    order = list(best)
    beat_s = [track_period(zs[m["id"]]["beats"]) for m in order]
    ov = list(overlap_beats) if overlap_beats is not None else [16] * (n_tr - 1)
    # beats per track so that sum(track durations) - overlaps ~= target
    ov_s = sum(o * beat_s[k] for k, o in enumerate(ov))
    per_s = (target + ov_s) / n_tr
    specs, dbg = [], []
    for k, m in enumerate(order):
        z = zs[m["id"]]
        nb = len(z["beats"])
        L = int(round(per_s / beat_s[k]))
        L = max(16, min(L, nb - 8))
        L += (-L) % 4 if L + (-L) % 4 <= nb else 0
        e = _energy(z)
        drops = set(int(d) for d in np.asarray(z["drop_beats"]).ravel())
        cands = [s for s in _phrase_starts(z) if s + L <= nb] or [max(0, nb - L)]
        arc = (k + 1) / n_tr                      # later tracks: prefer the louder part
        score = []
        for s in cands:
            w = e[s:s + L]
            has_drop = any(s + 8 <= d < s + L for d in drops)
            score.append(float(w.mean()) * (0.5 + arc) + 0.3 * has_drop - 0.002 * (s < 16) * 50)
        b0 = int(cands[int(np.argmax(score))])
        specs.append(TrackSpec(analysis=m["npz"], audio=m["audio"], b0=b0, b1=b0 + L, name=m["name"]))
        dbg.append({"track": m["name"], "id": m["id"], "bpm": round(bpm[m["id"]], 2), "key_idx": m["key_idx"],
                    "mean_energy": round(mean_e[m["id"]], 4), "b0": b0, "b1": b0 + L,
                    "src_start_s": round(float(z["beats"][b0]), 3)})
    log.info("mix order: " + " -> ".join(f"{d['track']} ({d['bpm']} BPM, key {d['key_idx']}, beats "
                                         f"{d['b0']}-{d['b1']})" for d in dbg))
    return specs, {"order": dbg, "cost": round(best_c, 4), "n_tracks": n_tr, "target_s": target}


# ============================================================================== rendering
def _stretch(x: np.ndarray, n_out: int) -> np.ndarray:
    """Time-stretch (..., T) to (..., n_out) samples with librosa's phase vocoder (pitch kept)."""
    import librosa
    from omnimix.data.audio_io import fit_length
    T = x.shape[-1]
    if T == 0 or n_out <= 0:
        return np.zeros(x.shape[:-1] + (max(n_out, 0),), np.float32)
    rate = T / n_out
    if abs(rate - 1.0) < 1e-3:
        y = x
    else:
        y = librosa.effects.time_stretch(np.ascontiguousarray(x, np.float32), rate=rate)
    y = np.nan_to_num(np.asarray(y, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.stack([fit_length(c, n_out) for c in y.reshape(-1, y.shape[-1])]).reshape(x.shape[:-1] + (n_out,))


class _Stems:
    """Demucs separation of stereo excerpts (device) or the 'none' fallback (whole mix in the ``other`` stem)."""

    def __init__(self, mode: str, device: str, log: RunLog) -> None:
        self.sep = None
        if mode == "demucs":
            try:
                from omnimix.data.stems import StemSeparator
                self.sep = StemSeparator(device=device)
            except Exception as e:  # noqa: BLE001
                log.warn(f"Demucs unavailable ({type(e).__name__}: {e}); mixing full tracks as one stem"[:300])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """(2, T) -> (4, 2, T) in STEMS order (drums, bass, vocals, other)."""
        if self.sep is None:
            out = np.zeros((4,) + x.shape, np.float32)
            out[3] = x
            return out
        return self.sep(np.ascontiguousarray(x, np.float32)).astype(np.float32)


def _place(out: np.ndarray, piece: np.ndarray, start: int, pre: int) -> None:
    """Write ``piece`` (2, pre + n) so that sample ``pre`` lands at ``start``; linear crossfade over the pre-roll."""
    s0 = start - pre
    a = max(0, s0)
    piece = piece[:, a - s0:]
    pre = start - a
    end = min(out.shape[1], a + piece.shape[1])
    piece = piece[:, : end - a]
    if pre > 0:
        w = np.linspace(0.0, 1.0, pre, dtype=np.float32)
        out[:, a:a + pre] = out[:, a:a + pre] * (1 - w) + piece[:, :pre] * w
    out[:, a + pre:end] = piece[:, pre:]


def ace_lora_dir(log: RunLog) -> Optional[Path]:
    """Best (else newest complete) ACE-Step LoRA checkpoint in runs/ace_lora, or None.
    T12: the v2 LoRA (runs/ace_lora_v2) instead, only if ``results/T12_ace_promotion.json`` promotes it.
    T13: if ``results/T13_ace_rescore.csv`` exists, ``omnimix.ace_choice`` decides instead (None = base model)."""
    from omnimix import ace_choice
    ck, rec = ace_choice.chosen_ace() if ace_choice.PROJ == PROJ else (None, None)   # T13: rule on matched re-score
    if rec is not None:
        log.info(f"audio bridges: T13 ACE checkpoint rule -> {rec['decision']} ({rec['ckpt'] or 'ACE-Step base'})")
        return ck
    from omnimix.ace_promotion import promoted_v2
    v2 = promoted_v2()
    if v2 is not None:
        return v2
    root = PROJ / "runs" / "ace_lora"
    best = root / "best"
    if (best / "lora.safetensors").exists():
        return best
    cks = sorted(p for p in root.glob("ckpt_*") if (p / "lora.safetensors").exists())
    return cks[-1] if cks else None


TEMPO_MODE = "fit"   # T15: "fit" = robust segment beat grids (omnimix.tempo); "legacy" = raw tracker beats
SEGMENT_PAD = 16     # T15: beats of context on each side of the mixed segment in the grid fit
GRID_STRATEGY = "hybrid"   # T15: tempo.deck_grid strategy (segment | track | hybrid)


def deck_b_window(beats_a: np.ndarray, ia0: int, sa0: float, beats_b: np.ndarray, ib0: int, n: int, dur_s: float,
                  mode: str = TEMPO_MODE, pad: Optional[int] = None, strategy: Optional[str] = None
                  ) -> Tuple[float, float, BeatGrid, BeatGrid]:
    """Source window [sb0, sb1] (s) of deck B to stretch onto a transition of ``dur_s`` s that starts at deck A's
    source time ``sa0`` (tracker beat ``ia0``); deck B enters at its tracker beat ``ib0`` and spans ``n`` beats.

    ``fit``: deck grids from ``tempo.deck_grid`` (``GRID_STRATEGY``; default ``hybrid``: whole-track period of a
    constant-tempo track, phase anchored on the local beats); B's rate is period_B / period_A and B's beat ``ib0``
    lands on A's fitted beat ``ia0``. With ``hybrid``, if either track is irregular (``tempo.grid_reliable`` false:
    one straight grid does not describe it) the blend keeps the legacy window. ``legacy`` (pre-T15): tracker beats
    ``ib0`` .. ``ib0 + n`` of B onto the whole window. Also returns both grids (A, B)."""
    pad = SEGMENT_PAD if pad is None else int(pad)
    strat = GRID_STRATEGY if strategy is None else strategy
    ga = deck_grid(beats_a, ia0, ia0 + n, strat, pad)
    gb = deck_grid(beats_b, ib0, ib0 + n, strat, pad)
    if strat == "hybrid" and not (grid_reliable(beats_a) and grid_reliable(beats_b)):
        mode = "legacy"
    if mode == "legacy" or ga.period_s <= 0 or gb.period_s <= 0:
        return float(beats_b[ib0]), float(beats_b[min(ib0 + n, len(beats_b) - 1)]), ga, gb
    rate = gb.period_s / ga.period_s                      # B source seconds per output second
    sb0 = gb.phase_s - (ga.phase_s - sa0) * rate
    return float(sb0), float(sb0 + dur_s * rate), ga, gb


MAX_SRC_OFFSET_S = 0.05   # larger deck-B grid offsets mean an unreliable fit -> legacy window for that blend


def transition_windows(edl: Dict[str, Any], beats: Sequence[np.ndarray], mode: str = TEMPO_MODE,
                       pad: Optional[int] = None, strategy: Optional[str] = None
                       ) -> Tuple[List[Dict[str, Any]], List[float]]:
    """Per audio transition (EDL order): deck-A start ``sa0`` and deck-B window ``sb0``/``sb1`` (source s) plus the
    fitted grids; and per track a constant source offset (s) that keeps each deck continuous across its native
    regions: in ``fit`` mode deck B's window ends off its tracker beat by a few ms, so the following native region
    (and later the deck-A side of the next blend) is read ``offset`` s later. ``beats``: tracker beats per track."""
    bt = np.asarray(edl["beats"]["time_s"], np.float64)
    src_beat = np.asarray(edl["beats"]["src_beat"], np.int64)
    dur_end = float(edl["duration_s"])
    off = [0.0] * len(edl["tracks"])
    wins = []
    for tr in edl["audio_transitions"]:
        ka, kb = int(tr["from_track"]), int(tr["to_track"])
        j0, j1 = int(tr["start_beat"]), int(tr["end_beat"])
        o0 = int(round(bt[j0] * SR))
        o1 = int(round((float(bt[j1]) if j1 < len(bt) else dur_end) * SR))
        ia0, bb0, n = int(src_beat[j0]), int(edl["tracks"][kb]["b0"]), int(tr["n_beats"])
        sa0 = float(beats[ka][ia0]) + off[ka]
        sb0, sb1, ga, gb = deck_b_window(beats[ka], ia0, sa0, beats[kb], bb0, n, (o1 - o0) / SR, mode, pad, strategy)
        b_end = float(beats[kb][min(bb0 + n, len(beats[kb]) - 1)])
        used = mode
        if mode != "legacy" and (GRID_STRATEGY if strategy is None else strategy) == "hybrid" and not (
                grid_reliable(beats[ka]) and grid_reliable(beats[kb])):
            used = "legacy (irregular track grid)"
        elif mode != "legacy" and abs(sb1 - b_end) > MAX_SRC_OFFSET_S:
            sb0, sb1 = float(beats[kb][bb0]), b_end
            used = "legacy (fit offset too large)"
        off[kb] = sb1 - b_end if used == mode else 0.0     # legacy windows end on B's tracker beat
        wins.append({"index": tr["index"], "sa0": sa0, "sb0": sb0, "sb1": sb1, "ga": ga, "gb": gb, "mode": used,
                     "offset_b_s": off[kb]})
    return wins, off


def render_mix(edl: Dict[str, Any], audio_bridges: str, stems_mode: str, device: str, log: RunLog, seed: int = 0,
               max_gib: float = 24.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Render the EDL's DJ mix -> ((2, T) float32 at 44.1 kHz, debug). T = round(duration_s * SR)."""
    import torch
    from omnimix.core import DifferentiableDJMixer
    from omnimix.data.audio_io import fit_length, load_audio
    from omnimix.data.music_utils import ace_keyscale
    bt = np.asarray(edl["beats"]["time_s"], np.float64)
    T = int(round(edl["duration_s"] * SR))
    out = np.zeros((2, T), np.float32)
    tracks = edl["tracks"]
    audio = [load_audio(t["audio"], sr=SR, mono=False) for t in tracks]
    beats = [np.load(t["analysis"])["beats"].astype(np.float64) for t in tracks]
    src_beat = np.asarray(edl["beats"]["src_beat"], np.int64)
    trk = np.asarray(edl["beats"]["track"], np.int64)

    def t_end(j: int) -> float:                       # end time of output beat j
        return float(bt[j + 1]) if j + 1 < len(bt) else float(edl["duration_s"])

    def src_excerpt(k: int, s0: float, s1: float, pre: int = 0) -> np.ndarray:
        a = audio[k]
        i0, i1 = int(round(s0 * SR)) - pre, int(round(s1 * SR))
        seg = a[:, max(0, i0):max(0, i1)]
        if i0 < 0:
            seg = np.pad(seg, ((0, 0), (-i0, 0)))
        return np.pad(seg, ((0, 0), (0, max(0, (i1 - i0) - seg.shape[1]))))

    wins, src_off = transition_windows(edl, beats)                 # T15: fitted-grid beatmatching
    # 1. native regions (everything outside the transitions), in output order
    in_tr = np.zeros(len(bt), bool)
    for tr in edl["audio_transitions"]:
        in_tr[tr["start_beat"]:tr["end_beat"]] = True
    j = 0
    regions = []
    while j < len(bt):
        if in_tr[j]:
            j += 1
            continue
        j1 = j
        while j1 < len(bt) and not in_tr[j1] and trk[j1] == trk[j]:
            j1 += 1
        regions.append((j, j1))
        j = j1
    for j0, j1 in regions:
        k = int(trk[j0])
        s0 = float(beats[k][src_beat[j0]]) + src_off[k]
        dur = t_end(j1 - 1) - float(bt[j0])
        o0, o1 = int(round(bt[j0] * SR)), int(round((bt[j0] + dur) * SR))
        _place(out, fit_length_2(src_excerpt(k, s0, s0 + (o1 - o0) / SR, pre=XF), XF + o1 - o0), o0, XF)

    # 2. transitions
    mixer = DifferentiableDJMixer(sample_rate=SR).to(device)
    stems = _Stems(stems_mode, device, log)
    gen, dbg_tr = None, []
    need_ace = audio_bridges != "dsp" and any(t["audio_bridge"]["generate"] for t in edl["audio_transitions"])
    lora = None
    if need_ace:
        if audio_bridges == "lora":
            lora = ace_lora_dir(log)
            if lora is None:
                log.warn("audio bridges: no ACE-Step LoRA checkpoint in runs/ace_lora -> base model")
        try:
            from omnimix.audio_bridge import AudioBridgeGenerator
            gen = AudioBridgeGenerator(lora_ckpt=lora, max_gib=max_gib, tracker_device=device)
            if lora is not None and gen.lora_ckpt is None:
                log.warn(f"audio bridges: LoRA {lora} failed to load ({gen.lora_error}) -> base model")
        except Exception as e:  # noqa: BLE001
            log.warn(f"audio bridges: ACE-Step unavailable ({type(e).__name__}: {e}) -> DSP mix"[:300])
    for tr, win in zip(edl["audio_transitions"], wins):
        ka, kb = tr["from_track"], tr["to_track"]
        j0, j1 = tr["start_beat"], tr["end_beat"]
        o0, o1 = int(round(bt[j0] * SR)), int(round(t_end(j1 - 1) * SR))
        n_out = o1 - o0
        sa0 = win["sa0"]
        a_seg = src_excerpt(ka, sa0, sa0 + (n_out) / SR, pre=XF)                    # (2, XF + n_out)
        bb0, n = int(tracks[kb]["b0"]), int(tr["n_beats"])
        sb0, sb1, ga, gb = win["sb0"], win["sb1"], win["ga"], win["gb"]
        b_raw = src_excerpt(kb, sb0, sb1)
        b_seg = np.pad(_stretch(b_raw, n_out), ((0, 0), (XF, 0)))
        row: Dict[str, Any] = {"index": tr["index"], "technique": tr["technique"], "start_s": tr["start_s"],
                               "end_s": tr["end_s"], "stretch_b": round(b_raw.shape[1] / max(n_out, 1), 4),
                               "bpm_a_fit": round(ga.bpm, 3), "bpm_b_fit": round(gb.bpm, 3), "tempo_mode": win["mode"],
                               "src_offset_b_ms": round(1e3 * win["offset_b_s"], 2), "rendered_as": "dsp"}
        sa, sb = stems(a_seg), stems(b_seg)                                       # (4, 2, N)
        auto = np.stack([np.asarray(tr["automation"]["deck_a"], np.float32),
                         np.asarray(tr["automation"]["deck_b"], np.float32)])      # (2, 4, 6, 64)
        # pre-roll: hold the first automation point over the XF samples
        P = auto.shape[-1]
        n_tot = XF + n_out
        pts = max(2, int(round(P * n_tot / n_out)))
        idx = np.clip(((np.arange(pts) / (pts - 1)) * n_tot - XF) / n_out * (P - 1), 0, P - 1)
        auto_p = np.stack([np.stack([np.stack([np.interp(idx, np.arange(P), auto[d, s, c]) for c in range(6)])
                                     for s in range(4)]) for d in range(2)]).astype(np.float32)
        with torch.no_grad():
            A = torch.from_numpy(np.ascontiguousarray(sa.transpose(1, 0, 2))).to(device)   # (2ch, 4, N)
            B = torch.from_numpy(np.ascontiguousarray(sb.transpose(1, 0, 2))).to(device)
            au = torch.from_numpy(auto_p)[None].expand(2, -1, -1, -1, -1).to(device)
            beat_a = ga.period_s if ga.period_s > 0 else float(np.median(np.diff(beats[ka])))
            y = mixer(A, B, au, beat_sec=beat_a).float().cpu().numpy()
        y = fit_length_2(y, n_tot)
        if not np.isfinite(y).all():
            log.warn(f"transition {tr['index']}: non-finite DSP mix -> equal-power crossfade")
            w = np.sqrt(np.clip(np.linspace(-XF / n_out, 1, n_tot), 0, 1))[None].astype(np.float32)
            y = a_seg * np.sqrt(1 - w ** 2) + b_seg * w
        if gen is not None and tr["audio_bridge"]["generate"]:
            try:
                bars = max(1, n // 4)
                tail = src_excerpt(ka, max(0.0, sa0 - 16 * beat_a), sa0)
                bend = sb1                                   # deck B continues here (T15 offset)
                head = src_excerpt(kb, bend, bend + 16 * (gb.period_s if gb.period_s > 0 else beat_a))
                from omnimix.audio_bridge import BridgeRequest, to_json_row
                req = BridgeRequest(tail_a=tail, head_b=head, sr=SR, n_bars=bars,      # T15: segment-fit tempi
                                    bpm_a=ga.bpm if ga.period_s > 0 else float(tracks[ka]["bpm"]),
                                    bpm_b=gb.bpm if gb.period_s > 0 else float(tracks[kb]["bpm"]), key_a=ace_keyscale(int(tracks[ka]["key_idx"])),
                                    key_b=ace_keyscale(int(tracks[kb]["key_idx"])), seed=seed)
                br, info = gen.generate(req, use_lora=lora is not None)
                info = to_json_row(info)
                row["ace"] = info
                row["showcase"] = bool(tr.get("showcase"))
                if info.get("fallback_to_base"):
                    log.warn(f"transition {tr['index']}: ACE-Step LoRA bridge non-finite -> base model")
                if info.get("nan"):
                    log.warn(f"transition {tr['index']}: ACE-Step bridge NaN -> DSP mix")
                else:
                    br = _stretch(br, n_out)
                    # 1-beat equal-power seams into/out of the generated bridge
                    f = min(n_out // 4, int(beat_a * SR))
                    w = np.ones(n_out, np.float32)
                    w[:f] = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
                    w[-f:] = np.cos(np.linspace(0, np.pi / 2, f)) ** 2
                    y = y.copy()
                    y[:, XF:] = y[:, XF:] * (1 - w) + br * w
                    row["rendered_as"] = "ace_lora" if info.get("lora") else "ace_base"
            except Exception as e:  # noqa: BLE001
                log.warn(f"transition {tr['index']}: ACE-Step bridge failed ({type(e).__name__}: {e}) -> DSP"[:300])
        elif tr["audio_bridge"]["generate"]:
            row["rendered_as"] = "dsp (bridge requested, audio_bridges=dsp or ACE unavailable)"
        _place(out, y, o0, XF)
        dbg_tr.append(row)
    del gen, stems, mixer
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    out, ldbg = loudness_normalise(out)
    return out, {"transitions": dbg_tr, "loudness": ldbg, "ace_lora": str(lora) if lora else None,
                 "stems": stems_mode}


def fit_length_2(x: np.ndarray, n: int) -> np.ndarray:
    """Pad / crop (C, T) to (C, n)."""
    return np.pad(x, ((0, 0), (0, max(0, n - x.shape[1]))))[:, :n].astype(np.float32)


def loudness_normalise(x: np.ndarray, target: float = TARGET_LUFS) -> Tuple[np.ndarray, Dict[str, float]]:
    """Gain to ``target`` LUFS (integrated, BS.1770) + soft limiter above 0.944 (-0.5 dBFS); returns debug."""
    import pyloudnorm as pyln
    meter = pyln.Meter(SR)
    before = float(meter.integrated_loudness(x.T.astype(np.float64)))
    y = x * (10 ** ((target - before) / 20.0)) if np.isfinite(before) else x.copy()
    th = 0.944
    a = np.abs(y)
    over = a > th
    y[over] = np.sign(y[over]) * (th + (1 - th) * np.tanh((a[over] - th) / (1 - th)))
    after = float(meter.integrated_loudness(y.T.astype(np.float64)))
    return y.astype(np.float32), {"lufs_in": round(before, 2), "lufs_out": round(after, 2),
                                  "peak_out": round(float(np.abs(y).max()), 4),
                                  "limited_share": round(float(over.mean()), 5)}
