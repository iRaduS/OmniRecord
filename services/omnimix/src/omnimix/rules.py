"""Rule-based edit-and-mix planner: the pipeline's fallback and the "rules" ablation arm.

Video edit (``rule_edit`` / ``rule_decode``; same output structure as ``core.decode_edit``: per sample a list of
``(start_beat, end_beat, shot, transition_out)``, ``transition_out`` indexing ``VIDEO_TRANSITIONS``, -1 for the
last segment):
  * cuts only on downbeats, or on the half-bar beat (beat 3 of 4) when the drawn shot is shorter than a bar;
  * shot length drawn (seeded) from the R4 cut grammar (``data/r4/cut_grammar.parquet``: previous-shot length in
    beats of real aftermovie cuts, per section x energy tercile), clipped to [min_beats, max_beats]; a section
    change on a downbeat (e.g. into a drop) always gets a cut;
  * shot choice = quality heuristics (blur, shake, noise, exposure, source type, artist visibility) + SigLIP 2
    diversity (1 - max cosine to the last ``history`` used shots) + a section -> shot-type preference, no reuse
    within ``reuse_gap_beats``, availability (anchored shots) respected;
  * video transition at each cut: flash into a drop, dissolve inside a break, a generated bridge at phrase starts
    between dissimilar shots (at most one per ``bridge_min_gap`` beats), hard cut otherwise.
Audio transition (``rule_transition``): DATA_RECIPES R1 templates and the R7 rule book (drop -> cut + hard
cut/flash, breakdown -> long blend + dissolve, falling energy -> echo out + glitch, quiet intro -> filter sweep
in + zoom blur, outro -> filter sweep out, otherwise bass swap + hard cut; tempo > 6 % or Camelot distance > 2
-> generated audio bridge). Automation curves come from ``r1.make_automation`` (the R1 template generator, fixed
seed), FX curves from ``r7.fx_curves``.

Units: beats are indices on the beat grid, times in s, energies as in the analysis npz (normalised).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from omnimix.core import (MIX_LENGTHS_BARS, MIX_TECHNIQUES, SECTIONS, SHOT_TYPES, SOURCE_TYPES,
                          VIDEO_TRANSITIONS)

ROOT = Path(__file__).resolve().parents[2]
SEC = {s: i for i, s in enumerate(SECTIONS)}
VT = {s: i for i, s in enumerate(VIDEO_TRANSITIONS)}

# section -> {shot type: preference weight}; unlisted types get 0
SECTION_SHOT_PREF: Dict[str, Dict[str, float]] = {
    "intro": {"drone": 1.0, "stage_wide": 0.7, "crowd": 0.3},
    "verse": {"crowd": 0.6, "artist_close": 0.6, "dj_booth": 0.5},
    "build": {"stage_wide": 0.7, "dj_booth": 0.6, "lights_pyro": 0.5, "artist_close": 0.4},
    "drop": {"crowd": 1.0, "lights_pyro": 0.9, "stage_wide": 0.6},
    "break": {"drone": 0.8, "artist_close": 0.8, "other": 0.4},
    "chorus": {"crowd": 0.8, "stage_wide": 0.6, "lights_pyro": 0.5},
    "outro": {"drone": 1.0, "crowd": 0.5, "stage_wide": 0.4},
    "unknown": {"crowd": 0.3, "stage_wide": 0.3, "lights_pyro": 0.3, "artist_close": 0.3},
}
PREF = np.array([[SECTION_SHOT_PREF[s].get(t, 0.0) for t in SHOT_TYPES] for s in SECTIONS], np.float32)


@dataclass
class RuleConfig:
    """Knobs of the rule planner (beats unless noted)."""
    min_beats: int = 2
    max_beats: int = 16
    reuse_gap_beats: int = 16
    history: int = 4
    w_quality: float = 1.0
    w_div: float = 1.0
    w_type: float = 0.5
    bridge_min_gap: int = 32
    bridge_max_cos: float = 0.55
    seed: int = 0
    tempo_tol: float = 0.06
    max_camelot: int = 2


class CutGrammar:
    """R4 shot-length statistics: empirical previous-shot lengths (beats) per (section, energy tercile)."""

    def __init__(self, path: Optional[Path] = None):
        path = Path(path) if path else ROOT / "data" / "r4" / "cut_grammar.parquet"
        self.by_key: Dict[Tuple[int, int], np.ndarray] = {}
        self.by_terc: Dict[int, np.ndarray] = {}
        self.all = np.array([2.0])
        self.source = str(path)
        if path.exists():
            import pandas as pd
            c = pd.read_parquet(path, columns=["section", "energy_tercile", "prev_shot_len_beats", "music_ok"])
            c = c[c.music_ok & np.isfinite(c.prev_shot_len_beats) & (c.prev_shot_len_beats > 0.25)
                  & (c.prev_shot_len_beats < 64)]
            self.all = c.prev_shot_len_beats.to_numpy(np.float64)
            for (s, t), g in c.groupby(["section", "energy_tercile"]):
                if len(g) >= 30:
                    self.by_key[(int(s), int(t))] = g.prev_shot_len_beats.to_numpy(np.float64)
            for t, g in c.groupby("energy_tercile"):
                self.by_terc[int(t)] = g.prev_shot_len_beats.to_numpy(np.float64)

    def sample(self, section: int, tercile: int, rng: np.random.Generator) -> float:
        arr = self.by_key.get((int(section), int(tercile)), self.by_terc.get(int(tercile), self.all))
        return float(arr[rng.integers(len(arr))])

    def median(self, section: int, tercile: int) -> float:
        arr = self.by_key.get((int(section), int(tercile)), self.by_terc.get(int(tercile), self.all))
        return float(np.median(arr))


_GRAMMAR: Optional[CutGrammar] = None


def default_grammar() -> CutGrammar:
    global _GRAMMAR
    if _GRAMMAR is None:
        _GRAMMAR = CutGrammar()
    return _GRAMMAR


# ----------------------------------------------------------------------------- shot scoring
def quality_score(shots: Dict[str, np.ndarray]) -> np.ndarray:
    """(Ns,) higher = better: -(blur + shake + noise + |exposure - pool median|) z-scored in the pool,
    + source bonus (pro camera > drone > other > phone) + artist visibility."""
    q = np.asarray(shots["quality"], np.float64)
    valid = np.asarray(shots["valid"], bool)
    ref = q[valid] if valid.any() else q

    def z(x, r):
        return (x - r.mean()) / (r.std() + 1e-6)
    expo = np.abs(q[:, 2] - np.median(ref[:, 2]))
    bad = (z(q[:, 0], ref[:, 0]) + z(q[:, 1], ref[:, 1]) + z(q[:, 3], ref[:, 3])
           + z(expo, np.abs(ref[:, 2] - np.median(ref[:, 2]))))
    src_bonus = np.array([{"phone": -0.5, "drone": 0.1, "pro_camera": 0.3, "other": 0.0}[s] for s in SOURCE_TYPES])
    st = np.clip(np.asarray(shots["source_type"], np.int64), 0, len(SOURCE_TYPES) - 1)
    return (-bad / 4.0 + src_bonus[st] + 0.3 * np.asarray(shots["artist_visible"], np.float64)).astype(np.float64)


def _unit(feat: np.ndarray) -> np.ndarray:
    f = np.asarray(feat, np.float32)
    return f / (np.linalg.norm(f, axis=-1, keepdims=True) + 1e-6)


def static_scores(music: Dict[str, np.ndarray], shots: Dict[str, np.ndarray], cfg: RuleConfig) -> np.ndarray:
    """(Nb, Ns) history-free part of the rule shot score: quality + section/shot-type preference."""
    sec = np.clip(np.asarray(music["section"], np.int64), 0, len(SECTIONS) - 1)
    st = np.clip(np.asarray(shots["shot_type"], np.int64), 0, len(SHOT_TYPES) - 1)
    return cfg.w_quality * quality_score(shots)[None, :] + cfg.w_type * PREF[sec][:, st]


def rule_shot_scores(music: Dict[str, np.ndarray], shots: Dict[str, np.ndarray], avail: np.ndarray,
                     prev_shots: Sequence[Sequence[int]], cfg: Optional[RuleConfig] = None) -> np.ndarray:
    """(Nb, Ns) rule shot score per beat given the shots used before each beat (``prev_shots[i]``, most recent
    last); unavailable shots get -1e4. Used for top-k evaluation with teacher-forced history."""
    cfg = cfg or RuleConfig()
    s = static_scores(music, shots, cfg)
    u = _unit(shots["feat"])
    for i, hist in enumerate(prev_shots):
        h = [j for j in list(hist)[-cfg.history:] if j >= 0]
        if h:
            cos = u @ u[h].T
            s[i] += cfg.w_div * (1.0 - cos.max(1))
            s[i, h[-1]] -= 10.0   # never "cut" to the shot already on screen
    return np.where(avail, s, -1e4)


# ----------------------------------------------------------------------------- edit
def energy_terciles(energy: np.ndarray) -> np.ndarray:
    """(Nb,) tercile 0/1/2 of the bar-smoothed RMS energy within the piece."""
    e = np.asarray(energy, np.float64)[:, 0]
    if len(e) == 0:
        return np.zeros(0, np.int64)
    k = np.ones(4) / 4
    es = np.convolve(np.pad(e, (2, 1), mode="edge"), k, mode="valid")[: len(e)]
    lo, hi = np.quantile(es, [1 / 3, 2 / 3])
    return (es > lo).astype(np.int64) + (es > hi).astype(np.int64)


def cut_transition(sec: np.ndarray, bib: np.ndarray, bip: np.ndarray, j: int, cos: float, since_bridge: int,
                   cfg: RuleConfig) -> str:
    """Video transition for a cut at beat ``j`` (``cos`` = SigLIP cosine of the two shots, ``since_bridge`` =
    beats since the last generated bridge): flash into a drop, dissolve inside a break, generated bridge at a
    phrase start between dissimilar shots, else hard cut."""
    if sec[j] == SEC["drop"] and j > 0 and sec[j - 1] != SEC["drop"]:
        return "flash"
    if sec[j] == SEC["break"] and j > 0 and sec[j - 1] == SEC["break"]:
        return "dissolve"
    if bib[j] == 0 and bip[j] == 0 and cos < cfg.bridge_max_cos and since_bridge >= cfg.bridge_min_gap:
        return "generated_bridge"
    return "hard_cut"


def rule_edit(music: Dict[str, np.ndarray], shots: Dict[str, np.ndarray], avail: np.ndarray,
              cfg: Optional[RuleConfig] = None, grammar: Optional[CutGrammar] = None,
              select: Optional[Callable[[List[List[int]]], List[List[int]]]] = None
              ) -> List[Tuple[int, int, int, int]]:
    """One sample: per-beat music fields (``MusicTokenizer`` keys as numpy), shot fields (``ShotTokenizer`` keys)
    and availability (Nb, Ns) -> [(start_beat, end_beat, shot, transition_out)] like ``decode_edit``.
    ``select``: optional shot re-selection on the segments (``omnimix.diversity``) before transitions are chosen."""
    cfg, grammar = cfg or RuleConfig(), grammar or default_grammar()
    rng = np.random.default_rng(cfg.seed)
    valid = np.asarray(music["valid"], bool)
    nb = int(valid.sum())
    if nb == 0:
        return []
    bib = np.asarray(music["beat_in_bar"], np.int64)[:nb]
    bip = np.asarray(music["bar_in_phrase"], np.int64)[:nb]
    sec = np.asarray(music["section"], np.int64)[:nb]
    terc = energy_terciles(np.asarray(music["energy"])[:nb])
    avail = np.asarray(avail, bool)[:nb]
    stat = static_scores({"section": sec}, shots, cfg)
    u = _unit(shots["feat"])

    # 1. cut points
    cuts, i = [0], 0
    while True:
        L = float(np.clip(grammar.sample(sec[i], terc[i], rng), cfg.min_beats, cfg.max_beats))
        lo, hi = i + cfg.min_beats, min(nb - 1, i + cfg.max_beats)
        if lo > hi:
            break
        cand = np.arange(lo, hi + 1)
        grid = bib[cand] == 0 if L >= 4 else (bib[cand] % 2 == 0)
        change = (bib[cand] == 0) & (sec[cand] != sec[cand - 1]) & (cand <= i + max(L, 4) + 2)
        if change.any():
            j = int(cand[change][0])
        elif grid.any():
            gc = cand[grid]
            j = int(gc[np.argmin(np.abs(gc - (i + L)))])
        else:
            j = int(hi) if hi < nb - 1 else nb
        if j >= nb:
            break
        cuts.append(j)
        i = j
    bounds = cuts + [nb]

    # 2. shots per segment (+ forced splits where an anchored shot becomes unavailable)
    segs: List[List[int]] = []
    used: List[Tuple[int, int]] = []   # (shot, last beat used)
    for a, b in zip(bounds[:-1], bounds[1:]):
        start = a
        while start < b:
            sc = stat[start].copy()
            hist = [s for s, _ in used[-cfg.history:]]
            if hist:
                sc += cfg.w_div * (1.0 - (u @ u[hist].T).max(1))
            for s, last in used:
                if start - last < cfg.reuse_gap_beats:
                    sc[s] -= 5.0
            if used:
                sc[used[-1][0]] -= 10.0
            sc = np.where(avail[start], sc, -1e9)
            if not np.isfinite(sc).any() or sc.max() <= -1e8:
                cur = used[-1][0] if used else 0
            else:
                cur = int(sc.argmax())
            end = b
            off = np.nonzero(~avail[start:b, cur])[0]
            if len(off) and off[0] > 0:
                end = start + int(off[0])
            segs.append([start, end, cur, -1])
            used.append((cur, end - 1))
            start = end

    if select is not None:
        segs = [list(s) for s in select(segs)]

    # 3. transition at every cut (stored on the outgoing segment)
    last_bridge = -10 ** 9
    for k in range(len(segs) - 1):
        j = segs[k + 1][0]
        a_shot, b_shot = segs[k][2], segs[k + 1][2]
        vt = cut_transition(sec, bib, bip, j, float(u[a_shot] @ u[b_shot]), j - last_bridge, cfg)
        if vt == "generated_bridge":
            last_bridge = j
        segs[k][3] = VT[vt]
    return [tuple(s) for s in segs]


def _np(d: Dict, b: int) -> Dict[str, np.ndarray]:
    return {k: v[b].detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v[b]) for k, v in d.items()}


def rule_decode(batch: dict, cfg: Optional[RuleConfig] = None, grammar: Optional[CutGrammar] = None
                ) -> List[List[Tuple[int, int, int, int]]]:
    """``collate_planner`` batch -> per-sample segments, the same structure ``decode_edit`` returns."""
    import torch
    from omnimix.core import shot_availability
    with torch.no_grad():
        avail = shot_availability(batch["music"], batch["shots"]).cpu().numpy()
    B = batch["music"]["valid"].shape[0]
    return [rule_edit(_np(batch["music"], b), _np(batch["shots"], b), avail[b], cfg, grammar) for b in range(B)]


# ----------------------------------------------------------------------------- audio transition
def camelot_distance(key_a: int, key_b: int) -> int:
    """Camelot-wheel distance (``music_utils.camelot_distance``, the R1 pairing rule)."""
    from omnimix.data.music_utils import camelot_distance as _cd
    return int(_cd(int(key_a), int(key_b)))


def rule_template(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray], bpm_a: float, bpm_b: float,
                  key_a: int, key_b: int, b_drop_in_window: bool = False, cfg: Optional[RuleConfig] = None) -> str:
    """Pick an R1 template (or ``generated_bridge``) from deck-A / deck-B per-beat context around the transition.
    ``a`` / ``b``: dicts with ``section`` (n,), ``energy`` (n, 3), ``valid`` (n,)."""
    cfg = cfg or RuleConfig()
    key_clash = 0 <= key_a < 24 and 0 <= key_b < 24 and camelot_distance(key_a, key_b) > cfg.max_camelot
    if bpm_a > 0 and bpm_b > 0 and (abs(bpm_b / bpm_a - 1) > cfg.tempo_tol or key_clash):
        return "generated_bridge"
    va, vb = np.asarray(a["valid"], bool), np.asarray(b["valid"], bool)
    sa, sb = np.asarray(a["section"])[va], np.asarray(b["section"])[vb]
    ea, eb = np.asarray(a["energy"], np.float64)[va, 0], np.asarray(b["energy"], np.float64)[vb, 0]
    if b_drop_in_window or (len(sb) and (sb == SEC["drop"]).mean() > 0.5):
        return "cut"
    if len(sa) and (sa == SEC["break"]).mean() > 0.5:
        return "long_blend"
    if len(ea) >= 8 and ea[-len(ea) // 2:].mean() < ea[: len(ea) // 2].mean() - 0.1:
        return "echo_out"
    if len(sb) and ((sb == SEC["intro"]).mean() > 0.5 or (len(eb) and len(ea) and eb.mean() < ea.mean() - 0.15)):
        return "filter_sweep_in"
    if len(sa) and (sa == SEC["outro"]).mean() > 0.5:
        return "filter_sweep_out"
    return "bass_swap"


def rule_transition(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray], bpm_a: float, bpm_b: float,
                    key_a: int, key_b: int, b_drop_in_window: bool = False, cfg: Optional[RuleConfig] = None,
                    P: int = 64) -> Dict[str, object]:
    """Rule audio+video transition: template, technique, length, automation (2, S, C, P), fx (n_fx, P),
    impact position (fraction of the transition and curve index), video transition."""
    from omnimix.data.r1 import TEMPLATE_LENGTHS, TEMPLATE_TECHNIQUE, make_automation
    from omnimix.data.r7 import fx_curves
    cfg = cfg or RuleConfig()
    rng = np.random.default_rng(cfg.seed)
    tpl = rule_template(a, b, bpm_a, bpm_b, key_a, key_b, b_drop_in_window, cfg)
    if tpl == "generated_bridge":
        base, length, technique, vt = "long_blend", 4, "generated_bridge", "generated_bridge"
    else:
        lens, probs = TEMPLATE_LENGTHS[tpl]
        base, length, technique = tpl, int(lens[int(np.argmax(probs))]), TEMPLATE_TECHNIQUE[tpl]
        sec_a = int(np.asarray(a["section"])[np.asarray(a["valid"], bool)][-1]) if np.asarray(a["valid"]).any() else 7
        if sec_a == SEC["break"]:
            vt = "dissolve"
        else:
            vt = {"cut": "hard_cut", "filter_sweep_out": "zoom_blur", "filter_sweep_in": "zoom_blur",
                  "echo_out": "glitch", "bass_swap": "hard_cut", "long_blend": "dissolve"}[tpl]
    auto, params = make_automation(base, length, rng, P=P)
    impact = float(params["impact_pos"])
    fx, _ = fx_curves(vt if vt != "generated_bridge" else "dissolve", base, auto, impact, 4 * length, rng)
    return {"template": tpl, "technique": technique, "technique_idx": MIX_TECHNIQUES.index(technique),
            "length_bars": length, "length_idx": MIX_LENGTHS_BARS.index(length),
            "automation": np.asarray(auto, np.float32), "fx": np.asarray(fx, np.float32),
            "impact_pos": impact, "impact_idx": int(round(impact * (P - 1))),
            "vtrans": vt, "vtrans_idx": VT[vt]}


__all__ = ["RuleConfig", "CutGrammar", "default_grammar", "quality_score", "static_scores", "rule_shot_scores",
           "energy_terciles", "cut_transition", "rule_edit", "rule_decode", "camelot_distance", "rule_template", "rule_transition",
           "SECTION_SHOT_PREF"]
