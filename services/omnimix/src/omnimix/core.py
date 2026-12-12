"""OmniMix learned core -- backbone-agnostic PyTorch skeleton.

This file holds the NEW modules OmniMix trains itself. The large pre-trained
components (video-language clip tagger, music encoder, video-bridge diffusion
model, audio-bridge music generator) are loaded elsewhere, kept frozen or
LoRA-tuned, and talk to this core only through the tensors documented here.

Pipeline position
-----------------
sync / analysis stage (DSP + frozen models, no training)
  -> per-beat music features  +  per-segment candidate-shot features
  -> EditMixPlanner        : beat-synchronous edit decisions (cut / which shot /
                             transition type) + highlight and cue scores
  -> TransitionCoupler     : per transition event, audio and video "transition
                             tokens", DJ automation curves, visual-effect curves
                             and a shared impact curve; align-before-fuse design
                             (unimodal layers -> contrastive alignment ->
                             bidirectional audio<->video cross-attention)
  -> GatedCrossAttnAdapter : zero-initialised adapters that inject transition
                             tokens (and frame-aligned music tokens) into the
                             frozen/LoRA video-bridge DiT and audio-bridge model
  -> DifferentiableDJMixer : renders the DSP part of a transition from stems and
                             automation curves, so the mix heads can be trained
                             with spectral losses

Precision: written for fp16 autocast on V100 (sm_70, no bf16). Attention goes
through torch SDPA (memory-efficient backend on sm_70); logits, losses and the
mixer's STFT run in fp32.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Vocabularies: the index order is part of the data contract with the
# analysis stage and the dataset builders.
# ---------------------------------------------------------------------------
SECTIONS = ("intro", "verse", "build", "drop", "break", "chorus", "outro", "unknown")
SHOT_TYPES = ("crowd", "drone", "stage_wide", "stage_close", "artist_close",
              "dj_booth", "lights_pyro", "other")
SOURCE_TYPES = ("phone", "drone", "pro_camera", "other")
VIDEO_TRANSITIONS = ("hard_cut", "generated_bridge", "dissolve", "flash",
                     "whip_pan", "zoom_blur", "glitch", "match_cut")
MIX_TECHNIQUES = ("eq_blend", "filter_sweep", "echo_out", "loop_roll",
                  "cut_on_drop", "acapella_over", "generated_bridge", "spinback")
MIX_LENGTHS_BARS = (1, 2, 4, 8, 16, 32)
STEMS = ("drums", "bass", "vocals", "other")
MIX_CONTROLS = ("gain", "eq_low", "eq_mid", "eq_high", "filter", "echo_send")
FX_CONTROLS = ("zoom_motion", "flash", "blur", "shake")
EVENT_KINDS = ("video_cut", "audio_transition", "audio_video_transition")

IGNORE = -100  # ignore index for categorical targets


@dataclass
class OmniMixConfig:
    d_model: int = 512
    n_heads: int = 8
    dropout: float = 0.1
    # planner
    n_planner_layers: int = 6
    music_window_beats: int = 64        # local self-attention window on the beat grid
    # coupler
    n_coupler_unimodal_layers: int = 2  # align-before-fuse: no cross-modal attention
    n_coupler_fused_layers: int = 2     # bidirectional audio<->video attention
    k_audio_queries: int = 8
    k_video_queries: int = 8
    d_embed: int = 256                  # contrastive embedding size
    curve_points: int = 64              # automation resolution over one transition
    eq_neutral: float = 26.0 / 32.0     # 0 dB on the mixer's (-26 dB, +6 dB) EQ scale
    # input feature sizes -- set from the chosen frozen encoders at load time
    music_feat_dim: int = 1024
    shot_feat_dim: int = 1152
    n_quality_feats: int = 6            # blur, shake, exposure, noise, aesthetic, VQA
    beats_per_bar: int = 4
    bars_per_phrase: int = 8
    n_keys: int = 25                    # 24 keys (Camelot wheel) + unknown


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class MHA(nn.Module):
    """Multi-head attention on torch SDPA with a learned, always-visible null key.

    ``allow``: bool (B, Lq, Lk); True = query may attend to key. The null key is
    prepended internally, so every query row sees at least one key: padded rows
    and empty availability sets never produce NaNs.
    """

    def __init__(self, d_q: int, d_kv: Optional[int] = None, n_heads: int = 8,
                 dropout: float = 0.0):
        super().__init__()
        d_kv = d_kv or d_q
        assert d_q % n_heads == 0, "d_q must be divisible by n_heads"
        self.h, self.dh, self.p = n_heads, d_q // n_heads, dropout
        self.q = nn.Linear(d_q, d_q)
        self.k = nn.Linear(d_kv, d_q)
        self.v = nn.Linear(d_kv, d_q)
        self.o = nn.Linear(d_q, d_q)
        self.null = nn.Parameter(torch.zeros(1, 1, d_kv))

    def forward(self, x: torch.Tensor, ctx: Optional[torch.Tensor] = None,
                allow: Optional[torch.Tensor] = None) -> torch.Tensor:
        ctx = x if ctx is None else ctx
        B, Lq, _ = x.shape
        ctx = torch.cat([self.null.expand(B, 1, -1).to(ctx.dtype), ctx], 1)
        Lk = ctx.shape[1]
        q = self.q(x).view(B, Lq, self.h, self.dh).transpose(1, 2)
        k = self.k(ctx).view(B, Lk, self.h, self.dh).transpose(1, 2)
        v = self.v(ctx).view(B, Lk, self.h, self.dh).transpose(1, 2)
        mask = None
        if allow is not None:
            mask = torch.cat([allow.new_ones(B, Lq, 1), allow], -1)[:, None]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        return self.o(out.transpose(1, 2).reshape(B, Lq, -1))


class FFN(nn.Module):
    """Pre-norm feed-forward; returns the residual increment."""

    def __init__(self, d: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, mult * d), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(mult * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FourierFeatures(nn.Module):
    """Continuous time (seconds or beats) -> d_out via log-spaced sinusoids."""

    def __init__(self, d_out: int, n_freqs: int = 16, min_period: float = 0.05,
                 max_period: float = 600.0):
        super().__init__()
        periods = torch.logspace(math.log10(min_period), math.log10(max_period), n_freqs)
        self.register_buffer("omega", 2 * math.pi / periods, persistent=False)
        self.proj = nn.Linear(2 * n_freqs, d_out)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        ang = t.float()[..., None] * self.omega
        return self.proj(torch.cat([ang.sin(), ang.cos()], -1))


# ---------------------------------------------------------------------------
# Tokenizers
# ---------------------------------------------------------------------------
class MusicTokenizer(nn.Module):
    """Per-beat music features -> music tokens (B, Nb, d).

    Expected keys (all (B, Nb) unless noted):
      feat (B, Nb, music_feat_dim)  frozen music-encoder embedding pooled per beat
      section, key, beat_in_bar, bar_in_phrase   long
      log_bpm                       log(bpm / 120)
      energy (B, Nb, 3)             RMS, onset strength, spectral centroid (normalised)
      time_sec                      position on the OUTPUT timeline
      track_id, src_time_sec        master track and position inside it (for availability)
      valid                         bool padding mask
    """

    def __init__(self, cfg: OmniMixConfig):
        super().__init__()
        d = cfg.d_model
        self.feat = nn.Sequential(nn.LayerNorm(cfg.music_feat_dim), nn.Linear(cfg.music_feat_dim, d))
        self.section = nn.Embedding(len(SECTIONS), d)
        self.key = nn.Embedding(cfg.n_keys, d)
        self.beat_in_bar = nn.Embedding(cfg.beats_per_bar, d)
        self.bar_in_phrase = nn.Embedding(cfg.bars_per_phrase, d)
        self.scalars = nn.Linear(4, d)
        self.time = FourierFeatures(d)
        self.norm = nn.LayerNorm(d)

    def forward(self, m: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = (self.feat(m["feat"]) + self.section(m["section"]) + self.key(m["key"])
             + self.beat_in_bar(m["beat_in_bar"]) + self.bar_in_phrase(m["bar_in_phrase"])
             + self.scalars(torch.cat([m["log_bpm"][..., None], m["energy"]], -1))
             + self.time(m["time_sec"]))
        return self.norm(x)


class ShotTokenizer(nn.Module):
    """Per-segment candidate-shot features -> shot tokens (B, Ns, d).

    Expected keys (all (B, Ns) unless noted):
      feat (B, Ns, shot_feat_dim)   frozen video-encoder / VLM embedding of the segment
      shot_type, source_type        long (SHOT_TYPES, SOURCE_TYPES)
      quality (B, Ns, n_quality_feats), motion (B, Ns, 2), artist_visible  float
      anchored                      bool: synced to a master position (performance moment)
                                    vs free B-roll that may be placed anywhere
      track_id, t_start, t_end      master track and span inside it (anchored clips only)
      valid                         bool padding mask
    """

    def __init__(self, cfg: OmniMixConfig):
        super().__init__()
        d = cfg.d_model
        self.feat = nn.Sequential(nn.LayerNorm(cfg.shot_feat_dim), nn.Linear(cfg.shot_feat_dim, d))
        self.shot_type = nn.Embedding(len(SHOT_TYPES), d)
        self.source_type = nn.Embedding(len(SOURCE_TYPES), d)
        self.scalars = nn.Linear(cfg.n_quality_feats + 4, d)
        self.time = FourierFeatures(d)
        self.norm = nn.LayerNorm(d)

    def forward(self, s: Dict[str, torch.Tensor]) -> torch.Tensor:
        anchored = s["anchored"].float()
        t_mid = 0.5 * (s["t_start"] + s["t_end"]) * anchored
        sc = torch.cat([s["quality"], s["motion"], s["artist_visible"][..., None],
                        anchored[..., None]], -1)
        x = (self.feat(s["feat"]) + self.shot_type(s["shot_type"])
             + self.source_type(s["source_type"]) + self.scalars(sc)
             + self.time(t_mid) * anchored[..., None])
        return self.norm(x)


def shot_availability(music: Dict[str, torch.Tensor], shots: Dict[str, torch.Tensor]) -> torch.Tensor:
    """(B, Nb, Ns) bool: shot j may be on screen at beat i.

    Anchored shots only where the beat's master position lies inside the shot's
    synced span; free shots (B-roll) everywhere.
    """
    tm = music["src_time_sec"][:, :, None]
    same_track = music["track_id"][:, :, None] == shots["track_id"][:, None, :]
    inside = (tm >= shots["t_start"][:, None, :]) & (tm < shots["t_end"][:, None, :])
    anchored = shots["anchored"][:, None, :]
    avail = torch.where(anchored, same_track & inside, torch.ones_like(inside))
    return avail & music["valid"][:, :, None] & shots["valid"][:, None, :]


# ---------------------------------------------------------------------------
# Edit-and-mix planner
# ---------------------------------------------------------------------------
class CoAttentionBlock(nn.Module):
    """Two-stream block: self-attention per stream + bidirectional cross-attention.

    music <- shots attends only to shots available at that beat;
    shots <- music attends only to the beats where the shot is available.
    """

    def __init__(self, d: int, h: int, dropout: float):
        super().__init__()
        self.ln = nn.ModuleDict({k: nn.LayerNorm(d) for k in ("m1", "s1", "m2", "s2")})
        self.sa_m, self.sa_s = MHA(d, d, h, dropout), MHA(d, d, h, dropout)
        self.ca_m, self.ca_s = MHA(d, d, h, dropout), MHA(d, d, h, dropout)
        self.ffn_m, self.ffn_s = FFN(d, dropout=dropout), FFN(d, dropout=dropout)

    def forward(self, m, s, m_self, s_self, m2s, s2m):
        m = m + self.sa_m(self.ln["m1"](m), allow=m_self)
        s = s + self.sa_s(self.ln["s1"](s), allow=s_self)
        mn, sn = self.ln["m2"](m), self.ln["s2"](s)
        m = m + self.ca_m(mn, sn, allow=m2s)
        s = s + self.ca_s(sn, mn, allow=s2m)
        return m + self.ffn_m(m), s + self.ffn_s(s)


class EditMixPlanner(nn.Module):
    """Beat-synchronous edit-and-mix planner.

    Heads (per beat i of the output timeline):
      cut_logits (B, Nb)              cut on this beat
      shot_logits (B, Nb, Ns)         pointer over candidate shots (masked by availability);
                                      a one-pass candidate scorer, the in-house counterpart
                                      of a VLX-Decide-style scorer
      vtrans_logits (B, Nb, n_vtrans) transition type if a cut happens here
      highlight_logits (B, Nb)        keep this beat in a 1-5 min highlight mix
      cue_logits (B, Nb, 2)           [cue-in, cue-out] point for DJ transitions
    """

    def __init__(self, cfg: OmniMixConfig):
        super().__init__()
        self.cfg = cfg
        d, h, p = cfg.d_model, cfg.n_heads, cfg.dropout
        self.music_tok, self.shot_tok = MusicTokenizer(cfg), ShotTokenizer(cfg)
        self.blocks = nn.ModuleList([CoAttentionBlock(d, h, p) for _ in range(cfg.n_planner_layers)])
        self.ln_m, self.ln_s = nn.LayerNorm(d), nn.LayerNorm(d)
        self.cut_head = nn.Linear(d, 1)
        self.highlight_head = nn.Linear(d, 1)
        self.cue_head = nn.Linear(d, 2)
        self.vtrans_head = nn.Linear(d, len(VIDEO_TRANSITIONS))
        self.ptr_q, self.ptr_k = nn.Linear(d, d), nn.Linear(d, d)
        self.ptr_bias = nn.Linear(d, 1)  # per-shot prior (quality, artist visibility...)

    def forward(self, music: Dict[str, torch.Tensor], shots: Dict[str, torch.Tensor]):
        m, s = self.music_tok(music), self.shot_tok(shots)
        avail = shot_availability(music, shots)
        Nb, Ns = m.shape[1], s.shape[1]
        idx = torch.arange(Nb, device=m.device)
        band = (idx[:, None] - idx[None, :]).abs() <= self.cfg.music_window_beats
        m_self = band[None] & music["valid"][:, None, :]
        s_self = shots["valid"][:, None, :].expand(-1, Ns, -1)
        s2m = avail.transpose(1, 2)
        for blk in self.blocks:
            m, s = blk(m, s, m_self, s_self, avail, s2m)
        m, s = self.ln_m(m), self.ln_s(s)
        scale = 1.0 / math.sqrt(m.shape[-1])
        shot_logits = (torch.einsum("bid,bjd->bij", self.ptr_q(m), self.ptr_k(s)) * scale
                       + self.ptr_bias(s).transpose(1, 2)).float().masked_fill(~avail, -1e4)
        return {
            "music_tokens": m, "shot_tokens": s, "avail": avail,
            "cut_logits": self.cut_head(m).squeeze(-1).float(),
            "highlight_logits": self.highlight_head(m).squeeze(-1).float(),
            "cue_logits": self.cue_head(m).float(),
            "vtrans_logits": self.vtrans_head(m).float(),
            "shot_logits": shot_logits,
        }


@torch.no_grad()
def decode_edit(out: Dict[str, torch.Tensor], beat_valid: torch.Tensor, min_beats: int = 2,
                max_beats: int = 16, cut_threshold: float = 0.5) -> List[List[Tuple[int, int, int, int]]]:
    """Greedy beat-synchronous decoding -> per sample [(start_beat, end_beat, shot, transition_out)].

    transition_out indexes VIDEO_TRANSITIONS (-1 for the last segment). Cuts land on
    beats by construction; min/max shot length in beats are hard constraints.
    """
    res = []
    B = out["cut_logits"].shape[0]
    for b in range(B):
        nb = int(beat_valid[b].sum())
        p_cut = out["cut_logits"][b, :nb].sigmoid()
        logits = out["shot_logits"][b, :nb]
        avail = out["avail"][b, :nb]
        start, cur, segs = 0, int(logits[0].argmax()), []
        for i in range(1, nb):
            length = i - start
            forced = not bool(avail[i, cur])
            if (p_cut[i] > cut_threshold and length >= min_beats) or length >= max_beats or forced:
                sc = logits[i].clone()
                sc[cur] = -1e4
                nxt = int(sc.argmax())
                if sc[nxt] > -1e4 + 1:  # an alternative exists
                    segs.append((start, i, cur, int(out["vtrans_logits"][b, i].argmax())))
                    start, cur = i, nxt
        segs.append((start, nb, cur, -1))
        res.append(segs)
    return res


# ---------------------------------------------------------------------------
# Transition coupler
# ---------------------------------------------------------------------------
def _template_automation(P: int, eq_neutral: float) -> torch.Tensor:
    """DJ prior for (2 decks, stems, controls, P): equal-power crossfade, neutral EQ,
    filter off, almost no echo. The coupler predicts residual logits around it."""
    t = torch.linspace(0, 1, P)
    tpl = torch.zeros(2, len(STEMS), len(MIX_CONTROLS), P)
    tpl[0, :, 0] = torch.cos(0.5 * math.pi * t)
    tpl[1, :, 0] = torch.sin(0.5 * math.pi * t)
    tpl[:, :, 1:4] = eq_neutral
    tpl[:, :, 4] = 0.5
    tpl[:, :, 5] = 0.0
    return torch.logit(tpl.clamp(1e-3, 1 - 1e-3))


class CouplerBlock(nn.Module):
    """Audio-query and video-query streams; with ``fuse`` they also attend to each other."""

    def __init__(self, d: int, h: int, dropout: float, fuse: bool):
        super().__init__()
        self.fuse = fuse
        self.ln = nn.ModuleDict({k: nn.LayerNorm(d) for k in ("a1", "v1", "a2", "v2", "ca", "cv", "a3", "v3")})
        self.sa_a, self.sa_v = MHA(d, d, h, dropout), MHA(d, d, h, dropout)
        self.ctx_a, self.ctx_v = MHA(d, d, h, dropout), MHA(d, d, h, dropout)
        if fuse:
            self.a_from_v, self.v_from_a = MHA(d, d, h, dropout), MHA(d, d, h, dropout)
        self.ffn_a, self.ffn_v = FFN(d, dropout=dropout), FFN(d, dropout=dropout)

    def forward(self, qa, qv, ca, ca_valid, cv, cv_valid):
        qa = qa + self.sa_a(self.ln["a1"](qa))
        qv = qv + self.sa_v(self.ln["v1"](qv))
        qa = qa + self.ctx_a(self.ln["a2"](qa), self.ln["ca"](ca),
                             allow=ca_valid[:, None, :].expand(-1, qa.shape[1], -1))
        qv = qv + self.ctx_v(self.ln["v2"](qv), self.ln["cv"](cv),
                             allow=cv_valid[:, None, :].expand(-1, qv.shape[1], -1))
        if self.fuse:
            na, nv = self.ln["a3"](qa), self.ln["v3"](qv)
            qa = qa + self.a_from_v(na, nv)
            qv = qv + self.v_from_a(nv, na)
        return qa + self.ffn_a(qa), qv + self.ffn_v(qv)


class TransitionCoupler(nn.Module):
    """Per-transition audio/video coupling (align before fuse).

    Input ``ev`` (E transition events per sample):
      audio_ctx (B, E, Wa, d)      music tokens around the out-cue of deck A and the in-cue of deck B
      audio_side (B, E, Wa)        0 = outgoing (A), 1 = incoming (B)
      audio_rel_beat (B, E, Wa)    beat offset from the transition centre
      audio_valid (B, E, Wa)       bool
      video_ctx (B, E, Wv, d)      outgoing/incoming shot tokens + boundary-frame tokens
      video_side, video_rel_time, video_valid   as above (time in beats)
      kind (B, E)                  EVENT_KINDS index
    Output:
      audio_tokens (B, E, Ka, d), video_tokens (B, E, Kv, d) -> generator adapters
      z_audio, z_video (B, E, d_embed)   unimodal embeddings for the contrastive loss
      technique_logits, length_logits    DJ technique and length (bars)
      automation (B, E, 2, S, C, P)      deck x stem x control curves in [0, 1]
      fx_curves (B, E, n_fx, P)          visual-effect curves (also drive classic transitions)
      impact_logits (B, E, P)            shared "when the hit lands" curve
      vtrans_logits (B, E, n_vtrans)     visual transition type for this event
    """

    def __init__(self, cfg: OmniMixConfig):
        super().__init__()
        self.cfg = cfg
        d, h, p, P = cfg.d_model, cfg.n_heads, cfg.dropout, cfg.curve_points
        self.qa = nn.Parameter(torch.randn(cfg.k_audio_queries, d) * 0.02)
        self.qv = nn.Parameter(torch.randn(cfg.k_video_queries, d) * 0.02)
        self.kind = nn.Embedding(len(EVENT_KINDS), d)
        self.side = nn.Embedding(2, d)
        self.rel = FourierFeatures(d, n_freqs=8, min_period=0.5, max_period=128.0)
        self.uni = nn.ModuleList([CouplerBlock(d, h, p, fuse=False) for _ in range(cfg.n_coupler_unimodal_layers)])
        self.fused = nn.ModuleList([CouplerBlock(d, h, p, fuse=True) for _ in range(cfg.n_coupler_fused_layers)])
        self.ln_za, self.ln_zv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.za, self.zv = nn.Linear(d, cfg.d_embed), nn.Linear(d, cfg.d_embed)
        self.ln_a, self.ln_v = nn.LayerNorm(d), nn.LayerNorm(d)
        self.technique = nn.Linear(d, len(MIX_TECHNIQUES))
        self.length = nn.Linear(d, len(MIX_LENGTHS_BARS))
        n_auto = 2 * len(STEMS) * len(MIX_CONTROLS) * P
        self.automation = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_auto))
        nn.init.zeros_(self.automation[-1].weight)
        nn.init.zeros_(self.automation[-1].bias)  # starts exactly at the DJ template
        self.register_buffer("auto_tpl", _template_automation(P, cfg.eq_neutral), persistent=False)
        self.fx = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, len(FX_CONTROLS) * P))
        self.impact = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, P))
        self.vtrans = nn.Linear(d, len(VIDEO_TRANSITIONS))

    def forward(self, ev: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        B, E = ev["kind"].shape
        d, P = self.cfg.d_model, self.cfg.curve_points
        fl = lambda x: x.flatten(0, 1)
        ca = fl(ev["audio_ctx"]) + self.side(fl(ev["audio_side"])) + self.rel(fl(ev["audio_rel_beat"]))
        cv = fl(ev["video_ctx"]) + self.side(fl(ev["video_side"])) + self.rel(fl(ev["video_rel_time"]))
        av, vv = fl(ev["audio_valid"]), fl(ev["video_valid"])
        kind = self.kind(fl(ev["kind"]))[:, None]
        qa = self.qa[None].expand(B * E, -1, -1) + kind
        qv = self.qv[None].expand(B * E, -1, -1) + kind
        for blk in self.uni:
            qa, qv = blk(qa, qv, ca, av, cv, vv)
        z_a = F.normalize(self.za(self.ln_za(qa).mean(1)).float(), dim=-1)
        z_v = F.normalize(self.zv(self.ln_zv(qv).mean(1)).float(), dim=-1)
        for blk in self.fused:
            qa, qv = blk(qa, qv, ca, av, cv, vv)
        qa, qv = self.ln_a(qa), self.ln_v(qv)
        pa, pv = qa.mean(1), qv.mean(1)
        auto = torch.sigmoid(self.auto_tpl.flatten()[None] + self.automation(pa).float())
        return {
            "audio_tokens": qa.view(B, E, -1, d), "video_tokens": qv.view(B, E, -1, d),
            "z_audio": z_a.view(B, E, -1), "z_video": z_v.view(B, E, -1),
            "technique_logits": self.technique(pa).float().view(B, E, -1),
            "length_logits": self.length(pa).float().view(B, E, -1),
            "automation": auto.view(B, E, 2, len(STEMS), len(MIX_CONTROLS), P),
            "fx_curves": torch.sigmoid(self.fx(pv).float()).view(B, E, len(FX_CONTROLS), P),
            "impact_logits": self.impact(torch.cat([pa, pv], -1)).float().view(B, E, P),
            "vtrans_logits": self.vtrans(pv).float().view(B, E, -1),
        }


def gather_windows(tokens: torch.Tensor, centers: torch.Tensor, half_width: int,
                   valid: Optional[torch.Tensor] = None):
    """tokens (B, N, d), centers (B, E) beat indices ->
    windows (B, E, 2h, d), rel_beat (B, E, 2h), ok (B, E, 2h)."""
    B, N, d = tokens.shape
    E = centers.shape[1]
    offs = torch.arange(-half_width, half_width, device=tokens.device)
    idx = centers[..., None] + offs
    ok = (idx >= 0) & (idx < N)
    idc = idx.clamp(0, N - 1)
    win = torch.gather(tokens[:, None].expand(B, E, N, d), 2, idc[..., None].expand(B, E, -1, d))
    if valid is not None:
        ok = ok & torch.gather(valid[:, None].expand(B, E, N), 2, idc)
    return win, offs.float().expand(B, E, -1).clone(), ok


# ---------------------------------------------------------------------------
# Generator adapters
# ---------------------------------------------------------------------------
class GatedCrossAttnAdapter(nn.Module):
    """h <- h + tanh(g) * Up(Attn(Down(LN(h)), Proj(cond))), with g = 0 at init.

    Bottleneck cross-attention placed after a frozen (optionally LoRA-tuned) DiT
    block of the video- or audio-bridge generator. Attention runs in ``d_inner``
    (default 512), so the adapter costs ~2*d_host*d_inner + 4*d_inner^2 parameters
    per block instead of 4*d_host^2. At init the host model is unchanged, so
    training starts from pre-trained behaviour (Flamingo-style tanh gating).

    Temporal locality (optional): give q_time (B, Lq) and k_time (B, Lk) in the
    same unit and ``window``; a host token at time t then sees only conditioning
    tokens within +-window (video tokens of latent frame t attend to the music
    tokens around t -> beat-synchronous motion).
    """

    def __init__(self, d_host: int, d_cond: int, d_inner: int = 512, n_heads: int = 8,
                 window: Optional[float] = None):
        super().__init__()
        self.norm = nn.LayerNorm(d_host, elementwise_affine=False)
        self.down = nn.Linear(d_host, d_inner)
        self.proj = nn.Sequential(nn.LayerNorm(d_cond), nn.Linear(d_cond, d_inner))
        self.attn = MHA(d_inner, d_inner, n_heads)
        self.up = nn.Linear(d_inner, d_host)
        self.gate = nn.Parameter(torch.zeros(1))
        self.window = window

    def forward(self, h: torch.Tensor, cond: torch.Tensor, cond_valid: Optional[torch.Tensor] = None,
                q_time: Optional[torch.Tensor] = None, k_time: Optional[torch.Tensor] = None) -> torch.Tensor:
        c = self.proj(cond)
        B, Lq, Lk = h.shape[0], h.shape[1], c.shape[1]
        allow = None
        if cond_valid is not None:
            allow = cond_valid[:, None, :].expand(B, Lq, Lk)
        if self.window is not None and q_time is not None and k_time is not None:
            local = (q_time[:, :, None] - k_time[:, None, :]).abs() <= self.window
            allow = local if allow is None else (allow & local)
        upd = self.up(self.attn(self.down(self.norm(h)), c, allow=allow))
        return h + torch.tanh(self.gate).to(h.dtype) * upd


# Host-backbone shapes for the chosen generators. Wan2.2-TI2V-5B block config as used by the
# training-stack estimator (d=3072, 30 blocks, 24 heads); Wan2.1-1.3B (d=1536, 30 blocks, 12 heads).
# Verify against the checkpoint's config.json at load time; ACE-Step 1.5 is filled in the same way.
HOST_BACKBONES = {
    "wan2.2-fun-5b-inp": dict(d_host=3072, n_blocks=30),
    "wan2.1-vace-1.3b": dict(d_host=1536, n_blocks=30),
}


def build_bridge_adapters(d_host: int, n_blocks: int, d_cond: int = 512, every: int = 2,
                          d_inner: int = 512, n_heads: int = 8, window: Optional[float] = None):
    """One GatedCrossAttnAdapter after every ``every``-th host block.

    Returns (block_indices, nn.ModuleList). For Wan2.2-Fun-5B-InP (d_host=3072, 30 blocks,
    every=2) this is 15 adapters; pass the matching host blocks to ``attach_adapters``.
    """
    idx = list(range(every - 1, n_blocks, every))
    return idx, nn.ModuleList([GatedCrossAttnAdapter(d_host, d_cond, d_inner, n_heads, window) for _ in idx])


def attach_adapters(blocks: Sequence[nn.Module], adapters: Sequence[nn.Module],
                    get_cond: Callable[[], Dict[str, torch.Tensor]]):
    """Forward hooks: adapter i post-processes the hidden states returned by blocks[i].

    ``get_cond()`` returns the adapter kwargs (cond, cond_valid, q_time, k_time) for
    the current sampling call. Tuple outputs: element 0 is treated as hidden states.
    Returns the hook handles (call .remove() to detach).
    """
    handles = []
    for blk, ad in zip(blocks, adapters):
        def hook(mod, inp, out, ad=ad):
            if isinstance(out, tuple):
                return (ad(out[0], **get_cond()),) + tuple(out[1:])
            return ad(out, **get_cond())
        handles.append(blk.register_forward_hook(hook))
    return handles


# ---------------------------------------------------------------------------
# Differentiable DJ mixer
# ---------------------------------------------------------------------------
class DifferentiableDJMixer(nn.Module):
    """Two-deck, multi-stem DJ mixer in the STFT domain, differentiable in every control.

    stems_a, stems_b : (B, S, T) audio of the outgoing / incoming deck over the
                       transition window, already beat-aligned by the DSP stage
    automation       : (B, 2, S, C, P) in [0, 1]; C follows MIX_CONTROLS
    Mapping: gain linear; EQ bands 0..1 -> eq_db_range (0 dB at cfg.eq_neutral);
    filter bipolar (0.5 = off, <0.5 low-pass sweeps down, >0.5 high-pass sweeps up);
    echo_send feeds a beat-synchronous feedback delay (needs beat_sec).
    Runs in fp32 regardless of autocast.
    """

    def __init__(self, sample_rate: int = 44100, n_fft: int = 2048, hop: int = 512,
                 low_hz: float = 200.0, high_hz: float = 2500.0,
                 eq_db_range: Tuple[float, float] = (-26.0, 6.0), sharpness: float = 6.0,
                 echo_feedback: float = 0.5, echo_taps: int = 3):
        super().__init__()
        self.sr, self.n_fft, self.hop = sample_rate, n_fft, hop
        self.eq_lo, self.eq_hi = eq_db_range
        self.sharp, self.fb, self.taps = sharpness, echo_feedback, echo_taps
        f = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1).clamp_min(10.0)
        logf = f.log()
        w_low = torch.sigmoid(-sharpness * (logf - math.log(low_hz)))
        w_high = torch.sigmoid(sharpness * (logf - math.log(high_hz)))
        w_mid = (1 - w_low - w_high).clamp_min(0)
        self.register_buffer("logf", logf, persistent=False)
        self.register_buffer("bands", torch.stack([w_low, w_mid, w_high]), persistent=False)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        # sweep range extends one e-fold beyond the audible band so "off" is transparent
        self.log_fmin = math.log(20.0) - 1.0
        self.log_fmax = math.log(sample_rate / 2) + 1.0

    @property
    def eq_neutral(self) -> float:
        return (0.0 - self.eq_lo) / (self.eq_hi - self.eq_lo)

    def forward(self, stems_a: torch.Tensor, stems_b: torch.Tensor, automation: torch.Tensor,
                beat_sec: Optional[float] = None) -> torch.Tensor:
        with torch.autocast(device_type=stems_a.device.type, enabled=False):
            x = torch.stack([stems_a, stems_b], 1).float()          # (B, 2, S, T)
            B, D, S, T = x.shape
            X = torch.stft(x.reshape(B * D * S, T), self.n_fft, self.hop,
                           window=self.window, return_complex=True)
            Fq, N = X.shape[-2:]
            X = X.view(B, D, S, Fq, N)
            P = automation.shape[-1]
            ctrl = F.interpolate(automation.float().reshape(B * D * S, -1, P), size=N,
                                 mode="linear", align_corners=True).view(B, D, S, -1, N)
            gain = ctrl[:, :, :, 0]
            eq_db = self.eq_lo + (self.eq_hi - self.eq_lo) * ctrl[:, :, :, 1:4]
            eq = torch.einsum("bdscn,cf->bdsfn", torch.pow(10.0, eq_db / 20.0), self.bands)
            filt = ctrl[:, :, :, 4]
            span = self.log_fmax - self.log_fmin
            lp_cut = self.log_fmax - ((0.5 - filt) * 2).clamp(0, 1) * span
            hp_cut = self.log_fmin + ((filt - 0.5) * 2).clamp(0, 1) * span
            lf = self.logf[None, None, None, :, None]
            lp = torch.sigmoid(-self.sharp * (lf - lp_cut[:, :, :, None, :]))
            hp = torch.sigmoid(self.sharp * (lf - hp_cut[:, :, :, None, :]))
            Yd = gain[:, :, :, None, :] * eq * lp * hp * X           # (B, 2, S, F, N)
            Y = Yd.sum((1, 2))
            if beat_sec is not None and self.taps > 0:
                wet = (ctrl[:, :, :, 5][:, :, :, None, :] * Yd).sum((1, 2))
                dly = max(1, int(round(beat_sec * self.sr / self.hop)))
                for k in range(1, self.taps + 1):
                    sh = k * dly
                    if sh >= N:
                        break
                    Y = Y + (self.fb ** k) * torch.cat([wet.new_zeros(B, Fq, sh), wet[..., :N - sh]], -1)
            return torch.istft(Y, self.n_fft, self.hop, window=self.window, length=T)


# ---------------------------------------------------------------------------
# Losses and metrics
# ---------------------------------------------------------------------------
def _masked_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    logits, target = logits.reshape(-1, logits.shape[-1]), target.reshape(-1)
    if (target != IGNORE).any():
        return F.cross_entropy(logits, target, ignore_index=IGNORE)
    return logits.sum() * 0.0


def _masked_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                pos_weight: Optional[float] = None) -> torch.Tensor:
    pw = None if pos_weight is None else torch.tensor(pos_weight, device=logits.device)
    l = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none", pos_weight=pw)
    while mask.dim() < l.dim():
        mask = mask[..., None]
    mask = mask.float().expand_as(l)
    return (l * mask).sum() / mask.sum().clamp_min(1.0)


def planner_loss(out: Dict[str, torch.Tensor], tgt: Dict[str, torch.Tensor], beat_valid: torch.Tensor,
                 weights: Optional[Dict[str, float]] = None, cut_pos_weight: float = 3.0):
    """Targets (any subset): cut (B, Nb) {0,1}; shot (B, Nb) long or IGNORE; vtrans (B, Nb)
    long or IGNORE (only at cuts); highlight (B, Nb) float, NaN = unlabeled; cue (B, Nb, 2)."""
    w = {"cut": 1.0, "shot": 1.0, "vtrans": 0.5, "highlight": 0.5, "cue": 0.5, **(weights or {})}
    L = {}
    if "cut" in tgt:
        L["cut"] = _masked_bce(out["cut_logits"], tgt["cut"], beat_valid, cut_pos_weight)
    if "shot" in tgt:
        L["shot"] = _masked_ce(out["shot_logits"], tgt["shot"])
    if "vtrans" in tgt:
        L["vtrans"] = _masked_ce(out["vtrans_logits"], tgt["vtrans"])
    if "highlight" in tgt:
        hl = tgt["highlight"]
        L["highlight"] = _masked_bce(out["highlight_logits"], torch.nan_to_num(hl),
                                     beat_valid & ~torch.isnan(hl))
    if "cue" in tgt:
        L["cue"] = _masked_bce(out["cue_logits"], tgt["cue"], beat_valid)
    return sum(w[k] * v for k, v in L.items()), L


def info_nce(z_a: torch.Tensor, z_v: torch.Tensor, valid: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """Symmetric InfoNCE over all valid transition events in the batch (matched = same event)."""
    za, zv = z_a[valid], z_v[valid]
    if za.shape[0] < 2:
        return z_a.sum() * 0.0
    logits = za @ zv.t() / tau
    y = torch.arange(za.shape[0], device=za.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y))


def coupler_loss(out: Dict[str, torch.Tensor], tgt: Dict[str, torch.Tensor], valid: torch.Tensor,
                 weights: Optional[Dict[str, float]] = None, tau: float = 0.07):
    """valid (B, E) bool. Targets (any subset): technique, length, vtrans (B, E) long or IGNORE;
    automation (B, E, 2, S, C, P) with automation_mask (B, E) (synthetic mixes know the truth);
    fx (B, E, n_fx, P) with fx_mask; impact (B, E, P) in {0,1}."""
    w = {"technique": 1.0, "length": 0.5, "vtrans": 0.5, "automation": 5.0, "fx": 1.0,
         "impact": 1.0, "nce": 0.5, **(weights or {})}
    L = {"nce": info_nce(out["z_audio"], out["z_video"], valid, tau)}
    for k, o in (("technique", "technique_logits"), ("length", "length_logits"), ("vtrans", "vtrans_logits")):
        if k in tgt:
            L[k] = _masked_ce(out[o], tgt[k].masked_fill(~valid, IGNORE))
    if "automation" in tgt:
        m = (valid & tgt.get("automation_mask", valid)).float()
        err = (out["automation"] - tgt["automation"]).abs().flatten(2).mean(-1)
        L["automation"] = (err * m).sum() / m.sum().clamp_min(1.0)
    if "fx" in tgt:
        m = (valid & tgt.get("fx_mask", valid)).float()
        err = (out["fx_curves"] - tgt["fx"]).abs().flatten(2).mean(-1)
        L["fx"] = (err * m).sum() / m.sum().clamp_min(1.0)
    if "impact" in tgt:
        L["impact"] = _masked_bce(out["impact_logits"], tgt["impact"], valid)
    return sum(w[k] * v for k, v in L.items()), L


def mrstft_loss(y: torch.Tensor, target: torch.Tensor, ffts: Sequence[int] = (512, 1024, 2048)) -> torch.Tensor:
    """Multi-resolution STFT loss (spectral convergence + log-magnitude L1), fp32."""
    y, target = y.float(), target.float()
    total = y.new_zeros(())
    for n in ffts:
        win = torch.hann_window(n, device=y.device)
        Y = torch.stft(y, n, n // 4, window=win, return_complex=True).abs()
        Tt = torch.stft(target, n, n // 4, window=win, return_complex=True).abs()
        total = total + (Tt - Y).norm() / Tt.norm().clamp_min(1e-8)
        total = total + F.l1_loss(torch.log(Y + 1e-5), torch.log(Tt + 1e-5))
    return total / len(ffts)


def beat_hit_rate(cut_times, beat_times, tol: float = 0.07) -> float:
    """Fraction of cuts within +-tol seconds of a beat."""
    c = torch.as_tensor(cut_times, dtype=torch.float64)
    b = torch.as_tensor(beat_times, dtype=torch.float64)
    if c.numel() == 0 or b.numel() == 0:
        return float("nan")
    return ((c[:, None] - b[None, :]).abs().min(1).values <= tol).double().mean().item()


def impact_alignment_error(impact_times, downbeat_times) -> float:
    """Mean |t_visual_impact - nearest downbeat| in seconds."""
    a = torch.as_tensor(impact_times, dtype=torch.float64)
    b = torch.as_tensor(downbeat_times, dtype=torch.float64)
    if a.numel() == 0 or b.numel() == 0:
        return float("nan")
    return (a[:, None] - b[None, :]).abs().min(1).values.mean().item()


def count_params(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


__all__ = [
    "OmniMixConfig", "MHA", "FFN", "FourierFeatures", "MusicTokenizer", "ShotTokenizer",
    "shot_availability", "CoAttentionBlock", "EditMixPlanner", "decode_edit", "CouplerBlock",
    "TransitionCoupler", "gather_windows", "GatedCrossAttnAdapter", "attach_adapters",
    "HOST_BACKBONES", "build_bridge_adapters",
    "DifferentiableDJMixer", "planner_loss", "coupler_loss", "info_nce", "mrstft_loss",
    "beat_hit_rate", "impact_alignment_error", "count_params",
    "SECTIONS", "SHOT_TYPES", "SOURCE_TYPES", "VIDEO_TRANSITIONS", "MIX_TECHNIQUES",
    "MIX_LENGTHS_BARS", "STEMS", "MIX_CONTROLS", "FX_CONTROLS", "EVENT_KINDS", "IGNORE",
]
