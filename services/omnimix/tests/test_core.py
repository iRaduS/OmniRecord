"""CPU smoke test for omnimix_core.py (tiny dimensions).

Checks: output shapes and finiteness, availability masking, beat-synchronous
decoding, gradient flow planner -> coupler, DJ-template initialisation of the
automation head, zero-init identity and temporal locality of the generator
adapters, mixer reconstruction, mixer differentiability (inverse estimation of
automation from audio), metrics, an fp16-autocast forward, and parameter counts
for the default configuration. Run:  python test_omnimix_core.py
"""
import math
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # works under PYTHONSAFEPATH=1
from omnimix.core import (EVENT_KINDS, FX_CONTROLS, IGNORE, MIX_CONTROLS, MIX_LENGTHS_BARS,
                          MIX_TECHNIQUES, SECTIONS, SHOT_TYPES, SOURCE_TYPES, STEMS,
                          VIDEO_TRANSITIONS, DifferentiableDJMixer, EditMixPlanner,
                          GatedCrossAttnAdapter, OmniMixConfig, TransitionCoupler,
                          attach_adapters, beat_hit_rate, count_params, coupler_loss,
                          decode_edit, gather_windows, impact_alignment_error, mrstft_loss,
                          planner_loss)

torch.manual_seed(0)
RESULTS = {}


def check(name, cond, detail=""):
    RESULTS[name] = bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}".rstrip())


t_start = time.time()
cfg = OmniMixConfig(d_model=64, n_heads=4, dropout=0.0, n_planner_layers=2, music_window_beats=16,
                    n_coupler_unimodal_layers=1, n_coupler_fused_layers=1, k_audio_queries=4,
                    k_video_queries=4, d_embed=32, curve_points=16, music_feat_dim=32,
                    shot_feat_dim=48)
B, Nb, Ns, bpm = 2, 96, 10, 128.0
beat = 60.0 / bpm
half = Nb // 2
ar = torch.arange(Nb)

# ---- synthetic batch: 2 master tracks of 48 beats each on the output timeline
music = {
    "feat": torch.randn(B, Nb, cfg.music_feat_dim),
    "section": torch.randint(0, len(SECTIONS), (B, Nb)),
    "key": torch.randint(0, cfg.n_keys, (B, Nb)),
    "beat_in_bar": (ar % cfg.beats_per_bar).expand(B, Nb).clone(),
    "bar_in_phrase": ((ar // cfg.beats_per_bar) % cfg.bars_per_phrase).expand(B, Nb).clone(),
    "log_bpm": torch.full((B, Nb), math.log(bpm / 120.0)),
    "energy": torch.rand(B, Nb, 3),
    "time_sec": (ar * beat).expand(B, Nb).clone(),
    "track_id": (ar >= half).long().expand(B, Nb).clone(),
    "src_time_sec": (30.0 + (ar % half) * beat).expand(B, Nb).clone(),
    "valid": torch.ones(B, Nb, dtype=torch.bool),
}
music["valid"][1, -10:] = False                      # padding in sample 1
anchored = torch.zeros(B, Ns, dtype=torch.bool)
anchored[:, :6] = True                               # shots 0-5 synced, 6-9 free B-roll
track = torch.full((B, Ns), -1, dtype=torch.long)
track[:, :3], track[:, 3:6] = 0, 1
t0 = 30.0 + torch.rand(B, Ns) * half * beat * 0.6
shots = {
    "feat": torch.randn(B, Ns, cfg.shot_feat_dim),
    "shot_type": torch.randint(0, len(SHOT_TYPES), (B, Ns)),
    "source_type": torch.randint(0, len(SOURCE_TYPES), (B, Ns)),
    "quality": torch.rand(B, Ns, cfg.n_quality_feats),
    "motion": torch.rand(B, Ns, 2),
    "artist_visible": torch.rand(B, Ns),
    "anchored": anchored, "track_id": track, "t_start": t0, "t_end": t0 + 8.0,
    "valid": torch.ones(B, Ns, dtype=torch.bool),
}
shots["valid"][1, -1] = False                        # padded shot in sample 1

# ---- planner
planner = EditMixPlanner(cfg)
out = planner(music, shots)
check("planner shapes",
      out["cut_logits"].shape == (B, Nb) and out["shot_logits"].shape == (B, Nb, Ns)
      and out["vtrans_logits"].shape == (B, Nb, len(VIDEO_TRANSITIONS))
      and out["cue_logits"].shape == (B, Nb, 2) and out["music_tokens"].shape == (B, Nb, cfg.d_model))
check("planner outputs finite", all(torch.isfinite(out[k]).all() for k in
                                     ("cut_logits", "shot_logits", "vtrans_logits", "music_tokens", "shot_tokens")))
av = out["avail"]
check("free shots available on every valid beat", bool(av[0, :, 6:].all()) and bool(av[1, :-10, 6:8].all()))
b, j = 0, 1
tm = music["src_time_sec"][b]
expect = (music["track_id"][b] == track[b, j]) & (tm >= t0[b, j]) & (tm < t0[b, j] + 8.0)
check("anchored shot availability matches synced span", bool((av[b, :, j] == expect).all()),
      f"(shot {j}: {int(expect.sum())} beats)")
check("padded beats and padded shot never available", (not av[1, -10:].any()) and (not av[1, :, -1].any()))
check("unavailable shots masked to -1e4", bool((out["shot_logits"][~av] == -1e4).all()))

# planner targets
cut = (torch.rand(B, Nb) < 0.2).float()
shot_t = torch.full((B, Nb), IGNORE, dtype=torch.long)
for bb in range(B):
    for i in range(Nb):
        ch = av[bb, i].nonzero().flatten()
        if len(ch):
            shot_t[bb, i] = ch[torch.randint(len(ch), (1,))]
vtr = torch.where(cut.bool(), torch.randint(0, len(VIDEO_TRANSITIONS), (B, Nb)),
                  torch.full((B, Nb), IGNORE, dtype=torch.long))
hl = torch.rand(B, Nb)
hl[0, :10] = float("nan")
ptgt = {"cut": cut, "shot": shot_t, "vtrans": vtr, "highlight": hl,
        "cue": (torch.rand(B, Nb, 2) < 0.05).float()}
p_total, p_parts = planner_loss(out, ptgt, music["valid"])
check("planner loss finite", torch.isfinite(p_total).item(),
      "(" + ", ".join(f"{k}={v.item():.3f}" for k, v in p_parts.items()) + ")")

# beat-synchronous decoding
segs = decode_edit(out, music["valid"], min_beats=2, max_beats=16)
ok_cover, ok_avail, ok_len = True, True, True
for bb, ss in enumerate(segs):
    nb = int(music["valid"][bb].sum())
    ok_cover &= ss[0][0] == 0 and ss[-1][1] == nb and all(ss[k][1] == ss[k + 1][0] for k in range(len(ss) - 1))
    ok_avail &= all(bool(av[bb, s0, sh]) for s0, s1, sh, _ in ss)
    ok_len &= all((s1 - s0) <= 16 for s0, s1, _, _ in ss)
check("decoded segments tile the timeline", ok_cover, f"(segments per sample: {[len(s) for s in segs]})")
check("decoded shots available at segment start", ok_avail)
check("decoded segments respect max length", ok_len)

# ---- coupler on windows gathered from planner tokens (gradient flows back)
E, hw = 3, 8
m_tok, s_tok, d = out["music_tokens"], out["shot_tokens"], cfg.d_model
cen_a = torch.tensor([[20, 40, 60], [10, 30, 70]])
cen_b = cen_a + 8
wa, ra, oka = gather_windows(m_tok, cen_a, hw, music["valid"])
wb, rb, okb = gather_windows(m_tok, cen_b, hw, music["valid"])
out_shot = torch.randint(0, Ns - 1, (B, E))
in_shot = torch.randint(0, Ns - 1, (B, E))
g = lambda idx: torch.gather(s_tok, 1, idx[..., None].expand(-1, -1, d))
frames = torch.randn(B, E, 8, d)                     # boundary-frame tokens (projected)
side_v = torch.tensor([0, 1] + [0] * 4 + [1] * 4)
rel_v = torch.cat([torch.tensor([-0.5, 0.5]), torch.linspace(-2, -0.25, 4), torch.linspace(0.25, 2, 4)])
ev = {
    "audio_ctx": torch.cat([wa, wb], 2),
    "audio_side": torch.cat([torch.zeros(B, E, 2 * hw), torch.ones(B, E, 2 * hw)], 2).long(),
    "audio_rel_beat": torch.cat([ra, rb], 2),
    "audio_valid": torch.cat([oka, okb], 2),
    "video_ctx": torch.cat([torch.stack([g(out_shot), g(in_shot)], 2), frames], 2),
    "video_side": side_v.expand(B, E, -1).clone(),
    "video_rel_time": rel_v.expand(B, E, -1).clone(),
    "video_valid": torch.ones(B, E, 10, dtype=torch.bool),
    "kind": torch.randint(0, len(EVENT_KINDS), (B, E)),
}
ev_valid = torch.ones(B, E, dtype=torch.bool)
ev_valid[1, 2] = False
coupler = TransitionCoupler(cfg)
cout = coupler(ev)
P = cfg.curve_points
check("coupler shapes",
      cout["audio_tokens"].shape == (B, E, cfg.k_audio_queries, d)
      and cout["video_tokens"].shape == (B, E, cfg.k_video_queries, d)
      and cout["automation"].shape == (B, E, 2, len(STEMS), len(MIX_CONTROLS), P)
      and cout["fx_curves"].shape == (B, E, len(FX_CONTROLS), P)
      and cout["impact_logits"].shape == (B, E, P))
tpl = torch.sigmoid(coupler.auto_tpl)
check("automation head starts at DJ template", (cout["automation"][0, 0] - tpl).abs().max().item() < 1e-6,
      f"(deck A gain {tpl[0, 0, 0, 0]:.2f}->{tpl[0, 0, 0, -1]:.2f}, deck B gain "
      f"{tpl[1, 0, 0, 0]:.2f}->{tpl[1, 0, 0, -1]:.2f}, EQ {tpl[0, 0, 1, 0]:.4f})")
check("contrastive embeddings unit-norm", (cout["z_audio"].norm(dim=-1) - 1).abs().max().item() < 1e-5)
ctgt = {
    "technique": torch.randint(0, len(MIX_TECHNIQUES), (B, E)),
    "length": torch.randint(0, len(MIX_LENGTHS_BARS), (B, E)),
    "vtrans": torch.randint(0, len(VIDEO_TRANSITIONS), (B, E)),
    "automation": torch.rand(B, E, 2, len(STEMS), len(MIX_CONTROLS), P),
    "fx": torch.rand(B, E, len(FX_CONTROLS), P),
    "impact": (torch.rand(B, E, P) < 0.1).float(),
}
c_total, c_parts = coupler_loss(cout, ctgt, ev_valid)
check("coupler loss finite", torch.isfinite(c_total).item(),
      "(" + ", ".join(f"{k}={v.item():.3f}" for k, v in c_parts.items()) + ")")
(p_total + c_total).backward()
gp = planner.blocks[0].ca_m.q.weight.grad
gc = coupler.fused[0].a_from_v.q.weight.grad
check("gradients reach planner cross-attention through coupler", gp is not None and gp.abs().sum() > 0)
check("gradients reach coupler audio<-video fusion", gc is not None and gc.abs().sum() > 0)

# ---- generator adapters on a frozen stand-in DiT
class DummyBlock(nn.Module):
    def __init__(self, dd):
        super().__init__()
        self.ln = nn.LayerNorm(dd)
        self.mlp = nn.Sequential(nn.Linear(dd, 2 * dd), nn.GELU(), nn.Linear(2 * dd, dd))

    def forward(self, x):
        return x + self.mlp(self.ln(x))


d_host, Fl, Hp, Wp = 96, 5, 4, 6
host = nn.Sequential(*[DummyBlock(d_host) for _ in range(3)])
for p_ in host.parameters():
    p_.requires_grad_(False)
x = torch.randn(B, Fl * Hp * Wp, d_host)
with torch.no_grad():
    base = host(x)
adapters = nn.ModuleList([GatedCrossAttnAdapter(d_host, d, d_inner=32, n_heads=4) for _ in range(3)])
cond = {"cond": cout["video_tokens"][:, 0].detach()}
handles = attach_adapters(list(host), list(adapters), lambda: cond)
y0 = host(x)
check("adapters are identity at init (gate = 0)", (y0 - base).abs().max().item() == 0.0)
y0.pow(2).mean().backward()
check("at gate = 0 only the gate receives gradient",
      adapters[0].gate.grad.abs().item() > 0 and adapters[0].attn.q.weight.grad.abs().sum().item() == 0)
for a in adapters:
    a.gate.data.fill_(0.5)
    a.zero_grad()
y1 = host(x)
y1.pow(2).mean().backward()
check("adapters change host output once gated in", (y1 - base).abs().max().item() > 1e-4)
check("adapter weights trainable, host frozen",
      adapters[0].attn.q.weight.grad.abs().sum().item() > 0 and all(p_.grad is None for p_ in host.parameters()))
for h_ in handles:
    h_.remove()

# temporal locality: latent frames every 0.25 s, music tokens every half beat
ad_local = GatedCrossAttnAdapter(d_host, d, d_inner=32, n_heads=4, window=0.3)
ad_local.gate.data.fill_(1.0)
q_time = ((torch.arange(Fl * Hp * Wp) // (Hp * Wp)).float() * 0.25).expand(B, -1)
k_time = (torch.arange(12).float() * beat / 2).expand(B, -1)
c1 = torch.randn(B, 12, d)
c2 = c1.clone()
c2[:, 2] += 3.0 * torch.randn(B, d)                  # music token at t = 0.469 s (a constant
                                                     # shift would be removed by the input LayerNorm)
with torch.no_grad():
    ya = ad_local(x, c1, q_time=q_time, k_time=k_time)
    yb = ad_local(x, c2, q_time=q_time, k_time=k_time)
tok = Hp * Wp
diff_f0 = (ya[:, :tok] - yb[:, :tok]).abs().max().item()          # frame 0 at t = 0.00 s
diff_f2 = (ya[:, 2 * tok:3 * tok] - yb[:, 2 * tok:3 * tok]).abs().max().item()  # frame 2 at t = 0.50 s
check("local adapter: frame outside window unaffected", diff_f0 == 0.0, f"(max diff {diff_f0:.2e})")
check("local adapter: frame inside window affected", diff_f2 > 1e-4, f"(max diff {diff_f2:.2e})")

# ---- differentiable DJ mixer
sr = 22050
T = int(1.5 * sr)
mixer = DifferentiableDJMixer(sample_rate=sr, n_fft=1024, hop=256)
sa, sb = 0.1 * torch.randn(1, 4, T), 0.1 * torch.randn(1, 4, T)
ident = torch.zeros(1, 2, 4, 6, 16)
ident[:, 0, :, 0] = 1.0
ident[:, :, :, 1:4] = mixer.eq_neutral
ident[:, :, :, 4] = 0.5
with torch.no_grad():
    y = mixer(sa, sb, ident)
ref = sa.sum(1)
rel = ((y - ref).norm() / ref.norm()).item()
check("mixer reproduces deck A with neutral controls", rel < 0.02, f"(relative error {rel:.4f})")

# inverse estimation: recover a bass-swap + high-pass sweep transition from audio alone
tgt_auto = ident.clone()
tt = torch.linspace(0, 1, 16)
tgt_auto[:, 0, :, 0] = torch.cos(0.5 * math.pi * tt)
tgt_auto[:, 1, :, 0] = torch.sin(0.5 * math.pi * tt)
tgt_auto[:, 0, 1, 1] = torch.where(tt < 0.5, torch.full_like(tt, mixer.eq_neutral), torch.zeros_like(tt))
tgt_auto[:, 1, 1, 1] = torch.where(tt < 0.5, torch.zeros_like(tt), torch.full_like(tt, mixer.eq_neutral))
tgt_auto[:, 0, :, 4] = 0.5 + 0.4 * tt
with torch.no_grad():
    target = mixer(sa, sb, tgt_auto, beat_sec=beat)
theta = torch.zeros(1, 2, 4, 6, 16, requires_grad=True)
opt = torch.optim.Adam([theta], lr=0.1)
losses = []
for step in range(40):
    opt.zero_grad()
    loss = mrstft_loss(mixer(sa, sb, torch.sigmoid(theta), beat_sec=beat), target)
    loss.backward()
    if step == 0:
        g0 = theta.grad.norm().item()
    opt.step()
    losses.append(loss.item())
check("mixer gradient non-zero", g0 > 0, f"(|grad| {g0:.3e})")
check("automation recoverable from audio (loss falls >50%)", losses[-1] < 0.5 * losses[0],
      f"(MR-STFT loss {losses[0]:.3f} -> {losses[-1]:.3f} in 40 Adam steps)")

# ---- metrics
beats = torch.arange(0, 10, beat)
cuts = beats[[2, 5, 9]] + torch.tensor([0.01, -0.03, 0.12])
bhr = beat_hit_rate(cuts, beats, tol=0.07)
iae = impact_alignment_error([1.0, 2.0], [0.9, 2.05])
check("beat_hit_rate", abs(bhr - 2 / 3) < 1e-9, f"({bhr:.3f})")
check("impact_alignment_error", abs(iae - 0.075) < 1e-9, f"({iae:.3f} s)")

# ---- fp16 autocast forward (CPU stand-in for the V100 fp16 path)
try:
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        o16 = planner(music, shots)
        c16 = coupler(ev)
    check("fp16 autocast forward finite", bool(torch.isfinite(o16["cut_logits"]).all()
                                                and torch.isfinite(c16["automation"]).all()))
except Exception as exc:  # CPU autocast may not support fp16 on every build
    print(f"[SKIP] fp16 autocast forward: {type(exc).__name__}: {exc}")

# ---- parameter counts for the default configuration
dcfg = OmniMixConfig()
n_pl, n_cp = count_params(EditMixPlanner(dcfg)), count_params(TransitionCoupler(dcfg))
print(f"\nDefault config (d_model={dcfg.d_model}, planner layers={dcfg.n_planner_layers}, "
      f"coupler layers={dcfg.n_coupler_unimodal_layers}+{dcfg.n_coupler_fused_layers}):")
print(f"  EditMixPlanner     {n_pl / 1e6:7.2f} M params")
print(f"  TransitionCoupler  {n_cp / 1e6:7.2f} M params")
for dh in (1536, 3072, 5120):
    n_ad = count_params(GatedCrossAttnAdapter(dh, dcfg.d_model, d_inner=512, n_heads=8))
    print(f"  Adapter per block (d_host={dh}, d_inner=512): {n_ad / 1e6:5.2f} M params")
from omnimix.core import HOST_BACKBONES, build_bridge_adapters  # noqa: E402
for name, hb in HOST_BACKBONES.items():
    idx, ads = build_bridge_adapters(hb["d_host"], hb["n_blocks"], d_cond=dcfg.d_model, every=2)
    print(f"  {name}: {len(idx)} adapters (after blocks {idx[0]},{idx[1]},...,{idx[-1]}) = "
          f"{count_params(ads) / 1e6:.1f} M params")

n_pass = sum(RESULTS.values())
print(f"\n{n_pass}/{len(RESULTS)} checks passed in {time.time() - t_start:.1f} s "
      f"(torch {torch.__version__})")
