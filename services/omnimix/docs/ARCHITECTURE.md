# OmniMix — Architecture Specification v0.1

**Date:** 12 Dec 2026  **Status:** design specification for a research prototype (research first, product later).
**Target hardware:** 8× NVIDIA Tesla V100 32 GB (Volta, sm_70; assumed PCIe without NVLink).

> All compute and memory figures in this document are **analytic estimates** (assumed 25–40 % of the V100 fp16 tensor-core peak, 10 GB/s PCIe collectives). **No component has been run on V100 yet.** Every V100/fp16 statement about a third-party model comes from documentation (READMEs, issues, PRs). The component and dataset surveys are broad but not exhaustive. Section 12 lists what is unverified.

---

## 0. Summary

OmniMix turns short multi-source event clips (crowd phones, drones, stage cameras) and an artist's clean audio masters into a **1–5 min aftermovie**:

- **Footage.** Real footage is kept. Only short **generated video bridges (0.7–2 s)** are synthesised between shots.
- **Soundtrack.** A **DJ-quality mix** of the masters: beat-matched, key-aware, with EQ/filter/echo automation. **Generated audio bridges** are used only where two tracks clash in tempo or key.
- **One beat grid.** Cuts, transition choices and mixing all happen on a single beat grid.

The audio–video **cross-attention coupling** you asked for is implemented at three levels:

1. **Planning.** The *edit-and-mix planner* runs co-attention between music tokens (one per beat) and candidate-shot tokens. It decides *where* cuts and transitions land relative to beats and phrases.
2. **Transition.** The *transition coupler* gives each transition audio queries and video queries.
   - These are first aligned contrastively, then fused by bidirectional cross-attention.
   - It decides *how* each transition sounds and looks: DJ automation curves, visual-effect curves, and a shared "impact" curve.
3. **Generation.** Zero-initialised *gated cross-attention adapters* inject the coupler's transition tokens into the frozen, LoRA-tuned generators.
   - The video generator also gets beat-local attention to music tokens.
   - As a result, generated frames move with the mix.

| | Component | Trainable size | How it is trained |
|---|---|---|---|
| **New** | Edit-and-mix planner | 52.2 M params | from scratch |
| **New** | Transition coupler | 41.0 M params | from scratch |
| **New** | Bridge adapters on Wan2.2-5B (15 × 4.46 M) | 67.0 M params | from scratch, host frozen |
| **New** | Differentiable DJ mixer | 0 (parametric DSP) | — |
| Reused | Wan2.2-Fun-5B-InP (video bridge) | LoRA r16 | LoRA |
| Reused | ACE-Step 1.5 (audio bridge) | LoRA | LoRA |
| Reused | Qwen3-VL-8B (clip tagger) | LoRA | LoRA |
| Reused | SigLIP 2, MERT-v2 / MusicFM, All-In-One / Beat This!, S-KEY, Demucs v4, TransNetV2 | — | frozen |
| Trial | VLX-Seek-1.5-10B (grounding), VLX-Decide-1.0-2B (shot scorer) | (LoRA if feasible) | research trials |

**Compute (estimates).**
- Full training programme: **965–1,623 GPU-h**, i.e. **5.0–8.5 days of the full 8-GPU node**.
- Rendering the ~14 generated bridges of a 3-min aftermovie: **2.6–4.2 min wall-clock at 480p**, or **6.8–10.8 min at 704p**, across the 8 GPUs.

**Three blocking risks:**
1. fp16 stability of bf16-trained generators on V100.
2. Bridge quality at 0.7–2 s, when the generator was trained on 121-frame clips.
3. No public aftermovie or synchronised multi-source festival dataset exists. Commercial-safe ground truth for the planner and coupler therefore needs partner capture.

---

## 1. Requirements fixed with you (11 Dec 2026)

| Decision | Choice |
|---|---|
| Primary output | Aftermovie / highlight mix, 1–5 min |
| Video generation scope | Real footage + generated transition bridges only |
| Soundtrack | Clean masters (studio or soundboard), DJ-mixed; clip phone/drone audio used only for synchronisation |
| Perception | Open permissively licensed video VLM (LoRA) + VLX modules where they fit |
| Data | No owned data yet → public datasets first |
| Licensing | Research first, product later → every research-licensed component needs a commercial-safe swap |
| Defaults (not yet contradicted) | Offline processing (minutes per video acceptable); electronic/DJ-oriented music first; PCIe V100s without NVLink |

**VLX status** (verified from model cards, config and LICENSE files):
- **VLX-Flow** is API-only, with no weights, so it cannot be LoRA-tuned.
- **VLX-Seek-1.5-10B** means version 1.5, 10B parameters; the 0.6B and 3B sizes are not released.
- **VLX-Decide-1.0-2B** (2.21B) scores up to 255 candidates in one forward pass.
- **License:** both open models use the OmAI Model License v1.0. Research use is unrestricted; commercial use is allowed only below US$10M annual revenue.
- **V100 risk:** both are Qwen3.5-style hybrids (Gated DeltaNet + attention) that rely on flash-linear-attention and causal-conv1d kernels. These are not built for sm_70 by default, so on V100 they are **research trials**. The Apache-2.0 product substitutes are OmDet-Turbo (grounding) and Qwen3-VL-Reranker-2B (scoring).

---

## 2. System overview

![OmniMix architecture]({{artifact:ae6f6f89-987a-4f0e-b083-101cdd0f0e2c}})

*Figure 1. Data flow. Grey = DSP / no training; blue = pre-trained and frozen; orange = pre-trained + LoRA; purple = new modules trained by OmniMix. Dotted lanes:*
- *Real footage goes straight to the renderer.*
- *Stems and the beat grid feed the audio side.*

### Module interfaces

B = batch, Nb = beats on the output timeline, Ns = candidate shot segments, E = transition events, d = 512.

| # | Module | Inputs | Outputs | Training |
|---|---|---|---|---|
| 1a | Clip-to-master sync | clip audio, master audio | per clip: track id, offset, drift, confidence → *anchored* or *free* | none (verifier trained on R8) |
| 1b | Music analysis | masters | beats, downbeats, tempo, sections, drops, key, 4 stems, cue candidates | none |
| 1c | Shot analysis | clips | shot boundaries, segments (≤ 1 bar), quality, motion | none |
| 2a | Shot features + tagger | segments | SigLIP 2 embedding (1152-d) + tags (shot type, artist visible, events) | tagger LoRA |
| 2b | Grounding | keyframes | artist/stage boxes | frozen (trial) |
| 2c | Music encoder | masters | 25 Hz × 1024-d frames → mean-pooled per beat | frozen |
| 3a | Edit-and-mix planner | music tokens (B, Nb, d), shot tokens (B, Ns, d), availability (B, Nb, Ns) | cut, shot-pointer, transition-type, highlight, cue logits | new |
| 3b | Transition coupler | per event: music windows of decks A/B, outgoing/incoming shot + boundary-frame tokens | audio tokens (B, E, 8, d), video tokens (B, E, 8, d), automation (B, E, 2, 4, 6, 64), FX curves (B, E, 4, 64), impact (B, E, 64), technique/length/type logits | new |
| 4a | DJ mixer | beat-aligned stems of A and B, automation | mixed transition audio | parametric |
| 4b | Audio bridge | A tail, B head, repaint mask, BPM/key path, audio tokens | bridge audio (48 kHz) | LoRA + adapters |
| 4c | Video bridge | last frame of A, first frame of B, prompt embedding, video tokens, beat-local music tokens | 17–49 frames at 24 fps | LoRA + adapters |
| 5 | Renderer | EDL, clips, bridges, mix | aftermovie | none |

Code for modules 3a, 3b, 4a and the adapters: [omnimix_core.py]({{artifact:1db62253-27db-46cd-a664-b056698ff393}}). Smoke test: [test_omnimix_core.py]({{artifact:4c519281-b4e3-4806-883f-f8d013233628}}). Output: [smoke_test_output.txt]({{artifact:d749fe94-ef52-4b17-b8e7-ced91b1ad7d6}}), 28/28 checks on CPU with PyTorch 2.13.

---

## 3. Stage 1 — Sync and analysis (no training)

### 3.1 Clip-to-master synchronisation
- **Coarse offset:** audfprint or audalign (MIT) landmark fingerprints between each clip's audio and the master catalogue.
- **Fine alignment and clock drift:** synctoolbox (MIT) multiscale DTW on chroma/onset features.
- **Clip classes** (they drive the planner's availability mask):
  - *Anchored:* confidence ≥ threshold. The clip can only appear where its synced span plays, e.g. the drop with pyro and the crowd jumping.
  - *Free:* B-roll (crowd, drone, venue). It may be placed anywhere.
- **Training/evaluation:**
  - Recipe R8 simulates phone/drone capture of clean masters (crowd noise, PA reverb, clipping/AGC, propeller noise, offset and drift).
  - Jiku (473 phone clips with sync ground truth) is the real-world test.

### 3.2 Music analysis
- **Beats, downbeats, tempo, sections:** All-In-One (MIT).
  - Risks: its NATTEN kernels are unverified on sm_70, and its madmom model files are CC-BY-NC-SA.
  - **Beat This!** (MIT, pure PyTorch) is the fallback and the product path.
- **Drops:** an energy rule on the drums+bass stems, because All-In-One has no EDM "drop" label.
- **Key:** S-KEY (MIT). **Stems:** Demucs v4 (drums, bass, vocals, other, the `STEMS` order in code). **Cue candidates:** CUE-DETR (MIT, trained on EDM-CUE).
- **Time-stretch / pitch-shift:** Rubber Band (GPL / commercial) for research; Signalsmith Stretch (MIT) or Bungee (MPL-2.0) for a product.
- **Grid convention:** 4 beats per bar, 8 bars per phrase (`beats_per_bar`, `bars_per_phrase`).

### 3.3 Shot analysis
- **Boundaries:** TransNetV2 (MIT).
- **Quality:** UVQ 1.5 (Apache-2.0) for a product; DOVER (non-commercial) for research.
- **Other:** optical-flow motion magnitude and stabilisation of phone clips.
- **Segmentation:** each clip is cut into candidate segments of at most one bar; these are the planner's shot tokens.

---

## 4. Stage 2 — Perception

| Function | Research pick | Product swap | V100 notes |
|---|---|---|---|
| Segment embedding | SigLIP 2 so400m (Apache-2.0), 1152-d → `shot_feat_dim = 1152` | same | small; fp16 fine |
| Clip tagger | Qwen3-VL-8B-Instruct + LoRA (Apache-2.0) on R9 pseudo-labels with a human-verified sample | LLaVA-OneVision-1.5-8B (Apache-2.0, open training data) | fp32 vision tower/norms; cap fps and `max_pixels` (V100 OOM without FA2, issue #1157); validate fp16 (Qwen2.5-VL inf/nan #1033) |
| Grounding | VLX-Seek-1.5-10B (trial) with boxes supplied from OmDet-Turbo (avoids the GPL-3.0 WeDetect proposer) | OmDet-Turbo (Apache-2.0) | ~20 GB fp16; hybrid-kernel risk |
| Shot scorer (trial) | VLX-Decide-1.0-2B; candidates = **segments of one concatenated video** (inline-clip candidates skip the candidate readout) | Qwen3-VL-Reranker-2B (N passes instead of one) | ~4.4 GB; hybrid-kernel risk |
| Music encoder | MERT-v2-FullSong (632M, 25 Hz, 1024-d; CC-BY-NC-4.0) | MusicFM (25 Hz; MIT-tagged weights) | low risk; use SDPA, not the card's FA2 flag |

**Tagger outputs** are categorical inputs to the shot tokenizer:
- shot type (`SHOT_TYPES`: crowd, drone, stage_wide, stage_close, artist_close, dj_booth, lights_pyro, other);
- source type (phone, drone, pro_camera, other);
- artist visible (fraction of frames with an artist box);
- events: lasers, pyro, confetti, CO₂ jets, LED screens.

**Music features** are mean-pooled per beat (≈ 11.7 encoder frames per beat at 128 BPM). A linear projection in `MusicTokenizer` makes the MERT → MusicFM swap a config change.

---

## 5. Stage 3 — The learned core (new modules)

### 5.1 Tokens on the beat grid

**Music token** for beat *i*:
`m_i = LN( W_f·LN(feat_i) + E_section + E_key + E_beat-in-bar + E_bar-in-phrase + W_s·[log(bpm/120), RMS, onset, centroid] + Fourier(t_i) )`

**Shot token** for segment *j*:
`s_j = LN( W_v·LN(SigLIP_j) + E_shot-type + E_source + W_q·[quality(6), motion(2), artist_visible, anchored] + anchored·Fourier(t_mid,j) )`

**Availability:** `avail[i, j] = anchored_j ? (track_i == track_j ∧ t_start,j ≤ src_time_i < t_end,j) : True`. Padded beats and shots are always masked.

### 5.2 Edit-and-mix planner (52.2 M params at d = 512, 6 blocks, 8 heads)

Each block has two streams with bidirectional cross-attention:
- music self-attention, windowed to ±64 beats;
- shot self-attention;
- **music ← shots**: each beat attends only to shots available at that beat;
- **shots ← music**: each shot attends only to the beats where it is available;
- a feed-forward layer per stream.

Every attention layer prepends a learned always-visible null key, so empty availability sets never produce NaNs.

**Heads (per beat):**

| Head | Use |
|---|---|
| cut logit | is there a cut on this beat? |
| shot pointer `q_i·k_j/√d + b_j` | which shot is on screen; masked by availability; a one-pass candidate scorer, the in-house counterpart to VLX-Decide |
| transition type | `VIDEO_TRANSITIONS`: hard cut, generated bridge, dissolve, flash, whip pan, zoom blur, glitch, match cut |
| highlight | keep this beat in the aftermovie? |
| cue-in / cue-out | DJ transition points |

**Two operating modes:**
1. **Mix planning (pool mode).** Music tokens of all candidate tracks → highlight and cue scores. The soundtrack is then assembled by beam search over track order and segments, subject to:
   - target duration (1–5 min);
   - phrase-aligned cues;
   - transition compatibility: tempo ratio, Camelot distance, energy continuity and the coupler's technique confidence.

   *(Search to be implemented.)*
2. **Edit planning.** Music tokens of the assembled soundtrack + all candidate segments → edit decision list. Decoding:
   - greedy beat-synchronous decoding with min/max shot length (implemented: `decode_edit`; cuts land on beats by construction);
   - upgrade path: bar-level dynamic programming in the style of BEAT's Bar-DP (Apache-2.0).

**Loss:** `BCE(cut, pos_weight 3) + CE(shot pointer) + 0.5·CE(type at cuts) + 0.5·BCE(highlight) + 0.5·BCE(cue)`. Every target is optional per sample, so mixed-supervision batches work.

### 5.3 Transition coupler (41.0 M params)

**Transition events.** Each event *e* has a centre beat and a kind: video cut, audio transition, or both.

**Context.**
- Audio context: planner music tokens in ±8-beat windows around deck A's cue-out and deck B's cue-in. Each token carries a side embedding (A/B) and a Fourier encoding of its relative beat.
- Video context: the outgoing and incoming shot tokens plus projected boundary-frame tokens, with side and relative-time encodings.

**Align before fuse** (8 audio queries, 8 video queries):

```
q_a, q_v ← learned queries + E_kind
2 unimodal blocks:  q ← q + SA(q) + CA(q, own-modality context) + FFN
z_a = norm(W_a·mean(q_a)),  z_v = norm(W_v·mean(q_v))      → InfoNCE (τ = 0.07) across events
2 fused blocks:     q_a ← q_a + CA(q_a, q_v),  q_v ← q_v + CA(q_v, q_a)  (plus the unimodal sub-layers)
```

**Outputs:**
- transition tokens `T_a`, `T_v` for the generators;
- `technique` over `MIX_TECHNIQUES`: eq_blend, filter_sweep, echo_out, loop_roll, cut_on_drop, acapella_over, generated_bridge, spinback;
- `length` in bars (1, 2, 4, 8, 16, 32);
- **automation** (2 decks × 4 stems × 6 controls × 64 points): gain, low/mid/high EQ, bipolar filter, echo send;
- visual **FX curves**: zoom/motion, flash, blur, shake;
- a shared **impact curve**: where the hit lands.

**DJ prior.** The automation head predicts residual logits around a DJ template: an equal-power crossfade with neutral EQ, the filter off and almost no echo. Its last layer is zero-initialised, so training starts from a sensible mix (verified in the smoke test).

**Loss:** `CE(technique) + 0.5·CE(length) + 0.5·CE(type) + 5·L1(automation) + L1(FX) + BCE(impact) + 0.5·InfoNCE`.

The impact target marks the downbeat or drop inside the window. It ties the visual peak to the audio peak, measured at evaluation as the *impact alignment error*.

**Why align before fuse.** If the contrastive loss were applied after fusion, it would be trivially satisfied, because the streams can copy each other. Aligning unimodal embeddings first makes "which visual transition fits this audio transition" a real retrieval problem. A frozen joint audio-video embedding (PE-AV, Apache-2.0) can serve as a teacher.

### 5.4 Differentiable DJ mixer

Two decks × S stems in the STFT domain:

`Y(f,t) = Σ_d Σ_s g_ds(t) · EQ_ds(f,t) · LP_ds(f,t) · HP_ds(f,t) · X_ds(f,t) + Σ_k fb^k · Wet(f, t − k·beat)`

- **EQ:** a smooth 3-band partition (200 Hz / 2.5 kHz crossover; −26 to +6 dB).
- **Filter:** one bipolar control. 0.5 = off; below 0.5 sweeps a low-pass down; above 0.5 sweeps a high-pass up.
- **Echo:** a beat-synchronous feedback delay.
- It runs in fp32 under any autocast setting.

**Smoke test results:**
- With neutral controls it reproduces deck A with **0.29 % relative error**.
- Gradient descent recovers a bass-swap + high-pass-sweep transition from audio alone: MR-STFT loss **2.268 → 0.190 in 40 Adam steps**.

**Uses:**
1. Render R1 synthetic transitions with logged automation, on the fly.
2. Estimate automation curves from real DJ mixes (R2).
3. Train the automation head with spectral losses against target mixes.

For final renders, the same parameterisation drives a high-quality offline renderer; dasp-pytorch (Apache-2.0) is a candidate.

---

## 6. Stage 4 — Transition generators

### 6.1 Audio
**Default path:** DSP mix. The planned tempo/key path drives:
- time-stretch, then a key shift of at most ±1 semitone or a Camelot-compatible move;
- the coupler's automation applied by the mixer.

**Generated bridge** when the technique head selects `generated_bridge`. It is trained on R1 clash labels; the R1 thresholds, tempo gap > 6 % or Camelot distance > 1, are design choices.
- **Model:** ACE-Step 1.5 (MIT; trained on licensed and royalty-free music per its card), used in `repaint` mode.
- **Input layout:** `[A tail 4–8 bars | repaint mask 2–8 bars | B head 4–8 bars]`, with BPM, key and time-signature targets.
- **Training:** LoRA on R3 (self-supervised bridges inside one track with synthetic tempo/key ramps), plus gated adapters on `T_a`. Adapter dimensions are taken from ACE-Step's config at load time.
- **V100:** instrumental only. fp16 NaNs are documented on the vocal path (#1243). Disable FlashAttention. Fall back to an fp32 DiT (~9.6 GB) if needed.
- **Product fallback:** Magenta RealTime 2 (CC-BY-4.0 weights; JAX/MLX only).

### 6.2 Video
- **Primary model:** **Wan2.2-Fun-5B-InP** (Apache-2.0; VideoX-Fun).
  - It conditions on a start **and** an end frame and was trained on 121 frames at 24 fps.
  - It is the only video stack found that documents V100: switch `weight_dtype` to float16, and use PyTorch attention per the maintainer's answer in issue #129.
  - Its Wan2.2-VAE compresses 4×16×16, and with patchification the total is 4×32×32. A 33-frame, 480×832 bridge is therefore **3,510 tokens**, 4× fewer than Wan2.1-style tokenisation.
- **Inputs:**
  - last frame of shot A and first frame of shot B (InP mask);
  - a prompt embedding from a small template set (umT5 run once in fp32 and cached);
  - a transition-type hint;
  - the transition tokens `T_v`.
- **Trainable parts:**
  - LoRA r16 on q/k/v/o (self- and cross-attention) and both FFN linears.
  - **15 gated cross-attention adapters**, one after every second block, 67.0 M params in total. Each uses a 512-wide bottleneck and a tanh gate initialised at 0, so it is the identity at the start of training (verified).
    - global attention to `T_v`;
    - a **beat-local** variant: video tokens of latent frame *t* attend only to music tokens within ±0.3 s (one latent frame = 4 frames / 24 fps ≈ 0.167 s).
  - Temporal-aligned RoPE, as in LTX-2 and JavisDiT++, is the ablation alternative.
- **Output:** 17–49 frames (0.7–2.0 s) at 480×832 for training/iteration and 704×1280 for final renders.
- **Short-clip risk:** if quality at 17–49 frames is poor, generate 49–73 frames and retime or crop. This is tested in stage S0.
- **Fallback:** Wan2.1-VACE-1.3B `firstlastclip`.
  - It conditions on the tail *clip* of A and the head clip of B, which gives motion continuity.
  - Apache-2.0; adapters total 43.3 M; needs an SDPA patch (the official Wan code requires FlashAttention).
- **Classic path:** the FX curves drive parametric transitions (flash, zoom blur, whip pan, glitch, dissolve) with RIFE (MIT) interpolation.
  - Used for most cuts, which stay hard cuts or classic effects.
  - Also the fallback when a generated bridge fails QA: endpoint LPIPS against the conditioning frames, NaN/black-frame check, flicker metric.

**Bridge cost estimates** ([omnimix_bridge_budget_estimates.csv]({{artifact:0f17c938-6bbd-41ad-b920-248fa46c22f5}})):

| Model | Resolution / frames | Tokens | LoRA training (per GPU) | Node throughput (samples/h) | Inference, 50 CFG steps |
|---|---|---|---|---|---|
| Wan2.2-Fun-5B-InP | 480×832 / 17 (0.71 s) | 1,950 | 21.3 GiB (ckpt off) | 12,372–20,038 | 0.8–1.3 min |
| Wan2.2-Fun-5B-InP | 480×832 / 33 (1.38 s) | 3,510 | 12.6 GiB (ckpt on) | 4,941–7,944 | 1.5–2.4 min |
| Wan2.2-Fun-5B-InP | 480×832 / 49 (2.04 s) | 5,070 | 13.2 GiB | 3,262–5,237 | 2.3–3.6 min |
| Wan2.2-Fun-5B-InP | 704×1280 / 33 | 7,920 | 14.3 GiB | 1,926–3,087 | 3.9–6.2 min |
| Wan2.2-Fun-5B-InP | 704×1280 / 49 | 11,440 | 15.6 GiB | 1,214–1,945 | 6.1–9.8 min |
| Wan2.1-VACE-1.3B (approx.) | 480×832 / 33 at 16 fps (2.06 s) | 14,040 | 8.3 GiB | 2,040–3,268 | 3.7–5.8 min |

The VACE row models VACE as a 2.15B Wan-1.3B-shaped DiT and omits context-block attention, so it is optimistic. VAE encode/decode cost is not modelled for any row.

---

## 7. Stage 5 — Renderer

1. Assemble the EDL with the bridges.
2. Colour-match all sources to a per-event reference grade.
3. Stabilise phone segments.
4. Upscale bridges to the output resolution.
5. Loudness-normalise the mix (e.g. EBU R128, −14 LUFS integrated).
6. Export.

Optional: a 9:16 cut-down from the same EDL, reframed with the grounding boxes.

---

## 8. Training plan

Budget table: [omnimix_training_budget.csv]({{artifact:ba8060e3-08fc-43f5-a8f2-8fc72ad378b5}}). GPU-h are estimates; the basis of each row is stated in the CSV.

| Stage | Trains | Data (recipes, §9) | Objective | GPU-h (est.) |
|---|---|---|---|---|
| S0 Validation | nothing | calibration clips | cluster tests T1–T10 (§11); fp16 audits of Wan2.2-Fun-5B-InP, Wan2.1-VACE-1.3B, ACE-Step 1.5, Qwen3-VL-8B; short-bridge quality test | 30–60 |
| S1 Corpus analysis | nothing | MTG-Jamendo club subset (1,515 h, research), CC FMA tracks, Pexels/AIST/edited-video corpora | beats, sections, stems, embeddings, tags, shot boundaries | 80–160 |
| S2 Core pretraining | planner + coupler (93 M) | R1 synthetic DJ transitions with logged automation, R2 inverse-estimated real transitions, R4 mined cut grammar, R5 multi-source simulation, R7 synthetic AV pairs | planner + coupler losses, InfoNCE, MR-STFT through the mixer | 50–100 |
| S3 Video-bridge LoRA | LoRA on Wan2.2-Fun-5B-InP | R6: intra-shot inbetweening, programmatic and real cross-shot transitions | flow-matching loss of the base model | 302–486 (480p, 300k samples) + 130–208 (704p, 50k) |
| S4 Audio-bridge LoRA | LoRA on ACE-Step 1.5 | R3 self-supervised bridges | base-model loss on the repaint region | 121–197 (proxy upper bound) |
| S5 Coupled fine-tune | coupler + gated adapters (generator LoRAs frozen) | R7 synthetic pairs + mined real alignments | generator loss with `T_a`/`T_v` conditioning + impact/InfoNCE terms | 111–178 (video) + 25–50 (audio) |
| S6 Evaluation and preference | planner (DPO on pairwise human ratings of rendered edits) | 200 renders at 480p + 50 at 704p | §10 metrics; human A/B | 116–184 |
| **Total** | | | | **965–1,623 (5.0–8.5 node-days)** |

**Order.** S0 → S1 → (S2 ∥ S3 ∥ S4) → S5 → S6. S2 is data-pipeline bound, not FLOP bound: about 0.45 TFLOP per sample.

**Precision and parallelism** (details in [omnimix_training_stack.md]({{artifact:48f77956-3c12-409f-b33b-6dd51bdb9bc0}})):
- **fp16 everywhere.** Frozen weights in fp16; trainable parameters as fp32 masters under `torch.autocast(float16)`; dynamic `GradScaler`.
- **fp32 islands:** norms (RMSNorm upcast explicitly), timestep/adaLN modulation, RoPE, residual stream, losses, the mixer and the umT5 encoder.
- **Never bf16.** `is_bf16_supported()` returns True on V100 via emulation, so set dtypes explicitly.
- **Attention:** force `sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)` so a silent fallback to O(N²) attention errors out.
- **Parallelism:** DDP LoRA with activation checkpointing, one sample per GPU. ZeRO-3/FSDP only as a last resort: over PCIe it would move about 74 GB per GPU per step for a frozen 14B base.

---

## 9. Data plan (public first)

Full tables: [omnimix_datasets.csv]({{artifact:d0845e8e-3e48-4a83-867b-1b39aba83127}}) (48 datasets) and [omnimix_data_recipes.md]({{artifact:597f2a27-f3e2-42d6-b4d8-27139d11c461}}) (9 recipes, license tiers, gaps).

**License tiers:**
- **T0 commercial-safe:** CC0 / CC BY / CC BY-SA, the Pexels License, owned or contracted media.
- **T1 research-only.**
- **T2 unverified:** treat as T1.

Keep a per-sample lineage manifest. Product checkpoints are retrained on T0 data.

**Key public resources:**
- **Raveform** (TISMIR 2026): 4,902 DJ mixes, 53,780 transitions, 1,423 structure-annotated EDM tracks. Annotations CC BY 4.0; audio as links only.
- **DJ Mix Dataset:** 5,040 mixes, 64,764 transitions (counts computed from its JSON); no license file.
- **EDM-CUE:** 4,710 tracks, 21,461 cue points (MIT; no audio).
- **MTG-Jamendo** club/EDM subset: 20,298 tracks, 1,515.1 h. The dataset README restricts all use to non-commercial.
- **Multi-source and editing:**
  - TVMCE: 88.44 h, 6 synchronised professional cameras + director's cut, 5,133 camera-switch labels; access unverified.
  - AIST Dance DB: up to 9 synchronised views; academic use only.
  - Jiku: 473 phone clips with sync ground truth.
  - AutoTransition and Edit3K: transition effects.
  - ClipShots and AutoShot: shot boundaries.
- **Commercial-safe video:** Pexels concert/drone/crowd clips. Pexels' terms on automated download and ML training are unverified.

| Recipe | Feeds | Idea |
|---|---|---|
| R1 | mix parameters, technique, clash labels | synthetic phrase-aligned transitions from single tracks with logged automation, rendered on the fly; ≈ 406k transitions (research tier) or ≈ 98.6k (T0); estimates |
| R2 | automation priors, real-transition labels | inverse estimation of fader/EQ curves on Raveform and DJ Mix Dataset transitions |
| R3 | audio bridge | within one track, regenerate the middle 8 bars between a ramped tempo/key pair; ≈ 304k windows per pass (estimate) |
| R4 | planner cut grammar | shot boundaries + transition classes + beat grid mined from public aftermovies (research) or rule-based EDLs on Pexels (T0) |
| R5 | shot scorer | multi-view decision points (TVMCE, AIST, Jiku, pseudo-multicam: ~271k switches) + simulated phone/drone/stage degradations |
| R6 | video bridge | intra-shot inbetweening, programmatic transitions on Pexels clips, real gradual transitions |
| R7 | coupler | synthetic paired audio/video transitions (editor rule book as prior) + real alignments from music-driven edits |
| R8 | sync | simulated phone/drone capture of T0 masters |
| R9 | tagger | VLM + grounding pseudo-labels on Pexels with human verification |

**Gaps no public data fills:**
- an aftermovie dataset pairing raw footage, EDL and DJ soundtrack;
- synchronised phone + drone + stage festival capture;
- real DJ-mixer automation logs;
- commercial-safe EDM stems.

**Recommendation:** partner with 2–3 festivals or artists to capture:
- multi-source footage (an opt-in phone app, a drone, the broadcast feed);
- the soundboard master;
- the DJ's set log (track list + controller MIDI);
- the editor's EDL for the official aftermovie;

with contributor and performer releases.

---

## 10. Evaluation

| Level | Metric | Baseline / ablation |
|---|---|---|
| Edit | beat-hit rate of cuts (±70 ms; `beat_hit_rate`); cut density per section vs professional edits; shot-type n-gram divergence vs R4 statistics; mean shot quality; artist screen time | rule-based editor (cut every 2 bars, best available shot); VLX-Decide vs pointer head vs Qwen3-VL-Reranker |
| Audio transitions | phrase-aligned cue rate; BPM drift; Camelot distance; LUFS dip; low-end collision energy during overlap; FAD of transition windows vs Raveform real transitions; listening tests (pairwise preference) | rule-based EQ crossfade; DSP-only (no generated bridges) |
| Video bridges | endpoint LPIPS vs conditioning frames; FVD on held-out R6; warping error / flicker; QA rejection rate | RIFE interpolation; classic effects only; Wan2.1-VACE-1.3B |
| Audio–video coupling | **impact alignment error** (visual impact peak vs nearest downbeat; `impact_alignment_error`); transition-level retrieval accuracy z_a ↔ z_v; human sync rating | no transition tokens (adapters fed zeros); no beat-local adapter; no InfoNCE |
| System | wall-clock per aftermovie; GPU-min; failure/fallback rate | — |

---

## 11. Hardware and software stack

Sources: [omnimix_v100_compat.csv]({{artifact:bf3821b8-26e8-46e6-9718-ab37da2d7fcd}}) (32 rows) and [omnimix_training_stack.md]({{artifact:48f77956-3c12-409f-b33b-6dd51bdb9bc0}}). Estimates come from [omnimix_vram_estimator.py]({{artifact:708ff8bd-33f5-4884-8b99-35b588029100}}) (2,800 configurations in [omnimix_vram_estimates.csv]({{artifact:06b9da71-50e0-4e75-a316-2b7fbc7bffe3}}); checked against nine published figures in [omnimix_vram_sanity_checks.csv]({{artifact:4bd9d479-64b3-4709-9ae9-4395bb5a5b8d}})).

- **Pin:** `torch==2.14.x` from the cu126 index, the last prebuilt PyTorch with sm_70 (2.15 dropped Volta), with CUDA 12.x and Triton 3.8.0.
- **Library versions:** bitsandbytes 0.51.0, PEFT 0.22.0, diffusers 0.43.0, DeepSpeed 0.20.3 (ops JIT-built for 7.0). Their compatibility with torch 2.14 is assumed; test T1 checks it.
- **Do not install:** flash-attn, xformers ≥ 0.0.31, SGLang, torchao float8.
- **Triton:** `tl.dot` falls back to FMA below compute capability 8.0. Use Triton for pointwise fusion only.
- **QLoRA (NF4)** only when an fp16 base does not fit replicated. That is not needed for any primary pick.
- **VLM serving:** HF transformers fp16 by default, one replica per GPU. Throughput fallback: `vllm==0.19.1` in a separate torch 2.10 environment.

**Tests before committing:**
1. **T1 environment:** install the pinned versions; confirm `sm_70` in `get_arch_list()`.
2. **T2 topology:** `nvidia-smi topo -m` and nccl-tests.
3. **T3 throughput:** fp16 vs bf16 GEMM and SDPA throughput, to replace the assumed MFU.
4. **T4 SDPA guard:** confirm no fallback from the memory-efficient backend for every head dimension.
5. **T5 mixed precision:** inf-injection test of GradScaler under DDP, FSDP2 and DeepSpeed.
6. **T6 Triton and VLX:** Triton `tl.dot` correctness; VLX hybrid layers vs an fp32 CPU reference.
7. **T7 bitsandbytes:** NF4 accuracy and speed.
8. **T8 fp16 audit:** max|x| per module, NaN check, LPIPS vs fp32 for every generator and VLM.
9. **T9 memory calibration:** measured memory and step time, to refit the estimator.
10. **T10 sequence parallelism:** only if ≥ 5B at 720p/81 frames is ever needed.

---

## 12. Risks, open questions and limits of this spec

| Risk | Impact | Mitigation |
|---|---|---|
| bf16-trained generators overflow in fp16 (documented for HunyuanVideo, LTX-2.3, ACE-Step vocals, Qwen2.5-VL) | NaN/black output | T8 audit; fp32 islands; Wan2.1-VACE-1.3B and CogVideoX-2B (the only natively fp16-trained video DiT found, Apache-2.0, but with no first/last-frame conditioning) as safer fallbacks |
| Bridge quality at 0.7–2 s (training clips are 121 frames) | weak bridges | S0 test; generate longer and retime; classic-effects fallback |
| VLX kernels (flash-linear-attention, causal-conv1d) on sm_70 | trials blocked or slow | T6; Apache substitutes (OmDet-Turbo, Qwen3-VL-Reranker-2B); in-house pointer head |
| No aftermovie or multi-source festival data | planner/coupler trained on proxies | R4/R5/R7 proxies; partner capture for T0 ground truth |
| Synthetic DJ transitions ≠ real practice (UnmixDB was criticised on this point) | unnatural mixes | calibrate R1 with R2 estimates from real mixes; listening tests |
| License traps: MERT-v2, MuQ, madmom model files and DOVER are non-commercial; Rubber Band is GPL; WeDetect is GPL-3.0; OmAI and LTX-2.x cap commercial use at US$10M revenue; MTG-Jamendo is non-commercial | product blockers | the product-swap columns above; lineage manifest; legal review before shipping weights trained on T1 data |
| Software erosion (torch frozen at 2.14 / CUDA 12; V100 dropped by vLLM ≥ 0.20, xformers, DeepSpeed CI) | future components may not run | pin environments; source builds; budget a later GPU upgrade |
| Estimates, not measurements | budgets off by tens of percent (estimator ran 10–16 % under measured peaks at > 17k tokens) | T3/T9 calibration; 15 % headroom rule |

**Not yet specified or implemented:**
- soundtrack-assembly beam search;
- bar-level DP decoder;
- offline high-quality DSP renderer;
- ACE-Step adapter dimensions (read from its config at load);
- the renderer's colour and upscale models.

---

## 13. Deliverables index

- Architecture diagram: [omnimix_architecture.png]({{artifact:ae6f6f89-987a-4f0e-b083-101cdd0f0e2c}})
- Learned-core skeleton (planner, coupler, adapters, differentiable mixer, losses, metrics): [omnimix_core.py]({{artifact:1db62253-27db-46cd-a664-b056698ff393}}). Smoke test: [test_omnimix_core.py]({{artifact:4c519281-b4e3-4806-883f-f8d013233628}}). Output: [smoke_test_output.txt]({{artifact:d749fe94-ef52-4b17-b8e7-ced91b1ad7d6}}).
- Budgets: [omnimix_bridge_budget_estimates.csv]({{artifact:0f17c938-6bbd-41ad-b920-248fa46c22f5}}) and [omnimix_training_budget.csv]({{artifact:ba8060e3-08fc-43f5-a8f2-8fc72ad378b5}})
- Component survey (75 candidates): [omnimix_components.csv]({{artifact:3289c533-fdf5-4892-befe-99aa1aac086d}}) and [omnimix_components_notes.md]({{artifact:8467d20d-4828-4dcd-8ecf-f2d852fa24b8}})
- Dataset survey and recipes: [omnimix_datasets.csv]({{artifact:d0845e8e-3e48-4a83-867b-1b39aba83127}}) and [omnimix_data_recipes.md]({{artifact:597f2a27-f3e2-42d6-b4d8-27139d11c461}})
- V100 stack: [omnimix_v100_compat.csv]({{artifact:bf3821b8-26e8-46e6-9718-ab37da2d7fcd}}), [omnimix_training_stack.md]({{artifact:48f77956-3c12-409f-b33b-6dd51bdb9bc0}}), [omnimix_vram_estimator.py]({{artifact:708ff8bd-33f5-4884-8b99-35b588029100}}), [omnimix_vram_estimates.csv]({{artifact:06b9da71-50e0-4e75-a316-2b7fbc7bffe3}}) and [omnimix_vram_sanity_checks.csv]({{artifact:4bd9d479-64b3-4709-9ae9-4395bb5a5b8d}})

## 14. Next steps (first three weeks)

1. **Week 1 (S0):**
   - Run tests T1–T10 on the cluster.
   - fp16-audit Wan2.2-Fun-5B-InP, Wan2.1-VACE-1.3B, ACE-Step 1.5 (instrumental) and Qwen3-VL-8B.
   - Render 20 test bridges at 17/33/49 frames to settle the short-bridge question.
2. **Week 1–2:**
   - Build the R1 (synthetic DJ transitions) and R8 (sync) generators around `DifferentiableDJMixer`.
   - Download the Raveform / DJ Mix Dataset metadata and start R2 inverse estimation.
3. **Week 2–3:**
   - Pretrain the planner and coupler (S2) on R1/R4/R5/R7.
   - Start video-bridge LoRA (S3a) at 480p/33 frames.
   - Pilot VLX-Decide segment-candidate scoring against the pointer head on R5.
4. **In parallel:** contact festival or artist partners for multi-source capture with EDLs and set logs (the only route to commercial-safe planner and coupler ground truth).
