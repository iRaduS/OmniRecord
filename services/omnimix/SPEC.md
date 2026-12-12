# OmniMix — 24-hour build protocol (SPEC.md)

Owner: the orchestrator. Claude Code sessions must not edit this file; propose changes in reports. Amendments are dated (Section 9).
**Hard deadline: 13 Dec 2026 03:00 EET.** Full architecture: `docs/ARCHITECTURE.md` (spec v0.1). Data recipes: `docs/DATA_RECIPES.md`. V100 stack notes: `docs/TRAINING_STACK.md`.

## 1. Deliverables (by the deadline)
- **D1 Trained components:** video-bridge LoRA (Wan2.2-Fun-5B-InP), gated cross-attention adapters on the LoRA'd video model, audio-bridge LoRA (ACE-Step 1.5), planner + transition coupler (from scratch, `src/omnimix/core.py`), clip-tagger LoRA (Qwen3-VL-8B).
- **D2 Pipeline:** `omnimix` CLI — clips + tracks → 1–5 min aftermovie: sync & analysis → planner → coupler → DJ mix (+ generated audio bridges) → generated video bridges → renderer.
- **D3 Demo:** at least one 2–3 min aftermovie at 704p (1280×704) from held-out public inputs, plus ablation renders.
- **D4 Evaluation report:** metrics and ablations of Section 7; every number traceable to a file.

Priority if time runs short: D2+D3 with the video LoRA › planner+coupler › video adapters › ACE-Step LoRA › tagger LoRA. Each trained component must have a working fallback (base model or rules) so the pipeline always runs.

## 2. Components (local paths after download)
| Role | Model / module | Local path | Training |
|---|---|---|---|
| Video bridge | Wan2.2-Fun-5B-InP (start+end frame, 24 fps, Wan2.2-VAE 4×16×16 + 1×2×2 patch) via VideoX-Fun | `models/alibaba-pai__Wan2.2-Fun-5B-InP`, code `src/third_party/VideoX-Fun` | LoRA (fp16), then gated adapters |
| Video fallback | Wan2.1-VACE-1.3B (not downloaded unless needed) | — | — |
| Audio bridge | ACE-Step 1.5 (repaint with time-range mask, BPM/key control) | `models/ACE-Music__Ace-Step1.5`, code `src/third_party/ACE-Step-1.5` | LoRA (fp16; fp32 if NaN), instrumental only |
| Music analysis | beat_this / librosa, key (Krumhansl or S-KEY), Demucs v4 stems, energy/drop rules | pip | none |
| Music encoder | MERT-v2-FullSong (25 Hz, 1024-d) | `models/m-a-p__MERT-v2-FullSong` | frozen |
| Shot features | SigLIP 2 so400m (1152-d) | `models/google__siglip2-so400m-patch16-384` | frozen |
| Clip tagger | Qwen3-VL-8B-Instruct | `models/Qwen__Qwen3-VL-8B-Instruct` | LoRA on pseudo-labels |
| Grounding (trial) | VLX-Seek-1.5-10B with OmDet-Turbo boxes | `models/omlab__VLX-Seek-1.5-10B`, `models/omlab__omdet-turbo-swin-tiny-hf` | frozen; skip if kernels fail on sm_70 |
| Shot scorer (trial) | VLX-Decide-1.0-2B (segment candidates of one concatenated video) vs planner pointer head | `models/omlab__VLX-Decide-1.0-2B` | inference only; skip if kernels fail |
| Learned core | EditMixPlanner (52.2M), TransitionCoupler (41.0M), GatedCrossAttnAdapter, DifferentiableDJMixer | `src/omnimix/core.py` (28/28 CPU checks pass) | from scratch |

## 3. Hardware and precision
8× V100-SXM2-32GB granted to OmniMix until the deadline (check `nvidia-smi` anyway). fp16 everywhere with fp32 master weights for trainable parameters and dynamic loss scaling; never bf16; PyTorch SDPA (memory-efficient backend) — no FlashAttention/xformers. Default stack: Python 3.13 venv with torch 2.6.0+cu124 (verified on this host before); if a required package lacks cp313 wheels, a `uv`-installed Python 3.11/3.12 venv is acceptable — report the choice. DDP LoRA with gradient checkpointing, one sample per GPU; QLoRA (bitsandbytes NF4) only if a model does not fit in fp16.

**GPU allocation plan (amended A2):** L1 video LoRA on GPUs 0–5; GPU 6 for the ACE-Step LoRA (and tagging) while L1 runs; GPU 7 for smoke tests, the T04 data stage and planner/coupler training; after L1: L2 adapters on GPUs 0–5, the tagger LoRA on GPU 6, integration on GPU 7; final renders and evaluation on GPUs 0–7.

## 4. Data (public only; licence tiers T0 commercial-safe / T1 research-only / T2 unverified)
- **V1 training footage (T1, research-only):** festival aftermovies and concert edits fetched with `yt-dlp` (the user approved link fetching and accepted the platform-terms risk); target 300–400 videos of 1–8 min at ≤ 720p, shot-segmented into 2–4 s windows for the bridge LoRA and also mined for cut grammar (R4). Split 90/10 by source video (train/val). **Do not bulk-download Pexels for training:** the Pexels Terms forbid automated bulk collection of Pexels content for ML training without Pexels' permission (see `docs/DATA_SOURCES.md`).
- **Demo-test footage (T0):** 20–40 hand-picked Pexels clips (candidates in `docs/pexels_festival_candidates.csv`) that look like one festival night, downloaded individually as ordinary use under the Pexels License; never used for training.
- **A1 music:** electronic/dance tracks — MTG-Jamendo club/EDM subset (T1, research) and CC0/CC BY tracks (T0); target ≥ 300 tracks; ≥ 5 held out for the demo.
- **R real DJ mixes (T1):** a few hundred mixes from the Raveform and DJ Mix Dataset link lists via `yt-dlp`, with their track lists/alignments where provided (for inverse estimation, recipe R2).
- **E real edits (T1):** the same aftermovie/concert-edit set as V1 (one download serves both the bridge LoRA and cut-grammar mining, recipe R4).
- **Synthetic:** R1 DJ transitions with logged automation, R3 audio-bridge windows, R5 multi-source simulation, R7 paired audio/video transitions (see `docs/DATA_RECIPES.md`).
Every item goes in `data/manifests/*.csv` with source, licence and tier. Downloads compete for ~7–11 MB/s: model weights first, then V1 and A1, then R and E.

## 5. Task graph and time boxes (EET, 12–13 Dec; amended A2/A3)
| Task | Content | GPUs | Window |
|---|---|---|---|
| T01 | venvs, packages, VideoX-Fun/ACE-Step import checks, smoke-test scripts; smoke run after the weights land | 7 | 03:30–05:15 |
| T02 | data acquisition scripts + manifests + test downloads; then `fetch_data.sh` as a batch stage | CPU | 03:30–05:15, downloads to ~09:00 |
| T03 | R6 windows, captions, VideoX-Fun LoRA launcher, 6-GPU dry run → **L1** video LoRA (batch, ≤ 4 h) | 0–5 (6 for tagging) | 05:15–07:15, L1 ~08:00–12:00 |
| T04 | music analysis, R1/R3/R4/R5/R7 builders, loaders; then the T04 data stage (batch, ≤ 3 h) | 7 | 05:15–07:45, stage to ~10:45 |
| T05 | planner + coupler training and held-out evaluation; rule-based fallback; EDL and adapter interfaces | 7 | ~07:45–10:00 |
| T06 | ACE-Step 1.5 LoRA: setup + dry run, then training (batch, ≤ 2.5 h) + evaluation | 6 | ~07:45–09:45, training to ~12:45 |
| T09 | end-to-end pipeline v1 with fallbacks + demo v0 | 7 | ~10:00–12:30 |
| T08 | **L2** gated adapters on the LoRA'd video model: setup + dry run, then training (batch, ≤ 2 h) | 0–5 | after L1, ~12:00–13:30, L2 to ~15:45 |
| T07 | tagger LoRA on R9 agreement pseudo-labels (batch, ≤ 1 h 40 min) + VLX trials | 6 | after the ACE evaluation, ~12:45–16:30 |
| T10 | final integration, evaluation scripts; final renders + evaluation runs (batch, all 8 GPUs) | 7, then 0–7 | ~13:00–19:30 |
| T11 | final report (D4), README, licences | CPU | ~19:30–21:00 |
| — | buffer for failures and usage-limit waits | — | 21:00–03:00 |

## 6. Training defaults (tasks may tune; report every change)
- **Video LoRA (L1):** Wan2.2-Fun-5B-InP with VideoX-Fun's own InP masking (first/last frames kept), 480×832, 25–33 frames at 24 fps, LoRA rank 32 on attention + FFN linears, lr 1e-4, batch 1 per GPU, fp16, gradient checkpointing, ~3,000 steps or a 4 h cap, checkpoint every 250 steps (keep 5), resumable.
- **Adapters (L2):** 15 `GatedCrossAttnAdapter` (after every 2nd block, d_inner 512) on the L1 model, conditioned on coupler video tokens + beat-local music tokens (±0.3 s); ~1,500 steps; adapters + coupler trainable, base + LoRA frozen.
- **ACE-Step LoRA:** repaint objective on R3 windows, ~20k windows, instrumental only, fp16 (fp32 DiT fallback ~9.6 GB if NaN).
- **Planner + coupler:** `core.py` default config, AdamW lr 3e-4, cosine, batch to fit one V100, early stopping on held-out loss.
- **Tagger LoRA:** Qwen3-VL-8B, rank 16, on clips where SigLIP 2 and Qwen3-VL zero-shot tags agree; cap fps and `max_pixels`.

## 7. Evaluation and pre-registered expectations
Held-out data only (V1 val/demo-test, A1 held-out tracks, synthetic held-out seeds).
- **Video bridges** (≥ 100 held-out triplets, base vs L1 vs L1+L2): endpoint LPIPS and PSNR between generated first/last frames and the conditioning frames; frame-to-frame flicker; NaN/black rate; seconds per bridge. Expectation: L1 endpoint LPIPS ≤ base.
- **Audio:** transitions on downbeats (± 70 ms), BPM drift, LUFS dip, low-band collision energy; ACE-Step LoRA vs base on held-out R3 windows (MR-STFT to ground truth). Expectation: LoRA MR-STFT < base.
- **Planner/coupler:** cut beat-hit rate (expect ≥ 0.95 at ± 70 ms by construction), shot-choice accuracy, technique accuracy, automation L1, impact alignment error (expect < 1 beat on synthetic held-out), audio↔video transition retrieval top-1 from `z_audio`/`z_video`.
- **Ablations** on the demo-test inputs: rule planner vs learned; no adapters; no LoRA; DSP-only audio.
- **Gates:** a component that fails its expectation is still reported; the pipeline then uses its fallback (base model or rules) and the report says so.

## 8. Rules of the road
Follow `CLAUDE.md`. Multi-hour work (downloads, L1, L2) runs as launcher scripts executed by the batch job after a session exits; sessions write and smoke-test those launchers. Keep everything resumable and checkpointed.

## 9. Amendments
- **A1 (12 Dec 2026, before any training):** bridge-LoRA training footage moved from Pexels to link-fetched aftermovies/concert edits (T1), because the Pexels Terms forbid automated bulk collection for ML training. Pexels remains the source of hand-picked demo-test inputs only.
- **A2 (12 Dec 2026, before any training):** L1 runs on GPUs 0–5 (6 processes) instead of 0–6, so the ACE-Step LoRA can use GPU 6 in parallel and all 8 GPUs are free for L2 when L1 ends; cost ≈ 14 % fewer L1 steps.
- **A3 (12 Dec 2026, before any training):** task graph re-timed to the launched chain (§5): T06 on GPU 6; T09 after T05 on GPU 7; T08 after L1 on GPUs 0–5; T07 on GPU 6 after the ACE evaluation; T10 final renders/evaluation on all 8 GPUs; T11 final report.
