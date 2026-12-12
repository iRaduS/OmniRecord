# OmniMix: open pre-trained component survey (S1–S7)

Date: 11 Dec 2026. Target hardware: 8x Tesla V100 32 GB (Volta, sm_70, assumed PCIe without NVLink, fp16 only). Companion table: `omnimix_components.csv` (75 rows, 14 columns; exactly one `primary` and one `commercial_fallback` per slot).

## How the evidence was gathered
- Web search was used only to discover candidates. Every CSV row cites at least one URL fetched this session: the Hugging Face model API (license tag, safetensors parameter count per dtype, creation date), model cards and LICENSE files (HF raw / raw.githubusercontent.com), GitHub issues and PRs (keyword search API and connector), arXiv API abstracts, and the PyTorch GitHub release notes.
- `weights_dtype_or_training_precision` reports the dtype of the published weights (HF safetensors metadata) unless a card states the training precision. Training precision is mostly **unverified**.
- No model was run. Every V100/fp16 statement is documentary (READMEs, issues, PRs) and needs a smoke test on the actual cards.
- HF safetensors parameter totals include every stored module (encoders, VAEs), so they can exceed the headline size.
- Slots S1, S3 and S5 cover several sub-functions (generator / joint-AV reference / interpolation; beat / structure / key / stems / sync / stretch; VLM / grounding / shot detection / quality), so they list more than six rows: two to four per sub-function.

## Cross-cutting V100 constraints (apply to every slot)
1. **PyTorch pin.** PyTorch 2.11 (23 Mar 2026) removed Volta from the cu128/cu129 wheels; cuDNN 9.15.1 is incompatible with Volta. PyTorch 2.15 (28 Oct 2026) stopped building cu126/cu130 wheels, and CUDA 13 wheels need Turing or newer. **`torch==2.14.0` from the cu126 index is therefore the last prebuilt PyTorch that runs on these GPUs.** Any component that needs torch 2.15+ or CUDA 13 needs a source build. VLX-Decide's reference environment (torch 2.10.0+cu126) and Stable Audio 3's default install (torch 2.7.1+cu126) are compatible.
2. **No bf16 compute.** Nearly every 2025–26 checkpoint here ships BF16 or F32 weights. Recommended policy: fp16 weights with fp32 islands (norms, softmax, final projections, text encoders); NaN/Inf guards on every generator output; fp32 fallback for small modules. Evidence of fp16 failures:
   - ACE-Step 1.5 vocal path produces NaN in fp16 (#1243).
   - Qwen2.5-VL in fp16 produces inf/nan (#1033).
   - The T5 family is known to overflow in fp16 (transformers #9295), which is relevant to Wan's umT5 text encoder.
3. **No FlashAttention-2/3.** The official Wan code fails on V100 (Wan2.1 issues #25/#46). Use PyTorch SDPA and cap token counts; the Qwen-VL V100 OOM in #1157 was fixed by lowering `max_pixels`. Stable Audio 3 Medium hard-requires FA2.
4. **No FP8/NVFP4 compute.** fp8, NVFP4 and INT8 variants (LTX-2.5 `fp8-cast`, Ovi fp8, VideoX-Fun `qfloat8`) save memory only; they do not accelerate Volta.
5. **Hybrid linear-attention backbones** (Qwen3.5 family: VLX-Decide, VLX-Seek, WeMM-Video, Qwen3.5-9B) depend on flash-linear-attention (Triton) and causal-conv1d. causal-conv1d's default CUDA arch list starts at sm_75, so V100 needs a source build or slow PyTorch fallbacks (unverified).
6. **Tooling.** DiffSynth-Studio maintainers declined V100 support (PR #1710, Sep 2026: "V100 does not support BF16"). VideoX-Fun is the only video stack found that documents V100 and fp16.
7. **Size versus 32 GB.** Models whose fp16 weights exceed ~20 GB need FSDP or sequence parallelism across PCIe GPUs, or CPU offload. This affects 14B video DiTs (~28 GB), LTX-2.5 22B (~44 GB), MOVA 32B MoE and MiniMax-H3 33B. That is workable offline, not for iteration.

## S1 video_bridge
**Primary: Wan2.2-Fun-5B-InP (VideoX-Fun).**
- Licence: Apache-2.0.
- Capability: conditions on a start **and** end image; trained on 121 frames at 24 fps.
- Size: ~5B parameters, about 10 GB in fp16, so it fits one V100.
- V100 evidence: it is the only video stack found that documents V100. The README lists V100 among tested GPUs, the predict scripts say to switch `weight_dtype` to float16 on V100, and the maintainer confirmed (issue #129) that it runs in fp16 on a 32 GB V100 with PyTorch attention.
- Tooling: official LoRA scripts and FSDP sharding.
- fp16 risks:
  - The weights are bf16-native. No fp16 NaN report was found, but stability is not verified either.
  - Keep the umT5 encoder in fp32, or precompute and cache prompt embeddings.
  - Bridges of 0.5–2 s (about 13–49 frames at 24 fps) are far shorter than the 121-frame training length. Quality at short lengths must be tested; the alternative is to generate ~2–5 s and retime.

**Commercial-safe fallback: Wan2.1-VACE-1.3B** (Apache-2.0).
- Its `firstlastframe` and `firstlastclip` extension modes condition on the *tail clip* of shot A and the *head clip* of shot B, which gives motion continuity rather than just two stills.
- 480P (~81x480x832).
- At 1.3B it carries the least memory and numeric risk.
- Needs an SDPA patch or the diffusers port.

**Other rows.**
- Wan2.1-FLF2V-14B: quality ceiling at 720P; needs multi-GPU on V100.
- Joint audio-video architecture references: LTX-2.5, Ovi, JavisDiT++ (smallest coupled AV model surveyed, 2.1B), MOVA, UniVerse-1 (stitches a video expert with a *music* expert).
- Audio-conditioning reference: Wan2.2-S2V.
- Transition methods: SAGE and SEINE.
- Non-diffusion safety nets: RIFE (MIT, `--fp16`) and FILM (Apache-2.0, TensorFlow 2, archived).
- **Reject MiniMax-H3**: its licence excludes the EU, UK, Republic of Korea and the USA, and it is 33B BF16.

**Correction.** Wan 2.5, 2.6, 2.7 and 3.0 have **no open weights**. The Wan-AI HF organisation lists 27 repos, all Wan 2.1/2.2 plus Animate-2 and Wan-Dancer (checked via the HF API on 11 Dec 2026). Several 2026 web pages wrongly claim Apache-2.0 Wan 2.7 weights.

| Role | Component | License | Commercial | Params |
|---|---|---|---|---|
| primary | Wan2.2-Fun-5B-InP (VideoX-Fun, start+end-frame I2V) | Apache-2.0 | yes | ~5B (from model name; HF safetensors count not exposed) |
| commercial_fallback | Wan2.1-VACE-1.3B (firstlastframe / firstlastclip extension) | Apache-2.0 | yes | 1.3B Wan DiT + VACE blocks (HF safetensors: 1.42B F32 + 0.73B BF16) |
| reference | Wan2.1-Fun-V1.1-1.3B-InP | Apache-2.0 | yes | ~1.3B (from model name) |
| reference | Wan2.1-FLF2V-14B-720P | Apache-2.0 | yes | 14B DiT (HF safetensors total 16.4B incl. other modules) |
| reference | LTX-2.5 (22B joint audio+video DiT) | LTX-2.x Community License (repo code Apache-2.0) | conditional | 22B transformer + Gemma 4 12B text encoder + video/audio VAEs (README file list) |
| reference | Ovi / Ovi 1.1 (twin-backbone audio-video) | Apache-2.0 | yes | 11.66B BF16 (HF safetensors); 5B audio branch |
| reference | JavisDiT++ (JavisDiT-v1.0) | MIT | yes | 2.1B (built on Wan2.1-T2V-1.3B) |
| reference | MOVA (360p / 720p) | Apache-2.0 | yes | 32B MoE, 18B active (arXiv 2602.08794) |
| reference | UniVerse-1-Base | Apache-2.0 | yes | 7.05B (F32 safetensors) |
| reference | Wan2.2-S2V-14B (audio-driven video) | Apache-2.0 | yes | 16.3B BF16 (HF safetensors) |
| reference | SAGE (structure-aware generative transitions) | no LICENSE file in code repo | unclear | unverified (builds on FCVG / SVD-XT-1.1) |
| reference | SEINE (generative transition model) | Code Apache-2.0; README: weights open for research and allow free commercial use | conditional | unverified (LaVie-based latent video diffusion) |
| reference | RIFE (Practical-RIFE 4.25/4.26) | MIT (code and linked models) | yes | unverified (lightweight flow CNN) |
| reference | FILM (Frame Interpolation for Large Motion) | Apache-2.0 | yes | unverified |
| reject | MiniMax-H3 (H3-Base-FL2VA) | MiniMax H3 Community License Agreement | conditional | 33.1B BF16 (HF safetensors); encoder uses Qwen3-VL-32B hidden states |

## S2 audio_bridge
**Primary: ACE-Step 1.5** (MIT; the card says it was trained on licensed and royalty-free/public-domain music).
- Fit: `repaint` with an explicit `[repainting_start, repainting_end]` mask infills a bridge between the end of track A and the start of track B in one waveform. `complete`/extend is also available.
- Control: duration, BPM, key/scale and time signature.
- Output: 48 kHz by default.
- Tooling: official LoRA training.
- V100 risk:
  - Pre-Ampere GPUs fall back to fp16. Vocal (lyrics) generation produced NaN latents in fp16 (issue #1243, also reported by a V100 user), while instrumental generation worked. DJ bridges are instrumental.
  - Fix PRs are still open: fp32 lyric encoder (#1352/#1377), LM fp16 range (#1353), `ACESTEP_DTYPE` override (#1312).
  - Set `ACESTEP_USE_FLASH_ATTENTION=false`.
  - fp32 fits if needed: the 2B DiT is ~9.6 GB and the XL 4B ~20 GB.

**Commercial-safe fallback: Magenta RealTime 2** (Apache-2.0 code, CC-BY-4.0 weights).
- Fit: continues track A from its audio context while style embeddings (text/audio) and per-frame MIDI steer toward track B.
- Output: 48 kHz stereo codec.
- V100 risk: JAX/MLX backends only, with no PyTorch path. JAX on Volta is unverified, and fine-tuning is "coming soon".

**Other rows.**
- Stable Audio 3: inpainting/continuation, 44.1 kHz. Licence is conditional (free below US$1M annual revenue). Medium requires FA2; Small-Music runs on CPU. The revenue threshold comes from Stability's own explainer pages returned by web search; the HF LICENSE file is gated (HTTP 401).
- Magenta RT 3 (audio-to-audio accompaniment, released 7 Dec 2026).
- MusicGen-Stereo: CC-BY-NC, research baseline.
- YuE2: rejected (NC and song-oriented).

| Role | Component | License | Commercial | Params |
|---|---|---|---|---|
| primary | ACE-Step 1.5 (2B DiT + 5 Hz LM; XL 4B DiT) | MIT | yes | DiT base 2.39B (BF16); XL DiT 4.99B (F32); LM 0.6B or 4B |
| commercial_fallback | Magenta RealTime 2 (mrt2_base / mrt2_small) | Code Apache-2.0; weights CC-BY-4.0 | yes | 2.4B base / 230M small |
| reference | Magenta RealTime 3 (mrt3_base, audio-to-audio) | Code Apache-2.0; weights CC-BY-4.0 | yes | 2.3B streaming encoder-decoder |
| reference | Stable Audio 3 (Medium / Small-Music) | Stability AI Community License (code MIT) | conditional | 1.4B Medium / 433M Small-Music (README); HF safetensors F32 2.31B / 0.57B incl. autoencoder |
| reference | MusicGen-Stereo-Large | CC-BY-NC-4.0 (weights) | no | 3.3B |
| reject | YuE2-3B | CC-BY-NC-4.0 | no | 3.63B BF16 |

## S3 music_analysis (toolchain)
**Primary: All-In-One (allin1).** MIT code and HF weights. One pass gives tempo, beats, downbeats, section boundaries and labels. It needs NATTEN (sm_70 support unverified), the madmom DBN (BSD code; madmom *model files* are CC-BY-NC-SA) and Demucs. It has **no EDM `drop` label**: add EDMFormer (research; official code not located) or an energy rule on stems.

**Commercial-safe fallback: Beat This!** (MIT code and weights; pure PyTorch; runs on CPU or GPU) for the beat grid, plus energy/novelty segmentation.

**Companion tools (rows in the CSV).**
- Key: S-KEY (MIT); Essentia (AGPL).
- Stems: Demucs v4 (MIT, unmaintained); MSST RoFormers (weight licences vary); SAM-Audio (custom licence) to remove crowd noise.
- Sync: audfprint or audalign (MIT) for the coarse offset, then synctoolbox (MIT) multiscale DTW for fine alignment and drift.
- Time-stretch/pitch-shift: Rubber Band (GPL or commercial licence) for research; Signalsmith Stretch (MIT, best for 0.75x–1.5x) or Bungee (MPL-2.0) for a product.

**V100 risk:** low. Most of these are CPU or small fp32 models.

| Role | Component | License | Commercial | Params |
|---|---|---|---|---|
| primary | All-In-One (allin1, harmonix-all) | MIT (code; HF weights tagged MIT) | yes | unverified (8-fold ensemble of neighborhood-attention transformers on Demucs stems) |
| commercial_fallback | Beat This! (beat_this, final0) | MIT (code and published weights) | yes | unverified (small transformer) |
| reference | SongFormer | Code CC-BY-4.0; depends on MuQ weights (CC-BY-NC-4.0) and MusicFM (MIT) | no | HF safetensors 0.69B F32 (includes SSL front-ends) |
| reference | EDMFormer (EDM-98 taxonomy) | unverified (official code not located; third-party C++ port exists) | unclear | unverified (transformer on SSL embeddings) |
| reference | S-KEY (skey) | MIT | yes | unverified |
| reference | Essentia (KeyExtractor, RhythmExtractor, TF models) | AGPL-3.0 | conditional | n/a (DSP library + TF models) |
| reference | madmom | Code BSD-style; all model/data files CC-BY-NC-SA-4.0 | no | n/a |
| reference | Demucs v4 (HT-Demucs / htdemucs_ft) | MIT (code; weight terms not separately stated) | yes | unverified |
| reference | Music-Source-Separation-Training (BS-/Mel-RoFormer, SCNet, MDX23C) | MIT (code); pretrained weight licences vary (unverified) | conditional | model-dependent |
| reference | SAM-Audio (Segment Anything Audio) | SAM License (Meta custom, Nov 2025) | conditional | unverified (gated) |
| reference | audalign | MIT | yes | n/a |
| reference | audfprint | MIT | yes | n/a |
| reference | Sync Toolbox (synctoolbox) | MIT (pyproject) | yes | n/a |
| reference | Rubber Band Library (R3 engine) + pyrubberband | GPL-2.0-or-later (commercial licence offered by Breakfast Quay); pyrubberband ISC wrapper | conditional | n/a |
| reference | Signalsmith Stretch | MIT | yes | n/a |
| reference | Bungee | MPL-2.0 | yes | n/a |

## S4 music_encoder
**Primary (research): MERT-v2-FullSong** (Sep 2026).
- 25 Hz frames, 1024-d, 24 layers, 632M parameters.
- Context: whole songs of 30–360 s, which suits planner audio tokens.
- Licence: CC-BY-NC-4.0, so research use only.
- V100: use SDPA instead of the FA2 flag; 632M in fp16 is light.

**Commercial-safe fallback: MusicFM** (MIT/Apache code; HF weights tagged MIT). 25 Hz frames from 24 kHz audio. Prefer the FMA-large-trained checkpoint for data provenance.

**Other rows:** MuQ (NC), CLAP-music (Apache, clip-level), Dasheng 1.2B (Apache, general audio), OMAR-RQ (NC-SA).

**Design note:** licence is the deciding axis; all candidates are small. Put a projection layer in front of the planner so MERT can be swapped for MusicFM.

| Role | Component | License | Commercial | Params |
|---|---|---|---|---|
| primary | MERT-v2-FullSong | CC-BY-NC-4.0 | no | 632M (F32 safetensors), 24 layers, 1024-d |
| commercial_fallback | MusicFM (25 Hz; FMA and MSD checkpoints) | Code MIT + Apache-2.0 (flash_conformer.py); HF weights tagged MIT | yes | unverified |
| reference | MuQ / MuQ-MuLan | Code MIT; weights CC-BY-NC-4.0 | no | MuQ-large 0.33B (F32) |
| reference | LAION CLAP (larger_clap_music) | Apache-2.0 (weights); code CC0-1.0 | yes | unverified (HTSAT audio + RoBERTa text) |
| reference | Dasheng 1.2B | Apache-2.0 | yes | 1.13B (F32) |
| reference | OMAR-RQ (multifeature 25 Hz) | Weights CC-BY-NC-SA-4.0; code AGPL-3.0 | no | unverified |

## S5 perception
**Primary tagger: Qwen3-VL-8B-Instruct** (Apache-2.0).
- Uses standard attention, so SDPA works on V100. Video sampling (fps / frames / pixels) is controllable.
- Risks:
  - fp16 inf/nan was documented for Qwen2.5-VL (#1033); not verified for Qwen3-VL.
  - V100 OOM without FlashAttention (#1157).
- Mitigation: LoRA in fp16 with fp32 vision tower and norms; cap fps and `max_pixels`; validate on a held-out clip set before trusting tags.

**Commercial-safe fallback: LLaVA-OneVision-1.5-8B-Instruct** (Apache-2.0; training data published, so provenance can be audited). It uses the same Qwen3 LLM family, so fp16 risk is shared. InternVL3.5-8B is the third option.

**Upgrade path: WeMM-Video-9B** (Apache-2.0, 17 Nov 2026) adds the clip soundtrack to video understanding. It is blocked on V100 by the hybrid-kernel risk.

**Shot boundaries, quality and encoders.**
- Shot boundaries: TransNetV2 (MIT) and PySceneDetect (BSD-3).
- Quality: UVQ 1.5 (Apache-2.0) for a product; DOVER (S-Lab, non-commercial) for research; LAION aesthetic predictor (Apache-2.0) as a cheap prior.
- Encoders: SigLIP 2 (Apache-2.0) and V-JEPA 2 (MIT).

| Role | Component | License | Commercial | Params |
|---|---|---|---|---|
| primary | Qwen3-VL-8B-Instruct | Apache-2.0 | yes | 8.77B (BF16 safetensors) |
| commercial_fallback | LLaVA-OneVision-1.5-8B-Instruct | Apache-2.0 | yes | 8.53B (BF16) |
| reference | InternVL3.5-8B | Apache-2.0 | yes | 8.53B (BF16) |
| reference | WeMM-Video-9B (audio-visual) | Apache-2.0 | yes | 10.49B BF16 (HF safetensors; 19.54 GiB) |
| reference | Qwen3.5-9B (native multimodal) | Apache-2.0 | yes | 9.65B (BF16) |
| reference | VLX-Decide-1.0-2B (preview) | OmAI Model License v1.0 (Apache-2.0-derived) | conditional | 2.21B (1.88B text, 0.33B vision; BF16) |
| reference | VLX-Seek-1.5-10B | OmAI Model License v1.0 | conditional | 10.0B (BF16); 0.6B and 3B sizes planned, not released |
| reference | SigLIP 2 (so400m-patch16-384) | Apache-2.0 | yes | 1.14B incl. text tower (F32) |
| reference | V-JEPA 2 (ViT-L fpc64-256) | MIT | yes | 0.33B (F32) |
| reference | TransNetV2 | MIT | yes | unverified (small 3D CNN) |
| reference | PySceneDetect | BSD-3-Clause | yes | n/a |
| reference | UVQ 1.5 (Universal Video Quality) | Apache-2.0 | yes | unverified |
| reference | DOVER | S-Lab License 1.0 (non-commercial) | no | unverified |
| reference | LAION improved aesthetic predictor (CLIP+MLP) | Apache-2.0 | yes | small MLP on CLIP ViT-L/14 |
| reference | OmDet-Turbo (swin-tiny, transformers) | Apache-2.0 | yes | 115M (F32) |
| reference | Qwen3-VL-Reranker-2B (multimodal reranker) | Apache-2.0 | yes | 2.13B (BF16) |

## VLX-Seek and VLX-Decide (OmAI Lab): facts from model cards, config.json and LICENSE
| Item | VLX-Decide-1.0-2B | VLX-Decide-1.0-27B | VLX-Seek-1.5-10B |
|---|---|---|---|
| Released (HF) | 29 Nov 2026 (preview; open-sourced 8 Dec) | 1 Dec 2026 (preview) | 22 Jul 2026 |
| Params / dtype | 2.21B (1.88B text, 0.33B vision) BF16; FP32 readout | 26.09B BF16 | 10.0B BF16 |
| Backbone (config.json) | qwen3_5_text, 24 layers, hidden 2048, 3:1 linear (Gated DeltaNet):full attention; qwen3_5_vision | qwen3_5_text, 64 layers, hidden 5120 | qwen3_5_text, 32 layers, hidden 4096; Qwen3.5 vision |
| Inputs | state text/JSON, images, videos | same | image + text; region proposals |
| Outputs | calibrated probabilities over up to 255 candidates in one forward pass; question types `choice`, `noul` (binary), `score` (ordinal) | same | grounded regions / counts; explicit `None` |
| Candidate formats | text; bbox/point/polygon/trajectory on an image or a video frame; **video segment** `{"segment":{"video":0,"start":s,"end":e}}`; **inline image or clip** `{"image":...}` / `{"video":...}` with `render="media"` (the candidate readout is then skipped and Mixture of Readouts falls back to the code readout) | same | n/a |
| Software | PyTorch 2.10.0+cu126, transformers 5.17.0, flash-linear-attention 0.5.2, causal-conv1d 1.7.0, Triton 3.8.0; evaluated on 8x H100 | same | FLA kernels; platforms documented: A100/RTX 4090, Ascend 910B, Apple MPS |
| V100 fit | ~4.4 GB weights, but hybrid kernels need sm_70 builds (unverified) | ~52 GB in fp16, so it does not fit one V100 | ~20 GB in fp16 plus the proposal detector; kernel risk as for Decide |
| Training / LoRA | none released | none released | unverified |

**Answer to "can VLX-Decide candidates be images or video clips?"** Yes.
- Candidates can be time **segments of a supplied video**, or **inline images/clips** (`render="media"`).
- The inline path loses the candidate-readout head; the card says MoR falls back to the code readout. Whether accuracy drops on that path is unverified.
- Practical OmniMix encoding: concatenate candidate shots into one contact-sheet video and pass them as `segment` candidates, which keeps the gated candidate readout. Compare against inline clips in a pilot.

**OmAI Model License v1.0** (read from the LICENSE file).
- Apache-2.0-style copyright and patent grant, plus Section 5 "Commercial Use Limitation".
- Commercial use is permitted **only while the licensee's annual revenue is below US$10,000,000**. At or above that, a separate written commercial licence from OmAI is required.
- Non-commercial research and evaluation are permitted regardless of revenue.
- Fine-tunes and merges that modify the weights are Derivative Works, and using an adapter with the Work counts as use of the Work.
- Commercial use is defined broadly, including internal business operations and paid hosted services.
- A secondary blog that calls the licence CC BY-NC-SA 4.0 is contradicted by the LICENSE file.

**Further correction to prior context.** "VLX-Seek 1.5-10B" means *version 1.5, 10B parameters*, not a 1.5B–10B size range. Sizes of 0.6B and 3B are planned but not released.

**WeDetect is GPL-3.0.** VLX-Seek's default region detector carries a GPL-3.0 licence (HF metadata). Pass `--bbox-list` from a permissive detector instead.

**Commercial-safe substitutes (CSV rows):**
- Qwen3-VL-Reranker-2B (Apache-2.0): pairwise text/image/video candidate scoring. It needs N passes instead of one 255-way pass, which is fine offline.
- OmDet-Turbo (Apache-2.0, same lab): open-vocabulary detection and proposals.

**Recommendation:** keep both VLX models as research trials (role `reference`) behind a scorer/grounder interface, with the two substitutes as product paths.

## S6 dj_mixing
**Primary: DJtransGAN** (MIT code; pre-trained model released).
- A differentiable fader and 3-band EQ, conditioned on cue points; it is the template for the planner's mix-plan head.
- Small fp32 model, so no V100 risk.
- Its training mixes cannot be redistributed, so retrain on owned or public data before any product use.

**Commercial-safe fallback: dasp-pytorch** (Apache-2.0). Build our own differentiable DJ renderer (filter sweeps, EQ swaps, echo-out via reverb/delay) trained on our own data. Run the DSP in fp32.

**Other rows:**
- CUE-DETR and the EDM-CUE dataset (MIT; 21k cue points over 4,710 EDM tracks).
- Automix (MIT).
- djmix-analysis (no licence; aligns DJ mixes to source tracks to derive labels).
- FXencoder mixing style transfer (MIT).
- Diff-MST (CC-BY-NC-SA).
- DJustify (MIT; Oct 2026; LLM planner with a deterministic verifier).

| Role | Component | License | Commercial | Params |
|---|---|---|---|---|
| primary | DJtransGAN (differentiable DJ mixer + GAN) | MIT (code) | conditional | unverified (small) |
| commercial_fallback | dasp-pytorch (differentiable audio signal processors) | Apache-2.0 | yes | n/a (parametric DSP) |
| reference | CUE-DETR + EDM-CUE dataset | MIT (code, checkpoints, dataset metadata) | yes | 41.6M (F32) |
| reference | Automix (switch-point detection) | MIT | yes | n/a (rule/feature-based) |
| reference | djmix-analysis (mix-to-track subsequence alignment) | no LICENSE file | unclear | n/a |
| reference | Music Mixing Style Transfer (FXencoder) | MIT | yes | unverified |
| reference | Diff-MST (differentiable mixing style transfer) | CC-BY-NC-SA-4.0 | no | unverified |
| reference | DJustify (LLM reason-and-verify DJ planner) | MIT | yes | n/a (LLM agent) |

## S7 av_coupling_refs
**Primary: MusicInfuser** (Apache-2.0 code; CVPR 2026).
- Adapts a pre-trained video DiT to music input by training only layers selected with an influence criterion.
- This is the closest template for injecting music and transition tokens into the bridge generator.
- The reference training needs ~80 GB on one A100, so reimplement the idea as LoRA plus cross-attention adapters on Wan-1.3B/5B on V100.

**Commercial-safe fallback: TempoTokens** (MIT; AAAI 2024). A lightweight adaptor maps audio-encoder features into the text-to-video conditioning space; a minimal baseline for token injection.

**Joint audio-video coupling designs (S1 rows):**
- LTX-2: bidirectional AV cross-attention with 1D temporal RoPE and cross-modal AdaLN.
- Ovi: blockwise bidirectional cross-attention with scaled RoPE.
- JavisDiT++: temporal-aligned RoPE plus modality-specific MoE.
- MOVA and UniVerse-1.

**Editing and alignment references:**
- AutoTransition: transition-type recommendation from shots plus audio; dataset CC-BY-4.0; code unlicensed.
- BEAT: elastic bar-level shot-to-music alignment via Bar-DP; Apache-2.0.
- CutClaw: agentic music-synchronised editing; no licence.
- MVAA: beat-aligned editing with video inpainting; no licence.
- Wan-Dancer: music-to-dance generation; Apache-2.0.
- PE-AV: Apache-2.0 joint audio-video-text embedding, usable to score shot–music compatibility and to supervise transition-token alignment.

| Role | Component | License | Commercial | Params |
|---|---|---|---|---|
| primary | MusicInfuser (music-conditioned video diffusion adapter) | Apache-2.0 (code); Mochi base Apache-2.0 (unverified this session) | yes | adapters on Mochi (10B base, unverified) |
| commercial_fallback | TempoTokens (audio-to-video adaptor, AAAI 2024) | MIT | yes | lightweight adaptor (unverified size) |
| reference | AutoTransition (video transition recommendation) | Code: no LICENSE file; dataset CC-BY-4.0 (HF) | unclear | unverified |
| reference | BEAT (MuVA encoder + Bar-DP) | Apache-2.0 (repo) | yes | unverified (compact alignment encoder) |
| reference | CutClaw (agentic music-synchronized editing) | no licence detected (GitHub metadata) | unclear | n/a (multi-MLLM agent) |
| reference | MVAA (Let Your Video Listen to Your Music!) | no LICENSE file | unclear | unverified |
| reference | Wan-Dancer-14B (music-to-dance) | Apache-2.0 | yes | 14B class (HF safetensors count not exposed) |
| reference | PE-AV (Perception Encoder Audio-Visual) | Apache-2.0 | yes | 2.23B (large, F32); small/base variants |

## Unverified items (need hands-on checks)
- fp16 numerical stability on V100 for every bf16-trained generator. No model was run; only ACE-Step 1.5 (vocal path) and Qwen2.5-VL have documented fp16 NaN reports.
- Wan2.2-Fun-5B-InP exact parameter count, checkpoint dtype, and quality at bridge lengths far below its 121-frame training length.
- NATTEN (All-In-One), flash-linear-attention and causal-conv1d (VLX, WeMM-Video, Qwen3.5) on sm_70; JAX/XLA on Volta (Magenta RT).
- VLX-Decide accuracy with inline clip candidates (`render="media"`) compared with segment candidates; VLX-Seek/Decide LoRA feasibility (no training code released; both are previews).
- EDMFormer official code and licence (only a third-party C++ port was found).
- Demucs v4 weight terms, MSST checkpoint licences, CLAP clip length, Dasheng frame rate, MusicFM parameter count.
- Stable Audio 3 licence text: the HF LICENSE file is gated (401); terms taken from Stability's explainer pages returned by web search.
- Training precision for most models: the CSV reports stored weight dtype.

## Sources
All URLs below were retrieved this session; one first-party Stability AI page was returned by web search. Primary sources only: HF model API and cards, GitHub READMEs, LICENSE files and issues, arXiv API, PyTorch release notes.
- https://huggingface.co/api/models/alibaba-pai/Wan2.2-Fun-5B-InP
- https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-InP/raw/main/README.md
- https://raw.githubusercontent.com/aigc-apps/VideoX-Fun/main/README.md
- https://raw.githubusercontent.com/aigc-apps/VideoX-Fun/main/examples/wan2.2_fun/predict_i2v.py
- https://github.com/aigc-apps/VideoX-Fun/issues/129
- https://huggingface.co/api/models/Wan-AI/Wan2.1-VACE-1.3B
- https://raw.githubusercontent.com/ali-vilab/VACE/main/README.md
- https://raw.githubusercontent.com/ali-vilab/VACE/main/UserGuide.md
- https://github.com/Wan-Video/Wan2.1/issues/46
- https://huggingface.co/api/models/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP
- https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP/raw/main/README.md
- https://huggingface.co/api/models/Wan-AI/Wan2.1-FLF2V-14B-720P
- https://huggingface.co/Wan-AI/Wan2.1-FLF2V-14B-720P/raw/main/README.md
- https://github.com/Wan-Video/Wan2.1/issues/25
- https://github.com/Wan-Video/Wan2.1/issues/162
- https://github.com/Wan-Video/Wan2.1/issues/5
- https://huggingface.co/api/models/Lightricks/LTX-2.5
- https://raw.githubusercontent.com/Lightricks/LTX-2/main/README.md
- https://raw.githubusercontent.com/Lightricks/LTX-2/main/LICENSE-2_x
- http://export.arxiv.org/api/query?id_list=2601.03233,2602.08794,2602.19163,2601.04151&max_results=4
- https://huggingface.co/api/models/chetwinlow1/Ovi
- https://huggingface.co/chetwinlow1/Ovi/raw/main/README.md
- https://raw.githubusercontent.com/character-ai/Ovi/main/README.md
- https://huggingface.co/api/models/JavisVerse/JavisDiT-v1.0-jav
- https://raw.githubusercontent.com/JavisVerse/JavisDiT/main/README.md
- https://huggingface.co/api/models/OpenMOSS-Team/MOVA-360p
- https://raw.githubusercontent.com/OpenMOSS/MOVA/main/README.md
- https://huggingface.co/api/models/dorni/UniVerse-1-Base
- https://huggingface.co/dorni/UniVerse-1-Base/raw/main/README.md
- https://huggingface.co/api/models/Wan-AI/Wan2.2-S2V-14B
- https://huggingface.co/Wan-AI/Wan2.2-S2V-14B/raw/main/README.md
- https://github.com/Wan-Video/Wan2.2/issues/118
- https://github.com/Wan-Video/Wan2.2/issues/372
- http://export.arxiv.org/api/query?id_list=2510.24667,2508.01698,2310.20700,2408.13413,2412.11755&max_results=5
- https://raw.githubusercontent.com/kan32501/SAGE/main/README.md
- https://raw.githubusercontent.com/Vchitect/SEINE/main/README.md
- https://raw.githubusercontent.com/hzwer/Practical-RIFE/main/README.md
- https://raw.githubusercontent.com/hzwer/Practical-RIFE/main/inference_video.py
- https://raw.githubusercontent.com/google-research/frame-interpolation/main/README.md
- https://huggingface.co/api/models/MiniMaxAI/MiniMax-H3
- https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/README.md
- https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/LICENSE
- https://huggingface.co/api/models/ACE-Music/Ace-Step1.5
- https://huggingface.co/ACE-Music/Ace-Step1.5/raw/main/README.md
- https://raw.githubusercontent.com/ace-step/ACE-Step-1.5/main/README.md
- https://raw.githubusercontent.com/ace-step/ACE-Step-1.5/main/docs/en/INFERENCE.md
- https://github.com/ACE-Music/ACE-Step-1.5/issues/1243
- https://github.com/ACE-Music/ACE-Step-1.5/pull/1377
- https://huggingface.co/api/models/google/magenta-realtime-2
- https://huggingface.co/google/magenta-realtime-2/raw/main/README.md
- https://raw.githubusercontent.com/magenta/magenta-realtime/main/README.md
- https://raw.githubusercontent.com/magenta/magenta-realtime/main/docs/models.md
- https://huggingface.co/api/models/google/magenta-realtime-3
- https://huggingface.co/google/magenta-realtime-3/raw/main/README.md
- https://huggingface.co/api/models/stabilityai/stable-audio-3-medium
- https://raw.githubusercontent.com/Stability-AI/stable-audio-3/main/README.md
- http://export.arxiv.org/api/query?id_list=2605.17991,2605.18613&max_results=2
- https://stability.ai/explainers/can-ai-generated-music-be-used-commercially
- https://huggingface.co/api/models/facebook/musicgen-stereo-large
- https://huggingface.co/facebook/musicgen-stereo-large/raw/main/README.md
- https://huggingface.co/api/models/m-a-p/YuE2-3B
- https://huggingface.co/m-a-p/YuE2-3B/raw/main/README.md
- https://raw.githubusercontent.com/mir-aidj/all-in-one/main/README.md
- https://huggingface.co/api/models/taejunkim/allinone
- https://raw.githubusercontent.com/CPJKU/beat_this/main/README.md
- https://huggingface.co/api/models/ASLP-lab/SongFormer
- https://raw.githubusercontent.com/ASLP-lab/SongFormer/main/LICENSE
- https://huggingface.co/api/models/OpenMuQ/MuQ-large-msd-iter
- https://raw.githubusercontent.com/ASLP-lab/SongFormer/main/README.md
- http://export.arxiv.org/api/query?id_list=2510.02797&max_results=1
- https://api.github.com/search/repositories?q=EDMFormer%20music%20structure&per_page=4&sort=stars
- http://export.arxiv.org/api/query?id_list=2603.08759&max_results=1
- https://raw.githubusercontent.com/deezer/skey/main/README.md
- https://raw.githubusercontent.com/MTG/essentia/master/README.md
- https://raw.githubusercontent.com/CPJKU/madmom/main/LICENSE
- https://raw.githubusercontent.com/facebookresearch/demucs/main/README.md
- https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/README.md
- https://huggingface.co/api/models/facebook/sam-audio-large
- https://raw.githubusercontent.com/facebookresearch/sam-audio/main/LICENSE
- https://raw.githubusercontent.com/benfmiller/audalign/main/README.md
- https://raw.githubusercontent.com/dpwe/audfprint/master/README.md
- https://raw.githubusercontent.com/meinardmueller/synctoolbox/master/README.md
- https://raw.githubusercontent.com/meinardmueller/synctoolbox/master/pyproject.toml
- https://raw.githubusercontent.com/breakfastquay/rubberband/master/README.md
- https://raw.githubusercontent.com/Signalsmith-Audio/signalsmith-stretch/main/README.md
- https://raw.githubusercontent.com/bungee-audio-stretch/bungee/main/README.md
- https://huggingface.co/api/models/m-a-p/MERT-v2-FullSong
- https://huggingface.co/m-a-p/MERT-v2-FullSong/raw/main/README.md
- https://huggingface.co/api/models/minzwon/MusicFM
- https://raw.githubusercontent.com/minzwon/musicfm/master/README.md
- https://raw.githubusercontent.com/minzwon/musicfm/master/LICENSE
- https://huggingface.co/api/models/OpenMuQ/MuQ-MuLan-large
- https://raw.githubusercontent.com/tencent-ailab/MuQ/main/README.md
- https://huggingface.co/api/models/laion/larger_clap_music
- https://huggingface.co/api/models/mispeech/dasheng-1.2B
- https://raw.githubusercontent.com/XiaoMi/dasheng/main/README.md
- https://huggingface.co/api/models/mtg-upf/omar-rq-multifeature-25hz
- https://huggingface.co/mtg-upf/omar-rq-multifeature-25hz/raw/main/README.md
- https://huggingface.co/api/models/Qwen/Qwen3-VL-8B-Instruct
- https://raw.githubusercontent.com/QwenLM/Qwen3-VL/main/README.md
- https://github.com/QwenLM/Qwen3-VL/issues/1033
- https://github.com/QwenLM/Qwen3-VL/issues/1157
- https://huggingface.co/api/models/lmms-lab/LLaVA-OneVision-1.5-8B-Instruct
- https://huggingface.co/lmms-lab/LLaVA-OneVision-1.5-8B-Instruct/raw/main/README.md
- https://huggingface.co/api/models/OpenGVLab/InternVL3_5-8B
- https://huggingface.co/OpenGVLab/InternVL3_5-8B/raw/main/README.md
- https://huggingface.co/api/models/tencent/WeMM-Video-9B
- https://huggingface.co/tencent/WeMM-Video-9B/raw/main/README.md
- https://huggingface.co/api/models/Qwen/Qwen3.5-9B
- https://huggingface.co/api/models/omlab/VLX-Decide-1.0-2B
- https://huggingface.co/omlab/VLX-Decide-1.0-2B/raw/main/README.md
- https://huggingface.co/omlab/VLX-Decide-1.0-2B/raw/main/config.json
- https://huggingface.co/omlab/VLX-Decide-1.0-2B/raw/main/LICENSE
- https://raw.githubusercontent.com/om-ai-lab/VLX-Decide/main/requirements.txt
- https://huggingface.co/api/models/omlab/VLX-Seek-1.5-10B
- https://huggingface.co/omlab/VLX-Seek-1.5-10B/raw/main/README.md
- https://raw.githubusercontent.com/om-ai-lab/VLX-Seek/main/README.md
- https://huggingface.co/api/models/fushh7/WeDetect
- https://huggingface.co/api/models/google/siglip2-so400m-patch16-384
- https://huggingface.co/api/models/facebook/vjepa2-vitl-fpc64-256
- https://raw.githubusercontent.com/soCzech/TransNetV2/master/README.md
- https://raw.githubusercontent.com/Breakthrough/PySceneDetect/main/README.md
- https://raw.githubusercontent.com/google/uvq/main/README.md
- https://raw.githubusercontent.com/VQAssessment/DOVER/master/LICENSE
- https://raw.githubusercontent.com/christophschuhmann/improved-aesthetic-predictor/main/README.md
- https://huggingface.co/api/models/omlab/omdet-turbo-swin-tiny-hf
- https://huggingface.co/omlab/omdet-turbo-swin-tiny-hf/raw/main/README.md
- https://huggingface.co/api/models/Qwen/Qwen3-VL-Reranker-2B
- https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B/raw/main/README.md
- https://raw.githubusercontent.com/ChenPaulYu/DJtransGAN/main/README.md
- https://raw.githubusercontent.com/csteinmetz1/dasp-pytorch/main/README.md
- https://raw.githubusercontent.com/ETH-DISCO/cue-detr/main/README.md
- https://huggingface.co/api/models/disco-eth/cue-detr
- https://huggingface.co/api/datasets/disco-eth/edm-cue
- https://raw.githubusercontent.com/MZehren/Automix/master/README.md
- https://raw.githubusercontent.com/mir-aidj/djmix-analysis/master/README.md
- https://raw.githubusercontent.com/jhtonyKoo/music_mixing_style_transfer/main/README.md
- https://raw.githubusercontent.com/sai-soum/Diff-MST/main/LICENSE
- https://raw.githubusercontent.com/ddman1101/DJustify/main/README.md
- https://raw.githubusercontent.com/SusungHong/MusicInfuser/main/README.md
- http://export.arxiv.org/api/query?search_query=ti%3AMusicInfuser&max_results=2&sortBy=relevance
- https://raw.githubusercontent.com/guyyariv/TempoTokens/master/README.md
- https://raw.githubusercontent.com/acherstyx/AutoTransition/main/README.md
- https://huggingface.co/api/datasets/yaojie-shen/AutoTransition
- http://export.arxiv.org/api/query?id_list=2603.29664,2605.27067,2506.18881,2607.09581,2207.13479&max_results=5
- https://raw.githubusercontent.com/hhhh1138/BEAT/main/README.md
- https://raw.githubusercontent.com/zhangxinyu-xyz/MVAA/main/README.md
- https://huggingface.co/api/models/Wan-AI/Wan-Dancer-14B
- https://huggingface.co/Wan-AI/Wan-Dancer-14B/raw/main/README.md
- https://huggingface.co/api/models/facebook/pe-av-large
- https://huggingface.co/facebook/pe-av-large/raw/main/README.md
- https://api.github.com/repos/pytorch/pytorch/releases/tags/v2.11.0
- https://api.github.com/repos/pytorch/pytorch/releases/tags/v2.15.0
- https://huggingface.co/api/models?limit=100&sort=lastModified&direction=-1&author=Wan-AI
- https://github.com/huggingface/transformers/issues/9295
- https://github.com/modelscope/DiffSynth-Studio/pull/1710
- https://raw.githubusercontent.com/Dao-AILab/causal-conv1d/main/setup.py
- https://github.com/fla-org/flash-linear-attention/pull/1927
- https://raw.githubusercontent.com/Lightricks/LTX-2/main/LICENSE-2
- https://github.com/ACE-Music/ACE-Step-1.5/pull/1352
- https://github.com/ACE-Music/ACE-Step-1.5/pull/1353
- https://github.com/ACE-Music/ACE-Step-1.5/pull/1312
- https://github.com/ACE-Music/ACE-Step-1.5/issues/486
- https://huggingface.co/omlab/VLX-Seek-1.5-10B/raw/main/config.json
- https://huggingface.co/omlab/VLX-Decide-1.0-27B/raw/main/config.json
- https://huggingface.co/api/models/omlab/VLX-Decide-1.0-27B
