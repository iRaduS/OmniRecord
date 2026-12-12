# OmniMix: public training data, self-supervised recipes, licence tiers and gaps

Date: 11 Dec 2026. Companion table: [omnimix_datasets.csv]({{artifact:d0845e8e-3e48-4a83-867b-1b39aba83127}}) (48 datasets across D1-D7, 12 columns, at least one source URL per row).

## 0. Conventions

**Licence tiers used below**

| Tier | Meaning | Examples |
|---|---|---|
| T0 commercial-safe | CC0, CC BY, CC BY-SA (attribution / share-alike duties), Pexels License (with its restrictions), media you own or license under contract, synthetic data rendered only from T0 inputs | FMA tracks whose own licence is CC BY/CC0, FSL10K loops under CC0/CC BY, Pexels clips, the artist's masters under contract |
| T1 research-only | NC/ND licences, "academic research only" terms, YouTube/SoundCloud links to copyrighted media, dataset-level non-commercial terms | MTG-Jamendo (README: non-commercial only, even for CC BY tracks), AIST Dance DB, MUSDB18, MoisesDB, Raveform/djmix audio |
| T2 unverified | licence not confirmed this session | TVMCE, Jiku, Vimeo-90K, X4K1000FPS, Edit3K, HarmonySet: treat as T1 until confirmed in writing |

**Rules.** Ship product checkpoints only after retraining or fine-tuning on T0 manifests. T1 data is for research checkpoints and ablations. Keep a per-sample lineage manifest (source, licence, tier) so any checkpoint can be audited. Whether weights trained on T1 data can ship is a legal question this document does not answer.

"Computed" numbers were computed this session from public files. "Estimate" numbers are back-of-envelope figures with the assumptions stated.

## 1. Survey headline per domain

- **D1 DJ mixes.** Real mixes with alignments: Raveform (TISMIR 2026; 4,902 mixes, 53,780 available transitions, CC BY 4.0 annotations, YouTube/SoundCloud links only) and the DJ Mix Dataset (computed: 5,040 MixesDB mixes, 63,038 unique track IDs, 64,764 available transitions, links only, no licence file). Cue points: EDM-CUE (4,710 tracks, 21,461 cues, MIT metadata, no audio). Synthetic: UnmixDB (CC BY-NC-ND; MIT generator code). The only fully CC real mixes are the 10 mixes and 723 reference tracks of the Mixotic set. The 1001Tracklists set (ISMIR 2020) was never released.
- **D2 annotations and CC music.** EDM key/tempo: GiantSteps, GiantSteps+, BEKD (Beatport snippets). Structure: Harmonix (912 tracks, MIT, YouTube audio), SongFormDB (>14k songs, CC BY 4.0, YouTube) and Raveform's 1,423 EDM-specific annotations. Beats: Beat This! annotations (MIT). CC audio: MTG-Jamendo (computed: 20,298 club/EDM-tagged tracks, 1,515.1 h; licence split BY-NC-SA 7,653 / BY-NC-ND 5,663 / BY-SA 3,725 / BY 1,203 / BY-ND 1,124 / BY-NC 860 / other 70; dataset README restricts all use to non-commercial), FMA (106,574 tracks, per-track CC licences), FSL10K loops (9,455, with tempo/key labels).
- **D3 stems.** MUSDB18-HQ (non-commercial), MoisesDB (CC BY-NC-SA), MedleyDB (restricted access), Slakh2100 (CC BY 4.0, synthetic, not EDM). No commercial-safe EDM stem corpus was found.
- **D4 multi-camera events.** Jiku (473 phone clips from 5 events, with sync ground truth), ICoSOLE (pro + phone, one orchestral session), TVMCE (88.44 h, 6 synchronised pro cameras with a director's cut; concerts, sports, galas, contests; access unverified), AIST Dance DB / AIST++ (up to 9 synchronised views + music; academic-only videos, CC BY annotations), Ego-Exo4D (gated licence), RPMC-L2 (live-venue light-vs-music features, CC BY 4.0).
- **D5 editing.** Cut types: MovieCuts (173,967 clips, 10 types). Shot attributes: AVE (196,176 shots) and MovieShots (46K shots). Transition effects: AutoTransition (CC BY card, ~52.9 GB) and Edit3K (3,094 components, 618,800 videos). Shot boundaries: ClipShots, AutoShot. Music-guided editing alignments: CMTD/MMSC (features only). Highlights: Mr. HiSum (31,892 videos) and QVHighlights. **No aftermovie or festival-edit dataset exists.**
- **D6 AV sync.** V2M (360K pairs, CC BY-NC), HarmonySet (48,328 pairs with rhythm-sync annotations, YouTube), LORIS (86.43 h, CC BY-NC-SA), MuVi-Sync (scene offsets vs music), MUVideo, AIST++.
- **D7 transitions / inbetweening.** Vimeo-90K, X4K1000FPS, LAVIB (283K clips, CC BY-NC-SA), OpenVid-1M (CC BY card, provenance unverified), Pexels (commercial use allowed with restrictions), MorphBench.

## 2. Self-supervised and synthetic recipes

### R1. Synthetic DJ transitions with logged mixer automation (target: audio_mix_params; also feeds audio_bridge and coupler)
- **Inputs.** Research tier: the MTG-Jamendo club/EDM subset (computed: 20,298 tracks, 1,515.1 h). Cue priors come from EDM-CUE (metadata only). Beat/structure front-ends are trained on Raveform, Beat This! and Harmonix labels. Commercial-safe tier: FMA tracks whose own licence is CC BY, CC BY-SA or CC0 (count still to be computed from `fma_metadata`), FSL10K loops whose own licence field is CC0/CC BY (not yet inspected), and later the artist's catalogue under contract. The 4,928 CC BY/BY-SA club tracks in MTG-Jamendo are commercial-safe only with a Jamendo licence.
- **Procedure.**
  1. Analyse each track once: beats/downbeats, key, phrase/section boundaries, loudness.
  2. Sample pairs A->B. Most are compatible (tempo difference <=6%, Camelot distance <=1). A controlled share are clashing pairs, labelled for the bridge decision in R3. The 6% and Camelot thresholds are design choices, not dataset facts.
  3. Place cue-out in A and cue-in in B on 8/16-bar phrase boundaries, using priors from EDM-CUE cues and Raveform mix-in/mix-out estimates. Time-stretch B to A's tempo or ramp the tempo, with an optional key shift.
  4. Draw per-beat automation for a parametric DJ mixer: channel faders, 3-band isolator EQ (bass swap), HPF/LPF sweep (cutoff, resonance), echo/delay throw (beats, feedback, wet), loop roll and brake. Calibrate the parameter priors with R2.
  5. Render on the GPU inside the data loader with a differentiable mixer (DJtransGAN mixer, MIT; UnmixDB generator, MIT, as reference) instead of storing audio.
- **Labels.** Per-beat parameter curves, cue points (bar index), transition length, tempo/key change, FX events, clash flag, the mixed audio (input) and the A/B sources.
- **Scale (estimate).** 20,298 tracks x 10 partners x 2 automation draws = 405,960 transitions of 32 bars (61 s at 126 BPM), about 6,873 h. Storing them as 44.1 kHz / 16-bit stereo would take about 4.4 TB, so render on the fly. A T0 build from 4,928 tracks gives about 98,560 transitions.
- **Licence tier.** T1 with MTG-Jamendo. T0 when built from CC0/CC BY(-SA) FMA/Freesound tracks or licensed catalogues: every source track keeps its attribution duty, and SA may propagate to released audio.
- **Caveat.** Algorithmic mixes are not real DJ practice; UnmixDB was criticised for unrealistic transformations. Calibrate with R2 and test on real mixes.

### R2. Inverse estimation of real DJ transitions (target: audio_mix_params priors and labels; planner priors)
- **Inputs.** Raveform (4,902 mixes, 53,780 available transitions, mix-to-track alignments, beat grids, 1,423 structure-annotated tracks), the DJ Mix Dataset (5,040 mixes, 64,764 available transitions), and the Mixotic set (10 CC mixes + 723 reference tracks).
- **Procedure.**
  1. Fetch the audio (T1; expect link rot).
  2. Use the provided alignments, or subsequence DTW where none exist.
  3. Estimate time-varying fader and 3-band EQ gains per transition, by convex optimisation (Kim, Yang, Nam, DAFx 2022) or multi-pass NMF (DJ-mix transcription, 2024).
  4. Flag unexplained residual energy as FX (filter sweep, echo).
  5. Register each transition to the structure labels of A and B.
- **Labels.** Real distributions of transition start relative to phrase/section, length in bars, bass-swap timing and EQ/fader curve shapes; pseudo-labelled real transitions for fine-tuning and testing; planner priors on which sections DJs mix out of and into.
- **Scale.** Up to about 53.8k (Raveform) + 64.8k (djmix) transitions before de-duplication and link-rot filtering. These counts are provisional until the audio is fetched.
- **Licence tier.** T1, because the audio is copyrighted. Mixotic is CC, variant unverified. Shipping summary statistics derived from T1 data carries less risk than shipping weights trained on the audio, but still needs legal review.

### R3. Self-supervised audio bridges with synthetic tempo/key ramps (target: audio_bridge)
- **Idea.** Inside one track, the true music between two excerpts is known.
- **Procedure.**
  1. Take X = bars [i, i+8) and Y = bars [i+16, i+24) of one track, with M = bars [i+8, i+16) in between.
  2. Apply a random tempo factor and key shift to Y, so that X->Y clashes as two different tracks would.
  3. Render M with a smooth tempo/pitch ramp from X's state to Y's. That ramped M is the target bridge.
  4. Condition on the tail of X, the head of Y, the target tempo/key path and the planner's transition tokens.
- **Variants.**
  - Stem-level bridges: separate stems and regenerate only drums/bass.
  - Inpainting of real or synthetic transitions from R1/R2: mask the middle 2-8 bars.
  - Loop-based fills from FSL10K at intermediate tempo/key, using its tempo/key labels.
- **Labels.** Target bridge audio, tempo/key trajectory, stem masks.
- **Scale (estimate).** An average Jamendo club track lasts 268.7 s, about 141 bars at 126 BPM. That gives 15 windows of 24 bars with an 8-bar hop, about 304k examples per pass over 20,298 tracks (about 74k from the 4,928 CC BY/BY-SA tracks), multiplied by random ramps.
- **Licence tier.** T1 with Jamendo/MUSDB/MoisesDB. T0 with CC0/CC BY(-SA) FMA/Freesound and licensed catalogues; separated stems inherit the source licence.
- **Caveat.** Time-stretch and pitch-shift artefacts become part of the target. Keep ramps within the range DJs use and check with listening tests.

### R4. Cut timing and shot grammar mined from edited, music-driven video (target: planner)
- **Inputs.** No public aftermovie dataset exists (see gaps).
  - Research tier: a self-built list of public festival aftermovies and concert edits (YouTube IDs, T1); CMTD/MMSC trailer-music shot alignments (features, T1); MuVi-Sync scene offsets; AutoTransition templates.
  - T0 fallback: synthetic edit decision lists (EDLs) from a rule-based editor over Pexels concert clips and T0 music (teacher distillation), and licensed aftermovies with EDLs from partner festivals/production companies (to be acquired).
- **Procedure.**
  1. Detect shot boundaries, including gradual transitions, with a TransNet-style model trained on ClipShots/AutoShot.
  2. Classify each transition (hard cut, dissolve, flash/white-out, zoom blur, whip pan, glitch) with a classifier trained on AutoTransition and Edit3K classes.
  3. Analyse the soundtrack for beats/downbeats, sections and drops (models trained on Beat This!, SongFormDB, Raveform).
  4. Tag each shot (stage, crowd, drone aerial, artist close-up, pyro/lasers; shot scale/motion) with the VLM tagger and a MovieShots-style classifier.
- **Labels.** EDL tokens on the beat grid:
  - cut phase (on-beat, downbeat, bar, phrase);
  - cut density per section (build / drop / break);
  - shot-type n-grams;
  - transition type at section boundaries;
  - shot duration in bars (music-video literature reports scene durations tracking bar length).
- **Scale (estimate).** 2,000 edits x 180 s / 1.5 s per shot = 240,000 cuts. The 1.5 s mean shot length is an assumption to be measured.
- **Licence tier.** T1, because the videos and music are copyrighted. T0 only through the synthetic or licensed fallback.

### R5. Multi-source shot-scorer simulation (target: shot_scorer, VLX-Decide trial)
- **Inputs.**
  - TVMCE: 6 synchronised pro cameras + director's cut, 5,133 camera-switch labels; access to be confirmed.
  - AIST Dance DB: up to 9 synchronised views + music.
  - Ego-Exo4D (ego vs exo views).
  - Jiku (real multi-phone) and ICoSOLE (pro + phone).
  - Pseudo-multicam from edited video: arXiv 2410.13585 derived 118,658 camera transitions from ClipShots and 152,893 from Condensed Movies. A 2022 concert system built its training set from 100 professionally edited live videos.
- **Procedure.**
  1. At each decision time t, the candidates are all synchronised views at t, plus time-shifted and degraded duplicates as hard negatives; up to 255 fit in one VLX-Decide pass. The positive is the view the editor chose (TVMCE) or the post-cut shot (edited video).
  2. Simulate sources:
     - phone: synthetic hand-shake trajectories, rolling shutter, auto-exposure pumping, low-light noise, heavy compression, 9:16 crop, crowd-occlusion overlays;
     - drone: wide, high-angle stock clips with smooth motion;
     - stage camera: clean telephoto.
     The degradation parameters become labels for quality heads.
  3. Feed the planner's beat position and section, so the scorer can learn pairings such as drop -> wide crowd/pyro.
- **Labels.** Choice index/ranking among K candidates; per-candidate quality (blur, shake, exposure, occlusion) and source type.
- **Scale.** 5,133 real switches (TVMCE), about 271k pseudo switches (per 2410.13585), and AIST multi-view windows (limited only by sampling).
- **Licence tier.** T1/T2: TVMCE unverified, AIST academic-only, Ego-Exo4D under its licence, Jiku unverified. T0 fallback: Pexels concert/drone/crowd clips with simulated degradations (no true synchronisation), plus OmniMix's own multi-source captures (see gaps).

### R6. Video-bridge training pairs (target: video_bridge)
- **Intra-shot inbetweening.** From a continuous shot, take the last frame A at t0 and the first frame B at t0+dt (dt = 0.5-2 s); the target is the real frames in between. Sources: Pexels concert/festival/drone/DJ clips (T0 under the Pexels License), LAVIB (283K clips, T1), X4K1000FPS and Vimeo-90K (T2), OpenVid-1M (CC BY card; check provenance).
- **Real cross-shot transitions.** Gradual transitions in edited video (ClipShots, AutoTransition templates, Edit3K transition renders) give (A_last, B_first, effect class) -> target frames. Tier T1/T2.
- **Programmatic transitions on T0 footage.** Render parametric transitions (flash/white-out, luma fade, zoom blur, whip pan, glitch, light leak, morph) between two Pexels clips and log the parameters. This teaches the effect vocabulary and gives the coupler parameter labels. Fine-tune on the intra-shot data for realism so the generator does not stay template-like.
- **Audio conditioning.** Attach the R1 audio transition (or the real soundtrack for edited-video transitions) so the bridge learns to follow transition tokens (R7).
- **Labels.** Target frames, effect class and parameters, dt, camera-motion estimate.
- **Scale (estimate).** 20,000 Pexels clips x 5 windows = 100k triplets; the size of the Pexels concert/festival subset has not been counted. LAVIB adds 283K clips for research pretraining.
- **Licence tier.** T0 for Pexels-based data, within the Pexels License (identifiable people, no implied endorsement, no redistribution of unaltered clips). Pexels' terms on automated download and ML training were not checked. LAVIB and edited-video transitions are T1.

### R7. Audio-video transition coupling pairs (target: coupler)
- **Synthetic paired transitions.** Pair an R1 audio transition (known parameters) with an R6 programmatic video transition (known parameters). Bootstrap the pairing with an editor rule book plus stochastic deviations; the rules are a prior, not ground truth:
  - drop -> hard cut or flash on the downbeat;
  - HPF/LPF sweep -> zoom blur tied to cutoff;
  - echo-out -> freeze/stutter;
  - bass swap -> cut on the swap beat;
  - breakdown -> slow dissolve.
- **Real-alignment self-supervision.** In edited music-driven video (R4 harvest, AutoTransition, MuVi-Sync, CMTD/MMSC), the positive is the (audio window, video transition) pair at the true offset. Negatives are shifted by +-1-4 beats or swapped across videos; train with a contrastive/sync loss. AIST++ (motion vs beats) and RPMC-L2 (stage-light hue/value vs music) add "visual energy follows music" pairs.
- **Preferences.** HarmonySet rhythm/sync judgements now; human A/B ratings of rendered OmniMix outputs later.
- **Labels.** (audio-transition descriptor, video-transition descriptor) pairs, offset, preference.
- **Scale.** Synthetic pairs are unlimited. Real alignment is bounded by the R4 harvest, AutoTransition (count unverified) and the 870 CMTD/MMSC trailer pairs with bar-to-shot alignments used by BEAT (2026).
- **Licence tier.** Synthetic pairs are T0 if R1 and R6 are T0. Real alignments and preferences are T1/T2.

### R8. Clip-to-master synchronisation (target: sync)
- **Procedure.** Take a T0 master and simulate phone/drone capture:
  - crowd noise and cheering (Freesound CC0/CC BY);
  - PA and room reverb (simulated impulse responses);
  - clipping, AGC and compression, band-limiting;
  - drone propeller noise;
  - random offset, clock drift and dropouts.
  Train and evaluate fingerprint/DTW alignment with a learned verifier.
- **Real evaluation.** Jiku (473 clips with sample-accurate sync ground truth), ICoSOLE, AIST multi-view audio.
- **Labels.** Offset, drift rate, confidence.
- **Scale.** Unlimited.
- **Licence tier.** T0 synthetic training; evaluation sets are T2.

### R9. Perception-tagging pseudo-labels (target: perception_tagging)
- **Procedure.**
  1. Run the open VLM + VLX-Seek over Pexels concert/festival clips (and the R4 harvest for research) to produce tags and boxes: stage, crowd, artist close-up, drone aerial, lasers, pyro, confetti, CO2 jets, LED screens, night/day, shot scale, camera motion.
  2. Human-verify a stratified sample to measure precision.
  3. LoRA-tune on the verified labels.
  4. Take audio-side tags from structure models trained on Raveform, SongFormDB and Harmonix.
- **Licence tier.** T0 inputs (Pexels) or T1 (YouTube harvest). Check whether the OmAI Model License v1.0 and the VLM licence restrict using model outputs to train other models (not verified here).

## 3. Component -> data map

| Component | Primary (research) | Commercial-safe fallback |
|---|---|---|
| planner | Raveform structure + real transitions; R4 cut-timing mining on aftermovies; CMTD/MMSC alignments | R1 synthetic mixes + rule-based synthetic EDLs on Pexels footage; licensed partner aftermovies with EDLs |
| shot_scorer | TVMCE (if released to us) + AIST Dance DB multi-view + R5 source simulation + pseudo-multicam from edited live videos | Pexels clips with R5 degradations; OmniMix-captured multi-source events |
| audio_mix_params | R1 on MTG-Jamendo club subset + R2 priors from Raveform/djmix; EDM-CUE cues | R1 on CC BY/CC0 FMA electronic + FSL10K CC0/CC BY loops + licensed catalogue |
| audio_bridge | R3 on MTG-Jamendo + inpainting of R2 real transitions | R3 on CC BY/CC0 FMA + FSL10K + licensed catalogue |
| video_bridge | LAVIB / X4K1000FPS pretraining + R6 edited-video transitions (AutoTransition, Edit3K) | R6 on Pexels concert/festival/drone clips (inbetweening + programmatic transitions) |
| coupler | AutoTransition + MuVi-Sync + CMTD/MMSC + R7 synthetic pairs | R7 synthetic pairs built only from T0 audio and Pexels video |
| perception_tagging | Raveform/SongFormDB/Harmonix (audio); AVE, MovieShots, QVHighlights (visual) | Beat This! annotations + R9 pseudo-labels on Pexels |
| sync | Jiku sync ground truth + R8 | R8 synthetic degradations on T0 masters |
| evaluation | Raveform/EDM-CUE/GiantSteps (audio), TVMCE test, Jiku, LAVIB | Held-out OmniMix-owned events. NC evaluation sets used inside a company may themselves count as commercial use; check. |

## 4. Gaps where no public data exists (provisional: based on this session's searches)

1. **Aftermovies.** No public aftermovie or festival-highlight dataset pairs raw footage, an edit decision list and a DJ-mixed soundtrack. Three targeted web searches found only tutorials, editing tools and one-off system papers.
2. **Synchronised multi-source festival capture.** No public phone + drone + stage dataset exists for EDM/festival events. The closest are Jiku (5 small performance events), ICoSOLE (one orchestral session), TVMCE (pro TV cameras, access unverified) and AIST (studio dance).
3. **Real DJ-mixer logs.** No public dataset of real DJ automation (EQ, fader, filter, FX moves) aligned to audio. Only estimated curves (DAFx 2022) and synthetic mixes (UnmixDB, R1) exist. A controller-logging project found on GitHub is a personal tool, not a dataset.
4. **Audio bridges.** No public data of audio bridges for tempo/key clashes; R3 is a self-supervised proxy.
5. **Music-to-video transitions.** Supervision mapping music transitions to video transitions exists only as short-form editing templates (AutoTransition) and effect libraries (Edit3K), not in the festival domain.
6. **Commercial-safe EDM stems.** CC EDM corpora (FMA, Jamendo) are mostly amateur and lack stems. Stem datasets are NC or restricted; Slakh2100 is CC BY but not EDM.
7. **Drone footage.** Drone concert footage exists only as stock single-camera clips, with no synchronised ground views.
8. **Reproducibility.** Many key resources (Raveform, djmix, Harmonix, SongFormDB, AVE, Mr. HiSum, QVHighlights, HarmonySet) ship links or YouTube IDs only, so exact reproduction is not guaranteed.

**Acquisition recommendation (needed for T0 planner, shot scorer and coupler data).** Partner with 2-3 festivals or artists to record multi-source sets: phones via an opt-in app, a drone, the stage/broadcast feed, the soundboard master, the DJ's set log (track list plus controller MIDI), and the editor's EDL for the official aftermovie. Collect contributor and performer releases. This is the only route to commercial-safe ground truth for shot selection, cut timing and audio-video coupling.

## 5. Sources retrieved this session

- DJ mixes: https://zenodo.org/records/1422385 ; https://github.com/Ircam-RnD/unmixdb-creation ; https://www.cp.jku.at/datasets/fingerprinting/ ; https://github.com/mir-aidj/djmix-dataset ; https://mac.kaist.ac.kr/pubs/KimYangNam-dafx2022.pdf ; https://huggingface.co/datasets/taejunkim/raveform ; https://transactions.ismir.net/articles/10.5334/tismir.288 ; https://huggingface.co/datasets/disco-eth/edm-cue ; https://arxiv.org/html/2407.06823 ; https://github.com/ChenPaulYu/DJtransGAN-dg-pipeline ; https://arxiv.org/pdf/2410.04198 ; https://github.com/FlamerNZ/ENAICER
- Music annotation, CC music and stems: https://github.com/MTG/mtg-jamendo-dataset ; https://github.com/mdeff/fma ; https://zenodo.org/records/3967852 ; https://zenodo.org/records/1101082 ; https://zenodo.org/records/4153506 ; https://github.com/urinieto/harmonixset ; https://huggingface.co/datasets/ASLP-lab/SongFormDB ; https://github.com/CPJKU/beat_this_annotations ; https://zenodo.org/records/13922116 ; https://zenodo.org/records/3338373 ; https://github.com/moises-ai/moises-db ; https://zenodo.org/records/4599666
- Multi-camera and editing: https://qualinet.github.io/databases/video/jiku_mobile_video_dataset/ ; https://traces.cs.umass.edu/docs/traces/multimedia/ ; https://arxiv.org/html/2210.08737v1 ; https://arxiv.org/html/2410.13585 ; https://aistdancedb.ongaaccel.jp/terms_of_use/ ; https://github.com/google/aistplusplus_dataset ; https://github.com/facebookresearch/Ego4d ; https://huggingface.co/datasets/RS2002/RPMC-L2 ; https://github.com/PardoAlejo/MovieCuts ; https://github.com/dawitmureja/AVE ; https://huggingface.co/datasets/yaojie-shen/AutoTransition ; https://huggingface.co/datasets/Gstar666/Edit3K ; https://github.com/Tangshitao/ClipShots ; https://github.com/wentaozhu/AutoShot ; https://github.com/Dixin-Lab/MMSC ; https://github.com/MRHiSum/MR.HiSum ; https://github.com/jayleicn/moment_detr ; https://www.scitepress.org/Papers/2022/108476/108476.pdf ; https://arxiv.org/html/2610.35816 ; https://arxiv.org/pdf/2605.27067
- AV sync and transitions: https://huggingface.co/datasets/HKUSTAudio/VidMuse-V2M-Dataset ; https://huggingface.co/datasets/Zzitang/HarmonySet ; https://huggingface.co/datasets/OpenGVLab/LORIS ; https://arxiv.org/abs/2311.00968 ; https://github.com/anchen1011/toflow ; https://github.com/JihyongOh/XVFI ; https://huggingface.co/datasets/astergiou/LAVIB ; https://huggingface.co/datasets/nkp37/OpenVid-1M ; https://huggingface.co/datasets/jovianzm/Pexels-400k ; https://www.pexels.com/license/ ; https://github.com/Kevin-thu/DiffMorpher

## 6. Scope and provisional items

- The survey is not exhaustive. It covers 48 datasets found through 22 web searches plus GitHub, Hugging Face, Zenodo and arXiv API lookups. Datasets were not downloaded, except metadata files for djmix-dataset and MTG-Jamendo, which were used to compute counts.
- Unverified items: TVMCE availability and licence; Jiku, Vimeo-90K, X4K1000FPS, MorphBench, Edit3K, HarmonySet, AutoShot and ClipShots licences; ClipShots, X4K1000FPS, AutoTransition, MuVi-Sync and MUVideo sizes; MedleyDB counts; the Mixotic CC variant; Ego-Exo4D commercial terms and music/dance hours; Pexels terms on automated download and ML training; OpenVid-1M clip provenance.
