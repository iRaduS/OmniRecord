# OmniMix

## In OmniRecord

This folder is a snapshot of the `omni_records` repo on dgx11 (`/cluster/vol1/radutv/omni_records`), branch `omnirecord-service` at `0331cf8`: the pipeline code (`src/omnimix`, with the OmniRecord service in `src/omnimix/service`), its scripts, tests, configs, environment files, docs and `SPEC.md`. The model runs on dgx11, and the platform reaches it with `yarn omnimix:tunnel` ([contract](../../docs/contracts/omnimix.md), [service](docs/SERVICE.md)).

Kept on dgx11, not here:

- Base weights (`models/`) and trained checkpoints (`runs/`): tens of GB, and the checkpoints are research-only because they were trained on T1 data (section 6).
- `data/`, `results/`, `reports/`, `logs/` and the task briefs (`tasks/`). Paths to them below refer to the dgx11 repo.
- `src/third_party`, the pinned upstream repos used from source: [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) at `2f62475b`, [ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5) at `ca1e85fe`.

It runs on Python 3.13 in its own venv (`env/activate.sh`, torch 2.6 for CUDA 12.4 on V100), not on the repo's uv setup.

Research prototype, built in 24 h on a shared 8x Tesla V100-SXM2-32GB DGX (12 Dec 2026).

## 1. What it is

OmniMix turns a folder of festival/event clips plus a few music tracks into a 1-5 min aftermovie at
1280x704, 24 fps. It runs in this order: ingest, clip-to-master audio sync and music/shot analysis, then a learned
planner (`EditMixPlanner`) and transition coupler, then a DJ mix with optional ACE-Step 1.5 generated
audio bridges, then Wan2.2-Fun-5B-InP generated video bridges (L1 LoRA, optional L2 gated
cross-attention adapters), and finally an ffmpeg render. Stage code: `src/omnimix/pipeline/`; design: `docs/ARCHITECTURE.md`.

Each of the five trained components has a fallback:

| component | fallback |
|---|---|
| video LoRA L1 | base Wan2.2-Fun-5B-InP |
| L2 gated adapters | off (L1 only) |
| ACE-Step 1.5 LoRA | ACE-Step base, then DSP mix |
| planner + coupler | rules planner (`omnimix.rules`) |
| tagger LoRA on Qwen3-VL-8B | SigLIP 2 zero-shot tags |

`results/fallback_matrix.json` records which components are active. Results, ablations and limitations are in
[`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md). Model cards for the six trained models are in
[`reports/model_cards/`](reports/model_cards/). Every cited number in them is re-checked by
`python scripts/check_report_numbers.py reports/FINAL_REPORT.md reports/model_cards`.

**Caveat:** in the final demo the ACE-Step LoRA bridge came out non-finite, and the pipeline used ACE-Step base for it
(`renders/final/full/plan_debug.json` → `warnings`).

## 2. Setup

```bash
source env/activate.sh   # activates .venv, sets cache/tmp dirs under the repo, HF_HUB_DISABLE_XET=1,
                         # VIDEOX_ATTENTION_TYPE=SDPA, ACESTEP_USE_FLASH_ATTENTION=0, OMP/MKL threads 16,
                         # PYTHONPATH += src/third_party/{VideoX-Fun,ACE-Step-1.5} (used from source, not installed)
```

- `.venv`: Python 3.13.18 (`.venv/bin/python -V`), torch 2.6.0 / torchvision 0.21.0 / torchaudio 2.6.0, the CUDA 12.4
  build (`env/pip-freeze-main.txt`). `omnimix` is installed editable from `src/`. The requirements are in
  `env/requirements-main.txt` and the exact freeze is `env/pip-freeze-main.txt`.
- `env/activate.sh` is the only activate script. Other venvs (all Python 3.13.18):
  - `.venv-data`: yt-dlp + pytest, used by `scripts/data/fetch_set.py`.
  - `.venv-vlx`: torch 2.10.0+cu126, transformers 5.17.0, only for the T07 VLX trial `scripts/tagger/vlx_trial.py`.
  - `.venv-dl`: `hf` CLI. No script references it.
- V100 rules: fp16 only (never bf16), PyTorch SDPA attention, no FlashAttention/xformers.

## 3. Usage

The console script is `omnimix = "omnimix.pipeline.cli:main"` (`pyproject.toml`). `python -m omnimix.pipeline.cli`
does the same thing. It has one subcommand, `render`:

```bash
source env/activate.sh
omnimix render --clips DIR --masters DIR --out OUT_DIR [--minutes 2] [switches...]
omnimix render --clips DIR --masters DIR --out OUT_DIR --check   # resolve switches/checkpoints, print matrix, exit
```

| switch | default | allowed values | meaning |
|---|---|---|---|
| `--clips DIR` | required | folder | event clips (section 4) |
| `--masters DIR` | required | folder | clean audio masters (section 4) |
| `--out DIR` | required | folder | output folder (created) |
| `--minutes` | `2.0` | float; 1-5 intended, any > 0 accepted | target length (min) |
| `--planner` | `learned` | `learned`, `rules` | planner + coupler, or the rules planner |
| `--video-bridges` | `lora` | `lora`, `base`, `none` | Wan2.2-Fun-5B-InP + L1 LoRA / base Wan / no generated bridges (programmatic transitions only) |
| `--adapters` | `on` | `on`, `off` | L2 gated cross-attention adapters |
| `--audio-bridges` | `lora` | `lora`, `base`, `dsp` | ACE-Step 1.5 + LoRA / ACE base / DSP mix only |
| `--tagger` | `siglip` | `lora`, `base`, `siglip` | clip tags: Qwen3-VL-8B + tagger LoRA / Qwen3-VL zero-shot / SigLIP 2 zero-shot |
| `--bridge-res` | `480` | `480`, `704` | resolution of generated video bridges |
| `--gpus` | `""` (= `CUDA_VISIBLE_DEVICES`, else CPU) | comma list of physical GPU indices, or `none` | one Wan worker per GPU; in-process models use the first |
| `--seed` | `0` | int | global seed |
| `--bridge-steps` | `30` | int | Wan sampler steps per bridge |
| `--bridge-end-blend N` | `4` | int (`0` = off) | crossfade the last N bridge frames toward the real next-shot frame (`results/T12_bridge_end_blend.json`) |
| `--diversity` | `on` | `on`, `off` | shot diversity in EDL decoding (T14) |
| `--min-bridges-per-min` | `2.0` | float (`0` = planner decisions only) | promote dissimilar phrase-start hard cuts to bridges |
| `--stems` | `demucs` | `demucs`, `none` | stem separation for the DJ mixer |
| `--audio-showcase` | `auto` | `auto`, `off` | if no track change clashes, give one an ACE bridge (ignored with `--audio-bridges dsp`) |
| `--bridge-loudness` | `match` | `match`, `off` | gain ACE bridges to context LUFS with a -1 dBTP limiter |
| `--max-gpu-gib` | `0.0` | float (`0` = none) | per-process GPU memory cap; 11 GiB is set automatically if another user's process is on a granted GPU |
| `--cpu-threads` | `16` | int (torch threads capped at 24 in `cli.py`) | CPU threads |
| `--check` | off | flag | resolve switches/checkpoints, print the fallback matrix, exit |

The default `--tagger` is `siglip`. The final run passed `--tagger lora` because it uses the switches from
`results/fallback_matrix.json`.

**Outputs** in `OUT_DIR`: `aftermovie.mp4`, `edl.json`, `mix.wav`, `plan_debug.json`, `timing.json`, `log.txt`,
`work/`.

**CPU only** (`--gpus none`): a `--check` run here showed that video bridges fall back to `none` (luma fades) and
audio bridges to `dsp`. The Qwen3-VL tagger falls back to `siglip` (`cli.py`, line 221). The planner stays `learned`.

**Final demo.** `bash scripts/run_final.sh` runs these steps in order: fallback matrix, demo, bridge eval,
ablations, audio eval, eval reruns, `results/final_summary.json`. Each render is started by
`python scripts/final_steps.py render --variants ...`. The `full` render it ran (from `logs/final_a_demo.log`, which
gives absolute paths for `--clips`/`--masters`):

```bash
omnimix render --clips data/demo/clips --masters data/demo/masters --minutes 2.5 --out renders/final/full \
  --bridge-res 704 --gpus 0,1,2,3,4,5,6,7 --seed 0 --bridge-steps 30 --max-gpu-gib 0.0 \
  --planner learned --video-bridges lora --adapters on --audio-bridges lora --tagger lora
```

How variants map to switches is defined by `variant_switches()` in `scripts/final_steps.py`. Each variant changes
only the switches listed below from `full`; all other inputs are the same. All five finished with status `ok`
(`renders/final/summary.json`):

| variant | switches changed from `full` |
|---|---|
| `full` | none |
| `rules_planner` | `--planner rules` |
| `no_adapters` | `--adapters off` |
| `no_lora` | `--video-bridges base --adapters off --audio-bridges base` |
| `dsp_audio` | `--audio-bridges dsp` |

## 4. Expected inputs

- **Clips folder** (`--clips`): only top-level files are read (no recursion). Allowed extensions, case-insensitive:
  `.mp4 .mov .mkv .m4v .webm .avi` (`VIDEO_EXT`, `src/omnimix/pipeline/ingest.py`).
  - Each clip is normalised to a 1280x704 / 24 fps CFR proxy. Rotation is applied, then the frame is cover-scaled
    and centre-cropped. Proxies are cached in `cache/pipeline/clips/`.
  - The camera audio (mono, 22.05 kHz) is extracted for sync. Unreadable clips are skipped with a warning; an empty
    folder raises `FileNotFoundError`.
  - Clips whose audio matches a master are anchored on the master timeline. The rest become free B-roll
    (`src/omnimix/pipeline/sync.py`).
- **Masters folder** (`--masters`): only top-level files are read. Allowed extensions: `.mp3 .flac .wav .m4a .ogg .aac`
  (`AUDIO_EXT`, `src/omnimix/pipeline/analysis.py`). An empty folder raises `FileNotFoundError`.
- **Demo inputs**:
  - `data/demo/clips/`: 27 `.mp4` Pexels clips, all T0 (Pexels License), listed in `data/manifests/demo_pexels.csv`.
  - `data/demo/masters/`: 4 `.mp3` tracks from the A1 `demo_test` split. That split has 8 rows in
    `data/manifests/a1_music.csv`, all T0. The 4 used are `ia_aquatone-synthetic-clouds_0` (CC BY 4.0),
    `ia_onmp119_0` (CC BY 3.0 (nl)), `ia_tou255_0` (CC BY 3.0) and `ia_tou258_0` (CC BY 2.0 (uk)). CC BY requires
    attribution; artist, title and URL are in the manifest.

## 5. Checkpoints

Resolved by `src/omnimix/checkpoints.py`:
`python -m omnimix.checkpoints --out results/fallback_matrix.json --print`. In the gate column, `passed` means the
learned part met its pre-registered expectation; the other values are as written in
`results/fallback_matrix.json` (generated 2026-12-12T18:12:49+0200).

| component | switch | checkpoint | fallback | gate |
|---|---|---|---|---|
| video LoRA L1 | `--video-bridges lora` | `runs/L1/checkpoint-2300` | base Wan2.2-Fun-5B-InP | passed |
| adapters L2 | `--adapters on` | `runs/L2/checkpoint-1350` | adapters off | no_evidence |
| ACE-Step LoRA | `--audio-bridges lora` | `runs/ace_lora/best` | ACE-Step 1.5 base, then DSP mix | stale_evidence |
| planner | `--planner learned` | `runs/planner/best.pt` | rules planner `omnimix.rules` | passed (with coupler) |
| coupler | `--planner learned` | `runs/coupler/best.pt` | rules planner | (see planner) |
| tagger LoRA | `--tagger lora` | `runs/tagger/final` | SigLIP 2 zero-shot tags | no_evidence |

- **ACE v2 (not promoted):** `runs/ace_lora_v2/best` was trained but not promoted. In
  `results/T12_ace_promotion.json` (`promote: false`), the mean MR-STFT over 60 windows was 2.730 for v2 against
  2.457 for v1.
- **Planner:** `runs/planner/best.pt` was promoted from `runs/planner_t12_focal/best.pt`
  (`results/T12_planner_compare.json`). The T05 version is kept as `runs/planner/best_t05.pt`.
- **Environment overrides:** `OMX_L1_CKPT`, `OMX_L2_CKPT`, `OMX_ACE_CKPT` and `OMX_TAGGER_CKPT` take paths, and
  `OMX_NO_GATES=1` disables the gates. Of these, `omnimix render` itself reads only `OMX_TAGGER_CKPT`
  (`src/omnimix/tagger.py`); the others affect `omnimix.checkpoints` only.
- **How `omnimix render` resolves checkpoints:** it picks L1/L2/ACE on its own
  (`pipeline.bridges.l1_checkpoint` = newest `runs/L1/checkpoint-*`, `l2_checkpoint`, `pipeline.mix.ace_lora_dir`).
- **Base weights in `models/`:** `ACE-Music__Ace-Step1.5`, `alibaba-pai__Wan2.2-Fun-5B-InP`,
  `google__siglip2-so400m-patch16-384`, `KeighBee__demucs`, `m-a-p__MERT-v2-FullSong`, `minzwon__MusicFM`,
  `omlab__omdet-turbo-swin-tiny-hf`, `omlab__VLX-Decide-1.0-2B`, `omlab__VLX-Seek-1.5-10B`,
  `Qwen__Qwen3-VL-8B-Instruct`, `teamup-tech__Beat-This-weights`.

## 6. Licences and tiers

**Base models.** Licences are taken from the `license:` field of the local model cards (`models/<dir>/README.md`):

| model dir | licence |
|---|---|
| `ACE-Music__Ace-Step1.5` | MIT |
| `alibaba-pai__Wan2.2-Fun-5B-InP` | Apache-2.0 |
| `google__siglip2-so400m-patch16-384` | Apache-2.0 |
| `KeighBee__demucs` | not stated in the local model card |
| `m-a-p__MERT-v2-FullSong` | CC BY-NC 4.0 (non-commercial) |
| `minzwon__MusicFM` | MIT |
| `omlab__omdet-turbo-swin-tiny-hf` | Apache-2.0 |
| `omlab__VLX-Decide-1.0-2B` | other: `omai-1.0` (see its `LICENSE`) |
| `omlab__VLX-Seek-1.5-10B` | other: `omai-1.0` (see its `LICENSE`) |
| `Qwen__Qwen3-VL-8B-Instruct` | Apache-2.0 |
| `teamup-tech__Beat-This-weights` | MIT |

**Data tiers.**
- T0: commercial-safe (CC0, CC BY, CC BY-SA, Pexels License).
- T1: research-only. This includes Jamendo NC and all media fetched from YouTube/SoundCloud/Mixcloud links.
- T2: unverified.

Counts come from the `tier` column of `data/manifests/*.csv`. "Fetched ok" is the last status per id in
`<set>_status.csv`.

| manifest | source | rows | T0 | T1 | T2 | fetched ok |
|---|---|---|---|---|---|---|
| `a1_music.csv` | MTG-Jamendo (T1), archive.org netlabels (T0) | 707 | 122 | 585 | 0 | 707 |
| `demo_pexels.csv` | Pexels | 27 | 27 | 0 | 0 | 27 |
| `demo_pexels_pending.csv` | Pexels (pending list, no status file) | 5 | 5 | 0 | 0 | - |
| `r_mixes.csv` | DJ mixes via yt-dlp (240 SoundCloud, 44 Mixcloud, 16 YouTube) | 300 | 0 | 300 | 0 | 263 (18 unavailable, 15 blocked, 4 failed) |
| `v1e_edits.csv` | aftermovies/edits via yt-dlp (YouTube) | 390 | 0 | 390 | 0 | 107 (283 blocked) |
| **total** | | 1429 | 154 | 1275 | 0 | |

A1 split by tier: train 100 T0 + 552 T1, val 14 T0 + 33 T1, demo_test 8 T0.

**Research-only.** The trained checkpoints were trained on T1 research-only data: aftermovies fetched with yt-dlp,
DJ mixes from SoundCloud/Mixcloud/YouTube links, and MTG-Jamendo music. So the checkpoints, and any output made with
them, are research-only, even when the inputs are T0.
- The pipeline also uses MERT (CC BY-NC 4.0).
- Never redistribute T1 media. It stays under `data/raw/`.
- The demo footage is Pexels (T0). The demo music is from the A1 `demo_test` split (all T0, CC BY; attribution
  required).

## 7. Reproduce each stage

Task briefs: `tasks/task_T01_env.md` … `tasks/task_T15_tempo_precision.md`.
- **Batch chain:** `scripts/run_task.sh <TASK_ID> <task_md> [budget_usd] [gpus] [minutes]` runs one Claude Code task
  unattended.
- **Wrapper:** `scripts/om_run_task.sh <ID> <brief> <budget_usd> <gpus> <minutes> <deadline_epoch_s>` wraps it and
  retries after usage-limit stops (at most 3 attempts).
- All launchers below run from the repo root after `source env/activate.sh`.

| stage | task | command / launcher | outputs |
|---|---|---|---|
| env + V100 smoke tests | T01 | `bash scripts/smoke_all.sh` (bridge, LoRA, ACE smokes) | `results/smoke/summary.json` |
| data download (demo, V1/E, A1, R) | T02 | `bash scripts/fetch_data.sh [--test N] [--sets "demo v1e a1 r"]` (resumable; uses `.venv-data`) | `data/raw/`, `data/manifests/*_status.csv`, `logs/fetch_<set>.log` |
| V1 bridge-data prep | T03 | `bash scripts/prep_v1.sh` (`scripts/v1/*.py`) | `data/v1/` |
| video LoRA L1 | T03 | `bash scripts/train_l1.sh` (GPUs 0-5 DDP, resumable) | `runs/L1/checkpoint-*` |
| music analysis + recipes R1/R3/R4/R5/R7 | T04 | `bash scripts/run_t04_stage.sh` (`scripts/analyze_music.py`, `scripts/build_r*.py`) | `data/analysis/`, `data/r1`, `data/r3`, `data/r4`, `data/r5`, `data/r7`, `results/T04_data/metrics.json` |
| planner / coupler | T05 | `python scripts/train_planner.py` (args used: `runs/planner/config.json`); `python scripts/train_coupler.py`; eval `python scripts/eval_planner_coupler.py` | `runs/planner/`, `runs/coupler/`, `results/planner_coupler_eval.csv` |
| ACE-Step LoRA v1 | T06 | `bash scripts/train_ace_lora.sh`; eval `bash scripts/eval_ace_lora.sh` | `runs/ace_lora/`, `results/ace_lora_eval.csv`, `results/T06_ace_eval/` |
| tagger LoRA (Qwen3-VL-8B) | T07 | `scripts/tagger/label_qwen.py` → `scripts/tagger/build_agreement.py` → `bash scripts/train_tagger.sh`; eval `bash scripts/eval_tagger.sh` | `data/v1/tagger/`, `runs/tagger/`, `results/T07_tagger_eval/` |
| L2 adapters | T08 | `python scripts/export_coupler_tokens.py`; `python scripts/l2/build_l2_index.py`; `bash scripts/train_l2.sh` (GPUs 0-5) | `data/coupler_tokens/`, `data/l2/`, `runs/L2/checkpoint-*` |
| pipeline + demo (T09 launcher) | T09 | `bash scripts/render_demo.sh` | `renders/final/<variant>/` |
| final renders + evals | T10 | `bash scripts/run_final.sh` (env `OMX_GPUS`, `OMX_BUDGET_S`, `OMX_TINY=1`) | `results/fallback_matrix.json`, `renders/final/`, `results/eval_bridges*.{csv,json}`, `results/eval_audio*.{csv,json}`, `results/final_summary.json` |
| ACE LoRA v2 + planner retrain | T12 | `bash scripts/train_ace_lora_v2.sh`; promotion via `bash scripts/eval_ace_lora.sh`; `python scripts/train_planner.py --vtrans-loss focal --out runs/planner_t12_focal`; `python scripts/t12_eval_planner.py --cand runs/planner_t12_focal/best.pt --promote` | `runs/ace_lora_v2/`, `results/T12_ace_promotion.json`, `results/T12_planner_compare*.json` |
| ACE re-score / checkpoint rule | T13 | `python scripts/t13_ace_rescore.py` | `results/T13_ace_rescore.csv`, `results/T13_ace_choice.json` |
| shot diversity / tempo fit | T14 / T15 | `python scripts/t14_diversity.py`, `python scripts/t15_tempo.py` | `results/T14_diversity.json`, `results/T15_tempo*.json` |

## 8. Tests

```bash
source env/activate.sh && pytest -q
```

The tests are in `tests/` (22 entries). On 2026-12-12 a CPU-only run (`CUDA_VISIBLE_DEVICES=""`) of
`pytest -q -x` gave `176 passed, 1 warning in 141.58s`.
