# OmniMix — data brief for the dgx11 coding agent (12 Dec 2026, ~03:15 EET)

Scope: bridge-LoRA training footage, demo inputs, and the VideoX-Fun metadata format. This brief lists only facts checked in this session, each with its source; everything else is under "Open questions". **No scripts were finished** (direction change); `build_clip_manifest.py`, `download_media.py`, `prep_clips.py`, `music_manifest.csv`, `demo_clips.csv` and `data_README.md` do not exist yet.

## 0. Blocking licence issue — read first
- **Pexels Terms of Service** (pexels.com/terms-of-service, checked via web search 12 Dec 2026): data mining, scraping and automated collection of content is "strictly prohibited for all unauthorised purposes, including without limitation for machine learning purposes".
- **Pexels Help Centre** ("What are the Terms and Conditions?"): you may not use the API to collect videos or metadata at scale to train or fine-tune ML models without explicit permission from Pexels. Bulk or systematic copying also needs permission.
- **Consequence for the bridge LoRA:** scripted bulk download of Pexels clips for training is not permitted without written permission from Pexels. The Pexels License (commercial use, no attribution) covers creative reuse, not dataset building. Either get permission or use another source (open question Q1).
- **Consequence for the demo:** picking 20–40 clips by hand on pexels.com and putting them into an edit is ordinary licensed use. Do it manually rather than with a scraper. Sponsored or partner content may carry extra terms, so check each clip's page.
- The HF dataset card's `license: mit` covers the uploader's metadata compilation only. It grants no rights to the videos.

## 1. Pexels-400k metadata (verified)
Source: `hf:jovianzm/Pexels-400k`, revision `daf96e084cad1e6186a9f64ca766ad904ea3673f` (lastModified 2025-03-25), public, not gated.

| File | Bytes | Notes |
|---|---|---|
| `pexels_400k.parquet` | 18,042,796 | 400,476 rows (read with pyarrow 25) |
| `pexels-320k.parquetr` (sic) | 30,860,867 | README: the same set with videos < 10 s removed (not read) |

- **Columns** (parquet schema): `thumbnail` (string URL, e.g. `https://images.pexels.com/videos/852038/free-video-852038.jpg`), `title` (string, suffix ` · Free Stock Video`), `video` (string), `duration` (int64, s), `view_count` (double), `sfw` (bool, True for all 400,476 rows).
- **There are no width, height, fps, file-size, tag, author or per-item licence fields.** Some titles are tag lists ("free stock video of answer, audience, author").
- **`video` is not a direct file URL.** It is a Pexels download redirect: `https://pexels.com/download/video/<id>` (400,476 unique values, all on `https://pexels.com`). Its redirect target, resolution and size were **not** checked: pexels.com is blocked from the sandbox.
- Duration over all rows: mean 19.75 s, median 15 s, max 1000 s.

**Keyword filter (provisional; titles only, regex, no visual check):**
- The union of event terms gives **1,925 rows**: concert, festival, DJ/disc jockey, nightclub/club, rave, disco, stage, spotlight/strobe, laser, pyro, confetti, turntable, dance floor, audience, live music, plus stage/concert/party/disco lights.
  - It also includes party titles that mention dancing, lights, club or night (111 rows), fireworks (303 rows), and crowd titles that contain no street/city/traffic/station/beach words. Before that exclusion, 204 titles mention a crowd but no event term.
  - Total 42,784 s (11.9 h); median 15 s.
  - 1,814 clips have 4 ≤ duration ≤ 60 s. That is 1,793 clips with 4 < d ≤ 60, plus 21 clips of exactly 4 s, which the table below counts in the (2, 4] bin.
- **Duration bins** (number of clips; bins are right-closed, so each includes its upper edge):

  | Duration (s) | ≤ 2 | (2, 4] | (4, 10] | (10, 20] | (20, 30] | (30, 60] | > 60 |
  |---|---|---|---|---|---|---|---|
  | Clips | 9 | 39 | 514 | 730 | 297 | 252 | 84 |

- **Group counts within the 1,925 rows** (overlapping): pyro/fireworks/confetti 431, stage/lights 401, dance/party 270, DJ/turntable 267, club/disco 237, concert 215, crowd/audience 199, festival 175, aerial/drone 71.
- **Known false positives:** "men playing tennis with audience", "woman playing a concert flute", "fireworks in city during night", "drone footage of audience in a football match". Expect a few hundred off-topic rows; a CLIP/VLM pass on the thumbnails or first frames is needed before training or demo use.
- **Size at SD/HD was not estimated:** the metadata has no size or resolution fields. On dgx11, measure `Content-Length` on a small sample, and only if Pexels permits scripted access.
- **Candidate list:** `pexels_festival_candidates.csv` (attached) has 1,925 rows with columns `pexels_id`, `title`, `download_redirect_url`, `duration_s`, `view_count`, `matched`, `licence`, `metadata_source`, sorted by view count. Every URL is copied verbatim from the parquet.

## 2. VideoX-Fun training-data contract (verified)
Source: `github.com/aigc-apps/VideoX-Fun` @ `2f62475b6843ab68d3fdbd66d046b578a2d08c25` (main, 2026-12-11), Apache-2.0.

- **Metadata format** (`scripts/wan2.2_fun/README_TRAIN_LORA.md` §2.3): a JSON list of objects `{"file_path": str, "text": str, "type": "video", "width": int, "height": int}`.
  - `width` and `height` are "highly recommended" for bucketing. Without them they are read at train time.
  - `scripts/process_json_add_width_and_height.py --input_file … --output_file …` adds them.
- **Loader** (`videox_fun/data/dataset_image_video.py`):
  - The annotation filename **must end in `.csv` or `.json`**. `__init__` reads `.csv` via `csv.DictReader` and `.json` via `json.load`. There is no other branch, so `.jsonl` or no extension fails.
  - Dataset-class defaults include `text_drop_ratio=0.1` and `random_start=True`; the train script may override them.
  - `type` defaults to `'image'` when missing, so always write `"video"`.
  - The video path is `file_path` when `data_root` is None, else `os.path.join(data_root, file_path)`; an absolute `file_path` wins.
  - README §2.4: with absolute paths, set `DATASET_NAME=""` and point `DATASET_META_NAME` at the JSON.
- **Frame sampling** (same file):
  - `n = min(video_sample_n_frames, int(len(reader) * (drop_end - drop_start) // video_sample_stride))`, with defaults `video_length_drop_start=0.0` and `video_length_drop_end=1.0`.
  - `clip_length = min(video_length, (n-1)*stride + 1)`, then `np.linspace(start, start+clip_length-1, n)`.
  - There is **no fps resampling**: frames come at the file's native fps × stride.
  - So write windows at 24 fps and train with `--video_sample_stride=1` to match the model's 24 fps.
  - A window shorter than `video_sample_n_frames` silently gives fewer frames unless `min_video_sample_n_frames` is set. A 49-frame target needs ≥ 49 frames (≥ 2.04 s) per window, and 81 frames needs ≥ 3.38 s.
- **Reference launcher** `scripts/wan2.2_fun/train_lora.sh` is written for **A14B**: `--config_path=config/wan2.2/wan_civitai_i2v.yaml`, `--boundary_type="low"`, `--train_mode="inpaint"`, `--rank=64 --network_alpha=32`, `--target_name="q,k,v,ffn.0,ffn.2"`, `--use_peft_lora`, `--video_sample_n_frames=81`, `--video_sample_stride=2`, sample size 640, `--enable_bucket --random_hw_adapt --training_with_video_token_length --uniform_sampling`, `--gradient_checkpointing --low_vram`, `--max_grad_norm=0.05`, lr 1e-4, and `--mixed_precision="bf16"` set twice.
- **For 5B:**
  - README l.251/287: `--boundary_type=full` is for single-Transformer models such as TI2V-5B. The script default is `low`, and `--train_mode` defaults to `normal`.
  - `config/wan2.2/wan_civitai_5b.yaml` exists in the repo; it is unverified whether that is the right config for Fun-5B-InP.
  - The weights download uses `modelscope download --model PAI/Wan2.2-Fun-5B-InP` (README §3.1).
  - Inference: `examples/wan2.2_fun/predict_i2v_5b.py`, with `transformer_high_path` left as `None` (README l.672–717).

## 3. V100 / fp16 pitfalls
- Set **fp16 in both places**: `accelerate launch --mixed_precision="fp16"` and the script's `--mixed_precision="fp16"`. `train_lora.py` l.859–865 maps fp16 to `torch.float16`; bf16 on sm_70 is emulated and slow.
- For inference, README l.638 says to use `weight_dtype = torch.float16` on GPUs without bf16 support.
- The released weights are bf16-trained, so fp16 overflow/NaN is a risk (not tested). Watch for NaN loss early and keep `--max_grad_norm` small.
- Attention: use PyTorch SDPA (maintainer answer in VideoX-Fun issue #129, per the architecture spec). No FlashAttention or xformers on sm_70.
- On dgx11, set `HF_HUB_DISABLE_XET=1` for any HF download (from the lead's notes).

## 4. Music (NOT verified)
- archive.org is blocked from the sandbox; Free Music Archive and ccMixter were not reached. **No track, URL, licence, duration or BPM was verified, and no `music_manifest.csv` was produced.**
- Rules for building it on dgx11:
  - Take `licenseurl` from each item's own metadata.
  - Accept CC0 and CC BY; accept CC BY-SA but flag it; reject NC and ND.
  - Record artist, title, licence URL, file URL, duration, and BPM only if listed.
  - Exclude MTG-Jamendo: its README restricts the whole dataset to non-commercial use (project memory, 11 Dec).

## 5. Intended prep spec (from the task; not implemented)
- Cut each clip into 2–4 s windows at 24 fps, then scale/crop to 832×480.
- Drop near-static windows (e.g. a low frame-difference score) and near-black windows (e.g. low mean luma).
- Write the §2 JSON with absolute `file_path`, `width=832`, `height=480`, and `text` taken from the cleaned title.
- Keep a lineage column back to `pexels_id` and the licence.
- On dgx11, use the ffmpeg CLI at `/usr/bin/ffmpeg`; there is no curl, so use Python stdlib or wget.

## 6. Open questions
1. **Training source:** ask Pexels for permission, or pick an ML-permissive source (CC0/CC BY concert video, e.g. Wikimedia Commons, or an open research video set such as OpenVid-1M). None of these were checked here.
2. What `https://pexels.com/download/video/<id>` resolves to: rendition, resolution, bytes, and whether scripted access is allowed at all.
3. Per-clip width, height and fps: not in the metadata; run ffprobe after download.
4. Is `config/wan2.2/wan_civitai_5b.yaml` the right config for Wan2.2-Fun-5B-InP LoRA training, with `--boundary_type=full` and `--train_mode=inpaint`?
5. Is fp16 LoRA training of Wan2.2-5B numerically stable on V100?
6. Which electronic tracks to use for the 10–30 music set (§4).
