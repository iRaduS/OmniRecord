<!-- out: reports/model_cards/video_lora_L1.md -->
# Model card: OmniMix video-bridge LoRA (L1)

Numbers carry **[§]** citations checked by `scripts/check_report_numbers.py`. Overview: `reports/FINAL_REPORT.md` §2.1 and §4.1.

## Model
| | |
|---|---|
| checkpoint | `runs/L1/checkpoint-2300` |
| base model | Wan2.2-Fun-5B-InP (`models/alibaba-pai__Wan2.2-Fun-5B-InP`), licence Apache-2.0 (local model card), via VideoX-Fun |
| task | start+end-frame conditioned bridge between two shots (21–33 frames at 24 fps) |
| method | PEFT LoRA rank 32, alpha 16 on `q,k,v,o,ffn.0,ffn.2`; VideoX-Fun InP masking with first/last frames kept (reports/T03_video_lora.md) |

## Training data
- **Source:** yt-dlp-fetched festival aftermovies and concert edits. **Tier T1** (research-only; amendment A1).
- **Videos:** {{reports/T03_video_lora.json:key_numbers.videos_train|d}} train / {{reports/T03_video_lora.json:key_numbers.videos_val|d}} val (split by source video).
- **Windows:** {{reports/T03_video_lora.json:key_numbers.metadata_train|,d}} 33-frame 832×480 train windows, captioned from SigLIP 2 zero-shot tags.

## Hyperparameters
- lr 1e-4, constant with 100 warm-up steps; batch 1 per GPU on 6 V100s.
- fp16 with fp32 trainable params; gradient checkpointing; umT5 text embeddings from an fp32 cache.
- {{L1G:step|d}} steps in {{CMP:stages.1.wall_h|.2f}} h ({{CMP:stages.1.gpu_h|.1f}} GPU-h).
- Rank-mean loss: first-100 {{FIG:L1.loss_first100_mean|.4f}}, last-100 {{FIG:L1.loss_last100_mean|.4f}}.

## Metrics (100 held-out triplets, 480p; `results/eval_bridges_summary.json`)
| metric | base | L1 |
|---|---|---|
| endpoint LPIPS ↓ | {{EB:metrics.base.endpoint_lpips|.3f}} | {{EB:metrics.l1.endpoint_lpips|.3f}} |
| endpoint PSNR, last frame (dB) ↑ | {{EB:metrics.base.endpoint_psnr_last|.2f}} | {{EB:metrics.l1.endpoint_psnr_last|.2f}} |
| LPIPS to real middle frames ↓ | {{EB:metrics.base.gt_lpips|.3f}} | {{EB:metrics.l1.gt_lpips|.3f}} |
| flicker ↓ | {{EB:metrics.base.flicker|.4f}} | {{EB:metrics.l1.flicker|.4f}} |
| NaN/black rate | {{EB:metrics.base.nan_or_black|.2f}} | {{EB:metrics.l1.nan_or_black|.2f}} |

The pre-registered expectation "L1 endpoint LPIPS ≤ base" was **met**: paired difference {{EB:paired.l1-base.endpoint_lpips|.4f}}.

## Intended use and limitations
- **Intended use:** research use only. Short generated transitions inside an aftermovie edit (`omnimix render --video-bridges lora`).
- **Not for:** commercial use or redistribution (T1 training data); general video generation.
- **End-frame adherence:** remains weaker than start-frame adherence. The pipeline blends the last 4 frames toward the target (T12).
- **Data volume:** only {{reports/T03_video_lora.json:key_numbers.videos_train|d}} train videos (YouTube blocked most downloads).
- **Cost:** a 704p bridge needs about 22 GiB on a V100.
- **Evaluation:** no human evaluation was run.
