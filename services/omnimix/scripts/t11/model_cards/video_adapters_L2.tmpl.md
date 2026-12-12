<!-- out: reports/model_cards/video_adapters_L2.md -->
# Model card: OmniMix gated cross-attention adapters (L2)

Numbers carry **[§]** citations checked by `scripts/check_report_numbers.py`. Overview: `reports/FINAL_REPORT.md` §2.2.

## Model
| | |
|---|---|
| checkpoint | `runs/L2/checkpoint-1350` (adapters + MERT projection + coupler copy) |
| base | the L1 model (Wan2.2-Fun-5B-InP + L1 LoRA, Apache-2.0 base), frozen |
| method | 15 `GatedCrossAttnAdapter` (`src/omnimix/core.py`) after every 2nd DiT block, zero-initialised gates |
| conditioning | coupler video tokens + per-beat MERT-v2 music tokens. MERT-v2-FullSong is **CC BY-NC 4.0** (local model card) |
| trainable parameters | {{reports/T08_adapters.json:key_numbers.trainable_total|,d}} |

## Training data
- **Rows:** {{reports/T08_adapters.json:key_numbers.train_rows|,d}} train / {{reports/T08_adapters.json:key_numbers.val_rows|,d}} val.
- **Sources:** R6 intra/gradual windows from the T1 aftermovies, plus R7 real and synthetic A/V transition pairs.
- **Tier:** T1.

## Hyperparameters
- AdamW lr 1e-4 (adapters) and 3e-5 (coupler), weight decay 0.01, 50 warm-up steps, gradient clip 1.0.
- 6 GPUs with manual gradient all-reduce, batch 1 per GPU; fp16 autocast (reports/T08_adapters.md).
- {{L2S:last_step|d}} steps (guard stop) in {{CMP:stages.9.wall_h|.2f}} h.

## Metrics
- **Training loss:** first-10 mean {{L2S:loss_first10_mean|.4f}}, last-10 mean {{L2S:loss_last10_mean|.4f}}.
- **Held-out loss at step 1250:** {{L2S:val.4.val_loss_l2|.5f}} with adapters vs {{L2S:val.4.val_loss_gate0_l1|.5f}} with gates zeroed.
- **Gates:** final mean |gate| {{L2S:gate_abs_mean_last|.4f}}.
- **Bridge evaluation, L1+L2 vs L1:**
  - endpoint LPIPS {{EB:metrics.l1_l2.endpoint_lpips|.3f}} vs {{EB:metrics.l1.endpoint_lpips|.3f}};
  - paired difference {{EB:paired.l1_l2-l1.endpoint_lpips|.4f}}, so **no measurable effect**.

## Intended use and limitations
- **Status:** research prototype. It is wired into `omnimix render --adapters on`, but its effect is nil at this training budget.
- **Next step:** a larger gate learning rate or a longer run is needed.
- **Licence:** non-commercial only (MERT is CC BY-NC, and the training data is T1).
- **Failure seen:** with adapters on, one bridge worker of the rules-planner ablation failed (rc=1), and that render fell back to adapters off.
