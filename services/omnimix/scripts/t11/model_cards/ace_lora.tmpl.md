<!-- out: reports/model_cards/ace_lora.md -->
# Model card: OmniMix ACE-Step 1.5 audio-bridge LoRA

Numbers carry **[§]** citations checked by `scripts/check_report_numbers.py`. Overview: `reports/FINAL_REPORT.md` §2.3 and §4.2.

## Model
| | |
|---|---|
| checkpoint | `runs/ace_lora/best` (v1, lowest held-out loss at step {{PROMO:v1_best.step|d}}); v2 `runs/ace_lora_v2/best` not promoted |
| base model | ACE-Step 1.5 turbo (`models/ACE-Music__Ace-Step1.5`), licence MIT (local model card) |
| task | repaint a time-masked transition region between two tracks (instrumental) |
| method | PEFT LoRA rank {{runs/ace_lora/best/lora_config.json:rank|d}}, alpha {{runs/ace_lora/best/lora_config.json:alpha|.0f}}, on decoder attention + MLP ({{runs/ace_lora/best/lora_config.json:n_modules|d}} modules, {{runs/ace_lora/best/lora_config.json:trainable_params|,d}} params), fp16 |

## Training data
- **Windows:** R3 synthetic audio-bridge windows built from A1 tracks (Demucs instrumentals with a tempo ramp). {{reports/T06_ace_lora.json:key_numbers.train_windows_cached|d}} train windows for v1 and {{reports/T12_improve.json:key_numbers.ace_r3_train_windows|,d}} for v2.
- **Tier:** mostly T1 (MTG-Jamendo), plus some T0 archive.org tracks.

## Hyperparameters
- AdamW lr 1e-4, 100 warm-up steps then constant; grad clip 1.0; GradScaler; batch 1 window (reports/T06_ace_lora.md).
- v1: {{ACEV1:L-1.step|,d}} steps in {{CMP:stages.3.wall_h|.2f}} h, best val loss {{PROMO:v1_best.val_loss|.4f}}.
- v2: {{ACEV2:L-1.step|,d}} steps, best val loss {{PROMO:v2_best.val_loss|.4f}}.

## Metrics (60 held-out R3 windows; `results/T06_ace_eval/metrics.json`)
| arm | MR-STFT ↓ | seam downbeat hit | NaN rate |
|---|---|---|---|
| base | {{ACE:base.mrstft_mean|.3f}} | {{ACE:base.seam_hit_mean|.3f}} | {{ACE:base.nan_rate|.3f}} |
| LoRA, final step | {{ACE:lora.mrstft_mean|.3f}} | {{ACE:lora.seam_hit_mean|.3f}} | {{ACE:lora.nan_rate|.4f}} |
| LoRA `best` (deployed) | {{ACE:lora_best.mrstft_mean|.3f}} | {{ACE:lora_best.seam_hit_mean|.3f}} | {{ACE:lora_best.nan_rate|.3f}} |

- **Expectation:** "LoRA MR-STFT < base" was **met** (Wilcoxon p {{ACE:paired_mrstft.wilcoxon_p|.1e}}).
- **Held-out transition pairs** (n = 20), LoRA − base:
  - BPM drift {{EA:paired_heldout.ace_lora-ace_base.bpm_drift|.2f}} BPM;
  - downbeat hit {{EA:paired_heldout.ace_lora-ace_base.downbeat_hit|.3f}}.
- **v2 vs v1:** v2 scored MR-STFT {{PROMO:v2_mrstft_mean|.3f}} vs v1's {{PROMO:v1_mrstft_mean|.3f}}, so it was not promoted.

## Intended use and limitations
- **Intended use:** research use only. Generated audio bridges in `omnimix render --audio-bridges lora`. ACE base is the run-time fallback, then DSP.
- **Not robust in fp16:** in the final demo the LoRA bridge was non-finite, and ACE base was used instead.
- **What MR-STFT measures:** it rewards timbre/level matching to the R3 domain. The gain is probably partly domain adaptation, not better musical bridging.
- **No listening test** was run.
- **Loudness:** the `best` arm dips 4.8 dB in LUFS before T13's loudness matching.
