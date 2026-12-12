<!-- out: reports/model_cards/tagger_lora.md -->
# Model card: OmniMix clip-tagger LoRA (Qwen3-VL-8B)

Numbers carry **[§]** citations checked by `scripts/check_report_numbers.py`. Overview: `reports/FINAL_REPORT.md` §2.5 and §4.4.

## Model
| | |
|---|---|
| checkpoint | `runs/tagger/final` (PEFT adapter) |
| base model | Qwen3-VL-8B-Instruct (`models/Qwen__Qwen3-VL-8B-Instruct`), licence Apache-2.0 (local model card) |
| task | JSON tags per clip over 12 fields: scene, time of day, camera, performer, crowd, energy, pyro, lasers, confetti, blur, overexposed, shake |
| method | LoRA rank {{runs/tagger/final/adapter_config.json:r|d}}, alpha {{runs/tagger/final/adapter_config.json:lora_alpha|d}}, dropout {{runs/tagger/final/adapter_config.json:lora_dropout|.2f}} on language-model attention + MLP projections |

## Training data
- **Labels:** R9 agreement pseudo-labels, i.e. fields where Qwen3-VL zero-shot and SigLIP 2 zero-shot agree.
- **Windows:** {{LAB:train.n_windows|,d}} train windows from the T1 aftermovies. **Tier T1.**

## Hyperparameters
- AdamW lr 1e-4, 30 warm-up steps, cosine to 10 %; batch 4; grad clip 1.0; fp16 (reports/T07_tagger_vlx.md).
- {{TAGRUN:step|,d}} steps in {{TAGRUN:wall_min|.1f}} min, peak {{TAGRUN:peak_gib|.2f}} GiB.

## Metrics (macro accuracy over 12 fields)
| reference | base | LoRA |
|---|---|---|
| SigLIP 2 tags, val (n = {{TAG:n_val|d}}) | {{TAG:modes.base.acc_vs_siglip._macro|.4f}} | {{TAG:modes.lora.acc_vs_siglip._macro|.4f}} |
| gold set (n = {{TAG:n_gold|d}}, AI-labelled) | {{TAG:modes.base.acc_vs_gold._macro|.4f}} | {{TAG:modes.lora.acc_vs_gold._macro|.4f}} |

- **Speed:** {{TAG:modes.lora.s_per_clip|.3f}} s per clip with the LoRA.
- **JSON validity:** {{TAG:modes.lora.json_valid_rate|.2f}}.

## Intended use and limitations
- **Intended use:** research use only. Shot tags and bridge captions in `omnimix render --tagger lora`; fallback `--tagger siglip`.
- **Self-training:** the model is trained on its own agreed outputs, so the expected gain is small.
- **Weak agreement:** energy, shake and confetti have kappa ≤ 0.20 against SigLIP.
- **Gold set:** only 20 clips, labelled by an AI session, not by humans. The gold-set gain is not conclusive.
