<!-- out: reports/model_cards/planner.md -->
# Model card: OmniMix EditMixPlanner

Numbers carry **[§]** citations checked by `scripts/check_report_numbers.py`. Overview: `reports/FINAL_REPORT.md` §2.4 and §4.3.

## Model
| | |
|---|---|
| checkpoint | `runs/planner/best.pt`: the T12 focal-loss retrain, byte-identical to `runs/planner_t12_focal/best.pt`. T05 original in `runs/planner/best_t05.pt` |
| architecture | EditMixPlanner from `src/omnimix/core.py`, {{PLOG:L0.params|,d}} parameters, trained from scratch (no base model) |
| inputs | beat-synchronous music features (MERT-v2, CC BY-NC 4.0) and shot features (SigLIP 2, Apache-2.0) |
| outputs | cut/no-cut per beat, shot pointer, video-transition class, cue points |

## Training data
- R5 multi-source episodes (real and synthetic), R4 real edits (cut grammar) and R1 cue targets.
- Derived from the T1 aftermovies and A1 music. **Tier T1.**

## Hyperparameters
- AdamW lr 3e-4, cosine; batch 64; early stopping (patience 8 evals every 50 steps); fp16.
- T05 run: stopped at step {{PLOG:L-1.step|d}}, best val total {{PLOG:L-1.best_val_total|.3f}}.
- Focal retrain: stopped at step {{runs/planner_t12_focal/log.jsonl:L-1.step|d}}, best val total {{runs/planner_t12_focal/log.jsonl:L-1.best_val_total|.3f}}.

## Metrics (held-out val; learned vs rules)
- **Cut beat-hit (±70 ms):** {{PC:r0.learned|.3f}}. Pre-registered ≥ 0.95, **met**, by construction.
- **Cut F1 (±1 beat):** R5 real {{PC:r1.learned|.4f}} vs rules {{PC:r1.rules|.4f}}; R4 {{PC:r13.learned|.4f}} vs {{PC:r13.rules|.4f}}.
- **Shot top-1 on R5 real:** {{PC:r2.learned|.4f}} (chance 0.0062).
- **Video-transition macro-F1 (T12):** {{reports/T12_improve.json:key_numbers.planner_focal_vtrans_macro_f1|.4f}}.

## Intended use and limitations
- **Intended use:** research use only. Plans cuts and shot order for `omnimix render --planner learned`; fallback `--planner rules`.
- **No bridges or gradual transitions on real inputs:** the bridges come from the pipeline's rule-based bridge policy.
- **Shot pointer:** mostly a static per-shot ranking. Diversity comes from decoding constraints (T14).
- **Model selection** used the reported val split.
