<!-- out: reports/model_cards/coupler.md -->
# Model card: OmniMix TransitionCoupler

Numbers carry **[§]** citations checked by `scripts/check_report_numbers.py`. Overview: `reports/FINAL_REPORT.md` §2.4 and §4.3.

## Model
| | |
|---|---|
| checkpoint | `runs/coupler/best.pt` (a fine-tuned copy is inside the L2 checkpoint) |
| architecture | TransitionCoupler from `src/omnimix/core.py`, {{CLOG:L0.params|,d}} parameters, from scratch |
| inputs/outputs | audio/video context around a transition → DJ technique, length, automation and FX curves, impact position, video-transition class, joint `z_audio`/`z_video` embeddings |

## Training data
- R7 synthetic DJ transitions (rendered from A1 music with logged automation, R1).
- R7 real A/V pairs from the T1 aftermovies.
- **Tier T1.**

## Hyperparameters
- AdamW lr 1e-4, weight decay 0.05, input-feature dropout, window jitter; early stopping (patience 12).
- Stopped at step {{CLOG:L-1.step|d}}, best val total {{CLOG:L-1.best_val_total|.3f}}, {{CLOG:L-1.time_s|.0f}} s on 1 V100.

## Metrics (held-out val; learned vs rules)
- **DJ technique accuracy:** {{PC:r18.learned|.4f}} vs {{PC:r18.rules|.4f}}.
- **Automation L1:** {{PC:r21.learned|.4f}} vs {{PC:r21.rules|.4f}}.
- **Impact alignment error:** {{PC:r25.learned|.4f}} beats. Pre-registered < 1 beat, **met**.
- **Impact error vs the true impact:** {{PC:r23.learned|.2f}} beats (not pre-registered; poor).
- **Synthetic a2v retrieval top-1:** {{PC:r26.learned|.4f}} (chance 0.0062).
- **Real-cut A/V sync accuracy:** {{PC:r42.learned|.4f}}, below chance ({{PC:r42.rules|.4f}}).

## Intended use and limitations
- **Intended use:** research use only. Chooses DJ transition techniques and automation in `omnimix render`; fallback rules.
- **Real-data timing:** not learned. Real-pair retrieval is near chance.
- **Overfitting:** fast (best at step 200), limited by data volume.
