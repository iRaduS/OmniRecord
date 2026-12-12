#!/usr/bin/env bash
# T06: base vs LoRA ACE-Step repaint evaluation on >= 50 held-out R3 windows (<= 30 min).
# Run from the repo root with no arguments. Uses the newest checkpoint of runs/ace_lora (else the
# dry run). Writes results/ace_lora_eval.csv, results/T06_ace_eval/*.json, results/ace_examples/*.wav
# and reports/figs/T06_ace_*.png; also keeps a copy of the CSV/metrics per checkpoint.
set -uo pipefail
PROJ=/cluster/vol1/radutv/omni_records
cd "$PROJ" || exit 1
# shellcheck disable=SC1091
source env/activate.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
LOG=logs/T06; mkdir -p "$LOG"
echo "[eval_ace_lora.sh] start $(date -Is)" | tee -a "$LOG/eval_launcher.log"
# T12: if an ACE LoRA v2 checkpoint exists (scripts/train_ace_lora_v2.sh), first run the pre-declared promotion test
# (v1 vs v2 on T06's 60 held-out windows, seed 1234, 8 steps; <= 22 min) -> results/T12_ace_promotion.json.
# Without runs/ace_lora_v2 this block is skipped and the script behaves exactly as before.
if compgen -G "runs/ace_lora_v2/best/lora.safetensors" > /dev/null || compgen -G "runs/ace_lora_v2/ckpt_*/DONE" > /dev/null; then
  mkdir -p logs/T12
  timeout --kill-after=60 1320 python scripts/eval_ace_lora_v2.py --max-wall-s 1200 >> logs/T12/ace_v2_eval.log 2>&1
  echo "[eval_ace_lora.sh] T12 v2 promotion test exit=$? $(python -c "import json;d=json.load(open('results/T12_ace_promotion.json'));print('promote',d.get('promote'),d.get('v1_mrstft_mean'),d.get('v2_mrstft_mean'))" 2>/dev/null) $(date -Is)" | tee -a "$LOG/eval_launcher.log"
  # T13: re-score v2 with bridge loudness matching on (same 60 windows) so it enters the T13 checkpoint rule
  # (omnimix.ace_choice; rows merged into results/T13_ace_rescore.csv, decision in results/T13_ace_choice.json).
  timeout --kill-after=60 900 python scripts/t13_ace_rescore.py --arms v2 --max-wall-s 780 >> logs/T12/ace_v2_eval.log 2>&1
  echo "[eval_ace_lora.sh] T13 v2 re-score exit=$? $(python -m omnimix.ace_choice 2>/dev/null) $(date -Is)" | tee -a "$LOG/eval_launcher.log"
fi
timeout --kill-after=60 1680 python scripts/eval_ace_lora.py --n 60 --max-wall-s 1440 >> "$LOG/eval.log" 2>&1
RC=$?
CK=$(python -c "import json,pathlib;p=pathlib.Path(json.load(open('results/T06_ace_eval/metrics.json'))['ckpt']);print(p.parent.name+'_'+p.name)" 2>/dev/null || echo unknown)
mkdir -p "results/T06_ace_eval/by_ckpt/$CK"
cp -f results/ace_lora_eval.csv results/T06_ace_eval/metrics.json "results/T06_ace_eval/by_ckpt/$CK/" 2>/dev/null
timeout 300 python scripts/plot_ace_lora.py >> "$LOG/eval.log" 2>&1
echo "[eval_ace_lora.sh] eval exit=$RC ckpt=$CK end $(date -Is)" | tee -a "$LOG/eval_launcher.log"
exit $RC
