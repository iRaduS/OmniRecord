#!/usr/bin/env bash
# T07 tagger evaluation: base Qwen3-VL zero-shot vs LoRA (newest runs/tagger adapter) on the val windows + gold set.
# Run from the repo root with no arguments (<= 20 min). Output: results/T07_tagger_eval/{metrics,config,provenance}.json
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source env/activate.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
mkdir -p logs/T07
LOG=logs/T07/eval_tagger_$(date +%Y%m%d_%H%M%S).log
echo "start $(date -Is)" | tee -a "$LOG"
timeout 19m python scripts/tagger/eval_tagger.py --modes base,lora --batch 12 --exp T07_tagger_eval >> "$LOG" 2>&1
rc=$?
echo "end $(date -Is) rc=$rc" | tee -a "$LOG"
exit $rc
