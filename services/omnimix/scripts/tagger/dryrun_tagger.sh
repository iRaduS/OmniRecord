#!/usr/bin/env bash
# T07 dry run of the tagger LoRA: phase A runs 12 steps (saves at 10 and 12), phase B auto-resumes from
# checkpoint-12 and runs to step 24. Output runs/tagger_dryrun/ (never used by the pipeline), logs/T07/dryrun_*.log.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source env/activate.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
OUT=runs/tagger_dryrun
if [ -d "$OUT" ]; then mkdir -p trash; mv "$OUT" "trash/T07_tagger_dryrun_$(date +%s)"; fi
timeout 900 python scripts/tagger/train_tagger.py --out "$OUT" --max-steps 1000 --stop-at 12 --save-every 10 \
  --log-every 1 --wall-min 14 > logs/T07/dryrun_A.log 2>&1; echo "A rc=$?"
timeout 900 python scripts/tagger/train_tagger.py --out "$OUT" --max-steps 1000 --stop-at 24 --save-every 10 \
  --log-every 1 --wall-min 14 > logs/T07/dryrun_B.log 2>&1; echo "B rc=$?"
