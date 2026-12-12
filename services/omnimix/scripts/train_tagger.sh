#!/usr/bin/env bash
# T07 tagger LoRA training (Qwen3-VL-8B, rank 16, fp16 + grad. checkpointing, lr 1e-4) on R9 agreement labels.
# Run from the repo root with no arguments. GPU: $CUDA_VISIBLE_DEVICES (default 6). Auto-resumes from
# runs/tagger/checkpoint-*; checkpoint every 200 steps (keep 3); python wall guard 90 min, hard timeout 98 min.
# Override: OMX_TAGGER_MAX_STEPS (default from the T07 dry-run projection), OMX_TAGGER_WALL_MIN.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source env/activate.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
mkdir -p runs/tagger logs/T07
LOG=logs/T07/train_tagger_$(date +%Y%m%d_%H%M%S).log
if [ ! -s data/v1/tagger/labels.jsonl ]; then echo "missing data/v1/tagger/labels.jsonl" | tee -a "$LOG"; exit 2; fi
# CLAUDE.md: cap at 11 GiB if another user's process is on the granted GPU.
MEMF=0
for pid in $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  u=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
  if [ -n "$u" ] && [ "$u" != "$USER" ]; then MEMF=0.34375; echo "foreign process $pid ($u) on GPU -> 11 GiB cap" | tee -a "$LOG"; fi
done
echo "start $(date -Is) gpu=$CUDA_VISIBLE_DEVICES memfrac=$MEMF" | tee -a "$LOG"
timeout 98m python scripts/tagger/train_tagger.py --out runs/tagger \
  --max-steps "${OMX_TAGGER_MAX_STEPS:-1300}" --wall-min "${OMX_TAGGER_WALL_MIN:-90}" \
  --save-every 200 --keep 3 --batch 4 --lr 1e-4 --mem-fraction "$MEMF" >> "$LOG" 2>&1
rc=$?
echo "end $(date -Is) rc=$rc" | tee -a "$LOG"
exit $rc
