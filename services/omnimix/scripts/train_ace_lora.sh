#!/usr/bin/env bash
# T06: ACE-Step 1.5 repaint LoRA training launcher. Run from the repo root with no arguments.
# GPU 6 (CUDA_VISIBLE_DEVICES defaults to 6), <= 16 CPU threads, output runs/ace_lora/, logs logs/T06/.
# 1) caches conditioning for R3 windows not cached yet (resumable, <= 15 min train + 4 min val),
# 2) trains with a wall-clock guard so that the whole launcher ends within 2 h 15 min of its start
#    (final checkpoint saved at the guard; SIGTERM also saves). Resumes from the newest checkpoint.
set -uo pipefail
PROJ=/cluster/vol1/radutv/omni_records
cd "$PROJ" || exit 1
# shellcheck disable=SC1091
source env/activate.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
LOG=logs/T06; mkdir -p "$LOG" runs/ace_lora trash
T0=$(date +%s)
echo "[train_ace_lora.sh] start $(date -Is) gpu=$CUDA_VISIBLE_DEVICES" | tee -a "$LOG/train_launcher.log"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> "$LOG/train_launcher.log" 2>&1
timeout --kill-after=60 960 python scripts/prep_ace_r3.py --split train --max-seconds 900 >> "$LOG/prep_train.log" 2>&1
echo "[train_ace_lora.sh] prep train exit=$? $(date -Is)" | tee -a "$LOG/train_launcher.log"
timeout --kill-after=60 300 python scripts/prep_ace_r3.py --split val --limit 24 --max-seconds 240 >> "$LOG/prep_val.log" 2>&1
echo "[train_ace_lora.sh] prep val exit=$? $(date -Is)" | tee -a "$LOG/train_launcher.log"
WALL=$(( 8100 - ($(date +%s) - T0) ))
[ "$WALL" -lt 600 ] && WALL=600
timeout --signal=TERM --kill-after=120 $(( WALL + 600 )) \
  python scripts/train_ace_lora.py --run-dir runs/ace_lora --max-wall-s "$WALL" >> "$LOG/train.log" 2>&1
RC=$?
echo "[train_ace_lora.sh] train exit=$RC wall_guard=${WALL}s end $(date -Is)" | tee -a "$LOG/train_launcher.log"
exit $RC
