#!/usr/bin/env bash
# T08 — L2 gated cross-attention adapters (+ coupler) on the frozen L1-LoRA'd Wan2.2-Fun-5B-InP.
# Run unattended from the repo root, no arguments:  bash scripts/train_l2.sh
# - always GPUs 0-5 (6 DDP ranks via torchrun), fp16 autocast + fp32 masters + GradScaler, gradient checkpointing
# - AdamW lr 1e-4 adapters / 3e-5 coupler, 1,500 steps max, checkpoint every 250 (keep 4), auto-resume
# - wall-clock guard: 2 h from launcher start (stop + save 4 min before), outer timeout guard + 8 min
# Env overrides (dry runs only): L2_OUT, L2_MAX_STEPS, L2_STOP_AT, L2_GUARD_S, L2_CKPT_EVERY, L2_EXTRA.
set -uo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"
source env/activate.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export L2_T0="${L2_T0:-$(date +%s)}"
OUT="${L2_OUT:-$PROJ/runs/L2}"
MAX_STEPS="${L2_MAX_STEPS:-1500}"
STOP_AT="${L2_STOP_AT:-0}"
GUARD_S="${L2_GUARD_S:-7200}"
CKPT_EVERY="${L2_CKPT_EVERY:-250}"
HARD_S=$(( GUARD_S + 480 ))
PORT=$(( 29600 + RANDOM % 200 ))
mkdir -p "$OUT" "$PROJ/trash"
LOG="$OUT/train.log"
{
  echo "[$(date -Is)] train_l2 start out=$OUT max_steps=$MAX_STEPS stop_at=$STOP_AT guard_s=$GUARD_S"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
} >> "$LOG" 2>&1
for d in "$OUT"/checkpoint-*; do   # incomplete checkpoints (no done.json) -> trash
  [ -d "$d" ] && [ ! -f "$d/done.json" ] && mv "$d" "$PROJ/trash/L2_incomplete_$(basename "$d")_$(date +%s)"
done
EQ=""
[ -f "$OUT/equiv.json" ] || EQ="--equiv-check"
timeout --kill-after=60 "$HARD_S" python -m torch.distributed.run --standalone --nproc_per_node 6 \
  --master_port "$PORT" scripts/train_l2.py --out "$OUT" --max-steps "$MAX_STEPS" --stop-at-step "$STOP_AT" \
  --guard-s "$GUARD_S" --ckpt-every "$CKPT_EVERY" --keep 4 --lr 1e-4 --lr-coupler 3e-5 $EQ ${L2_EXTRA:-} \
  >> "$LOG" 2>&1
RC=$?
echo "[$(date -Is)] train_l2 exit $RC" >> "$LOG"
python scripts/l2/l2_summary.py "$OUT" >> "$LOG" 2>&1 || true
exit $RC
