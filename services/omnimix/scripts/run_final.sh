#!/usr/bin/env bash
# T10 final run: final 704p demo, ablation renders and every SPEC §7 evaluation, unattended and resumable.
#
#   bash scripts/run_final.sh            # from the repo root, no arguments
#
# Env: OMX_GPUS (comma list of physical GPUs, default 0,...,7); OMX_BUDGET_S (time guard, default 14100 s =
# 4 h - 5 min); OMX_TINY=1 (tiny end-to-end test: 0.3 min demo, 4 triplets, 2 audio pairs; outputs under
# renders/final_tiny, results/final_tiny, logs/final_tiny_*); OMX_MAX_GPU_GIB (per-process cap, 0 = auto);
# OMX_N_INTRA / OMX_N_CROSS / OMX_N_AUDIO_PAIRS / OMX_MINUTES override the sizes.
# Order (most important first): matrix -> (a) final demo -> (c) eval_bridges -> (b) ablations -> (d) eval_audio
# -> (e) T05/T07 eval reruns -> (f) results/final_summary.json. Each step logs to logs/final_<step>.log and appends
# {step, rc, wall_s} to logs/final_status.jsonl. A rerun skips finished outputs (renders with a passing output
# check, generated bridges, scored rows, audio rows).
set -uo pipefail
cd "$(dirname "$0")/.."
PROJ=$(pwd)
source env/activate.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_DISABLE_XET=1 VIDEOX_ATTENTION_TYPE=SDPA ACESTEP_USE_FLASH_ATTENTION=0
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

GPUS=${OMX_GPUS:-0,1,2,3,4,5,6,7}
TINY=${OMX_TINY:-0}
BUDGET=${OMX_BUDGET_S:-14100}
CAP=${OMX_MAX_GPU_GIB:-0}
START=$(date +%s)
DEADLINE=$((START + BUDGET))
FIRST_GPU=${GPUS%%,*}

if [[ "$TINY" == "1" ]]; then
  TAG=final_tiny; MIN=${OMX_MINUTES:-0.3}; NI=${OMX_N_INTRA:-2}; NC=${OMX_N_CROSS:-2}; NA=${OMX_N_AUDIO_PAIRS:-2}
  RDIR=renders/final_tiny; RES=results/final_tiny; EBWORK=data/eval_bridges_tiny; EAWORK=data/eval_audio_tiny
else
  TAG=final; MIN=${OMX_MINUTES:-2.5}; NI=${OMX_N_INTRA:-60}; NC=${OMX_N_CROSS:-40}; NA=${OMX_N_AUDIO_PAIRS:-20}
  RDIR=renders/final; RES=results; EBWORK=data/eval_bridges; EAWORK=data/eval_audio
fi
mkdir -p logs "$RES" "$RDIR"
STATUS=logs/${TAG}_status.jsonl
MAIN=logs/${TAG}_run.log
echo "$(date '+%F %T') run_final start tiny=$TINY gpus=$GPUS budget=${BUDGET}s minutes=$MIN triplets=$NI+$NC audio_pairs=$NA" | tee -a "$MAIN"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> "$MAIN" 2>&1

# step NAME MIN_NEEDED_S CMD... : run with a timeout bounded by the deadline; skip if too little time is left.
step() {
  local name=$1 need=$2; shift 2
  local now left t0 rc
  now=$(date +%s); left=$((DEADLINE - now - 120))
  if (( left < need )); then
    echo "$(date '+%F %T') step $name skipped: ${left}s left < ${need}s" | tee -a "$MAIN"
    echo "{\"step\": \"$name\", \"rc\": null, \"skipped\": \"deadline\", \"left_s\": $left}" >> "$STATUS"
    return 0
  fi
  echo "$(date '+%F %T') step $name start (timeout ${left}s): $*" | tee -a "$MAIN"
  t0=$(date +%s)
  timeout --kill-after=60 "$left" "$@" >> "logs/${TAG}_${name}.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') step $name rc=$rc in $(( $(date +%s) - t0 ))s" | tee -a "$MAIN"
  echo "{\"step\": \"$name\", \"rc\": $rc, \"wall_s\": $(( $(date +%s) - t0 )), \"end\": \"$(date '+%F %T')\"}" >> "$STATUS"
  return 0
}

COMMON_R=(--out "$RDIR" --minutes "$MIN" --res 704 --seed 0 --gpus "$GPUS" --max-gpu-gib "$CAP"
          --matrix results/fallback_matrix.json)

# (0) fallback matrix
step matrix 10 python -m omnimix.checkpoints --out results/fallback_matrix.json --print
# (a) final demo, all learned parts that resolved
step a_demo 600 python scripts/final_steps.py render --variants full "${COMMON_R[@]}" --deadline-epoch "$DEADLINE"
# (c) video-bridge evaluation; leave >= 50 min (full) for (b), (d), (e), (f)
if [[ "$TINY" == "1" ]]; then RESERVE=900; else RESERVE=3000; fi
step c_eval_bridges 900 python scripts/eval_bridges.py --n-intra "$NI" --n-cross "$NC" --gpus "$GPUS" \
    --work "$EBWORK" --out "$RES/eval_bridges.csv" --summary "$RES/eval_bridges_summary.json" \
    --deadline-epoch $((DEADLINE - RESERVE)) --max-gpu-gib "$CAP"
# (b) ablations (same inputs and seed)
step b_ablations 600 python scripts/final_steps.py render --variants rules_planner,no_adapters,no_lora,dsp_audio \
    "${COMMON_R[@]}" --deadline-epoch $((DEADLINE - 900))
# (d) audio evaluation (demo transitions of full / no_lora / dsp_audio + held-out pairs + T06 R3 fold-in)
step d_eval_audio 300 env CUDA_VISIBLE_DEVICES="$FIRST_GPU" python scripts/eval_audio.py --n-pairs "$NA" \
    --demo-dirs "$RDIR/full,$RDIR/no_lora,$RDIR/dsp_audio" --out "$RES/eval_audio.csv" \
    --summary "$RES/eval_audio_summary.json" --work "$EAWORK" --deadline-epoch $((DEADLINE - 300))
# (e) planner/coupler and tagger evaluations (rerun only if their checkpoints changed)
step e_evals 120 python scripts/final_steps.py evals --gpus "$GPUS" --status "$RES/final_evals_step.json"
# (f) final summary
step f_summary 10 python scripts/final_steps.py summary --out "$RDIR" --summary "$RES/final_summary.json" \
    --bridges-summary "$RES/eval_bridges_summary.json" --audio-summary "$RES/eval_audio_summary.json" \
    --status-dir logs --evals-status "$RES/final_evals_step.json" $([[ "$TINY" == "1" ]] && echo --tiny)
echo "$(date '+%F %T') run_final done in $(( $(date +%s) - START ))s" | tee -a "$MAIN"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> "$MAIN" 2>&1
exit 0
