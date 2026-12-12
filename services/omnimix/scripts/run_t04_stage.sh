#!/usr/bin/env bash
# T04 data stage (batch job, GPU 7, <= 3 h). Run from anywhere, no arguments:  bash scripts/run_t04_stage.sh
# Incremental and idempotent: every builder skips work that already exists, so a rerun continues.
#
# Two lanes on GPU 7 (each process caps its own GPU memory: analysis 4.5 GiB, builders 3.5 GiB):
#   lane A  music analysis: new edits/A1 tracks first (they feed every recipe), then the R mixes (shortest first,
#           MERT pooled per beat, no frame store) until the budget is used.
#   lane B  after lane A has finished e+a1: R1 plan + val renders -> R4 -> R5 -> R7 -> R3 -> more R1 renders.
# At the end: loaders GPU check (fp16 forward+backward), counts per set (results/T04_data/metrics.json).
set -u
cd "$(dirname "$0")/.." || exit 1
PROJ=$(pwd)
# shellcheck disable=SC1091
source env/activate.sh >/dev/null
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
BUDGET_MIN="${T04_BUDGET_MIN:-172}"          # hard guard: 3 h minus 8 min of slack (override only for smoke tests)
START=$(date +%s)
mkdir -p logs/T04_stage tmp
LOG=logs/T04_stage/stage.log
FLAG=tmp/T04_lane_a_music_done
rm -f "$FLAG"
say() { echo "[$(date +%FT%T)] $*" | tee -a "$LOG"; }
left() { echo $(( BUDGET_MIN - ($(date +%s) - START) / 60 )); }
# step NAME MINUTES CMD...  -> runs CMD under a hard timeout of MINUTES (never beyond the budget)
step() {
  local name=$1 mins=$2; shift 2
  local l; l=$(left)
  (( mins > l - 2 )) && mins=$(( l - 2 ))
  # smoke mode (T04_STEP_CAP_MIN=1): cap every builder step; the final checks keep their own limits
  if [ -n "${T04_STEP_CAP_MIN:-}" ] && [ "$name" != gpu_check ] && [ "$name" != counts ] && (( mins > T04_STEP_CAP_MIN )); then
    mins=$T04_STEP_CAP_MIN
  fi
  if (( mins < 1 )); then say "skip $name (budget used)"; return 0; fi
  say "start $name (<= ${mins} min)"
  timeout --kill-after=60 $(( mins * 60 )) "$@" >> "logs/T04_stage/$name.log" 2>&1
  local rc=$?
  say "end $name rc=$rc ($(tail -n 1 "logs/T04_stage/$name.log" | cut -c1-200))"
}

say "T04 stage start, budget ${BUDGET_MIN} min, GPU ${CUDA_VISIBLE_DEVICES}"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> "$LOG" 2>&1

lane_a() {
  step analysis_e_a1 40 python scripts/analyze_music.py --sets e,a1 --max-minutes 35 --workers 12 --log logs/T04_stage/analysis_e_a1.detail.log
  touch "$FLAG"
  local m=$(( $(left) - 12 ))
  step analysis_r "$m" python scripts/analyze_music.py --sets r --no-frames --max-minutes $(( m - 3 )) --workers 10 --log logs/T04_stage/analysis_r.detail.log
}

lane_b() {
  # wait for lane A's e + a1 analysis (bounded by the budget)
  while [ ! -f "$FLAG" ] && (( $(left) > 20 )); do sleep 20; done
  step r1_plan_render 20 python scripts/build_r1.py --per-track 6 --render-val 80 --render-train 60 --check 12 --max-minutes 18
  step r4 10 python scripts/build_r4.py --force --max-minutes 9
  step r5 30 python scripts/build_r5.py --force --max-minutes 28 --n-synth 2000 --max-degraded -1 --embed-short --shot-targets all --workers 8
  step r7 22 python scripts/build_r7.py --max-minutes 20 --real-frames-videos 1000
  local m=$(( $(left) - 35 )); (( m > 75 )) && m=75
  step r3 "$m" python scripts/build_r3.py --per-track 8 --variants 2 --max-minutes $(( m - 2 ))
  m=$(( ($(left) - 12) / 2 ))
  step r7_more_frames "$m" python scripts/build_r7.py --max-minutes $(( m - 1 )) --real-frames-videos 1000
  m=$(( $(left) - 12 ))
  step r1_more_renders "$m" python scripts/build_r1.py --per-track 6 --render-val 1000 --render-train 400 --check 0 --max-minutes $(( m - 2 ))
}

lane_a &
PA=$!
lane_b &
PB=$!
wait "$PB"
wait "$PA"
step gpu_check 8 python scripts/t04_gpu_check.py --batch 4
step counts 3 python scripts/t04_counts.py
grep "^\[counts\]" logs/T04_stage/counts.log | tee -a "$LOG"
say "T04 stage done in $(( ($(date +%s) - START) / 60 )) min"
