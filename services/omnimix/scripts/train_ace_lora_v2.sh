#!/usr/bin/env bash
# T12 (I2): ACE-Step 1.5 repaint LoRA v2 on the grown R3 train set. Run from the repo root with no arguments.
# Same method and settings as T06's v1 (scripts/train_ace_lora.py defaults: rank 32, lr 1e-4, warm-up 100,
# batch 1, fp16 DiT + fp32 LoRA, seed 0, best/ = lowest held-out loss on 24 val windows), output runs/ace_lora_v2/,
# logs logs/T12/. GPU 7 (CUDA_VISIBLE_DEVICES defaults to 7), <= 16 CPU threads.
# 1) caches conditioning for R3 train windows not cached yet, capped at 25 min (resumable; the count used is
#    written to runs/ace_lora_v2/prep_count.json), and the 24 val windows (normally already cached);
# 2) trains with a wall-clock guard so that the whole launcher ends within 1 h 50 min of its start (final checkpoint
#    at the guard; SIGTERM also saves). Resumes from the newest complete checkpoint of runs/ace_lora_v2.
# Promotion is NOT done here: scripts/eval_ace_lora.sh runs scripts/eval_ace_lora_v2.py (v1 vs v2 on T06's 60
# held-out windows, same seed and steps) and v2 replaces v1 only if its mean MR-STFT is lower.
# Dry-run overrides (env): ACE_V2_RUN_DIR, ACE_V2_MAX_STEPS, ACE_V2_SAVE_EVERY, ACE_V2_SKIP_PREP=1, ACE_V2_GUARD_S.
set -uo pipefail
PROJ=/cluster/vol1/radutv/omni_records
cd "$PROJ" || exit 1
# shellcheck disable=SC1091
source env/activate.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
RUN="${ACE_V2_RUN_DIR:-runs/ace_lora_v2}"
MAX_STEPS="${ACE_V2_MAX_STEPS:-1000000}"
SAVE_EVERY="${ACE_V2_SAVE_EVERY:-500}"
GUARD="${ACE_V2_GUARD_S:-6600}"          # 1 h 50 min including prep
PREP_S=1500                             # train-window prep cap (25 min)
LOG=logs/T12; mkdir -p "$LOG" "$RUN" trash
T0=$(date +%s)
echo "[train_ace_lora_v2.sh] start $(date -Is) gpu=$CUDA_VISIBLE_DEVICES run=$RUN guard=${GUARD}s" | tee -a "$LOG/ace_v2_launcher.log"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> "$LOG/ace_v2_launcher.log" 2>&1
if [ "${ACE_V2_SKIP_PREP:-0}" != "1" ]; then
  timeout --kill-after=60 $(( PREP_S + 60 )) python scripts/prep_ace_r3.py --split train --max-seconds "$PREP_S" >> "$LOG/ace_v2_prep_train.log" 2>&1
  echo "[train_ace_lora_v2.sh] prep train exit=$? $(date -Is)" | tee -a "$LOG/ace_v2_launcher.log"
  timeout --kill-after=60 300 python scripts/prep_ace_r3.py --split val --limit 24 --max-seconds 240 >> "$LOG/ace_v2_prep_val.log" 2>&1
  echo "[train_ace_lora_v2.sh] prep val exit=$? $(date -Is)" | tee -a "$LOG/ace_v2_launcher.log"
fi
python - "$RUN" <<'EOF' 2>&1 | tee -a "$LOG/ace_v2_launcher.log"
import json, sys, time
from pathlib import Path
d = json.loads(Path("data/r3/train.json").read_text())
n_r3 = len(d["samples"] if isinstance(d, dict) else d)
n_cached = len(list(Path("cache/ace_r3/train").glob("*.pt")))
rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "r3_train_windows": n_r3, "cached_train_windows_used": n_cached,
       "note": "the trainer loads every cached train window; uncached ones were not prepped within the cap"}
Path(sys.argv[1], "prep_count.json").write_text(json.dumps(rec, indent=1))
print("[train_ace_lora_v2.sh] prep_count", json.dumps(rec))
EOF
WALL=$(( GUARD - ($(date +%s) - T0) - 60 ))
[ "$WALL" -lt 300 ] && WALL=300
timeout --signal=TERM --kill-after=120 $(( WALL + 240 )) \
  python scripts/train_ace_lora.py --run-dir "$RUN" --max-wall-s "$WALL" --max-steps "$MAX_STEPS" \
    --save-every "$SAVE_EVERY" --seed 0 >> "$LOG/ace_v2_train.log" 2>&1
RC=$?
echo "[train_ace_lora_v2.sh] train exit=$RC wall_guard=${WALL}s end $(date -Is)" | tee -a "$LOG/ace_v2_launcher.log"
exit $RC
