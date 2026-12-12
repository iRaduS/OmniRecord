#!/usr/bin/env bash
# T03 dry-run driver for scripts/train_l1.sh: runs it in the foreground of this shell's job,
# optionally kills it (SIGTERM, then SIGKILL) once rank 0 has logged step >= KILL_AT, and always
# leaves no process behind (all processes whose command line contains --output_dir=$OMX_L1_OUT).
# usage: OMX_L1_OUT=... [OMX_L1_*=...] bash scripts/v1/l1_dryrun.sh <kill_at_step|0> <timeout_s>
set -uo pipefail
PROJ=/cluster/vol1/radutv/omni_records
KILL_AT="${1:-0}"; TMO="${2:-560}"; OUT="${OMX_L1_OUT:?set OMX_L1_OUT}"
mkdir -p "$OUT"
cleanup() { pkill -TERM -u "$USER" -f -- "output_dir=$OUT" 2>/dev/null; sleep 10; pkill -KILL -u "$USER" -f -- "output_dir=$OUT" 2>/dev/null; }
bash "$PROJ/scripts/train_l1.sh" > "$OUT/launch_$(date +%H%M%S).out" 2>&1 &
PID=$!; T0=$(date +%s); WHY=exited
while kill -0 "$PID" 2>/dev/null; do
  if (( KILL_AT > 0 )) && [[ -s "$OUT/steps_rank0.jsonl" ]]; then
    last=$(tail -n 1 "$OUT/steps_rank0.jsonl" | python -c 'import json,sys; print(json.loads(sys.stdin.read())["step"])' 2>/dev/null || echo 0)
    if (( last >= KILL_AT )); then WHY="killed_at_step_$last"; cleanup; break; fi
  fi
  if (( $(date +%s) - T0 > TMO )); then WHY=timeout; cleanup; break; fi
  sleep 3
done
wait "$PID" 2>/dev/null; RC=$?
cleanup >/dev/null 2>&1
echo "dryrun: $WHY rc=$RC after $(( $(date +%s) - T0 )) s; leftover=$(pgrep -u "$USER" -fc -- "output_dir=$OUT")"
