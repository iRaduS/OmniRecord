#!/usr/bin/env bash
# Usage-limit-aware wrapper around scripts/run_task.sh for OmniMix (ported from acoustic_consistency/scripts/mx_run_task.sh).
# If an attempt ends with the Claude Code usage-limit message ("You've hit your ... limit · resets 8:10am ..."), archive its
# logs as logs/<ID>_try<k>.*, sleep until the reset + 3 min, and start a continuation attempt (original brief + note).
# Stops after 3 attempts, when an attempt ends without a usage-limit stop, or when the deadline leaves < 30 min.
# usage: scripts/om_run_task.sh <ID> <tasks/brief.md> <budget_usd> <gpus> <minutes> <deadline_epoch_s>
set -uo pipefail
ID="$1"; BRIEF="$2"; BUDGET="$3"; GPUS="$4"; MIN="$5"; DEADLINE="${6:-0}"
PROJ="${PROJ:-/cluster/vol1/radutv/omni_records}"
cd "$PROJ" || exit 2
mkdir -p logs tasks
note () { echo "[$(date -Is)] om_run_task $ID: $*" | tee -a logs/OM_chain.log; }
limit_wait () {
python3 - "$ID" <<'PY'
import datetime, json, re, sys
try:
    r = json.loads(open("logs/%s.result.json" % sys.argv[1]).read())
except Exception:
    print(-1); sys.exit()
msg = str(r.get("result", ""))
if not (r.get("is_error") and re.search(r"hit your .*limit|usage limit|limit reached", msg, re.I)):
    print(-1); sys.exit()
m = re.search(r"resets\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)", msg, re.I)
now = datetime.datetime.now()
if not m:
    print(3600); sys.exit()
h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0)
t = now.replace(hour=h, minute=int(m.group(2) or 0), second=0, microsecond=0)
if t <= now:
    t += datetime.timedelta(days=1)
print(min(int((t - now).total_seconds()), 6 * 3600))
PY
}
B="$BRIEF"
for k in 1 2 3; do
  now=$(date +%s); T="$MIN"
  if [ "$DEADLINE" -gt 0 ]; then
    left=$(( (DEADLINE - now) / 60 ))
    if [ "$left" -lt 30 ]; then note "attempt $k skipped: only $left min before the deadline"; break; fi
    [ "$left" -lt "$T" ] && T="$left"
  fi
  note "attempt $k: brief $B, $T min, budget \$$BUDGET, gpus '$GPUS'"
  timeout $(( T * 60 + 300 )) bash scripts/run_task.sh "$ID" "$B" "$BUDGET" "$GPUS" "$T"
  for ext in stream.jsonl result.json exit start end stderr session_id; do
    [ -f "logs/$ID.$ext" ] && cp "logs/$ID.$ext" "logs/${ID}_try$k.$ext"
  done
  w=$(limit_wait)
  if [ "${w:--1}" -lt 0 ]; then note "attempt $k ended without a usage-limit stop (exit $(cat logs/$ID.exit 2>/dev/null))"; break; fi
  wake=$(( $(date +%s) + w + 180 ))
  if [ "$DEADLINE" -gt 0 ] && [ "$wake" -gt $(( DEADLINE - 1800 )) ]; then
    note "attempt $k hit the usage limit; reset in $w s is too late for the deadline: stop"; break
  fi
  note "attempt $k hit the usage limit; sleeping $(( w + 180 )) s until the reset"
  sleep $(( w + 180 ))
  B="tasks/.${ID}_continue_$((k + 1)).md"
  {
    cat "$BRIEF"
    echo
    echo "## Continuation (attempt $((k + 1)) of this task)"
    echo
    echo "Attempt $k of this task stopped at $(cat logs/${ID}_try$k.end 2>/dev/null) because the Claude Code usage limit was reached. Its work is in the repository and was not lost; its session log is \`logs/${ID}_try$k.stream.jsonl\`. Uncommitted changes:"
    echo
    git status --porcelain 2>/dev/null | grep -vE "^\?\? logs/" | head -80 | sed 's/^/    /'
    echo
    echo "Continue the task: review what exists, keep what works, fix what does not, finish the remaining steps and acceptance criteria, and write the report files named above (same names). Do not redo finished work without a reason."
  } > "$B"
done
exit 0
