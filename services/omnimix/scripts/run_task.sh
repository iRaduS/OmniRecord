#!/usr/bin/env bash
# Run one Claude Code task unattended inside $PROJ (OmniMix). Adapted from the claude-code-remote-jobs template.
# usage: scripts/run_task.sh <TASK_ID> <task_md> [budget_usd] [cuda_visible_devices] [time_limit_min]
set -uo pipefail
PROJ="${PROJ:-/cluster/vol1/radutv/omni_records}"
TASK_ID="$1"; TASK_MD="$2"; BUDGET="${3:-60}"; GPUS="${4:-}"; TLIM="${5:-120}"
cd "$PROJ"
mkdir -p logs reports reports/figs cache/hf cache/pip cache/torch cache/xdg cache/nv tmp trash
export HF_HOME="$PROJ/cache/hf" PIP_CACHE_DIR="$PROJ/cache/pip" TORCH_HOME="$PROJ/cache/torch" \
       XDG_CACHE_HOME="$PROJ/cache/xdg" TMPDIR="$PROJ/tmp" MPLCONFIGDIR="$PROJ/cache/xdg/mpl" \
       CUDA_CACHE_PATH="$PROJ/cache/nv" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPUS" PYTHONUNBUFFERED=1 \
       HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PROJ="$PROJ"
SID=$(python3 -c 'import uuid; print(uuid.uuid4())')
echo "$SID" > "logs/${TASK_ID}.session_id"
date -Is > "logs/${TASK_ID}.start"
APPEND="$(cat tasks/SYSTEM_APPEND.txt) Hard time limit for this task: ${TLIM} minutes from now (started $(date -Is)); the process is killed at the limit. Granted GPUs (CUDA_VISIBLE_DEVICES): '${GPUS}' (empty means CPU only). Write the report files early, update them as you go, and finish well before the limit even if the result is partial."
"${CLAUDE_BIN:-/home/radutv/.local/bin/claude}" -p "$(cat "$TASK_MD")" \
  --model "${CLAUDE_MODEL:-claude-opus-5-5}" --effort "${CLAUDE_EFFORT:-xhigh}" \
  --output-format stream-json --verbose \
  --session-id "$SID" \
  --agents "$(cat "$PROJ/configs/agents.json")" \
  --settings '{"autoMemoryEnabled": false}' \
  --permission-mode acceptEdits --permission-prompts none \
  --allowedTools "Bash,Read,Edit,Write,Glob,Grep,WebFetch,WebSearch,TodoWrite,Task,Agent" \
  --disallowedTools "Bash(sudo *),Bash(su *),Bash(kill -9 -1*),Bash(pkill *),Bash(killall *),Bash(rm -rf /*),Bash(rm -fr /*),Bash(rm -r /*),Bash(git push *),Bash(rm -f /dev/*),Bash(rm /dev/*),Bash(nvidia-smi -r*),Bash(nvidia-smi -pm*),Bash(crontab *)" \
  --max-budget-usd "$BUDGET" \
  --append-system-prompt "$APPEND" \
  > "logs/${TASK_ID}.stream.jsonl" 2> "logs/${TASK_ID}.stderr"
rc=$?
echo "$rc" > "logs/${TASK_ID}.exit"
date -Is > "logs/${TASK_ID}.end"
grep '"type":"result"' "logs/${TASK_ID}.stream.jsonl" | tail -n 1 > "logs/${TASK_ID}.result.json" || true
exit 0
