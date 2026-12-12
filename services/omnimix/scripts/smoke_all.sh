#!/usr/bin/env bash
# T01: run the three V100 smoke tests sequentially on one GPU and write results/smoke/summary.json.
#   1. scripts/smoke_bridge.py  Wan2.2-Fun-5B-InP start+end-frame bridge, fp16, 33f 480x832, 30 steps
#   2. scripts/smoke_lora.sh    VideoX-Fun LoRA training, 3 steps, fp16, rank 32, grad checkpointing
#   3. scripts/smoke_ace.py     ACE-Step 1.5 instrumental repaint of a 6-s gap, fp16 (fp32 fallback on NaN)
# Exit status is non-zero if any smoke is not "ok" (a skipped smoke because weights are missing counts as failed).
# usage: bash scripts/smoke_all.sh [--gpu IDX] [--only bridge,lora,ace] [--collect] [-h]
#   --collect  do not run anything; rebuild summary.json from the existing results/smoke/*.json
# Timeouts (s) can be overridden with T_BRIDGE / T_LORA / T_ACE in the environment.
set -uo pipefail
PROJ="${PROJ:-/cluster/vol1/radutv/omni_records}"
GPU="${CUDA_VISIBLE_DEVICES:-7}"
ONLY="bridge,lora,ace"
COLLECT=0
T_BRIDGE="${T_BRIDGE:-2400}"; T_LORA="${T_LORA:-2400}"; T_ACE="${T_ACE:-1200}"  # seconds; env-overridable
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2;;
    --only) ONLY="$2"; shift 2;;
    --collect) COLLECT=1; shift;;
    -h|--help) sed -n 2,10p "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "unknown option $1" >&2; exit 64;;
  esac
done
cd "$PROJ" || exit 1
# shellcheck disable=SC1091
source env/activate.sh
export CUDA_VISIBLE_DEVICES="$GPU"
OUT="$PROJ/results/smoke"; mkdir -p "$OUT"
LOGD="$PROJ/logs/smoke"; mkdir -p "$LOGD"
echo "[smoke_all] $(date -Is) GPU=$GPU only=$ONLY"
nvidia-smi --id="$GPU" --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
nvidia-smi --id="$GPU" --query-compute-apps=pid,used_memory --format=csv,noheader

declare -A RC SEC
run_one() {  # name timeout cmd...
  local name="$1" tmo="$2"; shift 2
  local t0; t0=$(date +%s)
  echo "[smoke_all] $(date -Is) start $name (timeout ${tmo}s)"
  timeout --kill-after=60 "$tmo" "$@" > "$LOGD/$name.log" 2>&1
  RC[$name]=$?
  SEC[$name]=$(( $(date +%s) - t0 ))
  echo "[smoke_all] $(date -Is) end $name rc=${RC[$name]} ${SEC[$name]}s (log logs/smoke/$name.log)"
}
if [[ "$COLLECT" == 0 ]]; then
[[ ",$ONLY," == *",bridge,"* ]] && run_one bridge "$T_BRIDGE" python scripts/smoke_bridge.py --timeout-s $((T_BRIDGE - 60))
[[ ",$ONLY," == *",lora,"* ]]   && run_one lora   "$T_LORA"   bash scripts/smoke_lora.sh --timeout-s $((T_LORA - 120))
[[ ",$ONLY," == *",ace,"* ]]    && run_one ace    "$T_ACE"    python scripts/smoke_ace.py --timeout-s $((T_ACE - 60))
fi

python - "$OUT" "$ONLY" "${RC[bridge]:-}" "${RC[lora]:-}" "${RC[ace]:-}" "${SEC[bridge]:-}" "${SEC[lora]:-}" "${SEC[ace]:-}" <<'PY'
import json, os, sys, time
out, only = sys.argv[1], sys.argv[2].split(",")
rcs = dict(zip(["bridge", "lora", "ace"], sys.argv[3:6]))
secs = dict(zip(["bridge", "lora", "ace"], sys.argv[6:9]))
files = {"bridge": "bridge.json", "lora": "lora.json", "ace": "ace.json"}
summ = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "smokes": {}}
for n in only:
    p = os.path.join(out, files[n])
    try:
        r = json.load(open(p))
    except Exception as e:
        r = {"status": "failed", "error": f"no/invalid result file {p}: {e!r}"}
    r = {k: v for k, v in r.items() if k not in ("traceback", "log_tail", "fwd_ms_all")}
    summ["smokes"][n] = {"status": r.get("status"), "returncode": int(rcs[n]) if rcs[n] else None, "collected_only": not rcs[n],
                         "wall_seconds": int(secs[n]) if secs[n] else None, "result_file": f"results/smoke/{files[n]}",
                         "result": r}
summ["all_ok"] = all(s["status"] == "ok" and s["returncode"] in (0, None) for s in summ["smokes"].values())
json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=2)
print(json.dumps({n: (s["status"], s["returncode"], s["wall_seconds"]) for n, s in summ["smokes"].items()}))
print("ALL_OK" if summ["all_ok"] else "SOME_FAILED")
sys.exit(0 if summ["all_ok"] else 1)
PY
