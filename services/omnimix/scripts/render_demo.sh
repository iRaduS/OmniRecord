#!/usr/bin/env bash
# T09 final-render launcher (unattended; run by the batch job). Renders the demo with every learned part on, then the
# SPEC section 7 ablations, from the same inputs and seed, one variant after another, each using all --gpus for its
# video bridges (one Wan worker per GPU). Outputs: renders/final/<variant>/{aftermovie.mp4,edl.json,mix.wav,
# plan_debug.json,timing.json,log.txt,stdout.txt} and renders/final/summary.json.
#
# Variants (same --clips/--masters/--minutes/--seed/--bridge-res):
#   full           --planner learned --video-bridges lora --adapters on  --audio-bridges lora
#   rules_planner  --planner rules   --video-bridges lora --adapters on  --audio-bridges lora
#   no_adapters    --planner learned --video-bridges lora --adapters off --audio-bridges lora
#   no_lora        --planner learned --video-bridges base --adapters off --audio-bridges base
#   dsp_audio      --planner learned --video-bridges lora --adapters on  --audio-bridges dsp
# Missing checkpoints fall back inside omnimix (warnings in each log.txt / plan_debug.json fallback_matrix).
#
# Usage: bash scripts/render_demo.sh [--minutes 2.5] [--res 704] [--gpus 0,1,2,3,4,5,6,7] [--seed 0]
#            [--variants full,rules_planner,no_adapters,no_lora,dsp_audio] [--out renders/final]
#            [--clips data/demo/clips] [--masters data/demo/masters] [--max-gpu-gib 0] [--variant-timeout-min 120]
#            [--force]   (re-render variants whose output already passed the check)
set -uo pipefail
PROJ=/cluster/vol1/radutv/omni_records
cd "$PROJ" || exit 1
source env/activate.sh >/dev/null 2>&1

MINUTES=2.5; RES=704; GPUS=0,1,2,3,4,5,6,7; SEED=0; OUT=renders/final; FORCE=0; CAP=0; VT=120
CLIPS=data/demo/clips; MASTERS=data/demo/masters
VARIANTS=full,rules_planner,no_adapters,no_lora,dsp_audio
while [[ $# -gt 0 ]]; do
  case "$1" in
    --minutes) MINUTES=$2; shift 2;;
    --res) RES=$2; shift 2;;
    --gpus) GPUS=$2; shift 2;;
    --seed) SEED=$2; shift 2;;
    --variants) VARIANTS=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --clips) CLIPS=$2; shift 2;;
    --masters) MASTERS=$2; shift 2;;
    --max-gpu-gib) CAP=$2; shift 2;;
    --variant-timeout-min) VT=$2; shift 2;;
    --force) FORCE=1; shift;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done

declare -A FLAGS=(
  [full]="--planner learned --video-bridges lora --adapters on --audio-bridges lora"
  [rules_planner]="--planner rules --video-bridges lora --adapters on --audio-bridges lora"
  [no_adapters]="--planner learned --video-bridges lora --adapters off --audio-bridges lora"
  [no_lora]="--planner learned --video-bridges base --adapters off --audio-bridges base"
  [dsp_audio]="--planner learned --video-bridges lora --adapters on --audio-bridges dsp"
)
mkdir -p "$OUT"
LOG="$OUT/render_demo.log"
echo "$(date '+%F %T') render_demo: minutes=$MINUTES res=$RES gpus=$GPUS seed=$SEED variants=$VARIANTS" | tee -a "$LOG"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> "$LOG" 2>&1

IFS=',' read -ra VLIST <<< "$VARIANTS"
for v in "${VLIST[@]}"; do
  if [[ -z "${FLAGS[$v]+x}" ]]; then echo "unknown variant $v" | tee -a "$LOG"; continue; fi
  d="$OUT/$v"
  if [[ $FORCE -eq 0 && -f "$d/plan_debug.json" ]] && \
     python -c "import json,sys; sys.exit(0 if json.load(open('$d/plan_debug.json'))['output_check']['ok'] else 1)" 2>/dev/null; then
    echo "$(date '+%F %T') $v: already rendered (output check ok), skipped" | tee -a "$LOG"; continue
  fi
  mkdir -p "$d"
  t0=$(date +%s)
  echo "$(date '+%F %T') $v: start (${FLAGS[$v]})" | tee -a "$LOG"
  timeout --kill-after=60 $((VT * 60)) omnimix render --clips "$CLIPS" --masters "$MASTERS" --minutes "$MINUTES" \
      --out "$d" ${FLAGS[$v]} --bridge-res "$RES" --gpus "$GPUS" --seed "$SEED" --max-gpu-gib "$CAP" \
      > "$d/stdout.txt" 2>&1
  rc=$?
  echo "$(date '+%F %T') $v: rc=$rc wall=$(( $(date +%s) - t0 )) s" | tee -a "$LOG"
done

python - "$OUT" "$VARIANTS" <<'EOF' | tee -a "$LOG"
import json, sys
from pathlib import Path
out, variants = Path(sys.argv[1]), sys.argv[2].split(",")
summ = {}
for v in variants:
    p = out / v / "plan_debug.json"
    if not p.exists():
        summ[v] = {"ok": False, "error": "no plan_debug.json (see stdout.txt)"}
        continue
    d = json.loads(p.read_text())
    t = json.loads((out / v / "timing.json").read_text()) if (out / v / "timing.json").exists() else {}
    fm = d["fallback_matrix"]
    summ[v] = {"ok": d["output_check"]["ok"], "duration_s": d["planned_duration_s"], "timing": t,
               "bridges": d["bridge_count"], "used": {k: fm[k]["used"] for k in
                                                       ("planner", "video_bridges", "adapters", "audio_bridges")},
               "n_warnings": len(d["warnings"])}
(out / "summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ))
sys.exit(0 if all(s.get("ok") for s in summ.values()) else 1)
EOF
