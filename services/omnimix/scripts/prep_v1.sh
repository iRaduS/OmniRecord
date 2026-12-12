#!/usr/bin/env bash
# V1 bridge-data prep for L1 (task T03, steps 1-5), incremental and idempotent.
# Run from anywhere, no arguments:  bash scripts/prep_v1.sh
#  1-2. scripts/v1/shots_windows.py  shots (data/v1/shots/) + 33-frame 24 fps 480x832 windows (data/v1/clips/)
#  3.   scripts/v1/tag_siglip.py     SigLIP 2 tags/captions (data/v1/tags.csv) + embeddings (data/v1/siglip/)
#  2b.  scripts/v1/qa_clip_cuts.py    flags intra clips with a cut-like jump (left out of the metadata)
#  4.   scripts/v1/build_metadata.py windows.csv, metadata_{train,val}.json, val_pairs.json
#  5.   scripts/v1/text_emb.py       fp32 umT5 cache of every unique caption (data/v1/text_emb/cache.pt)
#       then build_metadata.py again so the metadata only lists clips whose caption is cached.
# Only new videos / windows / captions are processed on a rerun. Total budget OMX_PREP_BUDGET_S
# (default 2280 s = 38 min; the batch slot is 40 min): the shot/window stage gets what is left after
# a reserve for the GPU stages, and a cut stage leaves consistent files (per-video atomic writes).
# GPU: OMX_PREP_GPU (default 0; GPUs 0-5 are idle until train_l1.sh starts; GPU 6 belongs to T06).
set -uo pipefail
PROJ=/cluster/vol1/radutv/omni_records
cd "$PROJ" || exit 1
# shellcheck disable=SC1091
source "$PROJ/env/activate.sh"
GPU="${OMX_PREP_GPU:-0}"
BUDGET="${OMX_PREP_BUDGET_S:-2280}"
RESERVE=900
T0=$(date +%s)
LOG="$PROJ/logs/T03_prep_v1.log"
mkdir -p "$PROJ/logs" "$PROJ/data/v1"
step() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
left() { echo $(( BUDGET - ($(date +%s) - T0) )); }

step "prep_v1 start (gpu=$GPU budget=${BUDGET}s)"
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader >> "$LOG" 2>&1

T_SW=$(( $(left) - RESERVE )); (( T_SW < 60 )) && T_SW=60
step "1-2 shots + windows (timeout ${T_SW}s)"
timeout --kill-after=30 "$T_SW" python scripts/v1/shots_windows.py --workers 12 >> "$LOG" 2>&1
RC=$?
if [[ $RC -ne 0 ]]; then
  step "shots_windows rc=$RC; rebuilding windows_base.csv from per-video parts"
  python - <<'PY' 2>&1 | tee -a "$LOG"
import csv, glob, os
parts = sorted(glob.glob("data/v1/windows_parts/*.csv"))
rows, cols = [], None
for p in parts:
    with open(p, newline="") as fh:
        r = csv.DictReader(fh)
        cols = cols or r.fieldnames
        rows += list(r)
if cols:
    with open("data/v1/windows_base.csv.tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    os.replace("data/v1/windows_base.csv.tmp", "data/v1/windows_base.csv")
print(f"windows_base.csv: {len(rows)} rows from {len(parts)} videos")
PY
fi

step "2b QA: flag intra clips with a cut-like jump (excluded from metadata)"
timeout 300 python scripts/v1/qa_clip_cuts.py 12 >> "$LOG" 2>&1 || step "qa_clip_cuts rc=$? (previous flags kept)"

step "3 SigLIP 2 tags + embeddings"
CUDA_VISIBLE_DEVICES="$GPU" timeout --kill-after=30 $(( $(left) > 400 ? 400 : 240 )) python scripts/v1/tag_siglip.py >> "$LOG" 2>&1 \
  || step "tag_siglip rc=$? (untagged windows are left out of the metadata)"

step "4a metadata + val pairs"
timeout 240 python scripts/v1/build_metadata.py >> "$LOG" 2>&1 || step "build_metadata rc=$?"

step "5 umT5 fp32 cache"
CUDA_VISIBLE_DEVICES="$GPU" timeout --kill-after=30 420 python scripts/v1/text_emb.py \
  --extra-captions data/v1/extra_captions.txt >> "$LOG" 2>&1 || step "text_emb rc=$? (uncached captions are left out)"

step "4b metadata (final)"
timeout 240 python scripts/v1/build_metadata.py > "$PROJ/tmp/prep_v1_counts.json" 2>>"$LOG"
RC=$?
cat "$PROJ/tmp/prep_v1_counts.json" >> "$LOG"
python - <<'PY' | tee -a "$LOG"
import json
s = json.load(open("results/T03/metadata_summary.json"))
print("window counts (in metadata) by split x type:", s["metadata"])
print(f"train={s['metadata_train']} val={s['metadata_val']} videos={s['videos']} "
      f"unique_captions={s['unique_captions_all']} pairs={s['pairs']} gradual_kinds={s['transition_kinds']}")
PY
step "prep_v1 done rc=$RC in $(( $(date +%s) - T0 ))s"
exit $RC
