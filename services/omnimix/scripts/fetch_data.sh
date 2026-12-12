#!/usr/bin/env bash
# T02 data launcher: demo-test Pexels picks -> V1/E edits -> A1 music -> R DJ mixes.
# Resumable (rerun skips verified files, HTTP/yt-dlp resume partial files), every file verified with
# ffprobe, per-set status CSV data/manifests/<set>_status.csv, logs in logs/fetch_<set>.log.
# Bandwidth rule: sets run one after another; each fetcher caps its total rate at 4 MB/s
# (FETCH_TOTAL_RATE, B/s) while logs/downloads.log lacks "ALL DONE", then runs uncapped.
# usage: scripts/fetch_data.sh [--test N] [--sets "demo v1e a1 r"] [--passes K]
set -uo pipefail
PROJ="${PROJ:-/cluster/vol1/radutv/omni_records}"
cd "$PROJ" || exit 2
export PROJ HF_HUB_DISABLE_XET=1 XDG_CACHE_HOME="$PROJ/cache/xdg" TMPDIR="$PROJ/tmp" \
       HF_HOME="$PROJ/cache/hf" DENO_DIR="$PROJ/cache/deno" PYTHONUNBUFFERED=1
TEST=0; SETS="demo v1e a1 r"; PASSES=2
TOTAL_RATE="${FETCH_TOTAL_RATE:-4000000}"
while [ $# -gt 0 ]; do
  case "$1" in
    --test) TEST="$2"; shift 2 ;;
    --sets) SETS="$2"; shift 2 ;;
    --passes) PASSES="$2"; shift 2 ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
done
mkdir -p logs tmp data/raw/demo data/raw/v1 data/raw/a1 data/raw/r data/manifests
# E (real edits for cut-grammar mining) is the same download as V1: data/raw/e -> v1
[ -e data/raw/e ] || ln -s v1 data/raw/e
LOG="logs/fetch_data$([ "$TEST" -gt 0 ] && echo _test).log"
note () { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

# one launcher at a time (flock on a project-local lock file; released when this shell exits)
exec 9>"tmp/fetch_data.lock"
if ! flock -n 9; then note "another fetch_data.sh holds tmp/fetch_data.lock: exit"; exit 3; fi

PY="$PROJ/.venv-data/bin/python"
if [ ! -x "$PROJ/.venv-data/bin/yt-dlp" ]; then
  note "bootstrapping .venv-data"
  UV=/home/radutv/.local/bin/uv
  export UV_CACHE_DIR="$PROJ/cache/uv-data"
  [ -x "$PY" ] || "$UV" venv -p python3.13 .venv-data -q
  timeout 1800 "$UV" pip install -p "$PY" -q "yt-dlp[default]" requests deno || { note "venv bootstrap failed"; exit 4; }
fi
# yt-dlp needs a JS runtime (deno) to solve YouTube's n-challenge; without it YouTube throttles to ~0.2 MB/s
[ -x "$PROJ/.venv-data/bin/deno" ] || timeout 900 env UV_CACHE_DIR="$PROJ/cache/uv-data" /home/radutv/.local/bin/uv pip install -p "$PY" -q deno >>"$LOG" 2>&1 || note "deno install failed: YouTube downloads will be slow"
# keep yt-dlp current (YouTube breaks old versions); failure is not fatal
[ "$TEST" -gt 0 ] || timeout 300 env UV_CACHE_DIR="$PROJ/cache/uv-data" /home/radutv/.local/bin/uv pip install -p "$PY" -q -U "yt-dlp[default]" >>"$LOG" 2>&1 || note "yt-dlp update skipped"

note "start sets='$SETS' test=$TEST passes=$PASSES total_rate=${TOTAL_RATE} B/s until ALL DONE (now: $(grep -c 'ALL DONE' logs/downloads.log 2>/dev/null || echo 0))"
for s in $SETS; do
  for p in $(seq 1 "$PASSES"); do
    note "set $s pass $p"
    if [ "$TEST" -gt 0 ]; then
      "$PY" scripts/data/fetch_set.py --set "$s" --test "$TEST" --total-rate "$TOTAL_RATE" >>"$LOG" 2>&1
    else
      "$PY" scripts/data/fetch_set.py --set "$s" --total-rate "$TOTAL_RATE" >>"$LOG" 2>&1
    fi
    rc=$?
    note "set $s pass $p rc=$rc $(tail -n 1 "data/manifests/${s}$([ "$TEST" -gt 0 ] && echo _test)_summary.json" 2>/dev/null)"
    sj="data/manifests/${s}$([ "$TEST" -gt 0 ] && echo _test)_summary.json"
    # stop retrying when nothing is left that a retry could fix
    if [ -f "$sj" ] && "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1]))["by_status"]; sys.exit(0 if d["failed"]+d["blocked"]+d["verify_failed"]==0 else 1)' "$sj"; then break; fi
  done
done
note "all sets finished; summary:"
"$PY" scripts/data/check_manifests.py --status $([ "$TEST" -gt 0 ] && echo --test) 2>&1 | tee -a "$LOG"
for s in demo v1 a1 r; do
  d="data/raw/$s$([ "$TEST" -gt 0 ] && echo /_test)"
  [ -d "$d" ] && note "$d: $(find "$d" -maxdepth 1 -type f ! -name '.*' ! -name '*.part' | wc -l) files, $(du -sh "$d" 2>/dev/null | cut -f1)"
done
note "done"
