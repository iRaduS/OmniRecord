#!/usr/bin/env bash
# OmniRecord-facing OmniMix-1 service (python -m omnimix.service) in a tmux session.
#   scripts/omnimix_service.sh start | stop | restart | status | logs [lines]
# Secrets: service/service.env with OMNIMIX_API_KEY and OMNIMIX_WEBHOOK_SECRET (same values as OmniRecord's .env).
set -euo pipefail
PROJ="${PROJ:-/cluster/vol1/radutv/omni_records}"
SESSION=omnimix-service
ENV_FILE="$PROJ/service/service.env"
cd "$PROJ"
mkdir -p service
port() { grep -E '^OMNIMIX_PORT=' "$ENV_FILE" 2>/dev/null | cut -d= -f2 || true; }
case "${1:-status}" in
  start)
    [[ -f "$ENV_FILE" ]] || { echo "missing $ENV_FILE" >&2; exit 1; }
    if tmux has-session -t "$SESSION" 2>/dev/null; then echo "already running"; exit 0; fi
    tmux new-session -d -s "$SESSION" \
      "source env/activate.sh && set -a && source '$ENV_FILE' && set +a && exec python -m omnimix.service >> service/service.log 2>&1"
    echo "started (tmux session $SESSION, log service/service.log)" ;;
  stop)
    tmux send-keys -t "$SESSION" C-c 2>/dev/null || true
    for _ in $(seq 1 30); do tmux has-session -t "$SESSION" 2>/dev/null || break; sleep 1; done
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    echo stopped ;;
  restart) "$0" stop && "$0" start ;;
  status)
    tmux has-session -t "$SESSION" 2>/dev/null && echo "tmux session $SESSION: up" || echo "tmux session $SESSION: down"
    python3 -c "import sys, urllib.request; print(urllib.request.urlopen(f'http://127.0.0.1:{sys.argv[1]}/health', timeout=5).read().decode())" "$(port || echo 8090)" || true ;;
  logs) tail -n "${2:-100}" service/service.log ;;
  *) echo "usage: $0 start|stop|restart|status|logs [lines]" >&2; exit 2 ;;
esac
