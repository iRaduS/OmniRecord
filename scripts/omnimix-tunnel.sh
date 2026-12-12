#!/usr/bin/env bash
# SSH tunnel to OmniMix-1 on the GPU cluster (docs/INFRA.md §4). Ports come from .env:
#   here    127.0.0.1:<OMNIMIX_URL port>             -> the OmniMix service on the cluster
#   cluster 127.0.0.1:<OMNIMIX_S3_ENDPOINT port>     -> S3_ENDPOINT (RustFS on the tailnet)
#   cluster 127.0.0.1:<OMNIMIX_CALLBACK_URL port>    -> this API
# Usage: yarn omnimix:tunnel [ssh-host]   (default dgx11, from ~/.ssh/config). Reconnects after a drop.
set -euo pipefail
cd "$(dirname "$0")/.."
env_get() { grep -E "^$1=" .env | tail -1 | cut -d= -f2-; }
hostport() { local u="${1#*://}"; echo "${u%%/*}"; }
port() { local h; h="$(hostport "$1")"; echo "${h##*:}"; }

host="${1:-${OMNIMIX_SSH_HOST:-dgx11}}"
omnimix="$(port "$(env_get OMNIMIX_URL)")"
s3_local="$(port "$(env_get OMNIMIX_S3_ENDPOINT)")"
hook_local="$(port "$(env_get OMNIMIX_CALLBACK_URL)")"
s3="$(hostport "$(env_get S3_ENDPOINT)")"
api="$(env_get API_PORT)"

echo "OmniMix :${omnimix} <- ${host}; on ${host}: :${s3_local} -> ${s3}, :${hook_local} -> api :${api:-3000}"
while true; do
  ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ConnectTimeout=15 \
    -L "127.0.0.1:${omnimix}:127.0.0.1:8090" \
    -R "127.0.0.1:${s3_local}:${s3}" \
    -R "127.0.0.1:${hook_local}:127.0.0.1:${api:-3000}" \
    "$host" || true
  echo "$(date +%T) tunnel down, reconnecting in 5 s" >&2
  sleep 5
done
