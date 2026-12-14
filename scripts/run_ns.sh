#!/usr/bin/env bash
# Launch from tmux in your personal checkout. Each training process takes its own GPU lock.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${FINEWEB:?Set FINEWEB to the directory of verified FineWeb shards}"
export FINEWEB="$(cd "$FINEWEB" && pwd)"
export MLFLOW_TRACKING_URI=http://127.0.0.1:5050
export PATH="$PATH:/usr/lib/wsl/lib"
command -v gpu-run
test -n "${TMUX:-}" || { echo "Start the series inside tmux" >&2; exit 2; }
python -u b1/ns.py run
