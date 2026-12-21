#!/usr/bin/env bash
# Launch from tmux in your personal checkout. Each training process takes its own GPU lock.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${FINEWEB:?Set FINEWEB to the directory of verified FineWeb shards}"
FINEWEB="$(cd "$FINEWEB" && pwd)"
export FINEWEB
export MLFLOW_TRACKING_URI=http://127.0.0.1:5050
export PATH="$PATH:/usr/lib/wsl/lib"
command -v gpu-run
test -n "${TMUX:-}" || { echo "Start the series inside tmux" >&2; exit 2; }
python -u b1/ns.py run
out=b1/runs/summary
if [[ -e "$out" ]]; then
    out="$(mktemp -d b1/runs/recheck.XXXXXXXX)/summary"
fi
python b1/ns_report.py b1/runs "$out"
