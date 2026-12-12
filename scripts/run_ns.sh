#!/usr/bin/env bash
# One queue reservation per run. Use from tmux on the team server.
set -euo pipefail
umask 077
if [[ $# -lt 2 || $# -gt 3 || ( $# -eq 3 && $3 != --resume ) ]]; then
    echo "Usage: bash scripts/run_ns.sh RUN_DIR FINEWEB_DIR [--resume]" >&2
    exit 2
fi
run_dir=$(cd "$1" && pwd)
data=$(cd "$2" && pwd)
cd "$(dirname "$0")/.."
[[ -f "$run_dir/config.json" && ! -e "$run_dir/result.json" ]] || {
    echo "Missing config or already completed: $run_dir" >&2
    exit 1
}
export WANDB_MODE=offline
export PATH="$PATH:/usr/lib/wsl/lib"
gpu-run python -u scripts/train_ns.py "$run_dir" "$data" "${@:3}" 2>&1 | tee -a "$run_dir/stdout.log"
