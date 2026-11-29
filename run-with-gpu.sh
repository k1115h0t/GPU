#!/usr/bin/env bash
# Run an experiment without manually stopping the GPU keep-alive process.
# Usage: ./run-with-gpu.sh python train.py --config configs/foo.yaml

set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PAUSE_FILE="$SCRIPT_DIR/.gpu_experiment_running"
KK_PID_FILE="$SCRIPT_DIR/.kk_running.pid"
KK_BINARY="$SCRIPT_DIR/kk"

if [ "$#" -eq 0 ]; then
    echo "Usage: $(basename "$0") <experiment command> [arguments...]" >&2
    exit 64
fi

cleanup() {
    rm -f "$PAUSE_FILE"
}

is_keeper_pid() {
    local candidate_pid="$1"
    [ -r "/proc/$candidate_pid/exe" ] || return 1
    [ "$(readlink -f "/proc/$candidate_pid/exe" 2>/dev/null)" = "$(readlink -f "$KK_BINARY" 2>/dev/null)" ]
}

keeper_is_alive() {
    local candidate_pid="$1"
    kill -0 "$candidate_pid" 2>/dev/null || return 1
    # A child that has exited but is waiting to be reaped still answers to
    # kill -0.  It already released CUDA resources, so do not wait or kill it.
    ! ps -o stat= -p "$candidate_pid" 2>/dev/null | grep -q '^[[:space:]]*Z'
}

stop_keeper() {
    [ -r "$KK_PID_FILE" ] || return 0

    local kk_pid
    kk_pid=$(head -n 1 "$KK_PID_FILE" 2>/dev/null || true)
    if [[ "$kk_pid" =~ ^[0-9]+$ ]] && kill -0 "$kk_pid" 2>/dev/null && is_keeper_pid "$kk_pid"; then
        echo "Stopping GPU keep-alive process (PID=$kk_pid)..."
        kill -TERM "$kk_pid" 2>/dev/null || true

        local attempt
        for attempt in {1..25}; do
            keeper_is_alive "$kk_pid" || break
            sleep 0.2
        done
        if keeper_is_alive "$kk_pid"; then
            echo "Keep-alive did not exit in 5 seconds; forcing it to stop." >&2
            kill -KILL "$kk_pid" 2>/dev/null || true
        fi
        rm -f "$KK_PID_FILE"
    elif [ -n "$kk_pid" ]; then
        # A PID can be stale or reused.  Never signal an unverified process.
        echo "Ignoring stale keep-alive PID record: $kk_pid" >&2
        rm -f "$KK_PID_FILE"
    fi
}

trap cleanup EXIT
trap 'exit 130' INT TERM HUP

# This marker prevents a new kk launch in the gap before the experiment opens
# its CUDA context.
echo "$$" > "$PAUSE_FILE"
stop_keeper

echo "GPU keep-alive paused. Starting experiment: $*"
"$@"
experiment_status=$?
exit "$experiment_status"
