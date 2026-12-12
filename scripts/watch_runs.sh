#!/usr/bin/env bash
# Live-tail the per-experiment training logs in one terminal.
#
#   bash scripts/watch_runs.sh           # follow all three
#   bash scripts/watch_runs.sh 2x        # follow just one
set -euo pipefail

LOG_ROOT="/path/to/home/ariadne/AE"

filter="${1:-all}"

if [[ "${filter}" == "all" ]]; then
    files=(
        "${LOG_ROOT}/FSQ_2x/logs/Exp-FSQ3D_2x.txt"
        "${LOG_ROOT}/FSQ_3x/logs/Exp-FSQ3D_3x.txt"
        "${LOG_ROOT}/FSQ_4x/logs/Exp-FSQ3D_4x.txt"
    )
else
    files=( "${LOG_ROOT}/FSQ_${filter}/logs/Exp-FSQ3D_${filter}.txt" )
fi

exec tail -n 5 -F "${files[@]}"
