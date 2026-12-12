#!/bin/bash
# Kept for old call sites only: scripts/joint/stage_to_local.sh now stages the PoU-pair sidecars itself (default;
# --no-pou skips them, --pou-strict fails on a missing / stale one). This alias maps --overlap to --pou-overlap and
# passes every other option through unchanged. Same stdout contract (local root on the last line).
set -euo pipefail
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --overlap) ARGS+=(--pou-overlap "$2"); shift 2;;
    *) ARGS+=("$1"); shift;;
  esac
done
exec bash ./scripts/joint/stage_to_local.sh "${ARGS[@]}"
