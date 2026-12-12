#!/bin/bash
# Copy the code a job runs into $SCRATCH/ariadne/code_snapshots/<name>/ (ariadne/, scripts/, setup_env.sh) and print
# the snapshot path. Every joint training / eval job runs from its snapshot (PYTHONPATH=$SNAP, ARIADNE=$SNAP for the
# staging), so later edits of the live repo never change a running or queued job.
#   SNAP=$(bash scripts/joint/snapshot_code.sh Joint_check_v1)
set -euo pipefail
NAME=${1:?usage: snapshot_code.sh <name>}
SRC=${ARIADNE_SRC:-.}
DST=${SCRATCH:-/path/to/scratch/$USER}/ariadne/code_snapshots/$NAME
mkdir -p "$DST"
rsync -a --delete --exclude '__pycache__' --exclude '*.pyc' --exclude '*.out' --exclude '*.err' \
  "$SRC/ariadne" "$SRC/scripts" "$DST/"
cp -p "$SRC/setup_env.sh" "$DST/"
date +%Y-%m-%dT%H:%M:%S > "$DST/SNAPSHOT_TIME"
echo "$DST"
