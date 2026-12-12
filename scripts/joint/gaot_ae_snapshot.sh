#!/bin/bash
# Code snapshot for the GAOT-AE jobs: scripts/joint/snapshot_code.sh plus the GAOT checkout's src/ ($SNAP/GAOT, read via
# GAOT_SRC) and the frozen inputs $SNAP/gaot_ae_inputs/{budget,codecs}.json (from renders/gaot_ae/ unless BUDGET /
# CODECS are given). Prints the snapshot path.
#   SNAP=$(bash scripts/joint/gaot_ae_snapshot.sh GAOT_AE_v1)
set -euo pipefail
NAME=${1:?usage: gaot_ae_snapshot.sh <name>}
SRC=${ARIADNE_SRC:-.}
GAOT=${GAOT_REPO:-/path/to/home/GAOT}
SNAP=$(bash "$SRC/scripts/joint/snapshot_code.sh" "$NAME")
mkdir -p "$SNAP/GAOT" "$SNAP/gaot_ae_inputs"
rsync -a --delete --exclude '__pycache__' "$GAOT/src" "$SNAP/GAOT/"
git -C "$GAOT" rev-parse HEAD > "$SNAP/GAOT/COMMIT" 2>/dev/null || true
for f in budget codecs; do
  v=$(eval echo "\${${f^^}:-$SRC/renders/gaot_ae/$f.json}")
  [ -e "$v" ] && cp -p "$v" "$SNAP/gaot_ae_inputs/$f.json"
done
echo "$SNAP"
