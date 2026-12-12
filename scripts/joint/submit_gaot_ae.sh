#!/bin/bash
# Submit GAOT-AE runs (scripts/joint/train_gaot_ae.sbatch), one per dataset, each raced on several GPU types with a
# run-once guard (the first copy to start runs, later copies exit at once; cancel the pending losers afterwards).
#   SNAP=$(bash scripts/joint/gaot_ae_snapshot.sh GAOT_AE_v1)
#   SNAP=$SNAP TAG=A ARM=vq DATASETS=superwing,gaot_naca2412 ARGS="--steps 40000" bash scripts/joint/submit_gaot_ae.sh
# Outputs: $AE/GAOT_AE/$TAG/<dataset>/ (checkpoints, metrics.jsonl), test JSON renders/gaot_ae/$TAG/<dataset>.json,
# job ids appended to $SCRATCH/ariadne/gaot_ae/JOBS.txt. GPUS (default "rtx_4090 rtx_3090"), TIME (default 24:00:00).
set -euo pipefail
: "${SNAP:?}"; : "${TAG:?}"; : "${ARM:?}"; : "${DATASETS:?}"
AE=${AE:-/path/to/home/ariadne/AE}
LIVE=.
R=${SCRATCH:-/path/to/scratch/$USER}/ariadne/gaot_ae
mkdir -p "$R/logs" "$R/once" "$LIVE/renders/gaot_ae/$TAG"
for D in ${DATASETS//,/ }; do
  export DATASET=$D ARM OUT=$AE/GAOT_AE/$TAG/$D EVAL_OUT=$LIVE/renders/gaot_ae/$TAG ARGS="${ARGS:-}"
  export ONCE=$R/once/${TAG}_${D}
  ids=()
  for g in ${GPUS:-rtx_4090 rtx_3090}; do
    id=$(sbatch --parsable --nice=${NICE:-200} --gpus=$g:1 --time=${TIME:-24:00:00} --job-name=gaot_${TAG}_$D --export=ALL \
         --output=$R/logs/${TAG}_${D}_%j.out "$SNAP/scripts/joint/train_gaot_ae.sbatch")
    ids+=("$g:$id")
  done
  echo "$(date '+%F %T') $TAG $D arm $ARM snap $(basename "$SNAP") args [${ARGS:-}] jobs ${ids[*]}" | tee -a "$R/JOBS.txt"
done
