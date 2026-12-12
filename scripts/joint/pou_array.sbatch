#!/bin/bash
# Template for the PoU-pair sidecars of ONE joint dataset (ariadne/joint/pou_cache.py): MODE=build as a throttled
# array (one task = a deterministic, point-balanced share of the dataset's geometry files), MODE=finalize as a single
# dependent job (checks every sidecar, writes <dataset>/_POU_COMPLETE.json). Submit with scripts/joint/submit_pou.sh.
# CPU work (cKDTree L-inf ball queries); a token GPU is requested by default only because the CPU partition starts
# ~10 h later (cluster notes); submit_pou.sh --queue cpu drops it.
#SBATCH --job-name=jpou
#SBATCH --output=/path/to/scratch/ariadne/joint_cache/_logs/%x_%A_%a.out
#SBATCH --open-mode=append
set -euo pipefail
: "${DATASET:?set DATASET}" "${MODE:=build}"
source ./setup_env.sh >/dev/null
export PYTHONPATH=.:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ROOT_ARG=${JOINT_ROOT:+--root $JOINT_ROOT}
PY=./scripts/joint/build_pou_cache.py
echo "[$(date)] host $(hostname) job ${SLURM_JOB_ID:-} array ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} MODE=$MODE DATASET=$DATASET"
case "$MODE" in
  build)
    : "${N_TASKS:?set N_TASKS}"
    python -u "$PY" build --dataset "$DATASET" --task "${SLURM_ARRAY_TASK_ID:-0}" --n-tasks "$N_TASKS" \
      --procs "${SLURM_CPUS_PER_TASK:-4}" --overlap "${OVERLAP:-0.5}" $ROOT_ARG ${EXTRA_ARGS:-}
    ;;
  finalize)
    python -u "$PY" finalize --dataset "$DATASET" --overlap "${OVERLAP:-0.5}" $ROOT_ARG ${EXTRA_ARGS:-}
    python -u "$PY" status --datasets "$DATASET" --overlap "${OVERLAP:-0.5}" $ROOT_ARG
    ;;
  *) echo "unknown MODE $MODE"; exit 2;;
esac
echo "[$(date)] done"
