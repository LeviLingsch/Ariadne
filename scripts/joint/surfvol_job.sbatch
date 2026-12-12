#!/bin/bash
# Jobs of the public surface / volume datasets (16 Oct 2026, ariadne/joint/registry_new_surfvol.yaml) run from a CODE
# SNAPSHOT (scripts/joint/snapshot_code.sh): the commands of preprocess_array.sbatch (MODE convert | finalize) and
# pou_array.sbatch (MODE pou_build | pou_finalize), plus MODE test | inspect. Submitted by scripts/joint/submit_surfvol.sh.
# Required env (sbatch --export=ALL; never put commas in --export values): SNAP, JOINT_REGISTRY, MODE, DATASET (not for
# test); convert / pou_build also N_TASKS. Optional: JOINT_ROOT, OVERLAP (0.5), EXTRA_ARGS.
#SBATCH --job-name=jsv
#SBATCH --output=/path/to/scratch/ariadne/joint_cache/_logs/%x_%A_%a.out
#SBATCH --open-mode=append
#SBATCH --exclude=node-0
set -euo pipefail
: "${SNAP:?set SNAP}" "${JOINT_REGISTRY:?set JOINT_REGISTRY}" "${MODE:?set MODE}"
source "$SNAP/setup_env.sh" >/dev/null
export PYTHONPATH=$SNAP:${PYTHONPATH:-}
export JOINT_REGISTRY
ROOT_ARG=${JOINT_ROOT:+--root $JOINT_ROOT}
cd "$SNAP"
echo "[$(date)] host $(hostname) job ${SLURM_JOB_ID:-} array ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} MODE=$MODE" \
     "DATASET=${DATASET:-} SNAP=$SNAP JOINT_REGISTRY=$JOINT_REGISTRY ($(md5sum < "$JOINT_REGISTRY" | cut -c1-12))"
echo "TMPDIR=${TMPDIR:-unset} $(df -h "${TMPDIR:-/tmp}" | tail -1)"
case "$MODE" in
  convert)
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
    python -u -m ariadne.joint.run convert --dataset "$DATASET" --task "${SLURM_ARRAY_TASK_ID:-0}" \
      --n-tasks "$N_TASKS" $ROOT_ARG ${EXTRA_ARGS:-}
    ;;
  finalize)
    python -u -m ariadne.joint.run finalize --dataset "$DATASET" $ROOT_ARG ${EXTRA_ARGS:-}
    python -u -m ariadne.joint.run status --datasets "$DATASET" $ROOT_ARG
    ;;
  pou_build)
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python -u scripts/joint/build_pou_cache.py build --dataset "$DATASET" --task "${SLURM_ARRAY_TASK_ID:-0}" \
      --n-tasks "$N_TASKS" --procs "${SLURM_CPUS_PER_TASK:-4}" --overlap "${OVERLAP:-0.5}" $ROOT_ARG ${EXTRA_ARGS:-}
    ;;
  pou_finalize)
    python -u scripts/joint/build_pou_cache.py finalize --dataset "$DATASET" --overlap "${OVERLAP:-0.5}" $ROOT_ARG
    python -u scripts/joint/build_pou_cache.py status --datasets "$DATASET" --overlap "${OVERLAP:-0.5}" $ROOT_ARG
    ;;
  test)
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
    python -u scripts/joint/test_h5_schema_surfvol.py --old "${OLD_H5_SCHEMA:?set OLD_H5_SCHEMA}" \
      --parts "$(echo "${PARTS:-A:B:C:D}" | tr : ,)" --out "${OUT:?set OUT}" ${EXTRA_ARGS:-}
    ;;
  inspect)
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
    python -u -m ariadne.joint.converters.h5_schema inspect --dataset "$DATASET" --n "${N_ITEMS:-20}" \
      --nmax "$(echo "${NMAX:?set NMAX (colon list)}" | tr : ,)" --out "${OUT:?set OUT}"
    ;;
  *) echo "unknown MODE $MODE"; exit 2;;
esac
echo "[$(date)] done"
