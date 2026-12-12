#!/bin/bash
# Template for joint-tokenizer preprocessing (one dataset): MODE=convert as a throttled array, MODE=finalize as a
# single dependent job. Resources come from the sbatch command line, normally via scripts/joint/submit_dataset.sh,
# which reads the registry's jobs: block. By hand:
#   sbatch --array=0-5%4 --cpus-per-task=4 --mem-per-cpu=8G --time=06:00:00 --tmp=150G --gpus=rtx_2080_ti:1 \
#          --export=ALL,DATASET=cone2d,N_TASKS=6,MODE=convert scripts/joint/preprocess_array.sbatch
# The token GPU (rtx_2080_ti) is deliberate: on 29 Sep 2026 a 4-CPU job was estimated to start ~10 h later on the
# CPU partition and immediately with a 2080 Ti (memory note cluster notes). QUEUE=cpu drops it.
# If the registry sets jobs.copy_source, `run convert` copies the source FILE to $TMPDIR once (Cone: 101 GB of
# 8 KB chunks, ~2 min at 1 GB/s instead of hours of small Lustre reads); converters of multi-file sources call
# ConverterBase.stage_file() per file.
#SBATCH --job-name=jprep
#SBATCH --output=/path/to/scratch/ariadne/joint_cache/_logs/%x_%A_%a.out
#SBATCH --open-mode=append
set -euo pipefail
: "${DATASET:?set DATASET}" "${MODE:=convert}"
source ./setup_env.sh >/dev/null
export PYTHONPATH=.:${PYTHONPATH:-}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
ROOT_ARG=${JOINT_ROOT:+--root $JOINT_ROOT}
echo "[$(date)] host $(hostname) job ${SLURM_JOB_ID:-} array ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} MODE=$MODE"
echo "TMPDIR=${TMPDIR:-unset} $(df -h "${TMPDIR:-/tmp}" | tail -1)"
case "$MODE" in
  convert)
    : "${N_TASKS:?set N_TASKS}"
    python -u -m ariadne.joint.run convert --dataset "$DATASET" --task "${SLURM_ARRAY_TASK_ID:-0}" \
      --n-tasks "$N_TASKS" $ROOT_ARG ${EXTRA_ARGS:-}
    ;;
  finalize)
    python -u -m ariadne.joint.run finalize --dataset "$DATASET" $ROOT_ARG ${EXTRA_ARGS:-}
    python -u -m ariadne.joint.run status --datasets "$DATASET" $ROOT_ARG
    ;;
  *) echo "unknown MODE $MODE"; exit 2;;
esac
echo "[$(date)] done"
