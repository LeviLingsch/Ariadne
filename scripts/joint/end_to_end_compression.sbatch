#!/bin/bash
# Jobs of the end-to-end compression study (geometry + fields of CFD surface items; end_to_end_compression.py compute,
# and the leaf-32 geometry decodes via token_search.py eval --keep-dir --keep-tokens), from a code snapshot; the
# datasets' test splits staged to node-local disk once (stage_to_local.sh --no-pou) and JOINT_ROOT pointed at them.
# ONCE (optional): a race guard directory, so the same job can be submitted on several GPU types and only the first
# copy to start runs.
#   SNAP=$(bash scripts/joint/snapshot_code.sh end_to_end_compression) DATASETS=superwing ONCE=<dir> \
#   PYARGS="scripts/joint/end_to_end_compression.py compute --runs superwing:=0;67 ..." \
#   sbatch --gpus=rtx_4090:1 --time=4:00:00 --job-name=e2e_sw --export=ALL scripts/joint/end_to_end_compression.sbatch
#SBATCH --job-name=e2e
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=10G
#SBATCH --tmp=20G
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/end_to_end_compression/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${PYARGS:?PYARGS required}"
if [ -n "${ONCE:-}" ]; then mkdir "$ONCE" 2>/dev/null || { echo "[job] another copy started; exiting"; exit 0; }; fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)); snapshot $SNAP"
T0=$(date +%s)
if [ -n "${DATASETS:-}" ]; then
  if L=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits test --no-pou \
         --budget-gb 18); then
    export JOINT_ROOT=$L
    echo "[job] staged $DATASETS test to $L in $(( $(date +%s) - T0 )) s"
  else
    echo "[job] staging failed; reading from Lustre"
  fi
fi
cd "$SNAP"
# shellcheck disable=SC2086
python $PYARGS
rc=$?
echo "[job] exit $rc after $(( $(date +%s) - T0 )) s"
exit $rc
