#!/bin/bash
# SIREN signed-distance baseline (inr_sdf_baseline.py) from a code snapshot; the datasets' test splits staged to
# node-local disk once (stage_to_local.sh --no-pou, as geometry_rd_public.sbatch / learned_pcc_baseline.sbatch) and
# JOINT_ROOT pointed at them. ONCE (optional): a race-guard directory, so the same job can be submitted on several GPU
# types and only the first copy to start runs.
#   SNAP=$(bash scripts/joint/snapshot_code.sh inr_sdf) DATASETS=abc ONCE=<dir> \
#   PYARGS="scripts/joint/inr_sdf_baseline.py fit --runs abc:24 --out ..." \
#   sbatch --gpus=rtx_4090:1 --time=4:00:00 --job-name=isdf_abc --export=ALL scripts/joint/inr_sdf_baseline.sbatch
#SBATCH --job-name=isdf
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=40G
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/inr_sdf/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${PYARGS:?PYARGS required}"
if [ -n "${ONCE:-}" ]; then mkdir "$ONCE" 2>/dev/null || { echo "[job] another copy started; exiting"; exit 0; }; fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)); snapshot $SNAP"
T0=$(date +%s)
if [ -n "${DATASETS:-}" ]; then
  if L=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits test --no-pou \
         --budget-gb 36); then
    export JOINT_ROOT=$L
    echo "[job] staged $DATASETS test to $L in $(( $(date +%s) - T0 )) s"
  else
    echo "[job] staging failed; reading from Lustre"
  fi
fi
cd "$SNAP"
# shellcheck disable=SC2086
python -u $PYARGS
rc=$?
echo "[job] exit $rc after $(( $(date +%s) - T0 )) s"
exit $rc
