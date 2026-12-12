#!/bin/bash
# levelset_field_audit.py run (exact level-set field vs ground truth), one GPU (winding numbers) + CPUs (kNN, decode).
#   SNAP=$(bash scripts/joint/snapshot_code.sh lsaudit) \
#   SNAP=$SNAP ARGS="--items superwing:507 --field-k 2 --nearest-side --out $SCRATCH/ariadne/levelset_audit/<run>" \
#       sbatch --export=ALL scripts/joint/levelset_field_audit.sbatch
#SBATCH --job-name=lsaudit
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=06:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_audit/logs/lsaudit_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/levelset_field_audit.py ${MODE:-run} $ARGS
echo "[job] done"
