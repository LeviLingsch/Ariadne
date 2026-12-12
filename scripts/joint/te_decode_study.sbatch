#!/bin/bash
# te_decode_study.py run (SuperWing trailing-edge decode variants), one GPU + CPUs.
#   SNAP=$(bash scripts/joint/snapshot_code.sh tedecode) SNAP=$SNAP ARGS="--items 507 --n-extra 0" \
#       sbatch --export=ALL scripts/joint/te_decode_study.sbatch
#SBATCH --job-name=tedecode
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6G
#SBATCH --time=06:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_mesh/logs/tedecode_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/te_decode_study.py run $ARGS
echo "[job] done"
