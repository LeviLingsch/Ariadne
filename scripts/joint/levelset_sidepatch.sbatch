#!/bin/bash
# levelset_sidepatch.py run (side-aware patches vs plain cubes at equal tokens, zero-shot), one GPU.
#   SNAP=$(bash scripts/joint/snapshot_code.sh lsside) \
#   SNAP=$SNAP ARGS="--items superwing:507 --model mix=<ckpt> --same --out $SCRATCH/ariadne/levelset_sidepatch/<run>" \
#       sbatch --export=ALL scripts/joint/levelset_sidepatch.sbatch
#SBATCH --job-name=lsside
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=12:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_sidepatch/logs/lsside_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/levelset_sidepatch.py run $ARGS
echo "[job] done"
