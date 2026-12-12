#!/bin/bash
# levelset_patch_examples.py decode (worst leaves of a level-set model, slices through them), one GPU.
#   SNAP=$(bash scripts/joint/snapshot_code.sh lspatch) \
#   SNAP=$SNAP ARGS="--items superwing:507 --model mix=<ckpt> --out $SCRATCH/ariadne/levelset_patches" \
#       sbatch --export=ALL scripts/joint/levelset_patch_examples.sbatch
#SBATCH --job-name=lspatch
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=06:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_patches/logs/lspatch_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/levelset_patch_examples.py decode $ARGS
echo "[job] done"
