#!/bin/bash
# sidepatch_render.py decode (meshes + decoded points: plain cubes vs side-aware patches), one GPU.
#   SNAP=$(bash scripts/joint/snapshot_code.sh lssiderender) \
#   SNAP=$SNAP ARGS="--items abc:457 --model mix=<ckpt> --out $SCRATCH/ariadne/levelset_sidepatch/render" \
#       sbatch --export=ALL scripts/joint/sidepatch_render.sbatch
#SBATCH --job-name=lssiderender
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_sidepatch/logs/lssiderender_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/sidepatch_render.py decode $ARGS
echo "[job] done"
