#!/bin/bash
# mesh_target.py verify (corpus items: current point-built target vs the signed distance to the source mesh), one GPU.
#   SNAP=$(bash scripts/joint/snapshot_code.sh meshtgt) \
#   SNAP=$SNAP ARGS="--items abc:457,abc:688,abc:928 --out $SCRATCH/ariadne/mesh_target" \
#       sbatch --export=ALL scripts/joint/mesh_target.sbatch
#SBATCH --job-name=meshtgt
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=20G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/mesh_target/logs/meshtgt_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/mesh_target.py verify --tmp "$TMPDIR" $ARGS
echo "[job] done"
