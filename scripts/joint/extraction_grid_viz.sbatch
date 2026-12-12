#!/bin/bash
# extraction_grid_viz.py decode (the signed decode's extraction lattice on a slice through a thin part), one GPU + CPUs.
#   SNAP=$(bash scripts/joint/snapshot_code.sh gridviz) SNAP=$SNAP ARGS="--item abc:214" \
#       sbatch --export=ALL scripts/joint/extraction_grid_viz.sbatch
#SBATCH --job-name=gridviz
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=2:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_mesh/logs/gridviz_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/extraction_grid_viz.py decode $ARGS
echo "[job] done"
