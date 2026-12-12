#!/bin/bash
# surface_carriers.py eval (zero-shot: the lattice-trained level-set model with surface-following encoder carriers), one GPU + CPUs.
#   SNAP=$(bash scripts/joint/snapshot_code.sh lscarrier) SNAP=$SNAP ARGS="--runs gso:24 --nmax 16,32 --out <dir>" \
#       sbatch --export=ALL scripts/joint/surface_carriers.sbatch
#SBATCH --job-name=lscarrier
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=12:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_mesh/logs/lscarrier_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/surface_carriers.py eval $ARGS
echo "[job] done"
