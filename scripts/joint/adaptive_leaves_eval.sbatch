#!/bin/bash
# adaptive_leaves_eval.py run (geometry-adaptive leaf trees vs uniform ones, scored against the corpus meshes), one GPU + CPUs.
#   SNAP=$(bash scripts/joint/snapshot_code.sh lsadapt) SNAP=$SNAP ARGS="--runs gso:24 --out <dir>" \
#       sbatch --export=ALL scripts/joint/adaptive_leaves_eval.sbatch
#SBATCH --job-name=lsadapt
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=12:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_mesh/logs/lsadapt_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/adaptive_leaves_eval.py run $ARGS
echo "[job] done"
