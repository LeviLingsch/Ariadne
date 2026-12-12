#!/bin/bash
# field_search_render.py compute (one grid item: Phaedra vs Ariadne encoder tokens vs searched tokens), one GPU.
#   SNAP=$(bash scripts/joint/snapshot_code.sh fieldsearch) SNAP=$SNAP ARGS="--dataset riemann2d --items 40 --part 0 --n-parts 4" \
#       sbatch --export=ALL scripts/joint/field_token_search.sbatch
#SBATCH --job-name=fieldrender
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=12:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_mesh/logs/fieldrender_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/field_search_render.py compute $ARGS
echo "[job] done"
