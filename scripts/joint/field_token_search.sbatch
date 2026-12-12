#!/bin/bash
# field_token_search.py eval (encode-time token search on PDE grid fields vs the encoder's tokens), one GPU + CPUs.
#   SNAP=$(bash scripts/joint/snapshot_code.sh fieldsearch) SNAP=$SNAP ARGS="--dataset riemann2d --items 40 --part 0 --n-parts 4" \
#       sbatch --export=ALL scripts/joint/field_token_search.sbatch
#SBATCH --job-name=fieldsearch
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=12:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_mesh/logs/fieldsearch_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/field_token_search.py eval $ARGS
echo "[job] done"
