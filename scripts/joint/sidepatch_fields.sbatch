#!/bin/bash
# sidepatch_fields.py run (surface PDE fields on plain cubes vs side-aware patches, final Ariadne, zero-shot), one GPU.
#   SNAP=$(bash scripts/joint/snapshot_code.sh lssidef) \
#   SNAP=$SNAP ARGS="--items superwing:507 --same --out $SCRATCH/ariadne/levelset_sidepatch/fields" \
#       sbatch --export=ALL scripts/joint/sidepatch_fields.sbatch
#SBATCH --job-name=lssidef
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=08:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_sidepatch/logs/lssidef_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/sidepatch_fields.py run $ARGS
echo "[job] done"
