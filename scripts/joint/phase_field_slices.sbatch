#!/bin/bash
# phase_field_slices.py compute (exact signed-distance and phase-field targets on slices of corpus objects; CPU work).
#   SNAP=$(bash scripts/joint/snapshot_code.sh phasefield) SNAP=$SNAP ARGS="--items abc:214" \
#       sbatch --export=ALL scripts/joint/phase_field_slices.sbatch
#SBATCH --job-name=phasefield
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=1:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_mesh/logs/phasefield_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/phase_field_slices.py compute $ARGS
echo "[job] done"
