#!/bin/bash
# levelset_shapes_render.py decode (one model or the exact field on DrivAerML / shape-corpus test items), one GPU.
# ONCE=<dir> (optional): the same decode submitted on several GPU types; the first copy to start creates <dir> and runs.
#   SNAP=$(bash scripts/joint/snapshot_code.sh lsshapes_render) \
#   SNAP=$SNAP ARGS="--items drivaerml_surf:0,abc:457 --model cfd=<ckpt> --field-k 2 --nearest-side \
#       --cache $SCRATCH/ariadne/levelset_shapes/render" sbatch --export=ALL scripts/joint/levelset_shapes_render.sbatch
#SBATCH --job-name=lsshapes_render
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=06:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_shapes/logs/lsshapes_render_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${ARGS:?}"
if [ -n "${ONCE:-}" ]; then          # the same decode submitted on several GPU types: the first copy to start runs
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy of this decode started; exiting"; exit 0; }
fi
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/levelset_shapes_render.py decode $ARGS
echo "[job] done"
