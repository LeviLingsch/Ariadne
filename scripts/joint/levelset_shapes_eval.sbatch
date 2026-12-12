#!/bin/bash
# levelset_shapes_eval.py (signed level-set checkpoints on shape-corpus test items / DrivAerML, + G-PCC), one GPU.
#   SNAP=$(bash scripts/joint/snapshot_code.sh lsft_shapes_eval) \
#   SNAP=$SNAP OUT=$SCRATCH/ariadne/levelset_shapes/corpus/<label> ARGS="--runs abc:24 --model <label>=<ckpt> \
#       --no-exact --no-gpcc --field-k 2 --nearest-side" sbatch --export=ALL scripts/joint/levelset_shapes_eval.sbatch
#SBATCH --job-name=lsshapes_eval
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=12:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_shapes/logs/lsshapes_eval_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${OUT:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/levelset_shapes_eval.py --out "$OUT" $ARGS
echo "[job] done"
