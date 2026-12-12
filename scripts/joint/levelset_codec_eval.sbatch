#!/bin/bash
# Signed / unsigned level-set decoding with an Ariadne checkpoint on test items (scripts/joint/levelset_codec.py), one GPU.
#   SNAP=$(bash scripts/joint/snapshot_code.sh lsft_eval) \
#   SNAP=$SNAP OUT=$SCRATCH/ariadne/levelset_ft/eval ARGS="--runs drivaernet_76 --ckpt <ckpt> --label ft_k3 --k 3" \
#       sbatch --export=ALL scripts/joint/levelset_codec_eval.sbatch
# ARGS2 (optional): a second levelset_codec.py call in the same job.
#SBATCH --job-name=lsft_eval
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=08:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_ft/logs/lsft_eval_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${OUT:?}"; : "${ARGS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
python scripts/joint/levelset_codec.py --out "$OUT" $ARGS
if [ -n "${ARGS2:-}" ]; then python scripts/joint/levelset_codec.py --out "$OUT" $ARGS2; fi
echo "[job] done"
