#!/usr/bin/env bash
#SBATCH --job-name=patch_ae
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --gpus=rtx_4090:1
#SBATCH --mem-per-cpu=6G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=./patch_ae_%A_%a.out
#SBATCH --error=./patch_ae_%A_%a.err
#
# Data-free patch graph autoencoders (no dataset -- random fields on random points).
#   0  latent 9, meanstd   DOF-matched to the conv 2x tokenizer at 2^3 patches (9 ch / 8 cells)
#   1  latent 6, meanstd   DOF-matched to tg_16cubed at 2^3 (6/8) and 16cubed_A at 4^3 (6/64)
#   2  latent 9, none      ablation: no patch mean/std split
set -euo pipefail
source ./setup_env.sh
cd .
LAT=(9 6 9); NORM=(meanstd meanstd none)
i=$SLURM_ARRAY_TASK_ID
TAG=L${LAT[$i]}_${NORM[$i]}
OUT=/path/to/home/ariadne/AE/PatchGNN_${TAG}
echo "=== patch AE ${TAG} | $(date) | $(hostname) ==="
python scripts/train_patch_gnn_ae.py --out "$OUT" \
  --latent-dim ${LAT[$i]} --norm-mode ${NORM[$i]} --steps 60000 --batch 512
