#!/usr/bin/env bash
#SBATCH --job-name=patch_tok_pc
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=10
#SBATCH --gpus=rtx_4090:1
#SBATCH --mem-per-cpu=8G
#SBATCH --time=06:00:00
#SBATCH --array=0-2
#SBATCH --output=./patch_tok_pc_%A_%a.out
#SBATCH --error=./patch_tok_pc_%A_%a.err
#
# QUANTIZED patch graph tokenizers (learned mode, morph [5,4,4,3,3,3,2,2] + amp 1024 =
# 23.08 bits/token, the same quantizer as native 2D Phaedra 4x4 and conv 3D 2x):
#   0 CEU RiemannCurved 2D grid, 4x4 patches -> 32x32 tokens/field (== native 2D Phaedra grid)
#   1 CEU Cone 2D adaptive-mesh point cloud, quadtree leaves n_max 16, base_div 80
#   2 NASA-CRM 3D surface point cloud, octree leaves n_max 24, base_div 32
set -euo pipefail
source ./setup_env.sh
cd .
export PYTHONPATH=.:${PYTHONPATH:-}
AE=/path/to/home/ariadne/AE
Q=(--quantized --tok-mode learned --fsq-L 5,4,4,3,3,3,2,2 --amp-L 1024)
case $SLURM_ARRAY_TASK_ID in
  0) TAG=riemann_p4; SRC=(--data-config ariadne/configs/data_2d_riemanncurved.yaml --patch 4) ;;
  1) TAG=cone;       SRC=(--pc-dataset cone) ;;
  2) TAG=nasa_crm;   SRC=(--pc-dataset nasa_crm) ;;
esac
echo "=== quantized patch tokenizer ${TAG} | $(date) | $(hostname) ==="
python scripts/train_patch_gnn_ae.py --out "$AE/PatchTok_${TAG}" "${SRC[@]}" "${Q[@]}" \
  --steps 60000 --batch 512 --query-weight 0 --num-workers 8
