#!/usr/bin/env bash
#SBATCH --job-name=patch_tok
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=10
#SBATCH --gpus=rtx_4090:1
#SBATCH --mem-per-cpu=6G
#SBATCH --time=05:00:00
#SBATCH --array=0-3
#SBATCH --output=./patch_tok_%A_%a.out
#SBATCH --error=./patch_tok_%A_%a.err
#
# QUANTIZED patch graph tokenizers on real data, bit-matched to the conv tokenizers.
#   0 shear 2^3 learned  morph [5,4,4,3,3,3,2,2] + amp 1024        = 23.08 bits  (== conv 2x)
#   1 shear 2^3 stats    amp 1024 + std 32 + morph [3,3,2,2,2,2,2]  = 23.17 bits
#   2 TG    2^3 learned  morph [5,5,5,5,5] + amp 64                 = 17.61 bits  (== conv tg16)
#   3 TG    2^3 stats    amp 256 + std 16 + morph [3,2,2,2,2]       = 17.58 bits
set -euo pipefail
source ./setup_env.sh
cd .
AE=/path/to/home/ariadne/AE
C=ariadne/configs
i=$SLURM_ARRAY_TASK_ID
case $i in
  0) DATA=$C/data_3d_ieu_shear.yaml;   TAG=shear_p2_learned; Q=(--tok-mode learned --fsq-L 5,4,4,3,3,3,2,2 --amp-L 1024) ;;
  1) DATA=$C/data_3d_ieu_shear.yaml;   TAG=shear_p2_stats;   Q=(--tok-mode stats --fsq-L 3,3,2,2,2,2,2 --amp-L 1024 --std-L 32) ;;
  2) DATA=$C/data_3d_taylorgreen.yaml; TAG=tg_p2_learned;    Q=(--tok-mode learned --fsq-L 5,5,5,5,5 --amp-L 64) ;;
  3) DATA=$C/data_3d_taylorgreen.yaml; TAG=tg_p2_stats;      Q=(--tok-mode stats --fsq-L 3,2,2,2,2 --amp-L 256 --std-L 16) ;;
esac
echo "=== quantized patch tokenizer ${TAG} | $(date) | $(hostname) ==="
python scripts/train_patch_gnn_ae.py --out "$AE/PatchTok_${TAG}" --data-config "$DATA" --patch 2 \
  --quantized "${Q[@]}" --steps 60000 --batch 512 --query-weight 0 --num-workers 8
