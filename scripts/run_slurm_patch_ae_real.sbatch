#!/usr/bin/env bash
#SBATCH --job-name=patch_real
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=10
#SBATCH --gpus=rtx_4090:1
#SBATCH --mem-per-cpu=6G
#SBATCH --time=05:00:00
#SBATCH --array=0-4
#SBATCH --output=./patch_real_%A_%a.out
#SBATCH --error=./patch_real_%A_%a.err
#
# Patch graph autoencoders trained on REAL data (vs the data-free arms).
#   0  shear  4^3  C=6  from scratch             (DOF-matched to conv 16^3_A)
#   1  shear  4^3  C=6  init from data-free L6
#   2  TG     2^3  C=6  from scratch             (DOF-matched to conv tg_16cubed)
#   3  TG     2^3  C=6  init from data-free L6
#   4  shear  2^3  C=9  from scratch             (DOF-matched to conv 2x)
# Same model, schedule and step count as the data-free arms, so 0 vs 1 and 2 vs 3
# isolate what data-free PRETRAINING buys as an initialisation.
set -euo pipefail
source ./setup_env.sh
cd .
AE=/path/to/home/ariadne/AE
C=ariadne/configs
DATA=($C/data_3d_ieu_shear.yaml $C/data_3d_ieu_shear.yaml $C/data_3d_taylorgreen.yaml $C/data_3d_taylorgreen.yaml $C/data_3d_ieu_shear.yaml)
P=(4 4 2 2 2)
LAT=(6 6 6 6 9)
INIT=("" "$AE/PatchGNN_L6_meanstd/ckpt.pt" "" "$AE/PatchGNN_L6_meanstd/ckpt.pt" "")
TAG=(shear_p4_L6_scratch shear_p4_L6_init tg_p2_L6_scratch tg_p2_L6_init shear_p2_L9_scratch)
i=$SLURM_ARRAY_TASK_ID
EXTRA=()
[ -n "${INIT[$i]}" ] && EXTRA=(--init-from "${INIT[$i]}")
echo "=== real-data patch AE ${TAG[$i]} | $(date) | $(hostname) ==="
python scripts/train_patch_gnn_ae.py --out "$AE/PatchGNN_real_${TAG[$i]}" \
  --data-config "${DATA[$i]}" --patch ${P[$i]} --latent-dim ${LAT[$i]} --norm-mode meanstd \
  --steps 60000 --batch 512 --query-weight 0 --num-workers 8 "${EXTRA[@]}"
