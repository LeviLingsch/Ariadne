#!/usr/bin/env bash
#SBATCH --job-name=p3d_16cubed
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=20:00:00
#SBATCH --output=p3d_16cubed_%A_%a.out
#SBATCH --error=p3d_16cubed_%A_%a.err
#SBATCH --array=0-2
#
# Train the three 16^3 codebook arms on IEU Shear, from scratch.
#   idx 0 = A  [5,5,5,5,5] + amp 64   (17.61 b/site)
#   idx 1 = C  [5,5,5,5,5] + amp 128  (18.61 b/site)
#   idx 2 = D  [6,6,6,6,6] + amp 128  (19.93 b/site)
#
# Submit with:  sbatch scripts/run_slurm_16cubed.sh
# One arm only: sbatch --array=1 scripts/run_slurm_16cubed.sh

set -euo pipefail

source ./setup_env.sh
cd .

arms=(A C D)
arm=${arms[$SLURM_ARRAY_TASK_ID]}

# wandb: eth_proxy (loaded by setup_env.sh) provides outbound access from the
# compute nodes. WANDB_MODE=offline falls back to a local run dir if it fails.
export WANDB__SERVICE_WAIT=300
export WANDB_SILENT=true
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="/path/to/home/ariadne/wandb"
mkdir -p "$WANDB_DIR"

DATA="ariadne/configs/data_3d_ieu_shear.yaml"
CFG="ariadne/configs/model_ae_phaedra_3d_16cubed_${arm}.yaml"

echo "=== 16^3 arm ${arm} | $(date) ==="
echo "config: ${CFG}"
python train/train.py --config "${CFG}" --data "${DATA}"
echo "=== finished $(date) ==="
