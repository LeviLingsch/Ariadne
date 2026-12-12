#!/usr/bin/env bash
#SBATCH --job-name=ariadne
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=3G
#SBATCH --time=12:00:00
#SBATCH --output=ariadne_%A_%a.out
#SBATCH --error=ariadne_%A_%a.err
#SBATCH --array=0-2
#
# Slurm array entry: one task per downsampling factor (2x, 3x, 4x).
# Submit with:  sbatch scripts/run_slurm.sh

set -euo pipefail

# 1. Activate Blackwell-compatible environment
source ./setup_env.sh

# 2. Move into the project root so config paths resolve correctly
cd .

factors=(2x 3x 4x)
factor=${factors[$SLURM_ARRAY_TASK_ID]}

DATA="ariadne/configs/data_3d_curved_riemann.yaml"
CFG="ariadne/configs/model_ae_fsq_3d_${factor}.yaml"

echo "Starting ariadne ${factor} experiment at $(date)"
python train/train.py --config "${CFG}" --data "${DATA}"
echo "Finished at $(date)"
