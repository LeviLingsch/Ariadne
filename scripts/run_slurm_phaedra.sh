#!/usr/bin/env bash
#SBATCH --job-name=ariadne_phaedra
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=3G
#SBATCH --time=14:00:00
#SBATCH --output=ariadne_phaedra_%A_%a.out
#SBATCH --error=ariadne_phaedra_%A_%a.err
#SBATCH --array=0-2
#
# Train the Phaedra-quantization (morphology + amplitude) variant at
# 2x / 3x / 4x downsampling. Mirrors `run_slurm.sh` but uses the
# Phaedra configs and the PhaedraAE3DSystem.
# Submit with:  sbatch scripts/run_slurm_phaedra.sh

set -euo pipefail

source ./setup_env.sh
cd .

factors=(2x 3x 4x)
factor=${factors[$SLURM_ARRAY_TASK_ID]}

DATA="ariadne/configs/data_3d_curved_riemann.yaml"
CFG="ariadne/configs/model_ae_phaedra_3d_${factor}.yaml"

echo "Starting ariadne (Phaedra) ${factor} experiment at $(date)"
python train/train.py --config "${CFG}" --data "${DATA}"
echo "Finished at $(date)"
