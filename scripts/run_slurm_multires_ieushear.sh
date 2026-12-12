#!/usr/bin/env bash
#SBATCH --job-name=ariadne_multires
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=3G
#SBATCH --time=10:00:00
#SBATCH --output=ariadne_multires_%j.out
#SBATCH --error=ariadne_multires_%j.err
#
# Train the coarse (8^3) branch of the multi-resolution Phaedra tokenizer on
# IEU Shear. The fine (32^3) tokenizer is frozen and loaded from the IEU-Shear
# 2x checkpoint; only the coarse branch learns to autoencode the amplitude.
# Submit with:  sbatch scripts/run_slurm_multires_ieushear.sh

set -euo pipefail

source ./setup_env.sh
cd .

DATA="ariadne/configs/data_3d_ieu_shear.yaml"
CFG="ariadne/configs/model_ae_phaedra_multires_3d_2x_ieushear.yaml"

echo "Starting multi-res coarse-branch training at $(date)"
python train/train.py --config "${CFG}" --data "${DATA}"
echo "Finished at $(date)"
