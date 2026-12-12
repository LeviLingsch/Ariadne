#!/usr/bin/env bash
#SBATCH --job-name=p3d_band
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_4090:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --output=./tg_band_%A_%a.out
#SBATCH --error=./tg_band_%A_%a.err
#
# Multi-scale reconstruction losses on Taylor-Green 16^3.
#
# The control is the ALREADY-TRAINED baseline Phaedra_TG_16cubed (step 79750);
# these configs differ from it in the loss keys ONLY (verified by diff), so the
# comparison is clean -- same architecture, codebook, schedule and data.
#
#   0 speclo   spectral_weight 0.10     Fourier dyadic bands, relative per band
#   1 spec     spectral_weight 0.25
#   2 cddlo    cdd_weight      0.10     CDD bands (exactly invertible split)
#   3 cdd      cdd_weight      0.25
#
# The weight is the main unknown: at init the CDD term is ~2.3 vs an L1 term of
# ~0.25, so 0.25 makes it comparable to L1 rather than supplementary. The two-point
# sweep costs no extra wall clock because the arms are independent single-GPU jobs.
#
#   sbatch scripts/run_slurm_tg_bandloss.sbatch

set -euo pipefail
source ./setup_env.sh
cd .

arms=(speclo spec cddlo cdd)
arm=${arms[$SLURM_ARRAY_TASK_ID]}

echo "=== Taylor-Green 16^3 band-loss arm '${arm}' | $(date) ==="
echo "    node $(hostname) | gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
grep -E "spectral_weight|cdd_weight|cdd_scales|cdd_e_rel" \
     ariadne/configs/model_ae_phaedra_3d_tg_16cubed_${arm}.yaml || true

python train/train.py \
    --config ariadne/configs/model_ae_phaedra_3d_tg_16cubed_${arm}.yaml \
    --data   ariadne/configs/data_3d_taylorgreen.yaml

echo "=== arm ${arm} finished $(date) ==="
