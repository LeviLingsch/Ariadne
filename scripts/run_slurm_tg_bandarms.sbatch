#!/usr/bin/env bash
#SBATCH --job-name=tg_band
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --gpus=rtx_4090:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=08:00:00
#SBATCH --array=0-1
#SBATCH --output=./tg_band_%A_%a.out
#SBATCH --error=./tg_band_%A_%a.err
#
# Taylor-Green 16^3 band-loss arms, v2 (corrected normalisation).
#   idx 0 = spectral  (spectral_weight 10, inverse-corpus-share band weights)
#   idx 1 = cdd       (cdd_weight 1.0, uniform band weights)
# Control = the existing ariadne_TG_16cubed run; everything else is identical.
#
# v1 of these arms COLLAPSED (spectral to 99.9% rel-L1, energy ratio 0.00 in
# every band). Cause: the loss scored each band by its OWN relative error with a
# delta*E_total floor, so an empty reference band amplified emitted energy ~100x
# while emitting nothing cost zero -- output suppression was the cheap optimum.
# v2 normalises by TOTAL energy with fixed weights, making zero-output the
# maximum of the loss. Verified: zero-output 0.23-0.25 vs near-perfect 0.00003.
#
#   sbatch scripts/run_slurm_tg_bandarms.sbatch
# CHECK IT EARLY: at ~step 1000 physical_rel_l1_pct should be tracking the
# baseline's trajectory, not pinned near 100%. Do not wait 4h to find out.

set -euo pipefail
source ./setup_env.sh
cd .

arms=(spec cdd)
arm=${arms[$SLURM_ARRAY_TASK_ID]}
echo "=== TG band arm: ${arm} | $(date) | $(hostname) ==="
nvidia-smi --query-gpu=name --format=csv,noheader

python train/train.py \
  --config ariadne/configs/model_ae_phaedra_3d_tg_16cubed_${arm}.yaml \
  --data   ariadne/configs/data_3d_taylorgreen.yaml
echo "=== finished ${arm} $(date) ==="
