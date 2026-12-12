#!/usr/bin/env bash
#SBATCH --job-name=shear_band
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --gpus=rtx_4090:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=10:00:00
#SBATCH --array=0-1
#SBATCH --output=./shear_band_%A_%a.out
#SBATCH --error=./shear_band_%A_%a.err
#
# IEU-Shear 16^3 band-loss arms. Control = the existing ariadne_16cubed_A run.
#   idx 0 = spec      (inverse corpus share, 62x span)
#   idx 1 = specmild  (1/sqrt(share), 8x span)
# Both at spectral_weight 10, everything else identical to 16cubed_A.
#
# CHECK EARLY: at ~step 1000 physical_rel_l1_pct must be tracking the baseline,
# not pinned near 100%. A band loss normalised per-band rather than by the total
# collapses the model to zero output (see ariadne/utils/band_losses.py).

set -euo pipefail
source ./setup_env.sh
cd .
arms=(spec specmild)
arm=${arms[$SLURM_ARRAY_TASK_ID]}
echo "=== IEU-Shear 16^3 band arm: ${arm} | $(date) | $(hostname) ==="
nvidia-smi --query-gpu=name --format=csv,noheader
python train/train.py \
  --config ariadne/configs/model_ae_phaedra_3d_16cubed_${arm}.yaml \
  --data   ariadne/configs/data_3d_ieu_shear.yaml
echo "=== finished ${arm} $(date) ==="
