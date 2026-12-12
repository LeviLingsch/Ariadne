#!/usr/bin/env bash
#SBATCH --job-name=p3d_tg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=12:00:00
#SBATCH --output=p3d_tg_%A_%a.out
#SBATCH --error=p3d_tg_%A_%a.err
#SBATCH --array=0-1
#
# Taylor-Green (32^3) tokenizers, from scratch.
#   idx 0 = 16cubed  (32^3 -> 16^3, 4096 tok/field,  8x volume reduction)
#   idx 1 = 8cubed   (32^3 ->  8^3,  512 tok/field, 64x volume reduction)
# Submit with:  sbatch scripts/run_slurm_tg.sh

set -euo pipefail
source ./setup_env.sh
cd .

arms=(16cubed 8cubed)
arm=${arms[$SLURM_ARRAY_TASK_ID]}

echo "=== Taylor-Green tokenizer, bottleneck ${arm} | $(date) ==="
python train/train.py \
    --config ariadne/configs/model_ae_phaedra_3d_tg_${arm}.yaml \
    --data   ariadne/configs/data_3d_taylorgreen.yaml
echo "=== finished $(date) ==="
