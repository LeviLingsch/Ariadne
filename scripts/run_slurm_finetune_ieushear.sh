#!/usr/bin/env bash
#SBATCH --job-name=ariadne_ieu_ft
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=3G
#SBATCH --time=14:00:00
#SBATCH --output=ariadne_ieu_ft_%A_%a.out
#SBATCH --error=ariadne_ieu_ft_%A_%a.err
#SBATCH --array=0-2
#
# Fine-tune the CEU-pretrained Phaedra tokenizers (2x / 3x / 4x) on the
# IEU_3D_CylindricalShearFlowLowRes dataset. Each config seeds weights from
# the final CEU checkpoint via `finetune_from` and trains with a reduced LR.
# Submit with:  sbatch scripts/run_slurm_finetune_ieushear.sh

set -euo pipefail

source ./setup_env.sh
cd .

factors=(2x 3x 4x)
factor=${factors[$SLURM_ARRAY_TASK_ID]}

DATA="ariadne/configs/data_3d_ieu_shear.yaml"
CFG="ariadne/configs/model_ae_phaedra_3d_${factor}_ieushear.yaml"

echo "Starting IEU-Shear fine-tune (${factor}) at $(date)"
python train/train.py --config "${CFG}" --data "${DATA}"
echo "Finished at $(date)"
