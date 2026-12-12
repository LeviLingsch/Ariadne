#!/usr/bin/env bash
#SBATCH --job-name=ariadne_iter
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=0:30:00
#SBATCH --output=ariadne_iter_%j.out
#SBATCH --error=ariadne_iter_%j.err
#
# Iterative tokenize->detokenize round-trip stability of one field (default v).
# Submit with:  sbatch scripts/run_slurm_iterative.sh [field] [iterations]

set -euo pipefail

source ./setup_env.sh
cd .

field="${1:-v}"
iters="${2:-10}"
ckpt="/path/to/home/ariadne/AE/Phaedra_IEUShear_2x/checkpoints/ariadne_IEUShear_2x_79750"

python scripts/iterative_tokenization.py \
    --config ariadne/configs/model_ae_phaedra_3d_2x_ieushear.yaml \
    --checkpoint "${ckpt}" \
    --data   ariadne/configs/data_3d_ieu_shear.yaml \
    --field "${field}" --iterations "${iters}" \
    --out_dir eval_out/iterative_ieushear
