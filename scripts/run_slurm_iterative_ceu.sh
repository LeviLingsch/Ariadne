#!/usr/bin/env bash
#SBATCH --job-name=ariadne_iter_ceu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=0:30:00
#SBATCH --output=ariadne_iter_ceu_%j.out
#SBATCH --error=ariadne_iter_ceu_%j.err
#
# Iterative tokenize->detokenize round-trip stability on the CEU Curved Riemann
# model (its own CEU-trained Phaedra 2x tokenizer). Default field = rho.
# Submit with:  sbatch scripts/run_slurm_iterative_ceu.sh [field] [iterations] [time]

set -euo pipefail

source ./setup_env.sh
cd .

field="${1:-rho}"
iters="${2:-10}"
tstep="${3:-10}"
ckpt="/path/to/home/ariadne/AE/Phaedra_2x/checkpoints/ariadne_2x_79750"

python scripts/iterative_tokenization.py \
    --config ariadne/configs/model_ae_phaedra_3d_2x.yaml \
    --checkpoint "${ckpt}" \
    --data   ariadne/configs/data_3d_curved_riemann.yaml \
    --field "${field}" --iterations "${iters}" --time "${tstep}" \
    --out_dir eval_out/iterative_curvedriemann
