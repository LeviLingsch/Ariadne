#!/usr/bin/env bash
#SBATCH --job-name=ariadne_mreval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=1:00:00
#SBATCH --output=ariadne_mreval_%j.out
#SBATCH --error=ariadne_mreval_%j.err
#
# Multi-res reconstruction comparison: high-res amplitude vs low-res (coarse)
# amplitude approximation, plus per-token amplitude accuracy.
# Submit with:  sbatch scripts/run_slurm_eval_multires.sh [max_samples] [token_file]

set -euo pipefail

source ./setup_env.sh
cd .

STORE_ROOT="/path/to/home/ariadne"
ck_root="${STORE_ROOT}/AE/Phaedra_MultiRes_2x_IEUShear/checkpoints"
ckpt=$(ls -d "${ck_root}/ariadne_MultiRes_2x_IEUShear_"* \
    | awk -F_ '{print $NF, $0}' | sort -n | tail -1 | awk '{print $2}')

max_samples="${1:-1500}"
token_file="${2:-}"
extra=""
if [[ -n "${token_file}" ]]; then
    extra="--from_tokens ${token_file}"
fi

echo "Evaluating multi-res ${ckpt} on ${max_samples} test samples ${extra}"
python scripts/eval_multires.py \
    --config ariadne/configs/model_ae_phaedra_multires_3d_2x_ieushear.yaml \
    --checkpoint "${ckpt}" \
    --data   ariadne/configs/data_3d_ieu_shear.yaml \
    --out_dir eval_out/multires_ieushear \
    --max_samples "${max_samples}" \
    --batch_size 4 \
    ${extra}
