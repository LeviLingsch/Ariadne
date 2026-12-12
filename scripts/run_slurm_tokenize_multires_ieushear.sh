#!/usr/bin/env bash
#SBATCH --job-name=ariadne_mrtok
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=6:00:00
#SBATCH --output=ariadne_mrtok_%j.out
#SBATCH --error=ariadne_mrtok_%j.err
#
# Tokenize IEU_3D_CylindricalShearFlowLowRes with the multi-resolution 2x
# Phaedra tokenizer: writes fine (32^3) + coarse (8^3) morph/amp streams.
# Submit with:  sbatch scripts/run_slurm_tokenize_multires_ieushear.sh [step]

set -euo pipefail

source ./setup_env.sh
cd .

STORE_ROOT="/path/to/home/ariadne"
exp_prefix="ariadne_MultiRes_2x_IEUShear"
ck_root="${STORE_ROOT}/AE/Phaedra_MultiRes_2x_IEUShear/checkpoints"
step="${1:-}"

if [[ -n "${step}" ]]; then
    ckpt="${ck_root}/${exp_prefix}_${step}"
else
    ckpt=$(ls -d "${ck_root}/${exp_prefix}_"* \
        | awk -F_ '{print $NF, $0}' | sort -n | tail -1 | awk '{print $2}')
fi
step_num=$(basename "${ckpt}" | awk -F_ '{print $NF}')

out_dir="${STORE_ROOT}/tokens"
mkdir -p "${out_dir}"
out_path="${out_dir}/tokens_multires_ieushear_2x_step${step_num}.nc"

echo "Multi-res tokenizing IEU Shear with ${ckpt}"
echo "Writing to ${out_path}"

python scripts/tokenize_multires_dataset.py \
    --config ariadne/configs/model_ae_phaedra_multires_3d_2x_ieushear.yaml \
    --data   ariadne/configs/data_3d_ieu_shear.yaml \
    --checkpoint "${ckpt}" \
    --out_path  "${out_path}" \
    --batch_size "${BS:-8}" \
    --num_workers 4

echo "Done. File: ${out_path}"
