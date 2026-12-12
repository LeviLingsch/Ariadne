#!/usr/bin/env bash
#SBATCH --job-name=ariadne_tok
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=16:00:00
#SBATCH --output=ariadne_tok_%A_%a.out
#SBATCH --error=ariadne_tok_%A_%a.err
#SBATCH --array=0-1
#
# Tokenize the full CEU_3D dataset. Array index 0 = 2x, 1 = 4x.
# Submit with:
#     sbatch [--export=ALL,VARIANT=phaedra] scripts/run_slurm_tokenize.sh [step]
#
# Variants:
#   VARIANT=fsq      (default)  → FSQ models, single token stream
#   VARIANT=phaedra             → Phaedra models, morph + amp streams
#
# An optional positional `step` pins a specific checkpoint; otherwise the
# latest available checkpoint per factor is used.

set -euo pipefail

source ./setup_env.sh
cd .

STORE_ROOT="/path/to/home/ariadne"

factors=(2x 4x)
# With bf16 autocast the flash SDPA backend keeps attention O(N) memory; these
# are defensive defaults (`sbatch --export=ALL,BS_2X=16,BS_4X=24 ...` to bump).
batch_sizes=("${BS_2X:-8}" "${BS_4X:-16}")
factor=${factors[$SLURM_ARRAY_TASK_ID]}
batch_size=${batch_sizes[$SLURM_ARRAY_TASK_ID]}
step="${1:-}"

VARIANT="${VARIANT:-phaedra}"
case "${VARIANT}" in
  fsq)
    cfg_path="ariadne/configs/model_ae_fsq_3d_${factor}.yaml"
    family_dir="FSQ_${factor}"
    exp_prefix="FSQ3D_${factor}"
    ;;
  phaedra)
    cfg_path="ariadne/configs/model_ae_phaedra_3d_${factor}.yaml"
    family_dir="Phaedra_${factor}"
    exp_prefix="ariadne_${factor}"
    ;;
  *)
    echo "Unknown VARIANT='${VARIANT}'. Use 'fsq' or 'phaedra'." >&2
    exit 1
    ;;
esac

ck_root="${STORE_ROOT}/AE/${family_dir}/checkpoints"
if [[ -n "${step}" ]]; then
    ckpt="${ck_root}/${exp_prefix}_${step}"
else
    ckpt=$(ls -d "${ck_root}/${exp_prefix}_"* \
        | awk -F_ '{print $NF, $0}' | sort -n | tail -1 | awk '{print $2}')
fi
step_num=$(basename "${ckpt}" | awk -F_ '{print $NF}')

out_dir="${STORE_ROOT}/tokens"
mkdir -p "${out_dir}"
out_path="${out_dir}/tokens_${VARIANT}_${factor}_step${step_num}.nc"

echo "Variant: ${VARIANT}"
echo "Tokenizing with ${factor} model from ${ckpt}"
echo "Writing to ${out_path}"

python scripts/tokenize_dataset.py \
    --config "${cfg_path}" \
    --data   ariadne/configs/data_3d_curved_riemann.yaml \
    --checkpoint "${ckpt}" \
    --out_path  "${out_path}" \
    --batch_size "${batch_size}" \
    --num_workers 4

echo "Done. File: ${out_path}"
