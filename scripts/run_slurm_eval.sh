#!/usr/bin/env bash
#SBATCH --job-name=ariadne_eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=3G
#SBATCH --time=2:00:00
#SBATCH --output=ariadne_eval_%A_%a.out
#SBATCH --error=ariadne_eval_%A_%a.err
#SBATCH --array=0-2
#
# Evaluate one ariadne tokenizer per array index (2x / 3x / 4x).
# Submit with:  sbatch [--export=ALL,VARIANT=phaedra] scripts/run_slurm_eval.sh [step]
#
# Variants:
#   VARIANT=fsq      (default)  → uses model_ae_fsq_3d_*  + AE/FSQ_*
#   VARIANT=phaedra             → uses model_ae_phaedra_3d_* + AE/Phaedra_*
#
# An optional positional `step` pins a specific checkpoint; otherwise the
# latest available checkpoint per factor is selected.

set -euo pipefail

source ./setup_env.sh
cd .

factors=(2x 3x 4x)
factor=${factors[$SLURM_ARRAY_TASK_ID]}
step="${1:-}"

VARIANT="${VARIANT:-fsq}"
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

ck_root="/path/to/home/ariadne/AE/${family_dir}/checkpoints"
if [[ -n "${step}" ]]; then
    ckpt="${ck_root}/${exp_prefix}_${step}"
else
    ckpt=$(ls -d "${ck_root}/${exp_prefix}_"* \
        | awk -F_ '{print $NF, $0}' | sort -n | tail -1 | awk '{print $2}')
fi
step_num=$(basename "${ckpt}" | awk -F_ '{print $NF}')
out_dir="eval_out/${family_dir}_step${step_num}"

echo "Variant: ${VARIANT}"
echo "Config:  ${cfg_path}"
echo "Ckpt:    ${ckpt}"
echo "Out:     ${out_dir}"

python scripts/eval_tokenizer.py \
    --config "${cfg_path}" \
    --data   ariadne/configs/data_3d_curved_riemann.yaml \
    --checkpoint "${ckpt}" \
    --out_dir   "${out_dir}" \
    --bands     dyadic
