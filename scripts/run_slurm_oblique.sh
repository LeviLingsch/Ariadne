#!/usr/bin/env bash
#SBATCH --job-name=ariadne_oblique
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=0:30:00
#SBATCH --output=ariadne_oblique_%j.out
#SBATCH --error=ariadne_oblique_%j.err
#
# Render the 3D oblique GT-vs-Rec figure for all three trained models.
# Submit with:  sbatch [--export=ALL,VARIANT=phaedra] scripts/run_slurm_oblique.sh
#
# Defaults: VARIANT=fsq, field=mx, time=20, member=first test-split member.

set -euo pipefail

source ./setup_env.sh
cd .

VARIANT="${VARIANT:-fsq}"
FIELD="${FIELD:-mx}"

python scripts/plot_oblique_3d.py \
    --variant "${VARIANT}" \
    --factors 2x 3x 4x \
    --field   "${FIELD}" \
    --time    20 \
    --cmap    turbo \
    --out_dir "eval_out/oblique_${VARIANT}"
