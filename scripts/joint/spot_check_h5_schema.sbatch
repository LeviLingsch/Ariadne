#!/bin/bash
# Spot-check finished h5_schema datasets against the source:
#   sbatch --export=ALL,DATASETS=nasa_crm:naca2412 scripts/joint/spot_check_h5_schema.sbatch
#SBATCH --job-name=jspot_h5
#SBATCH --output=/path/to/scratch/ariadne/joint_test/%x_%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=01:00:00
#SBATCH --gpus=rtx_2080_ti:1
set -euo pipefail
source ./setup_env.sh >/dev/null
export PYTHONPATH=.:${PYTHONPATH:-}
cd .
python -u scripts/joint/spot_check_h5_schema.py --datasets "${DATASETS:?}" --k "${K:-3}" \
  --out /path/to/scratch/ariadne/joint_test/spot_h5_schema_${SLURM_JOB_ID}.json
