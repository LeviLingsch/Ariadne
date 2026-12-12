#!/bin/bash
# Round-trip test of the h5_schema family on a compute node:
#   sbatch --export=ALL,DATASETS=nasa_crm:naca2412 scripts/joint/test_h5_schema.sbatch   (":" separated: sbatch --export splits on ",")
#SBATCH --job-name=jtest_h5
#SBATCH --output=/path/to/scratch/ariadne/joint_test/%x_%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=02:00:00
#SBATCH --gpus=rtx_2080_ti:1
set -euo pipefail
source ./setup_env.sh >/dev/null
export PYTHONPATH=.:${PYTHONPATH:-}
export OMP_NUM_THREADS=4
cd .
python -u scripts/joint/test_h5_schema.py --datasets "${DATASETS//:/,}" --per-split "${PER_SPLIT:-2}" --phases "${PHASES:-2}" \
  --out /path/to/scratch/ariadne/joint_test/h5_schema_test_${SLURM_JOB_ID}.json
