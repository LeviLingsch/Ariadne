#!/bin/bash
# Round-trip test of the vtu family (waverider) on a compute node:   sbatch scripts/joint/test_vtu.sbatch
#SBATCH --job-name=jtest_vtu
#SBATCH --output=/path/to/scratch/ariadne/joint_test/%x_%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=01:00:00
#SBATCH --gpus=rtx_2080_ti:1
set -euo pipefail
source ./setup_env.sh >/dev/null
export PYTHONPATH=.:${PYTHONPATH:-}
export OMP_NUM_THREADS=4
cd .
python -u scripts/joint/test_vtu.py --per-split "${PER_SPLIT:-1}" \
  --out /path/to/scratch/ariadne/joint_test/vtu_test_${SLURM_JOB_ID}.json
