#!/bin/bash
# Validation + token-count measurement for the vtu family (waverider): 20 cases, n_max {8,16,32,48,64} on the
# 262,144-node subsets, full-resolution token counts on 4 cases, and a bit-identity check against vtk's reader.
#   sbatch scripts/joint/inspect_vtu.sbatch
#SBATCH --job-name=jinsp_vtu
#SBATCH --output=/path/to/scratch/ariadne/joint_inspect/vtu/%x_%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=12G
#SBATCH --time=02:00:00
#SBATCH --gpus=rtx_2080_ti:1
set -euo pipefail
source ./setup_env.sh >/dev/null
export PYTHONPATH=.:${PYTHONPATH:-}
export OMP_NUM_THREADS=4
OUT=/path/to/scratch/ariadne/joint_inspect/vtu
echo "[$(date)] $(hostname)"
python -u -m ariadne.joint.converters.vtu inspect --dataset waverider --n 20 --nmax 8,16,32,48,64 \
  --full-tokens 4 --vtk-check --out $OUT/waverider.json
echo "[$(date)] done"
