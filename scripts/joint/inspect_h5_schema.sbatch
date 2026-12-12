#!/bin/bash
# Validation + token-count measurement for the h5_schema family (one dataset per array task).
#   sbatch --array=0-6%7 scripts/joint/inspect_h5_schema.sbatch
#SBATCH --job-name=jinsp_h5
#SBATCH --output=/path/to/scratch/ariadne/joint_inspect/h5_schema/%x_%A_%a.out
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=03:00:00
#SBATCH --gpus=rtx_2080_ti:1
set -euo pipefail
source ./setup_env.sh >/dev/null
export PYTHONPATH=.:${PYTHONPATH:-}
export OMP_NUM_THREADS=4
DS=(nasa_crm naca2412 drivaernet superwing shift_pump team7_cc team13_cc)
D=${DS[${SLURM_ARRAY_TASK_ID:-0}]}
OUT=/path/to/scratch/ariadne/joint_inspect/h5_schema
echo "[$(date)] $(hostname) $D"
if [ "$D" = superwing ] && [ ! -f ./ariadne/joint/index/superwing/attrs.json.gz ]; then
  python -u -m ariadne.joint.converters.h5_schema index --dataset superwing
fi
NMAX=16,32,48
case "$D" in team7_cc|team13_cc) NMAX=8,16,32,48;; esac
python -u -m ariadne.joint.converters.h5_schema inspect --dataset "$D" --n 20 --nmax $NMAX --out $OUT/$D.json
echo "[$(date)] done"
