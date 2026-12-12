#!/bin/bash
#SBATCH --job-name=tokspeed_v2
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/scratch/ariadne/speed_bench/v2/logs/%x_%j.out
#SBATCH --error=/path/to/scratch/ariadne/speed_bench/v2/logs/%x_%j.err
# Speed benchmark v2 (scripts/joint/bench_speed_v2.py): every cross-model row from this ONE job on ONE node.
set -eo pipefail
source ./setup_env.sh
export PYTHONPATH=.:$PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd .
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit --format=csv
echo "node $SLURMD_NODENAME  cpus $SLURM_CPUS_PER_TASK  job $SLURM_JOB_ID  start $(date)"
python -u scripts/joint/bench_speed_v2.py "$@"
echo "end $(date)"
