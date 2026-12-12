#!/bin/bash
#SBATCH --job-name=tok_speed
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/scratch/ariadne/speed_bench/logs/%x_%j.out
#SBATCH --error=/path/to/scratch/ariadne/speed_bench/logs/%x_%j.err
# Encode/decode speed benchmark, GNN vs conv tokenizers (scripts/joint/bench_tokenizer_speed.py).
# usage: sbatch --job-name=tok_speed_<tag> run_speed_bench.sbatch <bench args...>
set -eo pipefail
source ./setup_env.sh
export PYTHONPATH=.:$PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd .
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv
echo "node $SLURMD_NODENAME  cpus $SLURM_CPUS_PER_TASK"
python -u scripts/joint/bench_tokenizer_speed.py "$@"
