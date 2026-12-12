#!/bin/bash
# Raw downloads of the shape corpus (scripts/joint/shapes_download.sh). Network bound; a token GPU because the CPU
# partition queues ~10 h longer (19 Oct 2026). Compute nodes reach the internet through the eth_proxy module.
#   sbatch --export=ALL scripts/joint/shapes_download.sbatch
#SBATCH --job-name=shapes_dl
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=2G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/shapes/logs/shapes_dl_%j.out
set -euo pipefail
module load stack/2024-06 eth_proxy
echo "[job] $SLURM_JOB_ID on $(hostname)"
bash ./scripts/joint/shapes_download.sh
