#!/bin/bash
# Source-mesh normals of the height-field fine-tune's train / val items (scripts/joint/heightfield_normals_cache.py).
# I/O bound; a token GPU because the CPU partition queues far longer.
#   SNAP=$(bash scripts/joint/snapshot_code.sh hfari) SNAP=$SNAP sbatch --export=ALL scripts/joint/heightfield_normals_cache.sbatch
#SBATCH --job-name=hfari_normals
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/heightfield_ariadne/logs/hfari_normals_%j.out
set -euo pipefail
: "${SNAP:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
echo "[job] $SLURM_JOB_ID on $(hostname); snapshot $SNAP"
python scripts/joint/heightfield_normals_cache.py --datasets superwing,drivaernet --splits val,train --workers 16 \
  --out "${OUT:-/path/to/scratch/ariadne/heightfield_ariadne/normals}"
echo "[job] done"
