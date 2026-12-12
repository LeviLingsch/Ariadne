#!/bin/bash
# Zero-shot geometry compression with Ariadne (scripts/joint/geometry_codec.py) on surface items, one GPU.
#   SNAP=$(bash scripts/joint/snapshot_code.sh geometry_codec) \
#   SNAP=$SNAP RUNS="nasa_crm:22 drivaernet:76 superwing:507" OUT=$SCRATCH/ariadne/geometry_codec \
#       sbatch --export=ALL scripts/joint/geometry_codec.sbatch
#SBATCH --job-name=geom_codec
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/scratch/ariadne/geometry_codec/geom_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${RUNS:?}"; : "${OUT:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP"
for r in $RUNS; do
  python scripts/joint/geometry_codec.py --dataset "${r%%:*}" --item "${r##*:}" --out "$OUT" ${EXTRA:-}
done
echo "[job] done"
