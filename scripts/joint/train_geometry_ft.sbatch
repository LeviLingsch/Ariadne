#!/bin/bash
# Geometry fine-tune of Ariadne (scripts/joint/train_geometry_ft.py), one GPU. Stages the train + val shards of the
# surface datasets (no PoU sidecars: the geometry windows compute their own pairs) to node-local disk once.
#   SNAP=$(bash scripts/joint/snapshot_code.sh geomft) \
#   SNAP=$SNAP OUT=$AE/Ariadne_geomft_geo ARGS="--geo-weight 1" sbatch --export=ALL scripts/joint/train_geometry_ft.sbatch
#SBATCH --job-name=geomft
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6G
#SBATCH --tmp=80G
#SBATCH --time=12:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/geometry_ft/logs/geomft_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${OUT:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP; out $OUT"
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets drivaernet,superwing,nasa_crm \
              --splits train,val --no-pou --budget-gb 60 --jobs 3) || exit 1
export JOINT_LOCAL
if [ -n "${PRE:-}" ]; then eval "$PRE"; fi
python scripts/joint/train_geometry_ft.py --joint-root "$JOINT_LOCAL" --out "$OUT" ${ARGS:-}
echo "[job] done"
