#!/bin/bash
# Height-field fine-tune of Ariadne (scripts/joint/train_heightfield_ft.py), one GPU. Stages the train + val shards of
# SuperWing / DrivAerNet++ (no PoU sidecars) and their source-normal cache (heightfield_normals_cache.py) to node-local
# disk once.
#   SNAP=$(bash scripts/joint/snapshot_code.sh hfft) \
#   SNAP=$SNAP OUT=$AE/Ariadne_hfft ARGS="--steps 12000" sbatch --export=ALL scripts/joint/train_heightfield_ft.sbatch
#SBATCH --job-name=hfft
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6G
#SBATCH --tmp=80G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/heightfield_ariadne/logs/hfft_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${OUT:?}"
# ONCE=<dir> (optional): the same run submitted on several GPU types; the first copy to start creates <dir> (atomic
# mkdir) and runs, later copies exit at once.
if [ -n "${ONCE:-}" ]; then
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy of this run started; exiting"; exit 0; }
fi
NORMALS=${NORMALS:-/path/to/scratch/ariadne/heightfield_ariadne/normals}
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP; out $OUT"
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets drivaernet,superwing \
              --splits train,val --no-pou --budget-gb 60 --jobs 2) || exit 1
NORMALS_LOCAL=$TMPDIR/hf_normals
mkdir -p "$NORMALS_LOCAL"
T0=$(date +%s)
rsync -a "$NORMALS/" "$NORMALS_LOCAL/"
echo "[job] normals staged in $(( $(date +%s) - T0 )) s: $(du -sh "$NORMALS_LOCAL" | cut -f1)"
export JOINT_LOCAL NORMALS_LOCAL
python scripts/joint/train_heightfield_ft.py --joint-root "$JOINT_LOCAL" --normals "$NORMALS_LOCAL" --out "$OUT" ${ARGS:-}
echo "[job] done"
