#!/bin/bash
# Signed level-set (route As) fine-tune of Ariadne (scripts/joint/train_levelset_ft.py), one GPU. Stages the train + val
# shards of the --datasets (default DrivAerNet++; no PoU sidecars) and their source-normal cache
# (heightfield_normals_cache.py) to node-local disk once.
#   SNAP=$(bash scripts/joint/snapshot_code.sh lsft) \
#   SNAP=$SNAP OUT=$AE/Ariadne_lsft_k3 ARGS="--k 3" sbatch --export=ALL scripts/joint/train_levelset_ft.sbatch
# ONCE=<dir> (optional): the same run submitted on several GPU types; the first copy to start creates <dir> and runs.
#SBATCH --job-name=lsft
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6G
#SBATCH --tmp=80G
#SBATCH --time=06:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_ft/logs/lsft_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${OUT:?}"
if [ -n "${ONCE:-}" ]; then
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy of this run started; exiting"; exit 0; }
fi
DSETS=${DSETS:-drivaernet}
NORMALS=${NORMALS:-/path/to/scratch/ariadne/heightfield_ariadne/normals}
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP; out $OUT"
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DSETS" \
              --splits train,val --no-pou --budget-gb 60 --jobs 2) || exit 1
NORMALS_LOCAL=$TMPDIR/ls_normals
mkdir -p "$NORMALS_LOCAL"
T0=$(date +%s)
for d in ${DSETS//,/ }; do rsync -a "$NORMALS/${d}_"* "$NORMALS_LOCAL/"; done
echo "[job] normals staged in $(( $(date +%s) - T0 )) s: $(du -sh "$NORMALS_LOCAL" | cut -f1)"
export JOINT_LOCAL NORMALS_LOCAL
python scripts/joint/train_levelset_ft.py --joint-root "$JOINT_LOCAL" --normals "$NORMALS_LOCAL" --out "$OUT" \
  --datasets "$(echo "$DSETS" | sed 's/,/:1,/g'):1" ${ARGS:-}
echo "[job] done"
