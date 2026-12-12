#!/bin/bash
# GAOT-AE baseline on one point dataset (scripts/joint/train_gaot_ae.py), one GPU: stages the dataset's train + val +
# test shards (no PoU sidecars) to node-local disk once, trains, then evaluates best.pt on the whole test split.
#   SNAP=$(bash scripts/joint/snapshot_code.sh GAOT_AE_v1)      # + GAOT code and the frozen inputs, see submit_gaot_ae.sh
#   SNAP=$SNAP DATASET=superwing ARM=vq OUT=$AE/GAOT_AE/superwing_vq EVAL_OUT=$SNAP_RENDERS ARGS="--steps 60000" \
#     sbatch --export=ALL scripts/joint/train_gaot_ae.sbatch
#SBATCH --job-name=gaot_ae
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=120G
#SBATCH --time=24:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/gaot_ae/logs/gaot_ae_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${DATASET:?}"; : "${ARM:?}"; : "${OUT:?}"
# ONCE=<dir> (optional): the same run submitted on several GPU types; the first copy to start creates <dir> (atomic
# mkdir) and runs, later copies exit at once.
if [ -n "${ONCE:-}" ]; then
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy of this run started; exiting"; exit 0; }
fi
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP GAOT_SRC=$SNAP/GAOT
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP; $DATASET $ARM -> $OUT"
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASET" \
              --splits train,val,test --no-pou --budget-gb 100 --jobs 1) || exit 1
export JOINT_LOCAL
python scripts/joint/train_gaot_ae.py --dataset "$DATASET" --arm "$ARM" --out "$OUT" --joint-root "$JOINT_LOCAL" \
    --budget "$SNAP/gaot_ae_inputs/budget.json" --codecs "$SNAP/gaot_ae_inputs/codecs.json" \
    ${EVAL_OUT:+--eval-out "$EVAL_OUT"} ${ARGS:-}
echo "[job] done"
