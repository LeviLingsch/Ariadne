#!/bin/bash
# One (dataset, split) of scripts/joint/cnn_matched_eval.py per array task, with the public CNNs ($AE/CNN_pub_{m}) and
# the final Ariadne run's FieldCodec records (public-data redo, 26 Oct 2026). TASKS: lines "dataset split max_items"
# (0 = the full split). The split is staged to node-local disk once. ONCE: run-once root, one dir per array index, so
# the same array can race on several GPU types (later copies of an index exit at once).
#   SNAP=<snapshot> TASKS=<file> OUT=renders/cnn_matched_public ONCE=<dir> \
#   sbatch --array=0-10 --gpus=rtx_4090:1 --export=ALL scripts/joint/cnn_public_eval.sbatch
#SBATCH --job-name=cnnpubev
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=12G
#SBATCH --tmp=150G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/cnn_public/logs/%x_%A_%a.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${TASKS:?TASKS required}"; : "${OUT:?OUT required}"
read -r DS SPLIT MAXI < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
if [ -n "${ONCE:-}" ]; then
  mkdir -p "$ONCE"
  mkdir "$ONCE/$SLURM_ARRAY_TASK_ID" 2>/dev/null || { echo "[job] task $SLURM_ARRAY_TASK_ID ran elsewhere; exiting"; exit 0; }
  echo "${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID $DS $SPLIT" > "$ONCE/$SLURM_ARRAY_TASK_ID/job"
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-}
echo "[job] task $SLURM_ARRAY_TASK_ID: $DS $SPLIT max $MAXI on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DS" --splits "$SPLIT" \
              --no-pou | tail -1) || { echo "[job] staging FAILED"; exit 1; }
echo "[job] staged in $(( $(date +%s) - T0 )) s"
MAXARG=""; [ "$MAXI" != "0" ] && MAXARG="--max-items $MAXI"
cd "$SNAP"
python scripts/joint/cnn_matched_eval.py run --dataset "$DS" --split "$SPLIT" --joint-root "$JOINT_LOCAL" --out "$OUT" \
    --ft-pattern '/path/to/work/ariadne/AE/CNN_pub_{m}/best.pt' \
    --ariadne-config /path/to/work/ariadne/AE/Ariadne_public_fields_geo/config.json $MAXARG
rc=$?
echo "[job] exit $rc after $(( $(date +%s) - T0 )) s"
exit $rc
