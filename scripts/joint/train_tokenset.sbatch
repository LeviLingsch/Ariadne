#!/bin/bash
# Learned-token-set baseline training job (BASELINE_DESIGN.md section 5). Runs from a code snapshot.
#   SNAP=$(bash scripts/joint/snapshot_code.sh TokenSet_<run>)
#   SNAP=$SNAP RUN=TokenSet_<run> EXTRA="--decoder local --lr 3e-4 --stop-at 20000" sbatch --export=ALL \
#     --job-name=TokenSet_<run> --output=$SCRATCH/ariadne/joint_runs/TokenSet_<run>/train_%j.out scripts/joint/train_tokenset.sbatch
# Env: SNAP RUN EXTRA (more train_tokenset.py args) OUT (default the AE dir). Resubmit / chain with afterany: --resume auto.
# Optional: ONCE=<dir> run-once guard for raced copies of one chain link (mkdir; the second copy to start exits 0);
#   BUDGET_GB staging budget (default 300). A link whose $OUT/ckpt_final.pt exists exits 0 at once.
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6G
#SBATCH --tmp=400G
#SBATCH --time=24:00:00
#SBATCH --exclude=node-0
set -uo pipefail
: "${SNAP:?SNAP (code snapshot) required}"; : "${RUN:?RUN required}"
OUT=${OUT:-/path/to/work/ariadne/AE/$RUN}
[ -e "$OUT/ckpt_final.pt" ] && { echo "[job] $OUT/ckpt_final.pt exists: run finished; exiting"; exit 0; }
if [ -n "${ONCE:-}" ]; then
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy of this link started; exiting"; exit 0; }
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-} JOINT_CODE_SNAPSHOT=$SNAP
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)); snapshot $SNAP ($(cat $SNAP/SNAPSHOT_TIME))"
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets role:train --splits train,val \
              --pou-strict --pou-n-max 16,32,64 --budget-gb "${BUDGET_GB:-300}") || { echo "[job] staging FAILED"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
echo "[job] staged to $JOINT_LOCAL in $(( $(date +%s) - T0 )) s ($(du -sh $JOINT_LOCAL | cut -f1))"
cd "$SNAP"
python scripts/joint/train_tokenset.py --joint-root "$JOINT_LOCAL" --out "$OUT" --resume auto --max-wall-hours 23.3 ${EXTRA:-}
rc=$?
echo "[job] exit $rc after $(( $(date +%s) - T0 )) s"
exit $rc
