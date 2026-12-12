#!/bin/bash
# Joint (unified) tokenizer training job (JOINT_TRAINER_DESIGN.md sections 8, 10, 13, 14). Runs from a code snapshot.
#   SNAP=$(bash scripts/joint/snapshot_code.sh Joint_check_v1)
#   SNAP=$SNAP RUN=Joint_check_v1 DATASETS=riemann2d,shear3d,cone2d,nasa_crm,team7_cc STOP_AT=30000 \
#   sbatch --export=ALL --job-name=Joint_check_v1 --tmp=150G --time=04:00:00 \
#     --output=$SCRATCH/ariadne/joint_runs/Joint_check_v1/train_%j.out scripts/joint/train_joint.sbatch
#   (variables go through the environment + --export=ALL: --export=VAR=a,b would split the comma list)
# Env: SNAP RUN DATASETS (registry selector; role:train = full run) STEPS (horizon, 200000) STOP_AT PHASE_A (10000)
#      OUT (default the AE dir) EXTRA (more train_joint.py args). Resubmit / chain with --dependency=afterany: --resume auto.
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6G
#SBATCH --tmp=150G
#SBATCH --time=04:00:00
set -uo pipefail
: "${SNAP:?SNAP (code snapshot) required}"; : "${RUN:?RUN required}"; : "${DATASETS:?DATASETS required}"
STEPS=${STEPS:-200000}; PHASE_A=${PHASE_A:-10000}
OUT=${OUT:-/path/to/home/ariadne/AE/$RUN}
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:$PYTHONPATH JOINT_CODE_SNAPSHOT=$SNAP
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)); snapshot $SNAP ($(cat $SNAP/SNAPSHOT_TIME))"
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits train,val \
              --pou-strict --pou-n-max 16,32,64 --budget-gb 300) || { echo "[job] staging FAILED"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
echo "[job] staged to $JOINT_LOCAL in $(( $(date +%s) - T0 )) s ($(du -sh $JOINT_LOCAL | cut -f1))"
cd "$SNAP"
python scripts/joint/train_joint.py --datasets "$DATASETS" --joint-root "$JOINT_LOCAL" --out "$OUT" --steps "$STEPS" \
  --phase-a-steps "$PHASE_A" ${STOP_AT:+--stop-at $STOP_AT} --resume auto ${EXTRA:-}
rc=$?
echo "[job] exit $rc after $(( $(date +%s) - T0 )) s"
exit $rc     # non-zero (crash, non-finite loss, stopped before --stop-at) -> an afterok-chained eval does not start
