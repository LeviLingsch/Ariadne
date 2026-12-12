#!/bin/bash
# GPU smoke of the joint trainer (JOINT_TRAINER_DESIGN.md section 12): the check-run datasets, S_A = $SA (300), $STOP1 (450)
# steps, then a RESUME to $STOP2 (600) (checkpoint / resume), the forced worst-case micro-batches (--probe-worst), and a small
# eval_joint --prior-only (to $SCRATCH, never renders/joint_eval).
#   SNAP=$(bash scripts/joint/snapshot_code.sh joint_smoke_...)
#   SNAP=$SNAP RUNDIR=$SCRATCH/ariadne/joint_runs/Joint_smoke_v1 sbatch --export=ALL scripts/joint/smoke_joint.sbatch
#SBATCH --job-name=joint_smoke
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6G
#SBATCH --tmp=150G
#SBATCH --time=01:30:00
#SBATCH --output=/path/to/scratch/ariadne/joint_runs/smoke_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${RUNDIR:?RUNDIR required}"
DATASETS=${DATASETS:-riemann2d,shear3d,cone2d,nasa_crm,team7_cc}
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:$PYTHONPATH JOINT_CODE_SNAPSHOT=$SNAP
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)); snapshot $SNAP"
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits train,val \
              --pou-strict --pou-n-max 16,32,64 --budget-gb 300) || { echo "[job] staging FAILED"; exit 1; }
T1=$(date +%s); echo "[job] staged train+val to $JOINT_LOCAL in $((T1 - T0)) s ($(du -sh $JOINT_LOCAL | cut -f1))"
export JOINT_LOCAL JOINT_POU_STRICT=1
cd "$SNAP"
SA=${SA:-300}; STOP1=${STOP1:-450}; STOP2=${STOP2:-600}; WARM=${WARM:-100}; VALE=${VALE:-300}; LOGE=${LOGE:-25}
COMMON=(--datasets "$DATASETS" --joint-root "$JOINT_LOCAL" --out "$RUNDIR" --steps 200000 --phase-a-steps "$SA" --warmup "$WARM"
        --log-every "$LOGE" --collapse-every 50 --val-every "$VALE" --msg-every "$STOP1" --ckpt-every 150 --keep-every "$SA"
        --resume auto)
RC=0
python scripts/joint/train_joint.py "${COMMON[@]}" --stop-at "$STOP1" --probe-worst; rc=$?; echo "[job] run 1 exit $rc"; [ $rc -ne 0 ] && RC=$rc
python scripts/joint/train_joint.py "${COMMON[@]}" --stop-at "$STOP2"; rc=$?; echo "[job] run 2 (resume) exit $rc"; [ $rc -ne 0 ] && RC=$rc
T2=$(date +%s); echo "[job] training runs took $((T2 - T1)) s"
ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits test --pou-strict \
  --pou-n-max 24,32 --budget-gb 300 >/dev/null || { echo "[job] test staging FAILED"; exit 1; }
T3=$(date +%s); echo "[job] staged test in $((T3 - T2)) s"
python scripts/joint/eval_joint.py --ckpt "$RUNDIR/ckpt_final.pt" --datasets "$DATASETS" --out "$RUNDIR/eval_smoke" \
  --joint-root "$JOINT_LOCAL" --prior-only --max-items 2 --token-agreement; rc=$?; echo "[job] eval exit $rc"; [ $rc -ne 0 ] && RC=$rc
echo "[job] eval took $(( $(date +%s) - T3 )) s; total $(( $(date +%s) - T0 )) s"
exit $RC
