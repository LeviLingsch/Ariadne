#!/bin/bash
# eval_joint.py as its own job, from the training run's code snapshot (JOINT_TRAINER_DESIGN.md section 11).
#   check run (afterok on the training job), both checkpoints:
#   SNAP=$SNAP CKPTS="$AE/Joint_check_v1/ckpt_step20000.pt $AE/Joint_check_v1/ckpt_step30000.pt" \
#   DATASETS=riemann2d,shear3d,cone2d,nasa_crm,team7_cc OUTROOT=renders/joint_eval_check/Joint_check_v1 \
#   EXTRA="--max-items 64 --token-agreement" sbatch --export=ALL --dependency=afterok:$J scripts/joint/eval_joint.sbatch
#   final full run: CKPTS=$AE/Joint_v1/ckpt_final.pt DATASETS=all OUTDIR=renders/joint_eval EXTRA="--allow-final --report"
# OUTROOT/<ckpt stem> per checkpoint (or OUTDIR for a single checkpoint); relative paths are under the LIVE repo.
#SBATCH --job-name=joint_eval
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=150G
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/scratch/ariadne/joint_runs/eval_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${CKPTS:?CKPTS required}"; : "${DATASETS:?DATASETS required}"
LIVE=.
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:$PYTHONPATH
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits test,calib \
              --pou-strict --pou-n-max ${POU_NMAX:-24,32} --budget-gb 150) || { echo "[job] staging FAILED"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
echo "[job] staged test/calib in $(( $(date +%s) - T0 )) s"
cd "$SNAP"
for C in $CKPTS; do
  if [ -n "${OUTDIR:-}" ]; then O=$OUTDIR; else O=${OUTROOT:?OUTROOT or OUTDIR}/$(basename "$C" .pt | sed 's/ckpt_//'); fi
  case "$O" in /*) ;; *) O=$LIVE/$O;; esac
  echo "[job] eval $C -> $O"
  if [ ! -f "$C" ]; then echo "[job] checkpoint $C missing"; exit 2; fi
  python scripts/joint/eval_joint.py --ckpt "$C" --datasets "$DATASETS" --out "$O" --joint-root "$JOINT_LOCAL" ${EXTRA:-}
  rc=$?
  echo "[job] exit $rc"
  if [ $rc -ne 0 ]; then echo "[job] eval of $C FAILED: stopping"; exit $rc; fi
done
echo "[job] total $(( $(date +%s) - T0 )) s"
exit 0
