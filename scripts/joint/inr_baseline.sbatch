#!/bin/bash
# inr_baseline.py <mode> as its own job, from a code snapshot. The data are staged to node-local disk once
# (stage_to_local.sh): the test split (+ calib for meta / calibration fits), with the n32 PoU sidecars for the ariadne
# mode only (its live-leaf check compares against them; every n_max is then built live). Run-once guard: copies with
# the same ONCE dir exit at once (a failed run removes ONCE, so a resubmission resumes the resumable jsonl outputs).
#   SNAP=<snapshot> MODE=siren DATASETS=shift_pump OUT=<root> ONCE=<root>/once/<name> EXTRA="--rates n32 ..." \
#   sbatch --export=ALL --gpus=rtx_4090:1 --job-name=inr_<name> scripts/joint/inr_baseline.sbatch
#SBATCH --job-name=inr
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=120G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/inr_baseline/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${MODE:?MODE required}"; : "${DATASETS:?DATASETS required}"; : "${OUT:?OUT required}"
if [ -n "${ONCE:-}" ]; then
  mkdir -p "$(dirname "$ONCE")"
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy runs or ran; exiting"; exit 0; }
  echo "${SLURM_JOB_ID:-} $(hostname) $(date +%FT%T)" > "$ONCE/winner"
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-}
echo "[job] $MODE $DATASETS on $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
echo "[job] snapshot $SNAP ($(cat "$SNAP/SNAPSHOT_TIME" 2>/dev/null)), inr_baseline.py md5 $(md5sum "$SNAP/scripts/joint/inr_baseline.py" | cut -c1-32)"
T0=$(date +%s)
SPLITS=${SPLITS:-test}
if [ "$MODE" = ariadne ]; then POUARG="--pou-strict --pou-n-max 32"; else POUARG="--no-pou"; fi
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits "$SPLITS" \
              $POUARG --budget-gb 110) || {
  echo "[job] staging FAILED"; [ -z "${ONCE:-}" ] || rm -rf "$ONCE"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
echo "[job] staged $SPLITS in $(( $(date +%s) - T0 )) s"
cd "$SNAP"
if [ "$MODE" = ariadne ]; then EXTRA="--live-workers ${SLURM_CPUS_PER_TASK:-8} ${EXTRA:-}"; fi
python scripts/joint/inr_baseline.py "$MODE" --datasets "$DATASETS" --out "$OUT" --joint-root "$JOINT_LOCAL" ${EXTRA:-}
rc=$?
echo "[job] exit $rc, total $(( $(date +%s) - T0 )) s"
if [ -n "${ONCE:-}" ]; then if [ $rc -ne 0 ]; then rm -rf "$ONCE"; else touch "$ONCE/DONE"; fi; fi
exit $rc
