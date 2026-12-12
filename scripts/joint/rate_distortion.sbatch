#!/bin/bash
# rate_distortion.py compute / calib as its own job, from a code snapshot. The data are staged to node-local disk once
# (stage_to_local.sh): compute stages the test split with the PoU sidecars of n8/16/32/64 (n32 also serves the live-leaf
# check of an uncached n_max), calib the validation split with n16/32/64. Race GPU types: submit copies with the same
# ONCE dir (later copies exit; a failed run removes ONCE, so a pending copy or a resubmission resumes it).
#   SNAP=<snapshot> MODE=compute DATASETS=drivaernet OUT=<root> ONCE=<root>/once/<name> \
#   EXTRA="--n-max 8,16 --ranges <root>/sq_ranges.json" \
#   sbatch --export=ALL --gpus=rtx_4090:1 --nice=50 --job-name=rd_<name> scripts/joint/rate_distortion.sbatch
#SBATCH --job-name=ratedist
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=150G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/rate_distortion/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${DATASETS:?DATASETS required}"; : "${OUT:?OUT required}"
MODE=${MODE:-compute}
if [ -n "${ONCE:-}" ]; then
  mkdir -p "$(dirname "$ONCE")"
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy runs or ran; exiting"; exit 0; }
  echo "${SLURM_JOB_ID:-} $(hostname) $(date +%FT%T)" > "$ONCE/winner"
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-}
echo "[job] $MODE $DATASETS on $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
T0=$(date +%s)
if [ "$MODE" = calib ]; then SPLITS=val; PN=${POU_NMAX:-16,32,64}; else SPLITS=test; PN=${POU_NMAX:-8,16,32,64}; fi
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits $SPLITS \
              --pou-strict --pou-n-max "$PN" --budget-gb 150) || {
  echo "[job] staging FAILED"; [ -z "${ONCE:-}" ] || rm -rf "$ONCE"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
echo "[job] staged $SPLITS in $(( $(date +%s) - T0 )) s"
cd "$SNAP"
python scripts/joint/rate_distortion.py "$MODE" --datasets "$DATASETS" --out "$OUT" --joint-root "$JOINT_LOCAL" \
    --live-workers "${SLURM_CPUS_PER_TASK:-8}" ${EXTRA:-}
rc=$?
echo "[job] exit $rc, total $(( $(date +%s) - T0 )) s"
if [ -n "${ONCE:-}" ]; then if [ $rc -ne 0 ]; then rm -rf "$ONCE"; else touch "$ONCE/DONE"; fi; fi
exit $rc
