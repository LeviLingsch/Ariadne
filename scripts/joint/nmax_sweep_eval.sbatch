#!/bin/bash
# One n_max of the point-dataset sweep (scripts/joint/nmax_sweep_eval.py eval = eval_joint.py, leaves built live where
# the shards do not cache that n_max) from a code snapshot. Stages test/calib once to $TMPDIR, plus the PoU sidecars of
# NMAX (when cached) and of n32 (the live-builder check compares against them). Resumable: datasets whose JSON exists
# in OUT are skipped. Race GPU types: submit the same NMAX several times with the same ONCE dir (later copies exit); a
# failed run removes ONCE, so a pending copy or a resubmission resumes it.
#   SNAP=$SNAP CKPT=$AE/Ariadne_public_fields_geo/ckpt_final.pt NMAX=24 DATASETS=awa2d_csin,... \
#   OUT=renders/nmax_sweep_public/n24 ONCE=$SCRATCH/ariadne/nmax_sweep_public/once/n24 \
#   sbatch --export=ALL --gpus=rtx_4090:1 --job-name=nmx_n24 scripts/joint/nmax_sweep_eval.sbatch
# OUT relative paths are under the LIVE repo. EXTRA: more eval_joint.py options (e.g. --max-items 64).
#SBATCH --job-name=nmax_sweep
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=150G
#SBATCH --time=08:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/nmax_sweep_public/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${CKPT:?CKPT required}"; : "${NMAX:?NMAX required}"; : "${DATASETS:?DATASETS required}"
: "${OUT:?OUT required}"
if [ -n "${ONCE:-}" ]; then
  mkdir -p "$(dirname "$ONCE")"
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy runs or ran; exiting"; exit 0; }
  echo "${SLURM_JOB_ID:-} $(hostname) $(date +%FT%T)" > "$ONCE/winner"
fi
LIVE=.
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-}
echo "[job] $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits test,calib \
              --pou-strict --pou-n-max "${POU_NMAX:-$NMAX,32}" --budget-gb 150) || {
  echo "[job] staging FAILED"; [ -z "${ONCE:-}" ] || rm -rf "$ONCE"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
echo "[job] staged test/calib in $(( $(date +%s) - T0 )) s"
case "$OUT" in /*) O=$OUT;; *) O=$LIVE/$OUT;; esac
cd "$SNAP"
python scripts/joint/nmax_sweep_eval.py eval --ckpt "$CKPT" --datasets "$DATASETS" --n-max "$NMAX" --out "$O" \
    --joint-root "$JOINT_LOCAL" --live-workers "${SLURM_CPUS_PER_TASK:-8}" --skip-done --per-item --no-crm-n24 ${EXTRA:-}
rc=$?
echo "[job] exit $rc, total $(( $(date +%s) - T0 )) s"
if [ -n "${ONCE:-}" ]; then if [ $rc -ne 0 ]; then rm -rf "$ONCE"; else touch "$ONCE/DONE"; fi; fi
exit $rc
