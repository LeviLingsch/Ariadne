#!/bin/bash
# inr_neurcomp.py as its own job, from a code snapshot: the datasets' test split staged to node-local disk once (or the
# MHD_256 snapshot copied there); the neurcomp checkout and its extra packages (scikit-learn, pyevtk: a private
# --target dir, not the shared venv) on PYTHONPATH. Run-once guard as inr_baseline.sbatch.
#   SNAP=<snapshot> OUT=<root> ONCE=<dir> [DATASETS=well_mhd64 | MHD256=<test.h5>] EXTRA="--rates blk2 ..." \
#   sbatch --export=ALL --gpus=rtx_4090:1 --job-name=inr_nc_<name> scripts/joint/inr_neurcomp.sbatch
#SBATCH --job-name=inr_nc
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=40G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/inr_baseline/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${OUT:?OUT required}"
if [ -n "${ONCE:-}" ]; then
  mkdir -p "$(dirname "$ONCE")"
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy runs or ran; exiting"; exit 0; }
  echo "${SLURM_JOB_ID:-} $(hostname) $(date +%FT%T)" > "$ONCE/winner"
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
PKGS=/path/to/scratch/ariadne/inr_baseline/pkgs_neurcomp
export PYTHONPATH=$SNAP:$PKGS:${PYTHONPATH:-} OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "[job] neurcomp ${DATASETS:-} ${MHD256:-} on $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
T0=$(date +%s)
ARGS=""
if [ -n "${DATASETS:-}" ]; then
  JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits "${SPLITS:-test}" \
                --no-pou --budget-gb 30) || { echo "[job] staging FAILED"; [ -z "${ONCE:-}" ] || rm -rf "$ONCE"; exit 1; }
  ARGS="--datasets $DATASETS --joint-root $JOINT_LOCAL"
fi
if [ -n "${MHD256:-}" ]; then
  mkdir -p "$TMPDIR/mhd256" && cp "$MHD256" "$TMPDIR/mhd256/" || exit 1
  ARGS="$ARGS --mhd256 $TMPDIR/mhd256/$(basename "$MHD256")"
fi
echo "[job] staged in $(( $(date +%s) - T0 )) s"
cd "$SNAP"
python scripts/joint/inr_neurcomp.py $ARGS --out "$OUT" ${EXTRA:-}
rc=$?
echo "[job] exit $rc, total $(( $(date +%s) - T0 )) s"
if [ -n "${ONCE:-}" ]; then if [ $rc -ne 0 ]; then rm -rf "$ONCE"; else touch "$ONCE/DONE"; fi; fi
exit $rc
