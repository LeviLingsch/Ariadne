#!/bin/bash
# inr_mhd256.py as its own job, from a code snapshot: the MHD_256 snapshot (.h5, 448 MiB) and codec.json are copied to
# node-local disk once. Run-once guard as inr_baseline.sbatch (a failed run removes ONCE; the jsonl output resumes).
#   SNAP=<snapshot> DATA=<test.h5> CODEC=<codec.json> OUT=<jsonl> ONCE=<dir> EXTRA="--rates b4,b8 ..." \
#   sbatch --export=ALL --gpus=rtx_pro_6000:1 --job-name=inr_mhd256_<name> scripts/joint/inr_mhd256.sbatch
#SBATCH --job-name=inr_mhd256
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=8G
#SBATCH --time=03:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/inr_baseline/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${DATA:?DATA required}"; : "${CODEC:?CODEC required}"; : "${OUT:?OUT required}"
if [ -n "${ONCE:-}" ]; then
  mkdir -p "$(dirname "$ONCE")"
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy runs or ran; exiting"; exit 0; }
  echo "${SLURM_JOB_ID:-} $(hostname) $(date +%FT%T)" > "$ONCE/winner"
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-}
echo "[job] inr_mhd256 on $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
T0=$(date +%s)
LOC=${TMPDIR:-/tmp}/inr_mhd256
mkdir -p "$LOC" && cp "$DATA" "$CODEC" "$LOC/" || { echo "[job] staging FAILED"; [ -z "${ONCE:-}" ] || rm -rf "$ONCE"; exit 1; }
echo "[job] staged in $(( $(date +%s) - T0 )) s"
cd "$SNAP"
python scripts/joint/inr_mhd256.py --data "$LOC/$(basename "$DATA")" --codec "$LOC/$(basename "$CODEC")" --out "$OUT" ${EXTRA:-}
rc=$?
echo "[job] exit $rc, total $(( $(date +%s) - T0 )) s"
if [ -n "${ONCE:-}" ]; then if [ $rc -ne 0 ]; then rm -rf "$ONCE"; else touch "$ONCE/DONE"; fi; fi
exit $rc
