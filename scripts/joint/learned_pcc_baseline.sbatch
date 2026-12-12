#!/bin/bash
# SparsePCGC (learned point-cloud codec, pretrained) on the geometry_rd_public items, from a code snapshot:
#   1. export (blackwell_venv): the items voxelised at D0 + rel -> $TMPDIR/inp
#   2. code   (blackwell_venv, python -I): sparsepcgc_code.py (SparsePCGC re-implemented, published weights)
#             -> $L/coded (encode + decode, bits, times); torchac from $L/pydeps, its JIT build in $L/torch_extensions_bw
#   3. score  (blackwell_venv): geometry_rd_public.score of the decoded voxel centres -> $L/rows
# The datasets' test splits are staged to node-local disk once (stage_to_local.sh --no-pou), as geometry_rd_public.sbatch.
#   SNAP=$(bash scripts/joint/snapshot_code.sh learned_pcc) DATASETS=abc RUNS=abc:24 ONCE=<dir> \
#   sbatch --gpus=rtx_4090:1 --time=4:00:00 --job-name=lpcc_abc --export=ALL scripts/joint/learned_pcc_baseline.sbatch
#SBATCH --job-name=lpcc
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=40G
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/learned_pcc/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${RUNS:?RUNS required}"
L=/path/to/scratch/ariadne/learned_pcc
if [ -n "${ONCE:-}" ]; then mkdir "$ONCE" 2>/dev/null || { echo "[job] another copy started; exiting"; exit 0; }; fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
export TORCH_EXTENSIONS_DIR=$L/torch_extensions_bw PIP_CACHE_DIR=$L/pip_cache   # never the (full) home directory
module load stack/2025-06 gcc/12.2.0 >/dev/null 2>&1; export CXX=g++ PATH=$L/pydeps/bin:$PATH  # torchac's JIT build
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)); snapshot $SNAP; runs $RUNS"
T0=$(date +%s)
if [ -n "${DATASETS:-}" ]; then
  if J=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits test --no-pou \
         --budget-gb 30); then
    export JOINT_ROOT=$J
    echo "[job] staged $DATASETS test to $J in $(( $(date +%s) - T0 )) s"
  else
    echo "[job] staging failed; reading from Lustre"
  fi
fi
cd "$SNAP"
INP=$TMPDIR/inp
python scripts/joint/learned_pcc_baseline.py export --runs "$RUNS" --rel="${REL:--4,-3,-2,-1,0,1,2}" --inp "$INP" || exit 1
echo "[job] export done after $(( $(date +%s) - T0 )) s"
python -I scripts/joint/sparsepcgc_code.py --ckpts "${CKPTS:-$L/weights_sparsepcgc/ckpts}" --pydeps $L/pydeps --inp "$INP" \
  --out "${CODED:-$L/coded}" --modes "${MODES:-lossless,sr1,sr2,sr3,ae,ae_sr1,ae_sr2}" --rel="${REL:--4,-3,-2,-1,0,1,2}" --rho "${RHO:-1}" \
  || exit 1
echo "[job] coding done after $(( $(date +%s) - T0 )) s"
python scripts/joint/learned_pcc_baseline.py score --runs "$RUNS" --coded "${CODED:-$L/coded}" --out "${ROWS:-$L/rows}" \
  --name "${METHOD:-SparsePCGC}"
rc=$?
echo "[job] exit $rc after $(( $(date +%s) - T0 )) s"
exit $rc
