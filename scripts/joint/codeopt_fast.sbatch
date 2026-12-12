#!/bin/bash
# Fast optimized tokens on CFD surfaces / volumes (renders/codeopt_fast, 6 Nov 2026). One job = one dataset (or the
# profile of several), on the job's GPU (RTX 4090 for every timing run); data staged to node-local disk once (test +
# calib splits, the n_max 32 PoU sidecars), as inr_codeopt.sbatch.
#   MODE=profile  scripts/joint/codeopt_fast_profile.py on DATASETS (one item each) -> $OUT
#   MODE=cmd      run $CMD (a diagnostic script) in the snapshot with the data staged
#   MODE=variants for each name in VARIANTS, code_opt_eval.py compute with COMMON + the variant's flags from the
#                 variants file $VFILE (lines "<name> <flags...>") -> $OUT/<name>/<dataset>.jsonl
# Run-once guard as inr_codeopt.sbatch (ONCE dir; a failed run removes it, the jsonl outputs resume).
#   SNAP=<snapshot> MODE=variants DATASETS=shift_pump CKPT=<ckpt> OUT=<root>/runs VFILE=<file> VARIANTS="s64k_a50" \
#   ITEMS="--max-items 16 --shard 0/2" ONCE=<root>/once/<name> \
#   sbatch --export=ALL --gpus=rtx_4090:1 --job-name=cof_<name> scripts/joint/codeopt_fast.sbatch
#SBATCH --job-name=cof
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=150G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/codeopt_fast/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${DATASETS:?DATASETS required}"; : "${OUT:?OUT required}"; : "${MODE:?MODE required}"
if [ -n "${ONCE:-}" ]; then
  mkdir -p "$(dirname "$ONCE")"
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy runs or ran; exiting"; exit 0; }
  echo "${SLURM_JOB_ID:-} $(hostname) $(date +%FT%T)" > "$ONCE/winner"
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-}
echo "[job] codeopt_fast $MODE $DATASETS ${VARIANTS:-} on $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
echo "[job] snapshot $SNAP ($(cat "$SNAP/SNAPSHOT_TIME" 2>/dev/null)), ckpt ${CKPT:-per dataset}"
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits test,calib \
              --pou-strict --pou-n-max 32 --budget-gb 150) || {
  echo "[job] staging FAILED"; [ -z "${ONCE:-}" ] || rm -rf "$ONCE"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
# --compile: torch.compile caches on node-local disk (each job compiles once; the compile time is in its first items)
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor TRITON_CACHE_DIR=$TMPDIR/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True       # less fragmentation (allocator only)
echo "[job] staged in $(( $(date +%s) - T0 )) s"
cd "$SNAP"
rc=0
if [ "$MODE" = cmd ]; then                                  # a one-off diagnostic: CMD run in the snapshot
  : "${CMD:?CMD required}"; bash -c "$CMD" || rc=1
elif [ "$MODE" = profile ]; then
  python -u scripts/joint/codeopt_fast_profile.py --datasets "$DATASETS" --out "$OUT" --joint-root "$JOINT_LOCAL" \
      ${PROFILE_ARGS:-} || rc=1
else
  : "${CKPT:?CKPT required}"; : "${VFILE:?VFILE required}"; : "${VARIANTS:?VARIANTS required}"
  COMMON="--n-max 32 --steps 0 --topk 4 --amp-steps=-1,0,1 --anneal-from cont --anneal-k 16 --kappa 50,5000
          --anneal-lr-m 0.01 --anneal-lr-a 1.0 --anneal-every 10"
  for v in $VARIANTS; do
    flags=$(awk -v n="$v" '$1 == n { $1 = ""; print; exit }' "$VFILE")
    [ -n "$flags" ] || { echo "[job] unknown variant $v (not in $VFILE)"; rc=1; continue; }
    echo "[job] variant $v: $flags ${ITEMS:-}"
    python -u scripts/joint/code_opt_eval.py compute --ckpt "$CKPT" --datasets "$DATASETS" --out "$OUT/$v" \
        --joint-root "$JOINT_LOCAL" $COMMON $flags ${ITEMS:-} || rc=1
  done
fi
echo "[job] exit $rc, total $(( $(date +%s) - T0 )) s"
if [ -n "${ONCE:-}" ]; then if [ $rc -ne 0 ]; then rm -rf "$ONCE"; else touch "$ONCE/DONE"; fi; fi
exit $rc
