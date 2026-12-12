#!/bin/bash
# Normalization test (renders/normalization_test, 2 Nov 2026): one checkpoint under one arm -> the full test evaluation
# (eval_joint.py --per-item) and the patch-statistics diagnostics (norm_test_diag.py), staging the test split once.
# Run-once guard ONCE=<dir>: the same job raced on several GPU types, the first copy to start runs, later copies exit.
#   SNAP=$SNAP CKPT=<ckpt> ARM=<label> DATASETS=riemann2d,pdebench_cns2d,well_tgc64 OUTDIR=<eval dir> DIAG=<diag.json> \
#   [TF=<transforms json: replaces the checkpoint's records>] [DIAG_EXTRA=...] [SKIP_EVAL=1] ONCE=<dir> \
#   sbatch --export=ALL --gpus=rtx_4090:1 --output=<log> scripts/joint/norm_test_eval.sbatch
#SBATCH --job-name=nt_eval
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=60G
#SBATCH --time=02:00:00
#SBATCH --exclude=node-0,node-0
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${CKPT:?CKPT required}"; : "${ARM:?ARM required}"; : "${DATASETS:?DATASETS required}"
: "${OUTDIR:?OUTDIR required}"; : "${DIAG:?DIAG required}"
if [ ! -f "$CKPT" ]; then echo "[job] checkpoint $CKPT missing (run not finished?)"; exit 2; fi
if [ -n "${ONCE:-}" ]; then
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy of this evaluation started; exiting"; exit 0; }
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:$PYTHONPATH
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP ($(cat "$SNAP/SNAPSHOT_TIME")); arm $ARM; ckpt $CKPT (md5 $(md5sum < "$CKPT" | cut -c1-16)); transforms ${TF:-from the checkpoint}"
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits test --no-pou \
              --budget-gb 40) || { echo "[job] staging FAILED"; exit 1; }
export JOINT_LOCAL
echo "[job] staged the test split in $(( $(date +%s) - T0 )) s"
cd "$SNAP"
TFA=()
[ -n "${TF:-}" ] && TFA=(--transforms-from "$TF")
if [ "${SKIP_EVAL:-0}" != 1 ]; then
  python scripts/joint/eval_joint.py --ckpt "$CKPT" --datasets "$DATASETS" --out "$OUTDIR" --joint-root "$JOINT_LOCAL" \
    --per-item ${TFA[@]+"${TFA[@]}"} ${EVAL_EXTRA:-} || { echo "[job] eval FAILED"; exit 1; }
fi
python scripts/joint/norm_test_diag.py --ckpt "$CKPT" --datasets "$DATASETS" --out "$DIAG" --arm "$ARM" \
  --joint-root "$JOINT_LOCAL" ${TFA[@]+"${TFA[@]}"} ${DIAG_EXTRA:---max-items 512 --max-items-3d 64 --scan} \
  || { echo "[job] diagnostics FAILED"; exit 1; }
echo "[job] total $(( $(date +%s) - T0 )) s"
