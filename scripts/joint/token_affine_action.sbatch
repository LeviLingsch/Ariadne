#!/bin/bash
# Token affine action (renders/token_affine_action, 3 Nov 2026): stage the test splits once, then
# token_affine_action.py for each precision in PRECISIONS. Run-once guard ONCE=<dir> (raced over GPU types).
#   SNAP=<snapshot> CKPT=<ckpt> DATASETS=riemann2d,... ITEMS=16 OUT=<dir> PRECISIONS="bf16 fp32" [NOMSG=1] ONCE=<dir> \
#   sbatch --export=ALL --gpus=rtx_4090:1 --output=<log> scripts/joint/token_affine_action.sbatch
#SBATCH --job-name=tok_affine
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=60G
#SBATCH --time=02:00:00
#SBATCH --exclude=node-0
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${CKPT:?CKPT required}"; : "${DATASETS:?DATASETS required}"; : "${OUT:?OUT required}"
if [ -n "${ONCE:-}" ]; then
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy started; exiting"; exit 0; }
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:$PYTHONPATH
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP ($(cat "$SNAP/SNAPSHOT_TIME")); ckpt $CKPT; datasets $DATASETS; items ${ITEMS:-16}"
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits test \
              --pou-strict --pou-n-max 32 --budget-gb 40) || { echo "[job] staging FAILED"; exit 1; }
export JOINT_LOCAL
echo "[job] staged in $(( $(date +%s) - T0 )) s"
cd "$SNAP"
mkdir -p "$OUT"
for P in ${PRECISIONS:-bf16 fp32}; do
  python scripts/joint/token_affine_action.py --ckpt "$CKPT" --datasets "$DATASETS" --items "${ITEMS:-16}" \
    --precision "$P" --joint-root "$JOINT_LOCAL" --out "$OUT/collect_$P" || { echo "[job] collect $P FAILED"; exit 1; }
done
if [ "${NOMSG:-0}" = 1 ]; then             # diagnostic: encoder context without inter-patch messages
  python scripts/joint/token_affine_action.py --ckpt "$CKPT" --datasets "$DATASETS" --items "${ITEMS:-16}" \
    --precision bf16 --no-messages --joint-root "$JOINT_LOCAL" --out "$OUT/collect_bf16_nomsg" \
    || { echo "[job] collect no-messages FAILED"; exit 1; }
fi
echo "[job] total $(( $(date +%s) - T0 )) s"
