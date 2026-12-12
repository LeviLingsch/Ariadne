#!/bin/bash
# Fine-tune Ariadne or SP on one dataset (finetune_dataset.py), then evaluate ckpt_best.pt on that dataset's full test
# split with the paper's protocol (eval_joint.py / eval_tokenset.py test --protocol W, as the pre-trained evaluations).
# Submit from a code snapshot, the GPU type on the command line (race types; ONCE makes later copies exit at once):
#   sbatch --gpus=rtx_4090:1 --job-name=ft_<model>_<ds> --export=ALL,SNAP=<snapshot>,MODEL=ariadne|sp,NAME=<dataset>,\
#          OUT=<run dir>,EVAL=<eval dir>,ONCE=<marker dir>[,STEPS=10000][,EXTRA=...][,EXTRA_EVAL=...][,SKIP_EVAL=1] \
#          scripts/joint/finetune_dataset.sbatch
# (sbatch --export splits at commas: put multi-flag EXTRA strings in a file and pass EXTRA_FILE=<path> instead.)
#SBATCH --job-name=ft
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=150G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/compression_finetune/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${MODEL:?MODEL required}"; : "${NAME:?NAME required}"; : "${OUT:?OUT required}"
: "${EVAL:?EVAL required}"
if [ -n "${ONCE:-}" ]; then
    mkdir "$ONCE" 2>/dev/null || { echo "[job] another copy started ($ONCE exists); exiting"; exit 0; }
    echo "$SLURM_JOB_ID $(hostname) $(date +%FT%T)" > "$ONCE/owner"
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-} ARIADNE_LIVE=. JOINT_CODE_SNAPSHOT=$SNAP
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$SNAP"
EXTRA=${EXTRA:-}; [ -n "${EXTRA_FILE:-}" ] && EXTRA="$EXTRA $(cat "$EXTRA_FILE")"
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)); $MODEL $NAME -> $OUT; extra: $EXTRA ${EXTRA_EVAL:-}"
ROLE=$(python -c "from ariadne.joint.registry import load_registry as L; print(L()['$NAME']['role'])")
[ "$ROLE" = train ] && SPL=train,val || SPL=calib
# training splits with the training leaf sizes, then the test split with the evaluation's (n32); staging is additive
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$NAME" --splits "$SPL" \
  --pou-strict --pou-n-max 16,32,64 --budget-gb 130) || { echo "[job] staging FAILED"; exit 1; }
[ -n "${SKIP_EVAL:-}" ] || JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$NAME" \
  --splits test --pou-strict --pou-n-max 32 --budget-gb 130) || { echo "[job] staging the test split FAILED"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
case "$MODEL" in
  ariadne) INIT=/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt;;
  sp) INIT=/path/to/work/ariadne/AE/TokenSet_public_vq8192_qkn/ckpt_final.pt;;
  *) echo "[job] unknown MODEL $MODEL"; exit 2;;
esac
python scripts/joint/finetune_dataset.py --model "$MODEL" --dataset "$NAME" --init "$INIT" --out "$OUT" \
  --joint-root "$JOINT_LOCAL" --steps "${STEPS:-10000}" $EXTRA
rc=$?
echo "[job] fine-tune exit $rc"
[ $rc -eq 0 ] || exit $rc
[ -f "$OUT/DONE" ] || { echo "[job] no DONE marker"; exit 3; }
[ -n "${SKIP_EVAL:-}" ] && { echo "[job] SKIP_EVAL set: done"; exit 0; }
if [ -f "$EVAL/$NAME.json" ] && python -c "import json,sys; sys.exit(0 if json.load(open('$EVAL/$NAME.json'))['checkpoint']['path']=='$(readlink -f "$OUT/ckpt_best.pt")' else 1)"; then
    echo "[job] $EVAL/$NAME.json exists for this checkpoint: skipping the eval"; exit 0
fi
mkdir -p "$EVAL"
if [ "$MODEL" = ariadne ]; then
    python scripts/joint/eval_joint.py --ckpt "$OUT/ckpt_best.pt" --datasets "$NAME" --joint-root "$JOINT_LOCAL" \
      --out "$EVAL" --per-item --no-crm-n24 ${EXTRA_EVAL:-}
else
    python scripts/joint/eval_tokenset.py test --protocol W --ckpt "$OUT/ckpt_best.pt" --datasets "$NAME" \
      --joint-root "$JOINT_LOCAL" --out "$EVAL" --no-crm-n24 ${EXTRA_EVAL:-}
fi
rc=$?; echo "[job] eval exit $rc"; exit $rc
