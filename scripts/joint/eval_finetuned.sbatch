#!/bin/bash
# Evaluate a fine-tuned checkpoint (finetune_dataset.py) on its dataset's full test split, as finetune_dataset.sbatch
# does after training (eval_joint.py / eval_tokenset.py test --protocol W). For runs trained with SKIP_EVAL or a failed eval:
#   sbatch --gpus=rtx_4090:1 --job-name=ev_<model>_<ds> --export=ALL,SNAP=<snapshot>,MODEL=ariadne|sp,NAME=<dataset>,\
#          CKPT=<run dir>/ckpt_best.pt,EVAL=<eval dir>[,ONCE=<marker dir>] scripts/joint/eval_finetuned.sbatch
#SBATCH --job-name=ev_ft
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=10G
#SBATCH --tmp=100G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/compression_finetune/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${MODEL:?MODEL required}"; : "${NAME:?NAME required}"; : "${CKPT:?CKPT required}"
: "${EVAL:?EVAL required}"
if [ -n "${ONCE:-}" ]; then
    mkdir "$ONCE" 2>/dev/null || { echo "[job] another copy started ($ONCE exists); exiting"; exit 0; }
    echo "$SLURM_JOB_ID $(hostname) $(date +%FT%T)" > "$ONCE/owner"
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-} ARIADNE_LIVE=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$SNAP"
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)); eval $MODEL $NAME $CKPT -> $EVAL"
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$NAME" --splits test \
  --pou-strict --pou-n-max 32 --budget-gb 130) || { echo "[job] staging FAILED"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
mkdir -p "$EVAL"
if [ "$MODEL" = ariadne ]; then
    python scripts/joint/eval_joint.py --ckpt "$CKPT" --datasets "$NAME" --joint-root "$JOINT_LOCAL" --out "$EVAL" \
      --per-item --no-crm-n24
else
    python scripts/joint/eval_tokenset.py test --protocol W --ckpt "$CKPT" --datasets "$NAME" --joint-root "$JOINT_LOCAL" \
      --out "$EVAL" --no-crm-n24
fi
rc=$?; echo "[job] eval exit $rc"; exit $rc
