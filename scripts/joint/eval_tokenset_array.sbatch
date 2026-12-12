#!/bin/bash
# Learned token set, evaluation step 2 of 2: the full test split of one dataset per array task (registry order, 24
# tasks), with the protocol chosen in $OUT/protocol_check.json and the checkpoint in $OUT/CKPT (eval_tokenset_protocol.sbatch).
#   SNAP=... OUT=<renders dir> sbatch --export=ALL --array=0-23 --dependency=afterok:<protocol job> eval_tokenset_array.sbatch
#   optional: PROTO_DIR=<dir with CKPT + protocol_check.json> (default $OUT), EXTRA_EVAL="--bypass-quant" (eval_tokenset.py
#   test flags). The array index runs over the registry's names('all') (28 in the public registry: --array=0-27).
#SBATCH --job-name=tsb_eval_array
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=12G
#SBATCH --tmp=100G
#SBATCH --time=02:30:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/joint_runs/eval_tokenset_array_%A_%a.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${OUT:?OUT required}"
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-} ARIADNE_LIVE=.
cd "$SNAP"
PROTO_DIR=${PROTO_DIR:-$OUT}
CKPT=$(cat "$PROTO_DIR/CKPT")
PROTO=$(python -c "import json; print(json.load(open('$PROTO_DIR/protocol_check.json'))['choice'])")
NAME=$(python -c "from ariadne.joint.registry import load_registry as L; print(L().names('all')[${SLURM_ARRAY_TASK_ID}])")
echo "[job] ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); $NAME, protocol $PROTO, ckpt $CKPT ${EXTRA_EVAL:-}"
mkdir -p "$OUT"
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$NAME" --splits test,calib \
  --pou-strict --pou-n-max 24,32 --budget-gb 90) || { echo "[job] staging FAILED"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
python scripts/joint/eval_tokenset.py test --protocol "$PROTO" ${EXTRA_EVAL:-} --ckpt "$CKPT" --datasets "$NAME" --joint-root "$JOINT_LOCAL" --out "$OUT"
rc=$?; echo "[job] exit $rc"; exit $rc
