#!/bin/bash
# Learned token set, evaluation step 1 of 2: choose the evaluation-context protocol (G whole item / W core+halo
# windows) on the validation splits of the 8 datasets with items bigger than a training window. Writes $OUT/CKPT (the
# checkpoint evaluated) and $OUT/protocol_check.json; eval_tokenset_array.sbatch (afterok) evaluates the test splits.
#   SNAP=... OUT=<renders dir> CKPT=<ckpt.pt> | CKPT_DIR=<run dir: latest ckpt_step*.pt> sbatch --export=ALL eval_tokenset_protocol.sbatch
#   optional: PROTO_DATASETS=<comma list> (default: the 8 datasets of the private mixture), PROTO_BUDGET_GB (default 100)
#SBATCH --job-name=tsb_protocol
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=12G
#SBATCH --tmp=150G
#SBATCH --time=01:30:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/joint_runs/eval_tokenset_protocol_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${OUT:?OUT required}"
if [ -z "${CKPT:-}" ]; then
  : "${CKPT_DIR:?CKPT or CKPT_DIR required}"
  CKPT=$(ls "$CKPT_DIR"/ckpt_step*.pt | sort -V | tail -1)
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-} ARIADNE_LIVE=.
mkdir -p "$OUT"; echo "$CKPT" > "$OUT/CKPT"
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); ckpt $CKPT -> $OUT"
PROTO_DATASETS=${PROTO_DATASETS:-cone2d,shear3d,curvedriemann3d,ewa3d_seismic,nasa_crm,drivaernet,shift_crash,waverider}
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" \
  --datasets "$PROTO_DATASETS" \
  --splits val --pou-strict --pou-n-max 32 --budget-gb "${PROTO_BUDGET_GB:-100}") || { echo "[job] staging FAILED"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
cd "$SNAP"
python scripts/joint/eval_tokenset.py protocol-check --ckpt "$CKPT" --out "$OUT" --joint-root "$JOINT_LOCAL" --max-items 16 --datasets "$PROTO_DATASETS"
rc=$?; echo "[job] exit $rc"; exit $rc
