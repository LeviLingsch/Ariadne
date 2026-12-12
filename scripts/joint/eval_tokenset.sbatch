#!/bin/bash
# Evaluation of the learned-token-set baseline (BASELINE_DESIGN.md section 6): protocol choice on the validation split
# (8 datasets with items bigger than a training window, G vs W), then the full test splits of all 24 datasets with the
# chosen protocol -> renders/joint_eval_tokenset (eval_joint.py's protocol and schema).
#   SNAP=... CKPT=$AE/TokenSet_<run>/ckpt_final.pt sbatch --export=ALL scripts/joint/eval_tokenset.sbatch
#SBATCH --job-name=tsb_eval
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=12G
#SBATCH --tmp=250G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/scratch/ariadne/joint_runs/eval_tokenset_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${CKPT:?CKPT required}"
OUT=${OUT:-./renders/joint_eval_tokenset}
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-} ARIADNE_LIVE=.
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)); ckpt $CKPT"
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets all --splits test,calib --pou-strict \
              --pou-n-max 24,32 --budget-gb 150) || { echo "[job] staging FAILED"; exit 1; }
ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets cone2d,shear3d,curvedriemann3d,ewa3d_seismic,nasa_crm,drivaernet,shift_crash,waverider \
  --splits val --pou-strict --pou-n-max 32 --budget-gb 100 >/dev/null || { echo "[job] val staging FAILED"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
echo "[job] staged in $(( $(date +%s) - T0 )) s"
cd "$SNAP"
mkdir -p "$OUT"
PROTO=${PROTOCOL:-}
if [ -z "$PROTO" ]; then
  python scripts/joint/eval_tokenset.py protocol-check --ckpt "$CKPT" --out "$OUT" --joint-root "$JOINT_LOCAL" --max-items 16 \
    || { echo "[job] protocol check FAILED"; exit 1; }
  PROTO=$(python -c "import json; print(json.load(open('$OUT/protocol_check.json'))['choice'])")
fi
echo "[job] protocol $PROTO"
python scripts/joint/eval_tokenset.py test --protocol "$PROTO" --ckpt "$CKPT" --datasets all --joint-root "$JOINT_LOCAL" --out "$OUT"
rc=$?
echo "[job] exit $rc after $(( $(date +%s) - T0 )) s"
exit $rc
