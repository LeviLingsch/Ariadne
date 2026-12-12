#!/bin/bash
# Height-field geometry through Ariadne on the test items (scripts/joint/heightfield_ariadne.py), one GPU. Stages the
# test shards of the three surface datasets (no PoU sidecars) to node-local disk once.
#   SNAP=$(bash scripts/joint/snapshot_code.sh hfari) \
#   SNAP=$SNAP TAG=zs OUT=$SCRATCH/ariadne/heightfield_ariadne/zs ARGS="--check" \
#       sbatch --export=ALL scripts/joint/heightfield_ariadne_eval.sbatch
# Optional: CKPT (default Ariadne), ARGS (more heightfield_ariadne.py arguments).
#SBATCH --job-name=hfari_eval
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=40G
#SBATCH --time=03:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/heightfield_ariadne/logs/hfari_eval_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${OUT:?}"; : "${TAG:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP; out $OUT"
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets superwing,drivaernet,nasa_crm \
              --splits test --no-pou --budget-gb 30 --jobs 3) || exit 1
python scripts/joint/heightfield_ariadne.py --joint-root "$JOINT_LOCAL" --tag "$TAG" --out "$OUT" \
  ${CKPT:+--ckpt "$CKPT"} ${ARGS:-}
echo "[job] done"
