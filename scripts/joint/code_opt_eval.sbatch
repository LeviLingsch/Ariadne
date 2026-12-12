#!/bin/bash
# code_opt_eval.py compute as its own job, from a code snapshot; the datasets' test / calib splits staged to node-local
# disk once (stage_to_local.sh, as eval_joint.sbatch).
#   SNAP=<snapshot> DATASETS=riemann2d,shear3d OUT=<dir> EXTRA="--max-items 32" \
#   sbatch --gpus=rtx_4090:1 --export=ALL scripts/joint/code_opt_eval.sbatch
#SBATCH --job-name=codeopt
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=150G
#SBATCH --time=24:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/code_opt/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${DATASETS:?DATASETS required}"; : "${OUT:?OUT required}"
if [ -n "${ONCE:-}" ]; then mkdir "$ONCE" 2>/dev/null || { echo "[job] another copy started; exiting"; exit 0; }; fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits test,calib \
              --pou-strict --pou-n-max ${POU_NMAX:-32} --budget-gb 150) || { echo "[job] staging FAILED"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
echo "[job] staged in $(( $(date +%s) - T0 )) s"
cd "$SNAP"
python scripts/joint/code_opt_eval.py compute --datasets "$DATASETS" --out "$OUT" --joint-root "$JOINT_LOCAL" ${EXTRA:-}
rc=$?
echo "[job] exit $rc after $(( $(date +%s) - T0 )) s"
exit $rc
