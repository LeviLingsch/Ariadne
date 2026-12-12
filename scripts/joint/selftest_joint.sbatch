#!/bin/bash
# CPU self-tests of the joint trainer (scripts/joint/selftest_joint.py), run from a code snapshot:
#   SNAP=$(bash scripts/joint/snapshot_code.sh joint_selftest_$(date +%m%d_%H%M))
#   SNAP=$SNAP WORK=$SCRATCH/ariadne/joint_runs/selftest ONLY=T1,T2 sbatch --export=ALL scripts/joint/selftest_joint.sbatch
#   (variables through the environment: --export=ONLY=T1,T2 would split the comma list)
#SBATCH --job-name=joint_selftest
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/scratch/ariadne/joint_runs/selftest_%j.out
set -uo pipefail
: "${SNAP:?SNAP (code snapshot) required}"
WORK=${WORK:-/path/to/scratch/ariadne/joint_runs/selftest_work}
ONLY=${ONLY:-T1,T2,T3,T4,T5,T6,T7,T8,T9}
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:$PYTHONPATH JOINT_POU_STRICT=1 OMP_NUM_THREADS=8
cd "$SNAP"
echo "[job] $(hostname) snapshot $SNAP ($(cat $SNAP/SNAPSHOT_TIME)) only $ONLY"
python -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
python scripts/joint/selftest_joint.py --root /path/to/scratch/ariadne/joint_cache --work "$WORK" --only "$ONLY" ${QUICK:+--quick}
