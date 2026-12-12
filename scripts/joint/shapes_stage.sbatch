#!/bin/bash
# One parallel CPU stage of the public shape corpus (19 Oct 2026), PAR task processes at a time inside one job:
#   STAGE=index    scripts/joint/shapes_index.py   --dataset D --task t --n-tasks NT --out $SCRATCH/ariadne/shapes/index
#   STAGE=convert  scripts/joint/shapes_convert.py convert --dataset D --task t --n-tasks NT   (JOINT_REGISTRY = the
#                  snapshot's registry_new_shapes.yaml, shards -> $SCRATCH/ariadne/joint_cache/D)
# SPECS = "D:NT[:T0-T1] ..." (task range optional). A token GPU because the CPU partition queues ~10 h longer.
#   SNAP=$(bash scripts/joint/snapshot_code.sh shapes_v1)
#   SNAP=$SNAP STAGE=index SPECS="gso:16 thingi10k:32" sbatch --export=ALL scripts/joint/shapes_stage.sbatch
#SBATCH --job-name=shapes_stage
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --tmp=200G
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/shapes/logs/shapes_stage_%j.out
set -euo pipefail
: "${SNAP:?}" "${STAGE:?}" "${SPECS:?}"
PAR=${PAR:-$SLURM_CPUS_PER_TASK}
cd "$SNAP"
source "$SNAP/setup_env.sh" >/dev/null
export PYTHONPATH=$SNAP OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
export SNAP STAGE
OUT=/path/to/scratch/ariadne/shapes
echo "[job] $SLURM_JOB_ID on $(hostname): $STAGE $SPECS, $PAR parallel; snapshot $SNAP; TMPDIR=$TMPDIR"
FAIL=0
for spec in $SPECS; do
  IFS=: read -r D NT RANGE <<< "$spec"
  T0=0; T1=$((NT - 1))
  if [ -n "${RANGE:-}" ]; then T0=${RANGE%-*}; T1=${RANGE#*-}; fi
  LOGD=$OUT/logs/${STAGE}_$D; mkdir -p "$LOGD"
  export D NT OUT LOGD
  echo "[job] $(date +%T) $D: tasks $T0-$T1 of $NT"
  seq "$T0" "$T1" | xargs -P "$PAR" -I{} bash -c '
    if [ "$STAGE" = index ]; then
      python -I scripts/joint/shapes_index.py --dataset "$D" --task {} --n-tasks "$NT" --out "$OUT/index"
    else
      python -I scripts/joint/shapes_convert.py convert --dataset "$D" --task {} --n-tasks "$NT"
    fi > "$LOGD/t{}.log" 2>&1 || { echo "[job] task {} of $D FAILED (see $LOGD/t{}.log)"; exit 1; }' || FAIL=1
  echo "[job] $(date +%T) $D done (fail=$FAIL)"
done
echo "[job] finished, fail=$FAIL"
exit $FAIL
