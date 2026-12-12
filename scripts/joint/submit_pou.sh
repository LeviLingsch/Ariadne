#!/bin/bash
# Submit the PoU-pair sidecar build of ONE point dataset (mesh / surface / volume): a throttled array + a dependent
# finalize job. Idempotent: valid sidecars are skipped, missing / stale ones (shard rewritten) are rebuilt.
#
#   bash scripts/joint/submit_pou.sh <dataset>                  # shards finalized: run now
#   bash scripts/joint/submit_pou.sh <dataset> --after auto     # chain on the dataset's queued preprocessing finalize
#                                                               #   job (jfin_<dataset>); run now if finalized and no
#                                                               #   jfin job is queued; exit 3 if neither
#   bash scripts/joint/submit_pou.sh <dataset> --after 123456   # chain on an explicit job id (afterok)
#   options: --queue gpu2080|gpu4090|cpu (default gpu2080)  --throttle N (4)  --n-tasks N  --time HH:MM:SS (04:00:00)
#            --cpus N (4)  --dry-run
# AFTER A RELAUNCH of a dataset's shards (submit_dataset.sh, with or without --tasks): run this again with
# --after auto right after submitting the relaunch; the rebuilt shards' sidecars are stale (new `created` stamp) and
# get rebuilt, unchanged shards are skipped. Until then the loader (PouCache) ignores stale sidecars: it falls back
# to the live search with a PouCacheWarning, or raises PouCacheError when strict (training). Sidecars built before
# the content key existed are rekeyed (after a full-hash check) instead of rebuilt. After `run clean`, the sidecars
# are deleted with the shards.
# Prints "pou_array=<id> pou_finalize=<id> after=<dep|none>". Wait with ONE command:
#   until ! squeue -j <array>,<finalize> -h | grep -q .; do sleep 30; done
# Logs: $SCRATCH/ariadne/joint_cache/_logs/jpou_<dataset>_<array>_<task>.out
set -euo pipefail
DS="${1:?usage: submit_pou.sh <dataset> [--after auto|JOBID] [--queue Q] [--throttle N] [--dry-run]}"; shift
AFTER=""; QUEUE=gpu2080; THROTTLE=4; NT=""; TIME=04:00:00; CPUS=4; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --after) AFTER="$2"; shift 2;;
    --queue) QUEUE="$2"; shift 2;;
    --throttle) THROTTLE="$2"; shift 2;;
    --n-tasks) NT="$2"; shift 2;;
    --time) TIME="$2"; shift 2;;
    --cpus) CPUS="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
P3=.
TEMPLATE=$P3/scripts/joint/pou_array.sbatch
source $P3/setup_env.sh >/dev/null
export PYTHONPATH=$P3:${PYTHONPATH:-}
ROOT="${JOINT_ROOT:-$SCRATCH/ariadne/joint_cache}"
KIND=$(python -c "from ariadne.joint.registry import load_registry; print(load_registry()['$DS']['kind'])")
[ "$KIND" = points ] || { echo "$DS is kind=$KIND: grids need no PoU cache" >&2; exit 2; }
case "$QUEUE" in
  gpu2080) G=(--gpus=rtx_2080_ti:1);;
  gpu4090) G=(--gpus=rtx_4090:1);;
  cpu) G=();;
  *) echo "unknown queue $QUEUE" >&2; exit 2;;
esac
DEP=()
DEPID=none
if [ "$AFTER" = auto ]; then
  # newest PENDING/RUNNING production finalize job (smoke runs share the job name but write to joint_smoke)
  FIN=""
  for j in $(squeue -u "$USER" -h -t PD,R,CF -n "jfin_$DS" -o %i | sort -n); do
    SL=$(sacct -j "$j" -X -n --format=SubmitLine%2000 2>/dev/null | tr -s ' ')
    if ! echo "$SL" | grep -q "JOINT_ROOT=" || echo "$SL" | grep -q "JOINT_ROOT=$ROOT[, ]"; then FIN=$j; fi
  done
  if [ -n "$FIN" ]; then
    DEPID=$FIN
  elif [ ! -f "$ROOT/$DS/_COMPLETE" ]; then
    echo "$DS: not finalized and no jfin_$DS job queued: nothing to chain on (submit its preprocessing first)" >&2
    exit 3
  fi
elif [ -n "$AFTER" ]; then
  DEPID=$AFTER
fi
[ "$DEPID" = none ] || DEP=(--dependency="afterok:$DEPID")
if [ "$DEPID" = none ] && [ ! -f "$ROOT/$DS/_COMPLETE" ]; then
  echo "$DS: shards not finalized ($ROOT/$DS/_COMPLETE missing); use --after" >&2; exit 3
fi
if [ -z "$NT" ]; then
  NT=$(python "$P3/scripts/joint/build_pou_cache.py" n-tasks --dataset "$DS" --root "$ROOT")
fi
mkdir -p "$SCRATCH/ariadne/joint_cache/_logs"
MPC=4G
CMD1=(sbatch --parsable --job-name="jpou_$DS" --array="0-$((NT - 1))%$THROTTLE" --cpus-per-task="$CPUS"
      --mem-per-cpu="$MPC" --time="$TIME" "${G[@]}" "${DEP[@]}"
      --export="ALL,DATASET=$DS,N_TASKS=$NT,MODE=build,JOINT_ROOT=$ROOT" "$TEMPLATE")
if [ "$DRY" = 1 ]; then echo "${CMD1[*]}"; exit 0; fi
J=$("${CMD1[@]}")
[ -n "$J" ] || { echo "array submission failed" >&2; exit 1; }
F=$(sbatch --parsable --job-name="jpoufin_$DS" --dependency="afterok:$J" --cpus-per-task=2 --mem-per-cpu=4G \
      --time=01:00:00 "${G[@]}" --export="ALL,DATASET=$DS,MODE=finalize,JOINT_ROOT=$ROOT" "$TEMPLATE")
[ -n "$F" ] || { echo "finalize submission failed (array $J is queued)" >&2; exit 1; }
echo "pou_array=$J pou_finalize=$F after=$DEPID n_tasks=$NT dataset=$DS"
