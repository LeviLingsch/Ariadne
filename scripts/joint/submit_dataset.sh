#!/bin/bash
# Submit the preprocessing of ONE registry dataset: a throttled convert array + a dependent finalize job.
#   bash scripts/joint/submit_dataset.sh <dataset>                 # production -> $SCRATCH/ariadne/joint_cache
#   bash scripts/joint/submit_dataset.sh <dataset> --smoke 3       # task 0 only, first 3 units, finalize
#                                                                  #   --allow-missing, root = .../joint_smoke
#   bash scripts/joint/submit_dataset.sh <dataset> --tasks 3,7     # re-run only these array tasks (same N_TASKS),
#                                                                  #   then finalize again
#   options: --queue gpu2080|gpu4090|cpu (default: registry jobs.queue)  --throttle N  --dry-run
# If an array task fails, the afterok finalize job never starts: scancel it, fix, re-run with --tasks.
# Changing N_TASKS for a dataset that already has parts: first
#   python -m ariadne.joint.run clean --dataset <dataset> --yes
# Prints "array=<jobid> finalize=<jobid>". Wait with ONE command:
#   until ! squeue -j <array>,<finalize> -h | grep -q .; do sleep 30; done
# Logs: $SCRATCH/ariadne/joint_cache/_logs/jprep_<dataset>_<array>_<task>.out
set -euo pipefail
DS="${1:?usage: submit_dataset.sh <dataset> [--smoke K] [--queue Q] [--throttle N] [--dry-run]}"; shift
SMOKE=""; QUEUE_OVR=""; THROTTLE_OVR=""; DRY=0; TASKS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE="$2"; shift 2;;
    --queue) QUEUE_OVR="$2"; shift 2;;
    --throttle) THROTTLE_OVR="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    --tasks) TASKS="$2"; shift 2;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
P3=.
TEMPLATE=$P3/scripts/joint/preprocess_array.sbatch
source $P3/setup_env.sh >/dev/null
export PYTHONPATH=$P3:${PYTHONPATH:-}
eval "$(python -m ariadne.joint.run jobspec --dataset "$DS")"
QUEUE=${QUEUE_OVR:-$QUEUE}; THROTTLE=${THROTTLE_OVR:-$THROTTLE}
case "$QUEUE" in
  gpu2080) G=(--gpus=rtx_2080_ti:1);;
  gpu4090) G=(--gpus=rtx_4090:1);;
  cpu) G=();;
  *) echo "unknown queue $QUEUE" >&2; exit 2;;
esac
ROOT="${JOINT_ROOT:-$SCRATCH/ariadne/joint_cache}"
EXP="ALL,DATASET=$DS"
ARRAY="0-$((N_TASKS - 1))%$THROTTLE"
[ -z "$TASKS" ] || ARRAY="$TASKS%$THROTTLE"
FIN_EXTRA=""
if [ -n "$SMOKE" ]; then
  ROOT="$SCRATCH/ariadne/joint_smoke"
  ARRAY="0"
  EXP="$EXP,EXTRA_ARGS=--limit-units $SMOKE"
  FIN_EXTRA=",EXTRA_ARGS=--allow-missing"
  TIME="01:00:00"
  [ "$DRY" = 1 ] || python -m ariadne.joint.run clean --dataset "$DS" --root "$ROOT" --yes >/dev/null
fi
mkdir -p "$SCRATCH/ariadne/joint_cache/_logs" "$ROOT"
MPC=$(( (MEM_GB * 1024 + CPUS - 1) / CPUS ))     # the cluster rejects --mem: memory per CPU in MB
CMD1=(sbatch --parsable --job-name="jprep_$DS" --array="$ARRAY" --cpus-per-task="$CPUS" --mem-per-cpu="${MPC}M"
      --time="$TIME" --tmp="${TMP_GB}G" "${G[@]}" --export="$EXP,N_TASKS=$N_TASKS,MODE=convert,JOINT_ROOT=$ROOT"
      "$TEMPLATE")
if [ "$DRY" = 1 ]; then echo "${CMD1[*]}"; exit 0; fi
J=$("${CMD1[@]}")
[ -n "$J" ] || { echo "array submission failed" >&2; exit 1; }
F=$(sbatch --parsable --job-name="jfin_$DS" --dependency="afterok:$J" --cpus-per-task=2 --mem-per-cpu=12G --time=02:00:00 \
      "${G[@]}" --export="ALL,DATASET=$DS,MODE=finalize,JOINT_ROOT=$ROOT$FIN_EXTRA" "$TEMPLATE")
[ -n "$F" ] || { echo "finalize submission failed (array $J is queued)" >&2; exit 1; }
echo "array=$J finalize=$F root=$ROOT"
