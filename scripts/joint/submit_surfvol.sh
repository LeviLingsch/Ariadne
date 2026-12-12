#!/bin/bash
# Submit the whole chain of ONE dataset of registry_new_surfvol.yaml from a code snapshot (16 Oct 2026):
#   convert array -> finalize -> PoU build array -> PoU finalize      (each afterok on the previous)
#   SNAP=$(bash scripts/joint/snapshot_code.sh surfvol_X) JOINT_REGISTRY=$P3/ariadne/joint/registry_new_surfvol.yaml \
#     bash scripts/joint/submit_surfvol.sh <dataset> [--smoke K] [--no-pou] [--pou-tasks N] [--dry-run]
#   --smoke K: task 0 only, first K units, finalize --allow-missing, root $SCRATCH/ariadne/joint_smoke (no PoU)
# Resources from the registry's jobs: block (via the snapshot's `run jobspec`); queue gpu2080 = token 2080 Ti
# (cluster notes: the CPU partition starts hours later). Template: scripts/joint/surfvol_job.sbatch.
# Prints "convert=<id> finalize=<id> pou=<id> pou_finalize=<id>". Re-running a dataset with a different N_TASKS needs
#   python -m ariadne.joint.run clean --dataset <dataset> --yes   first.
set -euo pipefail
DS="${1:?usage: submit_surfvol.sh <dataset> [--smoke K] [--no-pou] [--pou-tasks N] [--dry-run]}"; shift
: "${SNAP:?set SNAP (scripts/joint/snapshot_code.sh)}" "${JOINT_REGISTRY:?set JOINT_REGISTRY}"
SMOKE=""; POU=1; POU_NT=""; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE="$2"; shift 2;;
    --no-pou) POU=0; shift;;
    --pou-tasks) POU_NT="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
TEMPLATE=$SNAP/scripts/joint/surfvol_job.sbatch
source "$SNAP/setup_env.sh" >/dev/null
export PYTHONPATH=$SNAP:${PYTHONPATH:-} JOINT_REGISTRY
eval "$(cd "$SNAP" && python -m ariadne.joint.run jobspec --dataset "$DS")"
G=(--gpus=rtx_2080_ti:1)
[ "$QUEUE" = cpu ] && G=()
ROOT="${JOINT_ROOT:-$SCRATCH/ariadne/joint_cache}"
ARRAY="0-$((N_TASKS - 1))%$THROTTLE"
CEXTRA=""; FEXTRA=""
if [ -n "$SMOKE" ]; then
  ROOT="$SCRATCH/ariadne/joint_smoke"; ARRAY="0"; CEXTRA=",EXTRA_ARGS=--limit-units $SMOKE"
  FEXTRA=",EXTRA_ARGS=--allow-missing"; TIME="01:00:00"; POU=0
  [ "$DRY" = 1 ] || (cd "$SNAP" && python -m ariadne.joint.run clean --dataset "$DS" --root "$ROOT" --yes >/dev/null)
fi
mkdir -p "$SCRATCH/ariadne/joint_cache/_logs" "$ROOT"
MPC=$(( (MEM_GB * 1024 + CPUS - 1) / CPUS ))
EXP="ALL,SNAP=$SNAP,JOINT_REGISTRY=$JOINT_REGISTRY,DATASET=$DS,JOINT_ROOT=$ROOT"
C=(sbatch --parsable --job-name="jsv_conv_$DS" --array="$ARRAY" --cpus-per-task="$CPUS" --mem-per-cpu="${MPC}M"
   --time="$TIME" --tmp="${TMP_GB}G" "${G[@]}" --export="$EXP,N_TASKS=$N_TASKS,MODE=convert$CEXTRA" "$TEMPLATE")
if [ "$DRY" = 1 ]; then echo "${C[*]}"; exit 0; fi
J=$("${C[@]}"); [ -n "$J" ] || { echo "convert submission failed" >&2; exit 1; }
F=$(sbatch --parsable --job-name="jsv_fin_$DS" --dependency="afterok:$J" --cpus-per-task=2 --mem-per-cpu=12G \
      --time=02:00:00 "${G[@]}" --export="$EXP,MODE=finalize$FEXTRA" "$TEMPLATE")
[ -n "$F" ] || { echo "finalize submission failed (convert $J queued)" >&2; exit 1; }
OUT="convert=$J finalize=$F"
if [ "$POU" = 1 ]; then
  [ -n "$POU_NT" ] || POU_NT=$(cd "$SNAP" && python scripts/joint/build_pou_cache.py n-tasks --dataset "$DS" --root "$ROOT")
  P=$(sbatch --parsable --job-name="jsv_pou_$DS" --dependency="afterok:$F" --array="0-$((POU_NT - 1))%4" \
        --cpus-per-task=4 --mem-per-cpu=6G --time=04:00:00 "${G[@]}" \
        --export="$EXP,N_TASKS=$POU_NT,MODE=pou_build" "$TEMPLATE")
  PF=$(sbatch --parsable --job-name="jsv_poufin_$DS" --dependency="afterok:$P" --cpus-per-task=2 --mem-per-cpu=6G \
        --time=01:00:00 "${G[@]}" --export="$EXP,MODE=pou_finalize" "$TEMPLATE")
  OUT="$OUT pou=$P pou_tasks=$POU_NT pou_finalize=$PF"
fi
echo "$OUT root=$ROOT dataset=$DS"
