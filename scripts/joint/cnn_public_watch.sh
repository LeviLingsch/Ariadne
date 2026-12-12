#!/bin/bash
# Race supervisor of the public-data CNN baselines (26 Oct 2026). Every 2 min:
#   1. training: once a copy of cnnpub_<m> started (its run-once dir $R/once/ft_<m>/job holds the winner's job id),
#      cancel the other PENDING copies of cnnpub_<m>;
#   2. evaluation: when the p2d winner is known, submit the p2d task list ($R/tasks_p2d.txt) as an array on each GPU
#      type in EVAL_GPUS with --dependency=afterok:<winner>; when both conv winners are known, the conv task list
#      ($R/tasks_conv.txt) with afterok on both. The copies of one array index share the run-once dir $R/once/eval_<set>/<i>;
#   3. cancel the pending copies of eval array indices that already ran elsewhere.
# Exits when everything is submitted and no cnnpub* job is pending. Idempotent (marker files); run detached:
#   SNAP=<snapshot> nohup setsid bash scripts/joint/cnn_public_watch.sh > $R/watch.log 2>&1 &
set -u
R=${SCRATCH:-/path/to/scratch/$USER}/ariadne/cnn_public
: "${SNAP:?SNAP required}"
OUT=${OUT:-./renders/cnn_matched_public}
EVAL_GPUS=${EVAL_GPUS:-"rtx_4090 rtx_3090"}
log() { echo "$(date '+%F %T') $*"; }
winner() { [ -f "$R/once/ft_$1/job" ] && cat "$R/once/ft_$1/job"; }

submit_eval() {   # set, dependency job ids...
  local set=$1; shift
  local mark=$R/submitted_eval_$set
  [ -f "$mark" ] && return 0
  local n; n=$(grep -c . "$R/tasks_$set.txt")
  local dep; dep=$(IFS=:; echo "$*")
  for g in $EVAL_GPUS; do
    local id=""
    for try in 1 2 3 4 5; do
      id=$(SNAP=$SNAP TASKS=$R/tasks_$set.txt OUT=$OUT ONCE=$R/once/eval_$set \
           sbatch --parsable --job-name=cnnpubev_$set --comment="$g" --array=0-$((n - 1)) --gpus=$g:1 \
           --dependency=afterok:$dep \
           --export=ALL "$SNAP/scripts/joint/cnn_public_eval.sbatch" 2>>"$R/watch_sbatch.err") && break
      # "Unable to contact slurm controller" can still have submitted the job: look before retrying
      id=$(squeue -u "$USER" -h -o "%F %j %k" | awk -v n="cnnpubev_$set" -v g="$g" '$2 == n && $3 == g {print $1; exit}')
      [ -n "$id" ] && break
      sleep 30
    done
    log "eval $set: array $id on $g (afterok:$dep, $n tasks)"
    echo "$(date '+%F_%T') cnnpubev_$set $id gpu $g afterok:$dep tasks $n" >> "$R/JOBS.txt"
  done
  touch "$mark"
}

while :; do
  # 1. training races
  for m in p2d conv2x conv4x; do
    w=$(winner $m) || continue
    squeue -u "$USER" -h -t PENDING -o "%i %j" | awk -v n="cnnpub_$m" '$2 == n {print $1}' | while read -r id; do
      [ "$id" != "$w" ] && scancel "$id" && log "cancelled pending copy $id of cnnpub_$m (winner $w)"
    done
  done
  # 2. evaluation arrays
  wp=$(winner p2d) && submit_eval p2d "$wp"
  w2=$(winner conv2x) && w4=$(winner conv4x) && submit_eval conv "$w2" "$w4"
  # 3. pending copies of eval indices that already ran elsewhere
  squeue -u "$USER" -h -r -t PENDING -o "%i %j" | awk '$2 ~ /^cnnpubev_/' | while read -r id name; do
    set=${name#cnnpubev_}; idx=${id##*_}
    [ -d "$R/once/eval_$set/$idx" ] && scancel "$id" && log "cancelled pending eval copy $id ($name)"
  done
  if [ -f "$R/submitted_eval_p2d" ] && [ -f "$R/submitted_eval_conv" ] \
     && [ -z "$(squeue -u "$USER" -h -t PENDING -o "%j" | grep '^cnnpub')" ]; then
    log "all submitted, nothing pending: exit"; exit 0
  fi
  sleep 120
done
