#!/bin/bash
# Login-node watcher that keeps the PoU sidecars (submit_pou.sh) in step with the preprocessing of point datasets,
# including datasets whose preprocessing is not submitted yet and later RELAUNCHES. Every POLL seconds, per dataset:
#   1. a PRODUCTION jfin_<ds> job (preprocessing finalize, JOINT_ROOT = this root in its sacct SubmitLine; smoke runs
#      write to joint_smoke and are ignored) is pending/running and not chained on yet
#        -> submit_pou.sh <ds> --after <that job>     (afterok: runs once the new shards are finalized)
#   2. else, if <ds>/_COMPLETE exists, <ds>/_POU_COMPLETE.json is missing or older, no jpou_/jpoufin_<ds> job is
#      pending/running, and we have not submitted for this _COMPLETE yet
#        -> submit_pou.sh <ds>                        (run now; valid sidecars are skipped, stale ones rebuilt)
#      (a PoU build that failed for this _COMPLETE is logged once and NOT resubmitted: fix, then submit by hand)
# Runs until MAX_HOURS (default 72); after that, run submit_pou.sh <ds> --after auto by hand after any relaunch.
# Light: one squeue call per poll (+ one sacct per new jfin job).
#   setsid nohup bash scripts/joint/pou_watch.sh <dataset> ... \
#       >> $SCRATCH/ariadne/joint_cache/_logs/pou_watch.log 2>&1 < /dev/null &
# Stop:   kill $(cat $SCRATCH/ariadne/joint_cache/_logs/pou_watch.pid)
# State:  $SCRATCH/ariadne/joint_cache/_logs/pou_watch/<ds>.jfin (jfin ids seen) and <ds>.mtime (the _COMPLETE
#         mtime last submitted for; seed it with `stat -c %Y <ds>/_COMPLETE` after a submission by hand)
set -uo pipefail
POLL=${POLL:-300}
MAX_HOURS=${MAX_HOURS:-72}
P3=.
ROOT="${JOINT_ROOT:-$SCRATCH/ariadne/joint_cache}"
LOGD="$SCRATCH/ariadne/joint_cache/_logs"
SD="$LOGD/pou_watch"
mkdir -p "$SD"
DS=("$@")
[ ${#DS[@]} -gt 0 ] || { echo "usage: pou_watch.sh <dataset> ..." >&2; exit 2; }
if [ -f "$LOGD/pou_watch.pid" ] && kill -0 "$(cat "$LOGD/pou_watch.pid")" 2>/dev/null; then
  echo "another pou_watch is running (pid $(cat "$LOGD/pou_watch.pid"))" >&2; exit 1
fi
echo $$ > "$LOGD/pou_watch.pid"
trap 'rm -f "$LOGD/pou_watch.pid"' EXIT
T_END=$(( $(date +%s) + MAX_HOURS * 3600 ))
log() { echo "[pou_watch $(date '+%F %T')] $*"; }
submit() {   # $1 dataset, rest: submit_pou.sh options
  local d="$1"; shift
  local out rc
  out=$(bash "$P3/scripts/joint/submit_pou.sh" "$d" "$@" 2>&1); rc=$?
  log "$d: submit_pou.sh $* -> rc $rc: $(echo "$out" | tail -1)"
  return "$rc"
}
jfin_root() {   # production / smoke / unknown for a jfin job id
  local sl
  sl=$(sacct -j "$1" -X -n --format=SubmitLine%2000 2>/dev/null | tr -s ' ')
  if [ -z "$sl" ]; then echo unknown
  elif echo "$sl" | grep -q "JOINT_ROOT=$ROOT[, ]"; then echo production
  elif echo "$sl" | grep -q "JOINT_ROOT="; then echo other
  else echo production; fi                        # no JOINT_ROOT: the template's default root
}
log "watching ${DS[*]} (poll ${POLL}s, until $(date -d @$T_END '+%F %T')), pid $$"
while [ "$(date +%s)" -lt "$T_END" ]; do
  Q=$(squeue -u "$USER" -h -t PD,R,CF -o "%j %i" 2>/dev/null) || { log "squeue failed; retrying"; sleep "$POLL"; continue; }
  for d in "${DS[@]}"; do
    chained=0
    for jf in $(echo "$Q" | awk -v n="jfin_$d" '$1 == n {print $2}' | sort -n); do
      grep -qx "$jf" "$SD/$d.jfin" 2>/dev/null && continue
      kind=$(jfin_root "$jf")
      case "$kind" in
        unknown) continue;;                                     # sacct lag: look again next poll
        other) echo "$jf" >> "$SD/$d.jfin"; log "$d: ignoring jfin $jf (not this root: smoke / test run)";;
        production)
          if submit "$d" --after "$jf"; then echo "$jf" >> "$SD/$d.jfin"; chained=1; fi;;
      esac
    done
    [ "$chained" = 1 ] && continue
    [ -f "$ROOT/$d/_COMPLETE" ] || continue
    [ -f "$ROOT/$d/_POU_COMPLETE.json" ] && [ "$ROOT/$d/_POU_COMPLETE.json" -nt "$ROOT/$d/_COMPLETE" ] && continue
    echo "$Q" | grep -qE "^(jpou|jpoufin)_$d " && continue     # PoU jobs of this dataset queued / running
    m=$(stat -c %Y "$ROOT/$d/_COMPLETE")
    if [ "$(cat "$SD/$d.mtime" 2>/dev/null)" = "$m" ]; then
      [ -f "$SD/$d.failed_$m" ] || { log "$d: PoU jobs for this finalize (mtime $m) ended without _POU_COMPLETE.json; check the jpou_$d logs, then submit_pou.sh $d"; touch "$SD/$d.failed_$m"; }
      continue
    fi
    if submit "$d"; then echo "$m" > "$SD/$d.mtime"; fi
  done
  sleep "$POLL"
done
log "deadline reached (MAX_HOURS=$MAX_HOURS); after any further relaunch run submit_pou.sh <dataset> --after auto"
