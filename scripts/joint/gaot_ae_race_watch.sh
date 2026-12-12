#!/bin/bash
# Cancel the pending race copies of GAOT-AE runs once one copy has started (its run-once dir
# $SCRATCH/ariadne/gaot_ae/once/<tag>_<dataset> exists). Job names are gaot_<tag>_<dataset>. Loops every 2 min while
# any gaot_* job is pending; run detached:  nohup setsid bash scripts/joint/gaot_ae_race_watch.sh > .../race_watch.log 2>&1 &
R=${SCRATCH:-/path/to/scratch/$USER}/ariadne/gaot_ae
while :; do
  pend=$(squeue -u "$USER" -h -t PENDING -o "%i %j" | awk '$2 ~ /^gaot_/')
  [ -z "$pend" ] && { echo "$(date '+%F %T') no pending gaot jobs: exit"; exit 0; }
  while read -r id name; do
    key=${name#gaot_}
    if [ -d "$R/once/$key" ]; then scancel "$id" && echo "$(date '+%F %T') cancelled pending copy $id ($name)"; fi
  done <<< "$pend"
  sleep 120
done
