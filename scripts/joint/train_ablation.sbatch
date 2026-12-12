#!/bin/bash
# Public-data ablation runs (26 Oct 2026; renders/ablations_public): one link of a FIELDS-ONLY train_joint.py run, i.e.
# train_joint_geo.sbatch with GEO empty, plus two guards for raced / chained links:
#   * exit at once if the run already finished ($OUT/ckpt_final.pt), so a spare link never stages the data;
#   * BRANCH_FROM=<checkpoint>: a run branched from another run's checkpoint (the control's phase-A checkpoint
#     ckpt_step10000.pt for ablations that change phase B only). The first link that trains copies it to
#     $OUT/ckpt_last.pt, and --resume auto continues from it with its optimizer state, step and schedule.
#   SNAP=$(bash scripts/joint/snapshot_code.sh <name>)
#   SNAP=$SNAP RUN=<run> DATASETS=<field list> STEPS=300000 STOP_AT=100000 EXTRA="..." [BRANCH_FROM=<ckpt>] \
#   ONCE=<race-guard dir> sbatch --export=ALL --gpus=rtx_4090:1 --output=<log> scripts/joint/train_ablation.sbatch
# Env as train_joint_geo.sbatch (SNAP RUN DATASETS STEPS PHASE_A STOP_AT OUT EXTRA REGISTRY ONCE) + BRANCH_FROM.
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6G
#SBATCH --tmp=420G
#SBATCH --time=24:00:00
#SBATCH --exclude=node-0,node-0
set -uo pipefail
: "${SNAP:?SNAP (code snapshot) required}"; : "${RUN:?RUN required}"
OUT=${OUT:-/path/to/work/ariadne/AE/$RUN}
if [ -f "$OUT/ckpt_final.pt" ]; then echo "[job] $OUT/ckpt_final.pt exists: the run is finished; exiting"; exit 0; fi
if [ -n "${ONCE:-}" ]; then
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy of this link started; exiting"; exit 0; }
fi
if [ -n "${BRANCH_FROM:-}" ] && [ ! -f "$OUT/ckpt_last.pt" ]; then
  mkdir -p "$OUT"
  cp "$BRANCH_FROM" "$OUT/.ckpt_last.pt.branch" && mv "$OUT/.ckpt_last.pt.branch" "$OUT/ckpt_last.pt" \
    || { echo "[job] branch copy of $BRANCH_FROM FAILED"; exit 1; }
  echo "[job] branched: $BRANCH_FROM -> $OUT/ckpt_last.pt (md5 $(md5sum < "$OUT/ckpt_last.pt" | cut -c1-16))"
fi
export OUT GEO=
unset ONCE                    # the guard is taken here; train_joint_geo.sbatch must not take it again
exec bash "$SNAP/scripts/joint/train_joint_geo.sbatch"
