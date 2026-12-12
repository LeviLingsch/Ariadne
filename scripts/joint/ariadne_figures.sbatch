#!/bin/bash
# Ariadne reconstruction overview (scripts/joint/ariadne_figures.py all) as one GPU job, from a code snapshot, with the
# test/calib shards staged to node-local disk first.
#
#   check run (5 training datasets, 8 OOD):
#   SNAP=$(bash scripts/joint/snapshot_code.sh ariadne_fig_check)
#   SNAP=$SNAP CKPT=$AE/Joint_check_v1/ckpt_step30000.pt TRAIN=riemann2d,shear3d,cone2d,nasa_crm,team7_cc \
#     OOD_PLANNED=ieu2d_gauss,tg3d,naca2412 OOD_HELDOUT=alc2d_sin,well_mhd64,hea2d_lsin,shift_pump,team24 \
#     LABEL="check run: 5 training datasets, 30k steps" \
#     EXTRA="--reuse-eval ./renders/joint_eval_check/Joint_check_v1/step30000 --check-prior" \
#     sbatch --export=ALL scripts/joint/ariadne_figures.sbatch
#   full model (19 training datasets; only the 5 held-out ones are OOD):
#   SNAP=$SNAP CKPT=$AE/Ariadne_v1/ckpt_final.pt TRAIN=role:train OOD_PLANNED= OOD_HELDOUT=role:heldout \
#     LABEL="full model" OUT=./renders/ariadne_overview_full \
#     EXTRA="--reuse-eval ./renders/joint_eval --check-prior" \
#     sbatch --export=ALL scripts/joint/ariadne_figures.sbatch
# Variables: SNAP, CKPT, TRAIN (required); OOD_PLANNED, OOD_HELDOUT, LABEL, OUT (default renders/ariadne_overview of the
# LIVE repo), CACHE (default $SCRATCH/ariadne/ariadne_figures/<run>_<ckpt stem>), EXTRA (more ariadne_figures.py args).
#SBATCH --job-name=ariadne_fig
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=150G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/scratch/ariadne/ariadne_figures/logs/ariadne_fig_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${CKPT:?CKPT required}"; : "${TRAIN:?TRAIN required}"
LIVE=.
OUT=${OUT:-$LIVE/renders/ariadne_overview}
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:$PYTHONPATH
echo "[job] $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) snapshot $SNAP"
DATASETS=$(echo "$TRAIN,${OOD_PLANNED:-},${OOD_HELDOUT:-}" | tr -s ',' | sed 's/^,//; s/,$//')
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits test,calib \
              --pou-strict --pou-n-max 24,32 --budget-gb 150) || { echo "[job] staging FAILED"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
echo "[job] staged $DATASETS in $(( $(date +%s) - T0 )) s -> $JOINT_LOCAL"
cd "$SNAP"
python scripts/joint/ariadne_figures.py all --ckpt "$CKPT" --train-datasets "$TRAIN" \
  --ood-planned "${OOD_PLANNED:-}" --ood-heldout "${OOD_HELDOUT:-}" --label "${LABEL:-}" --out "$OUT" \
  ${CACHE:+--cache "$CACHE"} --joint-root "$JOINT_LOCAL" ${EXTRA:-}
rc=$?
echo "[job] exit $rc, total $(( $(date +%s) - T0 )) s"
exit $rc
