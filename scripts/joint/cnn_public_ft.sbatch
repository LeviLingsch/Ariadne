#!/bin/bash
# Train one CNN baseline on the public registry's grid training sets (scripts/joint/finetune_cnn.py), from a code
# snapshot; the datasets' train / val splits staged to node-local disk once (public-data redo of the matched CNN
# baselines, 26 Oct 2026). Values: the final Ariadne run's FieldCodec records.
#   MODEL p2d (2D grids: riemann2d, ieu2d_gauss, awa2d_layer, pdebench_cns2d) | conv2x | conv4x (3D grids: shear3d,
#         gencfd_tg3d, gencfd_cloudshock3d, well_tgc64);  INIT base | scratch;  STEPS;  EXTRA more finetune_cnn args
#   ONCE  run-once dir: the first copy to start creates it and writes its job id to $ONCE/job, later copies exit
#   SNAP=<snapshot> MODEL=conv2x INIT=scratch STEPS=100000 OUT=$AE/CNN_pub_conv2x ONCE=<dir> \
#   sbatch --job-name=cnnpub_conv2x --gpus=rtx_4090:1 --export=ALL scripts/joint/cnn_public_ft.sbatch
#SBATCH --job-name=cnnpub
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=120G
#SBATCH --time=24:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/cnn_public/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${MODEL:?MODEL required}"; : "${OUT:?OUT required}"
if [ -n "${ONCE:-}" ]; then
  mkdir "$ONCE" 2>/dev/null || { echo "[job] another copy started; exiting"; exit 0; }
  echo "$SLURM_JOB_ID" > "$ONCE/job"
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-}
echo "[job] $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
if [ "$MODEL" = "p2d" ]; then DS=riemann2d,ieu2d_gauss,awa2d_layer,pdebench_cns2d
else DS=shear3d,gencfd_tg3d,gencfd_cloudshock3d,well_tgc64; fi
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DS" --splits train,val \
              --no-pou | tail -1) || { echo "[job] staging FAILED"; exit 1; }
echo "[job] staged $DS to $JOINT_LOCAL in $(( $(date +%s) - T0 )) s"
cd "$SNAP"
python scripts/joint/finetune_cnn.py --model "$MODEL" --init "${INIT:-base}" --steps "${STEPS:-40000}" --datasets "$DS" \
    --ariadne-config /path/to/work/ariadne/AE/Ariadne_public_fields_geo/config.json \
    --joint-root "$JOINT_LOCAL" --out "$OUT" ${EXTRA:-}
rc=$?
echo "[job] exit $rc after $(( $(date +%s) - T0 )) s"
exit $rc
