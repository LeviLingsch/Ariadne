#!/usr/bin/env bash
#SBATCH --job-name=tg_final
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=02:00:00
#SBATCH --output=tg_final_%j.out
#SBATCH --error=tg_final_%j.err
#
# Taylor-Green wrap-up: backfill the 16^3 arm into W&B, then re-render the
# reference / 16^3 / 8^3 side-by-sides from the CONVERGED checkpoints.
#
# The earlier render (job 10971342) used mid-training checkpoints, which
# flattered the 8^3 arm - it was further along its cosine schedule than the
# 16^3 arm at the time. Both are annealed to ~0 now, so this is the honest
# comparison.
#
# Submit gated on training:
#   sbatch --dependency=afterok:<trainjob>_0 scripts/run_slurm_tg_render.sh

set -euo pipefail
source ./setup_env.sh
cd .

AE=/path/to/home/ariadne/AE
PY=/path/to/venv/bin/python

# Final checkpoint step per arm, read from the TRAINING LOG rather than by
# listing the checkpoint dir. The work dir is a FUSE mount that can take
# minutes to list from a login node (and stalled outright while training was
# hammering it); the log's last "Saving checkpoint N." line is the same fact,
# available locally and instantly.
last_ckpt_step () {
  grep -oE '^Saving checkpoint [0-9]+\.' "$1" | grep -oE '[0-9]+' | tail -1
}

LOG16=${TG_LOG_16:-p3d_tg_10959255_0.out}
LOG8=${TG_LOG_8:-p3d_tg_10959255_1.out}
STEP16=$(last_ckpt_step "$LOG16")
STEP8=$(last_ckpt_step "$LOG8")
[ -n "$STEP16" ] && [ -n "$STEP8" ] || { echo "could not parse checkpoint steps"; exit 1; }

echo "=== TG wrap-up | $(date) ==="
echo "    16cubed final checkpoint: ${STEP16}"
echo "    8cubed  final checkpoint: ${STEP8}"

echo
# [1/2] W&B backfill already completed on the first attempt of this job
# (run 1febtahw, 320 steps). Set TG_BACKFILL=1 to redo it; skipped by default so
# a render retry does not create a duplicate run.
if [ "${TG_BACKFILL:-0}" = "1" ]; then
  echo "--- [1/2] W&B backfill: 16cubed ---"
  $PY scripts/wandb_backfill.py \
    --log "${TG_LOG_16:-p3d_tg_10959255_0.out}" \
    --notes "Taylor-Green 16^3 arm (4096 tokens/volume)." \
    --tags backfill,taylorgreen,phaedra,16cubed
else
  echo "--- [1/2] W&B backfill: already done (run 1febtahw), skipping ---"
fi

echo "--- [2/2] re-render from converged checkpoints ---"
$PY scripts/render_recons_3d.py \
  --data ariadne/configs/data_3d_taylorgreen.yaml \
  --member 9820 \
  --times 0 10 20 30 40 50 \
  --upsample 4 \
  --out eval_out/tg_render_final \
  --models \
    "16^3=ariadne/configs/model_ae_phaedra_3d_tg_16cubed.yaml=$AE/Phaedra_TG_16cubed/checkpoints/ariadne_TG_16cubed_${STEP16}" \
    "8^3=ariadne/configs/model_ae_phaedra_3d_tg_8cubed.yaml=$AE/Phaedra_TG_8cubed/checkpoints/ariadne_TG_8cubed_${STEP8}"

echo "=== finished $(date) ==="
