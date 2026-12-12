#!/bin/bash
# latent_patch_figure.py on one GPU: MODE=compute (the four settings of one 2D grid item + probes of a few patches,
# ~15 min per patch on an A100) or MODE=sphere (one patch's sphere / amplitude / scan probes from compute's latents);
# POST = a second call after a successful first one (e.g. the plot).
#   ONCE=$SCRATCH/ariadne/latent_patch/once_<tag> MODE=sphere EXTRA="--data <npz> --leaf 440 --half 1" \
#   POST="plot --data <npz> --leaf 440 --half 1" sbatch --export=ALL --gpus=a100_80gb:1 scripts/joint/latent_patch_figure.sbatch
#SBATCH --job-name=latpatch
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=02:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/latent_patch/logs/%x_%j.out
set -uo pipefail
if [ -n "${ONCE:-}" ]; then mkdir "$ONCE" 2>/dev/null || { echo "[job] another copy started; exiting"; exit 0; }; fi
REPO=.
source "$REPO/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$REPO:${PYTHONPATH:-}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$REPO"
python scripts/joint/latent_patch_figure.py ${MODE:-compute} ${EXTRA:-}
rc=$?
if [ $rc -eq 0 ] && [ -n "${POST:-}" ]; then python scripts/joint/latent_patch_figure.py $POST; rc=$?; fi
echo "[job] exit $rc"
exit $rc
