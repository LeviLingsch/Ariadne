#!/bin/bash
# Geometry compression with a (fine-tuned) checkpoint on the test items, then the Draco / G-PCC baselines on the same
# items (scripts/joint/geometry_codec.py + geometry_codec_baselines.py), one GPU (the baselines are CPU-only).
#   SNAP=$(bash scripts/joint/snapshot_code.sh geomft_eval) \
#   SNAP=$SNAP CKPT=$AE/Ariadne_geomft_geo/ckpt_final.pt OUT=$SCRATCH/ariadne/geometry_codec_ft \
#       RUNS="superwing:507 drivaernet:76 nasa_crm:22" sbatch --export=ALL scripts/joint/geometry_ft_eval.sbatch
# Optional: EXTRA (geometry_codec.py arguments for every item), EXTRA_<dataset> (for one dataset), REUSE (a directory with
# the items' Draco / G-PCC rows: geometry_codec_baselines.py --reuse), BL_EXTRA (more baselines arguments),
# BASELINES=0 (skip the baselines).
#SBATCH --job-name=geomft_eval
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=06:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/geometry_ft/logs/geomft_eval_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${CKPT:?}"; : "${OUT:?}"; : "${RUNS:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
mkdir -p "$OUT"
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP; ckpt $CKPT"
for r in $RUNS; do
  eval "XDS=\${EXTRA_${r%%:*}:-}"            # optional per-dataset arguments, e.g. EXTRA_nasa_crm="--b-bits 7,8,9,10,11,12"
  python scripts/joint/geometry_codec.py --dataset "${r%%:*}" --item "${r##*:}" --out "$OUT" --ckpt "$CKPT" ${EXTRA:-} $XDS
done
if [ "${BASELINES:-1}" = 1 ]; then
  for r in $RUNS; do
    python scripts/joint/geometry_codec_baselines.py --dir "$OUT" --run "${r%%:*}_${r##*:}" ${REUSE:+--reuse "$REUSE"} ${BL_EXTRA:-} \
      > "$OUT/codecs_${r%%:*}_${r##*:}.log" 2>&1 || echo "[job] baselines failed for $r (see log)"
    tail -3 "$OUT/codecs_${r%%:*}_${r##*:}.log"
  done
fi
echo "[job] done"
