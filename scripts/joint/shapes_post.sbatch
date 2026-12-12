#!/bin/bash
# Post-processing of the shape corpus (19 Oct 2026): (1) normals cache in the heightfield_normals_cache.py format
# (<name>_<split>_normals.npy + _ptr.npy, read by levelset_codec.NormalsCache / train_levelset_ft.py --normals) from
# the shard fields (opt-in normals_fields branch), (2) curvature / thin-part statistics vs SuperWing / DrivAerNet++.
#   SNAP=$SNAP DSETS=gso,thingi10k STATS=gso,thingi10k,superwing,drivaernet sbatch --export=ALL scripts/joint/shapes_post.sbatch
#SBATCH --job-name=shapes_post
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/shapes/logs/shapes_post_%j.out
set -euo pipefail
: "${SNAP:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh" >/dev/null
export PYTHONPATH=$SNAP OMP_NUM_THREADS=1 JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
OUT=/path/to/scratch/ariadne/shapes
echo "[job] $SLURM_JOB_ID on $(hostname); normals ${DSETS:-none}; stats ${STATS:-none}"
if [ -n "${DSETS:-}" ]; then
  python -I scripts/joint/heightfield_normals_cache.py --datasets "$DSETS" --splits train,val,test --workers 16 \
    --out "$OUT/normals"
fi
if [ -n "${STATS:-}" ]; then
  python -I scripts/joint/shapes_geometry_stats.py --datasets "$STATS" --split train --n "${N_STATS:-300}" \
    --workers 16 --out "$OUT/analysis${STATS_TAG:-}" --render "${RENDER:-$OUT/analysis${STATS_TAG:-}/png}"
fi
echo "[job] done"
