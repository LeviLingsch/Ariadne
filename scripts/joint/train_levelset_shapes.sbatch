#!/bin/bash
# Signed level-set fine-tune on the public shape corpus (ABC / Thingi10K / GSO, registry_new_shapes.yaml) + the CFD
# surfaces (19 Oct 2026): train_levelset_ft.sbatch with the shapes registry, explicit dataset weights and the normals of
# both caches (CFD: heightfield_ariadne/normals, corpus: shapes/normals), all staged to node-local disk once.
#   SNAP=$(bash scripts/joint/snapshot_code.sh lsft_shapes) \
#   SNAP=$SNAP OUT=$AE/Ariadne_lsft_shapes DSETS=superwing,drivaernet,abc,thingi10k,gso \
#   ARGS="--datasets superwing:2,drivaernet:1,abc:1.5,thingi10k:1,gso:0.5 --rot-p 1 --rot-datasets abc,thingi10k,gso ..." \
#       sbatch --export=ALL scripts/joint/train_levelset_shapes.sbatch
# ONCE=<dir> (optional): the same run submitted on several GPU types; the first copy to start creates <dir> and runs.
# MESHES=<dir> (optional, with ARGS "--mesh-target ..."): the corpus mesh cache (shapes_mesh_cache.py), staged to $TMPDIR.
#SBATCH --job-name=lsft_shapes
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6G
#SBATCH --tmp=150G
#SBATCH --time=08:00:00
#SBATCH --exclude=node-0
#SBATCH --output=/path/to/scratch/ariadne/levelset_shapes/logs/lsft_shapes_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${OUT:?}"; : "${DSETS:?}"; : "${ARGS:?}"
if [ -n "${ONCE:-}" ]; then
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy of this run started; exiting"; exit 0; }
fi
NORMALS_ROOTS=${NORMALS_ROOTS:-"/path/to/scratch/ariadne/heightfield_ariadne/normals /path/to/scratch/ariadne/shapes/normals"}
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP; out $OUT"
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DSETS" \
              --splits train,val --no-pou --budget-gb 90 --jobs 3) || exit 1
NORMALS_LOCAL=$TMPDIR/ls_normals
mkdir -p "$NORMALS_LOCAL"
T0=$(date +%s)
for d in ${DSETS//,/ }; do
  for s in train val; do
    found=0
    for r in $NORMALS_ROOTS; do
      if [ -f "$r/${d}_${s}_normals.npy" ]; then rsync -aL "$r/${d}_${s}_"* "$NORMALS_LOCAL/"; found=1; break; fi
    done
    [ "$found" = 1 ] || { echo "[job] no normals cache for $d $s in $NORMALS_ROOTS"; exit 1; }
  done
done
echo "[job] normals staged in $(( $(date +%s) - T0 )) s: $(du -sh "$NORMALS_LOCAL" | cut -f1)"
export JOINT_LOCAL NORMALS_LOCAL
MESH_ARG=""
if [ -n "${MESHES:-}" ]; then          # opt-in (--mesh-target): the corpus source meshes, staged once
  T0=$(date +%s)
  for d in ${DSETS//,/ }; do
    [ -d "$MESHES/$d" ] && { mkdir -p "$TMPDIR/meshes/$d"; rsync -a "$MESHES/$d/" "$TMPDIR/meshes/$d/"; }
  done
  echo "[job] meshes staged in $(( $(date +%s) - T0 )) s: $(du -sh "$TMPDIR/meshes" | cut -f1)"
  MESH_ARG="--mesh-root $TMPDIR/meshes"
fi
python scripts/joint/train_levelset_ft.py --joint-root "$JOINT_LOCAL" --normals "$NORMALS_LOCAL" --out "$OUT" $ARGS $MESH_ARG
echo "[job] done"
