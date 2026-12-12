#!/bin/bash
# Joint tokenizer training with the opt-in level-set geometry stream (train_joint.py --geo-*, 22 Oct 2026): as
# train_joint.sbatch, plus the geometry-only datasets (shards without PoU sidecars), the geometry datasets' source-normal
# caches and the shape corpus' meshes, all staged to node-local disk once. GEO empty = the same job without geometry
# (the matched control).
#   SNAP=$(bash scripts/joint/snapshot_code.sh joint_geo)
#   SNAP=$SNAP RUN=<run> DATASETS=<explicit field list> GEO=abc:1.5,thingi10k:1,gso:0.5,superwing:1,drivaernet:1 \
#   STEPS=300000 STOP_AT=30000 EXTRA="..." sbatch --export=ALL --output=<log> scripts/joint/train_joint_geo.sbatch
#   (variables go through the environment + --export=ALL: --export=VAR=a,b would split the comma list)
# Env: SNAP RUN DATASETS GEO STEPS PHASE_A STOP_AT OUT EXTRA (as train_joint.sbatch); GEO_EXTRA (more --geo-* args);
#      REGISTRY (default registry_new_shapes.yaml = the public registry + the shape corpus); ONCE (race-guard dir:
#      the same run submitted on several GPU types, the first copy to start runs); NORMALS_ROOTS; MESHES.
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=28
#SBATCH --mem-per-cpu=6G
#SBATCH --tmp=420G
#SBATCH --time=24:00:00
#SBATCH --exclude=node-0,node-0
set -uo pipefail
: "${SNAP:?SNAP (code snapshot) required}"; : "${RUN:?RUN required}"; : "${DATASETS:?DATASETS required}"
if [ -n "${ONCE:-}" ]; then
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy of this run started; exiting"; exit 0; }
fi
STEPS=${STEPS:-300000}; PHASE_A=${PHASE_A:-10000}; GEO=${GEO:-}
OUT=${OUT:-/path/to/work/ariadne/AE/$RUN}
NORMALS_ROOTS=${NORMALS_ROOTS:-"/path/to/scratch/ariadne/heightfield_ariadne/normals /path/to/scratch/ariadne/shapes/normals"}
MESHES=${MESHES:-/path/to/scratch/ariadne/shapes/meshes}
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:$PYTHONPATH JOINT_CODE_SNAPSHOT=$SNAP
export JOINT_REGISTRY=$SNAP/ariadne/joint/${REGISTRY:-registry_new_shapes.yaml}
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)); snapshot $SNAP ($(cat $SNAP/SNAPSHOT_TIME)); registry $JOINT_REGISTRY; geometry '${GEO}'"
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits train,val \
              --pou-strict --pou-n-max 16,32,64 --budget-gb 320) || { echo "[job] staging FAILED"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
GEO_ARGS=()
if [ -n "$GEO" ]; then
  GNAMES=$(echo "$GEO" | tr ',' '\n' | cut -d: -f1)
  ONLY=$(for d in $GNAMES; do echo ",$DATASETS," | grep -q ",$d," || echo "$d"; done | paste -sd,)
  if [ -n "$ONLY" ]; then          # geometry-only datasets (shape corpus): shards, no PoU sidecars
    ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$ONLY" --splits train,val --no-pou \
      --budget-gb 120 --dest "$JOINT_LOCAL" > /dev/null || { echo "[job] geometry staging FAILED"; exit 1; }
  fi
  GEO_NORMALS_LOCAL=$TMPDIR/geo_normals; mkdir -p "$GEO_NORMALS_LOCAL"
  for d in $GNAMES; do
    for s in train val; do
      found=0
      for r in $NORMALS_ROOTS; do
        if [ -f "$r/${d}_${s}_normals.npy" ]; then rsync -aL "$r/${d}_${s}_"* "$GEO_NORMALS_LOCAL/"; found=1; break; fi
      done
      [ "$found" = 1 ] || { echo "[job] no normals cache for $d $s in $NORMALS_ROOTS"; exit 1; }
    done
  done
  GEO_MESH_LOCAL=$TMPDIR/geo_meshes
  for d in $GNAMES; do
    [ -d "$MESHES/$d" ] && { mkdir -p "$GEO_MESH_LOCAL/$d"; rsync -a "$MESHES/$d/" "$GEO_MESH_LOCAL/$d/"; }
  done
  export GEO_NORMALS_LOCAL GEO_MESH_LOCAL
  GEO_ARGS=(--geo-datasets "$GEO")
  echo "[job] geometry staged: only-geometry datasets '${ONLY}', normals $(du -sh "$GEO_NORMALS_LOCAL" | cut -f1), meshes $(du -sh "$GEO_MESH_LOCAL" 2>/dev/null | cut -f1)"
fi
echo "[job] staged to $JOINT_LOCAL in $(( $(date +%s) - T0 )) s ($(du -sh $JOINT_LOCAL | cut -f1))"
cd "$SNAP"
python scripts/joint/train_joint.py --datasets "$DATASETS" --joint-root "$JOINT_LOCAL" --out "$OUT" --steps "$STEPS" \
  --phase-a-steps "$PHASE_A" ${STOP_AT:+--stop-at $STOP_AT} --resume auto ${GEO_ARGS[@]+"${GEO_ARGS[@]}"} ${GEO_EXTRA:-} ${EXTRA:-}
rc=$?
echo "[job] exit $rc after $(( $(date +%s) - T0 )) s"
exit $rc
