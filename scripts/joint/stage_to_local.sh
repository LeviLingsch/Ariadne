#!/bin/bash
# Stage finalized joint-tokenizer shards AND their PoU-pair sidecars from Lustre ($SCRATCH) to node-local disk ONCE
# at job start; the job then reads only from local disk. Idempotent: a second call with the same selection returns
# immediately.
#
# In a training job (request the disk:  #SBATCH --tmp=400G   -- registry budget.request_tmp_gb):
#   source ./setup_env.sh
#   export PYTHONPATH=.:$PYTHONPATH
#   JOINT_LOCAL=$(bash ./scripts/joint/stage_to_local.sh \
#                   --datasets role:train --splits train,val --pou-strict) || exit 1
#   export JOINT_POU_STRICT=1                            # PouCache raises on a missing / stale sidecar
#   python train.py --joint-root "$JOINT_LOCAL"          # JointDataset(name, root=JOINT_LOCAL); PouCache(ds)
# Evaluation job:  --datasets all --splits test,calib   (#SBATCH --tmp=150G)
#
# PoU sidecars (ariadne/joint/pou_cache.py): the manifests do not list them, so they are selected separately
# (scripts/joint/build_pou_cache.py stage-list: the VALID sidecars of the selected point datasets' shards and shared
# geometries, plus _POU_COMPLETE.json), copied in the same rsync, counted in the budget / disk checks, and each staged
# sidecar's consistency key is re-checked against the STAGED shard. Missing / stale sidecars are reported on stderr
# (WARNING lines); with --pou-strict they abort the staging.
#
# Options
#   --datasets SEL   all | role:train | role:heldout | type:mesh2d | grid2d | name,name,...   (default role:train)
#   --splits LIST    comma list of train,val,test,calib                                        (default train,val)
#   --dest DIR       local root (default $TMPDIR/joint; refuses to run on Lustre/home paths)
#   --root DIR       source root (default $JOINT_ROOT or $SCRATCH/ariadne/joint_cache)
#   --jobs N         parallel rsync streams, one per dataset (default 4)
#   --budget-gb G    refuse if the selection (shards + sidecars) is bigger (default: registry budget.train_stage_gb,
#                    or eval_stage_gb when the splits include test/calib)
#   --no-pou         do not stage PoU sidecars
#   --pou-overlap F  overlap of the sidecars (default 0.5)
#   --pou-n-max L    only the sidecars of these n_max, comma list (default: every cached n_max)
#   --pou-strict     fail if any selected point dataset has a missing / stale sidecar
# stdout: the local root on the LAST line. Everything else goes to stderr.
set -euo pipefail

SEL=role:train
SPLITS=train,val
DEST=""
ROOT="${JOINT_ROOT:-${SCRATCH:-/path/to/scratch/$USER}/ariadne/joint_cache}"
JOBS=4
BUDGET=""
POU=1
POU_OV=0.5
POU_NMAX=""
POU_STRICT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --datasets) SEL="$2"; shift 2;;
    --splits) SPLITS="$2"; shift 2;;
    --dest) DEST="$2"; shift 2;;
    --root) ROOT="$2"; shift 2;;
    --jobs) JOBS="$2"; shift 2;;
    --budget-gb) BUDGET="$2"; shift 2;;
    --no-pou) POU=0; shift;;
    --pou-overlap) POU_OV="$2"; shift 2;;
    --pou-n-max) POU_NMAX="$2"; shift 2;;
    --pou-strict) POU_STRICT=1; shift;;
    *) echo "stage_to_local: unknown option $1" >&2; exit 2;;
  esac
done
log() { echo "[stage $(date +%H:%M:%S)] $*" >&2; }

if [ -z "$DEST" ]; then
  [ -n "${TMPDIR:-}" ] || { log "TMPDIR unset: request node-local disk with #SBATCH --tmp=<size> or pass --dest"; exit 1; }
  DEST="$TMPDIR/joint"
fi
case "$DEST" in
  /path/to/*|/cluster) log "refusing --dest $DEST: that is Lustre/NFS, not node-local disk"; exit 1;;
esac
mkdir -p "$DEST"

# ARIADNE may be overridden (e.g. a job's code snapshot: ARIADNE=$SNAP bash $SNAP/scripts/joint/stage_to_local.sh)
ARIADNE=${ARIADNE:-.}
export PYTHONPATH="$ARIADNE:${PYTHONPATH:-}"
if ! python -c "import h5py, yaml" 2>/dev/null; then
  # shellcheck disable=SC1091
  source "$ARIADNE/setup_env.sh" >/dev/null 2>&1
  export PYTHONPATH="$ARIADNE:${PYTHONPATH:-}"
fi
RUN="python -m ariadne.joint.run"
POUPY="python $ARIADNE/scripts/joint/build_pou_cache.py"
POU_ARGS=(--datasets "$SEL" --splits "$SPLITS" --root "$ROOT" --overlap "$POU_OV")
[ -z "$POU_NMAX" ] || POU_ARGS+=(--n-max "$POU_NMAX")

if [ "$POU" = 1 ]; then POUKEY="pou=ov$POU_OV${POU_NMAX:+ n_max=$POU_NMAX}"; else POUKEY="pou=none"; fi
KEY="datasets=$SEL splits=$SPLITS root=$ROOT $POUKEY"
if [ -f "$DEST/_STAGE_COMPLETE" ] && grep -qxF "$KEY" "$DEST/_STAGE_COMPLETE"; then
  log "already staged ($KEY)"
  echo "$DEST"; exit 0
fi

WORK=$(mktemp -d "$DEST/.stage.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
timeout 600 $RUN stage-list --datasets "$SEL" --splits "$SPLITS" --root "$ROOT" > "$WORK/all.tsv"
: > "$WORK/pou.tsv"
if [ "$POU" = 1 ]; then
  STRICT_ARG=(); [ "$POU_STRICT" = 0 ] || STRICT_ARG=(--strict)
  T0=$(date +%s)
  if ! timeout 1800 $POUPY stage-list "${POU_ARGS[@]}" "${STRICT_ARG[@]}" > "$WORK/pou.tsv"; then
    log "PoU sidecar listing failed (--pou-strict and missing / stale sidecars, or an error above)"; exit 1
  fi
  log "listed $(wc -l < "$WORK/pou.tsv") PoU files in $(( $(date +%s) - T0 ))s"
fi
SHARD_B=$(awk -F'\t' '{s += $3} END {printf "%.0f", s}' "$WORK/all.tsv")
POU_B=$(awk -F'\t' '{s += $3} END {printf "%.0f", s}' "$WORK/pou.tsv")
TOTAL=$(awk -v a="$SHARD_B" -v b="$POU_B" 'BEGIN {printf "%.0f", a + b}')
NFILES=$(wc -l < "$WORK/all.tsv")
NPOU=$(wc -l < "$WORK/pou.tsv")
if [ -z "$BUDGET" ]; then
  BUDGET=$(python - "$SPLITS" <<'EOF'
import sys
from ariadne.joint.registry import load_registry
b = load_registry().budget
sp = set(sys.argv[1].split(","))
print(b["eval_stage_gb"] if sp & {"test", "calib"} else b["train_stage_gb"])
EOF
)
fi
TOTAL_GB=$(awk -v t="$TOTAL" 'BEGIN {printf "%.1f", t / 1e9}')
log "selection: $NFILES files $(awk -v t="$SHARD_B" 'BEGIN {printf "%.1f", t / 1e9}') GB + $NPOU PoU files" \
    "$(awk -v t="$POU_B" 'BEGIN {printf "%.1f", t / 1e9}') GB = $TOTAL_GB GB ($KEY), budget $BUDGET GB"
if awk -v t="$TOTAL" -v b="$BUDGET" 'BEGIN {exit !(t > b * 1e9)}'; then
  log "selection exceeds the staging budget ($TOTAL_GB > $BUDGET GB): narrow --datasets/--splits/--pou-n-max," \
      "pass --budget-gb, or --no-pou"
  exit 1
fi
HAVE=$(du -sb "$DEST" 2>/dev/null | awk '{print $1}')
AVAIL=$(df -B1 --output=avail "$DEST" | tail -1 | tr -d ' ')
NEED=$(awk -v t="$TOTAL" -v h="${HAVE:-0}" 'BEGIN {n = t - h; if (n < 0) n = 0; printf "%.0f", n * 1.02 + 2e9}')
if [ "$AVAIL" -lt "$NEED" ]; then
  log "not enough local disk: need $((NEED / 1000000000)) GB, $((AVAIL / 1000000000)) GB free on $DEST"
  exit 1
fi

cat "$WORK/all.tsv" "$WORK/pou.tsv" | cut -f1 | sort -u > "$WORK/datasets"
while read -r ds; do
  cat "$WORK/all.tsv" "$WORK/pou.tsv" | awk -F'\t' -v d="$ds" '$1 == d {print $2}' | sort -u > "$WORK/files.$ds"
done < "$WORK/datasets"
export ROOT DEST WORK
T0=$(date +%s)
xargs -P "$JOBS" -I{} bash -c '
  ds="{}"; mkdir -p "$DEST/$ds"
  rsync -a --files-from="$WORK/files.$ds" "$ROOT/$ds/" "$DEST/$ds/" || { echo "[stage] rsync failed for $ds" >&2; exit 1; }
' < "$WORK/datasets"
T1=$(date +%s)
DT=$((T1 - T0)); [ "$DT" -gt 0 ] || DT=1
log "copied in ${DT}s ($(awk -v t="$TOTAL" -v d="$DT" 'BEGIN {printf "%.2f", t / d / 1e9}') GB/s)"
timeout 1200 $RUN verify-local --datasets "$SEL" --splits "$SPLITS" --dest "$DEST" --root "$ROOT" > "$WORK/verified"
log "verified $(awk '{printf "%.1f", $1 / 1e9}' "$WORK/verified") GB (sizes match the manifests)"
if [ "$POU" = 1 ] && [ "$NPOU" -gt 0 ]; then
  timeout 1800 $POUPY verify-local "${POU_ARGS[@]}" --dest "$DEST" --list "$WORK/pou.tsv" > "$WORK/pou_verified"
  log "verified $(awk '{printf "%.2f", $1 / 1e9}' "$WORK/pou_verified") GB of PoU sidecars (sizes + consistency" \
      "keys against the staged shards)"
fi
echo "$KEY" >> "$DEST/_STAGE_COMPLETE"
echo "$DEST"
