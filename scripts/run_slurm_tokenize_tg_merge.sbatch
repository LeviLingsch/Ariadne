#!/usr/bin/env bash
#SBATCH --job-name=p3d_tok_merge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_3090:1
#SBATCH --mem-per-cpu=8G
#SBATCH --time=01:00:00
#SBATCH --output=./tok_tg_merge_%j.out
#SBATCH --error=./tok_tg_merge_%j.err
#
# Merge the per-shard token files into one .nc, then copy it to the work dir.
#
# THE GPU REQUEST IS DELIBERATE AND UNUSED. This job is pure CPU/IO, but the
# CPU-only partitions were backed up ~5 h longer than the GPU ones (measured:
# CPU-only start 01:13 vs 20:28 for any GPU request, and the shape of the CPU
# request made no difference). One briefly-held GPU buys ~5 h of wall clock.
# If the CPU queue is short when you run this, drop the --gpus line.
#
# Submit gated on the array:
#   sbatch --dependency=afterok:<arrayjobid> scripts/run_slurm_tokenize_tg_merge.sbatch

set -euo pipefail
source ./setup_env.sh
cd .

TAG=${TOK_TAG:-tg_16cubed}
NSHARD=${TOK_NSHARD:-8}
SHARD_DIR=$SCRATCH/ariadne/tokens/${TAG}_shards
STAGED=$SCRATCH/ariadne/tokens/tokens_phaedra_${TAG}.nc
FINAL=/path/to/home/ariadne/tokens/tokens_phaedra_${TAG}.nc

found=$(ls -1 "$SHARD_DIR"/shard_*.nc 2>/dev/null | wc -l)
echo "=== merge TG tokens | $(date) ==="
echo "    shards found: $found / $NSHARD  in $SHARD_DIR"
if [ "$found" -ne "$NSHARD" ]; then
    echo "ERROR: expected $NSHARD shards, found $found - refusing to merge a partial corpus." >&2
    exit 1
fi

python scripts/merge_token_shards.py --out "$STAGED" --shards "$SHARD_DIR"/shard_*.nc
ls -la "$STAGED"

echo "[merge] copying to work dir -> $FINAL"
mkdir -p "$(dirname "$FINAL")"
cp "$STAGED" "$FINAL"

echo "[merge] verifying the copy…"
python - "$FINAL" <<'PY'
import sys, netCDF4 as nc
d = nc.Dataset(sys.argv[1])
tv = [v for v in d.variables if v.startswith("tokens_")]
print(f"  members={d.dimensions['member'].size} time={d.dimensions['time'].size} "
      f"grid={d.dimensions['tx'].size}^3")
print(f"  token vars: {tv}")
print(f"  split_mode={getattr(d,'split_mode','<unset>')} "
      f"n_train={len(getattr(d,'train_members','').split(','))} "
      f"n_val={len(getattr(d,'val_members','').split(','))} "
      f"n_test={len(getattr(d,'test_members','').split(','))}")
for s in ("morph", "amp"):
    k = f"{s}_codebook_size"
    if hasattr(d, k):
        print(f"  {s}: codebook={getattr(d,k)} levels={getattr(d, f'{s}_fsq_levels', '?')}")
PY
echo "[merge] DONE  staged=$STAGED  final=$FINAL"
echo "=== finished $(date) ==="
