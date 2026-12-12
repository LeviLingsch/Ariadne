#!/usr/bin/env bash
#SBATCH --job-name=merge_shear
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/home/other_project/slurm/merge_shear_%j.out
#SBATCH --error=/path/to/home/other_project/slurm/merge_shear_%j.err
#
# CPU-only merge of the shear token shards. Submit with a dependency on the
# tokenization array so it runs only after every shard succeeds:
#     sbatch --dependency=afterok:<array_jobid> scripts/merge_shear.sbatch
# No GPU -> schedules immediately once the shards are done.

set -euo pipefail

source ./setup_env.sh
cd .

SHARD_DIR=/path/to/home/ariadne/tokens/shear_shards
FINAL=/path/to/home/ariadne/tokens/tokens_phaedra_2x_shear.nc

echo "[merge] shards in $SHARD_DIR:"; ls -la "$SHARD_DIR"/shard_*.nc
python scripts/merge_token_shards.py --out "$FINAL" --shards "$SHARD_DIR"/shard_*.nc
echo "[merge] DONE -> $FINAL"
