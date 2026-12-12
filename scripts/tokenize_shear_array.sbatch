#!/usr/bin/env bash
#SBATCH --job-name=tok_shear_array
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/home/other_project/slurm/tok_shear_arr_%A_%a.out
#SBATCH --error=/path/to/home/other_project/slurm/tok_shear_arr_%A_%a.err
#
# Job ARRAY: each task is a single-GPU job that tokenizes one member shard.
# Submit with the array size = number of shards, e.g.
#     sbatch --array=0-7 scripts/tokenize_shear_array.sbatch
# Each task needs only 1 GPU (schedulable independently, across nodes), so the
# whole set starts far sooner than one 8-GPU-on-one-node allocation. Add a
# concurrency cap with e.g. --array=0-31%8 to run at most 8 at a time.
# A separate dependent merge job (merge_shear.sbatch) stitches the shards.

set -euo pipefail

source ./setup_env.sh
cd .

CFG=ariadne/configs/model_ae_phaedra_3d_2x.yaml
DATA=ariadne/configs/data_3d_cylindrical_shear.yaml
CKPT=/path/to/home/ariadne/AE/Phaedra_2x/checkpoints/ariadne_2x_79750
SHARD_DIR=/path/to/home/ariadne/tokens/shear_shards
mkdir -p "$SHARD_DIR"

NMEM=10000                                   # members in the source dataset
NSHARD=${SLURM_ARRAY_TASK_COUNT:-1}          # = array size
i=${SLURM_ARRAY_TASK_ID:-0}
PER=$(( (NMEM + NSHARD - 1) / NSHARD ))
START=$(( i * PER ))
END=$(( (i + 1) * PER ))
[ "$END" -gt "$NMEM" ] && END=$NMEM
if [ "$START" -ge "$NMEM" ]; then
    echo "[shard $i] start $START >= NMEM $NMEM; nothing to do"; exit 0
fi

echo "[shard $i/$NSHARD] members [$START, $END) on $(hostname)"
python scripts/tokenize_dataset.py \
    --config "$CFG" --data "$DATA" --checkpoint "$CKPT" \
    --out_path "$SHARD_DIR/shard_${i}.nc" \
    --member_start "$START" --member_end "$END" \
    --batch_size 8 --num_workers 6
echo "[shard $i] done -> $SHARD_DIR/shard_${i}.nc"
