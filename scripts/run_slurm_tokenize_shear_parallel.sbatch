#!/usr/bin/env bash
#SBATCH --job-name=ariadne_tok_shear
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus=rtx_pro_6000:8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=08:00:00
#SBATCH --output=/path/to/home/other_project/slurm/tok_shear_%j.out
#SBATCH --error=/path/to/home/other_project/slurm/tok_shear_%j.err
#
# Parallel tokenization of IEU_3D_CylindricalShearFlow across 8 GPUs.
# Each GPU tokenizes a disjoint member shard (CUDA_VISIBLE_DEVICES=i), then the
# shard files are merged along the member dimension.

set -euo pipefail

source ./setup_env.sh
cd .

CFG=ariadne/configs/model_ae_phaedra_3d_2x.yaml
DATA=ariadne/configs/data_3d_cylindrical_shear.yaml
CKPT=/path/to/home/ariadne/AE/Phaedra_2x/checkpoints/ariadne_2x_79750

SHARD_DIR=/path/to/home/ariadne/tokens/shear_shards
FINAL=/path/to/home/ariadne/tokens/tokens_phaedra_2x_shear.nc
LOG=/path/to/home/other_project/slurm
mkdir -p "$SHARD_DIR" "$LOG"

NMEM=10000
NSHARD=8
PER=$(( (NMEM + NSHARD - 1) / NSHARD ))

echo "[tok-shear] launching $NSHARD shards of ~$PER members across $NSHARD GPUs"
pids=()
for i in $(seq 0 $((NSHARD - 1))); do
    START=$(( i * PER ))
    END=$(( (i + 1) * PER ))
    [ "$END" -gt "$NMEM" ] && END=$NMEM
    [ "$START" -ge "$NMEM" ] && break
    echo "[tok-shear] shard $i: members [$START, $END) on GPU $i"
    CUDA_VISIBLE_DEVICES=$i python scripts/tokenize_dataset.py \
        --config "$CFG" --data "$DATA" --checkpoint "$CKPT" \
        --out_path "$SHARD_DIR/shard_${i}.nc" \
        --member_start "$START" --member_end "$END" \
        --batch_size 8 --num_workers 6 \
        > "$LOG/tok_shear_shard_${i}.log" 2>&1 &
    pids+=($!)
done

# Wait for all shards; fail the job if any shard fails.
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
if [ "$rc" -ne 0 ]; then
    echo "[tok-shear] ERROR: at least one shard failed; see $LOG/tok_shear_shard_*.log" >&2
    exit 1
fi
echo "[tok-shear] all shards done; merging -> $FINAL"

python scripts/merge_token_shards.py --out "$FINAL" --shards "$SHARD_DIR"/shard_*.nc
echo "[tok-shear] DONE -> $FINAL"
