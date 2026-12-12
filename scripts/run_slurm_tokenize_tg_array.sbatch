#!/usr/bin/env bash
#SBATCH --job-name=p3d_tok_tg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_4090:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=02:00:00
#SBATCH --array=0-7
#SBATCH --output=./tok_tg_%A_%a.out
#SBATCH --error=./tok_tg_%A_%a.err
#
# Tokenize IEU_3D_TaylorGreenN32T50 with the converged 16^3 Phaedra tokenizer.
# One ARRAY TASK per member shard, ONE GPU each - they schedule independently
# instead of waiting for 8 free GPUs on a single node. That difference is large:
# a whole-node --gpus=rtx_4090:8 request estimated a ~6 h wait for ~32 min of
# work, while single-GPU tasks start in ~2 h. Merge with
# run_slurm_tokenize_tg_merge.sbatch once the array completes.
#
# GRES NAME: must be the SHORT alias `rtx_4090`. The full gres name
# (`nvidia_geforce_rtx_4090`) does NOT error - Slurm silently strips the type
# and gives you any GPU (verified: a "4090" request landed on an RTX 3090).
# Sanity-check that NodeList is node-0 if you change this.
#
#   sbatch scripts/run_slurm_tokenize_tg_array.sbatch

set -euo pipefail
source ./setup_env.sh
cd .

# Model/checkpoint are overridable so a re-tokenisation with a different arm
# reuses this script rather than forking it. Defaults = the original baseline.
#   TOK_TAG=tg_16cubed_spec \
#   TOK_CFG=ariadne/configs/model_ae_phaedra_3d_tg_16cubed_spec.yaml \
#   TOK_CKPT=.../Phaedra_TG_16cubed_spec/checkpoints/ariadne_TG_16cubed_spec_79750 \
#     sbatch scripts/run_slurm_tokenize_tg_array.sbatch
CFG=${TOK_CFG:-ariadne/configs/model_ae_phaedra_3d_tg_16cubed.yaml}
DATA=${TOK_DATA:-ariadne/configs/data_3d_taylorgreen.yaml}
CKPT=${TOK_CKPT:-/path/to/home/ariadne/AE/Phaedra_TG_16cubed/checkpoints/ariadne_TG_16cubed_79750}

TAG=${TOK_TAG:-tg_16cubed}
NMEM=${TOK_NMEM:-10000}      # ALL members; the train/val/test split is recorded as metadata
NSHARD=${TOK_NSHARD:-8}
BS=${TOK_BS:-16}
NW=${TOK_NW:-6}

i=${SLURM_ARRAY_TASK_ID:-0}
PER=$(( (NMEM + NSHARD - 1) / NSHARD ))
START=$(( i * PER ))
END=$(( (i + 1) * PER ))
[ "$END" -gt "$NMEM" ] && END=$NMEM
if [ "$START" -ge "$NMEM" ]; then echo "[tok-tg] shard $i empty, nothing to do"; exit 0; fi

# Shards stage on $SCRATCH (Lustre). The work dir is a FUSE mount that has
# stalled for minutes on plain directory listings; only the merged file goes
# there, written once by the merge job.
SHARD_DIR=$SCRATCH/ariadne/tokens/${TAG}_shards
mkdir -p "$SHARD_DIR"

echo "=== tokenize TG @16^3 | shard $i/$NSHARD | members [$START,$END) | $(date) ==="
echo "    node $(hostname) | gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

python scripts/tokenize_dataset.py \
    --config "$CFG" --data "$DATA" --checkpoint "$CKPT" \
    --out_path "$SHARD_DIR/shard_${i}.nc" \
    --member_start "$START" --member_end "$END" \
    --batch_size "$BS" --num_workers "$NW"

echo "=== shard $i done $(date) ==="
