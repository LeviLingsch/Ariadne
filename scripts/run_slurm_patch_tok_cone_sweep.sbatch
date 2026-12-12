#!/usr/bin/env bash
#SBATCH --job-name=cone_sweep
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=10
#SBATCH --gpus=rtx_4090:1
#SBATCH --mem-per-cpu=8G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=./cone_sweep_%A_%a.out
#SBATCH --error=./cone_sweep_%A_%a.err
#
# Patch-size sweep for the quantized patch GNN tokenizer on CEU Cone (same 23.08-bit
# quantizer, same architecture; only the leaf size changes). base_div 10 throughout (token
# counts are base_div-invariant below 20 for these n_max). The encoder is dense O(N^2) per
# patch, so points per batch are held at 8192 (batch = 8192 / n_max) instead of patches.
# Mean tokens per held-out item (8 test items):
#   n_max 16 -> 19.4k (existing PatchTok_cone)   32 -> 13.6k   64 -> 5.2k
#   128 -> 3.3k   256 -> 1.46k   512 -> 0.9k
set -euo pipefail
source ./setup_env.sh
cd .
export PYTHONPATH=.:${PYTHONPATH:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
AE=/path/to/home/ariadne/AE
NMAX=(32 64 128 256 512)
N=${NMAX[$SLURM_ARRAY_TASK_ID]}
B=$(( N >= 512 ? 8 : 8192 / N ))   # n_max 512: 4096 points/batch; 8192 would need ~21 GB of pair tensors
echo "=== cone patch sweep n_max ${N} batch ${B} | $(date) | $(hostname) ==="
python scripts/train_patch_gnn_ae.py --out "$AE/PatchTok_cone_n${N}" --pc-dataset cone --pc-nmax $N --pc-basediv 10 \
  --quantized --tok-mode learned --fsq-L 5,4,4,3,3,3,2,2 --amp-L 1024 \
  --steps 60000 --batch $B --query-weight 0 --num-workers 8
