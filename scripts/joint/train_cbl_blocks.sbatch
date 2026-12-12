#!/bin/bash
# CBL fine-tune with 4^3 blocks (train_cbl_blocks.py), then the cbl_patch_test.py eval of the result. Submit from a code
# snapshot with --gpus on the command line (race GPU types; ONCE guards the later copies):
#   sbatch --gpus=rtx_pro_6000:1 --export=ALL,SNAP=<snapshot>,OUT=<run dir>,ONCE=<marker dir> scripts/joint/train_cbl_blocks.sbatch
#SBATCH --job-name=cblft4
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=80G
#SBATCH --time=24:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/cbl_ft/train_%j.out
set -eo pipefail
if [ -n "$ONCE" ]; then
    mkdir "$ONCE" 2>/dev/null || { echo "[job] another copy started; exiting"; exit 0; }
fi
cd "$SNAP" && source setup_env.sh >/dev/null 2>&1 && export PYTHONPATH="$SNAP"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "[job] node $(hostname) tmp $TMPDIR"
python scripts/joint/train_cbl_blocks.py --out "$OUT" --local "$TMPDIR/cbl.npy" ${EXTRA:-}
python scripts/joint/cbl_patch_test.py compute --ckpt "$OUT/ckpt_final.pt" --blocks 4 --out "$OUT/eval"
