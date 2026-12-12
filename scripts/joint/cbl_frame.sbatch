#!/bin/bash
# Leaf-size frame of the 128^3 CBL zero-shot at 2^3 blocks (scripts/joint/cbl_frame.py, 5 Nov 2026).
#   sbatch --gpus=<type>:1 cbl_frame.sbatch [b2|b4]
# b2 (default; job 19821367): three steps, from the code snapshot `bash scripts/joint/snapshot_code.sh cbl_frame`:
#   calib  member 8 (not a test member; the 4^3 fine-tune's validation member) at t 6/12/18/24, frames h = 1/128
#          (domain, cbl_patch_test.py's), 1/16, 1/32, 1/64, 1/256; the report picks among 1/32, 1/64, 1/128 by the
#          mean anomaly rel L1 over the four fields at t 12/24
#   test   the paper's snapshots (members 1/3/5/7/9 at t 12/24, statistics from 0/2/4/6/8 at t 12/24, asserted equal to
#          the paper run's) at h = 1/128 (reproduces the paper rows), 1/64, 1/32; + the continuous-embedding setting
#   ft     the 4^3-fine-tuned weights (cbl_ft_b4_public/ckpt_best.pt) at 2^3 blocks, same snapshots and frames
# b4 (context): the same calibration rule at 4^3 blocks (whole-domain frame h = 1/64 there), calibration + test at
#   h = 1/32, 1/64, 1/128 (+ 1/256 on calibration), from the snapshot cbl_frame_b4; guard once_b4.
# 2^3 whole-domain windows peak at ~28 GB (24 GB GPUs OOM): raced over rtx_pro_6000 / a100_80gb / a100-pcie-40gb with
# the run-once guard once/ (later copies exit at once; cancel them). The data file is copied to $TMPDIR first.
#SBATCH --job-name=cbl_frame
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=10G
#SBATCH --time=00:50:00
#SBATCH --tmp=20G
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/cbl_frame/logs/%x_%j.out
set -u
STEP=${1:-b2}
D=/path/to/scratch/ariadne/cbl_frame
case $STEP in b2) ONCE=$D/once; SNAP=/path/to/scratch/ariadne/code_snapshots/cbl_frame ;;
              b4) ONCE=$D/once_b4; SNAP=/path/to/scratch/ariadne/code_snapshots/cbl_frame_b4 ;;
              *) echo "unknown step $STEP"; exit 1 ;; esac
mkdir $ONCE 2>/dev/null || { echo "[job] $STEP: another copy started; exiting"; exit 0; }
echo "${SLURM_JOB_ID:-} $(hostname) $(date +%FT%T)" > $ONCE/winner
cd $SNAP && source setup_env.sh >/dev/null 2>&1 && export PYTHONPATH=$SNAP
echo "[job] $STEP on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); snapshot $(cat $SNAP/SNAPSHOT_TIME)"
t0=$(date +%s)
cp /path/to/scratch/ariadne/raw/gencfd_pbl_zenodo/DryConvectivePlanetaryBoundaryLayer.nc $TMPDIR/ || exit 1
echo "[job] data copied to node-local disk in $(( $(date +%s) - t0 )) s"
DATA=$TMPDIR/DryConvectivePlanetaryBoundaryLayer.nc
AE=/path/to/work/ariadne/AE
CHK=./renders/cbl_patch_public/rows_public.json
if [ $STEP = b2 ]; then
  python scripts/joint/cbl_frame.py compute --data $DATA --samples 8 --times 6,12,18,24 --frames h128,h16,h32,h64,h256 \
      --check-stats $CHK --out $D/calib || exit 1
  python scripts/joint/cbl_frame.py compute --data $DATA --samples 1,3,5,7,9 --times 12,24 --frames h128,h64,h32 --cont \
      --keep-at 1:24 --check-stats $CHK --out $D/test || exit 1
  python scripts/joint/cbl_frame.py compute --data $DATA --ckpt $AE/cbl_ft_b4_public/ckpt_best.pt --label "4^3-fine-tuned" \
      --samples 1,3,5,7,9 --times 12,24 --frames h128,h64,h32 --check-stats $CHK --out $D/ft_test || exit 1
else
  python scripts/joint/cbl_frame.py compute --data $DATA --block 4 --samples 8 --times 6,12,18,24 \
      --frames h64,h32,h128,h256 --check-stats $CHK --out $D/b4_calib || exit 1
  python scripts/joint/cbl_frame.py compute --data $DATA --block 4 --samples 1,3,5,7,9 --times 12,24 \
      --frames h64,h128,h32 --check-stats $CHK --out $D/b4_test || exit 1
fi
echo "[job] $STEP done in $(( $(date +%s) - t0 )) s"
