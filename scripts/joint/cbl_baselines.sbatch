#!/bin/bash
# Table 1's CBL row (user, 7 Nov 2026): every Table-1 method on the 128^3 dry convective boundary layer at Ariadne's
# 2^3-block rate, on the paper's CBL protocol (scripts/joint/cbl_baselines.py docstring).
#   sbatch --gpus=<type>:1 cbl_baselines.sbatch <step> [samples]
# steps (run from the code snapshot cbl_table1; results under $R; guard $R/once/<step>[_<samples>]):
#   ft        fine-tune Ariadne for 2^3 blocks in the h = 1/64 frame (train_cbl_blocks.py --frame-grid 64, Table 1's
#             fine-tune budget of 10,000 steps, phase-B recipe; train members 0,2,4,6 at t 1-24, val member 8, best kept),
#             then cbl_frame.py on the test snapshots at h64 -> $R/ft_test
#   opt       Table 1's optimized tokens (recipe c_a50sl) of the fine-tuned model, h64 frame -> $R/opt (cbl_code_opt.py)
#   zs        SP calibration (member 8) + test in frames h128 / h64 / h32, then the CNN -> $R/sp_calib, $R/sp, $R/cnn
#   siren     SIREN (COIN) on [samples] -> $R/siren
#   neurcomp  NeurComp on [samples] -> $R/neurcomp
#   siren_anom  SIREN with the anomaly-matched loss (--anomaly-loss) and lr factors 0.125-1 -> $R/siren_anom
# 2^3 whole-domain windows need > 24 GB (Ariadne / SP / code-opt): rtx_pro_6000 or a100_80gb.
#SBATCH --job-name=cbl_t1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=40G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/cbl_baselines/logs/%x_%j.out
set -u
STEP=${1:?step}
SAMP=${2:-1,3,5,7,9}
R=/path/to/scratch/ariadne/cbl_baselines
ONCE=$R/once/${STEP}_${SAMP//,/-}
mkdir -p $R/once
mkdir $ONCE 2>/dev/null || { echo "[job] $STEP $SAMP: another copy started; exiting"; exit 0; }
echo "${SLURM_JOB_ID:-} $(hostname) $(date +%FT%T)" > $ONCE/winner
SNAP=/path/to/scratch/ariadne/code_snapshots/cbl_table1
cd $SNAP && source setup_env.sh >/dev/null 2>&1 && export PYTHONPATH=$SNAP
echo "[job] $STEP $SAMP on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); snapshot $(cat $SNAP/SNAPSHOT_TIME)"
t0=$(date +%s)
cp /path/to/scratch/ariadne/raw/gencfd_pbl_zenodo/DryConvectivePlanetaryBoundaryLayer.nc $TMPDIR/ || { rm -rf $ONCE; exit 1; }
echo "[job] data copied to node-local disk in $(( $(date +%s) - t0 )) s"
DATA=$TMPDIR/DryConvectivePlanetaryBoundaryLayer.nc
AE=/path/to/work/ariadne/AE
CK0=$AE/Ariadne_public_fields_geo/ckpt_final.pt
FT=$AE/cbl_ft_b2_h64_public
CHK=./renders/cbl_patch_public/rows_public.json
fail() { echo "[job] $1 FAILED"; rm -rf $ONCE; exit 1; }
case $STEP in
  ft)
    python scripts/joint/train_cbl_blocks.py --init $CK0 --data $DATA --out $FT --local $TMPDIR/cbl.npy --block 2 \
        --frame-grid 64 --train-samples 0,2,4,6 --times $(seq -s, 1 24) --stat-samples 0,2,4,6,8 --stat-times 12,24 \
        --val 8:6,8:12,8:18,8:24 --val-every 1000 --steps 10000 --keep-best --max-minutes 200 || fail training
    python scripts/joint/cbl_frame.py compute --data $DATA --ckpt $FT/ckpt_best.pt --label "2^3-fine-tuned (h64)" \
        --samples 1,3,5,7,9 --times 12,24 --frames h64 --keep-at 1:24 --check-stats $CHK --out $R/ft_test || fail eval
    for S in 1,3,5 7,9; do for G in rtx_pro_6000 a100_80gb; do        # the optimized tokens need this checkpoint
      sbatch --export=ALL --gpus=$G:1 --job-name=cbl_t1_opt_${S//,/-} \
          ./scripts/joint/cbl_baselines.sbatch opt $S | tee -a $R/JOBS.txt
    done; done ;;
  opt)
    python scripts/joint/cbl_code_opt.py compute --ckpt $FT/ckpt_best.pt --data $DATA --block 2 --frame-grid 64 \
        --samples $SAMP --times 12,24 --steps 0 --qopt anneal --anneal-steps 50 --anneal-from cont --sweeps 1 \
        --fast-decode --compile --sweep-local --out $R/opt || fail opt ;;
  zs)
    python scripts/joint/cbl_baselines.py sp --data $DATA --samples 8 --times 6,12,18,24 --frames h128,h64,h32 \
        --out $R/sp_calib || fail sp_calib
    python scripts/joint/cbl_baselines.py sp --data $DATA --frames h128,h64,h32 --out $R/sp || fail sp
    python scripts/joint/cbl_baselines.py cnn --data $DATA --out $R/cnn || fail cnn ;;
  siren)
    python scripts/joint/cbl_baselines.py siren --data $DATA --samples $SAMP --out $R/siren || fail siren ;;
  siren_anom)     # 7 Nov: Table 1's SIREN run (loss = the anomaly metric; lr factors bracketing the optimum)
    python scripts/joint/cbl_baselines.py siren --anomaly-loss --lr-factors 0.125,0.25,0.5,1 --data $DATA --samples $SAMP \
        --out $R/siren_anom || fail siren_anom ;;
  neurcomp)
    export PYTHONPATH=$SNAP:/path/to/scratch/ariadne/inr_baseline/pkgs_neurcomp OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}   # sklearn (inr_neurcomp.sbatch)
    python scripts/joint/cbl_baselines.py neurcomp --data $DATA --samples $SAMP --out $R/neurcomp || fail neurcomp ;;
  *) fail "unknown step $STEP" ;;
esac
echo "[job] $STEP $SAMP done in $(( ($(date +%s) - t0) / 60 )) min"
