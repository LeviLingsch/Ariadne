#!/bin/bash
# Job template of scripts/joint/mhd_large.py (copy of $SCRATCH/ariadne/mhd_large/jobs/run.sbatch, which the runs of
# renders/mhd_large used; code from the snapshot bash scripts/joint/snapshot_code.sh mhd_large).
# Ariadne on The Well MHD_256 (scripts/joint/mhd_large.py, 3 Nov 2026). One job = one step:
#   selftest | b<p>_<tag> [compute args] (block p, e.g. b2_h64 --frame h64) | codeopt_b<p> [codeopt args]
#   | lowtok [lowtok args]
# Submitted to several GPU types at once (80-96 GB: rtx_pro_6000, a100_80gb); the first copy to start takes the
# run-once guard once/<step>, later copies exit at once (cancel them).
#   bash jobs/submit.sh <step> [args]
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --time=04:00:00
#SBATCH --tmp=20G
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/mhd_large/logs/%x_%j.out
set -u
STEP=${1:?step}; shift
D=/path/to/scratch/ariadne/mhd_large
R=$D/run
SNAP=/path/to/scratch/ariadne/code_snapshots/mhd_large
RAW=/path/to/scratch/ariadne/raw/well_mhd256
mkdir $D/once/$STEP 2>/dev/null || { echo "[job] $STEP: another copy started; exiting"; exit 0; }
echo "${SLURM_JOB_ID:-} $(hostname) $(date +%FT%T)" > $D/once/$STEP/winner
cd $SNAP && source setup_env.sh >/dev/null 2>&1 && export PYTHONPATH=$SNAP
echo "[job] $STEP on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); snapshot $(cat $SNAP/SNAPSHOT_TIME); args $*"
cp $RAW/MHD_256_test_Ma_2_Ms_2_t090.h5 $RAW/MHD_256_valid_Ma_2_Ms_2_t090.h5 $TMPDIR/ || exit 1   # node-local copies
TEST=$TMPDIR/MHD_256_test_Ma_2_Ms_2_t090.h5
CAL=$TMPDIR/MHD_256_valid_Ma_2_Ms_2_t090.h5
CK=/path/to/work/ariadne/AE/Ariadne_public_fields_geo/ckpt_final.pt
case $STEP in
  selftest*)
    python scripts/joint/mhd_large.py selftest --ckpt $CK --data $CAL --codec $R/codec.json --out $R/$STEP --sub 128 \
        --cases 2:32,4:16,8:8 --fields density,velocity_x,magnetic_field_y --frames 256,h32,h64,h128 --workers 8 "$@" \
        || exit 1 ;;
  lowtok*)
    python scripts/joint/mhd_large.py lowtok --ckpt $CK --data $TEST --codec $R/codec.json --out $R/$STEP --workers 8 \
        "$@" || exit 1 ;;
  codeopt_b*)
    B=${STEP#codeopt_b}; B=${B%%_*}
    python scripts/joint/mhd_large.py codeopt --ckpt $CK --data $TEST --codec $R/codec.json --block $B --out $R/$STEP \
        --workers 8 "$@" || exit 1 ;;
  b*)
    B=${STEP#b}; B=${B%%_*}
    python scripts/joint/mhd_large.py compute --ckpt $CK --data $TEST --codec $R/codec.json --block $B \
        --out $R/$STEP --workers 8 "$@" || exit 1 ;;
  *) echo "unknown step $STEP"; exit 1 ;;
esac
echo "[job] $STEP done $(date +%FT%T)"
