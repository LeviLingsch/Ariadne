#!/bin/bash
# Token budget of the GAOT-AE baseline for every point training dataset (scripts/joint/gaot_ae_budget.py), read
# straight from the joint cache on $SCRATCH (one pass over the test patch caches + a few geometries; no training).
#   SNAP=$(bash scripts/joint/snapshot_code.sh GAOT_AE_budget) SNAP=$SNAP sbatch --export=ALL scripts/joint/gaot_ae_budget.sbatch
#SBATCH --job-name=gaot_budget
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=12G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/gaot_ae/logs/budget_%j.out
set -euo pipefail
: "${SNAP:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP GAOT_SRC=$SNAP/GAOT
DATASETS=${DATASETS:-awa2d_csin,gaot_naca2412,olbc_sqh_linear,olbc_sqh_rubber,airfrans,nasa_crm,drivaernet,superwing,emmi_wing_surf,hiliftaeroml_surf,shift_crash,emmi_wing_vol,hiliftaeroml_vol,superwing_vol}
python scripts/joint/gaot_ae_budget.py --datasets "$DATASETS" --radius-ratio ${RATIOS:-1.04,1.5} --calib-items ${CALIB:-16} \
    --out ${BUDGET_OUT:-/path/to/scratch/ariadne/gaot_ae/budget.json}
echo "[job] done"
