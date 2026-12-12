#!/usr/bin/env bash
# Train all three ariadne downsampling experiments sequentially.
#
# Invoke from anywhere:
#     bash scripts/run_all_experiments.sh
set -euo pipefail

# 1. Activate Blackwell-compatible environment (modules + venv + PYTHONPATH)
source ./setup_env.sh

# 2. Move into the project root
cd .

DATA="ariadne/configs/data_3d_curved_riemann.yaml"

for factor in 2x 3x 4x; do
    cfg="ariadne/configs/model_ae_fsq_3d_${factor}.yaml"
    echo
    echo "==================== Training ${factor} ===================="
    echo "Config: ${cfg}"
    python train/train.py --config "${cfg}" --data "${DATA}"
done

echo
echo "All experiments complete."
