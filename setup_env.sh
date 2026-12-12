#!/bin/bash
# ariadne environment setup for the cluster / Blackwell GPUs.
# Mirrors /path/to/home/other_project/setup_env.sh.
#
# Source this script (do not execute it) before running any train/smoke script
# so that:
#   1. the cluster module stack is loaded,
#   2. the Blackwell-built PyTorch venv is activated, and
#   3. PYTHONPATH points at the ariadne repo root.
#
# Usage:
#   source setup_env.sh

# 1. cluster module stack (matches other_project)
module load stack/2024-06 python_cuda nccl eth_proxy

# 2. Activate the Blackwell venv (sm_120-compatible torch build)
BLACKWELL_VENV="/path/to/venv"

if [ -d "${BLACKWELL_VENV}" ]; then
    source "${BLACKWELL_VENV}/bin/activate"
    echo "Activated Blackwell environment: ${BLACKWELL_VENV}"
else
    echo "Error: Blackwell environment not found at ${BLACKWELL_VENV}"
    echo "Please create it (see other_project for reference)."
    return 1 2>/dev/null || exit 1
fi

# 3. Make the ariadne package importable from anywhere
ARIADNE_PATH="."
export PYTHONPATH="${PYTHONPATH:-}:${ARIADNE_PATH}"

echo "PYTHONPATH updated with ariadne."
