#!/usr/bin/env bash
# Convenience wrapper: activate Blackwell env and run the model smoke test.
set -euo pipefail

source ./setup_env.sh
cd .
python scripts/smoke_test.py
