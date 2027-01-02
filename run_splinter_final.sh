#!/usr/bin/env bash
# Final 40k adaptive comparison. Keep pilot settings except schedule and monitoring.
set -euo pipefail
cd "$(dirname "$0")"
export VENV_DIR="${VENV_DIR:-/home/adl38/alexis/OCCPAST/.venv-training}"
export PYTHON_BIN="$VENV_DIR/bin/python"
export ALLOWED_DATA_ROOT=/home/adl38/alexis/pst2-training-pipeline
export OUT_ROOT="${OUT_ROOT:-/home/adl38/occpast_runs}"
export PYTHONPATH="$PWD"
export WINNING_OBJECTIVE=canonical_pst2 RUN_TAG="${RUN_TAG:-final_v1}"
# The canonical90 pilot reached 0.83 detection F1. Retain 0.88 after transition.
export QUOTA_INITIAL_MIN_F1=0.82 QUOTA_INITIAL_CAP=12000
export PST2_LINK_MILESTONES=1
exec bash run_splinter_comparison.sh adaptive
