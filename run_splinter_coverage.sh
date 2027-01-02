#!/usr/bin/env bash
# New 200k run from the same encoder. Default to schedule-only verification.
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:---preflight}"
arm="${2:-weighted}"
export VENV_DIR="${VENV_DIR:-/home/adl38/alexis/OCCPAST/.venv-training}"
export PYTHON_BIN="$VENV_DIR/bin/python" PYTHONPATH="$PWD"
export ALLOWED_DATA_ROOT="${ALLOWED_DATA_ROOT:-/home/adl38/alexis/pst2-training-pipeline}"
export OUT_ROOT="${OUT_ROOT:-/home/adl38/occpast_runs}"
export INIT_CKPT=/home/adl38/alexis/OCCPAST/Data/basemodel/pytorch_model.bin
export RESUME_MODE=init_encoder INIT_ONLY_ENCODER=1
export MAX_STEPS=200000 LEARNING_RATE=2e-5 WARMUP_PCT=0.01
export PER_GPU_BS=170 GRAD_ACCUM_STEPS=2 SAVE_INTERVAL=20000
export EVAL_INTERVAL=2000 FULL_VAL_INTERVAL=2000 MODEL_INIT_SEED=42 SAMPLER_SEED=42 AUG_SEED=42
export LOSS_OBJECTIVE=canonical_pst2 SEQ2SEQ_WEIGHT=0.1 DECODER_DROPOUT=0.1
export QUOTA_SCHEDULE_MODE=gate_staged QUOTA_INITIAL_MIN_F1=0.82 QUOTA_INITIAL_CAP=12000
export AUGMENTATION_MODE=controlled_pilot MIN_MULTI_TARGET_QUOTA=0.90 PST2_LINK_MILESTONES=1
unset QUOTA_LATE_GRAD_ACCUM QUOTA_CONTROL QUOTA_RESUME_STAGE QUOTA_RESUME_PAUSED QUOTA_HOLD_STAGE
unset DATA SCHEME PST2_LOOKUP NEGATIVE_POOL_DIR
options=(--coverage-round --scheme-names --late-phase-steps 50000 --late-phase-grad-accum-steps 4)
case "$arm" in
  experiment_c)
    [[ ${NAME_MODE:-localized} == localized ]] || { echo "C requires localized names" >&2; exit 2; }
    options+=(--frequency-weighting --rare-title-pool "$ALLOWED_DATA_ROOT/rare_occurence_llm_augmentation/experiment_c.json") ;;
  weighted) options+=(--frequency-weighting) ;;
  control) ;;
  *) echo "Choose experiment_c, weighted or control" >&2; exit 2 ;;
esac
case "${NAME_MODE:-localized}" in
  localized) options+=(--localized-scheme "$ALLOWED_DATA_ROOT/scheme_names/names.csv") ;;
  names_v1) ;;
  *) echo "Choose NAME_MODE=localized or names_v1" >&2; exit 2 ;;
esac
suffix="pst2_coverage_${arm}_seed42_${RUN_TAG:-${NAME_MODE:-localized}}"
flags=()
case "$mode" in
  --dry-run|--preflight) flags+=("$mode"); suffix="${suffix}_preflight" ;;
  --train) ;;
  *) echo "Choose --dry-run, --preflight or --train" >&2; exit 2 ;;
esac
export SAVE_DIR="$OUT_ROOT/mixer-$suffix"
if [[ "$mode" != --dry-run ]]; then
  mkdir -p "$OUT_ROOT"
  exec 9>"$OUT_ROOT/.pst2_comparison.lock"
  flock -n 9 || { echo "Another experiment is active"; exit 1; }
  usage=$(nvidia-smi -i 0,1,2 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  awk -F, 'NF != 2 || $1+0 > 512 || $2+0 > 0 || /N\/A/ {exit 1} END {if (NR != 3) exit 1}' <<<"$usage" ||
    { echo "GPUs unavailable"; exit 1; }
  if [[ "$mode" == --train ]]; then
    available=$(df -Pk "$OUT_ROOT" | awk 'NR==2 {print $4}')
    ((available >= 36*1024*1024)) || { echo "Need 36 GiB free for checkpoint headroom"; exit 1; }
  fi
  mkdir "$SAVE_DIR"
  sha256sum "$ALLOWED_DATA_ROOT/out/final_training_data.csv" | cut -d' ' -f1 > "$SAVE_DIR/release.sha256"
fi
bash run_splinter_pst2_v2.sh "${flags[@]}" --run-suffix "$suffix" -- "${options[@]}"
if [[ "$mode" == --train ]]; then
  "$PYTHON_BIN" -c 'import json,sys; v=json.load(open(sys.argv[1])); sys.exit(0 if v[-1]["step"]==200000 else "Run paused. Inspect progress.html before resuming.")' "$SAVE_DIR/validation_history.json"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" audit_pst2_checkpoint.py "$SAVE_DIR" "$SAVE_DIR/best_predictions.npz"
  "$PYTHON_BIN" analyze_pst2_checkpoint.py "$SAVE_DIR/best_predictions.npz" "$SAVE_DIR/evaluation"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" audit_pst2_checkpoint.py "$SAVE_DIR" "$SAVE_DIR/cal_predictions.npz" --calibration
  "$PYTHON_BIN" analyze_pst2_checkpoint.py "$SAVE_DIR/cal_predictions.npz" "$SAVE_DIR/calibration"
fi
