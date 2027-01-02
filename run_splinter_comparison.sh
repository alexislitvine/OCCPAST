#!/usr/bin/env bash
# Run in tmux. Each experiment gets a new directory, never an implicit resume.
set -euo pipefail
cd "$(dirname "$0")"
export OUT_ROOT="${OUT_ROOT:-/home/adl38/occpast_runs}"
export INIT_CKPT="${INIT_CKPT:-/home/adl38/alexis/OCCPAST/Data/basemodel/pytorch_model.bin}"
export INIT_ONLY_ENCODER=1 RESUME_MODE=init_encoder
export PER_GPU_BS=170 GRAD_ACCUM_STEPS=2 MODEL_INIT_SEED=42 SAMPLER_SEED=42 AUG_SEED=42
export LEARNING_RATE=2e-5 SEQ2SEQ_WEIGHT=0.1 SAVE_INTERVAL=20000
export FULL_VAL_INTERVAL=2000 EVAL_INTERVAL=2000 MAX_STEPS=10000
export AUGMENTATION_MODE=controlled_pilot DECODER_DROPOUT=0.1
export QUOTA_SCHEDULE_MODE=fixed
unset SAVE_DIR QUOTA_LATE_GRAD_ACCUM
[[ -r "$INIT_CKPT" ]] || { echo "Missing encoder: $INIT_CKPT"; exit 1; }
mkdir -p "$OUT_ROOT"
exec 9>"$OUT_ROOT/.pst2_comparison.lock"
flock -n 9 || { echo "Comparison already running"; exit 1; }
if (( $# == 0 )); then
  set -- canonical50 legacy90 legacy50 canonical90
fi
for arm in "$@"; do
  case "$arm" in
    canonical50|canonical90) export LOSS_OBJECTIVE=canonical_pst2 ;;
    legacy90|legacy50) export LOSS_OBJECTIVE=legacy_order_invariant ;;
    adaptive)
      [[ $# == 1 ]] || exit 2
      export LOSS_OBJECTIVE="${WINNING_OBJECTIVE:?Select objective after comparing full validations}"
      export QUOTA_SCHEDULE_MODE=gate_staged QUOTA_LATE_GRAD_ACCUM=4 MAX_STEPS=40000
      ;;
    *) echo "Unknown arm: $arm"; exit 2 ;;
  esac
  export MIN_MULTI_TARGET_QUOTA=0.90 ALLOW_LOWER_QUOTA_COMPARISON=0
  if [[ "$arm" == *50 ]]; then
    export MIN_MULTI_TARGET_QUOTA=0.50 ALLOW_LOWER_QUOTA_COMPARISON=1
  fi
  suffix="pst2_recovery_${arm}_seed42_${RUN_TAG:-v1}"
  dest="$OUT_ROOT/mixer-$suffix"
  [[ ! -e "$dest" ]] || { echo "Existing output: $dest"; exit 1; }
  available=$(df -Pk "$OUT_ROOT" | awk 'NR==2 {print $4}')
  if (( available < 8 * 1024 * 1024 )); then
    echo "Under 8 GiB available before $arm, pausing queue"
    exit 1
  fi
  usage=$(nvidia-smi -i 0,1,2 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  echo "$usage"
  awk -F, 'NF != 2 || $1+0 > 512 || $2+0 > 0 || /N\/A/ {exit 1} END {if (NR != 3) exit 1}' <<<"$usage" ||
    { echo "GPUs unavailable"; exit 1; }
  mkdir "$dest"
  echo "Launching $arm in $dest"
  bash run_splinter_pst2_v2.sh --run-suffix "$suffix" 2>&1 | tee "$dest/launcher.log"
done
