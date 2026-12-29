#!/bin/bash
# =============================================================================
# Sanitized Slurm launch example for OCCPAST PST2 v2 fine-tuning (Packages A-E)
# =============================================================================
#
# Copy and adapt cluster directives (#SBATCH) and environment activation to
# your HPC site. Do NOT commit site-specific account names, host paths, or keys.
#
# Required dependencies in the activated Python environment:
#   - Python >= 3.10
#   - PyTorch >= 2.1 with CUDA + NCCL (torchrun)
#   - transformers (google/canine-s), huggingface-hub, numpy, pandas, pyyaml, tqdm
#   - scikit-learn, optional wandb (only if LOG_WANDB=1)
#
# Key PST2 v2 contract settings enforced by this template:
#   - Input profile        : --input-profile pst2_v2 (NFC, punctuation-preserving)
#   - Language mode        : --language-col lang (explicit per-row language column)
#   - Target slots         : 5 targets (pst2_1 pst2_2 pst2_3 pst2_4 pst2_5)
#   - Component width      : --block-size 9 with --use-within-block-sep (","),
#                            full component vocab, 8-component codes right-zero-padded
#   - Scheme & lookup pin  : --all-codes-file "$SCHEME" --all-codes-col label
#                            (never infers column 0) + --pst2-lookup & SHA-256 pin
#   - Data provenance      : --allowed-data-root "$ALLOWED_DATA_ROOT" (+ optional
#                            --allowlist-manifest) restricting ALL inputs strictly
#                            to the designated PST2 training repository
#   - Sampler (D2 + Req 3) : --sampler-mode joint_stratified --sampler-phase multi_target_quota
#                            --min-multi-target-quota 0.90 --enforce-min-multi-target-quota
#                            (enforces >=0.90 multi-occupation draws on every rank/batch)
#   - Promotion gate       : Meaningful minimum multi-occupation collapse gate always
#                            active; when BASELINE_METRICS_JSON is supplied, also enforces
#                            strict non-regression against that measured baseline (persisted
#                            and reloaded automatically on resume). Never uses random step-0
#                            decoder metrics as a hard non-regression baseline.
#   - Augmentation (D1)    : --augmentation-mode clean_baseline by default (pilot 0,
#                            legacy attacker disabled; controlled_pilot requires prepared
#                            held-out keys + known training title guard maps)
#   - Objective (E)        : --loss-objective canonical_pst2 (canonical UUID order,
#                            explicit stop token supervision, masked forced padding)
#   - No silent drops      : NEVER passes --drop-bad-labels (explicit quarantine ledger)
#
# Usage example (actual assembler outputs under out/ or out/_preview/):
#   export ALLOWED_DATA_ROOT=/path/to/pst2-training-pipeline
#   export DATA="${ALLOWED_DATA_ROOT}/out/final_training_data.csv"     # or out/_preview/final_training_data.csv
#   export SCHEME="${ALLOWED_DATA_ROOT}/out/pst2_scheme.csv"           # or out/_preview/pst2_scheme.csv
#   export ALLOWLIST_MANIFEST="${ALLOWED_DATA_ROOT}/out/manifest.json" # optional (or out/_preview/manifest.json)
#   export PST2_LOOKUP="${ALLOWED_DATA_ROOT}/PST2_Code_Lookup.json"
#   export EXPECTED_LOOKUP_SHA256=83a66e9ca300c671f921ab2e3e94e5a3c440a2d654eb8c4126988dd1549cdc12
#   export OUT=/path/to/outputs/pst2_v2
#   export INIT_CKPT=/path/to/checkpoints/encoder_init.bin             # optional (encoder warm-start)
#   export BASELINE_METRICS_JSON=/path/to/baseline_val_metrics.json    # optional (enables non-regression gate)
#   sbatch slurm_finetune_pst2_v2.example.sbatch
#
#SBATCH -J occpast-pst2-v2
#SBATCH -A <YOUR_SLURM_ACCOUNT>
#SBATCH -p <YOUR_GPU_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-gpu=8
#SBATCH --time=12:00:00
#SBATCH --signal=USR1@600
#SBATCH --export=ALL

set -euo pipefail

# -----------------------------------------------------------------------------
# 1. Site environment activation (customize for your cluster)
# -----------------------------------------------------------------------------
# Example:
#   module purge
#   module load python/3.11 cuda/12.1
#   source "${VENV_PATH}/bin/activate"
if [[ -n "${VENV_PATH:-}" ]]; then
  # shellcheck disable=SC1091
  source "${VENV_PATH}/bin/activate"
fi

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export PYTHONUNBUFFERED=1

# -----------------------------------------------------------------------------
# 2. Separate data, scheme, pinned lookup, output, and warm-start settings
# -----------------------------------------------------------------------------
REPO=${REPO:-"${SLURM_SUBMIT_DIR:-$(pwd)}"}
ENTRY="${REPO}/finetune.py"

: "${ALLOWED_DATA_ROOT:?Set ALLOWED_DATA_ROOT to the designated PST2 training data repository root.}"
: "${DATA:?Set DATA to the PST2 v2 dataset CSV path inside ALLOWED_DATA_ROOT.}"
: "${SCHEME:?Set SCHEME to the PST2 v2 scheme CSV inside ALLOWED_DATA_ROOT (must contain an explicit 'label' column).}"
: "${PST2_LOOKUP:?Set PST2_LOOKUP to the pinned PST2_Code_Lookup.json path inside ALLOWED_DATA_ROOT.}"
: "${OUT:?Set OUT to an external output root directory (never inside OCCPAST).}"

ALLOWLIST_MANIFEST=${ALLOWLIST_MANIFEST:-""}
BASELINE_METRICS_JSON=${BASELINE_METRICS_JSON:-""}
EXPECTED_LOOKUP_SHA256=${EXPECTED_LOOKUP_SHA256:-"83a66e9ca300c671f921ab2e3e94e5a3c440a2d654eb8c4126988dd1549cdc12"}
INIT_CKPT=${INIT_CKPT:-""}
RUN_SUFFIX=${RUN_SUFFIX:-"pst2_v2_run1"}
SOURCE_VERSION=${SOURCE_VERSION:-"pst2_v2"}
RESUME_MODE=${RESUME_MODE:-"auto"}

[[ -f "$ENTRY"       ]] || { echo "Missing entry script: $ENTRY"; exit 2; }
[[ -d "$ALLOWED_DATA_ROOT" ]] || { echo "Missing ALLOWED_DATA_ROOT dir: $ALLOWED_DATA_ROOT"; exit 2; }
[[ -f "$DATA"        ]] || { echo "Missing DATA file: $DATA"; exit 2; }
[[ -f "$SCHEME"      ]] || { echo "Missing SCHEME file: $SCHEME"; exit 2; }
[[ -f "$PST2_LOOKUP" ]] || { echo "Missing PST2_LOOKUP file: $PST2_LOOKUP"; exit 2; }
if [[ -n "$ALLOWLIST_MANIFEST" ]]; then
  [[ -f "$ALLOWLIST_MANIFEST" ]] || { echo "Missing ALLOWLIST_MANIFEST file: $ALLOWLIST_MANIFEST"; exit 2; }
fi
if [[ -n "$BASELINE_METRICS_JSON" ]]; then
  [[ -f "$BASELINE_METRICS_JSON" ]] || { echo "Missing BASELINE_METRICS_JSON file: $BASELINE_METRICS_JSON"; exit 2; }
fi
if [[ -n "$INIT_CKPT" ]]; then
  [[ -f "$INIT_CKPT" ]] || { echo "Missing INIT_CKPT file: $INIT_CKPT"; exit 2; }
fi

# -----------------------------------------------------------------------------
# 3. Training budget, DataLoader, D1/D2/E/N3/N4 feature flags
# -----------------------------------------------------------------------------
# Review exposure_budget.json before committing to large step budgets!
# Use PRINT_SCHEDULE_ONLY=1 for a fast pre-flight exposure & schedule check.
PER_GPU_BS=${PER_GPU_BS:-128}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-2}
MAX_STEPS=${MAX_STEPS:-40000}
NUM_WORKERS=${NUM_WORKERS:-8}
PREFETCH_FACTOR=${PREFETCH_FACTOR:-4}
EVAL_INTERVAL=${EVAL_INTERVAL:-1000}
FULL_VAL_INTERVAL=${FULL_VAL_INTERVAL:-2000}
SAVE_INTERVAL=${SAVE_INTERVAL:-2500}
LEARNING_RATE=${LEARNING_RATE:-2e-5}
SEQ2SEQ_WEIGHT=${SEQ2SEQ_WEIGHT:-0.1}
STOP_LOSS_WEIGHT=${STOP_LOSS_WEIGHT:-1.0}

# D1 controlled augmentation (default clean_baseline for pilot 0; controlled_pilot requires cache guard maps)
AUGMENTATION_MODE=${AUGMENTATION_MODE:-"clean_baseline"}
AUG_SEED=${AUG_SEED:-42}
AUG_UNK_LANG_PROB=${AUG_UNK_LANG_PROB:-0.0}

# D2 + Req 3 joint pre-tokenization sampler enforcing >=0.90 multi-occupation draw quota
QUOTA_SCHEDULE_MODE="${QUOTA_SCHEDULE_MODE:-fixed}"
SAMPLER_PHASE=${SAMPLER_PHASE:-"multi_target_quota"}
SAMPLER_SEED=${SAMPLER_SEED:-42}
MIN_MULTI_TARGET_QUOTA=${MIN_MULTI_TARGET_QUOTA:-0.90}
SAMPLER_MULTI_CODE_BOOST=${SAMPLER_MULTI_CODE_BOOST:-1.0}
SAMPLER_MAX_MULTI_CODE_SHARE=${SAMPLER_MAX_MULTI_CODE_SHARE:-1.0}
SAMPLER_LANG_SMOOTHING_ALPHA=${SAMPLER_LANG_SMOOTHING_ALPHA:-0.75}
SAMPLER_MAX_REPEATS_PER_FAMILY=${SAMPLER_MAX_REPEATS_PER_FAMILY:-""}

# Opt-in Package E4 / E2 / N3 / N4 switches (all default off for compatibility)
USE_ENCODER_PADDING_MASK=${USE_ENCODER_PADDING_MASK:-0}
ENABLE_COUNT_HEAD=${ENABLE_COUNT_HEAD:-0}
ENABLE_ABSTENTION_HEAD=${ENABLE_ABSTENTION_HEAD:-0}
NEGATIVE_POOL_DIR=${NEGATIVE_POOL_DIR:-""}
MAX_NEGATIVE_SHARE=${MAX_NEGATIVE_SHARE:-0.0}
MAX_SYNTHETIC_NEGATIVE_SHARE=${MAX_SYNTHETIC_NEGATIVE_SHARE:-0.0}
LOG_ENCODER_GRAD_CONTRIB=${LOG_ENCODER_GRAD_CONTRIB:-1}
LOG_WANDB=${LOG_WANDB:-0}
WANDB_PROJECT=${WANDB_PROJECT:-"occpast-pst2-v2"}
PRINT_SCHEDULE_ONLY=${PRINT_SCHEDULE_ONLY:-0}

SAVE_DIR="${OUT}/mixer-${RUN_SUFFIX}"
mkdir -p "$SAVE_DIR"

# -----------------------------------------------------------------------------
# 4. Assemble explicit CLI arguments
# -----------------------------------------------------------------------------
CMD_ARGS=(
  --save-path "$SAVE_DIR"
  --dataset "$DATA"
  --allowed-data-root "$ALLOWED_DATA_ROOT"
  --input-profile pst2_v2
  --input-col occ1
  --language-col lang
  --target-cols pst2_1 pst2_2 pst2_3 pst2_4 pst2_5
  --block-size 9
  --use-within-block-sep
  --all-codes-file "$SCHEME"
  --all-codes-col label
  --pst2-lookup "$PST2_LOOKUP"
  --expected-lookup-sha256 "$EXPECTED_LOOKUP_SHA256"
  --source-version "$SOURCE_VERSION"
  --resume-mode "$RESUME_MODE"
  --loss-objective canonical_pst2
  --seq2seq-weight "$SEQ2SEQ_WEIGHT"
  --stop-loss-weight "$STOP_LOSS_WEIGHT"
  --learning-rate "$LEARNING_RATE"
  --max-steps "$MAX_STEPS"
  --per-gpu-batch-size "$PER_GPU_BS"
  --grad-accum-steps "$GRAD_ACCUM_STEPS"
  --eval-interval "$EVAL_INTERVAL"
  --full-val-interval "$FULL_VAL_INTERVAL"
  --save-interval "$SAVE_INTERVAL"
  --num-workers "$NUM_WORKERS"
  --prefetch-factor "$PREFETCH_FACTOR"
  --pin-memory
  --persistent-workers
  --use-amp
  --sampler-mode joint_stratified
  --quota-schedule-mode "$QUOTA_SCHEDULE_MODE"
  --sampler-phase "$SAMPLER_PHASE"
  --sampler-seed "$SAMPLER_SEED"
  --min-multi-target-quota "$MIN_MULTI_TARGET_QUOTA"
  --enforce-min-multi-target-quota
  --sampler-multi-code-boost "$SAMPLER_MULTI_CODE_BOOST"
  --sampler-max-multi-code-share "$SAMPLER_MAX_MULTI_CODE_SHARE"
  --sampler-lang-smoothing-alpha "$SAMPLER_LANG_SMOOTHING_ALPHA"
  --augmentation-mode "$AUGMENTATION_MODE"
  --aug-seed "$AUG_SEED"
  --aug-unk-lang-prob "$AUG_UNK_LANG_PROB"
  --eval-free-decoding
  --eval-teacher-forced-diagnostics
  --constrain-pad-within-block
  --constrain-to-valid-pst2
  --valid-pst2-decode-mode trie
)

if [[ -n "$ALLOWLIST_MANIFEST" ]]; then
  CMD_ARGS+=(--allowlist-manifest "$ALLOWLIST_MANIFEST")
fi

if [[ -n "$SAMPLER_MAX_REPEATS_PER_FAMILY" ]]; then
  CMD_ARGS+=(--sampler-max-repeats-per-family "$SAMPLER_MAX_REPEATS_PER_FAMILY")
fi

if [[ -n "$BASELINE_METRICS_JSON" ]]; then
  CMD_ARGS+=(--baseline-metrics-json "$BASELINE_METRICS_JSON" --require-measured-baseline)
fi

if [[ -n "$INIT_CKPT" ]]; then
  # Warm-start verified compatible encoder ONLY; heads & token mappings init afresh (A0)
  CMD_ARGS+=(--initial-checkpoint "$INIT_CKPT" --only-encoder)
fi

if [[ "$USE_ENCODER_PADDING_MASK" == "1" ]]; then
  CMD_ARGS+=(--use-encoder-padding-mask)
fi

if [[ "$ENABLE_COUNT_HEAD" == "1" ]]; then
  CMD_ARGS+=(--enable-count-head --count-loss-weight 0.1)
fi

if [[ "$ENABLE_ABSTENTION_HEAD" == "1" ]]; then
  CMD_ARGS+=(--enable-abstention-head --abstention-loss-weight 0.1)
fi

if [[ -n "$NEGATIVE_POOL_DIR" ]]; then
  CMD_ARGS+=(
    --negative-pool-dir "$NEGATIVE_POOL_DIR"
    --max-negative-share "$MAX_NEGATIVE_SHARE"
    --max-synthetic-negative-share "$MAX_SYNTHETIC_NEGATIVE_SHARE"
  )
fi

if [[ "$LOG_ENCODER_GRAD_CONTRIB" == "1" ]]; then
  CMD_ARGS+=(--log-encoder-grad-contributions --grad-contrib-log-interval 500)
fi

if [[ "$LOG_WANDB" == "1" ]]; then
  : "${WANDB_API_KEY:?Set WANDB_API_KEY in the submit environment when LOG_WANDB=1.}"
  export WANDB_DIR="$SAVE_DIR"
  CMD_ARGS+=(--log-wandb --wandb-project-name "$WANDB_PROJECT")
fi

if [[ "$PRINT_SCHEDULE_ONLY" == "1" ]]; then
  CMD_ARGS+=(--print-training-schedule-only)
fi

# -----------------------------------------------------------------------------
# 5. Distributed rendezvous & graceful SIGUSR1 preemption forwarding
# -----------------------------------------------------------------------------
NNODES=${SLURM_JOB_NUM_NODES:-1}
NPROC_PER_NODE=${NPROC_PER_NODE:-4}
if [[ -n "${SLURM_JOB_NODELIST:-}" ]] && command -v scontrol >/dev/null 2>&1; then
  MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
else
  MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
fi
MASTER_PORT=${MASTER_PORT:-$((15000 + (RANDOM % 40000)))}
export MASTER_ADDR MASTER_PORT NNODES NPROC_PER_NODE

echo "JobID=${SLURM_JOB_ID:-local} SaveDir=${SAVE_DIR} Nodes=${NNODES} RanksPerNode=${NPROC_PER_NODE}"
echo "PerGpuBS=${PER_GPU_BS} GradAccum=${GRAD_ACCUM_STEPS} MaxSteps=${MAX_STEPS}"

forward_stop_signal() {
  echo "Forwarding Slurm stop signal to torchrun workers at $(date)"
  if [[ -n "${TORCHRUN_PID:-}" ]]; then
    pkill -USR1 -P "$TORCHRUN_PID" 2>/dev/null || true
  fi
}
trap forward_stop_signal USR1 TERM

torchrun \
  --nnodes "$NNODES" \
  --nproc_per_node "$NPROC_PER_NODE" \
  --node_rank "${SLURM_PROCID:-0}" \
  --rdzv_backend c10d \
  --rdzv_endpoint "${MASTER_ADDR}:${MASTER_PORT}" \
  "$ENTRY" \
  "${CMD_ARGS[@]}" &
TORCHRUN_PID=$!
wait "$TORCHRUN_PID"
