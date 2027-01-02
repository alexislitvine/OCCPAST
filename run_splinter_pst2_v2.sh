#!/usr/bin/env bash
# =============================================================================
# Direct 3-GPU torchrun launcher for OCCPAST PST2 v2 fine-tuning on Splinter
# =============================================================================
#
# Runs finetune.py directly via torchrun (python -m torch.distributed.run) on
# Splinter without Slurm (sbatch/sinfo are absent).
#
# Enforced hardware pinning:
#   - Physical GPUs : CUDA_VISIBLE_DEVICES=0,1,2 (overrides any ambient setting)
#   - Distributed   : 1 node, 3 ranks (NNODES=1, NPROC_PER_NODE=3)
#   - Stray Slurm distributed env vars are unset before launch.
#
# Modes:
#   (default)       Launch 3-rank DDP PST2 v2 training.
#   --preflight     Append --print-training-schedule-only so finetune.py runs
#                   provenance, lookup digest, scheme, cache, sampler
#                   feasibility (sampler_audit_preflight.json), schedule
#                   (training_schedule.csv), and exposure budget
#                   (exposure_budget.json) checks, then exits before model
#                   initialization or training. (Also enabled by
#                   PRINT_SCHEDULE_ONLY=1.)
#   --dry-run       Print resolved configuration, local file presence, and the
#                   exact shell-quoted torchrun command, then exit 0 without
#                   creating SAVE_DIR or executing torchrun. Combinable with
#                   --preflight.
#   --run-suffix X  Override RUN_SUFFIX (updates SAVE_DIR unless SAVE_DIR is
#                   explicitly set in the environment).
#   -h, --help      Print usage, defaults, and expected artifacts, then exit 0.
#   --              Pass all remaining arguments verbatim to finetune.py.
#
# Expected data artifacts on Splinter (inside ALLOWED_DATA_ROOT):
#   - /home/adl38/alexis/pst2-training-pipeline/out/final_training_data.csv
#   - /home/adl38/alexis/pst2-training-pipeline/out/pst2_scheme.csv
#   - /home/adl38/alexis/pst2-training-pipeline/PST2_Code_Lookup.json
#     (pinned SHA-256: 83a66e9ca300c671f921ab2e3e94e5a3c440a2d654eb8c4126988dd1549cdc12)
#   - /home/adl38/alexis/pst2-training-pipeline/out/manifest.json
#     (NOT passed by default, matching slurm_finetune_pst2_v2.example.sbatch:
#     data_lineage_allowlist.json intentionally marks PST2_Code_Lookup.json as
#     status="excluded" / derived_compatibility_lookup_generated_from_pst2_csv,
#     so passing out/manifest.json via --allowlist-manifest causes finetune.py
#     validate_repo_data_path to reject --pst2-lookup. Repo containment via
#     --allowed-data-root and pinned lookup digest via --expected-lookup-sha256
#     remain enforced. Set ALLOWLIST_MANIFEST explicitly to opt in with a
#     compatible manifest.)
#
# Default output directory:
#   - /home/adl38/alexis/occpast_runs/mixer-pst2_v2_splinter
#
# Overridable environment variables:
#   VENV_DIR, PYTHON_BIN, TORCHRUN_BIN,
#   ALLOWED_DATA_ROOT, DATA, SCHEME, PST2_LOOKUP, ALLOWLIST_MANIFEST,
#   EXPECTED_LOOKUP_SHA256, OUT_ROOT, RUN_SUFFIX, SAVE_DIR,
#   SOURCE_VERSION, RESUME_MODE,
#   MASTER_ADDR, MASTER_PORT,
#   OMP_NUM_THREADS, MKL_NUM_THREADS, TOKENIZERS_PARALLELISM,
#   PER_GPU_BS, GRAD_ACCUM_STEPS, MAX_STEPS, NUM_WORKERS, PREFETCH_FACTOR,
#   EVAL_INTERVAL, FULL_VAL_INTERVAL, SAVE_INTERVAL,
#   LEARNING_RATE, SEQ2SEQ_WEIGHT, STOP_LOSS_WEIGHT,
#   AUGMENTATION_MODE, AUG_SEED, AUG_UNK_LANG_PROB,
#   SAMPLER_PHASE, SAMPLER_SEED, MIN_MULTI_TARGET_QUOTA,
#   SAMPLER_MULTI_CODE_BOOST, SAMPLER_MAX_MULTI_CODE_SHARE,
#   SAMPLER_LANG_SMOOTHING_ALPHA, SAMPLER_MAX_REPEATS_PER_FAMILY,
#   BASELINE_METRICS_JSON, INIT_CKPT, INIT_ONLY_ENCODER, REBUILD_CACHE,
#   USE_ENCODER_PADDING_MASK, ENABLE_COUNT_HEAD, ENABLE_ABSTENTION_HEAD,
#   NEGATIVE_POOL_DIR, MAX_NEGATIVE_SHARE, MAX_SYNTHETIC_NEGATIVE_SHARE,
#   LOG_ENCODER_GRAD_CONTRIB, LOG_WANDB, WANDB_PROJECT, PRINT_SCHEDULE_ONLY
# =============================================================================

set -euo pipefail

SCRIPT_NAME="$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY="${REPO_ROOT}/finetune.py"

DEFAULT_ALLOWED_DATA_ROOT="/home/adl38/alexis/pst2-training-pipeline"
DEFAULT_OUT_ROOT="/home/adl38/alexis/occpast_runs"
DEFAULT_RUN_SUFFIX="pst2_v2_splinter_gate_v1"
DEFAULT_EXPECTED_LOOKUP_SHA256="83a66e9ca300c671f921ab2e3e94e5a3c440a2d654eb8c4126988dd1549cdc12"

usage() {
  cat <<EOF
Usage: ${SCRIPT_NAME} [OPTIONS] [-- EXTRA_FINETUNE_ARGS...]

Direct 3-GPU torchrun launcher for OCCPAST PST2 v2 fine-tuning on Splinter.
Always pins CUDA_VISIBLE_DEVICES=0,1,2 and launches 3 ranks (1 node, no Slurm).

Options:
  --preflight        Schedule-only preflight check (passes --print-training-schedule-only
                     to finetune.py). Checks provenance, lookup digest, scheme, cache,
                     sampler feasibility, training schedule, and exposure budget, then
                     exits before model init or training.
  --dry-run          Print resolved configuration, path existence checks, and the exact
                     shell-quoted torchrun command without creating SAVE_DIR or running.
  --run-suffix NAME  Override RUN_SUFFIX (default: ${DEFAULT_RUN_SUFFIX}).
  -h, --help         Show this help message and exit.
  --                 Forward all following arguments verbatim to finetune.py.

Default paths & pins:
  VENV_DIR                : ${REPO_ROOT}/.venv-training
  PYTHON_BIN              : \${VENV_DIR}/bin/python
  ALLOWED_DATA_ROOT       : ${DEFAULT_ALLOWED_DATA_ROOT}
  DATA                    : \${ALLOWED_DATA_ROOT}/out/final_training_data.csv
  SCHEME                  : \${ALLOWED_DATA_ROOT}/out/pst2_scheme.csv
  PST2_LOOKUP             : \${ALLOWED_DATA_ROOT}/PST2_Code_Lookup.json
  ALLOWLIST_MANIFEST      : <disabled> (opt-in env override; matches Slurm template)
  EXPECTED_LOOKUP_SHA256  : ${DEFAULT_EXPECTED_LOOKUP_SHA256}
  OUT_ROOT                : ${DEFAULT_OUT_ROOT}
  SAVE_DIR                : \${OUT_ROOT}/mixer-\${RUN_SUFFIX}

Default GPU & training settings:
  CUDA_VISIBLE_DEVICES    : 0,1,2 (forced)
  NPROC_PER_NODE          : 3 (forced, NNODES=1)
  PER_GPU_BS              : 170  (effective batch = 170 * 3 * 2 = 1020; preserves ~1024 target across 3 ranks)
  GRAD_ACCUM_STEPS        : 2
  MAX_STEPS               : 40000
  NUM_WORKERS             : 4
  PREFETCH_FACTOR         : 4
  EVAL_INTERVAL           : 1000
  FULL_VAL_INTERVAL       : 2000
  SAVE_INTERVAL           : 20000
  LEARNING_RATE           : 2e-5
  MIN_MULTI_TARGET_QUOTA  : 0.90
  AUGMENTATION_MODE       : clean_baseline
  QUOTA_SCHEDULE_MODE     : gate_staged (90% -> 50% -> 20% after stable full evaluations)
  SAMPLER_PHASE           : multi_target_quota

Examples:
  ./${SCRIPT_NAME} --dry-run
  ./${SCRIPT_NAME} --preflight
  ./${SCRIPT_NAME} --run-suffix pst2_v2_pilot1
EOF
}

# -----------------------------------------------------------------------------
# 1. Parse launcher CLI arguments
# -----------------------------------------------------------------------------
PREFLIGHT=0
if [[ "${PRINT_SCHEDULE_ONLY:-0}" == "1" ]]; then
  PREFLIGHT=1
fi
DRY_RUN=0
RUN_SUFFIX="${RUN_SUFFIX:-${DEFAULT_RUN_SUFFIX}}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preflight)
      PREFLIGHT=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --run-suffix)
      if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "ERROR: --run-suffix requires a non-empty value." >&2
        usage >&2
        exit 2
      fi
      RUN_SUFFIX="$2"
      shift 2
      ;;
    --run-suffix=*)
      RUN_SUFFIX="${1#*=}"
      if [[ -z "$RUN_SUFFIX" ]]; then
        echo "ERROR: --run-suffix requires a non-empty value." >&2
        usage >&2
        exit 2
      fi
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

# -----------------------------------------------------------------------------
# 2. Strict GPU pinning (physical GPUs 0, 1, and 2; 3 ranks) & env sanitization
# -----------------------------------------------------------------------------
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" && "$CUDA_VISIBLE_DEVICES" != "0,1,2" ]]; then
  echo "NOTE: Overriding ambient CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}' with '0,1,2'." >&2
fi
export CUDA_VISIBLE_DEVICES="0,1,2"
readonly NNODES=1
readonly NPROC_PER_NODE=3

# Clear stray Slurm distributed variables so configure_slurm_env() never clashes with torchrun.
unset SLURM_PROCID SLURM_LOCALID SLURM_NTASKS SLURM_NODELIST SLURM_JOB_NUM_NODES || true

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED=1

# -----------------------------------------------------------------------------
# 3. Environment, paths, and pinned PST2 v2 digest
# -----------------------------------------------------------------------------
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv-training}"
if [[ -d "${VENV_DIR}/bin" ]]; then
  export PATH="${VENV_DIR}/bin:${PATH}"
fi
PYTHON_BIN="${PYTHON_BIN:-${VENV_DIR}/bin/python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-}"

ALLOWED_DATA_ROOT="${ALLOWED_DATA_ROOT:-${DEFAULT_ALLOWED_DATA_ROOT}}"
DATA="${DATA:-${ALLOWED_DATA_ROOT}/out/final_training_data.csv}"
SCHEME="${SCHEME:-${ALLOWED_DATA_ROOT}/out/pst2_scheme.csv}"
PST2_LOOKUP="${PST2_LOOKUP:-${ALLOWED_DATA_ROOT}/PST2_Code_Lookup.json}"
# Default empty (matches slurm_finetune_pst2_v2.example.sbatch): omit --allowlist-manifest by
# default because data_lineage_allowlist.json intentionally marks PST2_Code_Lookup.json as
# excluded (derived_compatibility_lookup_generated_from_pst2_csv), causing finetune.py
# provenance checks to reject --pst2-lookup. Repo containment (--allowed-data-root) and pinned
# lookup digest (--expected-lookup-sha256) remain enforced; set ALLOWLIST_MANIFEST explicitly to
# opt in with a compatible manifest.
ALLOWLIST_MANIFEST="${ALLOWLIST_MANIFEST:-}"
EXPECTED_LOOKUP_SHA256="${EXPECTED_LOOKUP_SHA256:-${DEFAULT_EXPECTED_LOOKUP_SHA256}}"

OUT_ROOT="${OUT_ROOT:-${DEFAULT_OUT_ROOT}}"
SAVE_DIR="${SAVE_DIR:-${OUT_ROOT}/mixer-${RUN_SUFFIX}}"
SOURCE_VERSION="${SOURCE_VERSION:-pst2_v2}"
RESUME_MODE="${RESUME_MODE:-auto}"

# -----------------------------------------------------------------------------
# 4. Training budget, DataLoader, D1/D2/E/N3/N4 feature flags
# -----------------------------------------------------------------------------
# Default 170 * 3 ranks * 2 grad_accum = 1020 effective batch (preserves the ~1024 target
# schedule across 3 GPUs while hitting exact 0.90 multi-target quota: 153/170 per rank).
PER_GPU_BS="${PER_GPU_BS:-170}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-2}"
MAX_STEPS="${MAX_STEPS:-40000}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"
FULL_VAL_INTERVAL="${FULL_VAL_INTERVAL:-2000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-20000}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
SEQ2SEQ_WEIGHT="${SEQ2SEQ_WEIGHT:-0.1}"
STOP_LOSS_WEIGHT="${STOP_LOSS_WEIGHT:-1.0}"

# D1 controlled augmentation (clean_baseline default; controlled_pilot requires cache guard maps)
AUGMENTATION_MODE="${AUGMENTATION_MODE:-clean_baseline}"
AUG_SEED="${AUG_SEED:-42}"
AUG_UNK_LANG_PROB="${AUG_UNK_LANG_PROB:-0.0}"

# D2 + Req 3 joint pre-tokenization sampler (>=0.90 multi-occupation draw quota)
QUOTA_SCHEDULE_MODE="${QUOTA_SCHEDULE_MODE:-gate_staged}"
SAMPLER_PHASE="${SAMPLER_PHASE:-multi_target_quota}"
SAMPLER_SEED="${SAMPLER_SEED:-42}"
MODEL_INIT_SEED="${MODEL_INIT_SEED:-42}"
MIN_MULTI_TARGET_QUOTA="${MIN_MULTI_TARGET_QUOTA:-0.90}"
ALLOW_LOWER_QUOTA_COMPARISON="${ALLOW_LOWER_QUOTA_COMPARISON:-0}"
SAMPLER_MULTI_CODE_BOOST="${SAMPLER_MULTI_CODE_BOOST:-1.0}"
SAMPLER_MAX_MULTI_CODE_SHARE="${SAMPLER_MAX_MULTI_CODE_SHARE:-1.0}"
SAMPLER_LANG_SMOOTHING_ALPHA="${SAMPLER_LANG_SMOOTHING_ALPHA:-0.75}"
SAMPLER_MAX_REPEATS_PER_FAMILY="${SAMPLER_MAX_REPEATS_PER_FAMILY:-}"

# Optional switches (aligned with slurm_finetune_pst2_v2.example.sbatch)
BASELINE_METRICS_JSON="${BASELINE_METRICS_JSON:-}"
INIT_CKPT="${INIT_CKPT:-}"
INIT_ONLY_ENCODER="${INIT_ONLY_ENCODER:-1}"
REBUILD_CACHE="${REBUILD_CACHE:-0}"
USE_ENCODER_PADDING_MASK="${USE_ENCODER_PADDING_MASK:-0}"
ENABLE_COUNT_HEAD="${ENABLE_COUNT_HEAD:-0}"
ENABLE_ABSTENTION_HEAD="${ENABLE_ABSTENTION_HEAD:-0}"
NEGATIVE_POOL_DIR="${NEGATIVE_POOL_DIR:-}"
MAX_NEGATIVE_SHARE="${MAX_NEGATIVE_SHARE:-0.0}"
MAX_SYNTHETIC_NEGATIVE_SHARE="${MAX_SYNTHETIC_NEGATIVE_SHARE:-0.0}"
LOG_ENCODER_GRAD_CONTRIB="${LOG_ENCODER_GRAD_CONTRIB:-1}"
LOG_WANDB="${LOG_WANDB:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-occpast-pst2-v2}"

# -----------------------------------------------------------------------------
# 5. Early safety validation (applies to --dry-run, --preflight, and training)
# -----------------------------------------------------------------------------
if [[ ! "$EXPECTED_LOOKUP_SHA256" =~ ^[0-9a-fA-F]{64}$ ]]; then
  echo "ERROR: EXPECTED_LOOKUP_SHA256 must be a 64-character hex SHA-256 digest, got '${EXPECTED_LOOKUP_SHA256}'." >&2
  exit 2
fi

if command -v realpath >/dev/null 2>&1; then
  RESOLVED_REPO="$(realpath -m "$REPO_ROOT")"
  RESOLVED_SAVE="$(realpath -m "$SAVE_DIR")"
else
  RESOLVED_REPO="${REPO_ROOT%/}"
  RESOLVED_SAVE="${SAVE_DIR%/}"
fi
if [[ "$RESOLVED_SAVE" == "$RESOLVED_REPO" || "$RESOLVED_SAVE" == "${RESOLVED_REPO}/"* ]]; then
  echo "ERROR: SAVE_DIR (${SAVE_DIR}) must be outside REPO_ROOT (${REPO_ROOT})." >&2
  exit 2
fi

if [[ ! -f "$ENTRY" ]]; then
  echo "ERROR: Missing entry script: ${ENTRY}" >&2
  exit 2
fi

# -----------------------------------------------------------------------------
# 6. Assemble explicit finetune.py CLI arguments
# -----------------------------------------------------------------------------
# Never pass --drop-bad-labels, --min-double-ratio, --debug-double-assert-min-ratio,
# or --measure-baseline-before-train.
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
  --loss-objective "${LOSS_OBJECTIVE:-canonical_pst2}"
  --decoder-dropout "${DECODER_DROPOUT:-0}"
  --warmup-pct "${WARMUP_PCT:-0.05}"
  --use-gold-num-codes-loss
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
)

if (( NUM_WORKERS > 0 )); then
  CMD_ARGS+=(
    --prefetch-factor "$PREFETCH_FACTOR"
    --persistent-workers
  )
fi

CMD_ARGS+=(
  --pin-memory
  --use-amp
  --sampler-mode joint_stratified
  --quota-schedule-mode "$QUOTA_SCHEDULE_MODE"
  --sampler-phase "$SAMPLER_PHASE"
  --sampler-seed "$SAMPLER_SEED"
  --model-init-seed "$MODEL_INIT_SEED"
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

if [[ "${LOSS_OBJECTIVE:-canonical_pst2}" == legacy_order_invariant ]]; then
  CMD_ARGS+=(--enforce-double-coverage --guard-all-positive-gate)
fi
if [[ "$ALLOW_LOWER_QUOTA_COMPARISON" == "1" ]]; then
  CMD_ARGS+=(--allow-lower-quota-comparison)
fi

if [[ "${QUOTA_CONTROL:-0}" == 1 ]]; then
  CMD_ARGS+=(--quota-control)
fi
if [[ "${QUOTA_RESUME_PAUSED:-0}" == 1 ]]; then
  CMD_ARGS+=(--quota-resume-paused)
fi
if [[ "${QUOTA_HOLD_STAGE:-0}" == 1 ]]; then
  CMD_ARGS+=(--quota-hold-stage)
fi
if [[ -n "${QUOTA_RESUME_STAGE:-}" ]]; then
  CMD_ARGS+=(--quota-resume-stage "$QUOTA_RESUME_STAGE")
fi
CMD_ARGS+=(--quota-initial-cap "${QUOTA_INITIAL_CAP:-12000}")
if [[ -n "${QUOTA_INITIAL_MIN_F1:-}" ]]; then
  CMD_ARGS+=(--quota-initial-min-f1 "$QUOTA_INITIAL_MIN_F1")
fi
if [[ -n "${QUOTA_LATE_GRAD_ACCUM:-}" ]]; then
  CMD_ARGS+=(--quota-late-grad-accum "$QUOTA_LATE_GRAD_ACCUM")
fi
if [[ -n "$ALLOWLIST_MANIFEST" ]]; then
  CMD_ARGS+=(--allowlist-manifest "$ALLOWLIST_MANIFEST")
fi

if [[ "$REBUILD_CACHE" == "1" ]]; then
  CMD_ARGS+=(--rebuild-cache)
fi

if [[ -n "$SAMPLER_MAX_REPEATS_PER_FAMILY" ]]; then
  CMD_ARGS+=(--sampler-max-repeats-per-family "$SAMPLER_MAX_REPEATS_PER_FAMILY")
fi

if [[ -n "$BASELINE_METRICS_JSON" ]]; then
  CMD_ARGS+=(--baseline-metrics-json "$BASELINE_METRICS_JSON" --require-measured-baseline)
fi

if [[ -n "$INIT_CKPT" ]]; then
  CMD_ARGS+=(--initial-checkpoint "$INIT_CKPT")
  if [[ "$INIT_ONLY_ENCODER" == "1" ]]; then
    CMD_ARGS+=(--only-encoder)
  fi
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
  CMD_ARGS+=(--log-wandb --wandb-project-name "$WANDB_PROJECT")
fi

if [[ "$PREFLIGHT" == "1" ]]; then
  CMD_ARGS+=(--print-training-schedule-only)
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD_ARGS+=("${EXTRA_ARGS[@]}")
fi

# -----------------------------------------------------------------------------
# 7. Rendezvous & launcher command assembly
# -----------------------------------------------------------------------------
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-$((15000 + (RANDOM % 40000)))}"
export MASTER_ADDR MASTER_PORT NNODES NPROC_PER_NODE

if [[ -n "$TORCHRUN_BIN" ]]; then
  LAUNCHER_CMD=("$TORCHRUN_BIN")
else
  LAUNCHER_CMD=("$PYTHON_BIN" -m torch.distributed.run)
fi

LAUNCHER_CMD+=(
  --nnodes "$NNODES"
  --nproc_per_node "$NPROC_PER_NODE"
  --node_rank 0
  --rdzv_backend c10d
  --rdzv_endpoint "${MASTER_ADDR}:${MASTER_PORT}"
  "$ENTRY"
  "${CMD_ARGS[@]}"
)

path_status() {
  local kind="$1"
  local path="$2"
  case "$kind" in
    exec) [[ -x "$path" ]] && echo "present" || echo "MISSING" ;;
    dir)  [[ -d "$path" ]] && echo "present" || echo "MISSING" ;;
    file) [[ -f "$path" ]] && echo "present" || echo "MISSING" ;;
  esac
}

if [[ "$DRY_RUN" == "1" ]]; then
  MODE_LABEL="train"
  if [[ "$PREFLIGHT" == "1" ]]; then
    MODE_LABEL="preflight"
  fi
  echo "=== OCCPAST Splinter PST2 v2 Dry Run ==="
  echo "Mode                   : ${MODE_LABEL}"
  echo "CUDA_VISIBLE_DEVICES   : ${CUDA_VISIBLE_DEVICES}"
  echo "NNODES / NPROC_PER_NODE: ${NNODES} / ${NPROC_PER_NODE}"
  echo "MASTER_ADDR:MASTER_PORT: ${MASTER_ADDR}:${MASTER_PORT}"
  echo "REPO_ROOT              : ${REPO_ROOT}"
  echo "ENTRY                  : ${ENTRY} ($(path_status file "$ENTRY"))"
  if [[ -n "$TORCHRUN_BIN" ]]; then
    echo "TORCHRUN_BIN           : ${TORCHRUN_BIN} ($(path_status exec "$TORCHRUN_BIN"))"
  else
    echo "PYTHON_BIN             : ${PYTHON_BIN} ($(path_status exec "$PYTHON_BIN"))"
  fi
  echo "ALLOWED_DATA_ROOT      : ${ALLOWED_DATA_ROOT} ($(path_status dir "$ALLOWED_DATA_ROOT"))"
  echo "DATA                   : ${DATA} ($(path_status file "$DATA"))"
  echo "SCHEME                 : ${SCHEME} ($(path_status file "$SCHEME"))"
  echo "PST2_LOOKUP            : ${PST2_LOOKUP} ($(path_status file "$PST2_LOOKUP"))"
  echo "EXPECTED_LOOKUP_SHA256 : ${EXPECTED_LOOKUP_SHA256}"
  if [[ -n "$ALLOWLIST_MANIFEST" ]]; then
    echo "ALLOWLIST_MANIFEST     : ${ALLOWLIST_MANIFEST} ($(path_status file "$ALLOWLIST_MANIFEST"))"
  else
    echo "ALLOWLIST_MANIFEST     : <disabled>"
  fi
  if [[ -n "$BASELINE_METRICS_JSON" ]]; then
    echo "BASELINE_METRICS_JSON  : ${BASELINE_METRICS_JSON} ($(path_status file "$BASELINE_METRICS_JSON"))"
  fi
  if [[ -n "$INIT_CKPT" ]]; then
    echo "INIT_CKPT              : ${INIT_CKPT} ($(path_status file "$INIT_CKPT"))"
  fi
  if [[ -n "$NEGATIVE_POOL_DIR" ]]; then
    echo "NEGATIVE_POOL_DIR      : ${NEGATIVE_POOL_DIR} ($(path_status dir "$NEGATIVE_POOL_DIR"))"
  fi
  echo "SAVE_DIR               : ${SAVE_DIR}"
  echo "PerGpuBS / GradAccum   : ${PER_GPU_BS} / ${GRAD_ACCUM_STEPS} (effective=$((PER_GPU_BS * NPROC_PER_NODE * GRAD_ACCUM_STEPS)))"
  echo "MaxSteps               : ${MAX_STEPS}"
  printf 'Command:'
  for tok in "${LAUNCHER_CMD[@]}"; do
    printf ' %q' "$tok"
  done
  printf '\n'
  exit 0
fi

# -----------------------------------------------------------------------------
# 8. Runtime prerequisite checks (applies to both --preflight and training)
# -----------------------------------------------------------------------------
if [[ -n "$TORCHRUN_BIN" ]]; then
  [[ -x "$TORCHRUN_BIN" ]] || { echo "ERROR: Missing executable TORCHRUN_BIN: ${TORCHRUN_BIN}" >&2; exit 2; }
else
  [[ -x "$PYTHON_BIN" ]] || { echo "ERROR: Missing executable PYTHON_BIN: ${PYTHON_BIN}" >&2; exit 2; }
fi

[[ -d "$ALLOWED_DATA_ROOT" ]] || { echo "ERROR: Missing ALLOWED_DATA_ROOT directory: ${ALLOWED_DATA_ROOT}" >&2; exit 2; }
[[ -f "$DATA"              ]] || { echo "ERROR: Missing DATA file: ${DATA}" >&2; exit 2; }
[[ -f "$SCHEME"            ]] || { echo "ERROR: Missing SCHEME file: ${SCHEME}" >&2; exit 2; }
[[ -f "$PST2_LOOKUP"       ]] || { echo "ERROR: Missing PST2_LOOKUP file: ${PST2_LOOKUP}" >&2; exit 2; }

if [[ -n "$ALLOWLIST_MANIFEST" ]]; then
  [[ -f "$ALLOWLIST_MANIFEST" ]] || { echo "ERROR: Missing ALLOWLIST_MANIFEST file: ${ALLOWLIST_MANIFEST}" >&2; exit 2; }
fi
if [[ -n "$BASELINE_METRICS_JSON" ]]; then
  [[ -f "$BASELINE_METRICS_JSON" ]] || { echo "ERROR: Missing BASELINE_METRICS_JSON file: ${BASELINE_METRICS_JSON}" >&2; exit 2; }
fi
if [[ -n "$INIT_CKPT" ]]; then
  [[ -f "$INIT_CKPT" ]] || { echo "ERROR: Missing INIT_CKPT file: ${INIT_CKPT}" >&2; exit 2; }
fi
if [[ -n "$NEGATIVE_POOL_DIR" ]]; then
  [[ -d "$NEGATIVE_POOL_DIR" ]] || { echo "ERROR: Missing NEGATIVE_POOL_DIR directory: ${NEGATIVE_POOL_DIR}" >&2; exit 2; }
fi

if [[ "$LOG_WANDB" == "1" ]]; then
  : "${WANDB_API_KEY:?ERROR: Set WANDB_API_KEY when LOG_WANDB=1.}"
  export WANDB_DIR="$SAVE_DIR"
fi

# -----------------------------------------------------------------------------
# 9. Launch torchrun with graceful SIGUSR1/TERM/INT forwarding
# -----------------------------------------------------------------------------
mkdir -p "$SAVE_DIR"
cd "$REPO_ROOT"

MODE_LABEL="train"
if [[ "$PREFLIGHT" == "1" ]]; then
  MODE_LABEL="preflight"
fi

echo "=== OCCPAST Splinter PST2 v2 Launch (${MODE_LABEL}) ==="
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} NNODES=${NNODES} NPROC_PER_NODE=${NPROC_PER_NODE}"
echo "SaveDir=${SAVE_DIR}"
echo "DataRoot=${ALLOWED_DATA_ROOT}"
echo "ExpectedLookupSHA256=${EXPECTED_LOOKUP_SHA256}"
echo "QuotaSchedule=${QUOTA_SCHEDULE_MODE} FullValidationInterval=${FULL_VAL_INTERVAL}"
echo "MinMultiTargetQuota=${MIN_MULTI_TARGET_QUOTA} AllowLowerQuotaComparison=${ALLOW_LOWER_QUOTA_COMPARISON} ModelInitSeed=${MODEL_INIT_SEED}"
echo "PerGpuBS=${PER_GPU_BS} GradAccum=${GRAD_ACCUM_STEPS} EffectiveBS=$((PER_GPU_BS * NPROC_PER_NODE * GRAD_ACCUM_STEPS)) MaxSteps=${MAX_STEPS}"
echo "Rendezvous=${MASTER_ADDR}:${MASTER_PORT}"

TORCHRUN_PID=""
forward_stop_signal() {
  local sig="${1:-TERM}"
  echo "Forwarding ${sig} to torchrun workers (pid=${TORCHRUN_PID:-none}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)" >&2
  if [[ -n "${TORCHRUN_PID:-}" ]] && kill -0 "$TORCHRUN_PID" 2>/dev/null; then
    if command -v pkill >/dev/null 2>&1; then
      pkill -USR1 -P "$TORCHRUN_PID" 2>/dev/null || kill -TERM "$TORCHRUN_PID" 2>/dev/null || true
    else
      kill -TERM "$TORCHRUN_PID" 2>/dev/null || true
    fi
  fi
}
trap 'forward_stop_signal USR1' USR1
trap 'forward_stop_signal TERM' TERM
trap 'forward_stop_signal INT' INT

"${LAUNCHER_CMD[@]}" &
TORCHRUN_PID=$!

RC=0
while true; do
  if wait "$TORCHRUN_PID"; then
    RC=0
    break
  else
    RC=$?
    if (( RC > 128 )) && kill -0 "$TORCHRUN_PID" 2>/dev/null; then
      continue
    fi
    break
  fi
done
exit "$RC"
