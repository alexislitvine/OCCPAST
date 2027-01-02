from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any

try:
    import torch
    import torch.distributed as dist
    import torch.backends.cudnn as cudnn
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler
    from torch.nn.parallel import DistributedDataParallel as DDP
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python environments without torch
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    cudnn = None  # type: ignore[assignment]
    AdamW = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    DistributedSampler = None  # type: ignore[assignment]
    DDP = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    import yaml
except ImportError:  # pragma: no cover - optional dependency
    yaml = None  # type: ignore[assignment]

try:
    from transformers import (
        get_linear_schedule_with_warmup,
        CanineTokenizer,
    )
except ImportError:  # pragma: no cover - optional dependency
    get_linear_schedule_with_warmup = None  # type: ignore[assignment]
    CanineTokenizer = Any  # type: ignore[misc,assignment]

try:
    import pandas as pd
except ImportError:  # pragma: no cover - optional dependency
    pd = None  # type: ignore[assignment]

from histocc.artifact_manifest import (
    ArtifactManifest,
    build_artifact_manifest,
)
from histocc.attacker import assert_no_stacked_augmentation
from histocc.augmentation import (
    AugmentationGuardError,
    AugmentationPolicy,
    ControlledAugmenter,
)
from histocc.dataloader import (
    BatchTokenizingCollator,
    OccDatasetMixerInMemMultipleFiles,
    PreparedOccupationDataset,
    TypedOccupationStore,
    debug_collate,
)
from histocc.evaluation_runner import (
    MultiTargetCollapseGateConfig,
    load_baseline_metrics_json,
    select_frozen_validation_panel,
)
from histocc.formatter import (
    BlockyFormatter,
    construct_general_purpose_formatter,
    PAD_IDX,
    EOS_IDX,
)
from histocc.formatter.general_purpose import construct_pst2_v2_formatter
from histocc.input_profiles import (
    LEGACY_HISCO_PROFILE,
    LEGACY_PST2_V1_PROFILE,
    PST2_V2_PROFILE,
    get_input_profile,
)
from histocc.model_assets import (
    Seq2SeqMixerOccCANINE,
    load_tokenizer,
)
from histocc.negative_pool import (
    NegativeExposureController,
    NegativeExposurePolicy,
    load_archived_adversarial_csv,
    load_negative_pool,
)
from histocc.provenance import (
    DEFAULT_TRAINING_DATA_REPO,
    ProvenanceError,
    validate_no_occpast_occupational_path,
    validate_repo_data_path,
    validate_save_path_no_legacy_clobber,
)
from histocc.pst2_lookup import (
    CANONICAL_PST2_CODE_WIDTH,
    CANONICAL_PST2_SLOT_CAPACITY,
    HARD_MAX_PREDICTED_CODES,
    PST2Lookup,
    validate_slot_capacity,
)
from histocc.samplers import (
    DistributedLanguageBalancedSampler,
    JointSamplerConfig,
    JointStratifiedBatchSampler,
    MIN_MULTI_TARGET_DRAW_QUOTA,
    MultiTargetQuotaError,
    PHASE_FINAL_NATURAL,
    PHASE_GENTLE_BOOST,
    PHASE_MULTI_TARGET_QUOTA,
    PHASE_NATURAL,
    estimate_exposure_budget,
)
from histocc.seq2seq_mixer_engine import train
from histocc.target_cleaning import clean_target_value
from histocc.target_prep import (
    load_augmentation_guard_maps_from_cache,
    prepare_and_write_finetuning_data,
)
from histocc.utils import wandb_init
from histocc.utils.decoder import CompiledPrefixTable, ConstrainedSetDecoder
from histocc.utils.distributed import configure_slurm_env
from histocc.utils.io import (
    atomic_write_json,
    check_prepared_data_cache,
    load_checkpoint_cpu,
    load_states,
)

if _HAS_TORCH:
    from histocc.loss import BlockOrderInvariantLoss, LossMixer
    from histocc.loss.order_invariant import CanonicalPST2SequenceLoss
    from histocc.loss.mixer import PST2MixerLoss
else:  # pragma: no cover
    BlockOrderInvariantLoss = None  # type: ignore[assignment]
    LossMixer = None  # type: ignore[assignment]
    CanonicalPST2SequenceLoss = None  # type: ignore[assignment]
    PST2MixerLoss = None  # type: ignore[assignment]

try:
    # want to do import to set has_wandb even if not used directly
    import wandb # pylint: disable=W0611
    has_wandb = True # pylint: disable=C0103
except ImportError:
    has_wandb = False # pylint: disable=C0103


def _cli_arg_supplied(option: str, argv: list[str] | None = None) -> bool:
    args_list = sys.argv[1:] if argv is None else argv
    return any(arg == option or arg.startswith(f'{option}=') for arg in args_list)


def build_dataloader_kwargs(
    *,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int | None = None,
    persistent_workers: bool = False,
    collate_fn: Any = None,
) -> dict[str, Any]:
    """Build safe PyTorch ``DataLoader`` kwargs honoring CLI options.

    Worker-only kwargs (``prefetch_factor``, ``persistent_workers``) are OMITTED
    when ``num_workers == 0`` (PyTorch raises ValueError if either is passed with
    zero workers).
    """
    if int(num_workers) < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}.")
    kwargs: dict[str, Any] = {
        'num_workers': int(num_workers),
        'pin_memory': bool(pin_memory),
    }
    if int(num_workers) > 0:
        if persistent_workers:
            kwargs['persistent_workers'] = True
        if prefetch_factor is not None:
            if int(prefetch_factor) <= 0:
                raise ValueError(f"prefetch_factor must be > 0, got {prefetch_factor}.")
            kwargs['prefetch_factor'] = int(prefetch_factor)
    if collate_fn is not None:
        kwargs['collate_fn'] = collate_fn
    return kwargs


def resolve_resume_mode(resume_mode: str, *, only_encoder: bool = False) -> str:
    """Normalize CLI ``--resume-mode`` (incl. ``'init'``) for ``histocc.utils.io.load_states``."""
    mode = str(resume_mode).strip().lower()
    if mode == "init":
        return "init_encoder" if only_encoder else "init_weights"
    if mode in {"auto", "resume", "fresh", "init_weights", "init_encoder"}:
        return mode
    raise ValueError(
        f"Unsupported --resume-mode {resume_mode!r}; expected auto, resume, init, fresh, init_weights, or init_encoder."
    )


def build_controlled_augmenter_from_args(
    args: argparse.Namespace,
    *,
    is_training_split: bool = True,
    slot_capacity: int = CANONICAL_PST2_SLOT_CAPACITY,
    max_input_len: int = 128,
    tokenizer: Any = None,
    legacy_attacker: object | None = None,
    heldout_grouping_keys: Any = None,
    known_title_targets: Any = None,
    prepared_cache_dir: str | os.PathLike | None = None,
    require_guard_maps_for_pilot: bool = True,
) -> ControlledAugmenter | None:
    """Build a D1 ``ControlledAugmenter`` from CLI arguments and guard against stacking/leakage."""
    mode = getattr(args, "augmentation_mode", None)
    if mode is None:
        if getattr(args, "input_profile", None) == PST2_V2_PROFILE:
            mode = "clean_baseline"
        else:
            return None

    mode_norm = str(mode).strip().lower()
    split_name = "train" if is_training_split else "val"
    resolved_heldout = heldout_grouping_keys
    resolved_known = known_title_targets
    if mode_norm == "legacy":
        return None
    if mode_norm == "none":
        policy = AugmentationPolicy.clean_baseline(
            run_seed=int(getattr(args, "aug_seed", 42)),
            split=split_name,
            slot_capacity=slot_capacity,
            max_input_len=max_input_len,
            enabled=False,
        )
    elif mode_norm == "clean_baseline":
        policy = AugmentationPolicy.clean_baseline(
            run_seed=int(getattr(args, "aug_seed", 42)),
            split=split_name,
            slot_capacity=slot_capacity,
            max_input_len=max_input_len,
            unk_lang_prob=float(getattr(args, "aug_unk_lang_prob", 0.0)),
        )
    elif mode_norm == "controlled_pilot":
        if is_training_split and prepared_cache_dir is not None and (
            resolved_heldout is None or resolved_known is None
        ):
            cache_heldout, cache_known = load_augmentation_guard_maps_from_cache(
                prepared_cache_dir,
                target_cols=getattr(args, "target_cols", None),
                input_col="occ1",
                language_col="lang",
            )
            if resolved_heldout is None:
                resolved_heldout = cache_heldout
            if resolved_known is None:
                resolved_known = cache_known

        overrides: dict[str, Any] = {
            "split": split_name,
            "slot_capacity": slot_capacity,
            "max_input_len": max_input_len,
        }
        if getattr(args, "aug_ocr_share", None) is not None:
            overrides["ocr_share"] = float(args.aug_ocr_share)
        if getattr(args, "aug_punct_share", None) is not None:
            overrides["punctuation_spacing_share"] = float(args.aug_punct_share)
        abbrev_override = getattr(args, "aug_abbrev_share", None)
        spelling_override = getattr(args, "aug_spelling_share", None)
        if abbrev_override is not None or spelling_override is not None:
            a_val = float(abbrev_override or 0.0)
            s_val = float(spelling_override or 0.0)
            combined = a_val + s_val
            overrides["abbreviation_case_share"] = combined
            if combined > 0.0:
                overrides["abbreviation_within_bucket_ratio"] = a_val / combined
        if getattr(args, "aug_combination_share", None) is not None:
            overrides["combination_share"] = float(args.aug_combination_share)
            if float(args.aug_combination_share) > 0.0:
                overrides["enable_composition"] = True

        base = AugmentationPolicy.default_pilot(
            run_seed=int(getattr(args, "aug_seed", 42)),
            unk_lang_prob=float(getattr(args, "aug_unk_lang_prob", 0.0)),
        )
        params = dict(base.__dict__)
        params.update(overrides)
        used = (
            params["ocr_share"]
            + params["punctuation_spacing_share"]
            + params["abbreviation_case_share"]
            + params["combination_share"]
        )
        params["original_share"] = max(0.0, 1.0 - used)
        policy = AugmentationPolicy(**params)
    else:
        raise ValueError(f"Unsupported --augmentation-mode {mode!r}.")

    aug = ControlledAugmenter(
        policy=policy,
        heldout_grouping_keys=resolved_heldout if resolved_heldout is not None else (),
        known_title_targets=resolved_known,
        legacy_attacker=legacy_attacker,
        tokenizer=tokenizer,
        require_leakage_guards=bool(
            require_guard_maps_for_pilot
            and is_training_split
            and mode_norm == "controlled_pilot"
        ),
    )
    assert_no_stacked_augmentation(legacy_attacker, aug)
    return aug


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser()

    # File paths, data & model choices
    parser.add_argument('--save-path', type=str, default='./Finetuned/', help='Directory to store fine-tuned model, incl. processed data')
    parser.add_argument('--save-interval', type=int, default=1000, help='Number of steps between saving model')
    parser.add_argument('--dataset', type=str, default=None, help='Filename of dataset')
    parser.add_argument('--input-col', type=str, default='occ1', help='Column name of column with occupational descriptions')
    parser.add_argument('--target-cols', type=str, nargs='+', default=None, help='List of column names with labels')

    # Package A0/A1/A2/A3: Profile, lookup pinning, cache manifest & resume mode
    parser.add_argument(
        '--input-profile',
        type=str,
        choices=[PST2_V2_PROFILE, LEGACY_PST2_V1_PROFILE, LEGACY_HISCO_PROFILE],
        default=None,
        help='Explicit named preprocessing/label compatibility profile (pst2_v2, legacy_pst2_v1, legacy_hisco). Omit to preserve legacy default.',
    )
    parser.add_argument('--pst2-lookup', type=str, default=None, help='Path to digest-pinned PST2_Code_Lookup.json for pst2_v2 validation.')
    parser.add_argument('--expected-lookup-sha256', type=str, default=None, help='Expected SHA-256 hex digest of --pst2-lookup.')
    parser.add_argument('--allowed-data-root', type=str, default=None, help='Designated training repository root for Req 1 provenance containment (defaults to /home/alexis/pst2-training-pipeline under pst2_v2).')
    parser.add_argument('--allowlist-manifest', type=str, default=None, help='Optional path to data_lineage_allowlist.json or assembly manifest.json for Req 1 SHA-256 allowlist verification.')
    parser.add_argument('--rebuild-cache', action='store_true', default=False, help='Force rebuild of prepared cache directory even if cache_manifest.json exists or mismatches.')
    parser.add_argument(
        '--resume-mode',
        type=str,
        choices=['auto', 'resume', 'init', 'fresh', 'init_weights', 'init_encoder'],
        default='auto',
        help='Explicit checkpoint resume/initialization policy (auto, resume, init, fresh, init_weights, init_encoder).',
    )
    parser.add_argument('--source-version', type=str, default='', help='Source release/build identifier recorded in cache & artifact manifests.')
    parser.add_argument('--split-seed', type=int, default=42, help='Deterministic split seed when dataset has no pre-assigned split column.')
    parser.add_argument('--split-col', type=str, default='split', help='Optional pre-assigned split column name (train/val/cal/test).')
    parser.add_argument('--strict-csv-contract', action='store_true', default=False, help='Enforce full PST2 v2 CSV column contract during target preparation.')
    parser.add_argument('--keep-debug-metadata', action='store_true', default=False, help='Retain row-level debug metadata in TypedOccupationStore (off by default).')

    # Language (must specify none or one of below, cannot specify both)
    parser.add_argument('--language', type=str, default='unk', help='Occupational description language')
    parser.add_argument('--language-col', type=str, default=None, help='Optional column name in --dataset with language')
    
    # Distributed training
    parser.add_argument('--distributed', action='store_true', default=False, help='Enable distributed training across multiple GPUs')
    parser.add_argument('--local_rank', type=int, default=-1, help='Local rank for distributed training (set automatically by torch.distributed.launch)')
    parser.add_argument('--world-size', type=int, default=1, help='Number of processes for distributed training')

    # Data settings
    parser.add_argument('--block-size', type=int, default=5, help='Maximum number of characters in target (e.g., this is 5 for the HISCO system, 9 for pst2_v2)')
    parser.add_argument('--share-val', type=float, default=0.1, help='Share of data set aside for tracking model performance')
    parser.add_argument('--use-within-block-sep', action='store_true', default=False, help='Whether to use "," as a separator for tokens WITHIN a code. Useful for, e.g., PSTI')
    parser.add_argument('--drop-bad-labels', action='store_true', default=False, help='Omit all observations where labels not adhere to formatting rules (legacy only; disabled under pst2_v2).')
    parser.add_argument('--allow-codes-shorter-than-block-size', action='store_true', default=False, help='Allow for codes shorter than block size. If not specified, such codes will raise an error, as they may indicate that leading zeroes have accidently been dropped.')

    # Logging parameters
    parser.add_argument('--log-interval', type=int, default=100, help='Number of steps between reporting training stats')
    parser.add_argument('--eval-interval', type=int, default=1000, help='Number of steps between calculating and logging validation performance')
    parser.add_argument('--log-wandb', action='store_true', default=False, help='Whether to log validation performance using W&B')
    parser.add_argument('--wandb-project-name', type=str, default='histco-v2-mixer')

    # Data parameters
    parser.add_argument('--num-epochs', type=int, default=5, help='Backward-compatible epoch stop. Prefer --max-steps for step-centric training.')
    parser.add_argument('--max-steps', type=int, default=None, help='Total optimizer update steps to train. If omitted, derived from --num-epochs and --grad-accum-steps.')
    parser.add_argument('--per-gpu-batch-size', type=int, default=None, help='Samples per GPU/process per dataloader forward/backward pass.')
    parser.add_argument('--batch-size', type=int, default=None, help='Deprecated alias for --per-gpu-batch-size.')
    parser.add_argument('--grad-accum-steps', type=int, default=1, help='Micro-batches accumulated before each optimizer.step().')
    parser.add_argument('--num-workers', type=int, default=0, help='Number of workers for data loading')
    parser.add_argument('--balanced-language-sampling', action='store_true', default=False, help='Sample training batches by first sampling language uniformly, then sampling rows uniformly within that language (DDP-aware).')
    parser.add_argument('--balanced-language-debug-batches', type=int, default=5, help='Number of first batches per epoch (rank 0) to print language counts for when --balanced-language-sampling is enabled.')
    parser.add_argument('--prefetch-factor', type=int, default=None, help='Number of batches loaded in advance by each worker (default: None uses PyTorch default of 2)')
    parser.add_argument('--pin-memory', action='store_true', default=False, help='Pin memory for faster data transfer to GPU')
    parser.add_argument('--persistent-workers', action='store_true', default=False, help='Keep workers alive between epochs (requires num_workers > 0)')

    # Package D1: Controlled augmentation flags
    parser.add_argument(
        '--augmentation-mode',
        type=str,
        choices=['legacy', 'clean_baseline', 'controlled_pilot', 'none'],
        default=None,
        help='Augmentation strategy (pst2_v2 disables legacy AttackerClass to prevent stacked edits).',
    )
    parser.add_argument('--aug-seed', type=int, default=42, help='Deterministic run seed for ControlledAugmenter.')
    parser.add_argument('--aug-ocr-share', type=float, default=None, help='Override D1 OCR/handwriting operator budget share.')
    parser.add_argument('--aug-punct-share', type=float, default=None, help='Override D1 punctuation/spacing operator budget share.')
    parser.add_argument('--aug-abbrev-share', type=float, default=None, help='Override D1 verified abbreviation operator budget share.')
    parser.add_argument('--aug-spelling-share', type=float, default=None, help='Override D1 historical spelling/case operator budget share.')
    parser.add_argument('--aug-combination-share', type=float, default=None, help='Override D1 verified combination operator budget share.')
    parser.add_argument('--aug-unk-lang-prob', type=float, default=0.0, help='Independent unknown-language masking probability under ControlledAugmenter.')
    parser.add_argument('--enable-word-insertion', action='store_true', default=False, help='Legacy AttackerClass random word insertion (skipped for val and when off).')

    # Package D2 + Req 2: Joint pre-tokenization sampler & binding >=0.90 multi-target quota flags
    parser.add_argument(
        '--sampler-mode',
        type=str,
        choices=['default', 'balanced_language', 'joint_stratified'],
        default=None,
        help='Training sampler mode (pst2_v2 defaults to joint_stratified).',
    )
    parser.add_argument('--quota-schedule-mode', choices=['fixed', 'gate_staged'], default='fixed',
                        help='Use full free-decoding validation to move from 90%% to 50%% to 20%%.')
    parser.add_argument('--allow-lower-quota-comparison', action='store_true',
                        help='Explicitly allow an enforced fixed PST2 v2 quota below 0.90 for a matched quota comparison run.')
    parser.add_argument('--quota-control', action='store_true',
                        help='Hold the first transition snapshot at 90%% for two full evaluations.')
    parser.add_argument('--quota-resume-paused', action='store_true',
                        help='Explicitly resume a controller pause from last.bin and reset its gate window.')
    parser.add_argument('--quota-hold-stage', action='store_true',
                        help='Keep the selected quota fixed for a matched continuation control.')
    parser.add_argument('--quota-resume-stage', type=int, choices=[0, 1, 2], default=None,
                        help='Quota stage for an explicitly reviewed paused-checkpoint continuation.')
    parser.add_argument('--scheme-names', action='store_true',
                        help='Include guarded dictionary examples in 5%% of singleton draws.')
    parser.add_argument('--localized-scheme', help='Pinned multilingual scheme_names/names.csv')
    parser.add_argument('--rare-title-pool', help='Pinned experiment C JSON, PST2 only')
    parser.add_argument('--coverage-round', action='store_true',
                        help='Use a 30%% final quota and 85.5%% later F1 floor with independent accumulation.')
    parser.add_argument('--frequency-weighting', action='store_true',
                        help='Boost rows with rare training codes within existing quota strata.')
    parser.add_argument('--quota-initial-min-f1', type=float, default=None,
                        help='Override detection F1 only for the initial 90 percent quota.')
    parser.add_argument('--quota-initial-cap', type=int, default=12000,
                        help='Maximum applied updates at stage 0 before a gate pause.')
    parser.add_argument('--quota-late-grad-accum', type=int, default=None,
                        help='Optional accumulation after a successful full pass in the 50%% stage.')
    parser.add_argument('--sampler-phase', type=str, choices=[PHASE_NATURAL, PHASE_GENTLE_BOOST, PHASE_MULTI_TARGET_QUOTA, PHASE_FINAL_NATURAL], default=None, help='Initial JointStratifiedBatchSampler phase (pst2_v2 defaults to multi_target_quota).')
    parser.add_argument('--sampler-seed', type=int, default=42, help='Deterministic seed for JointStratifiedBatchSampler.')
    parser.add_argument('--model-init-seed', type=int, default=42,
                        help='Seed model-head initialization and per-rank training RNG for matched experiments.')
    parser.add_argument('--min-multi-target-quota', type=float, default=None, help='Minimum training draw quota for examples with >=2 distinct PST2 targets (Req 2; defaults to 0.90 under pst2_v2, rejects < 0.90 when enforced).')
    parser.add_argument('--enforce-min-multi-target-quota', action=argparse.BooleanOptionalAction, default=None, help='Fail fast if any global optimizer batch/phase/rank drops below --min-multi-target-quota (default True under pst2_v2).')
    parser.add_argument('--sampler-multi-code-boost', type=float, default=1.0, help='Boost factor for multi-code records inside non-quota strata.')
    parser.add_argument('--sampler-max-multi-code-share', type=float, default=1.0, help='Upper bound on multi-code share in JointStratifiedBatchSampler (default 1.0 to support >=0.90 quota).')
    parser.add_argument('--sampler-lang-smoothing-alpha', type=float, default=1.0, help='Language weight smoothing exponent count**alpha.')
    parser.add_argument('--sampler-max-repeats-per-family', type=int, default=None, help='Hard repeat cap per source family per epoch.')
    parser.add_argument('--sampler-max-translation-share', type=float, default=None, help='Hard cap on translation share in each epoch plan.')
    parser.add_argument('--sampler-max-synthetic-share', type=float, default=None, help='Hard cap on synthetic share in each epoch plan.')
    parser.add_argument('--sampler-final-natural-start-step', type=int, default=None, help='Optimizer step at which sampler returns to natural deployment mix (note: >=0.90 quota remains enforced when --enforce-min-multi-target-quota is active).')

    # Req 3 multi-target collapse & measured-baseline promotion gate thresholds on natural non-oversampled validation
    parser.add_argument('--baseline-metrics-json', type=str, default=None, help='Path to measured baseline validation metrics JSON used to gate best_val.bin checkpoint promotion against multi-occupation regression.')
    parser.add_argument('--measure-baseline-before-train', action=argparse.BooleanOptionalAction, default=None, help='Run step-0 full natural validation to capture measured baseline metrics when --baseline-metrics-json is not provided (defaults True under pst2_v2).')
    parser.add_argument('--require-measured-baseline', action=argparse.BooleanOptionalAction, default=None, help='Block checkpoint promotion if no measured baseline metrics are available (defaults True under pst2_v2).')
    parser.add_argument('--collapse-gate-min-multi-exact', type=float, default=0.05, help='Minimum free-decoded multi-target exact-set accuracy required for best_val.bin selection.')
    parser.add_argument('--collapse-gate-min-multi-recall', type=float, default=0.20, help='Minimum multi-target code recall required for best_val.bin selection.')
    parser.add_argument('--collapse-gate-min-multi-f1', type=float, default=0.0, help='Minimum multi-target code F1 required for best_val.bin selection.')
    parser.add_argument('--collapse-gate-min-multi-detect', type=float, default=0.20, help='Minimum multiple-detection recall required for best_val.bin selection.')
    parser.add_argument('--collapse-gate-max-false-multiple', type=float, default=0.25, help='Maximum false-multiple rate on singletons permitted for best_val.bin selection.')
    parser.add_argument('--collapse-gate-min-single-exact', type=float, default=0.20, help='Minimum single-target exact-set accuracy required for best_val.bin selection.')
    parser.add_argument('--collapse-gate-min-pred-multi-share', type=float, default=0.01, help='Minimum fraction of validation rows predicted as multi-target to prevent singleton collapse.')
    parser.add_argument('--collapse-gate-max-multi-exact-regression', type=float, default=0.0, help='Maximum allowed regression vs measured baseline multi-target exact-set accuracy (default 0.0).')
    parser.add_argument('--collapse-gate-max-multi-recall-regression', type=float, default=0.0, help='Maximum allowed regression vs measured baseline multi-target recall (default 0.0).')
    parser.add_argument('--collapse-gate-max-multi-f1-regression', type=float, default=0.0, help='Maximum allowed regression vs measured baseline multi-target F1 (default 0.0).')
    parser.add_argument('--collapse-gate-max-multi-detect-regression', type=float, default=0.0, help='Maximum allowed regression vs measured baseline multiple-detection recall (default 0.0).')

    # Package E / E2 / E4 / N3 / N4 objective & architecture flags
    parser.add_argument(
        '--loss-objective',
        type=str,
        choices=['legacy_order_invariant', 'canonical_pst2'],
        default=None,
        help='Training loss objective (pst2_v2 defaults to canonical_pst2).',
    )
    parser.add_argument('--stop-loss-weight', type=float, default=1.0, help='Weight of explicit boundary stop loss in CanonicalPST2SequenceLoss.')
    parser.add_argument('--guard-all-positive-gate', action='store_true', default=False, help='Guard legacy BlockOrderInvariantLoss against zero positive gate weight on all-positive batches.')
    parser.add_argument('--use-encoder-padding-mask', action='store_true', default=False, help='Opt-in E4 cross-attention encoder padding mask (default False for legacy parity).')
    parser.add_argument('--enable-abstention-head', action='store_true', default=False, help='Opt-in N4 binary abstention head on pooled CANINE features (default False for legacy parity).')
    parser.add_argument('--abstention-loss-weight', type=float, default=0.1, help='Weight of N4 masked binary abstention loss when --enable-abstention-head is enabled.')
    parser.add_argument('--enable-count-head', action='store_true', default=False, help='Opt-in E2 distinct-code count head on pooled CANINE features (default False for legacy parity).')
    parser.add_argument('--count-loss-weight', type=float, default=0.1, help='Weight of E2 distinct-code count CE loss when --enable-count-head is enabled.')
    parser.add_argument('--negative-pool-dir', type=str, default=None, help='Directory containing reviewed N3 multilingual negative pool CSVs.')
    parser.add_argument('--archived-negatives-csv', type=str, default=None, help='Deprecated: OCCPAST archived CSVs (e.g. merged_results.csv) are prohibited under Req 1; only repo-owned training-repo files are accepted.')
    parser.add_argument('--max-negative-share', type=float, default=0.0, help='Maximum total negative share in training draws (N3).')
    parser.add_argument('--max-synthetic-negative-share', type=float, default=0.0, help='Maximum synthetic negative share in training draws (N3 pilot cap <= 0.01).')
    parser.add_argument('--log-encoder-grad-contributions', action='store_true', default=False, help='Periodically log per-loss-component encoder gradient norms and shares.')
    parser.add_argument('--grad-contrib-log-interval', type=int, default=500, help='Optimizer step interval for encoder gradient contribution logging.')
    parser.add_argument('--eval-frozen-panel-size', type=int, default=256, help='Size of frozen validation panel for frequent mid-training checks (0 disables panel subsetting).')
    parser.add_argument('--full-val-interval', type=int, default=None, help='Optimizer step interval for full validation passes used for best_val.bin checkpoint selection.')
    parser.add_argument('--eval-free-decoding', action=argparse.BooleanOptionalAction, default=None, help='Run free decoding from BOS with deployed constraints as primary validation metric (default True on pst2_v2).')
    parser.add_argument('--eval-teacher-forced-diagnostics', action=argparse.BooleanOptionalAction, default=True, help='Log explicitly prefixed teacher_forced_* diagnostics alongside primary metrics.')

    # Model and optimizer parameters
    parser.add_argument('--learning-rate', type=float, default=2e-05)
    parser.add_argument('--seq2seq-weight', type=float, default=0.1)
    parser.add_argument('--warmup-pct', type=float, default=0.05, help='Warmup steps as percentage of total steps (default: 0.05 = 5%%)')
    parser.add_argument('--decoder-dropout', type=float, default=0.0,
                        help='Dropout in the sequence decoder only, in [0, 1).')
    parser.add_argument('--use-gold-num-codes-loss', action='store_true', default=False, help='Pass gold_num_codes into the seq2seq loss during training.')
    parser.add_argument('--coverage-penalty-weight', type=float, default=0.0, help='Extra penalty (feature flag) for PAD at required block starts when gold_num_codes>=2.')
    parser.add_argument('--enforce-double-coverage', action='store_true', default=False, help='Penalize PAD at block2 start for gold doubles (uses decoder logits).')
    parser.add_argument('--enforce-double-coverage-weight', type=float, default=0.0, help='Weight for enforce-double-coverage penalty (default 0; set to 1.0 when --enforce-double-coverage is set).')
    parser.add_argument('--enforce-no-pad-inside-block', action='store_true', default=False, help='Penalize PAD probability across all block2 positions for gold doubles.')
    parser.add_argument('--enforce-no-pad-inside-block-weight', type=float, default=0.0, help='Weight for --enforce-no-pad-inside-block penalty.')

    # Model initialization
    parser.add_argument('--initial-checkpoint', type=str, default=None, help='Model weights to use for initialization. Discarded if resume state exists at --save-path')
    parser.add_argument('--only-encoder', action='store_true', default=False, help='Only attempt to load encoder part of --initial-checkpoint')

    # Freezing
    parser.add_argument('--freeze-encoder', action='store_true', default=False)
    
    # Mixed precision training
    parser.add_argument('--use-amp', action='store_true', default=False, help='Use Automatic Mixed Precision (AMP) for training')
    
    # Data preparation only
    parser.add_argument('--prepare-only', action='store_true', default=False, help='Only prepare data (write data_train.csv, data_val.csv, and key.csv) then exit before model/dataloader/training initialization')

    # Description augmentation
    parser.add_argument('--include-descriptions', action='store_true', default=False, help='Include code descriptions in the training input to help contextualize predictions')
    parser.add_argument('--description-prob', type=float, default=0.5, help='Probability of including description in input when --include-descriptions is enabled (default: 0.5)')
    parser.add_argument('--description-template', type=str, default='{occ} [DESC: {desc}]', help='Template for formatting input with description. Use {occ} for occupational text and {desc} for code description')
    parser.add_argument('--descriptions-file', type=str, default=None, help='Path to CSV file containing code-to-description mappings')
    parser.add_argument('--descriptions-code-col', type=str, default=None, help='Column name in --descriptions-file containing the codes')
    parser.add_argument('--descriptions-text-col', type=str, default=None, help='Column name in --descriptions-file containing the descriptions')
    parser.add_argument('--descriptions-lang-col', type=str, default=None, help='Column name in --descriptions-file containing language codes (for multilingual descriptions)')

    # All codes file for complete key generation
    parser.add_argument('--all-codes-file', type=str, default=None, help='Path to CSV file containing all unique codes for the target system. These codes will be included in the key even if they do not appear in the training data.')
    parser.add_argument('--all-codes-col', type=str, default=None, help='Column name in --all-codes-file containing the codes. Required explicitly under --input-profile pst2_v2.')

    # Debugging: PST2 sample diagnostics
    parser.add_argument('--debug-pst2-samples', type=int, default=0, help='Number of deterministic PST2 rows to print diagnostics for (requires pst2_1 and pst2_2 in target cols).')
    parser.add_argument('--debug-pst2-seed', type=int, default=42, help='Random seed (int) for selecting PST2 debug rows.')
    parser.add_argument('--constrain-pad-within-block', action=argparse.BooleanOptionalAction, default=True, help='Mask PAD token during decoding inside emitted code blocks (default: on).')
    parser.add_argument('--disallow-pad-inside-block', action='store_true', default=False, help='Deprecated alias for --constrain-pad-within-block.')
    parser.add_argument('--disallow-zero-at-block-start', action='store_true', default=False, help='Disallow predicting token "0" at the start of each block during greedy decoding.')
    parser.add_argument('--constrain-to-valid-pst2', action=argparse.BooleanOptionalAction, default=True, help='Constrain greedy decoding so each emitted block is a valid code from the key/all-codes scheme (default: on).')
    parser.add_argument('--valid-pst2-decode-mode', type=str, choices=['trie', 'score_all'], default='trie', help='Decode constraint mode for valid PST2 blocks.')
    parser.add_argument('--min-double-steps', type=int, default=5000, help='Number of initial steps to enforce a minimum doubles quota per batch (legacy post-batch path).')
    parser.add_argument('--min-double-ratio', type=float, default=0.9, help='Minimum doubles ratio per batch (legacy alias; pst2_v2 enforces --min-multi-target-quota >= 0.90 pre-tokenization).')
    parser.add_argument('--debug-double-audit', action='store_true', default=False, help='Enable debug auditing of double (block2) prevalence during training.')
    parser.add_argument('--debug-double-audit-every', type=int, default=200, help='Optimizer step interval for debug double audits.')
    parser.add_argument('--debug-double-audit-samples', type=int, default=5, help='Number of mismatch samples to print during debug double audits.')
    parser.add_argument('--debug-double-assert-min-ratio', type=float, default=None, help='If set, raise RuntimeError when observed double ratio < this value during steps < min-double-steps.')
    parser.add_argument('--gate-stabilize-metric', type=str, default='gating_f1', help='Metric name to monitor for gating stabilization.')
    parser.add_argument('--gate-stabilize-window', type=int, default=5, help='Number of eval points to check for gating stabilization.')
    parser.add_argument('--gate-stabilize-delta', type=float, default=0.02, help='Maximum allowed metric range within stabilization window.')
    parser.add_argument('--gate-stabilize-min', type=float, default=0.90, help='Minimum metric value required within stabilization window.')
    parser.add_argument('--late-grad-accum', type=int, default=1, help='Deprecated metric-triggered gradient accumulation steps after gating stabilization.')
    parser.add_argument('--late-lr-mult', type=float, default=1.0, help='Multiplier applied to LR when switching to late phase.')
    parser.add_argument('--late-warmup-steps', type=int, default=0, help='Warmup steps after switching to late phase.')
    parser.add_argument('--late-switch-once', action=argparse.BooleanOptionalAction, default=True, help='Only switch to late phase once when stabilization is detected.')
    parser.add_argument('--late-phase-start-step', type=int, default=None, help='Optimizer step where the first late phase starts.')
    parser.add_argument('--late-phase-steps', type=int, nargs='+', default=None, help='Optimizer-step transition points for late phases.')
    parser.add_argument('--late-phase-grad-accum-steps', type=int, nargs='+', default=None, help='Gradient accumulation steps for each late phase.')
    parser.add_argument('--late-phase-batch-sizes', type=int, nargs='+', default=None, help='Deprecated: effective batch sizes for late phases. Converted to --late-phase-grad-accum-steps.')
    parser.add_argument('--late-phase-batch-steps', type=int, nargs='+', default=None, help='Deprecated alias for --late-phase-steps.')
    parser.add_argument('--late-phase-lr-mults', type=float, nargs='+', default=None, help='LR multiplier for each late phase (default: 1.0).')
    parser.add_argument('--print-training-schedule-only', action='store_true', default=False, help='Resolve and print training schedule, then exit before model/training initialization.')

    args = parser.parse_args(argv)

    batch_size_supplied = _cli_arg_supplied('--batch-size', argv)
    per_gpu_batch_size_supplied = _cli_arg_supplied('--per-gpu-batch-size', argv)
    if batch_size_supplied and per_gpu_batch_size_supplied:
        print(
            'Warning: both --batch-size and --per-gpu-batch-size were supplied. '
            'Using --per-gpu-batch-size; --batch-size is a deprecated alias.'
        )
    if args.per_gpu_batch_size is None:
        args.per_gpu_batch_size = args.batch_size if args.batch_size is not None else 128
        if batch_size_supplied:
            print('Warning: --batch-size is deprecated; use --per-gpu-batch-size for per-device dataloader batch size.')
    args.batch_size = args.per_gpu_batch_size

    if args.per_gpu_batch_size <= 0:
        raise ValueError('--per-gpu-batch-size must be a positive integer')
    if args.grad_accum_steps <= 0:
        raise ValueError('--grad-accum-steps must be a positive integer')
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError('--max-steps must be a positive integer')

    if not 0 <= args.decoder_dropout < 1:
        raise ValueError('--decoder-dropout must be in [0, 1)')
    if args.late_phase_batch_steps is not None:
        print('Warning: --late-phase-batch-steps is deprecated; use --late-phase-steps.')
        if args.late_phase_steps is not None:
            raise ValueError('Specify only one of --late-phase-steps and deprecated --late-phase-batch-steps')
        args.late_phase_steps = args.late_phase_batch_steps

    if args.language != 'unk' and args.language_col is not None:
        raise ValueError('Only specify one of --language and --language-col')

    if args.log_wandb and not has_wandb:
        raise ImportError('Specified --log-wandb, but wandb is not installed')

    if args.include_descriptions:
        if args.descriptions_file is not None:
            if args.descriptions_code_col is None or args.descriptions_text_col is None:
                raise ValueError(
                    'When using --descriptions-file, must specify both '
                    '--descriptions-code-col and --descriptions-text-col'
                )
        else:
            print('Warning: --include-descriptions enabled but no --descriptions-file provided. '
                  'No descriptions will be included in training.')

    if args.disallow_pad_inside_block:
        args.constrain_pad_within_block = True

    # Profile-specific contract checks (A0/A2/D1/D2/E + Binding Req 1, Req 2, Req 3)
    is_pst2_v2 = args.input_profile == PST2_V2_PROFILE

    # Req 3: Hard maximum of 5 predicted occupation codes across ALL modes.
    if args.target_cols is not None:
        validate_slot_capacity(
            len(args.target_cols),
            profile=PST2_V2_PROFILE if is_pst2_v2 else None,
        )

    if is_pst2_v2:
        if args.target_cols is None:
            args.target_cols = [f'pst2_{i}' for i in range(1, HARD_MAX_PREDICTED_CODES + 1)]
        if args.all_codes_file is not None and not args.all_codes_col:
            raise ValueError(
                '--all-codes-col must be specified explicitly under --input-profile pst2_v2 '
                '(never infer column 0).'
            )
        if args.drop_bad_labels:
            raise ValueError(
                '--drop-bad-labels is disabled under --input-profile pst2_v2; '
                'invalid rows are recorded in the explicit quarantine ledger instead of silently dropped.'
            )
        if args.augmentation_mode == 'legacy':
            raise ValueError(
                '--augmentation-mode legacy is disallowed under --input-profile pst2_v2; '
                'use clean_baseline, controlled_pilot, or none.'
            )
        if args.sampler_mode is None:
            args.sampler_mode = 'joint_stratified'
        if args.sampler_phase is None:
            args.sampler_phase = PHASE_MULTI_TARGET_QUOTA
        if args.enforce_min_multi_target_quota is None:
            args.enforce_min_multi_target_quota = True
        if not args.enforce_min_multi_target_quota:
            raise MultiTargetQuotaError(
                'Disabling --enforce-min-multi-target-quota is prohibited under --input-profile pst2_v2 '
                f'(binding Req 3 requires >= {MIN_MULTI_TARGET_DRAW_QUOTA:.2f} multi-occupation training quota).',
                audit={'reason': 'cli_quota_enforcement_disabled'},
            )
        if args.sampler_mode != 'joint_stratified':
            raise MultiTargetQuotaError(
                f'--sampler-mode {args.sampler_mode!r} cannot enforce the binding >= '
                f'{MIN_MULTI_TARGET_DRAW_QUOTA:.2f} multi-occupation training quota under pst2_v2; '
                "use '--sampler-mode joint_stratified'.",
                audit={'reason': 'cli_non_quota_sampler_mode', 'sampler_mode': args.sampler_mode},
            )
        if args.min_multi_target_quota is None:
            min_double_supplied = _cli_arg_supplied('--min-double-ratio', argv)
            args.min_multi_target_quota = (
                float(args.min_double_ratio)
                if min_double_supplied
                else MIN_MULTI_TARGET_DRAW_QUOTA
            )
        if args.allow_lower_quota_comparison and args.quota_schedule_mode != 'fixed':
            raise MultiTargetQuotaError(
                '--allow-lower-quota-comparison is only valid with --quota-schedule-mode fixed.',
                audit={'reason': 'lower_quota_comparison_requires_fixed_schedule'},
            )
        if (args.allow_lower_quota_comparison and
                args.min_multi_target_quota >= MIN_MULTI_TARGET_DRAW_QUOTA - 1e-12):
            raise MultiTargetQuotaError(
                '--allow-lower-quota-comparison is only for an explicitly lower fixed quota.',
                audit={'reason': 'lower_quota_comparison_not_lower'},
            )
        if (args.enforce_min_multi_target_quota and
                args.min_multi_target_quota < MIN_MULTI_TARGET_DRAW_QUOTA - 1e-12 and
                not args.allow_lower_quota_comparison):
            raise MultiTargetQuotaError(
                f'--min-multi-target-quota ({args.min_multi_target_quota:.4f}) is below the '
                f'default PST2 v2 floor ({MIN_MULTI_TARGET_DRAW_QUOTA:.2f}); pass '
                '--allow-lower-quota-comparison only for a matched fixed-quota experiment.',
                audit={
                    'reason': 'cli_quota_below_minimum',
                    'requested_quota': float(args.min_multi_target_quota),
                    'required_minimum': MIN_MULTI_TARGET_DRAW_QUOTA,
                },
            )
        if args.max_negative_share > (1.0 - float(args.min_multi_target_quota)) + 1e-12:
            raise MultiTargetQuotaError(
                f'--max-negative-share ({args.max_negative_share:.4f}) conflicts with '
                f'--min-multi-target-quota ({args.min_multi_target_quota:.4f}): '
                'negatives have 0 occupational codes and would force realized multi-occ share below quota.',
                audit={
                    'reason': 'cli_conflicting_negative_share',
                    'max_negative_share': float(args.max_negative_share),
                    'requested_quota': float(args.min_multi_target_quota),
                },
            )
        args.min_double_ratio = float(args.min_multi_target_quota)
        resolved_resume_for_baseline = resolve_resume_mode(
            args.resume_mode, only_encoder=args.only_encoder
        )
        has_full_init_checkpoint = (
            args.initial_checkpoint is not None
            and not args.only_encoder
            and resolved_resume_for_baseline not in {'fresh', 'init_encoder'}
        )
        if args.measure_baseline_before_train is None:
            args.measure_baseline_before_train = (
                args.baseline_metrics_json is None and has_full_init_checkpoint
            )
        if args.require_measured_baseline is None:
            args.require_measured_baseline = (
                args.baseline_metrics_json is not None or has_full_init_checkpoint
            )
        if args.loss_objective is None:
            args.loss_objective = 'canonical_pst2'
        if args.eval_free_decoding is None:
            args.eval_free_decoding = True
        if args.augmentation_mode is None:
            args.augmentation_mode = 'clean_baseline'
        if args.block_size == 5 and not _cli_arg_supplied('--block-size', argv):
            args.block_size = CANONICAL_PST2_CODE_WIDTH
        if args.block_size != CANONICAL_PST2_CODE_WIDTH:
            raise ValueError(
                f'--input-profile pst2_v2 requires --block-size {CANONICAL_PST2_CODE_WIDTH} '
                f'(9 hierarchy components), got {args.block_size}.'
            )
        if args.allowed_data_root is None:
            args.allowed_data_root = str(DEFAULT_TRAINING_DATA_REPO)
    else:
        if args.sampler_mode is None:
            args.sampler_mode = 'balanced_language' if args.balanced_language_sampling else 'default'
        if args.sampler_phase is None:
            args.sampler_phase = PHASE_NATURAL
        if args.enforce_min_multi_target_quota is None:
            args.enforce_min_multi_target_quota = False
        if args.min_multi_target_quota is None:
            args.min_multi_target_quota = 0.0
        if args.loss_objective is None:
            args.loss_objective = 'legacy_order_invariant'
        if args.eval_free_decoding is None:
            args.eval_free_decoding = False
        if args.measure_baseline_before_train is None:
            args.measure_baseline_before_train = False
        if args.require_measured_baseline is None:
            args.require_measured_baseline = False

    coverage_round = getattr(args, "coverage_round", False)
    if getattr(args, "localized_scheme", None) and not args.scheme_names:
        raise ValueError("--localized-scheme requires --scheme-names")
    if getattr(args, "rare_title_pool", None) and not (
        args.localized_scheme and args.frequency_weighting and coverage_round
        and args.sampler_mode == "joint_stratified" and args.input_profile == "pst2_v2"
    ):
        raise ValueError("Experiment C requires the weighted PST2 v2 localized joint sampler")
    if getattr(args,"scheme_names",False) and (not coverage_round or args.sampler_max_repeats_per_family is not None):
        raise ValueError("Scheme titles require the coverage round without a separate family cap")
    if coverage_round and (args.quota_schedule_mode != "gate_staged" or args.quota_late_grad_accum
                           or args.quota_control):
        raise ValueError("Coverage round requires gate_staged with independent accumulation")
    if getattr(args, "frequency_weighting", False) and not coverage_round:
        raise ValueError("Frequency weighting requires --coverage-round")
    if getattr(args, "quota_initial_min_f1", None) is not None and (
            args.quota_schedule_mode != "gate_staged" or not 0 < args.quota_initial_min_f1 <= 1):
        raise ValueError("Initial detection F1 requires gate_staged and a value in (0, 1]")
    if args.quota_schedule_mode == "gate_staged":
        if (not is_pst2_v2 or not args.eval_free_decoding or
                args.sampler_phase != PHASE_MULTI_TARGET_QUOTA or args.min_multi_target_quota != .90):
            raise ValueError("gate_staged requires pst2_v2, free decoding and the initial 0.90 quota")
        if (args.eval_interval <= 0 or not args.full_val_interval or args.full_val_interval <= 0
                or args.full_val_interval % args.eval_interval or 12000 % args.full_val_interval
                or args.full_val_interval > 4000):
            raise ValueError("Full validation must be a multiple of eval interval and divide 12000 with >=3 passes")
        if (args.sampler_final_natural_start_step is not None or
                (not coverage_round and (args.late_phase_steps is not None or args.late_phase_grad_accum_steps is not None))
                or args.late_phase_start_step is not None
                or args.late_phase_batch_sizes is not None or args.late_phase_lr_mults is not None
                or args.late_grad_accum != 1 or args.late_lr_mult != 1 or args.late_warmup_steps):
            raise ValueError("gate_staged owns phase changes. Remove legacy phase controls.")
        if args.quota_late_grad_accum is not None and args.quota_late_grad_accum <= args.grad_accum_steps:
            raise ValueError("--quota-late-grad-accum must exceed initial accumulation")
        if args.quota_control and args.quota_late_grad_accum:
            raise ValueError("Use the original accumulation for a matched control")
    elif args.quota_late_grad_accum is not None or args.quota_control:
        raise ValueError("Quota experiments require gate_staged")
    if args.quota_resume_stage is not None and not args.quota_resume_paused:
        raise ValueError("--quota-resume-stage requires --quota-resume-paused")

    if not (0.0 < args.sampler_max_multi_code_share <= 1.0):
        raise ValueError(
            f'--sampler-max-multi-code-share ({args.sampler_max_multi_code_share}) '
            'must lie in (0, 1].'
        )
    if args.min_multi_target_quota > args.sampler_max_multi_code_share + 1e-12:
        raise ValueError(
            f'--min-multi-target-quota ({args.min_multi_target_quota}) cannot exceed '
            f'--sampler-max-multi-code-share ({args.sampler_max_multi_code_share}).'
        )

    return args


def _is_present_pst2(value: str | None) -> bool:
    normalized = clean_target_value(value)
    return normalized not in {None, '?'}


def print_pst2_sample_diagnostics(
        data_path: str,
        formatter: BlockyFormatter,
        sample_size: int,
        seed: int,
) -> None:
    if sample_size <= 0:
        return

    if 'pst2_1' not in formatter.target_cols or 'pst2_2' not in formatter.target_cols:
        print('PST2 debug sample requested, but target_cols do not include pst2_1 and pst2_2. Skipping.')
        return

    data = pd.read_csv(data_path, dtype=str, keep_default_na=False)
    for col in ['occ1', 'pst2_1', 'pst2_2']:
        if col not in data.columns:
            print(f'PST2 debug sample requested, but {col} is missing from {data_path}. Skipping.')
            return

    has_both = data['pst2_1'].apply(_is_present_pst2) & data['pst2_2'].apply(_is_present_pst2)
    data = data[has_both]
    if data.empty:
        print('PST2 debug sample requested, but no rows with both pst2_1 and pst2_2 present were found.')
        return

    sample_size = min(sample_size, len(data))
    sample = data.sample(n=sample_size, random_state=seed)

    print(f'PST2 debug sample diagnostics (n={sample_size}, seed={seed}):')
    for idx, row in sample.iterrows():
        serialized = formatter.sanitize(row)
        labels = formatter.transform_label(row)
        labels_int = labels.astype(int).tolist()
        token_len = len(labels_int)
        last_tokens = labels_int[-20:]
        non_pad_tokens = int((labels != PAD_IDX).sum())
        block_boundaries = [
            1 + (block_idx + 1) * formatter.block_size
            for block_idx in range(formatter.max_num_codes - 1)
        ]
        eos_early = False
        for block_idx in range(formatter.max_num_codes):
            start = 1 + block_idx * formatter.block_size
            end = start + formatter.block_size
            block = labels_int[start:end]
            if EOS_IDX in block[:-1]:
                eos_early = True
                break
        overflow = False
        if serialized is not None:
            if formatter.sep_value:
                overflow = len(serialized.split(formatter.sep_value)) > formatter.max_num_codes
            else:
                overflow = formatter.max_num_codes < 1
        truncation = overflow or eos_early

        print(f'  row_index={idx}')
        print(f'    raw occ1={row["occ1"]!r}')
        print(f'    raw pst2_1={row["pst2_1"]!r}')
        print(f'    raw pst2_2={row["pst2_2"]!r}')
        print(f'    serialized target={serialized!r}')
        print(f'    target token length={token_len} last_20_tokens={last_tokens}')
        print(f'    non_padding_tokens={non_pad_tokens}')
        print(f'    separator_block_boundaries={block_boundaries}')
        print(f'    truncation={truncation} (overflow or EOS before block end)')


def check_if_data_prepared(save_path: str) -> dict[str, int] | None:
    mapping, _ = check_prepared_data_cache(save_path)
    return mapping


def prepare_target_cols(
        data: Any,
        formatter: BlockyFormatter,
        drop_bad_rows: bool = False,
        allow_codes_shorter_than_block_size: bool = False,
) -> Any:
    for target_col in formatter.target_cols:
        data[target_col] = data[target_col].map(clean_target_value)

    # First column should not contain missing values -> use '?' token instead.
    assert '?' in formatter.map_char_idx
    data[formatter.target_cols[0]] = data[formatter.target_cols[0]].fillna('?')

    passes_formatter: list[bool] = []
    len_less_than_block_size: list[int] = []

    for i in range(len(data)):
        try:
            formatted = formatter.transform_label(data.iloc[i])
            passes_formatter.append(True)

            if EOS_IDX in formatted[:-1]:
                if data.iloc[i][formatter.target_cols[0]] == '?' and not EOS_IDX in formatted[(formatter.block_size + 1):-1]:
                    pass
                else:
                    len_less_than_block_size.append(i)
        except: # pylint: disable=W0702
            passes_formatter.append(False)

        if (i + 1) % 10_000 == 0:
            print(f'Scanned {i + 1:,} of {len(data):,} observations.')

    bad_cases = len(passes_formatter) - sum(passes_formatter)

    if bad_cases > 0:
        if drop_bad_rows:
            print(f'Dropping {bad_cases} cases of labels not fit for formatter.')
            data = data[passes_formatter]
        else:
            raise ValueError(f'{bad_cases} bad cases of labels (of {len(data)}). If you to omit these rows, specify --drop-bad-labels')

    if len(len_less_than_block_size) > 0:
        if allow_codes_shorter_than_block_size:
            print(f'{len(len_less_than_block_size):,} cases of labels shorter than block size. Assuming such codes are allowed since --allow-codes-shorter-than-block-size was specified.')
        else:
            raise ValueError(f'{len(len_less_than_block_size):,} cases of labels shorter than block size, which may indicate that leading zeroes have been dropped by accident. If these cases are exptected, specify --allow-codes-shorter-than-block-size \nExample rows: {data.iloc[len_less_than_block_size].head(10)}')

    return data


def prepare_data(
        dataset: str,
        input_col: str,
        formatter: BlockyFormatter,
        save_path: str,
        share_val: float,
        language: str = 'unk',
        language_col: str | None = None,
        drop_bad_rows: bool = False,
        allow_codes_shorter_than_block_size: bool = False,
        all_codes_file: str | None = None,
        all_codes_col: str | None = None,
        *,
        input_profile: str | None = None,
        pst2_lookup: PST2Lookup | str | None = None,
        expected_lookup_sha256: str | None = None,
        rebuild_cache: bool = False,
        split_seed: int = 42,
        split_col: str | None = 'split',
        source_version: str = '',
        strict_csv_contract: bool = False,
        return_artifacts: bool = False,
        allowed_data_root: str | None = None,
        allowlist_manifest: str | None = None,
        require_explicit_splits: bool | None = None,
) -> dict[str, int] | tuple[dict[str, int], Any]:
    # Req 1: Always reject obsolete OCCPAST occupational paths across all training modes.
    if dataset is not None:
        validate_no_occpast_occupational_path(dataset, role='dataset')
        if allowed_data_root is not None:
            validate_repo_data_path(
                dataset,
                allowed_data_root=allowed_data_root,
                role='dataset',
                allowlist_manifest=allowlist_manifest,
            )
    if all_codes_file is not None:
        validate_no_occpast_occupational_path(all_codes_file, role='scheme_csv')
        if allowed_data_root is not None:
            validate_repo_data_path(
                all_codes_file,
                allowed_data_root=allowed_data_root,
                role='scheme_csv',
                allowlist_manifest=allowlist_manifest,
            )
    if isinstance(pst2_lookup, (str, os.PathLike)):
        validate_no_occpast_occupational_path(pst2_lookup, role='pst2_lookup')
        if allowed_data_root is not None:
            validate_repo_data_path(
                pst2_lookup,
                allowed_data_root=allowed_data_root,
                role='pst2_lookup',
                allowlist_manifest=allowlist_manifest,
            )
    if isinstance(allowlist_manifest, (str, os.PathLike)):
        validate_no_occpast_occupational_path(allowlist_manifest, role='allowlist_manifest')
        if allowed_data_root is not None:
            validate_repo_data_path(
                allowlist_manifest,
                allowed_data_root=allowed_data_root,
                role='allowlist_manifest',
            )

    # Consolidated A2/A3 preparation with CacheManifest fingerprint validation under pst2_v2
    if input_profile == PST2_V2_PROFILE or pst2_lookup is not None:
        if all_codes_file is not None and not all_codes_col:
            raise ValueError(
                'Explicit --all-codes-col is required under pst2_v2 (never infer column 0).'
            )
        artifacts = prepare_and_write_finetuning_data(
            dataset=dataset,
            save_path=save_path,
            profile=input_profile or PST2_V2_PROFILE,
            input_col=input_col,
            target_cols=list(formatter.target_cols),
            share_val=share_val,
            split_seed=split_seed,
            split_col=split_col,
            language=language,
            language_col=language_col,
            lookup=pst2_lookup,
            expected_lookup_sha256=expected_lookup_sha256,
            scheme_csv_path=all_codes_file,
            scheme_code_col=all_codes_col,
            slot_capacity=getattr(formatter, 'slot_capacity', formatter.max_num_codes),
            component_width=formatter.block_size,
            formatter=formatter,
            strict_csv_contract=strict_csv_contract,
            drop_bad_rows=False,
            allow_codes_shorter_than_block_size=allow_codes_shorter_than_block_size,
            source_version=source_version,
            rebuild_cache=rebuild_cache,
            allowed_data_root=allowed_data_root,
            allowlist_manifest=allowlist_manifest,
            require_explicit_splits=require_explicit_splits,
        )
        if artifacts.reused_cache:
            print(
                f'Verified manifest-matched cache at {save_path} '
                f'(fingerprint={artifacts.cache_manifest.fingerprint[:12]}...).'
            )
        else:
            print(
                f'Prepared canonical PST2 v2 dataset at {save_path} '
                f'(fingerprint={artifacts.cache_manifest.fingerprint[:12]}..., '
                f'classes={len(artifacts.label_map):,}).'
            )
        return (artifacts.label_map, artifacts) if return_artifacts else artifacts.label_map

    # Legacy compatibility path
    if not os.path.isdir(save_path):
        print(f'Creating fine-tuning directory {save_path}')
        os.makedirs(save_path, exist_ok=False)
    elif not rebuild_cache:
        mapping = check_if_data_prepared(save_path)

        if mapping is not None:
            print(f'Prepared data exists at {save_path}, using that')
            return (mapping, None) if return_artifacts else mapping

    all_external_codes = None
    if all_codes_file is not None:
        print(f'Loading all codes from external file: {all_codes_file}')
        all_codes_df = pd.read_csv(all_codes_file, dtype=str, keep_default_na=False)
        
        if all_codes_col is not None:
            code_col = all_codes_col
        else:
            code_col = None
            for col in ['pst2_1', 'system_code', 'code']:
                if col in all_codes_df.columns:
                    code_col = col
                    break
            if code_col is None:
                code_col = all_codes_df.columns[0]
        
        all_external_codes = set(
            c for c in all_codes_df[code_col].dropna().unique()
            if str(c).strip() != ''
        )
        print(f'Loaded {len(all_external_codes):,} unique codes from external file (column: {code_col})')

    print(f'Loading data from {dataset}...')
    data: pd.DataFrame = pd.read_csv(dataset, dtype=str, keep_default_na=False)
    print(f'Loaded {len(data):,} observations.')

    if language_col is None:
        data['lang'] = language
    else:
        data['lang'] = data[language_col]

    data = data[[input_col, *formatter.target_cols, 'lang']]
    data = data.rename(columns={input_col: 'occ1'})

    print('Validating and preparing target columns...')
    data = prepare_target_cols(
        data=data,
        formatter=formatter,
        drop_bad_rows=drop_bad_rows,
        allow_codes_shorter_than_block_size=allow_codes_shorter_than_block_size,
    )
    print(f'Target column preparation complete. {len(data):,} observations remaining.')

    print('Building code-to-label mapping...')
    unique_values = pd.unique(data[formatter.target_cols].values.ravel())
    training_codes = set(val for val in unique_values if pd.notna(val) and str(val).strip() != '')
    
    if all_external_codes is not None:
        combined_codes = training_codes.union(all_external_codes)
        codes_only_in_training = training_codes - all_external_codes
        codes_only_in_external = all_external_codes - training_codes
        
        print(f'  Codes in training data: {len(training_codes):,}')
        print(f'  Codes in external file: {len(all_external_codes):,}')
        print(f'  Codes only in training (not in external): {len(codes_only_in_training):,}')
        print(f'  Codes only in external (not in training): {len(codes_only_in_external):,}')
        print(f'  Combined unique codes: {len(combined_codes):,}')
        all_codes = sorted(combined_codes)
    else:
        print(f'  Codes in training data: {len(training_codes):,}')
        print('  Note: No external all-codes file provided. Key will only contain training data codes.')
        all_codes = sorted(training_codes)

    mapping: dict[str, int] = {
        code: i for i, code in enumerate(all_codes)
        }
    mapping_df = pd.DataFrame(mapping.items(), columns=['system_code', 'code'])
    print(f'Created mapping for {len(mapping):,} unique codes.')

    print(f'Splitting data into train and validation sets (validation share: {share_val:.1%})...')
    data_val = data.sample(int(len(data) * share_val), random_state=split_seed)
    data_train = data.drop(data_val.index)
    print(f'Split complete: {len(data_train):,} training observations, {len(data_val):,} validation observations.')

    print('Shuffling training data...')
    data_train = data_train.sample(frac=1, random_state=split_seed).reset_index(drop=True)

    print(f'Saving prepared data to {save_path}...')
    data_train.to_csv(os.path.join(save_path, 'data_train.csv'), index=False)
    data_val.to_csv(os.path.join(save_path, 'data_val.csv'), index=False)
    mapping_df.to_csv(os.path.join(save_path, 'key.csv'), index=False)
    print('Data files saved successfully (data_train.csv, data_val.csv, key.csv).')

    return (mapping, None) if return_artifacts else mapping


def setup_datasets(
        target_cols: list[str],
        save_path: str,
        formatter: BlockyFormatter,
        tokenizer: CanineTokenizer,
        num_classes_flat: int,
        map_code_label: dict[str, int],
        distributed: bool = False,
        include_descriptions: bool = False,
        description_prob: float = 0.5,
        description_template: str = '{occ} [DESC: {desc}]',
        descriptions_file: str = None,
        descriptions_code_col: str = None,
        descriptions_text_col: str = None,
        descriptions_lang_col: str = None,
        *,
        scheme_names: bool = False,
        input_profile: str | None = None,
        enable_word_insertion: bool = False,
        controlled_augmenter: ControlledAugmenter | None = None,
        lookup: PST2Lookup | None = None,
        expected_lookup_sha256: str | None = None,
        negative_records: list[Any] | None = None,
        keep_debug_metadata: bool = False,
        allowed_data_root: str | None = None,
        allowlist_manifest: str | None = None,
) -> tuple[Any, Any]:
    if descriptions_file is not None:
        validate_no_occpast_occupational_path(descriptions_file, role='descriptions_file')
        if allowed_data_root is not None:
            validate_repo_data_path(
                descriptions_file,
                allowed_data_root=allowed_data_root,
                role='descriptions_file',
                allowlist_manifest=allowlist_manifest,
            )
    if input_profile == PST2_V2_PROFILE:
        train_store = TypedOccupationStore.from_csv(
            os.path.join(save_path, 'data_train_names.csv' if scheme_names else 'data_train.csv'),
            formatter=formatter,
            map_code_label=map_code_label,
            target_cols=target_cols,
            profile=PST2_V2_PROFILE,
            lookup=lookup,
            expected_lookup_sha256=expected_lookup_sha256,
            keep_debug_metadata=keep_debug_metadata,
            negative_records=negative_records,
        )
        val_store = TypedOccupationStore.from_csv(
            os.path.join(save_path, 'data_val_non_scheme.csv' if scheme_names else 'data_val.csv'),
            formatter=formatter,
            map_code_label=map_code_label,
            target_cols=target_cols,
            profile=PST2_V2_PROFILE,
            lookup=lookup,
            expected_lookup_sha256=expected_lookup_sha256,
            keep_debug_metadata=keep_debug_metadata,
        )
        if controlled_augmenter is not None:
            controlled_augmenter.register_combination_pool(train_store.to_augmentation_records())
        dataset_train = PreparedOccupationDataset(
            store=train_store,
            formatter=formatter,
            input_profile=PST2_V2_PROFILE,
            max_input_len=128,
            training=True,
            controlled_augmenter=controlled_augmenter,
            legacy_attacker=None,
            include_debug_metadata=keep_debug_metadata,
            tokenizer=tokenizer,
        )
        dataset_val = PreparedOccupationDataset(
            store=val_store,
            formatter=formatter,
            input_profile=PST2_V2_PROFILE,
            max_input_len=128,
            training=False,
            controlled_augmenter=None,
            legacy_attacker=None,
            include_debug_metadata=keep_debug_metadata,
            tokenizer=tokenizer,
        )
        return dataset_train, dataset_val

    dataset_train = OccDatasetMixerInMemMultipleFiles(
        fnames_data=[os.path.join(save_path, 'data_train.csv')],
        formatter=formatter,
        tokenizer=tokenizer,
        max_input_len=128,
        num_classes_flat=num_classes_flat,
        training=True,
        target_cols=target_cols,
        map_code_label=map_code_label,
        include_descriptions=include_descriptions,
        description_prob=description_prob,
        description_template=description_template,
        descriptions_file=descriptions_file,
        descriptions_code_col=descriptions_code_col,
        descriptions_text_col=descriptions_text_col,
        descriptions_lang_col=descriptions_lang_col,
        input_profile=input_profile,
        enable_word_insertion=enable_word_insertion,
        controlled_augmenter=controlled_augmenter,
    )

    dataset_val = OccDatasetMixerInMemMultipleFiles(
        fnames_data=[os.path.join(save_path, 'data_val.csv')],
        formatter=formatter,
        tokenizer=tokenizer,
        max_input_len=128,
        num_classes_flat=num_classes_flat,
        training=False,
        target_cols=target_cols,
        map_code_label=map_code_label,
        input_profile=input_profile,
        enable_word_insertion=False,
        controlled_augmenter=None,
    )

    return dataset_train, dataset_val


def debug_dataloader_schema(data_loader: Any, *, name: str, max_batches: int = 2) -> None:
    print(f"DEBUG_DATALOADER_SCHEMA start name={name} max_batches={max_batches}")
    for batch_idx, batch in enumerate(data_loader):
        if batch_idx >= max_batches:
            break
        if isinstance(batch, dict):
            for key, value in batch.items():
                if _HAS_TORCH and torch.is_tensor(value):
                    print(
                        "DEBUG_DATALOADER_SCHEMA "
                        f"name={name} batch={batch_idx} key={key} "
                        f"tensor dtype={value.dtype} shape={tuple(value.shape)}"
                    )
                elif isinstance(value, list):
                    elem_type = type(value[0]).__name__ if value else "empty"
                    print(
                        "DEBUG_DATALOADER_SCHEMA "
                        f"name={name} batch={batch_idx} key={key} "
                        f"list len={len(value)} elem_type={elem_type}"
                    )
                else:
                    print(
                        "DEBUG_DATALOADER_SCHEMA "
                        f"name={name} batch={batch_idx} key={key} "
                        f"type={type(value).__name__}"
                    )
        else:
            print(
                "DEBUG_DATALOADER_SCHEMA "
                f"name={name} batch={batch_idx} type={type(batch).__name__}"
            )
    print(f"DEBUG_DATALOADER_SCHEMA done name={name}")


def _resolve_transition_steps(args, num_late_phases: int) -> list[int]:
    steps = list(args.late_phase_steps) if args.late_phase_steps is not None else None
    if args.late_phase_start_step is not None:
        start_step = int(args.late_phase_start_step)
        if steps is None:
            steps = [start_step]
        elif not steps:
            steps = [start_step]
        elif steps[0] != start_step:
            if start_step < steps[0]:
                steps = [start_step] + steps
            else:
                raise ValueError('--late-phase-start-step must be <= the first --late-phase-steps value')
    if steps is None:
        if num_late_phases == 0:
            return []
        raise ValueError('--late-phase-start-step or --late-phase-steps is required when configuring late phases')
    steps = [int(step) for step in steps]
    if len(steps) != num_late_phases:
        raise ValueError(
            '--late-phase-steps/--late-phase-start-step must define one transition step '
            f'per late phase ({len(steps)} steps for {num_late_phases} late phases).'
        )
    if any(step <= 0 for step in steps):
        raise ValueError('Late-phase transition steps must be positive optimizer step integers.')
    if any(next_step <= prev_step for prev_step, next_step in zip(steps, steps[1:])):
        raise ValueError('Late-phase transition steps must be strictly increasing optimizer steps.')
    return steps


def _resolve_late_phase_grad_accum_steps(args, global_micro_batch_size: int) -> list[int]:
    if args.late_phase_grad_accum_steps is not None and args.late_phase_batch_sizes is not None:
        raise ValueError('Specify only one of --late-phase-grad-accum-steps and deprecated --late-phase-batch-sizes')

    if args.late_phase_grad_accum_steps is not None:
        grad_accum_steps = [int(value) for value in args.late_phase_grad_accum_steps]
    elif args.late_phase_batch_sizes is not None:
        print(
            'Warning: --late-phase-batch-sizes is deprecated and is now interpreted as '
            'late-phase effective batch sizes. Use --late-phase-grad-accum-steps instead.'
        )
        grad_accum_steps = []
        for effective_batch_size in args.late_phase_batch_sizes:
            if effective_batch_size % global_micro_batch_size != 0:
                raise ValueError(
                    f'Cannot convert deprecated late effective batch size {effective_batch_size} '
                    f'to grad_accum_steps because it is not divisible by '
                    f'global_micro_batch_size={global_micro_batch_size}. '
                    'Use --late-phase-grad-accum-steps explicitly.'
                )
            grad_accum_steps.append(effective_batch_size // global_micro_batch_size)

        old_steps = args.late_phase_steps
        if grad_accum_steps and grad_accum_steps[0] == args.grad_accum_steps:
            if old_steps is None or len(old_steps) == len(grad_accum_steps) - 1:
                print(
                    'Warning: dropping the first deprecated --late-phase-batch-sizes value '
                    'because it matches the current effective batch.'
                )
                grad_accum_steps = grad_accum_steps[1:]
    else:
        grad_accum_steps = []

    if any(value <= 0 for value in grad_accum_steps):
        raise ValueError('All grad accumulation values must be positive integers.')
    return grad_accum_steps


def build_training_schedule(
        *,
        args: argparse.Namespace,
        world_size: int,
        micro_batches_per_epoch: int,
) -> tuple[list[dict], int]:
    global_micro_batch_size = args.per_gpu_batch_size * world_size
    base_effective_batch_size = global_micro_batch_size * args.grad_accum_steps
    base_optimizer_steps_per_epoch = math.ceil(micro_batches_per_epoch / args.grad_accum_steps)

    if args.max_steps is None:
        total_optimizer_steps = math.ceil((micro_batches_per_epoch * args.num_epochs) / args.grad_accum_steps)
        if args.late_phase_grad_accum_steps is not None or args.late_phase_batch_sizes is not None:
            print(
                'Warning: --max-steps was not supplied, so total optimizer steps are derived '
                'from --num-epochs using the initial --grad-accum-steps. Prefer --max-steps '
                'when late-phase accumulation changes are configured.'
            )
    else:
        total_optimizer_steps = args.max_steps

    late_grad_accum_steps = _resolve_late_phase_grad_accum_steps(args, global_micro_batch_size)
    transition_steps = _resolve_transition_steps(args, len(late_grad_accum_steps))
    lr_mults = [1.0] * len(late_grad_accum_steps)
    if args.late_phase_lr_mults is not None:
        lr_mults = [float(value) for value in args.late_phase_lr_mults]
        if len(lr_mults) != len(late_grad_accum_steps):
            raise ValueError('--late-phase-lr-mults must have one value per late phase.')

    phases = [
        {
            'phase_name': 'base',
            'start_step': 0,
            'end_step': transition_steps[0] if transition_steps else total_optimizer_steps,
            'per_gpu_batch_size': args.per_gpu_batch_size,
            'world_size': world_size,
            'grad_accum_steps': args.grad_accum_steps,
            'global_micro_batch_size': global_micro_batch_size,
            'effective_batch_size': base_effective_batch_size,
            'lr_multiplier': 1.0,
            'optimizer_steps_per_epoch': base_optimizer_steps_per_epoch,
        }
    ]
    for idx, (start_step, grad_accum, lr_mult) in enumerate(zip(transition_steps, late_grad_accum_steps, lr_mults), start=1):
        phases.append(
            {
                'phase_name': f'late_{idx}',
                'start_step': start_step,
                'end_step': transition_steps[idx] if idx < len(transition_steps) else total_optimizer_steps,
                'per_gpu_batch_size': args.per_gpu_batch_size,
                'world_size': world_size,
                'grad_accum_steps': grad_accum,
                'global_micro_batch_size': global_micro_batch_size,
                'effective_batch_size': global_micro_batch_size * grad_accum,
                'lr_multiplier': lr_mult,
                'optimizer_steps_per_epoch': math.ceil(micro_batches_per_epoch / grad_accum),
            }
        )

    effective_batches = [phase['effective_batch_size'] for phase in phases]
    if len(set(effective_batches)) > 1:
        print(f'Effective batch schedule: {effective_batches}')

    return phases, total_optimizer_steps


def print_and_log_training_schedule(
        *,
        schedule: list[dict],
        total_optimizer_steps: int,
        micro_batches_per_epoch: int,
        eval_interval: int | None,
        save_interval: int | None,
        train_dataset_size: int,
        val_dataset_size: int,
        save_path: str,
        log_wandb: bool,
        exposure_budget: dict[str, Any] | None = None,
) -> None:
    os.makedirs(save_path, exist_ok=True)
    if pd is not None:
        schedule_df = pd.DataFrame(schedule)
        schedule_path = os.path.join(save_path, 'training_schedule.csv')
        schedule_df.to_csv(schedule_path, index=False)
        print('\nResolved training schedule (steps are optimizer update steps):')
        print(schedule_df.to_string(index=False))
        print(f'Training schedule written to {schedule_path}')
    else:
        schedule_df = None
        print('\nResolved training schedule (steps are optimizer update steps):')
        for phase in schedule:
            print(f"  {phase}")

    print(f'Training dataset rows: {train_dataset_size:,}')
    print(f'Validation dataset rows: {val_dataset_size:,}')
    print(f'Total optimizer steps: {total_optimizer_steps:,}')
    print(f'Micro-batches per epoch: {micro_batches_per_epoch:,}')
    eval_events = list(range(eval_interval, total_optimizer_steps + 1, eval_interval)) if eval_interval else []
    save_events = list(range(save_interval, total_optimizer_steps + 1, save_interval)) if save_interval else []
    print(f'Eval events: every {eval_interval} optimizer steps; count={len(eval_events)}; first={eval_events[:10]}')
    print(f'Save events: every {save_interval} optimizer steps; count={len(save_events)}; first={save_events[:10]}')

    if exposure_budget is not None:
        budget_path = os.path.join(save_path, 'exposure_budget.json')
        atomic_write_json(exposure_budget, budget_path)
        print(
            f"Exposure budget: total_examples_seen={exposure_budget['total_examples_seen']:,}, "
            f"effective_epochs={exposure_budget['effective_epochs']:.2f}, "
            f"mean_draws_per_family={exposure_budget['mean_draws_per_family']:.2f}, "
            f"mean_draws_per_multi_code_family={exposure_budget['mean_draws_per_multi_code_family']:.2f}"
        )
        for warning in exposure_budget.get('warnings', ()):
            print(f'  WARNING [exposure_budget]: {warning}')
        print(f'Exposure budget written to {budget_path}')

    if log_wandb:
        import wandb  # pylint: disable=C0415

        payload: dict[str, Any] = {
            'total_optimizer_steps': total_optimizer_steps,
            'micro_batches_per_epoch': micro_batches_per_epoch,
            'train_dataset_size': train_dataset_size,
            'val_dataset_size': val_dataset_size,
            'eval_events_first_10': eval_events[:10],
            'save_events_first_10': save_events[:10],
            'training_schedule': schedule,
        }
        if exposure_budget is not None:
            payload['exposure_budget'] = exposure_budget
        wandb.config.update(payload, allow_val_change=True)
        if schedule_df is not None:
            wandb.log({'training_schedule': wandb.Table(dataframe=schedule_df)}, step=0)


def main():
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required to run finetune.py training.")

    # Arguments
    args = parse_args()

    configure_slurm_env()
    
    # Distributed init & device selection
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    
    # Set CUDA device before initializing process group to avoid NCCL warnings
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    
    if distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
        # Barrier with device_id to avoid "devices used ... unknown" warnings
        if torch.cuda.is_available():
            dist.barrier(device_ids=[local_rank])
    
    def is_main_process() -> bool:
        return (not distributed) or dist.get_rank() == 0

    rank = int(dist.get_rank()) if (distributed and dist.is_initialized()) else 0
    
    # perf tweaks
    cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    is_pst2_v2 = args.input_profile == PST2_V2_PROFILE

    # Req 1: Validate all input file paths up front against OCCPAST exclusion & repo containment.
    allowed_root = args.allowed_data_root if (is_pst2_v2 or args.allowed_data_root is not None) else None
    if args.allowlist_manifest is not None:
        validate_no_occpast_occupational_path(args.allowlist_manifest, role='allowlist_manifest')
        if allowed_root is not None:
            validate_repo_data_path(
                args.allowlist_manifest,
                allowed_data_root=allowed_root,
                role='allowlist_manifest',
            )
    for role_name, raw_p in (
        ('dataset', args.dataset),
        ('scheme_csv', args.all_codes_file),
        ('pst2_lookup', args.pst2_lookup),
        ('localized_scheme', args.localized_scheme),
        ('rare_title_pool', args.rare_title_pool),
        ('descriptions_file', args.descriptions_file),
        ('negative_pool_dir', args.negative_pool_dir),
        ('negative_pool_file', args.archived_negatives_csv),
    ):
        if raw_p is not None:
            validate_no_occpast_occupational_path(raw_p, role=role_name)
            if allowed_root is not None:
                validate_repo_data_path(
                    raw_p,
                    allowed_data_root=allowed_root,
                    role=role_name,
                    allowlist_manifest=args.allowlist_manifest,
                )

    resolved_resume_mode = resolve_resume_mode(args.resume_mode, only_encoder=args.only_encoder)
    if is_pst2_v2:
        validate_save_path_no_legacy_clobber(
            args.save_path,
            resume_mode=resolved_resume_mode,
            input_profile=args.input_profile,
        )

    # Load pinned PST2 lookup if specified (A0)
    pst2_lookup: PST2Lookup | None = None
    if args.pst2_lookup is not None:
        pst2_lookup = PST2Lookup.from_json_file(
            args.pst2_lookup,
            profile=args.input_profile or PST2_V2_PROFILE,
            expected_sha256=args.expected_lookup_sha256,
        )

    # Target-side tokenization (Req 3: exact 5 slots under pst2_v2, hard max <= 5 globally)
    if is_pst2_v2:
        slot_cap_req = validate_slot_capacity(
            len(args.target_cols) if args.target_cols else CANONICAL_PST2_SLOT_CAPACITY,
            profile=PST2_V2_PROFILE,
        )
        formatter = construct_pst2_v2_formatter(
            slot_capacity=slot_cap_req,
            block_size=args.block_size,
            target_cols=args.target_cols,
        )
    else:
        if args.target_cols is not None:
            validate_slot_capacity(len(args.target_cols))
        formatter = construct_general_purpose_formatter(
            block_size=args.block_size,
            target_cols=args.target_cols,
            use_within_block_sep=args.use_within_block_sep,
        )

    # Input-side tokenization
    tokenizer = load_tokenizer(
        model_domain='Multilingual_CANINE',
    )

    # Data prep (only on main process to avoid race conditions)
    prep_artifacts = None
    split_fingerprint: str | None = None
    if is_main_process():
        map_code_label, prep_artifacts = prepare_data(
            dataset=args.dataset,
            input_col=args.input_col,
            formatter=formatter,
            save_path=args.save_path,
            share_val=args.share_val,
            language=args.language,
            language_col=args.language_col,
            drop_bad_rows=args.drop_bad_labels,
            allow_codes_shorter_than_block_size=args.allow_codes_shorter_than_block_size,
            all_codes_file=args.all_codes_file,
            all_codes_col=args.all_codes_col,
            input_profile=args.input_profile,
            pst2_lookup=pst2_lookup,
            expected_lookup_sha256=args.expected_lookup_sha256,
            rebuild_cache=args.rebuild_cache,
            split_seed=args.split_seed,
            split_col=args.split_col,
            source_version=args.source_version,
            strict_csv_contract=args.strict_csv_contract,
            return_artifacts=True,
            allowed_data_root=allowed_root,
            allowlist_manifest=args.allowlist_manifest,
        )
        if prep_artifacts is not None and getattr(prep_artifacts, "cache_manifest", None) is not None:
            split_fingerprint = prep_artifacts.cache_manifest.fingerprint
        print("Data preparation stage completed.")
        print_pst2_sample_diagnostics(
            data_path=os.path.join(args.save_path, 'data_train.csv'),
            formatter=formatter,
            sample_size=args.debug_pst2_samples,
            seed=args.debug_pst2_seed,
        )
    
    # Wait for main process to finish data preparation
    if distributed:
        dist.barrier()
        
        if not is_main_process():
            mapping = check_if_data_prepared(args.save_path)
            if mapping is None:
                raise RuntimeError("Data preparation failed on main process")
            map_code_label = mapping
            manifest_json_path = os.path.join(args.save_path, "cache_manifest.json")
            if os.path.isfile(manifest_json_path):
                with open(manifest_json_path, "r", encoding="utf-8") as mf:
                    split_fingerprint = json.load(mf).get("fingerprint")
    
    # Exit early if --prepare-only was specified
    if args.prepare_only:
        if is_main_process():
            print(f"Data preparation complete. Files written to {args.save_path}:")
            print(f"  - data_train.csv")
            print(f"  - data_val.csv")
            print(f"  - key.csv")
            print("Exiting due to --prepare-only flag (skipping model/dataloaders/training)")
        
        if distributed:
            dist.barrier()
            dist.destroy_process_group()
        
        return
    
    num_classes_flat = len(map_code_label)

    if args.log_wandb and is_main_process():
        wandb_init(
            output_dir=args.save_path,
            project=args.wandb_project_name,
            name=os.path.basename(args.save_path),
            resume='auto',
            config=args,
        )

    # Load prepared-cache guard maps (text-only held-out keys + training-only known titles)
    # strictly from save_path cache so neither active D1 pilot nor N3 negatives leak heldouts.
    cache_heldout_keys: frozenset[tuple[str, str]] = frozenset()
    cache_known_titles: dict[tuple[str, str], frozenset[str]] = {}
    if is_pst2_v2:
        cache_heldout_keys, cache_known_titles = load_augmentation_guard_maps_from_cache(
            args.save_path,
            target_cols=args.target_cols,
            input_col="occ1",
            language_col="lang",
        )

    if args.scheme_names:
        from histocc.scheme_names import prepare_name_training
        if is_main_process():
            prepare_name_training(args.save_path,pst2_lookup,cache_known_titles,cache_heldout_keys,
                                  map_code_label, localized=args.localized_scheme,
                                  rare_pool=args.rare_title_pool, dataset=args.dataset)
        if distributed:
            dist.barrier()
        cache_heldout_keys, cache_known_titles = load_augmentation_guard_maps_from_cache(
            args.save_path, target_cols=args.target_cols, train_filename="data_train_names.csv")

    # Optional N3 multilingual negative pool loading (strictly opt-in; excludes non-train splits)
    negative_controller: NegativeExposureController | None = None
    negative_records_for_train: list[Any] | None = None
    if args.negative_pool_dir is not None or args.archived_negatives_csv is not None:
        neg_policy = NegativeExposurePolicy(
            max_total_negative_share=float(args.max_negative_share),
            max_synthetic_share=float(args.max_synthetic_negative_share),
        )
        if args.negative_pool_dir is not None:
            neg_bundle = load_negative_pool(
                args.negative_pool_dir,
                archived_csv_path=args.archived_negatives_csv,
                heldout_grouping_keys=cache_heldout_keys,
                known_positive_titles=frozenset(cache_known_titles.keys()),
                allowed_data_root=allowed_root,
                allowlist_manifest=args.allowlist_manifest,
            )
            negative_controller = NegativeExposureController(neg_bundle, policy=neg_policy)
        else:
            archived_recs, _ = load_archived_adversarial_csv(
                args.archived_negatives_csv,
                heldout_grouping_keys=cache_heldout_keys,
                known_positive_titles=frozenset(cache_known_titles.keys()),
                allowed_data_root=allowed_root,
                allowlist_manifest=args.allowlist_manifest,
            )
            negative_controller = NegativeExposureController(
                archived_synthetics=archived_recs,
                policy=neg_policy,
            )
        negative_records_for_train = (
            list(negative_controller.training_real_negatives())
            + list(negative_controller.training_synthetic_negatives())
            + list(negative_controller.training_hard_positives())
        )

    # Build D1 controlled augmenter (training split only; never stacked with legacy attacker;
    # active controlled_pilot requires heldout_grouping_keys + training-only known_title_targets)
    controlled_augmenter = build_controlled_augmenter_from_args(
        args,
        is_training_split=True,
        slot_capacity=getattr(formatter, "slot_capacity", formatter.max_num_codes),
        max_input_len=128,
        tokenizer=tokenizer,
        heldout_grouping_keys=cache_heldout_keys if is_pst2_v2 else None,
        known_title_targets=cache_known_titles if is_pst2_v2 else None,
        prepared_cache_dir=args.save_path if is_pst2_v2 else None,
        require_guard_maps_for_pilot=True,
    )

    # Load datasets
    dataset_train, dataset_val = setup_datasets(
        scheme_names=args.scheme_names,
        target_cols=args.target_cols,
        save_path=args.save_path,
        formatter=formatter,
        tokenizer=tokenizer,
        num_classes_flat=num_classes_flat,
        map_code_label=map_code_label,
        distributed=distributed,
        include_descriptions=args.include_descriptions,
        description_prob=args.description_prob,
        description_template=args.description_template,
        descriptions_file=args.descriptions_file,
        descriptions_code_col=args.descriptions_code_col,
        descriptions_text_col=args.descriptions_text_col,
        descriptions_lang_col=args.descriptions_lang_col,
        input_profile=args.input_profile,
        enable_word_insertion=args.enable_word_insertion,
        controlled_augmenter=controlled_augmenter,
        lookup=pst2_lookup,
        expected_lookup_sha256=args.expected_lookup_sha256,
        negative_records=negative_records_for_train,
        keep_debug_metadata=args.keep_debug_metadata,
        allowed_data_root=allowed_root,
        allowlist_manifest=args.allowlist_manifest,
    )
    dataset_train.debug_double_audit = args.debug_double_audit
    if is_pst2_v2 and is_main_process():
        if dataset_train.map_code_label != dataset_val.map_code_label:
            raise ValueError("PST2 train and validation label indices differ")
        dataset_train.store.audit_targets(formatter, "train")
        dataset_val.store.audit_targets(formatter, "validation")
    if is_pst2_v2 and distributed:
        torch.distributed.barrier()

    # Build DataLoader kwargs honoring CLI flags and omitting worker-only params when num_workers == 0
    dataloader_kwargs = {
        'num_workers': args.num_workers,
        'pin_memory': args.pin_memory,
    }
    if args.num_workers > 0:
        if args.persistent_workers:
            dataloader_kwargs['persistent_workers'] = True
        if args.prefetch_factor is not None:
            dataloader_kwargs['prefetch_factor'] = args.prefetch_factor

    if is_pst2_v2:
        dataloader_kwargs['collate_fn'] = BatchTokenizingCollator(
            tokenizer=tokenizer,
            num_classes_flat=num_classes_flat,
            max_input_len=128,
            padding='max_length',
            return_tensors='pt',
        )
    elif os.getenv("DEBUG_DATALOADER") == "1":
        dataloader_kwargs['collate_fn'] = debug_collate

    # Configure training & validation samplers (D2 JointStratifiedBatchSampler + Req 2 >=0.90 quota)
    if args.sampler_mode == 'joint_stratified':
        sampler_cfg = JointSamplerConfig(
            rare_titles=bool(args.rare_title_pool),
            scheme_names=args.scheme_names,
            coverage_round=args.coverage_round,
            frequency_weighting=args.frequency_weighting,
            batch_size=args.per_gpu_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            seed=args.sampler_seed,
            drop_last=distributed,
            yield_batches=True,
            auto_advance_epoch=False,  # engine calls set_epoch(epoch) explicitly
            phase=args.sampler_phase,
            final_natural_start_step=args.sampler_final_natural_start_step,
            min_multi_code_share=float(args.min_multi_target_quota),
            enforce_min_multi_target_quota=bool(args.enforce_min_multi_target_quota),
            allow_lower_quota_comparison=bool(args.allow_lower_quota_comparison),
            multi_code_boost=args.sampler_multi_code_boost,
            max_multi_code_share=args.sampler_max_multi_code_share,
            lang_smoothing_alpha=args.sampler_lang_smoothing_alpha,
            max_repeats_per_family=args.sampler_max_repeats_per_family,
            max_translation_share=args.sampler_max_translation_share,
            max_synthetic_share=args.sampler_max_synthetic_share,
            max_negative_share=args.max_negative_share,
            max_synthetic_negative_share=args.max_synthetic_negative_share,
        )
        train_sampler = JointStratifiedBatchSampler(
            dataset_train,
            config=sampler_cfg,
            num_replicas=world_size,
            rank=rank,
            negative_controller=negative_controller,
        )
        data_loader_train = DataLoader(
            dataset_train,
            batch_sampler=train_sampler,
            generator=torch.Generator().manual_seed(args.sampler_seed),
            **dataloader_kwargs,
        )
        data_loader_val = DataLoader(
            dataset_val,
            batch_size=args.per_gpu_batch_size,
            shuffle=False,
            sampler=DistributedSampler(dataset_val, shuffle=False) if distributed else None,
            generator=torch.Generator().manual_seed(args.split_seed),
            **dataloader_kwargs,
        )
    elif distributed:
        if args.sampler_mode == 'balanced_language' or args.balanced_language_sampling:
            train_sampler = DistributedLanguageBalancedSampler(
                dataset_train,
                batch_size=args.per_gpu_batch_size,
                shuffle=True,
                drop_last=True,
            )
        else:
            train_sampler = DistributedSampler(
                dataset_train,
                shuffle=True,
                drop_last=True,
            )
        val_sampler = DistributedSampler(
            dataset_val,
            shuffle=False,
        )
        data_loader_train = DataLoader(
            dataset_train,
            batch_size=args.per_gpu_batch_size,
            shuffle=False,
            sampler=train_sampler,
            **dataloader_kwargs,
        )
        data_loader_val = DataLoader(
            dataset_val,
            batch_size=args.per_gpu_batch_size,
            shuffle=False,
            sampler=val_sampler,
            **dataloader_kwargs,
        )
    else:
        if args.sampler_mode == 'balanced_language' or args.balanced_language_sampling:
            train_sampler = DistributedLanguageBalancedSampler(
                dataset_train,
                batch_size=args.per_gpu_batch_size,
                shuffle=True,
                drop_last=False,
            )
            data_loader_train = DataLoader(
                dataset_train,
                batch_size=args.per_gpu_batch_size,
                shuffle=False,
                sampler=train_sampler,
                **dataloader_kwargs,
            )
        else:
            train_sampler = None
            data_loader_train = DataLoader(
                dataset_train,
                batch_size=args.per_gpu_batch_size,
                shuffle=True,
                **dataloader_kwargs,
            )
        data_loader_val = DataLoader(
            dataset_val,
            batch_size=args.per_gpu_batch_size,
            shuffle=False,
            **dataloader_kwargs,
        )

    if os.getenv("DEBUG_DATALOADER") == "1":
        debug_dataloader_schema(data_loader_train, name="train")
        debug_dataloader_schema(data_loader_val, name="val")

    if is_main_process():
        train_sampler_obj = data_loader_train.sampler
        batch_sampler_obj = data_loader_train.batch_sampler
        sampler_seed = getattr(train_sampler_obj, "seed", None)
        if sampler_seed is None:
            sampler_seed = getattr(args, "sampler_seed", None)
        dataset_len_seen = len(batch_sampler_obj) if batch_sampler_obj is not None else len(dataset_train)
        print(
            "TRAIN_DATALOADER_DEBUG "
            f"sampler_type={type(train_sampler_obj).__name__} "
            f"batch_sampler_type={type(batch_sampler_obj).__name__} "
            f"shuffle_arg=False "
            f"uses_distributed_sampler={isinstance(train_sampler_obj, DistributedSampler)} "
            f"per_gpu_batch_size={args.per_gpu_batch_size} "
            f"drop_last={getattr(batch_sampler_obj, 'drop_last', None)} "
            f"generator_seed={sampler_seed} "
            f"rank_batches_or_len={dataset_len_seen}"
        )

    training_schedule, total_optimizer_steps = build_training_schedule(
        args=args,
        world_size=world_size,
        micro_batches_per_epoch=max(1, len(data_loader_train)),
    )

    # Validate staged restart settings before replacing schedule or audit files.
    from histocc.quota_schedule import Curriculum
    curriculum = None
    resume_checkpoint_state = None
    last_checkpoint_path = os.path.join(args.save_path, 'last.bin')
    saved_controller = None
    if resolved_resume_mode in {"auto", "resume"} and os.path.isfile(last_checkpoint_path):
        resume_checkpoint_state = load_checkpoint_cpu(last_checkpoint_path, weights_only=False)
        saved_controller = (resume_checkpoint_state.get("active_schedule_state") or {}).get("curriculum")
    if args.quota_schedule_mode == "gate_staged":
        fields = ("per_gpu_batch_size", "grad_accum_steps", "learning_rate", "warmup_pct",
                  "eval_interval", "full_val_interval", "eval_frozen_panel_size", "loss_objective",
                  "use_amp", "freeze_encoder", "sampler_seed", "augmentation_mode", "aug_seed",
                  "split_seed", "sampler_lang_smoothing_alpha", "sampler_max_repeats_per_family",
                  "max_negative_share", "sampler_max_synthetic_share", "sampler_max_translation_share",
                  "seq2seq_weight", "stop_loss_weight", "sampler_multi_code_boost",
                  "sampler_max_multi_code_share", "aug_unk_lang_prob", "valid_pst2_decode_mode",
                  "disallow_zero_at_block_start", "constrain_to_valid_pst2", "num_workers")
        settings = {name: getattr(args, name) for name in fields}
        if args.scheme_names:
            settings["scheme_names"] = "lookup_v1_singleton_5pct"
            if args.localized_scheme:
                from histocc.scheme_names import LOCALIZED_SHA
                settings["scheme_names"] = "localized_5pct_" + LOCALIZED_SHA
            if args.rare_title_pool:
                from histocc.scheme_names import EXPERIMENT_C_SHA
                settings["rare_titles"] = "c_max5pct_once_" + EXPERIMENT_C_SHA
        if args.coverage_round:
            settings.update(coverage_round=True, later_min_f1=.855,
                            frequency_weighting=args.frequency_weighting,
                            accumulation_schedule=[(p["start_step"], p["grad_accum_steps"])
                                                   for p in training_schedule])
        if args.quota_initial_min_f1 is not None:
            settings["initial_min_f1"] = args.quota_initial_min_f1
        if args.decoder_dropout:
            settings["decoder_dropout"] = args.decoder_dropout
        settings.update(world_size=world_size, total_steps=total_optimizer_steps,
                        late_accum=args.quota_late_grad_accum, split=split_fingerprint,
                        control=args.quota_control, resume_paused=args.quota_resume_paused,
                        resume_stage=args.quota_resume_stage, initial_quota_cap=args.quota_initial_cap,
                        hold_quota=args.quota_hold_stage)
        if resume_checkpoint_state is not None:
            curriculum = Curriculum.restore(settings, saved_controller)
            step = int(resume_checkpoint_state["step"])
            if curriculum.attempts < step or curriculum.next_eval != (
                step if curriculum.pending_eval is not None else (step // args.eval_interval + 1) * args.eval_interval
            ):
                raise ValueError("Inconsistent staged optimizer or evaluation position")
            if curriculum.pause:
                raise ValueError(f"Paused training requires review before a new run: {curriculum.pause}")
            required = ["optimizer", "scheduler", "sampler_state", "rng_states", "global_micro_step"]
            if args.use_amp:
                required.append("scaler")
            if any(resume_checkpoint_state.get(k) is None for k in required) or any(
                f"rank_{r}" not in resume_checkpoint_state["rng_states"] for r in range(world_size)
            ):
                raise ValueError("Incomplete staged checkpoint")
        else:
            if args.quota_control:
                raise ValueError("--quota-control requires a copy of the first pre_transition.bin as last.bin")
            curriculum = Curriculum(settings, next_eval=args.eval_interval)
    elif saved_controller:
        raise ValueError("Staged checkpoints require --quota-schedule-mode gate_staged")

    # Pre-training Req 3 feasibility check BEFORE model init/training!
    if isinstance(train_sampler, JointStratifiedBatchSampler) and args.enforce_min_multi_target_quota:
        preflight_audit = train_sampler.validate_pre_training_feasibility(
            training_schedule=training_schedule,
            num_workers=args.num_workers,
        )
        if is_main_process():
            atomic_write_json(
                preflight_audit.to_dict(),
                os.path.join(args.save_path, 'sampler_audit_preflight.json'),
            )

        if args.quota_schedule_mode == "gate_staged":
            for stage, quota in enumerate(curriculum.quotas[1:], 1):
                train_sampler.set_quota_stage(stage)
                audit = train_sampler.validate_pre_training_feasibility(
                    training_schedule=training_schedule + [{"grad_accum_steps": args.quota_late_grad_accum
                                                              or args.grad_accum_steps}],
                    num_workers=args.num_workers,
                )
                if is_main_process():
                    print(f"Stage {stage} quota {quota:.0%} feasible, realized {audit.overall_multi_code_share:.2%}")
                    atomic_write_json(audit.to_dict(), os.path.join(args.save_path, f"sampler_stage_{stage}.json"))
            train_sampler.set_quota_stage(0)

    # Pre-launch D2 exposure budget calculation
    exposure_budget_dict: dict[str, Any] | None = None
    if is_main_process():
        store = getattr(dataset_train, "store", None)
        n_rows = max(1, len(dataset_train))
        n_fams = store.num_distinct_families if store is not None else n_rows
        n_multi_fams = store.num_multi_code_families if store is not None else 0
        late_sched_tuples = [
            (int(p['start_step']), int(p['grad_accum_steps']))
            for p in training_schedule[1:]
        ]
        exposure_est = estimate_exposure_budget(
            num_train_rows=n_rows,
            num_distinct_families=max(1, n_fams),
            num_multi_code_families=n_multi_fams,
            per_gpu_batch_size=args.per_gpu_batch_size,
            max_steps=total_optimizer_steps,
            world_size=world_size,
            grad_accum_steps=args.grad_accum_steps,
            late_phase_schedule=late_sched_tuples or None,
            multi_code_share=(
                float(args.min_multi_target_quota)
                if args.enforce_min_multi_target_quota and float(args.min_multi_target_quota) > 0.0
                else None
            ),
            negative_share=float(args.max_negative_share),
        )
        exposure_budget_dict = exposure_est.to_dict()
        if args.quota_schedule_mode == "gate_staged":
            print("Exposure estimate assumes the initial quota throughout, with scheduled accumulation.")
            exposure_budget_dict["scenario"] = "fixed_initial_quota_reference"
            exposure_budget_dict["candidate_quotas"] = list(curriculum.quotas)
            exposure_budget_dict["max_batch_size"] = world_size * args.per_gpu_batch_size * (
                args.quota_late_grad_accum or max(p["grad_accum_steps"] for p in training_schedule))
        print_and_log_training_schedule(
            schedule=training_schedule,
            total_optimizer_steps=total_optimizer_steps,
            micro_batches_per_epoch=len(data_loader_train),
            eval_interval=args.eval_interval,
            save_interval=args.save_interval,
            train_dataset_size=len(dataset_train),
            val_dataset_size=len(dataset_val),
            save_path=args.save_path,
            log_wandb=args.log_wandb,
            exposure_budget=exposure_budget_dict,
        )

    if args.print_training_schedule_only:
        if distributed:
            dist.barrier()
            dist.destroy_process_group()
        return

    # Build ArtifactManifest for A3 reproducibility & resume verification
    artifact_manifest: ArtifactManifest | None = None
    if is_pst2_v2 or args.input_profile is not None:
        artifact_manifest = build_artifact_manifest(
            model_type='mix',
            input_profile=args.input_profile or PST2_V2_PROFILE,
            target_cols=list(formatter.target_cols),
            slot_capacity=getattr(formatter, 'slot_capacity', formatter.max_num_codes),
            component_width=formatter.block_size,
            sep_value=formatter.sep_value,
            within_block_sep=formatter.within_block_sep,
            use_within_block_sep=bool(formatter.within_block_sep is not None),
            token_order=getattr(formatter, 'token_order', None),
            special_ids=getattr(formatter, 'special_ids', None),
            label_map=map_code_label,
            scheme_digest=(
                pst2_lookup.sha256
                if pst2_lookup is not None
                else args.expected_lookup_sha256
            ),
            architecture_profile={
                'use_encoder_padding_mask': bool(args.use_encoder_padding_mask),
                'enable_abstention_head': bool(args.enable_abstention_head),
                'enable_count_head': bool(args.enable_count_head),
            },
            source_metadata={
                'source_version': args.source_version,
                'split_fingerprint': split_fingerprint,
            },
        )

    # Setup model, optimizer, scheduler (all E4/N4/E2 additions strictly opt-in, default False!)
    slot_capacity = int(getattr(formatter, 'slot_capacity', formatter.max_num_codes))
    torch.manual_seed(int(args.model_init_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.model_init_seed))
    model = Seq2SeqMixerOccCANINE(
        model_domain='Multilingual_CANINE',
        num_classes=formatter.num_classes,
        num_classes_flat=num_classes_flat,
        decoder_dropout=args.decoder_dropout,
        use_encoder_padding_mask=args.use_encoder_padding_mask,
        enable_abstention_head=args.enable_abstention_head,
        enable_count_head=args.enable_count_head,
        count_num_classes=(slot_capacity + 1) if args.enable_count_head else None,
    ).to(device)
    
    # Wrap model with DDP if distributed
    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    # Both quota branches must start from the same random head weights while retaining
    # independent, reproducible dropout streams on each DDP rank.
    rank_seed = int(args.model_init_seed) + int(os.environ.get('RANK', '0')) + 1
    torch.manual_seed(rank_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rank_seed)

    if args.freeze_encoder:
        model_to_freeze = model.module if distributed else model
        for param in model_to_freeze.encoder.parameters():
            param.requires_grad = False

        optimizer = AdamW([param for name, param in model.named_parameters() if not name.startswith("encoder.") and not name.startswith("module.encoder.")], lr=args.learning_rate)
    else:
        optimizer = AdamW(model.parameters(), lr=args.learning_rate)

    total_steps = total_optimizer_steps
    num_warmup_steps = int(total_steps * args.warmup_pct)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=total_steps,
    )

    if args.enforce_double_coverage and args.enforce_double_coverage_weight == 0.0:
        args.enforce_double_coverage_weight = 1.0
    if args.enforce_no_pad_inside_block and args.enforce_no_pad_inside_block_weight == 0.0:
        args.enforce_no_pad_inside_block_weight = 1.0

    # Setup mixed loss (Package E canonical objective vs legacy order-invariant loss)
    if args.loss_objective == 'canonical_pst2':
        loss_fn_seq2seq = CanonicalPST2SequenceLoss(
            pad_idx=PAD_IDX,
            nb_blocks=slot_capacity,
            block_size=formatter.block_size,
            stop_loss_weight=args.stop_loss_weight,
        )
        loss_fn = PST2MixerLoss(
            loss_fn_seq2seq=loss_fn_seq2seq,
            seq2seq_weight=args.seq2seq_weight,
            count_loss_weight=args.count_loss_weight if args.enable_count_head else 0.0,
            abstention_loss_weight=args.abstention_loss_weight if args.enable_abstention_head else 0.0,
            nb_blocks=slot_capacity,
            block_size=formatter.block_size,
            pad_idx=PAD_IDX,
            stop_loss_weight=args.stop_loss_weight,
        ).to(device)
    else:
        loss_fn_seq2seq = BlockOrderInvariantLoss(
            pad_idx=PAD_IDX,
            nb_blocks=formatter.max_num_codes,
            block_size=formatter.block_size,
            guard_all_positive_gate=args.guard_all_positive_gate,
            coverage_penalty_weight=args.coverage_penalty_weight,
            enforce_double_coverage_weight=args.enforce_double_coverage_weight,
            enforce_no_pad_inside_block_weight=args.enforce_no_pad_inside_block_weight,
        )
        if is_pst2_v2:
            loss_fn = PST2MixerLoss(
                loss_fn_seq2seq=loss_fn_seq2seq, seq2seq_weight=args.seq2seq_weight,
                count_loss_weight=args.count_loss_weight if args.enable_count_head else 0.0,
                abstention_loss_weight=args.abstention_loss_weight if args.enable_abstention_head else 0.0,
                nb_blocks=slot_capacity, block_size=formatter.block_size, pad_idx=PAD_IDX,
            ).to(device)
        else:
            loss_fn = LossMixer(
                loss_fn_seq2seq=loss_fn_seq2seq,
                loss_fn_linear=torch.nn.BCEWithLogitsLoss(),
                seq2seq_weight=args.seq2seq_weight,
            ).to(device)

    # Load states directly via histocc.utils.io.load_states (CPU-first, manifest-checked)
    if is_pst2_v2:
        validate_save_path_no_legacy_clobber(
            args.save_path,
            resume_mode=resolved_resume_mode,
            input_profile=args.input_profile,
            expected_manifest=artifact_manifest,
        )
    model_to_load = model.module if distributed else model
    current_step = load_states(
        save_dir=args.save_path,
        model=model_to_load,
        optimizer=optimizer,
        scheduler=scheduler,
        initial_checkpoint=args.initial_checkpoint,
        only_encoder=args.only_encoder,
        expected_manifest=artifact_manifest if resolved_resume_mode in {"auto", "resume"} else None,
        resume_mode=resolved_resume_mode,
        resume_payload=resume_checkpoint_state,
    )
    current_micro_step = current_step * args.grad_accum_steps
    if resume_checkpoint_state is not None:
        saved_micro_step = resume_checkpoint_state.get('global_micro_step')
        if saved_micro_step is not None:
            current_micro_step = int(saved_micro_step)

    # Compile shared ConstrainedSetDecoder & frozen validation panel when free decoding is enabled (C1)
    free_decoder = None
    frozen_val_panel = None
    if args.eval_free_decoding:
        if pst2_lookup is not None:
            prefix_table = CompiledPrefixTable.from_lookup(pst2_lookup, formatter, strict=True)
        else:
            prefix_table = CompiledPrefixTable.from_code_strings(
                list(map_code_label.keys()),
                formatter,
                block_size=formatter.block_size,
                strict=is_pst2_v2,
            )
        free_decoder = ConstrainedSetDecoder(
            prefix_table,
            slot_capacity=slot_capacity,
            disallow_zero_at_block_start=args.disallow_zero_at_block_start,
            zero_idx=formatter.map_char_idx.get('0') if args.disallow_zero_at_block_start else None,
        )
        if args.eval_frozen_panel_size > 0 and hasattr(dataset_val, "records") and dataset_val.records:
            frozen_val_panel = select_frozen_validation_panel(
                dataset_val.records,
                panel_size=min(args.eval_frozen_panel_size, len(dataset_val.records)),
                seed=args.split_seed,
            )

    baseline_metrics_loaded = (
        load_baseline_metrics_json(args.baseline_metrics_json)
        if args.baseline_metrics_json is not None
        else None
    )
    if current_step > 0:
        decoder_is_random_init = False
        baseline_init_kind = "resume"
    elif args.initial_checkpoint is not None and (
        args.only_encoder or resolved_resume_mode == "init_encoder"
    ):
        decoder_is_random_init = True
        baseline_init_kind = "encoder_only"
    elif args.initial_checkpoint is not None and resolved_resume_mode != "fresh":
        decoder_is_random_init = False
        baseline_init_kind = "full_checkpoint"
    else:
        decoder_is_random_init = True
        baseline_init_kind = "scratch"

    # Save arguments (only from main process)
    if is_main_process() and yaml is not None:
        with open(os.path.join(args.save_path, 'args.yaml'), 'w', encoding='utf-8') as args_file:
            args_file.write(
                yaml.safe_dump(args.__dict__, default_flow_style=False)
            )

    train(
        model=model,
        data_loaders={
            'data_loader_train': data_loader_train,
            'data_loader_val': data_loader_val,
        },
        train_sampler=train_sampler,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        save_dir=args.save_path,
        total_steps=total_steps,
        current_step=current_step,
        current_micro_step=current_micro_step,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        log_wandb=args.log_wandb and is_main_process(),
        save_interval=args.save_interval,
        distributed=distributed,
        is_main_process=is_main_process(),
        use_amp=args.use_amp,
        disallow_pad_inside_block=args.constrain_pad_within_block,
        disallow_zero_at_block_start=args.disallow_zero_at_block_start,
        constrain_to_valid_pst2=args.constrain_to_valid_pst2,
        valid_pst2_decode_mode=args.valid_pst2_decode_mode,
        min_double_steps=args.min_double_steps,
        min_double_ratio=args.min_double_ratio,
        debug_double_audit=args.debug_double_audit,
        debug_double_audit_every=args.debug_double_audit_every,
        debug_double_audit_samples=args.debug_double_audit_samples,
        debug_double_assert_min_ratio=args.debug_double_assert_min_ratio,
        debug_double_audit_info={
            "drop_bad_labels": args.drop_bad_labels,
            "use_within_block_sep": args.use_within_block_sep,
        },
        gate_stabilize_metric=args.gate_stabilize_metric,
        gate_stabilize_window=args.gate_stabilize_window,
        gate_stabilize_delta=args.gate_stabilize_delta,
        gate_stabilize_min=args.gate_stabilize_min,
        late_grad_accum=args.late_grad_accum,
        late_lr_mult=args.late_lr_mult,
        late_warmup_steps=args.late_warmup_steps,
        late_switch_once=args.late_switch_once,
        grad_accum_steps=args.grad_accum_steps,
        per_gpu_batch_size=args.per_gpu_batch_size,
        training_schedule=training_schedule,
        batch_size=args.per_gpu_batch_size,
        late_phase_start_step=args.late_phase_start_step,
        late_phase_batch_sizes=args.late_phase_batch_sizes,
        late_phase_batch_steps=args.late_phase_steps,
        late_phase_lr_mults=args.late_phase_lr_mults,
        use_gold_num_codes_loss=args.use_gold_num_codes_loss,
        balanced_language_sampling=args.balanced_language_sampling,
        balanced_language_debug_batches=args.balanced_language_debug_batches,
        input_profile=args.input_profile,
        bypass_min_double_replacement=(is_pst2_v2 or args.sampler_mode == 'joint_stratified'),
        resume_checkpoint_state=resume_checkpoint_state,
        split_fingerprint=split_fingerprint,
        artifact_manifest=artifact_manifest,
        free_decoder=free_decoder,
        eval_free_decoding=bool(args.eval_free_decoding),
        eval_teacher_forced_diagnostics=bool(args.eval_teacher_forced_diagnostics),
        frozen_val_panel=frozen_val_panel,
        full_val_interval=args.full_val_interval,
        curriculum=curriculum,
        lookup=pst2_lookup,
        log_encoder_grad_contributions=args.log_encoder_grad_contributions,
        grad_contrib_log_interval=args.grad_contrib_log_interval,
        eval_code_width=formatter.block_size,
        eval_slot_capacity=slot_capacity,
        min_multi_target_quota=float(args.min_multi_target_quota),
        enforce_min_multi_target_quota=bool(args.enforce_min_multi_target_quota),
        collapse_gate=(
            MultiTargetCollapseGateConfig(
                min_multi_target_exact_set_accuracy=args.collapse_gate_min_multi_exact,
                min_multi_target_recall=args.collapse_gate_min_multi_recall,
                min_multi_target_f1=args.collapse_gate_min_multi_f1,
                min_multiple_detection_recall=args.collapse_gate_min_multi_detect,
                max_false_multiple_rate_on_singles=args.collapse_gate_max_false_multiple,
                min_single_target_exact_set_accuracy=args.collapse_gate_min_single_exact,
                min_predicted_multi_share=args.collapse_gate_min_pred_multi_share,
                baseline_metrics=baseline_metrics_loaded,
                max_multi_exact_regression=args.collapse_gate_max_multi_exact_regression,
                max_multi_recall_regression=args.collapse_gate_max_multi_recall_regression,
                max_multi_f1_regression=args.collapse_gate_max_multi_f1_regression,
                max_multi_detect_regression=args.collapse_gate_max_multi_detect_regression,
                require_measured_baseline=bool(args.require_measured_baseline),
            )
            if is_pst2_v2
            else None
        ),
        baseline_metrics=baseline_metrics_loaded,
        baseline_metrics_path=args.baseline_metrics_json,
        measure_baseline_before_train=bool(args.measure_baseline_before_train),
        decoder_is_random_init=decoder_is_random_init,
        baseline_init_kind=baseline_init_kind,
    )
    
    # Cleanup distributed training
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
