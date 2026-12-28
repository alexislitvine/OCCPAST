"""OCCPAST / histocc package exports.

Uses PEP 562 lazy attribute loading so lightweight pure-Python contract modules
(``histocc.input_profiles``, ``histocc.pst2_lookup``, ``histocc.no_signal``)
can be imported without requiring PyTorch/transformers at package import time,
while preserving every existing top-level export.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .input_profiles import (
    LEGACY_HISCO_PROFILE,
    LEGACY_PST2_V1_PROFILE,
    PST2_V2_PROFILE,
    InputProfile,
    PreparedInput,
    build_model_input,
    default_profile_for_system,
    get_input_profile,
    is_missing_raw_value,
    make_grouping_key,
    normalize_input_text,
    normalize_language_tag,
    read_csv_kwargs_no_na_coercion,
)
from .pst2_lookup import (
    CANONICAL_PST2_CODE_WIDTH,
    CANONICAL_PST2_SLOT_CAPACITY,
    LEGACY_PST2_CODE_WIDTH,
    LEGACY_PST2_V1_LOOKUP_SHA256,
    PST2_NO_SIGNAL_SINGLETON_CURIE,
    PST2_NO_SIGNAL_SINGLETON_UUID,
    PST2_V2_LOOKUP_SHA256,
    CanonicalTargetResult,
    CheckpointLookupCompatibilityError,
    LookupConflictError,
    LookupDigestMismatchError,
    LookupValidationError,
    PST2CodeRecord,
    PST2Lookup,
    PST2LookupError,
    canonicalize_pst2_code,
    canonicalize_pst2_targets,
    compute_file_sha256,
    format_pst2_curies,
    is_foreign_curie,
    is_tbd_code,
    load_legacy_pst2_lookup,
    load_pst2_v2_lookup,
    parse_pst2_curies,
)
from .no_signal import (
    DEFAULT_FREE_TEXT_POLICY,
    HISCO_PASSTHROUGH_POLICY,
    NO_SIGNAL_POLICY_VERSION,
    STATUS_MISSING,
    STATUS_NEEDS_CONTEXT,
    STATUS_NEEDS_REVIEW,
    STATUS_NO_SIGNAL,
    STATUS_USABLE,
    MixedSymbolRule,
    NoSignalDecision,
    SourceDictionaryEntry,
    SourcePolicy,
    make_free_text_policy,
    make_numeric_id_policy,
    screen_batch,
    screen_input,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "OccCANINE": (".prediction_assets", "OccCANINE"),
    "DATASETS": (".datasets", "DATASETS"),
    "CANINEOccupationClassifier": (".model_assets", "CANINEOccupationClassifier"),
    "CANINEOccupationClassifier_hub": (".model_assets", "CANINEOccupationClassifier_hub"),
    "Seq2SeqOccCANINE": (".model_assets", "Seq2SeqOccCANINE"),
    "Seq2SeqMixerOccCANINE": (".model_assets", "Seq2SeqMixerOccCANINE"),
    "load_model_from_checkpoint": (".model_assets", "load_model_from_checkpoint"),
    "load_tokenizer": (".model_assets", "load_tokenizer"),
    "trainer_loop": (".trainer", "trainer_loop"),
    "load_data": (".dataloader", "load_data"),
    "OccDatasetV2": (".dataloader", "OccDatasetV2"),
    "OccDatasetV2InMem": (".dataloader", "OccDatasetV2InMem"),
    "OccDatasetV2InMemMultipleFiles": (".dataloader", "OccDatasetV2InMemMultipleFiles"),
    "OccDatasetMixerInMemMultipleFiles": (".dataloader", "OccDatasetMixerInMemMultipleFiles"),
    "TypedOccupationStore": (".dataloader", "TypedOccupationStore"),
    "PreparedOccupationDataset": (".dataloader", "PreparedOccupationDataset"),
    "BatchTokenizingCollator": (".dataloader", "BatchTokenizingCollator"),
    "Seq2SeqCrossEntropy": (".loss", "Seq2SeqCrossEntropy"),
    "OrderInvariantSeq2SeqCrossEntropy": (".loss", "OrderInvariantSeq2SeqCrossEntropy"),
    "BlockOrderInvariantLoss": (".loss", "BlockOrderInvariantLoss"),
    "LossMixer": (".loss", "LossMixer"),
    "CanonicalPST2SequenceLoss": (".loss", "CanonicalPST2SequenceLoss"),
    "PST2MixerLoss": (".loss", "PST2MixerLoss"),
    "greedy_decode": (".utils", "greedy_decode"),
    "CompiledPrefixTable": (".utils.decoder", "CompiledPrefixTable"),
    "ConstrainedSetDecoder": (".utils.decoder", "ConstrainedSetDecoder"),
    "EvalEngine": (".eval_metrics", "EvalEngine"),
    "EvalRecord": (".eval_metrics", "EvalRecord"),
    "DistributedMetricAccumulator": (".eval_metrics", "DistributedMetricAccumulator"),
    "EvaluationReport": (".evaluation_runner", "EvaluationReport"),
    "evaluate_predictions": (".evaluation_runner", "evaluate_predictions"),
    "run_free_decoding_evaluation": (".evaluation_runner", "run_free_decoding_evaluation"),
    # Package A2/A3 manifests & target prep
    "ArtifactManifest": (".artifact_manifest", "ArtifactManifest"),
    "CacheManifest": (".artifact_manifest", "CacheManifest"),
    "build_artifact_manifest": (".artifact_manifest", "build_artifact_manifest"),
    "build_cache_manifest": (".artifact_manifest", "build_cache_manifest"),
    "load_artifact_manifest": (".artifact_manifest", "load_artifact_manifest"),
    "validate_or_require_rebuild": (".artifact_manifest", "validate_or_require_rebuild"),
    "infer_model_type_from_state": (".artifact_manifest", "infer_model_type_from_state"),
    "resolve_legacy_checkpoint_metadata": (
        ".artifact_manifest",
        "resolve_legacy_checkpoint_metadata",
    ),
    "load_scheme_csv": (".target_prep", "load_scheme_csv"),
    "prepare_targets": (".target_prep", "prepare_targets"),
    "prepare_and_write_finetuning_data": (".target_prep", "prepare_and_write_finetuning_data"),
    # Package D1/D2/N3 controlled augmentation, negative pool & joint sampler
    "AugmentationPolicy": (".augmentation", "AugmentationPolicy"),
    "ControlledAugmenter": (".augmentation", "ControlledAugmenter"),
    "LANG_CONNECTORS_V1": (".augmentation", "LANG_CONNECTORS_V1"),
    "NegativeExposurePolicy": (".negative_pool", "NegativeExposurePolicy"),
    "NegativeExposureController": (".negative_pool", "NegativeExposureController"),
    "load_negative_pool": (".negative_pool", "load_negative_pool"),
    "DistributedLanguageBalancedSampler": (".samplers", "DistributedLanguageBalancedSampler"),
    "JointSamplerConfig": (".samplers", "JointSamplerConfig"),
    "JointStratifiedBatchSampler": (".samplers", "JointStratifiedBatchSampler"),
    "estimate_exposure_budget": (".samplers", "estimate_exposure_budget"),
    # Package F/N4 calibration & review routing
    "SetCorrectnessCalibrator": (".calibration", "SetCorrectnessCalibrator"),
    "AbstentionCalibrator": (".calibration", "AbstentionCalibrator"),
    "route_prediction_for_review": (".calibration", "route_prediction_for_review"),
}

__all__ = [
    # Existing public exports (lazy-loaded)
    *_LAZY_EXPORTS.keys(),
    # Package A1 input profiles
    "LEGACY_HISCO_PROFILE",
    "LEGACY_PST2_V1_PROFILE",
    "PST2_V2_PROFILE",
    "InputProfile",
    "PreparedInput",
    "build_model_input",
    "default_profile_for_system",
    "get_input_profile",
    "is_missing_raw_value",
    "make_grouping_key",
    "normalize_input_text",
    "normalize_language_tag",
    "read_csv_kwargs_no_na_coercion",
    # Package A0/A2 PST2 lookup & target contract
    "CANONICAL_PST2_CODE_WIDTH",
    "CANONICAL_PST2_SLOT_CAPACITY",
    "LEGACY_PST2_CODE_WIDTH",
    "LEGACY_PST2_V1_LOOKUP_SHA256",
    "PST2_NO_SIGNAL_SINGLETON_CURIE",
    "PST2_NO_SIGNAL_SINGLETON_UUID",
    "PST2_V2_LOOKUP_SHA256",
    "CanonicalTargetResult",
    "CheckpointLookupCompatibilityError",
    "LookupConflictError",
    "LookupDigestMismatchError",
    "LookupValidationError",
    "PST2CodeRecord",
    "PST2Lookup",
    "PST2LookupError",
    "canonicalize_pst2_code",
    "canonicalize_pst2_targets",
    "compute_file_sha256",
    "format_pst2_curies",
    "is_foreign_curie",
    "is_tbd_code",
    "load_legacy_pst2_lookup",
    "load_pst2_v2_lookup",
    "parse_pst2_curies",
    # Package N1/N2 no-signal screening
    "DEFAULT_FREE_TEXT_POLICY",
    "HISCO_PASSTHROUGH_POLICY",
    "NO_SIGNAL_POLICY_VERSION",
    "STATUS_MISSING",
    "STATUS_NEEDS_CONTEXT",
    "STATUS_NEEDS_REVIEW",
    "STATUS_NO_SIGNAL",
    "STATUS_USABLE",
    "MixedSymbolRule",
    "NoSignalDecision",
    "SourceDictionaryEntry",
    "SourcePolicy",
    "make_free_text_policy",
    "make_numeric_id_policy",
    "screen_batch",
    "screen_input",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
