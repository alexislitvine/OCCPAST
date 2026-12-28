# -*- coding: utf-8 -*-
"""
Created on Wed Nov 15 23:03:44 2023
Loads trained version of the models
@author: chris
"""


from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
import unicodedata
import warnings
from functools import lru_cache
from itertools import permutations
from typing import Any, Dict, Literal, Mapping, Sequence, Tuple

import numpy as np

try:
    import torch
    from torch import nn
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    import torch.serialization
except ImportError:  # pragma: no cover - pure-Python environment without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    AdamW = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]

try:
    import pandas as pd
except ImportError:  # pragma: no cover - pure-Python environment without pandas
    pd = None  # type: ignore[assignment]

try:
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
except ImportError:  # pragma: no cover
    AutoTokenizer = None  # type: ignore[assignment]
    get_linear_schedule_with_warmup = None  # type: ignore[assignment]

try:
    from unidecode import unidecode
except ImportError:  # pragma: no cover
    def unidecode(text: str) -> str:
        return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")


def _no_grad_decorator(fn):
    """Apply ``torch.no_grad()`` when PyTorch is installed, else no-op."""
    if torch is not None:
        return torch.no_grad()(fn)
    return fn


def _require_torch(feature: str) -> None:
    if torch is None:
        raise ImportError(f"PyTorch is required for {feature}, but 'torch' is not installed.")


def _require_pandas(feature: str) -> None:
    if pd is None:
        raise ImportError(f"pandas is required for {feature}, but 'pandas' is not installed.")


def _validate_k_pred(k_pred: int, max_allowed: int | None = None) -> int:
    """Validate ``k_pred`` strictly within ``[1, HARD_MAX_PREDICTED_CODES]``."""
    cap = HARD_MAX_PREDICTED_CODES if max_allowed is None else min(int(max_allowed), HARD_MAX_PREDICTED_CODES)
    if isinstance(k_pred, bool) or not isinstance(k_pred, int):
        raise ValueError(f"k_pred must be an integer within [1, {cap}], got {k_pred!r}.")
    if k_pred < 1 or k_pred > cap:
        raise ValueError(
            f"k_pred={k_pred} is out of valid range [1, {cap}] "
            f"(hard maximum predicted occupation codes is {HARD_MAX_PREDICTED_CODES})."
        )
    return k_pred


def _validate_finetune_dataset_path(dataset: Any) -> None:
    """Reject obsolete OCCPAST occupational datasets passed into ``OccCANINE.finetune()``."""
    if not isinstance(dataset, (str, os.PathLike)):
        return
    try:
        from .provenance import validate_no_occpast_occupational_path

        validate_no_occpast_occupational_path(dataset, role="dataset")
        return
    except ImportError:
        resolved = Path(os.path.realpath(os.fspath(dataset)))
        occpast_root = Path(os.path.realpath(Path(__file__).resolve().parents[1]))
        resolved_str = str(resolved).lower()
        if any(m in resolved_str for m in ("old_pst_data", "training_data_other", "updatedpst2codedict")):
            raise ValueError(
                f"Disallowed obsolete occupational dataset path '{resolved}'. "
                "Training supervision must come from /home/alexis/pst2-training-pipeline."
            )
        try:
            rel = resolved.relative_to(occpast_root)
        except ValueError:
            return
        rel_parts = [part.lower() for part in rel.parts]
        if rel_parts and (
            rel_parts[0] in {"data", "predictions"}
            or (len(rel_parts) >= 2 and rel_parts[0] == "histocc" and rel_parts[1] == "data")
        ):
            raise ValueError(
                f"Refusing to finetune on OCCPAST occupational dataset '{resolved}'. "
                "Training supervision must come from /home/alexis/pst2-training-pipeline."
            )


try:
    from .loss import (
        BlockOrderInvariantLoss,
        LossMixer,
    )
except ImportError:  # pragma: no cover
    BlockOrderInvariantLoss = None  # type: ignore[assignment]
    LossMixer = None  # type: ignore[assignment]

try:
    from .datasets import DATASETS
except ImportError:  # pragma: no cover
    DATASETS = {}  # type: ignore[assignment]

try:
    from .model_assets import (
        CANINEOccupationClassifier,
        CANINEOccupationClassifier_hub,
        Seq2SeqOccCANINE,
        Seq2SeqMixerOccCANINE,
        Seq2SeqMixerOccCANINE_hub,
        Seq2SeqOccCANINE_hub,
        load_tokenizer,
    )
except ImportError:  # pragma: no cover
    CANINEOccupationClassifier = None  # type: ignore[assignment]
    CANINEOccupationClassifier_hub = None  # type: ignore[assignment]
    Seq2SeqOccCANINE = None  # type: ignore[assignment]
    Seq2SeqMixerOccCANINE = None  # type: ignore[assignment]
    Seq2SeqMixerOccCANINE_hub = None  # type: ignore[assignment]
    Seq2SeqOccCANINE_hub = None  # type: ignore[assignment]
    load_tokenizer = None  # type: ignore[assignment]

try:
    from .dataloader import OccDatasetV2FromAlreadyLoadedInputs
except ImportError:  # pragma: no cover
    OccDatasetV2FromAlreadyLoadedInputs = None  # type: ignore[assignment]

from .formatter.constants import BOS_IDX, PAD_IDX, EOS_IDX
from .formatter.general_purpose import (
    BlockyFormatter,
    construct_general_purpose_formatter,
    construct_pst2_v2_formatter,
)

try:
    from .formatter import hisco_blocky5
except ImportError:  # pragma: no cover
    hisco_blocky5 = None  # type: ignore[assignment]

try:
    from .utils import (
        Averager,
        load_states,
        prepare_finetuning_data,
        setup_finetuning_datasets,
    )
except ImportError:  # pragma: no cover
    Averager = None  # type: ignore[assignment]
    load_states = None  # type: ignore[assignment]
    prepare_finetuning_data = None  # type: ignore[assignment]
    setup_finetuning_datasets = None  # type: ignore[assignment]

from .utils.decoder import (
    DECODER_VERSION,
    CompiledPrefixTable,
    DecodedBatchResult,
    DecodedRowScore,
    flat_decode_flat_model,
    flat_decode_mixer,
    greedy_decode,
    mixer_greedy_decode,
    full_search_decoder_seq2seq_optimized,
    full_search_decoder_mixer_optimized,
    validate_max_num_codes,
)

try:
    from .seq2seq_mixer_engine import train
except ImportError:  # pragma: no cover
    train = None  # type: ignore[assignment]

from .artifact_manifest import (
    ArtifactManifest,
    ArtifactManifestError,
    LegacyCheckpointMetadataError,
    infer_model_type_from_state,
    load_artifact_manifest,
    resolve_legacy_checkpoint_metadata,
)
from .calibration import (
    AbstentionCalibrator,
    RawPredictionSignals,
    SetCorrectnessCalibrator,
    route_prediction_for_review,
)
from .input_profiles import (
    HARD_MAX_PREDICTED_CODES,
    InputProfile,
    LEGACY_PST2_V1_PROFILE,
    PST2_V2_PROFILE,
    build_model_input,
    default_profile_for_system,
    get_input_profile,
    normalize_input_text,
    normalize_language_tag,
)
from .pst2_lookup import (
    CANONICAL_PST2_CODE_WIDTH,
    LEGACY_PST2_V1_LOOKUP_SHA256,
    PST2Lookup,
    LookupDigestMismatchError,
    LookupValidationError,
    canonicalize_pst2_code,
    compute_file_sha256,
)
from .provenance import (
    validate_no_occpast_occupational_path,
    validate_repo_data_path,
)
from .no_signal import (
    NoSignalDecision,
    SourcePolicy,
    screen_batch,
)


SUPPORTED_PST2_DECODE_MODES: tuple[str, ...] = ("trie",)


def validate_decode_mode(valid_pst2_decode_mode: str | None) -> str:
    """Validate PST2 constrained decode mode; explicitly reject unimplemented ``score_all``."""
    mode = str(valid_pst2_decode_mode or "trie").strip().lower()
    if mode == "score_all":
        raise NotImplementedError(
            "valid_pst2_decode_mode='score_all' is not implemented. "
            "Use valid_pst2_decode_mode='trie' for compiled constrained decoding."
        )
    if mode not in SUPPORTED_PST2_DECODE_MODES:
        raise ValueError(
            f"Unsupported valid_pst2_decode_mode {valid_pst2_decode_mode!r}. "
            f"Supported modes: {list(SUPPORTED_PST2_DECODE_MODES)}."
        )
    return mode


@dataclass(frozen=True)
class InferenceCacheKey:
    """Canonical 7-field key for inference deduplication and caching (Package B2/F4)."""

    weights_id: str
    input_profile: str
    source_policy_cache_key: str
    lookup_sha256: str
    decoding_options: dict[str, Any]
    lang: str
    model_text: str

    def to_tuple(self) -> tuple[str, str, str, str, str, str, str]:
        decoding_json = json.dumps(
            self.decoding_options,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return (
            self.weights_id,
            self.input_profile,
            self.source_policy_cache_key,
            self.lookup_sha256,
            decoding_json,
            self.lang,
            self.model_text,
        )

    def digest(self) -> str:
        payload = json.dumps(
            list(self.to_tuple()),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def _validate_pst2_lookup_for_profile(
    lookup: PST2Lookup,
    profile: str | InputProfile,
    *,
    expected_sha256: str | None = None,
    allowed_data_root: str | os.PathLike | None = None,
) -> PST2Lookup:
    """Enforce strict profile, digest, width, and path-boundary compatibility on a ``PST2Lookup``."""
    prof = get_input_profile(profile)
    if prof.system == "hisco":
        raise ValueError("PST2Lookup cannot be used with a HISCO profile.")
    if expected_sha256 is not None and lookup.sha256 != expected_sha256.strip().lower():
        raise LookupDigestMismatchError(
            f"Provided PST2Lookup digest {lookup.sha256} does not match "
            f"expected_lookup_sha256 {expected_sha256.strip().lower()}."
        )
    if prof.name == PST2_V2_PROFILE:
        if lookup.profile != PST2_V2_PROFILE:
            raise ValueError(
                f"PST2Lookup profile '{lookup.profile}' is incompatible with '{PST2_V2_PROFILE}'."
            )
        if lookup.code_width != CANONICAL_PST2_CODE_WIDTH:
            raise LookupValidationError(
                f"PST2Lookup code_width={lookup.code_width} is incompatible with "
                f"'{PST2_V2_PROFILE}' (requires {CANONICAL_PST2_CODE_WIDTH})."
            )
        if lookup.sha256 == LEGACY_PST2_V1_LOOKUP_SHA256:
            raise LookupDigestMismatchError(
                f"Refusing to attach archived legacy PST2 v1 lookup ({lookup.sha256}) "
                f"under '{PST2_V2_PROFILE}' profile."
            )
        if lookup.source_path is not None:
            validate_no_occpast_occupational_path(lookup.source_path, role="pst2_lookup")
            if allowed_data_root is not None:
                validate_repo_data_path(
                    lookup.source_path,
                    allowed_data_root=allowed_data_root,
                    role="pst2_lookup",
                    must_exist=True,
                )
    return lookup


def build_inference_cache_key(
    *,
    weights_id: str | None,
    input_profile: str | InputProfile,
    source_policy_cache_key: str | None,
    lookup_sha256: str | None,
    decoding_options: Mapping[str, Any] | None,
    lang: str,
    model_text: str,
    calibration_version: str | None = None,
) -> str:
    """Build deterministic SHA-256 inference cache key from all required dimensions."""
    prof_name = get_input_profile(input_profile).name
    eff_decoding = {str(k): v for k, v in sorted((decoding_options or {}).items())}
    if calibration_version is not None:
        eff_decoding["calibration_version"] = str(calibration_version)
    key_obj = InferenceCacheKey(
        weights_id=str(weights_id or "unspecified_weights"),
        input_profile=prof_name,
        source_policy_cache_key=str(source_policy_cache_key or "none"),
        lookup_sha256=str(lookup_sha256 or "none").strip().lower(),
        decoding_options=eff_decoding,
        lang=str(lang or "unk").strip().lower() or "unk",
        model_text=str(model_text),
    )
    return key_obj.digest()


class BoundedInferenceCache:
    """Bounded LRU in-memory or SQLite-backed inference cache for cross-chunk deduplication (F4)."""

    def __init__(
        self,
        *,
        max_entries: int = 50_000,
        sqlite_path: str | os.PathLike | None = None,
    ):
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be an integer >= 1, got {max_entries!r}.")
        self.max_entries = int(max_entries)
        self.sqlite_path = Path(sqlite_path) if sqlite_path is not None else None
        self._lru: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._conn: Any = None
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

        if self.sqlite_path is not None:
            import sqlite3

            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.sqlite_path))
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS inference_cache ("
                "cache_key TEXT PRIMARY KEY, "
                "payload TEXT NOT NULL, "
                "last_used INTEGER NOT NULL)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_last_used ON inference_cache(last_used)"
            )
            self._conn.commit()
            self._access_seq = 0
        else:
            self._access_seq = 0

    def __len__(self) -> int:
        if self._conn is not None:
            row = self._conn.execute("SELECT COUNT(*) FROM inference_cache").fetchone()
            return int(row[0]) if row else 0
        return len(self._lru)

    def get(self, key: str) -> dict[str, Any] | None:
        if self._conn is not None:
            row = self._conn.execute(
                "SELECT payload FROM inference_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                self.misses += 1
                return None
            self._access_seq += 1
            self._conn.execute(
                "UPDATE inference_cache SET last_used = ? WHERE cache_key = ?",
                (self._access_seq, key),
            )
            self.hits += 1
            return json.loads(row[0])

        val = self._lru.get(key)
        if val is None:
            self.misses += 1
            return None
        self._lru.move_to_end(key)
        self.hits += 1
        return dict(val)

    def put(self, key: str, value: Mapping[str, Any]) -> None:
        if self._conn is not None:
            self._access_seq += 1
            encoded = json.dumps(dict(value), ensure_ascii=False, default=str)
            self._conn.execute(
                "INSERT OR REPLACE INTO inference_cache (cache_key, payload, last_used) "
                "VALUES (?, ?, ?)",
                (key, encoded, self._access_seq),
            )
            count_row = self._conn.execute("SELECT COUNT(*) FROM inference_cache").fetchone()
            cur_size = int(count_row[0]) if count_row else 0
            if cur_size > self.max_entries:
                excess = cur_size - self.max_entries
                self._conn.execute(
                    "DELETE FROM inference_cache WHERE cache_key IN ("
                    "SELECT cache_key FROM inference_cache ORDER BY last_used ASC LIMIT ?)",
                    (excess,),
                )
                self.evictions += excess
            self._conn.commit()
            return

        if key in self._lru:
            self._lru.move_to_end(key)
        self._lru[key] = dict(value)
        while len(self._lru) > self.max_entries:
            self._lru.popitem(last=False)
            self.evictions += 1

    def stats(self) -> dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "size": len(self),
            "max_entries": self.max_entries,
        }

    def close(self) -> None:
        if self._conn is not None:
            self._conn.commit()
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "BoundedInferenceCache":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def resolve_checkpoint_artifact_metadata(
    checkpoint_or_path: str | os.PathLike | Mapping[str, Any],
    *,
    input_profile: str | InputProfile | None = None,
    system: str = "pst",
    target_cols: Sequence[str] | None = None,
    slot_capacity: int | None = None,
    component_width: int | None = None,
    use_within_block_sep: bool | None = None,
    label_map: Mapping[str, int] | Mapping[int, str] | None = None,
    token_order: Sequence[str | int] | None = None,
    scheme_digest: str | None = None,
    lookup: PST2Lookup | None = None,
    allow_legacy_fallback: bool = True,
    use_default_gpf_tokens: bool = True,
) -> ArtifactManifest:
    """Manifest-first checkpoint metadata resolution (replaces ``len(state_dict)`` heuristic).

    1. Checks for an ``ArtifactManifest`` (embedded in state dict or companion JSON sidecar).
    2. When present, validates it against any explicitly passed profile/lookup/target_cols.
    3. When absent and ``allow_legacy_fallback=True``, delegates to
       ``resolve_legacy_checkpoint_metadata`` using structural parameter-name inspection
       (never ``len(loaded_state) > 100 / < 10``).
    """
    manifest = load_artifact_manifest(checkpoint_or_path, inspect_checkpoint=False)
    if manifest is not None:
        if input_profile is not None:
            req_prof = get_input_profile(input_profile).name
            if req_prof != manifest.input_profile:
                raise ArtifactManifestError(
                    f"Checkpoint artifact manifest specifies input_profile={manifest.input_profile!r}, "
                    f"which disagrees with requested input_profile={req_prof!r}."
                )
        if target_cols is not None and len(target_cols) != manifest.slot_capacity:
            raise ArtifactManifestError(
                f"Requested len(target_cols)={len(target_cols)} disagrees with "
                f"manifest slot_capacity={manifest.slot_capacity}."
            )
        if slot_capacity is not None and int(slot_capacity) != manifest.slot_capacity:
            raise ArtifactManifestError(
                f"Requested slot_capacity={slot_capacity} disagrees with "
                f"manifest slot_capacity={manifest.slot_capacity}."
            )
        if scheme_digest is not None:
            if (manifest.scheme_digest or "").lower() != scheme_digest.strip().lower():
                raise ArtifactManifestError(
                    f"Checkpoint manifest scheme_digest={manifest.scheme_digest!r} disagrees with "
                    f"expected scheme_digest={scheme_digest!r}."
                )
        if lookup is not None:
            manifest.verify_against_lookup(
                lookup,
                require_digest=(manifest.input_profile == PST2_V2_PROFILE),
                require_exact_label_set=(manifest.input_profile == PST2_V2_PROFILE),
            )
        return manifest

    if not allow_legacy_fallback:
        raise ArtifactManifestError(
            "No ArtifactManifest found for checkpoint and allow_legacy_fallback=False."
        )

    state_mapping = checkpoint_or_path if isinstance(checkpoint_or_path, Mapping) else None
    prof = (
        get_input_profile(input_profile)
        if input_profile is not None
        else default_profile_for_system(system)
    )
    eff_slot_cap = (
        int(slot_capacity)
        if slot_capacity is not None
        else (len(target_cols) if target_cols is not None else prof.default_slot_capacity)
    )

    eff_label_map = label_map
    if eff_label_map is None and state_mapping is not None and isinstance(state_mapping.get("key"), Mapping):
        eff_label_map = state_mapping["key"]

    eff_use_wb = use_within_block_sep
    if eff_use_wb is None:
        eff_use_wb = prof.system != "hisco"

    eff_width = component_width
    if eff_width is None:
        if eff_label_map:
            sample_codes = [
                str(v) if isinstance(k, int) else str(k)
                for k, v in eff_label_map.items()
            ]
            if eff_use_wb:
                eff_width = max((len(c.split(",")) for c in sample_codes), default=prof.canonical_code_width or 8)
            else:
                eff_width = max((len(c) for c in sample_codes), default=prof.canonical_code_width or 5)
        elif prof.canonical_code_width is not None:
            eff_width = prof.canonical_code_width
        else:
            eff_width = CANONICAL_PST2_CODE_WIDTH if prof.name == PST2_V2_PROFILE else 8

    eff_scheme_digest = scheme_digest
    if eff_scheme_digest is None and lookup is not None:
        eff_scheme_digest = lookup.sha256

    return resolve_legacy_checkpoint_metadata(
        state_mapping,
        verified_system=system,
        verified_input_profile=prof.name,
        verified_target_cols=target_cols,
        verified_slot_capacity=eff_slot_cap,
        verified_component_width=eff_width,
        verified_use_within_block_sep=eff_use_wb,
        verified_label_map=eff_label_map,
        verified_token_order=token_order,
        verified_scheme_digest=eff_scheme_digest,
        use_default_gpf_tokens=use_default_gpf_tokens,
    )


def build_prefix_table_for_predictor(
    key_map_or_codes: Mapping[Any, Any] | Sequence[str] | None,
    formatter: Any,
    *,
    lookup: PST2Lookup | None = None,
    input_profile: str | InputProfile = PST2_V2_PROFILE,
    strict: bool | None = None,
    vocab_size: int | None = None,
) -> CompiledPrefixTable:
    """Compile legal prefix table once, failing loudly on bad prefix keys under ``pst2_v2``."""
    prof = get_input_profile(input_profile)
    is_strict = (prof.name == PST2_V2_PROFILE) if strict is None else bool(strict)

    if lookup is not None and key_map_or_codes is None:
        return CompiledPrefixTable.from_lookup(
            lookup,
            formatter,
            strict=is_strict,
            vocab_size=vocab_size,
        )

    if key_map_or_codes is None:
        raise ValueError("Cannot compile prefix table: both key_map_or_codes and lookup are None.")

    if isinstance(key_map_or_codes, Mapping):
        if not key_map_or_codes:
            raise ValueError("Cannot compile prefix table from an empty key mapping.")
        # Accept either {int_idx: code_str} or {code_str: int_idx}.
        first_k = next(iter(key_map_or_codes.keys()))
        if isinstance(first_k, (int, np.integer)) and not isinstance(first_k, bool):
            codes = [key_map_or_codes[k] for k in sorted(key_map_or_codes.keys())]
        else:
            codes = list(key_map_or_codes.keys())
    else:
        codes = list(key_map_or_codes)

    return CompiledPrefixTable.from_code_strings(
        codes,
        formatter,
        block_size=int(formatter.block_size),
        vocab_size=vocab_size,
        strict=is_strict,
    )


def build_prediction_metadata_record(
    *,
    score: DecodedRowScore | None = None,
    flat_agreement: Mapping[str, Any] | None = None,
    is_truncated: bool = False,
    truncated_token_count: int = 0,
    lang: str = "unk",
    source: str = "default",
    input_status: str = "usable",
    input_reason: str | None = None,
    is_invalid_prediction: bool = False,
    has_duplicate_codes: bool = False,
    unmapped_codes: Sequence[str] = (),
    unsupported_codes: Sequence[str] = (),
    calibrator: SetCorrectnessCalibrator | None = None,
    calibration_threshold: float | None = None,
    abstention_calibrator: AbstentionCalibrator | None = None,
    raw_abstention_score: float | None = None,
) -> dict[str, Any]:
    """Build structured log-space scoring, flat-head agreement, calibration, and review metadata."""
    signals = (
        RawPredictionSignals.from_decoded_score(
            score,
            is_truncated=is_truncated,
            truncated_token_count=truncated_token_count,
            flat_agreement=flat_agreement,
            lang=lang,
            source=source,
        )
        if score is not None
        else None
    )

    routing = route_prediction_for_review(
        signals=signals,
        calibrator=calibrator,
        threshold=calibration_threshold,
        input_status=input_status,
        input_reason=input_reason,
        is_invalid_prediction=is_invalid_prediction,
        has_duplicate_codes=has_duplicate_codes,
        unmapped_codes=unmapped_codes,
        unsupported_codes=unsupported_codes,
    )

    meta: dict[str, Any] = {
        "log_prob_sum": None if signals is None else signals.log_prob_sum,
        "mean_log_prob": None if signals is None else signals.mean_log_prob,
        "stop_log_prob": None if signals is None else signals.stop_log_prob,
        "min_margin": None if signals is None else signals.min_margin,
        "predicted_count": None if signals is None else signals.predicted_count,
        "discarded_prob_mass": None if signals is None else signals.discarded_prob_mass,
        "hit_slot_cap": None if signals is None else signals.hit_slot_cap,
        "stopped_cleanly": None if score is None else score.stopped_cleanly,
        "flat_head_agreement": None if signals is None else signals.flat_head_agreement,
        "flat_min_support": None if signals is None else signals.flat_min_support,
        "flat_exact_agreement": None if signals is None else signals.flat_exact_agreement,
        "calibrated_prob": routing.calibrated_prob,
        "confidence_is_calibrated": routing.confidence_is_calibrated,
        "calibration_scope": routing.calibration_scope,
        "review_status": routing.status,
        "review_reasons": json.dumps(list(routing.reasons), ensure_ascii=False),
        "raw_score_summary": (
            json.dumps(routing.raw_score_summary, ensure_ascii=False)
            if routing.raw_score_summary is not None
            else None
        ),
        "decoder_version": score.decoder_version if score is not None else DECODER_VERSION,
    }

    if abstention_calibrator is not None and raw_abstention_score is not None:
        ab_dec = abstention_calibrator.decide(raw_abstention_score, lang=lang)
        meta["abstention_band"] = ab_dec.band
        meta["abstention_shadow_band"] = ab_dec.shadow_band
        meta["abstention_would_auto_reject"] = ab_dec.would_auto_reject
        meta["abstention_p_no_signal"] = ab_dec.p_no_signal
        meta["abstention_shadow_mode"] = ab_dec.shadow_mode
        if ab_dec.band == "review" and routing.status == "accepted":
            reasons_list = list(routing.reasons) + ["abstention_review_band"]
            meta["review_status"] = "review"
            meta["review_reasons"] = json.dumps(reasons_list, ensure_ascii=False)

    return meta


PredType = Literal['flat', 'greedy', 'full', 'embeddings']
SystemType = Literal['hisco'] | str
BehaviorType = Literal['good', 'fast']
ModelType = Literal['flat', 'seq2seq', 'mix']
ModelName = Literal['OccCANINE', 'OccCANINE_s2s', 'OccCANINE_s2s_mix']


# Define a lookup table mapping languages to thresholds.
THRESHOLD_LOOKUP = {
    "unk": 0.31,
    "ca": 0.3,
    "da": 0.24,
    "ge": 0.21,
    "en": 0.26,
    "es": 0.3,
    "fr": 0.21,
    "gr": 0.19,
    "is": 0.17,
    "it": 0.2,
    "nl": 0.22,
    "no": 0.34,
    "pt": 0.27,
    "se": 0.26
}

def load_keys() -> pd.DataFrame:
    ''' Load dictionary mapping between HISCO codes and {0, 1, ..., k} format
    '''
    return DATASETS['keys']()


# Get_adapted_tokenizer
@lru_cache(maxsize=None)
def get_adapated_tokenizer(name: str):
    """
    This function loads the adapted tokenizers used in training
    """
    if "CANINE" in name:
        tokenizer = load_tokenizer("Multilingual_CANINE")
    else:
        tokenizer_save_path = name + '_tokenizer'
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_save_path)

    return tokenizer


def top_n_to_df(result, top_n: int, system: str = "hisco") -> pd.DataFrame:
    """
    Converts dictionary of top n predictions to df
    Parameters
    ----------
    result:     List of dicitonaries from predict method in OccCANINE
    top_n:      Number of predictions
    system:     Coding system prefix for column names

    Returns:    pd.DataFrame
    -------

    """
    _require_pandas("top_n_to_df")
    top_n = _validate_k_pred(top_n, HARD_MAX_PREDICTED_CODES)

    data = result

    rows = []
    for d in data:
        row = []
        for i in range(top_n):
            row.extend(d[i])
        rows.append(row)

    # Define the column names
    column_names = []
    for i in range(1, top_n + 1):
        column_names.extend([f"{system}_{i}", f"prob_{i}", f"desc_{i}"])

    # Return as DataFrame
    return pd.DataFrame(rows, columns=column_names)


class OccCANINE:
    def __init__(
            self,
            name: ModelName | str = "OccCANINE_s2s_mix",
            device: Any | None = None,
            batch_size: int = 256,
            verbose: bool = True,
            baseline: bool = False,
            hf: bool = True,
            force_download: bool = False,
            system: SystemType = "hisco",
            # args primarily for testing purposes -- want to instantiate without loading
            model_type: ModelType | None = None,
            skip_load: bool = False,
            # Args used for other systems
            descriptions: Any | None = None,
            use_within_block_sep: bool = False, # Should be True for systems with ',' between digits
            target_cols: list[str] | None = None,
            disallow_pad_inside_block: bool = False,
            disallow_zero_at_block_start: bool = False,
            constrain_to_valid_pst2: bool = True,
            valid_pst2_decode_mode: str = "trie",
            input_profile: str | InputProfile | None = None,
            pst2_lookup: PST2Lookup | str | os.PathLike | None = None,
            expected_lookup_sha256: str | None = None,
            no_signal_policy: SourcePolicy | None = None,
            diagnostic_rescore_permutations: bool = False,
            calibrator: SetCorrectnessCalibrator | None = None,
            abstention_calibrator: AbstentionCalibrator | None = None,
            inference_cache: BoundedInferenceCache | None = None,
            artifact_manifest: ArtifactManifest | str | os.PathLike | None = None,
            source_name: str = "default",
            allowed_data_root: str | os.PathLike | None = None,
    ):
        """
        Initializes the OccCANINE model with specified configurations.

        Parameters:
        - name (str): Name of the model to load. Defaults to "OccCANINE_s2s_mix". For local models, specify the model name as it appears and set 'hf' to False.
        - device (str or None): The computing device (CPU or CUDA) on which the model will run. If None, the device is auto-detected.
        - batch_size (int): The number of examples to process in each batch. This affects memory usage and processing speed.
        - verbose (bool): If True, progress updates and diagnostic information will be printed during model operations.
        - baseline (bool): If True, loads a baseline (untrained) version of CANINE. Useful for comparison studies.
        - hf (bool): If True, attempts to load the model from Hugging Face's model repository. If False, loads a local model specified by the 'name' parameter.
        - force_download (bool): If True, forces a re-download of the model from the Hugging Face's model repository even if it is already cached locally.
        - system (str): Which encoding system is it? For now this only works for "HISCO"
        - descriptions (pd.DataFrame): A DataFrame with two columns: 1) codes in some system 'system_code', and 2) their corresponding descriptions, 'desc'. Only used for none-HISCO predictions.

        Raises:
        - Exception: If 'hf' is False and a local model 'name' is not provided.
        """
        _require_torch("OccCANINE.__init__")

        # Explicitly reject unimplemented decode modes such as 'score_all' up front.
        self.valid_pst2_decode_mode = validate_decode_mode(valid_pst2_decode_mode)

        # Check if model name is provided when not using Hugging Face
        if name in ModelName.__args__ and not hf and not skip_load:
            raise ValueError("When 'hf' is False, a specific local model 'name' must be provided.")

        # Detect device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)

        if verbose:
            print(f"Using device: {self.device}")

        self.name = name
        self.batch_size = batch_size
        self.verbose = verbose

        # Get tokenizer
        self.tokenizer = get_adapated_tokenizer("CANINE_Multilingual_CANINE_sample_size_10_lr_2e-05_batch_size_256") # Universal tokenizer

        # System & decoding flags
        self.system = system
        self.use_within_block_sep = use_within_block_sep
        self.disallow_pad_inside_block = disallow_pad_inside_block
        self.disallow_zero_at_block_start = disallow_zero_at_block_start
        self.constrain_to_valid_pst2 = constrain_to_valid_pst2
        self.diagnostic_rescore_permutations = bool(diagnostic_rescore_permutations)
        self.calibrator = calibrator
        self.abstention_calibrator = abstention_calibrator
        self.inference_cache = inference_cache
        self.source_name = str(source_name or "default")
        self._compiled_prefix_table: CompiledPrefixTable | None = None
        self.artifact_manifest: ArtifactManifest | None = None
        self.max_seq_len = 128

        # Manifest-first pre-inspection (sidecar JSON or explicitly provided ArtifactManifest)
        pre_manifest: ArtifactManifest | None = None
        if artifact_manifest is not None:
            pre_manifest = load_artifact_manifest(artifact_manifest, inspect_checkpoint=False)
            if pre_manifest is None:
                raise ArtifactManifestError(
                    f"Could not load ArtifactManifest from {artifact_manifest!r}."
                )
        elif not hf and not skip_load and self.system != "hisco":
            pre_manifest = load_artifact_manifest(name, inspect_checkpoint=False)

        # Named input/compatibility profile (manifest-first when caller did not override).
        if input_profile is not None:
            self.input_profile = get_input_profile(input_profile)
            if pre_manifest is not None and pre_manifest.input_profile != self.input_profile.name:
                raise ArtifactManifestError(
                    f"Artifact manifest input_profile={pre_manifest.input_profile!r} disagrees "
                    f"with requested input_profile={self.input_profile.name!r}."
                )
        elif pre_manifest is not None:
            self.input_profile = get_input_profile(pre_manifest.input_profile)
        else:
            self.input_profile = default_profile_for_system(self.system)

        if self.system == "hisco" and self.input_profile.system != "hisco":
            raise ValueError(
                f"Input profile '{self.input_profile.name}' is not valid for system='hisco'."
            )
        if self.system == "hisco" and no_signal_policy is not None and (
            no_signal_policy.system != "hisco" or no_signal_policy.emit_singleton_on_no_signal
        ):
            raise ValueError(
                "PST2 no-signal policy / singleton fallback MUST NOT be attached to a HISCO predictor."
            )
        self.no_signal_policy = no_signal_policy
        self.allowed_data_root = allowed_data_root
        self.pst2_lookup: PST2Lookup | None = None
        if pst2_lookup is not None:
            if self.system == "hisco":
                raise ValueError("pst2_lookup cannot be attached to a HISCO predictor.")
            if isinstance(pst2_lookup, PST2Lookup):
                self.pst2_lookup = _validate_pst2_lookup_for_profile(
                    pst2_lookup,
                    self.input_profile,
                    expected_sha256=expected_lookup_sha256,
                    allowed_data_root=allowed_data_root,
                )
            else:
                self.pst2_lookup = PST2Lookup.from_json_file(
                    pst2_lookup,
                    profile=self.input_profile,
                    expected_sha256=expected_lookup_sha256,
                    allowed_data_root=allowed_data_root,
                )

        if self.system == "hisco": # TODO: Handle other model specs
            # Formatter
            self.formatter = hisco_blocky5()
            self.slot_capacity = int(getattr(self.formatter, "max_num_codes", 5))

            # Get key
            self.key, self.key_desc = self._load_keys()

            # Length of codes
            self.code_len = 5
            self.weights_id = f"hf:{self.name}" if hf else str(self.name)

            # List of codes formatted to fit with the output from seq2seq/mix model
            self.codes_list = self._list_of_formatted_codes()
        else:
            if hf:
                raise ValueError("Hugging Face loading is only supported for the 'HISCO' system. Please set 'hf' to False and provide a local model name.")

            loaded_state = self._load_local_state(name)
            self._loaded_state = loaded_state

            # Manifest-first checkpoint metadata resolution (embedded or sidecar).
            manifest = pre_manifest or load_artifact_manifest(loaded_state, inspect_checkpoint=False)
            if manifest is not None:
                if input_profile is not None and manifest.input_profile != self.input_profile.name:
                    raise ArtifactManifestError(
                        f"Embedded artifact manifest input_profile={manifest.input_profile!r} disagrees "
                        f"with requested input_profile={self.input_profile.name!r}."
                    )
                self.input_profile = get_input_profile(manifest.input_profile)
                if target_cols is not None and len(target_cols) != manifest.slot_capacity:
                    raise ArtifactManifestError(
                        f"Requested len(target_cols)={len(target_cols)} disagrees with "
                        f"manifest slot_capacity={manifest.slot_capacity}."
                    )
                if expected_lookup_sha256 is not None and manifest.scheme_digest is not None:
                    if manifest.scheme_digest.lower() != expected_lookup_sha256.strip().lower():
                        raise ArtifactManifestError(
                            f"Manifest scheme_digest={manifest.scheme_digest} disagrees with "
                            f"expected_lookup_sha256={expected_lookup_sha256.strip().lower()}."
                        )
                if self.pst2_lookup is not None:
                    manifest.verify_against_lookup(
                        self.pst2_lookup,
                        require_digest=(manifest.input_profile == PST2_V2_PROFILE),
                        require_exact_label_set=(manifest.input_profile == PST2_V2_PROFILE),
                    )
                self.artifact_manifest = manifest
                self.use_within_block_sep = manifest.use_within_block_sep
                self.slot_capacity = int(manifest.slot_capacity)
                self.code_len = int(manifest.component_width)
                self.max_seq_len = int(manifest.max_input_length)
                self.key = manifest.index_to_label()
                self.key_desc = {k: "Not provided" for k in self.key.keys()}
                self.formatter = BlockyFormatter.from_manifest(manifest)
                if manifest.decoding_policy:
                    if not diagnostic_rescore_permutations:
                        self.diagnostic_rescore_permutations = bool(
                            manifest.decoding_policy.get("diagnostic_rescore_permutations", False)
                        )
                self.weights_id = manifest.weights_digest or (
                    compute_file_sha256(name) if os.path.isfile(str(name)) else str(name)
                )
            else:
                # Legacy compatibility path (no manifest): preserve archived key/chars loading
                # while resolving metadata structurally (never guessing by len(state_dict)).
                if "key" not in loaded_state.keys():
                    _require_pandas("loading legacy key.csv")
                    key_path = os.path.join(os.path.dirname(str(name)), "key.csv")
                    if self.input_profile.name == PST2_V2_PROFILE:
                        validate_no_occpast_occupational_path(key_path, role="key_csv")
                    key_loaded = pd.read_csv(key_path)
                    key_loaded = key_loaded.set_index("system_code")["code"].to_dict()
                else:
                    key_loaded = loaded_state["key"]
                self.key = {int(v): str(k) for k, v in key_loaded.items()}
                self.key_desc = {k: "Not provided" for k in self.key.keys()}

                key_val_tmp = list(self.key.values())
                if self.use_within_block_sep:
                    self.code_len = max([len(i.split(",")) for i in key_val_tmp])
                else:
                    self.code_len = max([len(i) for i in self.key.values()])

                default_slots = self.input_profile.default_slot_capacity
                resolved_target_cols = (
                    list(target_cols)
                    if target_cols is not None
                    else [f"{self.system}_{i}" for i in range(1, default_slots + 1)]
                )
                if len(resolved_target_cols) < 1 or len(resolved_target_cols) > HARD_MAX_PREDICTED_CODES:
                    raise ValueError(
                        f"target_cols length ({len(resolved_target_cols)}) must be within "
                        f"[1, {HARD_MAX_PREDICTED_CODES}]."
                    )
                if (
                    self.input_profile.name == PST2_V2_PROFILE
                    and len(resolved_target_cols) != HARD_MAX_PREDICTED_CODES
                ):
                    raise ValueError(
                        f"Profile '{PST2_V2_PROFILE}' requires exact slot_capacity="
                        f"{HARD_MAX_PREDICTED_CODES}, got {len(resolved_target_cols)} target_cols."
                    )
                self.slot_capacity = len(resolved_target_cols)

                if self.input_profile.name == PST2_V2_PROFILE:
                    self.formatter = construct_pst2_v2_formatter(
                        slot_capacity=self.slot_capacity,
                        block_size=max(self.code_len, CANONICAL_PST2_CODE_WIDTH),
                        target_cols=resolved_target_cols,
                        chars=loaded_state.get("chars"),
                    )
                    self.code_len = self.formatter.block_size
                elif "chars" in loaded_state.keys():
                    self.formatter = construct_general_purpose_formatter(
                        block_size=self.code_len,
                        target_cols=resolved_target_cols,
                        chars=loaded_state["chars"],
                        use_within_block_sep=self.use_within_block_sep,
                    )
                else:
                    self.formatter = construct_general_purpose_formatter(
                        block_size=self.code_len,
                        target_cols=resolved_target_cols,
                        use_within_block_sep=self.use_within_block_sep,
                    )

                # Verify optional pinned PST2 lookup compatibility against checkpoint state/keys.
                if self.pst2_lookup is not None:
                    ckpt_meta = {
                        "key": self.key,
                        "code_width": self.code_len,
                        "lookup_sha256": loaded_state.get("lookup_sha256") or loaded_state.get("scheme_digest"),
                        "input_profile": loaded_state.get("input_profile") or loaded_state.get("profile"),
                    }
                    self.pst2_lookup.verify_checkpoint_compatibility(ckpt_meta)

                if not self.use_within_block_sep:
                    if any("," in i for i in self.key.values()):
                        raise ValueError("The key contains ',' in some of the codes. Please set 'use_within_block_sep' to True")

                try:
                    self.artifact_manifest = resolve_checkpoint_artifact_metadata(
                        loaded_state,
                        input_profile=self.input_profile,
                        system=self.system,
                        target_cols=resolved_target_cols,
                        slot_capacity=self.slot_capacity,
                        component_width=self.code_len,
                        use_within_block_sep=self.use_within_block_sep,
                        label_map=self.key,
                        token_order=loaded_state.get("chars"),
                        scheme_digest=(
                            loaded_state.get("scheme_digest")
                            or loaded_state.get("lookup_sha256")
                            or (self.pst2_lookup.sha256 if self.pst2_lookup is not None else None)
                        ),
                        lookup=self.pst2_lookup,
                    )
                except (ArtifactManifestError, LegacyCheckpointMetadataError):
                    if self.input_profile.name == PST2_V2_PROFILE:
                        raise
                    self.artifact_manifest = None

                self.weights_id = (
                    compute_file_sha256(name) if os.path.isfile(str(name)) else str(name)
                )

            if descriptions is not None:
                if not all(i in descriptions.columns for i in ["system_code", "desc"]):
                    raise ValueError("The descriptions must contain the columns 'system_code' and 'desc'")
                desc_dict = descriptions.set_index("system_code")["desc"].to_dict()
                desc_dict = {str(k): str(v) for k, v in desc_dict.items()}
                self.key_desc = {k: desc_dict.get(self.key.get(k), "Not provided") for k in self.key.keys()}

            # List of codes formatted to fit with the output from seq2seq/mix model
            self.codes_list = self._list_of_formatted_codes()

        # Sanitize keys (system codes should be of self.code_len + int as keys)
        if self.use_within_block_sep:
            self.key = {int(k): str(v) for k, v in self.key.items()}
        else:
            self.key = {int(k): str(v).zfill(self.code_len) for k, v in self.key.items()}

        self.key_desc = {int(k): str(v) for k, v in self.key_desc.items()}

        # Verify optional calibrator binding against exact weights, decoder, and scheme.
        if self.calibrator is not None:
            scheme_dig = (
                self.pst2_lookup.sha256
                if self.pst2_lookup is not None
                else (self.artifact_manifest.scheme_digest if self.artifact_manifest is not None else None)
            )
            self.calibrator.binding.verify(
                expected_weights_digest=self.weights_id if self.artifact_manifest and self.artifact_manifest.weights_digest else None,
                expected_decoder_version=DECODER_VERSION,
                expected_scheme_digest=scheme_dig,
            )

        # Model and model type
        if skip_load:
            if model_type is None:
                raise ValueError('Must specify `model_type` if not loading weights')

            self.model_type = model_type
            self.model = self._initialize_model(model_type=model_type)
        else:
            if model_type is not None:
                warnings.warn('specified model_type, but discarding argument as model leading specified; model_type will be inferred')

            self.model, self.model_type = self._load_model(hf, force_download, baseline)

        # Prediction type
        self.prediction_type = None # Will be changed in any prediction

        # Promise for later initialization
        self.finetune_key = None

    def __repr__(self):
        return (
            f"OccCANINE("
            f"name='{self.name}', "
            f"device='{self.device}', "
            f"batch_size={self.batch_size}, "
            f"verbose={self.verbose}, "
            f"system='{self.system}', "
            f"model_type='{self.model_type}', "
            f"formatter='{self.formatter}')"
        )

    def __call__(self, occ1: str | list[str], *args, **kwargs):
        return self.predict(occ1, *args, **kwargs)

    def _load_keys(self, path: str | None = None) -> Tuple[Dict[float, str], Dict[float, str]]:

        if path is not None:
            key_df = pd.read_csv(path)

            # Test if the df contains the right columns
            if not all([i in key_df.columns for i in ['code', 'system_code', 'desc']]):
                raise ValueError("The key file does not contain the right columns. It must contain 'code', 'system_code' and 'desc'")

            # Produce the key and key_desc
            key = dict(zip(key_df.code, key_df.system_code))
            key_desc = dict(zip(key_df.code, key_df.desc))

        else:
            # Load and return both the key and key with descriptions
            key_df = DATASETS['keys']()

            key = dict(zip(key_df.code, key_df.hisco))
            key_desc = dict(zip(key_df.code, key_df.en_hisco_text))

        key = {str(k): str(v) for k, v in key.items()} # Invert key and cast to int / str
        key_desc = {str(k): str(v) for k, v in key_desc.items()} # Invert key and cast to int / str

        return key, key_desc

    def _list_of_formatted_codes(self, codes_list: list[str] | None = None):
        """
        Returns a list of formatted codes. According to the seq2seq formatter.
        
        This method handles both single codes (e.g., '12345') and multi-code 
        sequences (e.g., '12345&67890') by extracting the appropriate number 
        of tokens for each code in the sequence.
        """
        # Get codes
        if codes_list is None:
            codes = self.key.values()
            codes_list = list(codes)

        # Formatted list of codes
        codes_list = [str(i) for i in codes_list]
        if not self.use_within_block_sep: # This cleaning step inserts erroneous 0 in the codes if use_within_block_sep is True
            codes_list = [i.zfill(self.code_len) if len(i) == (self.code_len-1) else i for i in codes_list]
        codes_list = [i for i in codes_list if i != " " and i.lower() != "nan" and "TBD" not in i.upper()]
        
        # For each code string, determine how many codes it contains and extract
        # the appropriate number of tokens. Multi-code sequences (e.g., '12345&67890')
        # need more tokens than single codes.
        formatted_codes = []
        for code_str in codes_list:
            # Count number of codes in this string
            sep_value = getattr(self.formatter, 'sep_value', '')
            if sep_value:
                num_codes = len(code_str.split(sep_value))
            else:
                num_codes = 1
            
            # Calculate how many tokens to extract (code_len tokens per code)
            tokens_needed = num_codes * self.code_len
            
            # Transform and extract the appropriate number of tokens (skip BOS at index 0)
            transformed = self.formatter.transform_label(code_str)
            formatted_codes.append(transformed[1:1+tokens_needed])
        
        return formatted_codes

    def _initialize_model(
            self,
            model_type: ModelType,
            state_dict = None,
            baseline = False
            ) -> nn.Module:
        manifest = getattr(self, "artifact_manifest", None)
        arch = (manifest.architecture_profile if manifest is not None else {}) or {}
        use_enc_pad_mask = bool(arch.get("cross_attn_padding_mask", False))
        dec_ffn = arch.get("decoder_dim_feedforward", None)

        if model_type == 'flat':
            model = CANINEOccupationClassifier(
                model_domain="Multilingual_CANINE",
                n_classes = len(self.key), dropout_rate=0
                )

        elif model_type == 'seq2seq':
            model = Seq2SeqOccCANINE(
                model_domain='Multilingual_CANINE',
                num_classes=self.formatter.num_classes,
                decoder_dim_feedforward=dec_ffn,
                use_encoder_padding_mask=use_enc_pad_mask,
            )

        elif model_type == 'mix':
            model = Seq2SeqMixerOccCANINE(
                model_domain='Multilingual_CANINE',
                num_classes=self.formatter.num_classes,
                num_classes_flat = len(self.key),
                decoder_dim_feedforward=dec_ffn,
                use_encoder_padding_mask=use_enc_pad_mask,
                enable_abstention_head=bool(arch.get("has_abstention_head", False)),
                enable_count_head=bool(arch.get("has_count_head", False)),
                slot_capacity=self._get_slot_capacity(),
            )
        else:
            raise ValueError(f"Undefined 'model_type' {model_type} requested")

        # Load params to model if not baseline:
        if baseline: # Strange but ensures backwards compatibility
            state_dict = None
        if state_dict is not None:
            if isinstance(state_dict, Mapping) and "model" in state_dict:
                raw_weights = state_dict["model"]
            elif isinstance(state_dict, Mapping) and "model_state_dict" in state_dict:
                raw_weights = state_dict["model_state_dict"]
            else:
                raw_weights = state_dict
            if isinstance(raw_weights, Mapping) and any(
                isinstance(k, str) and k.startswith("module.") for k in raw_weights
            ):
                raw_weights = {
                    (k[len("module.") :] if isinstance(k, str) and k.startswith("module.") else k): v
                    for k, v in raw_weights.items()
                }
            model.load_state_dict(raw_weights)

        model.to(self.device)

        return model

    def _load_model(self, hf, force_download, baseline):
        # Load model from Hugging Face (only works for the old model))
        if hf:
            # Validate model name
            if self.name not in ["OccCANINE", "OccCANINE_s2s_mix", "OccCANINE_s2s"]:
                raise ValueError("Hugging Face loading is only supported for the 'OccCANINE', 'OccCANINE_s2s' and 'OccCANINE_s2s_mix' models.")

            # Load model based on name
            if self.name == "OccCANINE":
                model = CANINEOccupationClassifier_hub.from_pretrained(f"Christianvedel/{self.name}", force_download=force_download).to(self.device)
                model.to(self.device)
                model_type = "flat"

            elif self.name == "OccCANINE_s2s_mix":
                model = Seq2SeqMixerOccCANINE_hub.from_pretrained(f"Christianvedel/{self.name}", force_download=force_download).to(self.device)
                model.to(self.device)
                model_type = "mix"
            elif self.name == "OccCANINE_s2s":
                model = Seq2SeqOccCANINE_hub.from_pretrained(f"Christianvedel/{self.name}", force_download=force_download).to(self.device)
                model.to(self.device)
                model_type = "seq2seq"
            else:
                raise ValueError("Hugging Face loading is only supported for the 'OccCANINE', 'OccCANINE_s2s' and 'OccCANINE_s2s_mix' models.")


            return model, model_type

        # Load state
        model_path = f'{self.name}'
        loaded_state = getattr(self, "_loaded_state", None)
        if loaded_state is None:
            loaded_state = self._load_local_state(model_path)
        else:
            self._loaded_state = None

        # Determine model type
        model_type = self._derive_model_type(loaded_state)

        # Load depending on model type
        model = self._initialize_model(model_type=model_type, state_dict=loaded_state, baseline=baseline)

        return model, model_type

    def _load_local_state(self, model_path: str):
        _require_torch("_load_local_state")
        # Always load checkpoints on CPU first to avoid GPU OOM / device mismatches.
        try:
            return torch.load(model_path, weights_only=True, map_location="cpu")
        except Exception:
            return torch.load(model_path, weights_only=False, map_location="cpu")

    def _derive_model_type(self, loaded_state):
        """Derive model type manifest-first, falling back to structural parameter names (never dict length)."""
        manifest = getattr(self, "artifact_manifest", None)
        if manifest is not None and manifest.model_type:
            return manifest.model_type

        if isinstance(loaded_state, Mapping):
            inferred = infer_model_type_from_state(loaded_state)
            if inferred is not None:
                return inferred

        raise NotImplementedError("Model type could not be automatically identified")

    def _get_slot_capacity(self) -> int:
        cap = getattr(self, "slot_capacity", None)
        if cap is not None:
            resolved = int(cap)
        else:
            fmt = getattr(self, "formatter", None)
            if fmt is not None and getattr(fmt, "max_num_codes", None) is not None:
                resolved = int(fmt.max_num_codes)
            else:
                prof = getattr(self, "input_profile", None)
                if prof is not None:
                    resolved = int(prof.default_slot_capacity)
                else:
                    resolved = HARD_MAX_PREDICTED_CODES
        if resolved < 1 or resolved > HARD_MAX_PREDICTED_CODES:
            raise ValueError(
                f"Model slot_capacity={resolved} is out of valid range [1, {HARD_MAX_PREDICTED_CODES}]."
            )
        return resolved

    def get_compiled_prefix_table(
        self,
        *,
        formatter: Any | None = None,
        key_lookup: Mapping[Any, Any] | None = None,
    ) -> CompiledPrefixTable:
        """Compile & cache the legal prefix table (failing loudly on bad keys under ``pst2_v2``)."""
        validate_decode_mode(getattr(self, "valid_pst2_decode_mode", "trie"))
        fmt = formatter if formatter is not None else self.formatter
        if (
            getattr(self, "_compiled_prefix_table", None) is not None
            and formatter is None
            and key_lookup is None
        ):
            return self._compiled_prefix_table

        prof = getattr(self, "input_profile", default_profile_for_system(getattr(self, "system", "pst")))
        lookup = getattr(self, "pst2_lookup", None)
        if key_lookup is not None:
            source_codes: Any = key_lookup
        elif lookup is not None and prof.name == PST2_V2_PROFILE and not getattr(self, "key", None):
            source_codes = None
        else:
            source_codes = getattr(self, "key", None)

        table = build_prefix_table_for_predictor(
            source_codes,
            fmt,
            lookup=lookup,
            input_profile=prof,
        )
        if formatter is None and key_lookup is None:
            self._compiled_prefix_table = table
        return table

    def build_decoding_options(
        self,
        *,
        prediction_type: str,
        max_num_codes: int | None,
        diagnostic_rescore_permutations: bool,
    ) -> dict[str, Any]:
        eff_cap = validate_max_num_codes(max_num_codes, self._get_slot_capacity())
        return {
            "prediction_type": str(prediction_type),
            "slot_capacity": self._get_slot_capacity(),
            "max_num_codes": eff_cap,
            "constrain_to_valid_pst2": bool(getattr(self, "constrain_to_valid_pst2", True)),
            "valid_pst2_decode_mode": str(getattr(self, "valid_pst2_decode_mode", "trie")),
            "disallow_pad_inside_block": bool(getattr(self, "disallow_pad_inside_block", False)),
            "disallow_zero_at_block_start": bool(getattr(self, "disallow_zero_at_block_start", False)),
            "diagnostic_rescore_permutations": bool(diagnostic_rescore_permutations),
            "decoder_version": DECODER_VERSION,
        }

    def make_cache_key(
        self,
        lang: str,
        model_text: str,
        *,
        prediction_type: str = "greedy",
        max_num_codes: int | None = None,
        source_policy: SourcePolicy | None = None,
        lookup: PST2Lookup | None = None,
        diagnostic_rescore_permutations: bool = False,
        calibrator: SetCorrectnessCalibrator | None = None,
    ) -> str:
        """Build inference cache key for one normalized ``(lang, model_text)`` pair."""
        active_lookup = lookup if lookup is not None else getattr(self, "pst2_lookup", None)
        lookup_sha = active_lookup.sha256 if active_lookup is not None else (
            self.artifact_manifest.scheme_digest
            if getattr(self, "artifact_manifest", None) is not None
            else None
        )
        active_policy = source_policy if source_policy is not None else getattr(self, "no_signal_policy", None)
        policy_key = (
            active_policy.cache_key(scheme_digest=lookup_sha)
            if active_policy is not None
            else "none"
        )
        active_cal = calibrator if calibrator is not None else getattr(self, "calibrator", None)
        cal_ver = (
            active_cal.binding.calibrator_version
            if active_cal is not None
            else (
                self.artifact_manifest.calibration_version
                if getattr(self, "artifact_manifest", None) is not None
                else None
            )
        )
        weights_id = getattr(self, "weights_id", None) or str(getattr(self, "name", "unknown"))
        return build_inference_cache_key(
            weights_id=weights_id,
            input_profile=self.input_profile,
            source_policy_cache_key=policy_key,
            lookup_sha256=lookup_sha,
            decoding_options=self.build_decoding_options(
                prediction_type=prediction_type,
                max_num_codes=max_num_codes,
                diagnostic_rescore_permutations=diagnostic_rescore_permutations,
            ),
            lang=lang,
            model_text=model_text,
            calibration_version=cal_ver,
        )

    def predict(
            self,
            occ1: str | list[str],
            lang: str = "unk",
            what: str = "pred",
            threshold: float | None = None,
            behavior: BehaviorType = "good",
            prediction_type: PredType | None = None,
            k_pred: int = 5,
            deduplicate: bool = False,
            order_invariant_conf: bool | None = None,
            diagnostic_rescore_permutations: bool = False,
            debug: bool = False,
            disallow_pad_inside_block: bool | None = None,
            disallow_zero_at_block_start: bool | None = None,
            constrain_to_valid_pst2: bool | None = None,
            valid_pst2_decode_mode: str | None = None,
            max_num_codes: int | None = None,
            no_signal_policy: SourcePolicy | None = None,
            pst2_lookup: PST2Lookup | None = None,
            calibrator: SetCorrectnessCalibrator | None = None,
            abstention_calibrator: AbstentionCalibrator | None = None,
            inference_cache: BoundedInferenceCache | None = None,
            include_metadata: bool | None = None,
            source_name: str | None = None,
    ):
        """
        Makes predictions on a batch of occupational strings.

        Parameters:
        - occ1 (list or str): A list of occupational strings to predict.
        - lang (str or list, optional): The language(s) of the occupational strings. Defaults to "unk" (unknown).
        - what (str or int, optional): Specifies what to return. Options are "logits", "probs", "pred", "bin", "embeddings". Defaults to "pred".
        - threshold (float, optional): The prediction threshold for binary classification tasks. Defaults to 0.31. Which is generally optimal for F1.
        - behavior (str): Simple argument to set prediction arguments. Should prediction be "good" or "fast"? Defaults to "good".
        - prediction_type (str): Either 'flat', 'greedy', 'full', 'embeddings'. Overwrites 'behavior'.
        - k_pred (int): Maximum number of top-k candidates to keep (distinct from ``max_num_codes``).
        - deduplicate (bool): If True, deduplicate inputs before prediction, returning results for all original inputs.
        - diagnostic_rescore_permutations (bool): Opt-in diagnostic permutation rescoring (OFF by default).
        - order_invariant_conf (bool | None): Legacy alias for opt-in permutation rescoring (defaults to False).
        - max_num_codes (int | None): Optional slot cap validated in ``[1, self.slot_capacity]``.
        - calibrator (SetCorrectnessCalibrator | None): Optional whole-set correctness calibrator.
        - abstention_calibrator (AbstentionCalibrator | None): Optional N4 abstention calibrator.
        - inference_cache (BoundedInferenceCache | None): Optional bounded LRU / SQLite cache keyed by 7 dimensions.
        """
        # Store debug flag for use in other methods
        self._debug = debug
        if disallow_pad_inside_block is not None:
            self.disallow_pad_inside_block = disallow_pad_inside_block
        if disallow_zero_at_block_start is not None:
            self.disallow_zero_at_block_start = disallow_zero_at_block_start
        if constrain_to_valid_pst2 is not None:
            self.constrain_to_valid_pst2 = constrain_to_valid_pst2
        if valid_pst2_decode_mode is not None:
            self.valid_pst2_decode_mode = validate_decode_mode(valid_pst2_decode_mode)
        else:
            validate_decode_mode(getattr(self, "valid_pst2_decode_mode", "trie"))

        # Validate max_num_codes and k_pred strictly against artifact slot_capacity and hard max 5.
        slot_capacity = self._get_slot_capacity()
        eff_max_num_codes = validate_max_num_codes(max_num_codes, slot_capacity)
        k_pred = _validate_k_pred(k_pred, HARD_MAX_PREDICTED_CODES)

        # Exhaustive permutation rescoring is OFF by default (opt-in diagnostic only).
        effective_rescore = bool(
            diagnostic_rescore_permutations
            or getattr(self, "diagnostic_rescore_permutations", False)
            or (order_invariant_conf is True)
        )

        # Validate prediction arguments' compatibility
        prediction_type = self._validate_and_update_prediction_parameters(behavior, prediction_type)

        # Handle list vs str
        if isinstance(occ1, str):
            raw_occ1 = [occ1]
        else:
            raw_occ1 = list(occ1)

        # Handle lang as list or str
        if isinstance(lang, str):
            lang_list = [lang] * len(raw_occ1)
        else:
            lang_list = list(lang)
            if len(lang_list) != len(raw_occ1):
                raise ValueError("If lang is a list, it must have the same length as occ1.")

        active_policy = no_signal_policy if no_signal_policy is not None else getattr(self, "no_signal_policy", None)
        active_lookup = pst2_lookup if pst2_lookup is not None else getattr(self, "pst2_lookup", None)
        active_calibrator = calibrator if calibrator is not None else getattr(self, "calibrator", None)
        active_abstention = (
            abstention_calibrator
            if abstention_calibrator is not None
            else getattr(self, "abstention_calibrator", None)
        )
        active_cache = inference_cache if inference_cache is not None else getattr(self, "inference_cache", None)
        active_source = source_name if source_name is not None else getattr(self, "source_name", "default")
        attach_metadata = (
            bool(include_metadata)
            if include_metadata is not None
            else (self.input_profile.name == PST2_V2_PROFILE or active_calibrator is not None)
        )

        if self.system == "hisco" and active_policy is not None and (
            active_policy.system != "hisco" or active_policy.emit_singleton_on_no_signal
        ):
            raise ValueError(
                "PST2 no-signal policy / singleton fallback MUST NOT be applied to HISCO predictions."
            )
        if active_lookup is not None:
            if self.system == "hisco":
                raise ValueError("pst2_lookup MUST NOT be passed to HISCO predictions.")
            if isinstance(active_lookup, PST2Lookup):
                active_lookup = _validate_pst2_lookup_for_profile(
                    active_lookup,
                    self.input_profile,
                    allowed_data_root=getattr(self, "allowed_data_root", None),
                )
            else:
                active_lookup = PST2Lookup.from_json_file(
                    active_lookup,
                    profile=self.input_profile,
                    allowed_data_root=getattr(self, "allowed_data_root", None),
                )

        # Pre-encoder source-aware N1/N2 routing on RAW titles (PST2 only, never HISCO).
        if active_policy is not None and self.system != "hisco" and what == "pred":
            return self._predict_with_no_signal_routing(
                raw_occ1=raw_occ1,
                lang_list=lang_list,
                prediction_type=prediction_type,
                what=what,
                threshold=threshold,
                k_pred=k_pred,
                deduplicate=deduplicate,
                order_invariant_conf=effective_rescore,
                max_num_codes=eff_max_num_codes,
                policy=active_policy,
                lookup=active_lookup,
                calibrator=active_calibrator,
                abstention_calibrator=active_abstention,
                inference_cache=active_cache,
                include_metadata=attach_metadata,
                source_name=active_source,
            )

        # Clean string
        occ1_clean = self._prep_str(raw_occ1)
        occ1 = raw_occ1

        inverse_indices: list[int] | None = None
        if deduplicate or active_cache is not None:
            if self.input_profile.name == PST2_V2_PROFILE or active_cache is not None:
                # Lossless integer inverse-index deduplication (safe for literal [SEP]).
                pair_to_idx: dict[tuple[str, str], int] = {}
                unique_occ1: list[str] = []
                unique_lang: list[str] = []
                inverse_indices = []
                for text_val, lang_val in zip(occ1_clean, lang_list):
                    norm_l = normalize_language_tag(lang_val, fallback=self.input_profile.default_unk_lang)
                    pair = (text_val, norm_l)
                    if pair not in pair_to_idx:
                        pair_to_idx[pair] = len(unique_occ1)
                        unique_occ1.append(text_val)
                        unique_lang.append(norm_l)
                    inverse_indices.append(pair_to_idx[pair])
                df_in = None
                df_unique = None
                if self.verbose and deduplicate:
                    print(f"Deduplicated {len(occ1)} inputs to {len(unique_occ1)} unique pairs.")
            else:
                _require_pandas("legacy deduplicate")
                df_in = pd.DataFrame({
                    "occ1": occ1_clean,
                    "lang": lang_list
                })
                df_unique = df_in.drop_duplicates().reset_index(drop=True)
                unique_occ1 = df_unique["occ1"].tolist()
                unique_lang = df_unique["lang"].tolist()
                if self.verbose:
                    print(f"Deduplicated {len(occ1)} inputs to {df_unique.shape[0]} unique pairs.")
        else:
            df_in = None
            df_unique = None
            unique_occ1 = occ1_clean
            unique_lang = lang_list

        # Only override the threshold if the user did not specify one.
        if prediction_type in ['flat', 'full']:
            if what == 'probs':
                pass
            elif threshold is None:
                unique_lang_set = set(unique_lang)
                if len(unique_lang_set) > 1:
                    raise NotImplementedError("Language based thresholds for multiple languages. Instead you can run this separately for each language. Or use `prediction_type='flat'` which does not use thresholds.")
                threshold = THRESHOLD_LOOKUP.get(list(unique_lang_set)[0], 0.31)

        # Logits not available for seq2seq or mix models or full
        if what == "logits" and prediction_type in ['seq2seq', 'mix', 'full']:
            raise ValueError("Logits are not available for seq2seq or mix models or full prediction type. Use 'probs' or 'pred' instead.")

        # Handle embeddings as output - this should also modify the prediction_type
        if what == "embeddings":
            prediction_type = 'embeddings'

        # Timing
        start = time.time()

        # Optional 7-key inference cache for what == "pred"
        if active_cache is not None and what == "pred" and prediction_type in {"greedy", "flat", "full"}:
            _require_pandas("cached predict")
            cache_keys = [
                self.make_cache_key(
                    lng,
                    txt,
                    prediction_type=prediction_type,
                    max_num_codes=eff_max_num_codes,
                    source_policy=active_policy,
                    lookup=active_lookup,
                    diagnostic_rescore_permutations=effective_rescore,
                    calibrator=active_calibrator,
                )
                for txt, lng in zip(unique_occ1, unique_lang)
            ]
            cached_rows: list[dict[str, Any] | None] = [active_cache.get(ck) for ck in cache_keys]
            miss_indices = [i for i, val in enumerate(cached_rows) if val is None]

            if miss_indices:
                miss_texts = [unique_occ1[i] for i in miss_indices]
                miss_langs = [unique_lang[i] for i in miss_indices]
                miss_df = self._run_model_and_format(
                    texts=miss_texts,
                    langs=miss_langs,
                    prediction_type=prediction_type,
                    what=what,
                    threshold=threshold,
                    k_pred=k_pred,
                    rescore_permutations=effective_rescore,
                    max_num_codes=eff_max_num_codes,
                    calibrator=active_calibrator,
                    abstention_calibrator=active_abstention,
                    include_metadata=attach_metadata,
                    source_name=active_source,
                    lookup=active_lookup,
                )
                for pos, uidx in enumerate(miss_indices):
                    row_dict = miss_df.iloc[pos].to_dict()
                    active_cache.put(cache_keys[uidx], row_dict)
                    cached_rows[uidx] = row_dict

            result = pd.DataFrame([row for row in cached_rows if row is not None])
            if inverse_indices is not None:
                result = result.iloc[inverse_indices].reset_index(drop=True)
            end = time.time()
            if self.verbose:
                self._end_message(start, end, occ1)
            return result

        result = self._run_model_and_format(
            texts=unique_occ1,
            langs=unique_lang,
            prediction_type=prediction_type,
            what=what,
            threshold=threshold,
            k_pred=k_pred,
            rescore_permutations=effective_rescore,
            max_num_codes=eff_max_num_codes,
            calibrator=active_calibrator,
            abstention_calibrator=active_abstention,
            include_metadata=attach_metadata,
            source_name=active_source,
            lookup=active_lookup,
        )

        # If deduplicate, expand results to match original input order
        if deduplicate:
            if inverse_indices is not None:
                if pd is not None and isinstance(result, pd.DataFrame):
                    result = result.iloc[inverse_indices].reset_index(drop=True)
                elif isinstance(result, np.ndarray):
                    result = result[inverse_indices]
                else:
                    raise ValueError("Unsupported result type for deduplication. Only DataFrame and numpy array are supported.")
            elif pd is not None and isinstance(result, pd.DataFrame):
                df_pred = result.copy()
                df_pred["lang_tmp"] = df_pred["occ1"].apply(lambda x: x.split("[SEP]")[0])
                df_pred["occ1_tmp"] = df_pred["occ1"].apply(lambda x: x.split("[SEP]")[1])
                result = (
                    df_in
                    .merge(
                        df_pred,
                        left_on=["occ1", "lang"],
                        right_on=["occ1_tmp", "lang_tmp"],
                        how="left",
                        suffixes=("_tmp", None),
                    )
                    .drop(columns=["occ1_tmp", "lang_tmp"])
                )
            elif isinstance(result, np.ndarray):
                df_tmp = pd.DataFrame(result)
                n_preds = df_tmp.shape[1]
                df_tmp[["lang_tmp", "occ1_tmp"]] = (
                    pd.Series(unique_occ1)
                    .str
                    .split(r"\[SEP\]", n=1, expand=True)
                )
                df_merged = df_in.merge(
                    df_tmp,
                    left_on=["occ1", "lang"],
                    right_on=["occ1_tmp", "lang_tmp"],
                    how="left",
                )
                result = df_merged.iloc[:, 2:n_preds + 2].values
            else:
                raise ValueError("Unsupported result type for deduplication. Only DataFrame and numpy array are supported.")

            if result.shape[0] != len(occ1):
                raise ValueError("This should not happen. The number of rows in the result does not match the number of original inputs.")

        end = time.time()
        if self.verbose:
            self._end_message(start, end, occ1)
        return result

    def _run_model_and_format(
        self,
        *,
        texts: list[str],
        langs: list[str],
        prediction_type: PredType,
        what: str,
        threshold: float | None,
        k_pred: int,
        rescore_permutations: bool,
        max_num_codes: int,
        calibrator: SetCorrectnessCalibrator | None,
        abstention_calibrator: AbstentionCalibrator | None,
        include_metadata: bool,
        source_name: str,
        lookup: PST2Lookup | None,
    ):
        _require_torch("_run_model_and_format")
        dataset = OccDatasetV2FromAlreadyLoadedInputs(
            inputs=texts,
            lang=langs,
            fname_index=1,
            formatter=self.formatter,
            tokenizer=self.tokenizer,
            max_input_len=self.max_seq_len,
            training=False,
            input_profile=self.input_profile if self.input_profile.name == PST2_V2_PROFILE else None,
        )
        data_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        if prediction_type == "flat":
            out, out_type, inputs = self._predict_flat(data_loader, what)
        elif prediction_type == "greedy":
            out, out_type, inputs = self._predict_greedy(
                data_loader,
                order_invariant_conf=rescore_permutations,
                max_num_codes=max_num_codes,
            )
        elif prediction_type == "full":
            out, out_type, inputs = self._predict_full(data_loader)
        elif prediction_type == "embeddings":
            out, out_type, inputs = self._predict_embeddings(data_loader)
        else:
            raise ValueError(f"Unsupported prediction type {prediction_type}, must be one of {PredType}")

        return self._format(
            out,
            out_type,
            what,
            inputs,
            langs[0] if langs else "unk",
            threshold,
            k_pred,
            rescore_permutations,
            row_langs=langs,
            include_metadata=include_metadata,
            calibrator=calibrator,
            abstention_calibrator=abstention_calibrator,
            source_name=source_name,
            lookup=lookup,
        )

    def _predict_flat(self, data_loader, what = "pred"):
        """
        Makes predictions on a batch of occupational strings.

        Parameters:
        - data_loader (DataLoader)

        Returns:
        - Depends on the 'what' parameter. Can be logits, probabilities, predictions, a binary matrix, or a DataFrame containing the predicted classes and probabilities.
        """
        model = self.model.eval()

        # Setup
        verbose = self.verbose
        results = []
        inputs = []
        total_batches = len(data_loader)

        batch_time = Averager()
        batch_time_data = Averager()

        # Need to initialize first "end time", as this is
        # calculated at bottom of batch loop
        end = time.time()

        # Decoder based on model type
        if self.model_type == "mix":
            decoder = flat_decode_mixer
        elif self.model_type == "flat":
            decoder = flat_decode_flat_model
        else:
            raise TypeError(f"model_type: '{self.model_type}' does not work with the flat prediciton")

        for batch_idx, batch in enumerate(data_loader, start=1):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            batch_time_data.update(time.time() - end)

            with torch.no_grad():
                output = decoder(
                    model = model,
                    descr = input_ids,
                    input_attention_mask = attention_mask
                    )

            # Store input in its original string format
            inputs.extend(batch['occ1'])

            batch_time.update(time.time() - end)

            if batch_idx % 1 == 0 and verbose:
                print(f'\rFinished prediction for batch {batch_idx} of {total_batches}', end="", flush=True)

            end = time.time()

            batch_logits = output
            if what == "logits":
                results.append(batch_logits.cpu().numpy())
                continue

            batch_predicted_probs = torch.sigmoid(batch_logits).cpu().numpy()
            results.append(batch_predicted_probs)

        results = np.concatenate(results)

        out_type = 'probs'

        if what == "logits":
            out_type = 'logits' # Overwrite out_type if logits are requested            

        return results, out_type, inputs

    @_no_grad_decorator
    def _predict_greedy(self, data_loader, order_invariant_conf=False, max_num_codes: int | None = None):
        _require_torch("_predict_greedy")
        _require_pandas("_predict_greedy")
        model = self.model.eval()

        slot_capacity = self._get_slot_capacity()
        eff_max_num_codes = validate_max_num_codes(max_num_codes, slot_capacity)
        if self.constrain_to_valid_pst2:
            validate_decode_mode(self.valid_pst2_decode_mode)

        inputs = []
        preds_s2s_raw = []
        probs_s2s_raw = []
        row_scores: list[DecodedRowScore | None] = []
        flat_agreements: list[dict[str, Any] | None] = []
        if order_invariant_conf:
            order_inv_probs = []
        else:
            order_inv_probs = None

        batch_time = Averager()
        batch_time_data = Averager()
        end = time.time()

        if self.model_type == "mix":
            decoder = mixer_greedy_decode
            decoder_full = full_search_decoder_mixer_optimized
        elif self.model_type == "seq2seq":
            decoder = greedy_decode
            decoder_full = full_search_decoder_seq2seq_optimized
        else:
            raise TypeError(f"model_type: '{self.model_type}' does not work with the greedy prediction")

        verbose = self.verbose
        total_batches = len(data_loader)
        formatter = data_loader.dataset.formatter

        key_lookup = getattr(data_loader.dataset, "map_code_label", None)
        if key_lookup is None:
            key_lookup = {v: k for k, v in self.key.items()}

        prefix_table: CompiledPrefixTable | None = None
        if self.constrain_to_valid_pst2:
            prefix_table = self.get_compiled_prefix_table(
                formatter=formatter,
                key_lookup=key_lookup if key_lookup else None,
            )

        for batch_idx, batch in enumerate(data_loader, start=1):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            batch_time_data.update(time.time() - end)

            if prefix_table is not None:
                decode_kwargs: dict[str, Any] = {
                    "model": model,
                    "descr": input_ids,
                    "input_attention_mask": attention_mask,
                    "device": self.device,
                    "max_len": formatter.max_seq_len,
                    "start_symbol": BOS_IDX,
                    "pad_idx": PAD_IDX,
                    "block_size": formatter.block_size,
                    "max_num_codes": eff_max_num_codes,
                    "disallow_pad_inside_block": self.disallow_pad_inside_block,
                    "disallow_zero_at_block_start": self.disallow_zero_at_block_start,
                    "zero_idx": formatter.map_char_idx.get("0"),
                    "constrain_to_valid_blocks": True,
                    "prefix_table": prefix_table,
                    "slot_capacity": slot_capacity,
                    "return_details": True,
                }
                if self.model_type == "mix":
                    decode_kwargs["flat_index_to_code"] = self.key
                batch_result: DecodedBatchResult = decoder(**decode_kwargs)
                outputs_s2s = batch_result.sequences.cpu().numpy()
                probs_s2s = batch_result.token_probs.cpu().numpy()
                row_scores.extend(batch_result.scores)
                if batch_result.flat_agreement is not None:
                    flat_agreements.extend(batch_result.flat_agreement)
                else:
                    flat_agreements.extend([None] * len(outputs_s2s))
            else:
                outputs = decoder(
                    model=model,
                    descr=input_ids,
                    input_attention_mask=attention_mask,
                    device=self.device,
                    max_len=formatter.max_seq_len,
                    start_symbol=BOS_IDX,
                    pad_idx=PAD_IDX,
                    block_size=formatter.block_size,
                    max_num_codes=eff_max_num_codes,
                    disallow_pad_inside_block=self.disallow_pad_inside_block,
                    disallow_zero_at_block_start=self.disallow_zero_at_block_start,
                    zero_idx=formatter.map_char_idx.get("0"),
                    constrain_to_valid_blocks=False,
                    valid_block_token_ids=None,
                )
                outputs_s2s = outputs[0].cpu().numpy()
                probs_s2s = outputs[1].cpu().numpy()
                row_scores.extend([None] * len(outputs_s2s))
                flat_agreements.extend([None] * len(outputs_s2s))

            # Diagnostic opt-in permutation rescoring (OFF by default).
            if order_invariant_conf:
                outputs_mapped_to_label = [
                    formatter.clean_pred(seq_row, max_num_codes=eff_max_num_codes)
                    for seq_row in outputs_s2s
                ]
                codes_lists = [self._output_permutations(i) for i in outputs_mapped_to_label]
                order_inv_probs_batch = [0.0 for _ in range(len(outputs_s2s))]

                for i, codes_list in enumerate(codes_lists):
                    if len(codes_list) > 1:
                        codes_list_encoded = self._list_of_formatted_codes(codes_list=codes_list)
                        input_ids_i = input_ids[i].unsqueeze(0)
                        attention_mask_i = attention_mask[i].unsqueeze(0)
                        outputs_order_inv = decoder_full(
                            model=model,
                            descr=input_ids_i,
                            input_attention_mask=attention_mask_i,
                            device=self.device,
                            codes_list=codes_list_encoded,
                            start_symbol=BOS_IDX,
                            deduplicate=True,
                        )
                        order_inv_probs_batch[i] = float(outputs_order_inv.sum(axis=1).cpu().numpy()[0])
                order_inv_probs.append(order_inv_probs_batch)

            inputs.extend(batch["occ1"])
            preds_s2s_raw.append(outputs_s2s)
            probs_s2s_raw.append(probs_s2s)

            batch_time.update(time.time() - end)
            if batch_idx % 1 == 0 and verbose:
                print(f"\rFinished prediction for batch {batch_idx} of {total_batches}", end="", flush=True)
            end = time.time()

        preds_s2s_raw = np.concatenate(preds_s2s_raw)
        probs_s2s_raw = np.concatenate(probs_s2s_raw)
        if order_invariant_conf and order_inv_probs is not None:
            order_inv_probs_arr = np.concatenate(order_inv_probs)
        else:
            order_inv_probs_arr = None

        if getattr(self, "_debug", False):
            print("\n=== DEBUG: Multi-Occupation Diagnostic ===")
            print("Formatter config:")
            print(f"  - block_size: {formatter.block_size}")
            print(f"  - max_num_codes: {formatter.max_num_codes} (active cap: {eff_max_num_codes})")
            print(f"  - sep_value: {formatter.sep_value!r}")
            print(f"  - within_block_sep: {getattr(formatter, 'within_block_sep', None)!r}")
            print("\nRaw token sequences (first 3):")
            for i, raw_seq in enumerate(preds_s2s_raw[:3]):
                blocks = []
                for block_idx in range(eff_max_num_codes):
                    start_i = 1 + block_idx * formatter.block_size
                    end_i = start_i + formatter.block_size
                    block = raw_seq[start_i:end_i]
                    is_pad = (block == PAD_IDX).all()
                    blocks.append(f"Block{block_idx+1}: {'[PAD]' if is_pad else block.tolist()}")
                print(f"  Sample {i+1}: {' | '.join(blocks)}")
            print("==========================================\n")

        preds_s2s = [
            formatter.clean_pred(raw_seq, max_num_codes=eff_max_num_codes)
            for raw_seq in preds_s2s_raw
        ]

        data_dict: dict[str, Any] = {
            "input": inputs,
            "pred_s2s": preds_s2s,
            **{f"prob_s2s_{i}": probs_s2s_raw[:, i] for i in range(probs_s2s_raw.shape[1])},
        }
        if order_inv_probs_arr is not None:
            data_dict["order_inv_conf"] = order_inv_probs_arr

        preds = pd.DataFrame(data_dict)
        self._last_greedy_scores = row_scores
        self._last_flat_agreements = flat_agreements
        out_type = "greedy"
        return preds, out_type, inputs

    @_no_grad_decorator
    def _predict_full(self, data_loader):
        """
        This is the full prediction type. This takes all the codes in self.key and runs it through a seq2seq
        decoder. As such this in the order of 330 times slower than the typical the greedy decoder. But with
        the benefit that a probability of each code is returned.

        This rather larger increase in eval time is because the method requires, that we run all of the 1910
        HISCO codes through something akin to the greedy decoder. We achieve some speedup by only running the
        decoder on 5 digits.
        """
        model = self.model.eval()

        inputs = []

        batch_time = Averager()
        batch_time_data = Averager()

        # Need to initialize first "end time", as this is
        # calculated at bottom of batch loop
        end = time.time()

        # Decoder based on model type
        if self.model_type == "mix":
            decoder = full_search_decoder_mixer_optimized
        elif self.model_type == "seq2seq":
            decoder = full_search_decoder_seq2seq_optimized
        else:
            raise TypeError(f"model_type: '{self.model_type}' does not work with the greedy prediciton")

        # Setup
        verbose = self.verbose
        total_batches = len(data_loader)
        results = []

        for batch_idx, batch in enumerate(data_loader, start=1):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            batch_time_data.update(time.time() - end)

            output = decoder(
                model = model,
                descr = input_ids,
                input_attention_mask = attention_mask,
                device = self.device,
                codes_list = self.codes_list,
                start_symbol = BOS_IDX,
                )


            # Store input in its original string format
            inputs.extend(batch['occ1'])

            # Store predictions
            output_np = output.cpu().numpy()
            results.append(output_np)


            batch_time.update(time.time() - end)

            if batch_idx % 1 == 0 and verbose:
                print(f'\rFinished prediction for batch {batch_idx} of {total_batches}', end="", flush=True)

            end = time.time()

        results = np.concatenate(results)

        out_type = 'probs'

        return results, out_type, inputs
    
    @_no_grad_decorator
    def _predict_embeddings(self, data_loader):
        """
        Returns the output from the pooler layer of the model.
        """
        model = self.model.eval()

        # Setup
        verbose = self.verbose
        results = []
        inputs = []
        total_batches = len(data_loader)

        batch_time = Averager()
        batch_time_data = Averager()

        # Need to initialize first "end time", as this is
        # calculated at bottom of batch loop
        end = time.time()

        for batch_idx, batch in enumerate(data_loader, start=1):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            batch_time_data.update(time.time() - end)

            with torch.no_grad():
                output = self.model.encode(input_ids, attention_mask)

            # If mixer its a tuple and then it is the second element which is relevant
            if isinstance(output, tuple):
                output = output[1]

            # Store input in its original string format
            inputs.extend(batch['occ1'])

            batch_time.update(time.time() - end)

            if batch_idx % 1 == 0 and verbose:
                print(f'\rFinished prediction for batch {batch_idx} of {total_batches}', end="", flush=True)

            end = time.time()

            results.append(output.cpu().numpy())

        results = np.concatenate(results)

        out_type = 'emb'

        return results, out_type, inputs

    def _output_permutations(self, output):
        """Return deduplicated permutations of a multi-code prediction string (diagnostic only)."""
        sep_value = self.formatter.sep_value

        parts = output.split(sep_value) if sep_value else [output]
        if len(parts) <= 1:
            return [output]

        # Deduplicate permutations while preserving deterministic order.
        return list(dict.fromkeys(sep_value.join(perm) for perm in permutations(parts)))



    def _validate_and_update_prediction_parameters(self, behavior, prediction_type: PredType | None):
        """
        Wraps all the validation and updating of 'behavior' and 'prediction_type'
        and makes sure that they are compatible with 'self.model_type'

        Parameters:
        - behavior (str): Chosen behavior (see docstring of '.predict()')
        - prediction_type (str or None): Chosen prediction type (see docstring of '.predict()')

        Returns:
        - Possibly updated 'prediction_type'
        """

        # Validate 'behavior'
        test = behavior in ['good', 'fast']
        if not test:
            raise NotImplementedError(f"behavior: '{behavior}' is not implemented")

        # Validate 'behavior'
        test = self._behavior_compatible(behavior)

        if not test:
            raise NotImplementedError(f"behavior: '{behavior}' is not implemented for the loaded model, which has model type: '{self.model_type}'. Please specify different model in initialization or change 'behavior'.")

        # Set 'prediction_type' based on 'behavior'
        # If 'prediction_type' is not None then that prediction type overwrites
        if prediction_type is not None:
            pass # Change nothing
        else:
            if behavior == "fast":
                prediction_type = "flat"
            if behavior == "good":
                prediction_type = "greedy"

            if self.verbose:
                print(f"Based on behavior = '{behavior}', prediction_type was automatically set to '{prediction_type}'")

        # Validate 'prediction_type'
        test = prediction_type in ['flat', 'greedy', 'full']
        if not test:
            raise NotImplementedError(f"prediction_type: '{prediction_type}' is not implemented")

        # Validate prediction type is compatible with model type
        test = self._prediction_type_compatible(prediction_type)

        if not test:
            raise NotImplementedError(f"There is not implemented solution for handling: prediction_type: '{prediction_type}' togehter with model_type: '{self.model_type}'")

        self.prediction_type = prediction_type

        return prediction_type

    def _prediction_type_compatible(self, prediction_type: PredType):
        """
        Makes sure that the chosen combination of prediction type and model type
        are compatible

        Parameters:
        - prediction_type (str): Prediction type: 'flat', 'greedy', 'full'

        """
        if self.model_type == "mix":
            res = True # Then all prediction types are possible
        elif self.model_type == "seq2seq":
            if prediction_type in ['greedy', 'full']: # Valid types for seq2seq
                res = True
            else:
                res = False
        elif self.model_type == "flat":
            if prediction_type in ['flat']: # Valid types for flat
                res = True
            else:
                res = False
        else:
            raise NotImplementedError(
                """
                This should not be possible. You did something weird to end up here.
                An invalid 'prediction_type' was used but somehow passed the first
                check.
                """
                )

        return res

    def _behavior_compatible(self, behavior):
        """
        Makes sure that the chosen combination of prediction type and model type
        are compatible

        Parameters:
        - behavior (str): Behavior type: 'good' or 'fast'

        """
        if not behavior in ['good', 'fast']:
            raise NotImplementedError(
                """
                This should not be possible. You did something weird to end up here.
                An invalid 'behavior' was used but somehow passed the first
                check.
                """
                )

        if self.model_type == "mix":
            res = True # Then all prediction types are possible
        elif self.model_type == "seq2seq":
            if behavior in ['good']: # Valid types for seq2seq
                res = True
            else:
                res = False
        elif self.model_type == "flat":
            if behavior in ['fast']: # Valid types for flat
                res = True
            else:
                res = False
        else:
            raise NotImplementedError(
                """
                This should not be possible. You did something weird to end up here.
                An invalid 'behavior' was used but somehow passed the first
                check.
                """
                )

        return res

    def _predict_with_no_signal_routing(
            self,
            raw_occ1: list[object],
            lang_list: list[object],
            *,
            prediction_type: PredType,
            what: str,
            threshold: float | None,
            k_pred: int,
            deduplicate: bool,
            order_invariant_conf: bool,
            max_num_codes: int | None,
            policy: SourcePolicy,
            lookup: PST2Lookup | None,
            calibrator: SetCorrectnessCalibrator | None = None,
            abstention_calibrator: AbstentionCalibrator | None = None,
            inference_cache: BoundedInferenceCache | None = None,
            include_metadata: bool = True,
            source_name: str = "default",
    ):
        """Screen RAW inputs before encoding, skip encoder on non-usable rows, and scatter losslessly."""
        _require_pandas("_predict_with_no_signal_routing")
        eff_max_num_codes = validate_max_num_codes(max_num_codes, self._get_slot_capacity())
        decisions: list[NoSignalDecision] = screen_batch(
            raw_occ1,
            policy=policy,
            lookup=lookup,
        )

        prepared_rows = [
            build_model_input(
                d.resolved_text if d.resolved_text is not None else raw_val,
                lang_val,
                profile=self.input_profile,
                tokenizer=getattr(self, "tokenizer", None),
                max_input_len=self.max_seq_len,
            )
            for raw_val, lang_val, d in zip(raw_occ1, lang_list, decisions)
        ]

        usable_row_indices = [idx for idx, d in enumerate(decisions) if not d.skip_encoder]
        usable_df: pd.DataFrame | None = None

        if usable_row_indices:
            usable_texts = [prepared_rows[i].normalized_text for i in usable_row_indices]
            usable_langs = [prepared_rows[i].normalized_lang for i in usable_row_indices]

            # Deduplicate usable rows losslessly via integer inverse index.
            if deduplicate or inference_cache is not None:
                pair_to_uidx: dict[tuple[str, str], int] = {}
                unique_texts: list[str] = []
                unique_langs: list[str] = []
                inv_idx: list[int] = []
                for txt, lng in zip(usable_texts, usable_langs):
                    pair = (txt, lng)
                    if pair not in pair_to_uidx:
                        pair_to_uidx[pair] = len(unique_texts)
                        unique_texts.append(txt)
                        unique_langs.append(lng)
                    inv_idx.append(pair_to_uidx[pair])
            else:
                unique_texts = usable_texts
                unique_langs = usable_langs
                inv_idx = list(range(len(usable_texts)))

            eff_threshold = threshold
            if prediction_type in ["flat", "full"] and eff_threshold is None:
                unique_lang_set = set(unique_langs)
                if len(unique_lang_set) > 1:
                    raise NotImplementedError(
                        "Language based thresholds for multiple languages. Instead you can run this separately for each language."
                    )
                eff_threshold = THRESHOLD_LOOKUP.get(list(unique_lang_set)[0], 0.31)

            if inference_cache is not None:
                cache_keys = [
                    self.make_cache_key(
                        lng,
                        txt,
                        prediction_type=prediction_type,
                        max_num_codes=eff_max_num_codes,
                        source_policy=policy,
                        lookup=lookup,
                        diagnostic_rescore_permutations=order_invariant_conf,
                        calibrator=calibrator,
                    )
                    for txt, lng in zip(unique_texts, unique_langs)
                ]
                cached_rows: list[dict[str, Any] | None] = [inference_cache.get(ck) for ck in cache_keys]
                miss_indices = [i for i, val in enumerate(cached_rows) if val is None]
                if miss_indices:
                    miss_df = self._run_model_and_format(
                        texts=[unique_texts[i] for i in miss_indices],
                        langs=[unique_langs[i] for i in miss_indices],
                        prediction_type=prediction_type,
                        what=what,
                        threshold=eff_threshold,
                        k_pred=k_pred,
                        rescore_permutations=order_invariant_conf,
                        max_num_codes=eff_max_num_codes,
                        calibrator=calibrator,
                        abstention_calibrator=abstention_calibrator,
                        include_metadata=include_metadata,
                        source_name=source_name,
                        lookup=lookup,
                    )
                    for pos, uidx in enumerate(miss_indices):
                        row_d = miss_df.iloc[pos].to_dict()
                        inference_cache.put(cache_keys[uidx], row_d)
                        cached_rows[uidx] = row_d
                formatted_unique = pd.DataFrame([row for row in cached_rows if row is not None])
            else:
                formatted_unique = self._run_model_and_format(
                    texts=unique_texts,
                    langs=unique_langs,
                    prediction_type=prediction_type,
                    what=what,
                    threshold=eff_threshold,
                    k_pred=k_pred,
                    rescore_permutations=order_invariant_conf,
                    max_num_codes=eff_max_num_codes,
                    calibrator=calibrator,
                    abstention_calibrator=abstention_calibrator,
                    include_metadata=include_metadata,
                    source_name=source_name,
                    lookup=lookup,
                )

            usable_df = formatted_unique.iloc[inv_idx].reset_index(drop=True)

        # Build full output table preserving exact input count and order (zero dropped rows).
        if usable_df is not None:
            base_columns = list(usable_df.columns)
        else:
            base_columns = ["occ1", f"{self.system}_1", "desc_1", "conf"]

        max_decision_codes = max((len(d.codes) for d in decisions), default=0)
        for slot_i in range(1, max_decision_codes + 1):
            code_col = f"{self.system}_{slot_i}"
            desc_col = f"desc_{slot_i}"
            if code_col not in base_columns:
                base_columns.append(code_col)
            if desc_col not in base_columns:
                base_columns.append(desc_col)
        if "conf" not in base_columns:
            base_columns.append("conf")

        usable_pos_map = {orig_idx: pos for pos, orig_idx in enumerate(usable_row_indices)}
        assembled_rows: list[dict] = []

        for row_idx, (decision, prep) in enumerate(zip(decisions, prepared_rows)):
            if row_idx in usable_pos_map and usable_df is not None:
                row_dict = usable_df.iloc[usable_pos_map[row_idx]].to_dict()
                row_dict["occ1"] = prep.model_input
                pred_codes: list[str] = []
                pred_uris: list[str] = []
                unmapped_codes: list[str] = []
                slot_idx = 1
                while f"{self.system}_{slot_idx}" in row_dict:
                    val = row_dict[f"{self.system}_{slot_idx}"]
                    if val is not None and not (isinstance(val, float) and np.isnan(val)):
                        val_str = str(val).strip()
                        if val_str and val_str.lower() != "nan" and val_str != "0":
                            if slot_idx > eff_max_num_codes or slot_idx > HARD_MAX_PREDICTED_CODES:
                                raise ValueError(
                                    f"Predicted slot {self.system}_{slot_idx}={val_str!r} exceeds "
                                    f"max_num_codes={eff_max_num_codes} (hard max {HARD_MAX_PREDICTED_CODES})."
                                )
                            if lookup is not None:
                                rec = lookup.resolve_machine_code(val_str)
                                if rec is not None:
                                    pred_codes.append(rec.exact_code)
                                    pred_uris.append(rec.curie)
                                else:
                                    pred_codes.append(val_str)
                                    unmapped_codes.append(val_str)
                            else:
                                pred_codes.append(val_str)
                    slot_idx += 1

                method = (
                    "source_dictionary+model"
                    if decision.decision_method == "source_dictionary"
                    else "model"
                )
                row_dict.update(
                    {
                        "occ1_raw": decision.raw_text,
                        "input_status": decision.input_status,
                        "reason": decision.reason,
                        "decision_method": method,
                        "policy_version": decision.policy_version,
                        "scheme_digest": decision.scheme_digest,
                        "learned_score": None,
                        "codes": pred_codes,
                        "uris": pred_uris,
                        "is_overlength": prep.is_overlength,
                        "truncated_token_count": prep.truncated_token_count,
                    }
                )
                if include_metadata and (prep.is_overlength or unmapped_codes):
                    existing_reasons = []
                    if isinstance(row_dict.get("review_reasons"), str):
                        try:
                            existing_reasons = list(json.loads(row_dict["review_reasons"]))
                        except json.JSONDecodeError:
                            existing_reasons = []
                    if prep.is_overlength and "truncated_input" not in existing_reasons:
                        existing_reasons.append("truncated_input")
                    if unmapped_codes and "incomplete_uri_mapping" not in existing_reasons:
                        existing_reasons.append("incomplete_uri_mapping")
                    row_dict["review_reasons"] = json.dumps(existing_reasons, ensure_ascii=False)
                    if unmapped_codes:
                        row_dict["review_status"] = "incomplete_uri_mapping"
                    elif prep.is_overlength and row_dict.get("review_status") in {None, "accepted"}:
                        row_dict["review_status"] = "review"
            else:
                row_dict = {col: np.nan for col in base_columns}
                row_dict["occ1"] = prep.model_input
                # Never fabricate model confidence for rule-routed outcomes.
                row_dict["conf"] = np.nan
                for slot_i, code_val in enumerate(decision.codes, start=1):
                    row_dict[f"{self.system}_{slot_i}"] = code_val
                    if lookup is not None and slot_i - 1 < len(decision.uris):
                        rec = lookup.resolve_uuid(decision.uris[slot_i - 1])
                        row_dict[f"desc_{slot_i}"] = rec.name if rec is not None else "Rule routed"
                    else:
                        row_dict[f"desc_{slot_i}"] = "Rule routed"
                row_dict.update(
                    {
                        "occ1_raw": decision.raw_text,
                        "input_status": decision.input_status,
                        "reason": decision.reason,
                        "decision_method": decision.decision_method,
                        "policy_version": decision.policy_version,
                        "scheme_digest": decision.scheme_digest,
                        "learned_score": None,
                        "codes": list(decision.codes),
                        "uris": list(decision.uris),
                        "is_overlength": prep.is_overlength,
                        "truncated_token_count": prep.truncated_token_count,
                    }
                )
                if include_metadata:
                    row_dict.update(
                        build_prediction_metadata_record(
                            score=None,
                            is_truncated=prep.is_overlength,
                            truncated_token_count=prep.truncated_token_count,
                            lang=prep.normalized_lang,
                            source=source_name,
                            input_status=decision.input_status,
                            input_reason=decision.reason,
                        )
                    )
            assembled_rows.append(row_dict)

        return pd.DataFrame(assembled_rows)

    def _prep_str(self, occ1):
        """
        Prepares occupational strings into a format suitable for model input.

        For ``pst2_v2`` profile: uses the shared punctuation-preserving NFC +
        whitespace normalization (preserving case, diacritics, punctuation,
        non-Latin scripts, and literal ``NA``).
        For legacy profiles: retains existing lowercase + unidecode behavior.
        """
        if self.input_profile.name == PST2_V2_PROFILE:
            return [normalize_input_text(occ, profile=self.input_profile) for occ in occ1]

        occ1 = [str(occ) for occ in occ1]
        occ1 = [occ.lower() for occ in occ1]
        occ1 = [unidecode(occ) for occ in occ1]

        return occ1

    def _end_message(self, start, end, inputs):
        dif_time = end - start
        m, s = divmod(dif_time, 60)
        h, m = divmod(m, 60)

        try:
            # Assuming occ1 is a DataFrame
            nobs = inputs.shape[0]
        except AttributeError:
            # Fallback if occ1 does not have a .shape attribute, use len() instead
            nobs = len(inputs)

        print(f"\nProduced {self.system} codes for {nobs} observations in {h:.0f} hours, {m:.0f} minutes and {s:.3f} seconds.")

        saved_time = nobs * 10 - dif_time
        m, s = divmod(saved_time, 60)
        h, m = divmod(m, 60)

        print("Estimated hours saved compared to human labeller (assuming 10 seconds per label):")
        print(f" ---> {h:.0f} hours, {m:.0f} minutes and {s:.0f} seconds")

    def citation(self, BibTex = False):
        if BibTex:
            print("@article{dahl2024breakinghisco,")
            print("  title={Breaking the HISCO Barrier: Automatic Occupational Standardization with OccCANINE},")
            print("  author={Christian Møller Dahl and Torben Johansen and Christian Vedel},")
            print("  year={2024}")
            print("  eprint={2402.13604},")
            print("  archivePrefix={arXiv},")
            print("  primaryClass={cs.CL},")
            print("  url={https://arxiv.org/abs/2402.13604},")
            print("}")
        else:
            print("Dahl, C. M., Johansen, T., & Vedel, C. (2024). Breaking the HISCO Barrier: Automatic Occupational Standardization with OccCANINE. arXiv preprint arXiv:2402.13604.")
            print("URL: https://arxiv.org/abs/2402.13604")
            print("")
            print("(You can get a BibTex citation by calling 'mod.citation(BibTex = True)')")

    def _format(
            self,
            out,
            out_type: str,
            what: str,
            inputs,
            lang: str,
            threshold: float,
            k_pred: int,
            order_invariant_conf: bool = False,
            *,
            row_langs: list[str] | None = None,
            include_metadata: bool = False,
            calibrator: SetCorrectnessCalibrator | None = None,
            abstention_calibrator: AbstentionCalibrator | None = None,
            source_name: str = "default",
            lookup: PST2Lookup | None = None,
    ):
        """
        Formats preditions based on out, out_type and 'what'

        Parameters:
        - out: Model output
        - out_type: What is the output type? "greedy" or "probs"
        - what (str or int, optional): Specifies what to return. Options are "probs", "pred", "bin", or an integer [n] to return top [n] predictions. Defaults to "pred".
        - inputs (list): The original occupational strings used for prediction.
        - threshold (float): threshold to use (only relevant if out_type == "probs")
        - k_pred (int): Maximum number of predicted occupational codes to keep
        - order_invariant_conf (bool): If True an order invariant confidence is computed.

        Returns:
        - Depends on the 'what' parameter.
        """

        if out_type == "probs":
            k_pred = _validate_k_pred(k_pred, HARD_MAX_PREDICTED_CODES)

            if what == "probs":
                # Unnest
                res = np.vstack(out)

                # Validate shape
                assert res.shape[0] == len(inputs), "N rows in inputs should equal N rows in output"
                assert res.shape[1] == len(self.key), "N cols should equal number of entries in self.key"

            elif what == "pred":
                res = []
                for row in out:
                    topk_indices = np.argsort(row)[-k_pred:][::-1]
                    row = [[self.key[i], row[i], self.key_desc[i]] for i in topk_indices]
                    row = [item for sublist in row for item in sublist] # Flatten list
                    res.append(row)

                column_names = []
                for i in range(1, k_pred+1):
                    column_names.extend([f'{self.system}_{i}', f'prob_{i}', f'desc_{i}'])

                res = pd.DataFrame(res, columns=column_names)

                # Vectorized operation to mask predictions below the threshold
                for j in range(1, k_pred + 1):
                    prob_column = f"prob_{j}"
                    mask = res[prob_column] <= threshold
                    res.loc[mask, [f"{self.system}_{j}", f"desc_{j}", f"prob_{j}"]] = [float("NaN"), "No pred", float("NaN")]

                # First, ensure "hisco_1" is of type string to avoid mixing data types
                res[f"{self.system}_1"] = res[f"{self.system}_1"].astype(str)

                res.insert(0, 'occ1', inputs)

            elif what == "bin":
                # Unnest
                res = np.vstack(out)

                # Validate shape
                assert res.shape[0] == len(inputs), "N rows in inputs should equal N rows in output"
                assert res.shape[1] == len(self.key), "N cols should equal number of entries in self.key"
                # Create matrix of zeros
                res = np.zeros((len(inputs), len(self.key)))
                for i, row in enumerate(out):
                    topk_indices = np.argsort(row)[-k_pred:][::-1]
                    for j in topk_indices:
                        if row[j] >= threshold:
                            res[i, j] = 1
                res = pd.DataFrame(res, columns=[f"{self.system}_{self.key[i]}" for i in range(len(self.key))])

            else:
                raise ValueError(f"'what' ('{what}') did not match any output for 'out_type' ('{out_type}')")

        elif out_type == "greedy":
            if what == "probs":
                raise ValueError("Probs cannot be computed for 'greedy' prediction_type. Use 'full' prediction_type instead")

            elif what in ["pred", "bin"]:
                # Debug: print raw model outputs if debug flag is set
                if getattr(self, '_debug', False):
                    print("\n=== DEBUG: Raw Model Outputs ===")
                    print(f"Raw pred_s2s (first 10):\n{out.pred_s2s.head(10).tolist()}")
                    print(f"Formatter sep_value: {self.formatter.sep_value!r}")
                    print("================================\n")
                
                sepperate_preds = [self._split_str_s2s(i) for i in out.pred_s2s]
                max_elements = max(len(item) if isinstance(item, list) else 1 for item in sepperate_preds)
                if max_elements > HARD_MAX_PREDICTED_CODES:
                    raise ValueError(
                        f"Greedy decoder produced {max_elements} code slots, exceeding hard maximum "
                        f"{HARD_MAX_PREDICTED_CODES}."
                    )

                # Create an empty list to store the processed data
                processed_data = []

                # Process the data
                for item in sepperate_preds:
                    if isinstance(item, list):
                        # If the item is a list, unpack its elements and pad with NaN if necessary
                        processed_data.append(item + [np.nan] * (max_elements - len(item)))
                    else:
                        # If the item is not a list, append it with NaN for the remaining columns
                        processed_data.append([item] + [np.nan] * (max_elements - 1))

                # Invert key
                inv_key = dict(map(reversed, self.key.items()))

                if what == "bin":
                    # Create a binary matrix
                    res_bin = np.zeros((len(inputs), len(self.key)))
                    # Iterate through the processed data and fill the binary matrix
                    for i, item in enumerate(processed_data):
                        for sub_item in item:
                            # Normalize the code to match the key format (strips trailing zeros for PST)
                            if isinstance(sub_item, str):
                                normalized = self._normalize_code_for_lookup(sub_item, inv_key)
                                if normalized in inv_key:
                                    res_bin[i, inv_key[normalized]] = 1
                            elif sub_item in inv_key:
                                res_bin[i, inv_key[sub_item]] = 1

                    res = res_bin
                    res = pd.DataFrame(res, columns=[f"{self.system}_{self.key[i]}" for i in range(len(self.key))])

                elif what == "pred":

                    res = []
                    # Insert description
                    for item in processed_data:
                        codes = []
                        for sub_item in item:
                            # Handle np.nan and other invalid values properly
                            if isinstance(sub_item, float) and np.isnan(sub_item):
                                codes.append('unan')  # Mark as unknown/nan
                            elif str(sub_item).strip() == '' or str(sub_item).strip() == '0':
                                # Empty string or "0" should be treated as nan
                                codes.append('unan')
                            else:
                                # Normalize the code to match the key format (strips trailing zeros for PST)
                                normalized = self._normalize_code_for_lookup(str(sub_item), inv_key)
                                if normalized in inv_key:
                                    codes.append(inv_key[normalized])
                                else:
                                    codes.append(f'u{sub_item}')  # Add 'u' to ensure being able to pick it up in cleaning below

                        # Build result row: for known codes, use key and description; for unknown, show the raw code
                        row = []
                        for code_idx in codes:
                            if code_idx in self.key:
                                row.append([self.key[code_idx], self.key_desc[code_idx]])
                            elif isinstance(code_idx, str) and code_idx.startswith('u'):
                                row.append([code_idx[1:], "Unknown code"])  # Strip 'u' prefix and mark as unknown
                            else:
                                row.append([np.nan, "Unknown code"])
                        row = [item for sublist in row for item in sublist]  # Flatten list
                        res.append(row)

                    column_names = []
                    for i in range(1, max_elements + 1):
                        column_names.extend([f'{self.system}_{i}', f'desc_{i}'])

                    # Create the DataFrame
                    res = pd.DataFrame(res, columns=column_names)

                    # Identify columns starting with 'prob_s2s_'
                    prob_cols = [col for col in out.columns if col.startswith('prob_s2s_')]

                    # Multiply these columns row-wise (legacy conf column preserved)
                    res['conf'] = out[prob_cols].prod(axis=1)
                    if order_invariant_conf and 'order_inv_conf' in out.columns:
                        order_inv_conf = out.order_inv_conf.fillna(0)
                        res['conf'] = np.where(order_inv_conf > 0, order_inv_conf, res['conf'])

                    # Add input
                    res.insert(0, 'occ1', out.input)

                    # Attach log-space scoring / flat-head agreement / cap-hit / calibration / review
                    # metadata cleanly under pst2_v2 or when explicitly requested, keeping all
                    # legacy DataFrame columns intact.
                    scores = getattr(self, "_last_greedy_scores", None)
                    flat_ags = getattr(self, "_last_flat_agreements", None)
                    if include_metadata and scores is not None and len(scores) == len(res):
                        meta_rows = []
                        langs_seq = row_langs if row_langs is not None and len(row_langs) == len(res) else [lang] * len(res)
                        for idx_r in range(len(res)):
                            sc = scores[idx_r]
                            fag = flat_ags[idx_r] if flat_ags is not None and idx_r < len(flat_ags) else None
                            # Check for unmapped / duplicate / invalid codes
                            unmapped: list[str] = []
                            seen_codes: set[str] = set()
                            has_dup = False
                            is_invalid = False
                            for slot_i in range(1, max_elements + 1):
                                cval = res.iloc[idx_r][f"{self.system}_{slot_i}"]
                                if isinstance(cval, float) and np.isnan(cval):
                                    continue
                                cstr = str(cval).strip()
                                if not cstr:
                                    continue
                                if cstr in seen_codes:
                                    has_dup = True
                                seen_codes.add(cstr)
                                if res.iloc[idx_r][f"desc_{slot_i}"] == "Unknown code":
                                    is_invalid = True
                                if lookup is not None and lookup.resolve_machine_code(cstr) is None:
                                    unmapped.append(cstr)
                            meta_rows.append(
                                build_prediction_metadata_record(
                                    score=sc,
                                    flat_agreement=fag,
                                    lang=langs_seq[idx_r],
                                    source=source_name,
                                    is_invalid_prediction=is_invalid,
                                    has_duplicate_codes=has_dup,
                                    unmapped_codes=unmapped,
                                    calibrator=calibrator,
                                    abstention_calibrator=abstention_calibrator,
                                )
                            )
                        meta_df = pd.DataFrame(meta_rows)
                        for col_name in meta_df.columns:
                            res[col_name] = meta_df[col_name].values

                return res

        elif what == "embeddings":
            res = out
            # Make into pandas DataFrame
            res = pd.DataFrame(res)
            
            # Add input
            res.insert(0, 'occ1', inputs)

        elif what == "logits":
            if out_type == "logits":
                res = out
                # Make into pandas DataFrame
                res = pd.DataFrame(res)

                # Add input
                res.insert(0, 'occ1', inputs)
            else:
                raise ValueError(f"'what' ('{what}') did not match any output for 'out_type' ('{out_type}')")

        else:
            raise ValueError(f"'what' ('{what}') did not match any output for 'out_type' ('{out_type}')")

        return res

    def _split_str_s2s(self, pred: str, symbol: str | None = None):
        """
        Splits predicted str if necessary.
        
        Uses the formatter's sep_value by default to handle multiple occupational codes.
        """
        if symbol is None:
            symbol = self.formatter.sep_value
        
        if symbol and symbol in pred:
            pred = pred.split(symbol)

        return pred

    def _normalize_code_for_lookup(self, code: str, inv_key: dict | None = None) -> str:
        """
        Normalize a predicted code to match the format used in self.key.
        
        For systems with within_block_sep (like PST), this strips trailing ',0' 
        parts from codes to match the key format. For example, '1,5,6,1,11,0,0,0' 
        becomes '1,5,6,1,11' if the key stores codes without trailing zeros.
        
        For systems without within_block_sep (like HISCO), this returns the code unchanged.
        
        Parameters:
        - code: The code string to normalize
        - inv_key: Optional inverted key dictionary (values -> keys). If not provided, 
                   it will be computed from self.key. For better performance when processing
                   many codes, compute inv_key once and pass it to each call.
        """
        if not self.use_within_block_sep:
            return code
        
        if inv_key is None:
            inv_key = dict(map(reversed, self.key.items()))

        # PST2 v2 canonical path: exact canonical machine code lookup, NO trailing-zero guessing.
        if not self.input_profile.allow_trailing_zero_strip:
            if code in inv_key:
                return code
            target_width = self.input_profile.canonical_code_width or CANONICAL_PST2_CODE_WIDTH
            try:
                canonical = canonicalize_pst2_code(code, width=target_width, allow_shorter_than_8=False)
            except LookupValidationError:
                return code
            if canonical in inv_key:
                return canonical
            return code

        # Legacy compatibility path: progressively strip trailing ',0' parts if needed.
        if code in inv_key:
            return code
        
        parts = code.split(',')
        while len(parts) > 1 and parts[-1] == '0':
            parts = parts[:-1]
            normalized = ','.join(parts)
            if normalized in inv_key:
                return normalized
        
        # Return original if no match found
        return code

    def finetune(
            self,
            dataset: str | os.PathLike | pd.DataFrame,
            save_path: str | os.PathLike,
            input_col: str,  
            language: str,
            language_col: str | None,
            target_cols: list[str] | None = None,
            save_interval: int = 1000,
            log_interval: int = 10,
            eval_interval: int = 100,
            drop_bad_labels: bool = False,
            allow_codes_shorter_than_block_size: bool = True,
            share_val: float = 0.1,
            learning_rate: float = 2e-05,
            num_epochs: int = 3,
            warmup_pct: float = 0.05,
            seq2seq_weight: float = 0.1,
            freeze_encoder: bool = True,
            num_workers: int = 0,
            prefetch_factor: int | None = None,
            pin_memory: bool = False,
            persistent_workers: bool = False,
            use_amp: bool = False,
            ):
        
        """
        Finetunes the OccCANINE model on a given dataset.
        Parameters:
        - dataset (str or pd.DataFrame): Path to the dataset file or a pandas DataFrame containing the data. If pd.DataFrame, make sure all columns are strings.
        - save_path (str): Path to save the finetuned model and other artifacts.
        - input_col (str): Name of the column containing the occupational strings.
        - language (str): Language of the occupational strings.
        - language_col (str or None): Name of the column containing the language information. If None, no language information is used.
        - target_cols (list of str or None): List of target columns to predict. If None, it will use the `target_cols` attribute of the self.formatter.
        - save_interval (int): Interval for saving the model state.
        - log_interval (int): Interval for logging training progress.
        - eval_interval (int): Interval for evaluating the model on the validation set.
        - drop_bad_labels (bool): If True, rows with bad labels will be dropped from the dataset.
        - allow_codes_shorter_than_block_size (bool): If True, allows codes shorter than the block size.
        - share_val (float): Proportion of the dataset to use for validation.
        - learning_rate (float): Learning rate for the optimizer.
        - num_epochs (int): Number of epochs to train the model.
        - warmup_pct (float): Warmup steps as percentage of total steps (default: 0.05 = 5%).
        - seq2seq_weight (float): Weight for the seq2seq loss in the mixed loss function.
        - freeze_encoder (bool): If True, freezes the encoder parameters during training. (Only the top layer will be trained)
        - num_workers (int): Number of workers for data loading. Default is 0 (main process only).
        - prefetch_factor (int or None): Number of batches loaded in advance by each worker. Default is None (uses PyTorch default of 2).
        - pin_memory (bool): If True, pins memory for faster data transfer to GPU. Default is False.
        - persistent_workers (bool): If True, keeps workers alive between epochs (requires num_workers > 0). Default is False.
        - use_amp (bool): If True, uses Automatic Mixed Precision (AMP) for training. Default is False.

        """
        
        _validate_finetune_dataset_path(dataset)

        if (
            getattr(self, "input_profile", None) is not None
            and self.input_profile.name == PST2_V2_PROFILE
            and drop_bad_labels
        ):
            raise ValueError(
                "drop_bad_labels=True is disallowed under input_profile='pst2_v2'; "
                "use explicit quarantine ledgers instead."
            )

        if target_cols is None:
            # Check if target_cols attribute exists and is non-empty
            if hasattr(self.formatter, "target_cols") and self.formatter.target_cols:
                target_cols = list(self.formatter.target_cols)
            else:
                raise ValueError("No target_cols specified and self.formatter.target_cols is empty or missing. Please specify target_cols.")
        else:
            target_cols = list(target_cols)

        if len(target_cols) < 1 or len(target_cols) > HARD_MAX_PREDICTED_CODES:
            raise ValueError(
                f"target_cols length ({len(target_cols)}) must be within "
                f"[1, {HARD_MAX_PREDICTED_CODES}]."
            )
        if (
            getattr(self, "input_profile", None) is not None
            and self.input_profile.name == PST2_V2_PROFILE
            and len(target_cols) != HARD_MAX_PREDICTED_CODES
        ):
            raise ValueError(
                f"Profile '{PST2_V2_PROFILE}' requires exact {HARD_MAX_PREDICTED_CODES} target_cols, "
                f"got {len(target_cols)}."
            )
        self.formatter.target_cols = target_cols
        self.formatter.max_num_codes = len(target_cols)
        self.slot_capacity = len(target_cols)

        # If code1, ... code5 are missing, in datasets then insert it in the case of HISCO (if its pd.DataFrame)
        tmp_inverted_key = {v: k for k, v in self.key.items()}
        if isinstance(dataset, pd.DataFrame):
            # Check if the dataset has the expected columns
            for col in self.formatter.target_cols:
                col_name = col.replace(f"{self.system}_", "code") 

                # If the column does not exist, create it
                if col_name not in dataset.columns:
                    # Use self.key to map self.system codes code
                    dataset[col_name] = [tmp_inverted_key.get(i) for i in dataset[col]]
        
        # If self.system == "hisco" we need 'code' as target cols
        # TODO: This is a clumsy way to do this, but it works for now
        if self.system == "hisco":
            # Check if the dataset has the expected columns
            new_target_cols = []
            for col in self.formatter.target_cols:
                col_name = col.replace(f"{self.system}_", "code")
                new_target_cols.append(col_name)
            self.formatter.target_cols = new_target_cols

        # Data prep (pass explicit profile & lookup for PST2 v2 so consolidated service runs)
        prep_kwargs: dict[str, Any] = {}
        active_prof = getattr(self, "input_profile", None)
        active_lookup = getattr(self, "pst2_lookup", None)
        if (active_prof is not None and active_prof.name == PST2_V2_PROFILE) or active_lookup is not None:
            prep_kwargs["profile"] = active_prof
            prep_kwargs["lookup"] = active_lookup
        prepare_finetuning_data(
            dataset=dataset,
            input_col=input_col,
            formatter=self.formatter,
            save_path=save_path,
            share_val=share_val,
            language=language,
            language_col=language_col,
            drop_bad_rows=drop_bad_labels,
            allow_codes_shorter_than_block_size=allow_codes_shorter_than_block_size,
            **prep_kwargs,
        )

        # Load datasets
        dataset_train, dataset_val = setup_finetuning_datasets(
            target_cols=self.formatter.target_cols,
            save_path=save_path,
            formatter=self.formatter,
            tokenizer=self.tokenizer,
            num_classes_flat=len(self.key),
            map_code_label={v: k for k, v in self.key.items()}, # We need the reverse mapping to produce IDXs from codes
        )

        if self.system == "hisco": # Clumsy way to do this, but it works for now
            dataset_train.map_code_label = None 
            dataset_val.map_code_label = None

        # Data loaders
        # Build DataLoader kwargs
        dataloader_kwargs = {
            'num_workers': num_workers,
            'pin_memory': pin_memory,
        }
        if num_workers > 0:
            if persistent_workers:
                dataloader_kwargs['persistent_workers'] = True
            if prefetch_factor is not None:
                dataloader_kwargs['prefetch_factor'] = prefetch_factor
        
        data_loader_train = DataLoader(
            dataset_train,
            batch_size=self.batch_size,
            shuffle=True,
            **dataloader_kwargs,
            )
        data_loader_val = DataLoader(
            dataset_val,
            batch_size=self.batch_size,
            shuffle=False,
            **dataloader_kwargs,
            )

        if freeze_encoder:
            for param in self.model.encoder.parameters():
                param.requires_grad = False

            optimizer = AdamW([param for name, param in self.model.named_parameters() if not name.startswith("encoder.")], lr=learning_rate)
        else:
            optimizer = AdamW(self.model.parameters(), lr=learning_rate)

        # Enable TF32 for improved performance on Ampere GPUs
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        total_steps = len(data_loader_train) * num_epochs
        num_warmup_steps = int(total_steps * warmup_pct)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=total_steps,
        )

        # Setup mixed loss
        loss_fn_seq2seq = BlockOrderInvariantLoss(
            pad_idx=PAD_IDX,
            nb_blocks=self.formatter.max_num_codes,
            block_size=self.formatter.block_size,
        )
        loss_fn_linear = torch.nn.BCEWithLogitsLoss()
        loss_fn = LossMixer(
            loss_fn_seq2seq=loss_fn_seq2seq,
            loss_fn_linear=loss_fn_linear,
            seq2seq_weight=seq2seq_weight,
        ).to(self.device)

        # Load states
        current_step = load_states(
            save_dir=save_path,
            model=self.model,
            optimizer=optimizer,
            scheduler=scheduler,
        )

        train(
            model=self.model,
            data_loaders={
                'data_loader_train': data_loader_train,
                'data_loader_val': data_loader_val,
            },
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=self.device,
            scheduler=scheduler,
            save_dir=save_path,
            total_steps=total_steps,
            current_step=current_step,
            log_interval=log_interval,
            eval_interval=eval_interval,
            save_interval=save_interval,
            use_amp=use_amp,
        )

        # Model is now automatically saved at the end of training (see seq2seq_mixer_engine.py)
