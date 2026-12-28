"""Artifact and cache manifests for reproducible OCCPAST training & inference (Package A3).

Pure-Python JSON/dict serialization with zero hard ``torch`` or ``pandas``
dependencies so manifests can be built, validated, and inspected in any
environment.

Provides:
- Cache fingerprint manifest (``CacheManifest``, ``compute_cache_fingerprint``,
  ``build_cache_manifest``, ``validate_or_require_rebuild``): fingerprints
  input file SHA-256s, scheme digest, input profile, target rules, label-map
  ordering, split seed, and source version; rejects mismatched or unmanifested
  caches unless an explicit rebuild is requested.
- Model artifact manifest (``ArtifactManifest``, ``build_artifact_manifest``,
  ``load_artifact_manifest``, ``extract_inference_weights``,
  ``resolve_legacy_checkpoint_metadata``): stores complete model, tokenizer,
  input-profile, slot-capacity, component-width, separator, vocabulary,
  special-ID, label-map, scheme-digest, decoding-policy, calibration-version,
  and architecture-profile metadata. Supports manifest-first loading plus an
  explicit legacy compatibility reader requiring verified settings when
  metadata is absent (never guessing from ``len(state_dict)``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import string
import tempfile
from typing import Any, Mapping, Sequence

from .input_profiles import (
    DEFAULT_MAX_INPUT_LEN,
    HARD_MAX_PREDICTED_CODES,
    LEGACY_HISCO_PROFILE,
    LEGACY_PST2_V1_PROFILE,
    PST2_V2_PROFILE,
    InputProfile,
    get_input_profile,
    is_missing_raw_value,
)
from .pst2_lookup import (
    CANONICAL_PST2_CODE_WIDTH,
    CANONICAL_PST2_SLOT_CAPACITY,
    LEGACY_PST2_CODE_WIDTH,
    LEGACY_PST2_V1_LOOKUP_SHA256,
    PST2Lookup,
    LookupDigestMismatchError,
    LookupValidationError,
    canonicalize_pst2_code,
    compute_file_sha256,
    is_tbd_code,
)


CACHE_MANIFEST_SCHEMA_VERSION = "cache_manifest_v1"
ARTIFACT_MANIFEST_SCHEMA_VERSION = "artifact_manifest_v1"
DEFAULT_CACHE_MANIFEST_FILENAME = "cache_manifest.json"
DEFAULT_ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"

DEFAULT_ENCODER_REVISION = "google/canine-s"
DEFAULT_TOKENIZER_REVISION = "google/canine-s"

DEFAULT_SPECIAL_IDS: dict[str, int] = {
    "unk": 0,
    "pad": 1,
    "bos": 2,
    "eos": 3,
    "sep": 4,
}
REQUIRED_SPECIAL_ID_KEYS = frozenset({"unk", "pad", "bos", "eos", "sep"})
VALID_MODEL_TYPES = frozenset({"flat", "seq2seq", "mix"})

_TRAINING_ONLY_CHECKPOINT_KEYS = frozenset(
    {
        "optimizer",
        "optimizer_state_dict",
        "scheduler",
        "scheduler_state_dict",
        "scaler",
        "grad_scaler",
        "amp_scaler",
        "rng_state",
        "rng_states",
        "sampler_state",
        "sampler_epoch",
        "sampler_cursor",
        "step",
        "global_step",
        "global_micro_step",
        "epoch",
        "best_metric",
        "best_val_metric",
        "late_phase_state",
        "training_schedule",
        "training_state",
    }
)


class ManifestError(ValueError):
    """Base error for cache and model artifact manifest violations."""


class CacheManifestMismatchError(ManifestError):
    """Raised when an on-disk prepared cache does not match expected fingerprints."""


class ArtifactManifestError(ManifestError):
    """Raised when a model artifact manifest is malformed or incompatible."""


class LegacyCheckpointMetadataError(ManifestError):
    """Raised when a legacy checkpoint lacks required verified settings or conflicts."""


def _atomic_write_json_file(
    payload: Mapping[str, Any],
    path: str | Path,
    *,
    indent: int = 2,
    sort_keys: bool = False,
) -> Path:
    """Atomically write a JSON object to disk via same-directory temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = (
        json.dumps(payload, indent=indent, sort_keys=sort_keys, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def default_general_purpose_token_order(
    sep_value: str = "&",
    within_block_sep: str | None = ",",
) -> tuple[str, ...]:
    """Return the exact default token vocabulary order of ``construct_general_purpose_formatter``."""
    chars: list[str] = [str(c) for c in range(-999, 1000)]
    chars.extend(string.ascii_letters)
    chars.extend(string.punctuation)
    excluded = {"&", ",", sep_value}
    if within_block_sep is not None:
        excluded.add(within_block_sep)
    return tuple(c for c in chars if c not in excluded)


def normalize_label_map(
    label_map: Mapping[str, int] | Mapping[int, str],
) -> dict[str, int]:
    """Normalize ``{code: index}`` or ``{index: code}`` into order-preserving ``{str: int}``.

    Rejects duplicate codes, duplicate indices, negative indices, and mixed key types.
    """
    if not isinstance(label_map, Mapping):
        raise ArtifactManifestError(
            f"label_map must be a mapping, got {type(label_map).__name__}."
        )
    if not label_map:
        return {}

    keys = list(label_map.keys())
    values = list(label_map.values())

    # Detect {int_index: code_str} vs {code_str: int_index}.
    all_int_keys = all(isinstance(k, int) and not isinstance(k, bool) for k in keys)
    all_int_vals = all(isinstance(v, int) and not isinstance(v, bool) for v in values)

    if all_int_keys and not all_int_vals:
        pairs = [(str(v), int(k)) for k, v in label_map.items()]
    elif all_int_vals and not all_int_keys:
        pairs = [(str(k), int(v)) for k, v in label_map.items()]
    elif all_int_keys and all_int_vals:
        raise ArtifactManifestError(
            "Ambiguous label_map with integer keys and integer values; "
            "pass string codes as keys (e.g. {'1,1,1,0,0,0,0,0,0': 0})."
        )
    else:
        # Handle stringified integer indices loaded from JSON dicts like {"0": "1,1,..."}
        # or {"1,1,...": "0"}.
        all_digit_keys = all(isinstance(k, str) and k.isdigit() for k in keys)
        all_digit_vals = all(isinstance(v, str) and v.isdigit() for v in values)
        if all_digit_vals and not all_digit_keys:
            pairs = [(str(k), int(v)) for k, v in label_map.items()]
        elif all_digit_keys and not all_digit_vals:
            pairs = [(str(v), int(k)) for k, v in label_map.items()]
        else:
            raise ArtifactManifestError(
                "Unable to normalize label_map; expected {code_str: int_index} or {int_index: code_str}."
            )

    normalized: dict[str, int] = {}
    seen_indices: dict[int, str] = {}
    for code, idx in pairs:
        if idx < 0:
            raise ArtifactManifestError(f"Negative flat label index {idx} for code {code!r}.")
        if code in normalized:
            raise ArtifactManifestError(f"Duplicate code {code!r} in label_map.")
        if idx in seen_indices:
            raise ArtifactManifestError(
                f"Duplicate flat label index {idx} shared by {seen_indices[idx]!r} and {code!r}."
            )
        normalized[code] = idx
        seen_indices[idx] = code
    return normalized


def compute_label_map_digest(
    label_map: Mapping[str, int] | Mapping[int, str] | Sequence[str],
) -> str:
    """Compute an order-sensitive SHA-256 digest of a label map or ordered key list.

    Reordering keys, changing an index assignment, or adding/removing any key
    produces a different digest.
    """
    if isinstance(label_map, Mapping):
        normalized = normalize_label_map(label_map)
        ordered_items: Any = [[code, idx] for code, idx in normalized.items()]
    elif isinstance(label_map, Sequence) and not isinstance(label_map, (str, bytes)):
        ordered_items = [str(item) for item in label_map]
    else:
        raise ManifestError(
            f"Unsupported label_map type for digesting: {type(label_map).__name__}"
        )
    payload = json.dumps(ordered_items, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _canonicalize_for_hash(value: Any) -> Any:
    """Convert arbitrary nested values to deterministic JSON-serializable structures.

    Lists/tuples preserve exact order. Dicts preserve key order when the key
    looks like an ordered key map, otherwise sort keys deterministically.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_canonicalize_for_hash(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_canonicalize_for_hash(v) for v in value)
    if isinstance(value, Mapping):
        return {
            str(k): _canonicalize_for_hash(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    return str(value)


def _resolve_input_file_hashes(
    input_files: Mapping[str, str | Path] | Sequence[str | Path] | None = None,
    input_file_hashes: Mapping[str, str] | None = None,
) -> dict[str, str]:
    resolved: dict[str, str] = {}
    if input_files is not None:
        if isinstance(input_files, Mapping):
            for role, path_val in sorted(input_files.items(), key=lambda kv: str(kv[0])):
                file_path = Path(path_val)
                resolved[str(role)] = compute_file_sha256(file_path)
        elif isinstance(input_files, Sequence) and not isinstance(input_files, (str, bytes)):
            for path_val in input_files:
                file_path = Path(path_val)
                key = str(file_path.name)
                if key in resolved:
                    key = str(file_path)
                resolved[key] = compute_file_sha256(file_path)
        else:
            raise ManifestError(
                f"input_files must be a mapping or sequence of paths, got {type(input_files).__name__}."
            )
    if input_file_hashes is not None:
        for name, digest in sorted(input_file_hashes.items(), key=lambda kv: str(kv[0])):
            norm_digest = str(digest).strip().lower()
            if not norm_digest:
                raise ManifestError(f"Empty SHA-256 digest for input file {name!r}.")
            if str(name) in resolved and resolved[str(name)] != norm_digest:
                raise ManifestError(
                    f"Conflicting hashes for input file {name!r}: "
                    f"computed {resolved[str(name)]} vs supplied {norm_digest}."
                )
            resolved[str(name)] = norm_digest
    return dict(sorted(resolved.items(), key=lambda kv: kv[0]))


def _normalize_target_rules_for_fingerprint(
    target_rules: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not target_rules:
        return {}
    normalized: dict[str, Any] = {}
    for k, v in sorted(target_rules.items(), key=lambda kv: str(kv[0])):
        key = str(k)
        # Preserve exact insertion order if target_rules embeds a label_map or key_order dict.
        if key in {"label_map", "key", "key_order"} and isinstance(v, Mapping):
            normalized[key] = [[str(mk), _canonicalize_for_hash(mv)] for mk, mv in v.items()]
        else:
            normalized[key] = _canonicalize_for_hash(v)
    return normalized


@dataclass(frozen=True)
class CacheManifest:
    """Fingerprint manifest governing prepared training/validation cache reuse."""

    fingerprint: str
    input_files: dict[str, str]
    scheme_digest: str | None
    input_profile: str
    target_rules: dict[str, Any]
    split_seed: int | str | None
    source_version: str
    label_map_digest: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    schema_version: str = CACHE_MANIFEST_SCHEMA_VERSION
    created_at: str | None = None

    def diff_fields(self, other: "CacheManifest") -> tuple[str, ...]:
        """Return field names that differ between two CacheManifest instances."""
        diffs: list[str] = []
        for field_name in (
            "schema_version",
            "input_files",
            "scheme_digest",
            "input_profile",
            "target_rules",
            "split_seed",
            "source_version",
            "label_map_digest",
            "extra",
        ):
            if getattr(self, field_name) != getattr(other, field_name):
                diffs.append(field_name)
        if self.fingerprint != other.fingerprint and not diffs:
            diffs.append("fingerprint")
        return tuple(diffs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "fingerprint": self.fingerprint,
            "input_files": dict(self.input_files),
            "scheme_digest": self.scheme_digest,
            "input_profile": self.input_profile,
            "target_rules": dict(self.target_rules),
            "split_seed": self.split_seed,
            "source_version": self.source_version,
            "label_map_digest": self.label_map_digest,
            "extra": dict(self.extra),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CacheManifest":
        if not isinstance(data, Mapping):
            raise ManifestError(f"CacheManifest expects a mapping, got {type(data).__name__}.")
        schema = str(data.get("schema_version", ""))
        if schema != CACHE_MANIFEST_SCHEMA_VERSION:
            raise ManifestError(
                f"Unsupported CacheManifest schema_version {schema!r}; "
                f"expected {CACHE_MANIFEST_SCHEMA_VERSION!r}."
            )
        fingerprint = str(data.get("fingerprint", "")).strip().lower()
        if not fingerprint:
            raise ManifestError("CacheManifest is missing required 'fingerprint'.")
        input_profile = get_input_profile(str(data["input_profile"])).name
        input_files_raw = data.get("input_files")
        if not isinstance(input_files_raw, Mapping):
            raise ManifestError("CacheManifest 'input_files' must be a mapping.")
        input_files = {
            str(k): str(v).strip().lower()
            for k, v in sorted(input_files_raw.items(), key=lambda kv: str(kv[0]))
        }
        scheme_raw = data.get("scheme_digest")
        scheme_digest = None if is_missing_raw_value(scheme_raw) else str(scheme_raw).strip().lower()
        if input_profile == PST2_V2_PROFILE and scheme_digest == LEGACY_PST2_V1_LOOKUP_SHA256:
            raise CacheManifestMismatchError(
                f"CacheManifest with input_profile='{PST2_V2_PROFILE}' cannot pin archived "
                f"legacy PST2 v1 lookup digest {scheme_digest}."
            )
        target_rules_raw = data.get("target_rules") or {}
        if not isinstance(target_rules_raw, Mapping):
            raise ManifestError("CacheManifest 'target_rules' must be a mapping.")
        target_rules = _normalize_target_rules_for_fingerprint(target_rules_raw)
        split_seed = data.get("split_seed")
        source_version = str(data.get("source_version", ""))
        lmd_raw = data.get("label_map_digest")
        label_map_digest = None if is_missing_raw_value(lmd_raw) else str(lmd_raw).strip().lower()
        extra_raw = data.get("extra") or {}
        if not isinstance(extra_raw, Mapping):
            raise ManifestError("CacheManifest 'extra' must be a mapping.")
        extra = _canonicalize_for_hash(extra_raw)
        created_at = data.get("created_at")

        # Verify self-consistency of stored fingerprint against payload fields.
        recomputed = _hash_cache_payload(
            input_files=input_files,
            scheme_digest=scheme_digest,
            input_profile=input_profile,
            target_rules=target_rules,
            split_seed=split_seed,
            source_version=source_version,
            label_map_digest=label_map_digest,
            extra=extra,
        )
        if recomputed != fingerprint:
            raise CacheManifestMismatchError(
                f"Corrupted or tampered CacheManifest: stored fingerprint {fingerprint} "
                f"does not match recomputed fingerprint {recomputed}."
            )

        return cls(
            schema_version=schema,
            fingerprint=fingerprint,
            input_files=input_files,
            scheme_digest=scheme_digest,
            input_profile=input_profile,
            target_rules=target_rules,
            split_seed=split_seed,
            source_version=source_version,
            label_map_digest=label_map_digest,
            extra=extra,
            created_at=None if created_at is None else str(created_at),
        )

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "CacheManifest":
        return cls.from_dict(json.loads(raw))

    def save(self, path: str | Path) -> Path:
        return _atomic_write_json_file(self.to_dict(), path, indent=2, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> "CacheManifest":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


@dataclass(frozen=True)
class CacheValidationResult:
    """Structured outcome of validating an existing prepared cache directory."""

    status: str  # "valid", "missing", "rebuild_requested", "legacy_unmanifested"
    is_valid: bool
    needs_rebuild: bool
    expected_fingerprint: str
    actual_fingerprint: str | None
    mismatched_fields: tuple[str, ...] = ()
    existing_manifest: CacheManifest | None = None
    message: str = ""


def _hash_cache_payload(
    *,
    input_files: Mapping[str, str],
    scheme_digest: str | None,
    input_profile: str,
    target_rules: Mapping[str, Any],
    split_seed: int | str | None,
    source_version: str,
    label_map_digest: str | None,
    extra: Mapping[str, Any],
) -> str:
    payload = {
        "schema_version": CACHE_MANIFEST_SCHEMA_VERSION,
        "input_files": dict(sorted(input_files.items(), key=lambda kv: kv[0])),
        "scheme_digest": scheme_digest,
        "input_profile": input_profile,
        "target_rules": target_rules,
        "split_seed": split_seed,
        "source_version": source_version,
        "label_map_digest": label_map_digest,
        "extra": extra,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_cache_manifest(
    *,
    input_files: Mapping[str, str | Path] | Sequence[str | Path] | None = None,
    input_file_hashes: Mapping[str, str] | None = None,
    scheme_digest: str | None = None,
    input_profile: str | InputProfile = PST2_V2_PROFILE,
    target_rules: Mapping[str, Any] | None = None,
    split_seed: int | str | None = None,
    source_version: str = "",
    label_map: Mapping[str, int] | Mapping[int, str] | Sequence[str] | None = None,
    extra: Mapping[str, Any] | None = None,
    created_at: str | None = None,
) -> CacheManifest:
    """Build a fingerprinted ``CacheManifest`` from inputs, profile, scheme, and rules."""
    prof = get_input_profile(input_profile)
    resolved_files = _resolve_input_file_hashes(
        input_files=input_files,
        input_file_hashes=input_file_hashes,
    )
    norm_scheme = None if is_missing_raw_value(scheme_digest) else str(scheme_digest).strip().lower()
    if prof.name == PST2_V2_PROFILE and norm_scheme == LEGACY_PST2_V1_LOOKUP_SHA256:
        raise CacheManifestMismatchError(
            f"Cannot build CacheManifest for '{PST2_V2_PROFILE}' with archived legacy "
            f"PST2 v1 lookup digest {norm_scheme}."
        )
    norm_rules = _normalize_target_rules_for_fingerprint(target_rules)
    norm_source_version = str(source_version)
    norm_lmd = None if label_map is None else compute_label_map_digest(label_map)
    norm_extra = _canonicalize_for_hash(extra or {})

    fingerprint = _hash_cache_payload(
        input_files=resolved_files,
        scheme_digest=norm_scheme,
        input_profile=prof.name,
        target_rules=norm_rules,
        split_seed=split_seed,
        source_version=norm_source_version,
        label_map_digest=norm_lmd,
        extra=norm_extra,
    )
    timestamp = (
        created_at
        if created_at is not None
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    return CacheManifest(
        schema_version=CACHE_MANIFEST_SCHEMA_VERSION,
        fingerprint=fingerprint,
        input_files=resolved_files,
        scheme_digest=norm_scheme,
        input_profile=prof.name,
        target_rules=norm_rules,
        split_seed=split_seed,
        source_version=norm_source_version,
        label_map_digest=norm_lmd,
        extra=norm_extra,
        created_at=timestamp,
    )


def compute_cache_fingerprint(
    *,
    input_files: Mapping[str, str | Path] | Sequence[str | Path] | None = None,
    input_file_hashes: Mapping[str, str] | None = None,
    scheme_digest: str | None = None,
    input_profile: str | InputProfile = PST2_V2_PROFILE,
    target_rules: Mapping[str, Any] | None = None,
    split_seed: int | str | None = None,
    source_version: str = "",
    label_map: Mapping[str, int] | Mapping[int, str] | Sequence[str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Compute the deterministic SHA-256 fingerprint for a prepared data cache."""
    manifest = build_cache_manifest(
        input_files=input_files,
        input_file_hashes=input_file_hashes,
        scheme_digest=scheme_digest,
        input_profile=input_profile,
        target_rules=target_rules,
        split_seed=split_seed,
        source_version=source_version,
        label_map=label_map,
        extra=extra,
    )
    return manifest.fingerprint


def validate_or_require_rebuild(
    cache_dir: str | Path,
    expected_manifest: CacheManifest,
    *,
    required_files: Sequence[str] = ("data_train.csv", "data_val.csv", "key.csv"),
    manifest_filename: str = DEFAULT_CACHE_MANIFEST_FILENAME,
    rebuild: bool = False,
    allow_legacy_unmanifested: bool = False,
) -> CacheValidationResult:
    """Validate an existing prepared cache directory against ``expected_manifest``.

    Replaces unsafe file-existence reuse:
    - If ``rebuild=True``, signals that the cache should be rebuilt.
    - If neither manifest nor cache files exist, returns ``status="missing"``,
      ``needs_rebuild=True``.
    - If cache files exist WITHOUT a manifest, raises ``CacheManifestMismatchError``
      unless ``allow_legacy_unmanifested=True`` and all required files exist.
    - If a manifest exists and disagrees on fingerprint or any required file is
      missing, raises ``CacheManifestMismatchError`` listing the exact mismatched
      fields and requiring an explicit rebuild or a separate output directory.
    """
    cache_path = Path(cache_dir)
    manifest_path = cache_path / manifest_filename

    if rebuild:
        return CacheValidationResult(
            status="rebuild_requested",
            is_valid=False,
            needs_rebuild=True,
            expected_fingerprint=expected_manifest.fingerprint,
            actual_fingerprint=None,
            message=f"Explicit rebuild requested for cache directory {cache_path}.",
        )

    existing_required = [name for name in required_files if (cache_path / name).is_file()]
    missing_required = [name for name in required_files if not (cache_path / name).is_file()]
    has_manifest = manifest_path.is_file()

    if not cache_path.exists() or (not has_manifest and not existing_required):
        return CacheValidationResult(
            status="missing",
            is_valid=False,
            needs_rebuild=True,
            expected_fingerprint=expected_manifest.fingerprint,
            actual_fingerprint=None,
            message=f"No prepared cache found at {cache_path}.",
        )

    if not has_manifest:
        if allow_legacy_unmanifested and not missing_required:
            return CacheValidationResult(
                status="legacy_unmanifested",
                is_valid=True,
                needs_rebuild=False,
                expected_fingerprint=expected_manifest.fingerprint,
                actual_fingerprint=None,
                message=(
                    f"Using unmanifested legacy cache at {cache_path} "
                    "(allow_legacy_unmanifested=True)."
                ),
            )
        raise CacheManifestMismatchError(
            f"Prepared cache files ({existing_required}) exist at {cache_path} without "
            f"{manifest_filename}. Pass rebuild=True or use a fresh save directory."
        )

    try:
        existing_manifest = CacheManifest.load(manifest_path)
    except Exception as exc:
        raise CacheManifestMismatchError(
            f"Invalid cache manifest at {manifest_path}: {exc}. "
            "Pass rebuild=True or use a fresh save directory."
        ) from exc

    if missing_required:
        raise CacheManifestMismatchError(
            f"Cache at {cache_path} has {manifest_filename} but is missing required "
            f"file(s) {missing_required}. Pass rebuild=True to regenerate."
        )

    if existing_manifest.fingerprint != expected_manifest.fingerprint:
        diffs = existing_manifest.diff_fields(expected_manifest)
        raise CacheManifestMismatchError(
            f"Cache fingerprint mismatch at {cache_path}: expected "
            f"{expected_manifest.fingerprint[:12]}..., found "
            f"{existing_manifest.fingerprint[:12]}...; differing field(s): "
            f"{list(diffs)}. Pass rebuild=True or use a separate output directory."
        )

    return CacheValidationResult(
        status="valid",
        is_valid=True,
        needs_rebuild=False,
        expected_fingerprint=expected_manifest.fingerprint,
        actual_fingerprint=existing_manifest.fingerprint,
        existing_manifest=existing_manifest,
        message=f"Cache at {cache_path} matched fingerprint {existing_manifest.fingerprint[:12]}...",
    )


def default_decoding_policy(
    *,
    input_profile: str | InputProfile = PST2_V2_PROFILE,
    slot_capacity: int = CANONICAL_PST2_SLOT_CAPACITY,
) -> dict[str, Any]:
    prof = get_input_profile(input_profile)
    is_v2 = prof.name == PST2_V2_PROFILE
    if isinstance(slot_capacity, bool) or not isinstance(slot_capacity, int):
        raise ArtifactManifestError(
            f"slot_capacity must be an integer within [1, {HARD_MAX_PREDICTED_CODES}], got {slot_capacity!r}."
        )
    cap = int(slot_capacity)
    if cap < 1 or cap > HARD_MAX_PREDICTED_CODES:
        raise ArtifactManifestError(
            f"slot_capacity must be within [1, {HARD_MAX_PREDICTED_CODES}], got {cap}."
        )
    if is_v2 and cap != HARD_MAX_PREDICTED_CODES:
        raise ArtifactManifestError(
            f"Profile '{PST2_V2_PROFILE}' requires exact slot_capacity={HARD_MAX_PREDICTED_CODES}, "
            f"got {cap}."
        )
    return {
        "mode": "trie",
        "constrain_to_valid_codes": prof.system != "hisco",
        "constrain_pad_within_block": True,
        "disallow_zero_at_block_start": False,
        "prevent_duplicate_codes": is_v2,
        "diagnostic_rescore_permutations": False,
        "max_num_codes_default": cap,
    }


def default_architecture_profile(
    *,
    input_profile: str | InputProfile = PST2_V2_PROFILE,
    cross_attn_padding_mask: bool = False,
    has_abstention_head: bool = False,
    has_count_head: bool = False,
    num_decoder_layers: int = 3,
    nhead: int = 8,
    decoder_dim_feedforward: int | None = None,
) -> dict[str, Any]:
    prof = get_input_profile(input_profile)
    return {
        "cross_attn_padding_mask": bool(cross_attn_padding_mask),
        "has_abstention_head": bool(has_abstention_head),
        "has_count_head": bool(has_count_head),
        "num_decoder_layers": int(num_decoder_layers),
        "nhead": int(nhead),
        "decoder_dim_feedforward": (
            None if decoder_dim_feedforward is None else int(decoder_dim_feedforward)
        ),
        "fixed_width_padding": "zero" if prof.name == PST2_V2_PROFILE else "eos",
    }


@dataclass(frozen=True)
class ArtifactManifest:
    """Versioned model artifact manifest (Package A3) loaded before constructing models."""

    model_type: str
    system: str
    encoder_revision: str
    tokenizer_revision: str
    input_profile: str
    input_profile_version: str
    max_input_length: int
    target_cols: tuple[str, ...]
    slot_capacity: int
    component_width: int
    sep_value: str
    within_block_sep: str | None
    use_within_block_sep: bool
    token_order: tuple[str, ...]
    special_ids: dict[str, int]
    label_map: dict[str, int]
    scheme_digest: str | None
    decoding_policy: dict[str, Any]
    calibration_version: str | None
    architecture_profile: dict[str, Any]
    weights_digest: str | None = None
    schema_version: str = ARTIFACT_MANIFEST_SCHEMA_VERSION
    artifact_version: str = "1"
    source_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.schema_version != ARTIFACT_MANIFEST_SCHEMA_VERSION:
            raise ArtifactManifestError(
                f"Unsupported ArtifactManifest schema_version {self.schema_version!r}; "
                f"expected {ARTIFACT_MANIFEST_SCHEMA_VERSION!r}."
            )
        if self.model_type not in VALID_MODEL_TYPES:
            raise ArtifactManifestError(
                f"Invalid model_type {self.model_type!r}; expected one of {sorted(VALID_MODEL_TYPES)}."
            )
        prof = get_input_profile(self.input_profile)
        if self.system == "hisco" and prof.system != "hisco":
            raise ArtifactManifestError(
                f"ArtifactManifest system='hisco' is incompatible with profile '{prof.name}'."
            )
        if self.max_input_length < 1:
            raise ArtifactManifestError(
                f"max_input_length must be >= 1, got {self.max_input_length}."
            )
        if (
            isinstance(self.slot_capacity, bool)
            or not isinstance(self.slot_capacity, int)
            or self.slot_capacity < 1
            or self.slot_capacity > HARD_MAX_PREDICTED_CODES
        ):
            raise ArtifactManifestError(
                f"slot_capacity must be within [1, {HARD_MAX_PREDICTED_CODES}], "
                f"got {self.slot_capacity!r}."
            )
        if prof.name == PST2_V2_PROFILE and self.slot_capacity != HARD_MAX_PREDICTED_CODES:
            raise ArtifactManifestError(
                f"ArtifactManifest with input_profile='{PST2_V2_PROFILE}' requires exact "
                f"slot_capacity={HARD_MAX_PREDICTED_CODES}, got {self.slot_capacity}."
            )
        if self.component_width < 1:
            raise ArtifactManifestError(
                f"component_width must be >= 1, got {self.component_width}."
            )
        if self.target_cols and len(self.target_cols) != self.slot_capacity:
            raise ArtifactManifestError(
                f"len(target_cols) ({len(self.target_cols)}) must equal "
                f"slot_capacity ({self.slot_capacity})."
            )
        if isinstance(self.decoding_policy, Mapping) and "max_num_codes_default" in self.decoding_policy:
            pol_max = self.decoding_policy["max_num_codes_default"]
            if (
                pol_max is not None
                and (
                    isinstance(pol_max, bool)
                    or not isinstance(pol_max, int)
                    or pol_max < 1
                    or pol_max > self.slot_capacity
                    or pol_max > HARD_MAX_PREDICTED_CODES
                )
            ):
                raise ArtifactManifestError(
                    f"decoding_policy.max_num_codes_default must be in "
                    f"[1, {min(self.slot_capacity, HARD_MAX_PREDICTED_CODES)}], got {pol_max!r}."
                )
        if self.use_within_block_sep and self.within_block_sep is None:
            raise ArtifactManifestError(
                "within_block_sep cannot be None when use_within_block_sep=True."
            )
        if not self.use_within_block_sep and self.within_block_sep is not None:
            raise ArtifactManifestError(
                "within_block_sep must be None when use_within_block_sep=False."
            )
        if self.within_block_sep is not None and self.within_block_sep == self.sep_value:
            raise ArtifactManifestError(
                f"within_block_sep ({self.within_block_sep!r}) cannot equal sep_value ({self.sep_value!r})."
            )

        # Validate special IDs are complete, non-negative, and mutually distinct.
        missing_special = REQUIRED_SPECIAL_ID_KEYS - set(self.special_ids.keys())
        if missing_special:
            raise ArtifactManifestError(
                f"special_ids is missing required key(s): {sorted(missing_special)}."
            )
        special_vals = list(self.special_ids.values())
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in special_vals):
            raise ArtifactManifestError(
                f"special_ids values must be non-negative integers, got {self.special_ids}."
            )
        if len(set(special_vals)) != len(special_vals):
            raise ArtifactManifestError(
                f"special_ids must assign distinct IDs to BOS/EOS/PAD/SEP/UNK: {self.special_ids}."
            )

        # Validate token_order uniqueness and separator exclusion.
        if len(set(self.token_order)) != len(self.token_order):
            raise ArtifactManifestError("token_order contains duplicate tokens.")
        if self.sep_value and self.sep_value in self.token_order:
            raise ArtifactManifestError(
                f"sep_value {self.sep_value!r} must not appear in token_order."
            )
        if self.within_block_sep is not None and self.within_block_sep in self.token_order:
            raise ArtifactManifestError(
                f"within_block_sep {self.within_block_sep!r} must not appear in token_order."
            )
        if self.model_type in {"seq2seq", "mix"} and not self.token_order:
            raise ArtifactManifestError(
                f"token_order must be non-empty for model_type={self.model_type!r}."
            )

        # Validate label_map uniqueness.
        normalize_label_map(self.label_map)
        if self.model_type in {"flat", "mix"} and not self.label_map:
            raise ArtifactManifestError(
                f"label_map must be non-empty for model_type={self.model_type!r}."
            )

        # Strict PST2 v2 invariants.
        if prof.name == PST2_V2_PROFILE:
            if (
                self.scheme_digest is not None
                and str(self.scheme_digest).strip().lower() == LEGACY_PST2_V1_LOOKUP_SHA256
            ):
                raise ArtifactManifestError(
                    f"pst2_v2 ArtifactManifest cannot pin archived legacy PST2 v1 lookup digest "
                    f"{self.scheme_digest}."
                )
            if self.component_width != CANONICAL_PST2_CODE_WIDTH:
                raise ArtifactManifestError(
                    f"pst2_v2 requires component_width={CANONICAL_PST2_CODE_WIDTH}, "
                    f"got {self.component_width}."
                )
            if not self.use_within_block_sep or self.within_block_sep != ",":
                raise ArtifactManifestError(
                    "pst2_v2 requires use_within_block_sep=True and within_block_sep=','."
                )
            if self.token_order and "0" not in self.token_order:
                raise ArtifactManifestError(
                    "pst2_v2 token_order must include real numeric token '0'."
                )
            for code in self.label_map:
                if is_tbd_code(code):
                    raise ArtifactManifestError(
                        f"pst2_v2 label_map must not contain unassigned TBD code {code!r}."
                    )
                try:
                    canonical = canonicalize_pst2_code(
                        code,
                        width=CANONICAL_PST2_CODE_WIDTH,
                        allow_shorter_than_8=False,
                    )
                except LookupValidationError as exc:
                    raise ArtifactManifestError(
                        f"Invalid pst2_v2 code {code!r} in ArtifactManifest.label_map: {exc}"
                    ) from exc
                if canonical != code:
                    raise ArtifactManifestError(
                        f"pst2_v2 label_map code {code!r} must be canonical 9-component machine code {canonical!r}."
                    )

    @property
    def max_seq_len(self) -> int:
        return self.slot_capacity * self.component_width + 2

    @property
    def num_classes_flat(self) -> int:
        return len(self.label_map)

    def map_char_idx(self) -> dict[str, int]:
        """Reconstruct deterministic ``{token: int_id}`` starting at ``special_ids['sep'] + 1``."""
        offset = max(self.special_ids.values()) + 1
        return {tok: offset + idx for idx, tok in enumerate(self.token_order)}

    def map_idx_char(self) -> dict[int, str]:
        """Reconstruct deterministic ``{int_id: token}`` reverse vocabulary."""
        return {idx: tok for tok, idx in self.map_char_idx().items()}

    @property
    def vocab_size(self) -> int:
        idx_map = self.map_idx_char()
        if not idx_map:
            return max(self.special_ids.values()) + 1
        return max(idx_map) + 1

    @property
    def num_classes(self) -> list[int]:
        """Match ``BlockyFormatter.num_classes`` for Seq2SeqOccCANINE construction."""
        return [self.vocab_size] * self.max_seq_len

    def index_to_label(self) -> dict[int, str]:
        """Return ``{flat_index: code_str}`` sorted by flat index."""
        return {idx: code for code, idx in sorted(self.label_map.items(), key=lambda kv: kv[1])}

    def label_map_digest(self) -> str:
        return compute_label_map_digest(self.label_map)

    def verify_against_lookup(
        self,
        lookup: PST2Lookup,
        *,
        require_digest: bool = True,
        require_exact_label_set: bool = True,
    ) -> None:
        """Verify this artifact manifest is strictly compatible with a pinned ``PST2Lookup``."""
        lookup.verify_checkpoint_compatibility(
            {
                "lookup_sha256": self.scheme_digest,
                "scheme_digest": self.scheme_digest,
                "input_profile": self.input_profile,
                "code_width": self.component_width,
                "key": self.label_map,
            },
            require_digest=require_digest,
        )
        if require_exact_label_set and self.input_profile == PST2_V2_PROFILE:
            lookup_codes = set(lookup.by_machine_code.keys())
            manifest_codes = set(self.label_map.keys())
            if lookup_codes != manifest_codes:
                missing = sorted(lookup_codes - manifest_codes)[:5]
                extra = sorted(manifest_codes - lookup_codes)[:5]
                raise ArtifactManifestError(
                    "ArtifactManifest label_map does not match pinned PST2Lookup code inventory: "
                    f"missing_from_manifest={missing}, extra_in_manifest={extra}."
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "artifact_version": self.artifact_version,
            "model_type": self.model_type,
            "system": self.system,
            "encoder_revision": self.encoder_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "input_profile": self.input_profile,
            "input_profile_version": self.input_profile_version,
            "max_input_length": self.max_input_length,
            "target_cols": list(self.target_cols),
            "slot_capacity": self.slot_capacity,
            "component_width": self.component_width,
            "sep_value": self.sep_value,
            "within_block_sep": self.within_block_sep,
            "use_within_block_sep": self.use_within_block_sep,
            "token_order": list(self.token_order),
            "special_ids": dict(self.special_ids),
            "label_map": dict(self.label_map),
            "label_map_ordered": [[code, idx] for code, idx in self.label_map.items()],
            "scheme_digest": self.scheme_digest,
            "decoding_policy": dict(self.decoding_policy),
            "calibration_version": self.calibration_version,
            "architecture_profile": dict(self.architecture_profile),
            "weights_digest": self.weights_digest,
            "source_metadata": dict(self.source_metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ArtifactManifest":
        if not isinstance(data, Mapping):
            raise ArtifactManifestError(
                f"ArtifactManifest expects a mapping, got {type(data).__name__}."
            )
        schema = str(data.get("schema_version", ""))
        if schema != ARTIFACT_MANIFEST_SCHEMA_VERSION:
            raise ArtifactManifestError(
                f"Unsupported ArtifactManifest schema_version {schema!r}; "
                f"expected {ARTIFACT_MANIFEST_SCHEMA_VERSION!r}."
            )

        required_fields = (
            "model_type",
            "system",
            "encoder_revision",
            "tokenizer_revision",
            "input_profile",
            "max_input_length",
            "slot_capacity",
            "component_width",
            "sep_value",
            "special_ids",
            "label_map",
        )
        missing = [f for f in required_fields if f not in data]
        if missing:
            raise ArtifactManifestError(
                f"ArtifactManifest is missing required field(s): {missing}."
            )

        prof = get_input_profile(str(data["input_profile"]))
        profile_version = str(data.get("input_profile_version") or prof.version)

        raw_target_cols = data.get("target_cols") or ()
        if isinstance(raw_target_cols, (str, bytes)):
            raise ArtifactManifestError("target_cols must be a sequence of column names.")
        target_cols = tuple(str(c) for c in raw_target_cols)

        raw_token_order = data.get("token_order") or ()
        if isinstance(raw_token_order, (str, bytes)):
            raise ArtifactManifestError("token_order must be a sequence of token strings.")
        token_order = tuple(str(t) for t in raw_token_order)

        raw_special = data["special_ids"]
        if not isinstance(raw_special, Mapping):
            raise ArtifactManifestError("special_ids must be a mapping.")
        special_ids: dict[str, int] = {}
        for k, v in raw_special.items():
            if isinstance(v, bool) or not isinstance(v, int):
                raise ArtifactManifestError(
                    f"special_ids[{k!r}] must be an integer, got {v!r}."
                )
            special_ids[str(k).lower()] = v

        if "label_map_ordered" in data and isinstance(data["label_map_ordered"], list):
            ordered_pairs = data["label_map_ordered"]
            raw_lm: dict[str, int] = {}
            for pair in ordered_pairs:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ArtifactManifestError(f"Malformed label_map_ordered entry: {pair!r}")
                raw_lm[str(pair[0])] = int(pair[1])
            label_map = normalize_label_map(raw_lm)
            # If label_map was also provided, verify no contradiction.
            if isinstance(data.get("label_map"), Mapping):
                dict_lm = normalize_label_map(data["label_map"])
                if dict_lm != label_map:
                    raise ArtifactManifestError(
                        "Conflicting label_map and label_map_ordered in ArtifactManifest."
                    )
        else:
            label_map = normalize_label_map(data["label_map"])

        within_block_sep = data.get("within_block_sep")
        if within_block_sep is not None:
            within_block_sep = str(within_block_sep)
        use_within_block_sep = bool(
            data.get("use_within_block_sep", within_block_sep is not None)
        )

        scheme_raw = data.get("scheme_digest")
        scheme_digest = (
            None if is_missing_raw_value(scheme_raw) else str(scheme_raw).strip().lower()
        )
        cal_raw = data.get("calibration_version")
        calibration_version = None if is_missing_raw_value(cal_raw) else str(cal_raw)
        wd_raw = data.get("weights_digest")
        weights_digest = (
            None if is_missing_raw_value(wd_raw) else str(wd_raw).strip().lower()
        )

        decoding_policy = dict(data.get("decoding_policy") or {})
        architecture_profile = dict(data.get("architecture_profile") or {})
        source_metadata = dict(data.get("source_metadata") or {})

        for int_field in ("max_input_length", "slot_capacity", "component_width"):
            val = data[int_field]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ArtifactManifestError(
                    f"ArtifactManifest {int_field!r} must be an integer, got {val!r}."
                )

        return cls(
            schema_version=schema,
            artifact_version=str(data.get("artifact_version", "1")),
            model_type=str(data["model_type"]),
            system=str(data["system"]),
            encoder_revision=str(data["encoder_revision"]),
            tokenizer_revision=str(data["tokenizer_revision"]),
            input_profile=prof.name,
            input_profile_version=profile_version,
            max_input_length=data["max_input_length"],
            target_cols=target_cols,
            slot_capacity=data["slot_capacity"],
            component_width=data["component_width"],
            sep_value=str(data["sep_value"]),
            within_block_sep=within_block_sep,
            use_within_block_sep=use_within_block_sep,
            token_order=token_order,
            special_ids=special_ids,
            label_map=label_map,
            scheme_digest=scheme_digest,
            decoding_policy=decoding_policy,
            calibration_version=calibration_version,
            architecture_profile=architecture_profile,
            weights_digest=weights_digest,
            source_metadata=source_metadata,
        )

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "ArtifactManifest":
        return cls.from_dict(json.loads(raw))

    def save(self, path: str | Path) -> Path:
        return _atomic_write_json_file(self.to_dict(), path, indent=2, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> "ArtifactManifest":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def build_artifact_manifest(
    *,
    model_type: str = "mix",
    system: str | None = None,
    input_profile: str | InputProfile = PST2_V2_PROFILE,
    encoder_revision: str = DEFAULT_ENCODER_REVISION,
    tokenizer_revision: str = DEFAULT_TOKENIZER_REVISION,
    max_input_length: int | None = None,
    target_cols: Sequence[str] | None = None,
    slot_capacity: int | None = None,
    component_width: int | None = None,
    sep_value: str | None = None,
    within_block_sep: str | None = None,
    use_within_block_sep: bool | None = None,
    token_order: Sequence[str | int] | None = None,
    special_ids: Mapping[str, int] | None = None,
    label_map: Mapping[str, int] | Mapping[int, str] | None = None,
    scheme_digest: str | None = None,
    decoding_policy: Mapping[str, Any] | None = None,
    calibration_version: str | None = None,
    architecture_profile: Mapping[str, Any] | None = None,
    weights_digest: str | None = None,
    artifact_version: str = "1",
    source_metadata: Mapping[str, Any] | None = None,
    formatter: Any | None = None,
    lookup: PST2Lookup | None = None,
) -> ArtifactManifest:
    """Build a validated ``ArtifactManifest`` from explicit settings, formatter, and/or lookup."""
    prof = get_input_profile(input_profile)
    resolved_system = str(system if system is not None else prof.system).strip().lower()
    resolved_max_input_len = (
        int(max_input_length) if max_input_length is not None else prof.max_input_len
    )

    # Resolve target_cols & slot_capacity (keeping capacity distinct from component width).
    if target_cols is not None:
        resolved_target_cols = tuple(str(c) for c in target_cols)
    elif formatter is not None and getattr(formatter, "target_cols", None):
        resolved_target_cols = tuple(str(c) for c in formatter.target_cols)
    else:
        cap_guess = (
            int(slot_capacity)
            if slot_capacity is not None
            else (
                int(getattr(formatter, "max_num_codes", prof.default_slot_capacity))
                if formatter is not None
                else prof.default_slot_capacity
            )
        )
        prefix = "pst2" if resolved_system == "pst" else resolved_system
        resolved_target_cols = tuple(f"{prefix}_{i}" for i in range(1, cap_guess + 1))

    resolved_slot_capacity = (
        int(slot_capacity)
        if slot_capacity is not None
        else (
            len(resolved_target_cols)
            if resolved_target_cols
            else int(getattr(formatter, "max_num_codes", prof.default_slot_capacity))
        )
    )

    # Resolve component_width (9 for pst2_v2, 8 for legacy_pst2_v1, 5 for legacy_hisco).
    if component_width is not None:
        resolved_width = int(component_width)
    elif formatter is not None and getattr(formatter, "block_size", None) is not None:
        resolved_width = int(formatter.block_size)
    elif lookup is not None:
        resolved_width = int(lookup.code_width)
    elif prof.canonical_code_width is not None:
        resolved_width = int(prof.canonical_code_width)
    else:
        resolved_width = (
            CANONICAL_PST2_CODE_WIDTH
            if prof.name == PST2_V2_PROFILE
            else LEGACY_PST2_CODE_WIDTH
        )

    # Resolve separators.
    if sep_value is not None:
        resolved_sep = str(sep_value)
    elif formatter is not None and hasattr(formatter, "sep_value"):
        resolved_sep = str(formatter.sep_value)
    else:
        resolved_sep = "&"

    if use_within_block_sep is not None:
        resolved_use_wb = bool(use_within_block_sep)
        if within_block_sep is not None:
            resolved_wb = str(within_block_sep)
        else:
            resolved_wb = "," if resolved_use_wb else None
    elif within_block_sep is not None:
        resolved_wb = str(within_block_sep)
        resolved_use_wb = True
    elif formatter is not None and hasattr(formatter, "within_block_sep"):
        resolved_wb = formatter.within_block_sep
        resolved_use_wb = resolved_wb is not None
    else:
        resolved_use_wb = resolved_system != "hisco"
        resolved_wb = "," if resolved_use_wb else None

    # Resolve special IDs and token_order.
    resolved_special = dict(DEFAULT_SPECIAL_IDS)
    if special_ids is not None:
        resolved_special = {str(k).lower(): int(v) for k, v in special_ids.items()}
    elif formatter is not None and hasattr(formatter, "special_ids"):
        resolved_special = {str(k).lower(): int(v) for k, v in formatter.special_ids.items()}

    if token_order is not None:
        resolved_tokens = tuple(str(t) for t in token_order)
    elif formatter is not None and hasattr(formatter, "map_idx_char"):
        resolved_tokens = tuple(
            str(tok) for _, tok in sorted(formatter.map_idx_char.items(), key=lambda kv: int(kv[0]))
        )
    elif model_type in {"seq2seq", "mix"}:
        resolved_tokens = default_general_purpose_token_order(
            sep_value=resolved_sep,
            within_block_sep=resolved_wb,
        )
    else:
        resolved_tokens = ()

    # Resolve label_map and scheme_digest.
    if label_map is not None:
        resolved_label_map = normalize_label_map(label_map)
    elif lookup is not None:
        resolved_label_map = lookup.to_machine_code_to_index()
    else:
        resolved_label_map = {}

    if scheme_digest is not None:
        resolved_scheme_digest: str | None = str(scheme_digest).strip().lower()
        if lookup is not None and lookup.sha256 != resolved_scheme_digest:
            raise LookupDigestMismatchError(
                f"scheme_digest {resolved_scheme_digest} does not match lookup SHA-256 {lookup.sha256}."
            )
    elif lookup is not None:
        resolved_scheme_digest = lookup.sha256
    else:
        resolved_scheme_digest = None

    resolved_decoding = default_decoding_policy(
        input_profile=prof,
        slot_capacity=resolved_slot_capacity,
    )
    if decoding_policy:
        resolved_decoding.update(dict(decoding_policy))

    resolved_arch = default_architecture_profile(input_profile=prof)
    if architecture_profile:
        resolved_arch.update(dict(architecture_profile))

    manifest = ArtifactManifest(
        schema_version=ARTIFACT_MANIFEST_SCHEMA_VERSION,
        artifact_version=str(artifact_version),
        model_type=str(model_type),
        system=resolved_system,
        encoder_revision=str(encoder_revision),
        tokenizer_revision=str(tokenizer_revision),
        input_profile=prof.name,
        input_profile_version=prof.version,
        max_input_length=resolved_max_input_len,
        target_cols=resolved_target_cols,
        slot_capacity=resolved_slot_capacity,
        component_width=resolved_width,
        sep_value=resolved_sep,
        within_block_sep=resolved_wb,
        use_within_block_sep=resolved_use_wb,
        token_order=resolved_tokens,
        special_ids=resolved_special,
        label_map=resolved_label_map,
        scheme_digest=resolved_scheme_digest,
        decoding_policy=resolved_decoding,
        calibration_version=calibration_version,
        architecture_profile=resolved_arch,
        weights_digest=(
            None if is_missing_raw_value(weights_digest) else str(weights_digest).strip().lower()
        ),
        source_metadata=dict(source_metadata or {}),
    )
    if lookup is not None:
        manifest.verify_against_lookup(
            lookup,
            require_digest=True,
            require_exact_label_set=(prof.name == PST2_V2_PROFILE and bool(resolved_label_map)),
        )
    return manifest


def _sidecar_candidates_for_checkpoint(
    checkpoint_path: Path,
    sidecar_filename: str = DEFAULT_ARTIFACT_MANIFEST_FILENAME,
) -> list[Path]:
    return [
        Path(f"{checkpoint_path}.manifest.json"),
        checkpoint_path.with_suffix(".manifest.json"),
        checkpoint_path.parent / sidecar_filename,
    ]


def load_artifact_manifest(
    path_or_state: str | Path | Mapping[str, Any],
    *,
    sidecar_filename: str = DEFAULT_ARTIFACT_MANIFEST_FILENAME,
    inspect_checkpoint: bool = True,
) -> ArtifactManifest | None:
    """Manifest-first loader supporting dicts, JSON manifests, sidecars, and checkpoints.

    Returns ``None`` if no manifest metadata is present (callers may then invoke
    ``resolve_legacy_checkpoint_metadata`` with explicit verified settings).
    Raises ``ArtifactManifestError`` if a manifest IS found but malformed.
    """
    if isinstance(path_or_state, ArtifactManifest):
        return path_or_state

    if isinstance(path_or_state, Mapping):
        if "artifact_manifest" in path_or_state and path_or_state["artifact_manifest"] is not None:
            raw = path_or_state["artifact_manifest"]
            return raw if isinstance(raw, ArtifactManifest) else ArtifactManifest.from_dict(raw)
        if "manifest" in path_or_state and isinstance(path_or_state["manifest"], Mapping):
            raw_m = path_or_state["manifest"]
            if raw_m.get("schema_version") == ARTIFACT_MANIFEST_SCHEMA_VERSION:
                return ArtifactManifest.from_dict(raw_m)
        if path_or_state.get("schema_version") == ARTIFACT_MANIFEST_SCHEMA_VERSION:
            return ArtifactManifest.from_dict(path_or_state)
        return None

    target = Path(path_or_state)
    if target.is_dir():
        candidate = target / sidecar_filename
        return ArtifactManifest.load(candidate) if candidate.is_file() else None

    if target.suffix.lower() == ".json":
        if not target.is_file():
            raise FileNotFoundError(f"Artifact manifest file not found: {target}")
        return ArtifactManifest.load(target)

    # Check companion JSON sidecars first (pure Python, no torch required).
    for candidate in _sidecar_candidates_for_checkpoint(target, sidecar_filename):
        if candidate.is_file():
            return ArtifactManifest.load(candidate)

    # Optional fallback: inspect embedded manifest inside a PyTorch checkpoint on CPU.
    if inspect_checkpoint and target.is_file():
        try:
            import torch  # type: ignore
        except ImportError:
            return None
        try:
            state = torch.load(str(target), map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(str(target), map_location="cpu")
        if isinstance(state, Mapping):
            return load_artifact_manifest(state)

    return None


def _strip_ddp_prefix(weights: Mapping[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, val in weights.items():
        clean_key = key[len("module.") :] if isinstance(key, str) and key.startswith("module.") else key
        if hasattr(val, "detach") and hasattr(val, "cpu"):
            val = val.detach().cpu()
        cleaned[clean_key] = val
    return cleaned


def _extract_model_weights_mapping(
    checkpoint_or_state: Mapping[str, Any],
) -> Mapping[str, Any]:
    for container_key in ("model", "model_state_dict", "state_dict"):
        candidate = checkpoint_or_state.get(container_key)
        if isinstance(candidate, Mapping):
            return candidate
    # Raw state_dict (e.g. flat model weights without outer wrapper).
    non_meta = {
        k: v
        for k, v in checkpoint_or_state.items()
        if k not in _TRAINING_ONLY_CHECKPOINT_KEYS
        and k not in {"artifact_manifest", "manifest", "key", "chars", "format"}
    }
    if non_meta:
        return non_meta
    raise ArtifactManifestError(
        "Checkpoint/state mapping does not contain model weights under 'model', "
        "'model_state_dict', 'state_dict', or raw parameter keys."
    )


def extract_inference_weights(
    checkpoint_or_state: Mapping[str, Any],
    *,
    manifest: ArtifactManifest | None = None,
    include_manifest: bool = True,
    strip_ddp_prefix: bool = True,
) -> dict[str, Any]:
    """Package lightweight inference-only weights separate from resumable training state.

    Strips optimizer, scheduler, AMP scaler, RNG states, sampler cursor, and
    training counters. Optionally embeds the validated ``ArtifactManifest`` and
    canonical ``key`` label map.
    """
    if not isinstance(checkpoint_or_state, Mapping):
        raise ArtifactManifestError(
            f"Expected checkpoint mapping, got {type(checkpoint_or_state).__name__}."
        )

    raw_weights = _extract_model_weights_mapping(checkpoint_or_state)
    weights = _strip_ddp_prefix(raw_weights) if strip_ddp_prefix else dict(raw_weights)

    resolved_manifest = manifest
    if resolved_manifest is None:
        resolved_manifest = load_artifact_manifest(checkpoint_or_state)

    payload: dict[str, Any] = {
        "format": "inference_weights_v1",
        "model": weights,
    }
    if resolved_manifest is not None:
        if include_manifest:
            payload["artifact_manifest"] = resolved_manifest.to_dict()
        payload["key"] = dict(resolved_manifest.label_map)
        if resolved_manifest.token_order:
            payload["chars"] = list(resolved_manifest.token_order)
    else:
        if isinstance(checkpoint_or_state.get("key"), Mapping):
            payload["key"] = dict(checkpoint_or_state["key"])
        if isinstance(checkpoint_or_state.get("chars"), (list, tuple)):
            payload["chars"] = list(checkpoint_or_state["chars"])

    return payload


def _infer_structural_model_type_from_weights(weights: Mapping[str, Any]) -> str | None:
    """Inspect explicit parameter names (NEVER dict length) to identify architecture."""
    keys = {
        k[len("module.") :] if isinstance(k, str) and k.startswith("module.") else str(k)
        for k in weights.keys()
    }
    has_linear_decoder = any(
        k in {"linear_decoder.weight", "linear_decoder.bias"} or k.startswith("linear_decoder.")
        for k in keys
    )
    has_seq_decoder = any(
        k == "decoder.head.weight" or k.startswith("decoder.") for k in keys
    )
    has_flat_head = any(
        k in keys for k in ("basemodel.pooler.dense.bias", "basemodel.pooler.dense.weight", "out.weight", "out.bias")
    )

    if has_linear_decoder and has_seq_decoder:
        return "mix"
    if has_seq_decoder and not has_linear_decoder:
        return "seq2seq"
    if has_flat_head and not has_seq_decoder and not has_linear_decoder:
        return "flat"
    return None


def infer_model_type_from_state(state_or_checkpoint: Mapping[str, Any]) -> str | None:
    """Identify ``'flat'``, ``'seq2seq'``, or ``'mix'`` via manifest first, then parameter keys.

    Never guesses architecture from ``len(state_dict)``.
    """
    if not isinstance(state_or_checkpoint, Mapping):
        return None
    embedded = load_artifact_manifest(state_or_checkpoint)
    if embedded is not None:
        return embedded.model_type
    try:
        weights = _strip_ddp_prefix(_extract_model_weights_mapping(state_or_checkpoint))
    except ArtifactManifestError:
        return None
    return _infer_structural_model_type_from_weights(weights)


def _shape_dim0(tensor_like: Any) -> int | None:
    shape = getattr(tensor_like, "shape", None)
    if shape is not None and len(shape) >= 1:
        return int(shape[0])
    if isinstance(tensor_like, (list, tuple)) and tensor_like:
        return len(tensor_like)
    return None


def resolve_legacy_checkpoint_metadata(
    checkpoint_state: Mapping[str, Any] | None = None,
    *,
    verified_model_type: str | None = None,
    verified_system: str | None = None,
    verified_input_profile: str | InputProfile | None = None,
    verified_target_cols: Sequence[str] | None = None,
    verified_slot_capacity: int | None = None,
    verified_component_width: int | None = None,
    verified_use_within_block_sep: bool | None = None,
    verified_sep_value: str = "&",
    verified_within_block_sep: str | None = None,
    verified_label_map: Mapping[str, int] | Mapping[int, str] | None = None,
    verified_token_order: Sequence[str | int] | None = None,
    verified_scheme_digest: str | None = None,
    verified_encoder_revision: str = DEFAULT_ENCODER_REVISION,
    verified_tokenizer_revision: str = DEFAULT_TOKENIZER_REVISION,
    verified_max_input_length: int = DEFAULT_MAX_INPUT_LEN,
    verified_decoding_policy: Mapping[str, Any] | None = None,
    verified_calibration_version: str | None = None,
    verified_architecture_profile: Mapping[str, Any] | None = None,
    use_default_gpf_tokens: bool = False,
) -> ArtifactManifest:
    """Resolve metadata for a legacy checkpoint without guessing from ``len(state_dict)``.

    If ``checkpoint_state`` already embeds a valid ``ArtifactManifest``, returns it
    after verifying that any explicitly passed ``verified_*`` arguments agree.

    When manifest metadata is absent, requires explicit verified settings for all
    fields that cannot be safely determined from the legacy checkpoint (profile,
    slot capacity / target columns, component width, and label map if not stored
    under ``checkpoint_state['key']``), and cross-checks parameter names and head
    shapes whenever weights are supplied.
    """
    # 1. Manifest-first: if embedded manifest is present, validate against overrides.
    if checkpoint_state is not None:
        embedded = load_artifact_manifest(checkpoint_state)
        if embedded is not None:
            if verified_model_type is not None and verified_model_type != embedded.model_type:
                raise LegacyCheckpointMetadataError(
                    f"Embedded manifest model_type={embedded.model_type!r} disagrees with "
                    f"verified_model_type={verified_model_type!r}."
                )
            if verified_system is not None and str(verified_system).strip().lower() != embedded.system:
                raise LegacyCheckpointMetadataError(
                    f"Embedded manifest system={embedded.system!r} disagrees with "
                    f"verified_system={verified_system!r}."
                )
            if verified_input_profile is not None:
                vp = get_input_profile(verified_input_profile).name
                if vp != embedded.input_profile:
                    raise LegacyCheckpointMetadataError(
                        f"Embedded manifest input_profile={embedded.input_profile!r} disagrees with "
                        f"verified_input_profile={vp!r}."
                    )
            if verified_target_cols is not None and tuple(str(c) for c in verified_target_cols) != embedded.target_cols:
                raise LegacyCheckpointMetadataError(
                    f"Embedded manifest target_cols={embedded.target_cols!r} disagrees with "
                    f"verified_target_cols={tuple(str(c) for c in verified_target_cols)!r}."
                )
            if verified_slot_capacity is not None and int(verified_slot_capacity) != embedded.slot_capacity:
                raise LegacyCheckpointMetadataError(
                    f"Embedded manifest slot_capacity={embedded.slot_capacity} disagrees with "
                    f"verified_slot_capacity={verified_slot_capacity}."
                )
            if verified_component_width is not None and int(verified_component_width) != embedded.component_width:
                raise LegacyCheckpointMetadataError(
                    f"Embedded manifest component_width={embedded.component_width} disagrees with "
                    f"verified_component_width={verified_component_width}."
                )
            if verified_use_within_block_sep is not None and bool(verified_use_within_block_sep) != embedded.use_within_block_sep:
                raise LegacyCheckpointMetadataError(
                    f"Embedded manifest use_within_block_sep={embedded.use_within_block_sep} "
                    f"disagrees with verified_use_within_block_sep={verified_use_within_block_sep}."
                )
            if verified_label_map is not None:
                vlm = normalize_label_map(verified_label_map)
                if compute_label_map_digest(vlm) != embedded.label_map_digest():
                    raise LegacyCheckpointMetadataError(
                        "Embedded manifest label_map disagrees with verified_label_map."
                    )
            if verified_token_order is not None and tuple(str(t) for t in verified_token_order) != embedded.token_order:
                raise LegacyCheckpointMetadataError(
                    "Embedded manifest token_order disagrees with verified_token_order."
                )
            if verified_scheme_digest is not None:
                if (embedded.scheme_digest or "").lower() != verified_scheme_digest.strip().lower():
                    raise LegacyCheckpointMetadataError(
                        f"Embedded manifest scheme_digest={embedded.scheme_digest!r} disagrees with "
                        f"verified_scheme_digest={verified_scheme_digest!r}."
                    )
            return embedded

    # 2. Extract weights structurally (if provided) and check architecture keys (NEVER len(state_dict)).
    weights: dict[str, Any] = {}
    structural_type: str | None = None
    if checkpoint_state is not None:
        try:
            weights = _strip_ddp_prefix(_extract_model_weights_mapping(checkpoint_state))
            structural_type = _infer_structural_model_type_from_weights(weights)
        except ArtifactManifestError:
            weights = {}
            structural_type = None

    if verified_model_type is not None:
        if verified_model_type not in VALID_MODEL_TYPES:
            raise LegacyCheckpointMetadataError(
                f"Invalid verified_model_type={verified_model_type!r}; "
                f"expected one of {sorted(VALID_MODEL_TYPES)}."
            )
        if structural_type is not None and structural_type != verified_model_type:
            raise LegacyCheckpointMetadataError(
                f"Checkpoint parameter keys indicate model_type={structural_type!r}, "
                f"which contradicts verified_model_type={verified_model_type!r}."
            )
        resolved_model_type = verified_model_type
    elif structural_type is not None:
        resolved_model_type = structural_type
    else:
        raise LegacyCheckpointMetadataError(
            "Legacy checkpoint has no artifact manifest and architecture could not be "
            "unambiguously determined from parameter keys; supply explicit verified_model_type."
        )

    # 3. Require explicit verified input profile (never silently apply pst2_v2 to legacy weights).
    if verified_input_profile is None:
        raise LegacyCheckpointMetadataError(
            "Legacy checkpoint is missing artifact manifest; explicit verified_input_profile "
            "(e.g. 'legacy_pst2_v1' or 'legacy_hisco') is required."
        )
    prof = get_input_profile(verified_input_profile)
    resolved_system = str(verified_system if verified_system is not None else prof.system).strip().lower()
    if resolved_system == "hisco" and prof.system != "hisco":
        raise LegacyCheckpointMetadataError(
            f"verified_system='hisco' conflicts with verified_input_profile='{prof.name}'."
        )
    if prof.name == PST2_V2_PROFILE and is_missing_raw_value(verified_scheme_digest):
        raise LegacyCheckpointMetadataError(
            "Resolving an unmanifested checkpoint under 'pst2_v2' requires an explicit "
            "verified_scheme_digest."
        )

    # 4. Require explicit slot capacity / target_cols (legacy checkpoints did not save slot capacity!).
    if verified_target_cols is None and verified_slot_capacity is None:
        raise LegacyCheckpointMetadataError(
            "Legacy checkpoint does not record slot capacity; supply explicit "
            "verified_slot_capacity or verified_target_cols."
        )
    if verified_target_cols is not None:
        resolved_target_cols = tuple(str(c) for c in verified_target_cols)
        if not resolved_target_cols:
            raise LegacyCheckpointMetadataError("verified_target_cols must be non-empty.")
        if verified_slot_capacity is not None and int(verified_slot_capacity) != len(resolved_target_cols):
            raise LegacyCheckpointMetadataError(
                f"verified_slot_capacity ({verified_slot_capacity}) does not match "
                f"len(verified_target_cols) ({len(resolved_target_cols)})."
            )
        resolved_slot_capacity = len(resolved_target_cols)
    else:
        resolved_slot_capacity = int(verified_slot_capacity)  # type: ignore[arg-type]
        prefix = "pst2" if resolved_system == "pst" else resolved_system
        resolved_target_cols = tuple(f"{prefix}_{i}" for i in range(1, resolved_slot_capacity + 1))

    # 5. Require explicit component width (e.g. 8 for archived legacy PST2 v1, 5 for HISCO).
    if verified_component_width is None:
        raise LegacyCheckpointMetadataError(
            "Legacy checkpoint does not record component width; supply explicit "
            "verified_component_width (e.g. 8 for legacy_pst2_v1, 5 for legacy_hisco)."
        )
    resolved_width = int(verified_component_width)

    # 6. Resolve & verify label_map (from checkpoint 'key' and/or verified_label_map).
    ckpt_key = checkpoint_state.get("key") if isinstance(checkpoint_state, Mapping) else None
    ckpt_lm = normalize_label_map(ckpt_key) if isinstance(ckpt_key, Mapping) and ckpt_key else None
    verified_lm = (
        normalize_label_map(verified_label_map)
        if verified_label_map is not None
        else None
    )

    if ckpt_lm is not None and verified_lm is not None:
        if ckpt_lm != verified_lm or compute_label_map_digest(ckpt_lm) != compute_label_map_digest(verified_lm):
            raise LegacyCheckpointMetadataError(
                "verified_label_map disagrees with label map stored in legacy checkpoint 'key'."
            )
        resolved_label_map = ckpt_lm
    elif ckpt_lm is not None:
        resolved_label_map = ckpt_lm
    elif verified_lm is not None:
        resolved_label_map = verified_lm
    elif resolved_model_type in {"flat", "mix"}:
        raise LegacyCheckpointMetadataError(
            "Legacy checkpoint has no embedded 'key' mapping; supply explicit verified_label_map."
        )
    else:
        resolved_label_map = {}

    # Cross-check flat head weight dimension if present.
    for head_key in ("linear_decoder.weight", "out.weight"):
        if head_key in weights and resolved_label_map:
            dim0 = _shape_dim0(weights[head_key])
            if dim0 is not None and dim0 != len(resolved_label_map):
                raise LegacyCheckpointMetadataError(
                    f"Checkpoint {head_key} has {dim0} output classes, but label_map has "
                    f"{len(resolved_label_map)} entries."
                )

    # 7. Resolve separator settings and check label_map consistency.
    if verified_use_within_block_sep is None:
        if verified_within_block_sep is not None:
            resolved_use_wb = True
            resolved_wb: str | None = str(verified_within_block_sep)
        elif prof.name == LEGACY_HISCO_PROFILE:
            resolved_use_wb = False
            resolved_wb = None
        else:
            raise LegacyCheckpointMetadataError(
                "Legacy checkpoint requires explicit verified_use_within_block_sep "
                "(True for comma-separated PST2 codes, False otherwise)."
            )
    else:
        resolved_use_wb = bool(verified_use_within_block_sep)
        if resolved_use_wb:
            resolved_wb = "," if verified_within_block_sep is None else str(verified_within_block_sep)
        else:
            resolved_wb = None

    if not resolved_use_wb and any("," in code for code in resolved_label_map):
        raise LegacyCheckpointMetadataError(
            "Label map contains comma-separated codes, contradicting verified_use_within_block_sep=False."
        )

    # 8. Resolve token order (from checkpoint 'chars', verified_token_order, or explicit opt-in default GPF).
    ckpt_chars = checkpoint_state.get("chars") if isinstance(checkpoint_state, Mapping) else None
    if ckpt_chars is not None:
        ckpt_tokens = tuple(str(c) for c in ckpt_chars)
        if verified_token_order is not None:
            ver_tokens = tuple(str(c) for c in verified_token_order)
            if ckpt_tokens != ver_tokens:
                raise LegacyCheckpointMetadataError(
                    "verified_token_order disagrees with token list stored in legacy checkpoint 'chars'."
                )
        resolved_tokens = ckpt_tokens
    elif verified_token_order is not None:
        resolved_tokens = tuple(str(c) for c in verified_token_order)
    elif resolved_model_type == "flat":
        resolved_tokens = ()
    elif use_default_gpf_tokens:
        resolved_tokens = default_general_purpose_token_order(
            sep_value=verified_sep_value,
            within_block_sep=resolved_wb,
        )
    elif prof.name == LEGACY_HISCO_PROFILE:
        # Standard BlockyHISCOFormatter tokens: -3..9.
        resolved_tokens = tuple(str(c) for c in range(-3, 10))
    else:
        raise LegacyCheckpointMetadataError(
            "Legacy seq2seq/mix checkpoint has no embedded 'chars' vocabulary; "
            "supply explicit verified_token_order or set use_default_gpf_tokens=True."
        )

    # Cross-check decoder vocabulary head dimension if present.
    if "decoder.head.weight" in weights and resolved_tokens:
        dec_vocab = _shape_dim0(weights["decoder.head.weight"])
        # Note: Seq2SeqOccCANINE sets vocab_size = max(num_classes) + 1 = (SEP_IDX + 1 + len(tokens)) + 1.
        expected_formatter_classes = max(DEFAULT_SPECIAL_IDS.values()) + 1 + len(resolved_tokens)
        if dec_vocab is not None and dec_vocab not in {
            expected_formatter_classes,
            expected_formatter_classes + 1,
        }:
            raise LegacyCheckpointMetadataError(
                f"Checkpoint decoder.head.weight vocab dim ({dec_vocab}) does not match "
                f"resolved token_order length ({len(resolved_tokens)}, expected {expected_formatter_classes} or {expected_formatter_classes + 1})."
            )

    arch = default_architecture_profile(input_profile=prof)
    if verified_architecture_profile:
        arch.update(dict(verified_architecture_profile))

    decoding = default_decoding_policy(
        input_profile=prof,
        slot_capacity=resolved_slot_capacity,
    )
    if verified_decoding_policy:
        decoding.update(dict(verified_decoding_policy))

    return ArtifactManifest(
        schema_version=ARTIFACT_MANIFEST_SCHEMA_VERSION,
        artifact_version="legacy_resolved_v1",
        model_type=resolved_model_type,
        system=resolved_system,
        encoder_revision=verified_encoder_revision,
        tokenizer_revision=verified_tokenizer_revision,
        input_profile=prof.name,
        input_profile_version=prof.version,
        max_input_length=int(verified_max_input_length),
        target_cols=resolved_target_cols,
        slot_capacity=resolved_slot_capacity,
        component_width=resolved_width,
        sep_value=verified_sep_value,
        within_block_sep=resolved_wb,
        use_within_block_sep=resolved_use_wb,
        token_order=resolved_tokens,
        special_ids=dict(DEFAULT_SPECIAL_IDS),
        label_map=resolved_label_map,
        scheme_digest=(
            None
            if is_missing_raw_value(verified_scheme_digest)
            else str(verified_scheme_digest).strip().lower()
        ),
        decoding_policy=decoding,
        calibration_version=verified_calibration_version,
        architecture_profile=arch,
        source_metadata={
            "is_legacy_resolved": True,
            "had_embedded_key": ckpt_lm is not None,
            "had_embedded_chars": ckpt_chars is not None,
            "structural_model_type": structural_type,
        },
    )


__all__ = [
    "ARTIFACT_MANIFEST_SCHEMA_VERSION",
    "CACHE_MANIFEST_SCHEMA_VERSION",
    "DEFAULT_ARTIFACT_MANIFEST_FILENAME",
    "DEFAULT_CACHE_MANIFEST_FILENAME",
    "DEFAULT_ENCODER_REVISION",
    "DEFAULT_SPECIAL_IDS",
    "DEFAULT_TOKENIZER_REVISION",
    "REQUIRED_SPECIAL_ID_KEYS",
    "VALID_MODEL_TYPES",
    "ArtifactManifest",
    "ArtifactManifestError",
    "CacheManifest",
    "CacheManifestMismatchError",
    "CacheValidationResult",
    "LegacyCheckpointMetadataError",
    "ManifestError",
    "build_artifact_manifest",
    "build_cache_manifest",
    "compute_cache_fingerprint",
    "compute_label_map_digest",
    "default_architecture_profile",
    "default_decoding_policy",
    "default_general_purpose_token_order",
    "extract_inference_weights",
    "infer_model_type_from_state",
    "load_artifact_manifest",
    "normalize_label_map",
    "resolve_legacy_checkpoint_metadata",
    "validate_or_require_rebuild",
]
