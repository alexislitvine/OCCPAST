"""Consolidated target preparation service for OCCPAST training & fine-tuning (Package A2).

One canonical preparation pipeline callable by both ``finetune.py`` and
``OccCANINE.finetune()`` (as well as pure-Python tests and data audits).

Pure-Python importable with zero hard ``torch`` or ``pandas`` dependencies:
- Loads explicit scheme CSVs (requiring the ``label`` column under ``pst2_v2``;
  never inferring column 0 silently).
- Verifies scheme integrity against a digest-pinned ``PST2Lookup``.
- Parses ALL target slots AND ``curies`` via ``pst2_lookup.canonicalize_pst2_targets``
  without stopping at blank slots, silently dropping valid rows, or filling ``"?"``.
- Deduplicates and sorts canonically by UUID (``[A, A, B]`` -> 2 positives / 2 blocks),
  converting 8-component codes to 9-component right-zero-padded machine codes.
- Emits deterministic sequence targets, sparse flat code IDs, distinct code counts,
  occupational loss masks (handling empty/no-valid-target rows & batches safely),
  and explicit disposition / overflow / quarantine ledgers.
- Preserves an explicit legacy compatibility mode for archived HISCO and
  ``legacy_pst2_v1`` callers.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import pandas as pd
except ImportError:  # pragma: no cover - optional dependency
    pd = None  # type: ignore[assignment]

from .artifact_manifest import (
    DEFAULT_CACHE_MANIFEST_FILENAME,
    DEFAULT_SPECIAL_IDS,
    CacheManifest,
    CacheManifestMismatchError,
    CacheValidationResult,
    build_cache_manifest,
    compute_label_map_digest,
    default_general_purpose_token_order,
    normalize_label_map,
    validate_or_require_rebuild,
)
from .input_profiles import (
    LEGACY_HISCO_PROFILE,
    LEGACY_PST2_V1_PROFILE,
    PST2_V2_PROFILE,
    InputProfile,
    build_model_input,
    get_input_profile,
    is_missing_raw_value,
    make_grouping_key,
    normalize_language_tag,
)
from .provenance import (
    DISALLOWED_PST2_LABEL_SOURCES,
    ProvenanceError,
    validate_no_occpast_occupational_path,
    validate_repo_data_path,
    verify_zero_split_overlap,
)
from .pst2_lookup import (
    CANONICAL_PST2_CODE_WIDTH,
    CANONICAL_PST2_SLOT_CAPACITY,
    HARD_MAX_PREDICTED_CODES,
    LEGACY_PST2_CODE_WIDTH,
    CanonicalTargetResult,
    LookupValidationError,
    PST2Lookup,
    canonicalize_pst2_code,
    canonicalize_pst2_targets,
    compute_file_sha256,
    is_tbd_code,
    strip_pst2_prefix,
    validate_slot_capacity,
)
from .target_cleaning import clean_target_value


DISPOSITION_VALID = "valid"
DISPOSITION_EMPTY = "empty"
DISPOSITION_OVERFLOW = "overflow"
DISPOSITION_QUARANTINED = "quarantined"

DEFAULT_HELDOUT_KEYS_FILENAME = "heldout_grouping_keys.json"

PST2_V2_REQUIRED_COLUMNS: tuple[str, ...] = (
    "lang",
    "RowID",
    "occ1",
    "pst2_1",
    "pst2_2",
    "pst2_3",
    "pst2_4",
    "pst2_5",
    "synthetic_combination",
    "curies",
)


class TargetPrepError(ValueError):
    """Base error for target preparation and scheme validation failures."""


class SchemeValidationError(TargetPrepError):
    """Raised when a scheme CSV is missing required columns or conflicts with lookup."""


class CSVContractError(TargetPrepError):
    """Raised when an input dataset violates the expected CSV column contract."""


def _atomic_write_text_file(text: str, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = text.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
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


def _atomic_write_csv_rows(
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str],
    path: str | Path,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                out_row = {
                    col: "" if row.get(col) is None else row.get(col)
                    for col in fieldnames
                }
                writer.writerow(out_row)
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


def _atomic_write_jsonl(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    lines = [json.dumps(dict(r), ensure_ascii=False) for r in rows]
    content = ("\n".join(lines) + "\n") if lines else ""
    return _atomic_write_text_file(content, path)


def _read_csv_preserving_literals(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read CSV with zero NA coercion so literal 'NA' and leading zeros survive intact."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise CSVContractError(f"CSV file {path} has no header row.")
        fieldnames = list(reader.fieldnames)
        rows = [dict(row) for row in reader]
    return fieldnames, rows


def _load_rows_from_dataset(
    dataset: str | os.PathLike | Sequence[Mapping[str, Any]] | Any,
) -> tuple[list[str], list[dict[str, Any]], Path | None]:
    if isinstance(dataset, (str, os.PathLike)):
        path = Path(dataset)
        columns, rows = _read_csv_preserving_literals(path)
        return columns, rows, path

    if pd is not None and isinstance(dataset, pd.DataFrame):
        columns = [str(c) for c in dataset.columns]
        rows = dataset.to_dict(orient="records")
        return columns, rows, None

    if isinstance(dataset, Sequence) and not isinstance(dataset, (str, bytes)):
        rows_list: list[dict[str, Any]] = []
        cols_seen: dict[str, None] = {}
        for item in dataset:
            if not isinstance(item, Mapping):
                raise TypeError(f"Expected row mapping in dataset sequence, got {type(item).__name__}.")
            row_dict = dict(item)
            for k in row_dict:
                cols_seen[str(k)] = None
            rows_list.append(row_dict)
        return list(cols_seen.keys()), rows_list, None

    raise TypeError(
        f"Unsupported dataset type {type(dataset).__name__}; expected CSV path, "
        "pandas.DataFrame, or sequence of row mappings."
    )


@dataclass(frozen=True)
class SchemeTable:
    """Validated label scheme loaded from an explicit scheme CSV and/or pinned lookup."""

    profile: str
    code_col: str
    codes: tuple[str, ...]
    label_map: dict[str, int]
    index_to_code: dict[int, str]
    source_path: Path | None
    source_sha256: str | None
    lookup_sha256: str | None
    code_width: int | None

    @property
    def num_classes_flat(self) -> int:
        return len(self.label_map)


def load_scheme_csv(
    scheme_csv_path: str | Path,
    *,
    code_col: str | None = None,
    profile: str | InputProfile = PST2_V2_PROFILE,
    lookup: PST2Lookup | None = None,
    expected_lookup_sha256: str | None = None,
    require_exact_lookup_coverage: bool = True,
    allowed_data_root: str | os.PathLike | None = None,
    allowlist_manifest: str | os.PathLike | Mapping[str, Any] | None = None,
) -> SchemeTable:
    """Load and validate an explicit scheme CSV.

    Under ``pst2_v2``:
    - Rejects any path inside ``/home/alexis/OCCPAST`` or obsolete OCCPAST files;
      when ``allowed_data_root`` is supplied, requires containment inside the
      training repository.
    - Uses ``code_col`` if given, otherwise REQUIRES the explicit ``label`` column
      (NEVER silently infers column 0).
    - Excludes/rejects ``TBD``, empty cells, malformed codes, and duplicates.
    - Canonicalizes 8-component codes to 9-component right-zero-padded machine codes.
    - Verifies SHA-256 and exact code/UUID/index alignment against ``lookup`` when
      supplied.

    Under legacy profiles (``legacy_pst2_v1``, ``legacy_hisco``):
    - Preserves legacy column discovery (``label``, ``pst2_1``, ``system_code``,
      ``code``, then column 0) when ``code_col`` is omitted.
    """
    prof = get_input_profile(profile)
    path = validate_no_occpast_occupational_path(scheme_csv_path, role="scheme_csv")
    if allowed_data_root is not None:
        path = validate_repo_data_path(
            path,
            allowed_data_root=allowed_data_root,
            role="scheme_csv",
            allowlist_manifest=allowlist_manifest,
        )
    file_sha256 = compute_file_sha256(path)
    columns, rows = _read_csv_preserving_literals(path)

    if lookup is not None and expected_lookup_sha256 is not None:
        exp_norm = expected_lookup_sha256.strip().lower()
        if lookup.sha256 != exp_norm:
            raise SchemeValidationError(
                f"Pinned PST2Lookup digest mismatch: expected {exp_norm}, got {lookup.sha256}."
            )

    if prof.name == PST2_V2_PROFILE:
        resolved_col = code_col if code_col is not None else "label"
        if resolved_col not in columns:
            raise SchemeValidationError(
                f"PST2 v2 scheme CSV {path} is missing required explicit column "
                f"{resolved_col!r} (available columns: {columns}). "
                "Silent column-0 inference is disabled under pst2_v2."
            )
    else:
        if code_col is not None:
            if code_col not in columns:
                raise SchemeValidationError(
                    f"Specified scheme column {code_col!r} not found in {path} (columns: {columns})."
                )
            resolved_col = code_col
        else:
            resolved_col = next(
                (c for c in ("label", "pst2_1", "system_code", "code") if c in columns),
                columns[0],
            )

    if not rows:
        raise SchemeValidationError(f"Scheme CSV {path} contains no rows.")

    has_uuid_col = "uuid" in columns or "curie" in columns
    has_index_col = "index" in columns

    seen_codes: set[str] = set()
    staged_codes: list[tuple[str, int | None]] = []
    for row_num, row in enumerate(rows, start=2):
        raw_code = clean_target_value(row.get(resolved_col), allow_question_mark=False)
        if raw_code is None:
            raise SchemeValidationError(
                f"Scheme CSV {path} row {row_num} has empty/null code in column {resolved_col!r}."
            )
        if is_tbd_code(raw_code):
            raise SchemeValidationError(
                f"Scheme CSV {path} row {row_num} contains unassigned TBD code {raw_code!r}."
            )

        if prof.name == PST2_V2_PROFILE:
            try:
                code = canonicalize_pst2_code(
                    raw_code,
                    width=CANONICAL_PST2_CODE_WIDTH,
                    allow_shorter_than_8=False,
                )
            except LookupValidationError as exc:
                raise SchemeValidationError(
                    f"Scheme CSV {path} row {row_num} has invalid PST2 v2 code {raw_code!r}: {exc}"
                ) from exc
        else:
            code = raw_code

        if code in seen_codes:
            raise SchemeValidationError(
                f"Duplicate scheme code {code!r} at row {row_num} of {path}."
            )
        seen_codes.add(code)

        explicit_idx: int | None = None
        if has_index_col:
            raw_idx = clean_target_value(row.get("index"), allow_question_mark=False)
            if raw_idx is not None:
                try:
                    explicit_idx = int(raw_idx)
                except ValueError as exc:
                    raise SchemeValidationError(
                        f"Non-integer index {raw_idx!r} at row {row_num} of {path}."
                    ) from exc

        if lookup is not None:
            rec = lookup.by_machine_code.get(code)
            if rec is None:
                raise SchemeValidationError(
                    f"Scheme CSV {path} row {row_num} code {code!r} does not exist in "
                    f"pinned PST2Lookup (sha256={lookup.sha256[:12]}...)."
                )
            if has_uuid_col:
                raw_uid = clean_target_value(
                    row.get("uuid") if "uuid" in columns else row.get("curie"),
                    allow_question_mark=False,
                )
                if raw_uid is not None and strip_pst2_prefix(raw_uid) != rec.uuid:
                    raise SchemeValidationError(
                        f"Conflicting UUID mapping at row {row_num} of {path}: "
                        f"code {code!r} maps to {rec.uuid!r} in lookup, "
                        f"but scheme CSV declares {strip_pst2_prefix(raw_uid)!r}."
                    )
            if explicit_idx is not None and explicit_idx != rec.index:
                raise SchemeValidationError(
                    f"Conflicting index at row {row_num} of {path}: code {code!r} has "
                    f"lookup index {rec.index}, but scheme CSV declares {explicit_idx}."
                )
            staged_codes.append((code, rec.index))
        else:
            staged_codes.append((code, explicit_idx))

    if lookup is not None and require_exact_lookup_coverage:
        lookup_codes = set(lookup.by_machine_code.keys())
        if seen_codes != lookup_codes:
            missing = sorted(lookup_codes - seen_codes)[:5]
            extra = sorted(seen_codes - lookup_codes)[:5]
            raise SchemeValidationError(
                f"Scheme CSV {path} does not cover the exact pinned PST2Lookup inventory "
                f"(missing={missing}, extra={extra})."
            )

    if lookup is not None:
        staged_codes.sort(key=lambda item: int(item[1]))  # type: ignore[arg-type]
        label_map = {code: int(idx) for code, idx in staged_codes}  # type: ignore[arg-type]
    elif all(idx is not None for _, idx in staged_codes):
        indices = [int(idx) for _, idx in staged_codes if idx is not None]
        if len(set(indices)) != len(staged_codes):
            raise SchemeValidationError(f"Duplicate explicit indices in scheme CSV {path}.")
        staged_codes.sort(key=lambda item: int(item[1]))  # type: ignore[arg-type]
        label_map = {code: int(idx) for code, idx in staged_codes}  # type: ignore[arg-type]
    else:
        ordered = sorted(code for code, _ in staged_codes)
        label_map = {code: idx for idx, code in enumerate(ordered)}

    label_map = normalize_label_map(label_map)
    ordered_by_idx = sorted(label_map.items(), key=lambda kv: kv[1])
    codes_tuple = tuple(code for code, _ in ordered_by_idx)
    index_to_code = {idx: code for code, idx in ordered_by_idx}

    return SchemeTable(
        profile=prof.name,
        code_col=resolved_col,
        codes=codes_tuple,
        label_map=label_map,
        index_to_code=index_to_code,
        source_path=path,
        source_sha256=file_sha256,
        lookup_sha256=lookup.sha256 if lookup is not None else None,
        code_width=(
            lookup.code_width
            if lookup is not None
            else prof.canonical_code_width
        ),
    )


def _build_token_mapping(
    formatter: Any | None,
    *,
    sep_value: str,
    within_block_sep: str | None,
) -> tuple[dict[str, int], dict[str, int]]:
    if formatter is not None and hasattr(formatter, "map_char_idx"):
        special_ids = dict(DEFAULT_SPECIAL_IDS)
        if hasattr(formatter, "special_ids"):
            special_ids = {str(k).lower(): int(v) for k, v in formatter.special_ids.items()}
        return dict(formatter.map_char_idx), special_ids

    tokens = default_general_purpose_token_order(
        sep_value=sep_value,
        within_block_sep=within_block_sep,
    )
    offset = max(DEFAULT_SPECIAL_IDS.values()) + 1
    map_char_idx = {tok: offset + idx for idx, tok in enumerate(tokens)}
    return map_char_idx, dict(DEFAULT_SPECIAL_IDS)


def encode_canonical_sequence(
    machine_codes: Sequence[str],
    *,
    slot_capacity: int = CANONICAL_PST2_SLOT_CAPACITY,
    component_width: int = CANONICAL_PST2_CODE_WIDTH,
    map_char_idx: Mapping[str, int] | None = None,
    within_block_sep: str | None = ",",
    special_ids: Mapping[str, int] | None = None,
    max_num_codes: int | None = None,
) -> tuple[int, ...]:
    """Deterministically encode canonical fixed-width machine codes into token IDs.

    Layout: ``[BOS] + block_1 + ... + block_k + [PAD] * ((slot_capacity - k) * component_width) + [EOS]``.
    - Empty ``machine_codes`` produces ``[BOS] + [PAD] * (slot_capacity * component_width) + [EOS]``
      (never filling ``"?"``).
    - Every emitted code block has exact width ``component_width`` of real tokens
      (never internal ``EOS`` or ``PAD``).
    """
    if slot_capacity < 1 or slot_capacity > HARD_MAX_PREDICTED_CODES:
        raise ValueError(
            f"slot_capacity must be within [1, {HARD_MAX_PREDICTED_CODES}], got {slot_capacity}."
        )
    if component_width < 1:
        raise ValueError(f"component_width must be >= 1, got {component_width}.")
    cap = slot_capacity if max_num_codes is None else int(max_num_codes)
    if cap < 1 or cap > slot_capacity or cap > HARD_MAX_PREDICTED_CODES:
        raise ValueError(
            f"max_num_codes ({cap}) must be within [1, {min(slot_capacity, HARD_MAX_PREDICTED_CODES)}]."
        )
    if len(machine_codes) > cap:
        raise ValueError(
            f"Cannot encode {len(machine_codes)} codes within active cap {cap}."
        )

    sp = dict(DEFAULT_SPECIAL_IDS)
    if special_ids is not None:
        sp = {str(k).lower(): int(v) for k, v in special_ids.items()}
    special_set = set(sp.values())

    if map_char_idx is None:
        token_map, _ = _build_token_mapping(
            None,
            sep_value="&",
            within_block_sep=within_block_sep,
        )
    else:
        token_map = dict(map_char_idx)

    seq: list[int] = [sp["bos"]]
    for code in machine_codes:
        parts = (
            [p.strip() for p in str(code).split(within_block_sep)]
            if within_block_sep is not None
            else list(str(code))
        )
        if len(parts) != component_width:
            raise ValueError(
                f"Canonical machine code {code!r} has {len(parts)} components; "
                f"expected exact component_width={component_width}."
            )
        for tok in parts:
            if tok not in token_map:
                raise KeyError(f"Token {tok!r} from code {code!r} is missing from token vocabulary.")
            tok_id = int(token_map[tok])
            if tok_id in special_set:
                raise ValueError(
                    f"Token {tok!r} maps to special ID {tok_id}, colliding with {sp}."
                )
            seq.append(tok_id)

    pad_len = (slot_capacity - len(machine_codes)) * component_width
    seq.extend([sp["pad"]] * pad_len)
    seq.append(sp["eos"])
    return tuple(seq)


@dataclass(frozen=True)
class PreparedTargetRecord:
    """One prepared training/validation record with deterministic targets & disposition."""

    row_index: int
    row_id: str
    raw_text: str | None
    normalized_text: str
    lang: str
    model_input: str
    is_overlength: bool
    truncated_token_count: int
    disposition: str  # "valid", "empty", "overflow", "quarantined"
    occupational_loss_mask: bool
    distinct_uuids: tuple[str, ...]
    distinct_curies: tuple[str, ...]
    distinct_machine_codes: tuple[str, ...]
    distinct_exact_codes: tuple[str, ...]
    sparse_flat_ids: tuple[int, ...]
    distinct_count: int
    padded_slots: tuple[str | None, ...]
    sequence_target: tuple[int, ...]
    had_duplicates: bool
    is_overflow: bool
    issues: tuple[str, ...] = ()
    issue_details: tuple[dict[str, Any], ...] = ()
    foreign_curies: tuple[str, ...] = ()
    raw_slots: tuple[str | None, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LedgerEntry:
    """Structured audit record for overflow, quarantine, or empty dispositions."""

    row_index: int
    row_id: str
    disposition: str
    lang: str
    raw_text: str | None
    issues: tuple[str, ...]
    distinct_count: int
    slot_capacity: int
    distinct_uuids: tuple[str, ...]
    distinct_curies: tuple[str, ...]
    distinct_exact_codes: tuple[str, ...]
    distinct_machine_codes: tuple[str, ...]
    raw_slots: tuple[str | None, ...]
    raw_curies: str | None
    issue_details: tuple[dict[str, Any], ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_index": self.row_index,
            "row_id": self.row_id,
            "disposition": self.disposition,
            "lang": self.lang,
            "raw_text": self.raw_text,
            "issues": list(self.issues),
            "distinct_count": self.distinct_count,
            "slot_capacity": self.slot_capacity,
            "distinct_uuids": list(self.distinct_uuids),
            "distinct_curies": list(self.distinct_curies),
            "distinct_exact_codes": list(self.distinct_exact_codes),
            "distinct_machine_codes": list(self.distinct_machine_codes),
            "raw_slots": list(self.raw_slots),
            "raw_curies": self.raw_curies,
            "issue_details": [dict(d) for d in self.issue_details],
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True)
class DispositionSummary:
    """Reconciled row-level counts across every disposition and issue category."""

    total_rows: int
    valid_rows: int
    empty_rows: int
    overflow_rows: int
    quarantined_rows: int
    rows_with_duplicates: int
    overlength_rows: int
    distinct_count_histogram: dict[int, int]
    issue_counts: dict[str, int]
    lost_overflow_uuids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "empty_rows": self.empty_rows,
            "overflow_rows": self.overflow_rows,
            "quarantined_rows": self.quarantined_rows,
            "reconciled_total": (
                self.valid_rows + self.empty_rows + self.overflow_rows + self.quarantined_rows
            ),
            "rows_with_duplicates": self.rows_with_duplicates,
            "overlength_rows": self.overlength_rows,
            "distinct_count_histogram": {
                str(k): v for k, v in sorted(self.distinct_count_histogram.items())
            },
            "issue_counts": dict(sorted(self.issue_counts.items())),
            "lost_overflow_uuid_count": len(self.lost_overflow_uuids),
            "lost_overflow_uuids": list(self.lost_overflow_uuids),
        }


@dataclass(frozen=True)
class PreparedDatasetResult:
    """Complete output of canonical target preparation."""

    profile: str
    target_cols: tuple[str, ...]
    slot_capacity: int
    component_width: int
    label_map: dict[str, int]
    index_to_code: dict[int, str]
    scheme_digest: str | None
    records: tuple[PreparedTargetRecord, ...]
    valid_records: tuple[PreparedTargetRecord, ...]
    empty_records: tuple[PreparedTargetRecord, ...]
    overflow_ledger: tuple[LedgerEntry, ...]
    quarantine_ledger: tuple[LedgerEntry, ...]
    summary: DispositionSummary
    provenance_columns: tuple[str, ...]
    input_source_path: Path | None = None
    scheme_source_path: Path | None = None


@dataclass(frozen=True)
class PreparedFinetuningArtifacts:
    """Artifacts written/reused by ``prepare_and_write_finetuning_data``."""

    save_path: Path
    train_csv_path: Path
    val_csv_path: Path
    key_csv_path: Path
    cache_manifest_path: Path
    disposition_summary_path: Path | None
    quarantine_ledger_path: Path | None
    overflow_audit_path: Path | None
    label_map: dict[str, int]
    cache_manifest: CacheManifest
    cache_validation: CacheValidationResult
    reused_cache: bool
    prepared_result: PreparedDatasetResult | None = None
    heldout_grouping_keys_path: Path | None = None


def _discover_pst2_slot_columns(columns: Sequence[str], target_cols: Sequence[str]) -> list[str]:
    """Return all original slot columns to parse, including any 6th+ slot columns present."""
    ordered: list[str] = list(target_cols)
    seen = set(ordered)
    extra_numbered: list[tuple[int, str]] = []
    for col in columns:
        if col in seen:
            continue
        if col.startswith("pst2_"):
            suffix = col[len("pst2_") :]
            if suffix.isdigit():
                extra_numbered.append((int(suffix), col))
    for _, col in sorted(extra_numbered):
        ordered.append(col)
    return ordered


def _make_ledger_entry(
    record: PreparedTargetRecord,
    *,
    slot_capacity: int,
    raw_curies: str | None,
) -> LedgerEntry:
    return LedgerEntry(
        row_index=record.row_index,
        row_id=record.row_id,
        disposition=record.disposition,
        lang=record.lang,
        raw_text=record.raw_text,
        issues=record.issues,
        distinct_count=record.distinct_count,
        slot_capacity=slot_capacity,
        distinct_uuids=record.distinct_uuids,
        distinct_curies=record.distinct_curies,
        distinct_exact_codes=record.distinct_exact_codes,
        distinct_machine_codes=record.distinct_machine_codes,
        raw_slots=record.raw_slots,
        raw_curies=raw_curies,
        issue_details=record.issue_details,
        provenance=record.provenance,
    )


def _prepare_legacy_targets(
    columns: list[str],
    rows: list[dict[str, Any]],
    *,
    prof: InputProfile,
    input_col: str,
    target_cols: tuple[str, ...],
    slot_capacity: int,
    component_width: int,
    language: str,
    language_col: str | None,
    row_id_col: str,
    scheme_table: SchemeTable | None,
    formatter: Any | None,
    drop_bad_rows: bool,
    allow_codes_shorter_than_block_size: bool,
    fill_missing_first_slot_with_question_mark: bool,
    preserve_line_breaks: bool | None,
    input_source_path: Path | None,
) -> PreparedDatasetResult:
    """Explicit legacy compatibility preparation path for HISCO / legacy_pst2_v1."""
    use_wb_sep = prof.system != "hisco"
    within_block_sep = "," if use_wb_sep else None
    sep_value = getattr(formatter, "sep_value", "&") if formatter is not None else "&"
    token_map, special_ids = _build_token_mapping(
        formatter,
        sep_value=sep_value,
        within_block_sep=within_block_sep,
    )

    reserved_cols = {input_col, *target_cols}
    if language_col is not None:
        reserved_cols.add(language_col)
    provenance_cols = tuple(c for c in columns if c not in reserved_cols)

    # First pass: clean slot cells and discover codes if no scheme_table was passed.
    staged: list[tuple[int, dict[str, Any], list[str | None], list[str], list[str], list[dict[str, Any]]]] = []
    discovered_codes: set[str] = set()

    for row_idx, row in enumerate(rows):
        raw_slots = [
            clean_target_value(
                row.get(col),
                allow_question_mark=True,
            )
            for col in target_cols
        ]
        # Legacy first-slot '?' fill only if explicitly requested in legacy mode.
        if fill_missing_first_slot_with_question_mark and raw_slots and raw_slots[0] is None:
            raw_slots[0] = "?"

        issues: list[str] = []
        details: list[dict[str, Any]] = []
        valid_codes: list[str] = []

        for slot_i, val in enumerate(raw_slots, start=1):
            if val is None:
                continue
            if is_tbd_code(val):
                issues.append("tbd")
                details.append({"slot": slot_i, "issue": "tbd", "value": val})
                continue
            parts = [p.strip() for p in val.split(",")] if use_wb_sep else list(val)
            if len(parts) > component_width:
                issues.append("malformed_code")
                details.append({"slot": slot_i, "issue": "exceeds_block_size", "value": val})
                continue
            if len(parts) < component_width and not allow_codes_shorter_than_block_size and val != "?":
                issues.append("short_code")
                details.append({"slot": slot_i, "issue": "shorter_than_block_size", "value": val})
                continue
            if any(p not in token_map for p in parts):
                issues.append("malformed_code")
                details.append({"slot": slot_i, "issue": "unknown_token", "value": val})
                continue
            valid_codes.append(val)
            discovered_codes.add(val)

        staged.append((row_idx, row, raw_slots, valid_codes, issues, details))

    if scheme_table is not None:
        merged_codes = sorted(set(scheme_table.label_map.keys()) | discovered_codes)
        label_map = dict(scheme_table.label_map)
        next_idx = max(label_map.values(), default=-1) + 1
        for code in merged_codes:
            if code not in label_map:
                label_map[code] = next_idx
                next_idx += 1
    else:
        label_map = {code: idx for idx, code in enumerate(sorted(discovered_codes))}
    index_to_code = {idx: code for code, idx in label_map.items()}

    records: list[PreparedTargetRecord] = []
    valid_records: list[PreparedTargetRecord] = []
    empty_records: list[PreparedTargetRecord] = []
    quarantine_ledger: list[LedgerEntry] = []
    issue_counts: dict[str, int] = {}
    count_hist: dict[int, int] = {}
    rows_with_dups = 0
    overlength_rows = 0

    for row_idx, row, raw_slots, valid_codes, issues, details in staged:
        row_id_raw = row.get(row_id_col)
        row_id = str(row_idx) if is_missing_raw_value(row_id_raw) or str(row_id_raw).strip() == "" else str(row_id_raw)
        raw_lang = row.get(language_col) if language_col is not None else language
        prepared_in = build_model_input(
            row.get(input_col),
            lang=raw_lang,
            profile=prof,
            preserve_line_breaks=preserve_line_breaks,
            stage="model",
        )
        if prepared_in.is_overlength:
            overlength_rows += 1

        provenance = {c: row.get(c) for c in provenance_cols}
        unique_issues = tuple(dict.fromkeys(issues))
        for iss in unique_issues:
            issue_counts[iss] = issue_counts.get(iss, 0) + 1

        distinct_codes = tuple(dict.fromkeys(valid_codes))
        had_dups = len(distinct_codes) != len(valid_codes)
        if had_dups:
            rows_with_dups += 1

        if unique_issues:
            if not drop_bad_rows and ("malformed_code" in unique_issues or "short_code" in unique_issues):
                raise TargetPrepError(
                    f"Legacy target validation failed at row {row_idx} (row_id={row_id}): "
                    f"issues={unique_issues}, details={details}"
                )
            disposition = DISPOSITION_QUARANTINED
            occ_mask = False
            padded_slots: tuple[str | None, ...] = tuple([None] * slot_capacity)
            seq_target = (
                special_ids["bos"],
                *([special_ids["pad"]] * (slot_capacity * component_width)),
                special_ids["eos"],
            )
            sparse_ids: tuple[int, ...] = ()
            distinct_cnt = 0
        elif not distinct_codes:
            disposition = DISPOSITION_EMPTY
            occ_mask = False
            padded_slots = tuple([None] * slot_capacity)
            seq_target = (
                special_ids["bos"],
                *([special_ids["pad"]] * (slot_capacity * component_width)),
                special_ids["eos"],
            )
            sparse_ids = ()
            distinct_cnt = 0
        else:
            disposition = DISPOSITION_VALID
            occ_mask = True
            padded = list(distinct_codes[:slot_capacity])
            padded.extend([None] * (slot_capacity - len(padded)))
            padded_slots = tuple(padded)
            # Encode legacy sequence (EOS-padding within block if shorter than width).
            seq_list: list[int] = [special_ids["bos"]]
            for code in distinct_codes[:slot_capacity]:
                parts = [p.strip() for p in code.split(",")] if use_wb_sep else list(code)
                block = [token_map[p] for p in parts]
                block.extend([special_ids["eos"]] * (component_width - len(block)))
                seq_list.extend(block)
            seq_list.extend([special_ids["pad"]] * ((slot_capacity - len(distinct_codes[:slot_capacity])) * component_width))
            seq_list.append(special_ids["eos"])
            seq_target = tuple(seq_list)
            sparse_ids = tuple(sorted(label_map[c] for c in distinct_codes))
            distinct_cnt = len(distinct_codes)

        count_hist[distinct_cnt] = count_hist.get(distinct_cnt, 0) + 1
        rec = PreparedTargetRecord(
            row_index=row_idx,
            row_id=row_id,
            raw_text=prepared_in.raw_text,
            normalized_text=prepared_in.normalized_text,
            lang=prepared_in.normalized_lang,
            model_input=prepared_in.model_input,
            is_overlength=prepared_in.is_overlength,
            truncated_token_count=prepared_in.truncated_token_count,
            disposition=disposition,
            occupational_loss_mask=occ_mask,
            distinct_uuids=(),
            distinct_curies=(),
            distinct_machine_codes=distinct_codes if disposition == DISPOSITION_VALID else (),
            distinct_exact_codes=distinct_codes if disposition == DISPOSITION_VALID else (),
            sparse_flat_ids=sparse_ids,
            distinct_count=distinct_cnt,
            padded_slots=padded_slots,
            sequence_target=seq_target,
            had_duplicates=had_dups,
            is_overflow=False,
            issues=unique_issues,
            issue_details=tuple(details),
            raw_slots=tuple(raw_slots),
            provenance=provenance,
        )
        records.append(rec)
        if disposition == DISPOSITION_VALID:
            valid_records.append(rec)
        elif disposition == DISPOSITION_EMPTY:
            empty_records.append(rec)
        else:
            quarantine_ledger.append(
                _make_ledger_entry(rec, slot_capacity=slot_capacity, raw_curies=None)
            )

    summary = DispositionSummary(
        total_rows=len(records),
        valid_rows=len(valid_records),
        empty_rows=len(empty_records),
        overflow_rows=0,
        quarantined_rows=len(quarantine_ledger),
        rows_with_duplicates=rows_with_dups,
        overlength_rows=overlength_rows,
        distinct_count_histogram=count_hist,
        issue_counts=issue_counts,
        lost_overflow_uuids=(),
    )
    return PreparedDatasetResult(
        profile=prof.name,
        target_cols=target_cols,
        slot_capacity=slot_capacity,
        component_width=component_width,
        label_map=label_map,
        index_to_code=index_to_code,
        scheme_digest=scheme_table.lookup_sha256 if scheme_table is not None else None,
        records=tuple(records),
        valid_records=tuple(valid_records),
        empty_records=tuple(empty_records),
        overflow_ledger=(),
        quarantine_ledger=tuple(quarantine_ledger),
        summary=summary,
        provenance_columns=provenance_cols,
        input_source_path=input_source_path,
        scheme_source_path=scheme_table.source_path if scheme_table is not None else None,
    )


def prepare_targets(
    dataset: str | os.PathLike | Sequence[Mapping[str, Any]] | Any,
    *,
    profile: str | InputProfile = PST2_V2_PROFILE,
    input_col: str = "occ1",
    target_cols: Sequence[str] | None = None,
    language: str = "unk",
    language_col: str | None = "lang",
    curies_col: str | None = "curies",
    row_id_col: str = "RowID",
    lookup: PST2Lookup | str | os.PathLike | None = None,
    expected_lookup_sha256: str | None = None,
    scheme_csv_path: str | os.PathLike | None = None,
    scheme_code_col: str | None = None,
    slot_capacity: int | None = None,
    component_width: int | None = None,
    formatter: Any | None = None,
    strict_csv_contract: bool = False,
    drop_bad_rows: bool = False,
    allow_codes_shorter_than_block_size: bool = False,
    fill_missing_first_slot_with_question_mark: bool = False,
    preserve_line_breaks: bool | None = None,
    allowed_data_root: str | os.PathLike | None = None,
    allowlist_manifest: str | os.PathLike | Mapping[str, Any] | None = None,
) -> PreparedDatasetResult:
    """Canonical target preparation service for both CLI ``finetune.py`` and ``OccCANINE.finetune()``.

    Under ``pst2_v2``:
    - Enforces Req 1 provenance: rejects any dataset/lookup/scheme inside
      ``/home/alexis/OCCPAST`` or obsolete archive paths, and when
      ``allowed_data_root`` is provided, requires strict ``realpath`` containment
      inside the designated training repository.
    - Enforces Req 3 hard capacity: exact 5 output slots (``slot_capacity == 5``)
      with 9 hierarchy components; rows with >5 labels go to the overflow audit
      ledger with full target sets (never silently truncated).
    - Requires a digest-verified ``PST2Lookup`` (instance or JSON path).
    - Validates an optional explicit scheme CSV (requiring the ``label`` column
      unless ``scheme_code_col`` is explicitly given) against ``lookup``.
    - Parses ALL original slot columns (including any 6th+ slots present) AND
      ``curies`` via ``pst2_lookup.canonicalize_pst2_targets``.
    - Deduplicates & sorts canonically by UUID (``[A, A, B]`` -> 2 positives,
      2 sequence blocks), converting 8-component codes to 9-component
      right-zero-padded machine codes.
    - Never silently drops valid rows, never stops at blanks, never fills ``"?"``,
      and never silently truncates overflow (> ``slot_capacity``).
    - Emits deterministic sequence targets, sparse flat code IDs, distinct code
      counts, ``occupational_loss_mask``, and explicit overflow/quarantine ledgers.
    """
    prof = get_input_profile(profile)
    if isinstance(dataset, (str, os.PathLike)):
        validated_ds = validate_no_occpast_occupational_path(dataset, role="dataset")
        if allowed_data_root is not None:
            validated_ds = validate_repo_data_path(
                validated_ds,
                allowed_data_root=allowed_data_root,
                role="dataset",
                allowlist_manifest=allowlist_manifest,
            )
        dataset = validated_ds

    columns, rows, input_source_path = _load_rows_from_dataset(dataset)

    if input_col not in columns:
        raise CSVContractError(
            f"Input text column {input_col!r} not found in dataset columns {columns}."
        )
    if language_col is not None and language_col not in columns:
        if prof.name == PST2_V2_PROFILE and strict_csv_contract:
            raise CSVContractError(
                f"Required language column {language_col!r} not found in dataset columns {columns}."
            )
        language_col = None

    resolved_capacity = (
        int(slot_capacity)
        if slot_capacity is not None
        else (
            len(target_cols)
            if target_cols is not None
            else (
                int(getattr(formatter, "max_num_codes", prof.default_slot_capacity))
                if formatter is not None
                else prof.default_slot_capacity
            )
        )
    )
    try:
        resolved_capacity = validate_slot_capacity(resolved_capacity, profile=prof)
    except LookupValidationError as exc:
        raise TargetPrepError(str(exc)) from exc

    if target_cols is not None:
        resolved_target_cols = tuple(str(c) for c in target_cols)
    elif formatter is not None and getattr(formatter, "target_cols", None):
        resolved_target_cols = tuple(str(c) for c in formatter.target_cols)
    else:
        prefix = "pst2" if prof.system == "pst" else prof.system
        resolved_target_cols = tuple(f"{prefix}_{i}" for i in range(1, resolved_capacity + 1))

    if len(resolved_target_cols) != resolved_capacity:
        raise TargetPrepError(
            f"len(target_cols) ({len(resolved_target_cols)}) must equal slot_capacity ({resolved_capacity})."
        )

    # Resolve lookup if provided.
    resolved_lookup: PST2Lookup | None = None
    if lookup is not None:
        if isinstance(lookup, PST2Lookup):
            if lookup.source_path is not None and prof.name == PST2_V2_PROFILE:
                validate_no_occpast_occupational_path(lookup.source_path, role="pst2_lookup")
                if allowed_data_root is not None:
                    validate_repo_data_path(
                        lookup.source_path,
                        allowed_data_root=allowed_data_root,
                        role="pst2_lookup",
                        allowlist_manifest=allowlist_manifest,
                    )
            if expected_lookup_sha256 is not None:
                exp_norm = expected_lookup_sha256.strip().lower()
                if lookup.sha256 != exp_norm:
                    raise SchemeValidationError(
                        f"Provided PST2Lookup digest {lookup.sha256} does not match "
                        f"expected_lookup_sha256 {exp_norm}."
                    )
            resolved_lookup = lookup
        else:
            lookup_path = validate_no_occpast_occupational_path(lookup, role="pst2_lookup")
            if allowed_data_root is not None:
                lookup_path = validate_repo_data_path(
                    lookup_path,
                    allowed_data_root=allowed_data_root,
                    role="pst2_lookup",
                    allowlist_manifest=allowlist_manifest,
                )
            resolved_lookup = PST2Lookup.from_json_file(
                lookup_path,
                profile=prof,
                expected_sha256=expected_lookup_sha256,
            )

    # Load optional scheme CSV.
    scheme_table: SchemeTable | None = None
    if scheme_csv_path is not None:
        scheme_table = load_scheme_csv(
            scheme_csv_path,
            code_col=scheme_code_col,
            profile=prof,
            lookup=resolved_lookup,
            expected_lookup_sha256=expected_lookup_sha256,
            require_exact_lookup_coverage=(prof.name == PST2_V2_PROFILE),
            allowed_data_root=allowed_data_root,
            allowlist_manifest=allowlist_manifest,
        )

    # Legacy compatibility path for HISCO / legacy_pst2_v1.
    if prof.name != PST2_V2_PROFILE:
        missing_tcols = [c for c in resolved_target_cols if c not in columns]
        if missing_tcols:
            raise CSVContractError(
                f"Dataset is missing target column(s) {missing_tcols} (available: {columns})."
            )
        resolved_width = (
            int(component_width)
            if component_width is not None
            else (
                int(getattr(formatter, "block_size", prof.canonical_code_width or LEGACY_PST2_CODE_WIDTH))
                if formatter is not None
                else (prof.canonical_code_width or LEGACY_PST2_CODE_WIDTH)
            )
        )
        return _prepare_legacy_targets(
            columns,
            rows,
            prof=prof,
            input_col=input_col,
            target_cols=resolved_target_cols,
            slot_capacity=resolved_capacity,
            component_width=resolved_width,
            language=language,
            language_col=language_col,
            row_id_col=row_id_col,
            scheme_table=scheme_table,
            formatter=formatter,
            drop_bad_rows=drop_bad_rows,
            allow_codes_shorter_than_block_size=allow_codes_shorter_than_block_size,
            fill_missing_first_slot_with_question_mark=fill_missing_first_slot_with_question_mark,
            preserve_line_breaks=preserve_line_breaks,
            input_source_path=input_source_path,
        )

    # Strict canonical PST2 v2 path.
    if resolved_lookup is None:
        raise TargetPrepError(
            "PST2 v2 target preparation requires a digest-verified PST2Lookup "
            "(pass lookup=PST2Lookup(...) or lookup=<path-to-PST2_Code_Lookup.json>)."
        )
    if resolved_lookup.profile != PST2_V2_PROFILE:
        raise TargetPrepError(
            f"PST2 v2 target preparation requires a pst2_v2 lookup, got profile={resolved_lookup.profile!r}."
        )

    resolved_width = (
        int(component_width)
        if component_width is not None
        else CANONICAL_PST2_CODE_WIDTH
    )
    if resolved_width != CANONICAL_PST2_CODE_WIDTH:
        raise TargetPrepError(
            f"pst2_v2 requires component_width={CANONICAL_PST2_CODE_WIDTH}, got {resolved_width}."
        )

    if strict_csv_contract:
        required_cols = set(PST2_V2_REQUIRED_COLUMNS) | set(resolved_target_cols) | {input_col}
        missing_contract = sorted(required_cols - set(columns))
        if missing_contract:
            raise CSVContractError(
                f"Dataset violates PST2 v2 CSV contract; missing required column(s): {missing_contract}."
            )

    has_curies_col = curies_col is not None and curies_col in columns
    present_slot_cols = [c for c in resolved_target_cols if c in columns]
    if not present_slot_cols and not has_curies_col:
        raise CSVContractError(
            f"Dataset contains neither target slot columns {list(resolved_target_cols)} "
            f"nor curies column {curies_col!r}."
        )
    all_slot_cols = _discover_pst2_slot_columns(columns, present_slot_cols) if present_slot_cols else []

    label_map = (
        dict(scheme_table.label_map)
        if scheme_table is not None
        else resolved_lookup.to_machine_code_to_index()
    )
    index_to_code = {idx: code for code, idx in sorted(label_map.items(), key=lambda kv: kv[1])}

    token_map, special_ids = _build_token_mapping(
        formatter,
        sep_value=getattr(formatter, "sep_value", "&") if formatter is not None else "&",
        within_block_sep=",",
    )

    reserved_cols = {input_col, *all_slot_cols}
    if language_col is not None:
        reserved_cols.add(language_col)
    provenance_cols = tuple(c for c in columns if c not in reserved_cols)

    records: list[PreparedTargetRecord] = []
    valid_records: list[PreparedTargetRecord] = []
    empty_records: list[PreparedTargetRecord] = []
    overflow_ledger: list[LedgerEntry] = []
    quarantine_ledger: list[LedgerEntry] = []

    issue_counts: dict[str, int] = {}
    count_hist: dict[int, int] = {}
    lost_overflow_uuids: set[str] = set()
    rows_with_dups = 0
    overlength_rows = 0

    for row_idx, row in enumerate(rows):
        row_id_raw = row.get(row_id_col)
        row_id = (
            str(row_idx)
            if is_missing_raw_value(row_id_raw) or str(row_id_raw).strip() == ""
            else str(row_id_raw)
        )
        raw_lang = row.get(language_col) if language_col is not None else language
        prepared_in = build_model_input(
            row.get(input_col),
            lang=raw_lang,
            profile=prof,
            preserve_line_breaks=preserve_line_breaks,
            stage="model",
        )
        if prepared_in.is_overlength:
            overlength_rows += 1

        slot_values = [row.get(col) for col in all_slot_cols] if all_slot_cols else None
        raw_curies_val = row.get(curies_col) if has_curies_col else None
        raw_curies_str = None if is_missing_raw_value(raw_curies_val) else str(raw_curies_val)

        canon: CanonicalTargetResult = canonicalize_pst2_targets(
            slot_values,
            resolved_lookup,
            curies=raw_curies_val if has_curies_col else None,
            slot_capacity=resolved_capacity,
        )

        # Reject rows declaring PST2 labels derived from HISCO/OCCMOD/crosswalks.
        disallowed_src_val: str | None = None
        for src_col in (
            "label_source",
            "pst2_source",
            "label_derivation",
            "derivation_method",
            "pst2_derivation",
        ):
            raw_src_v = row.get(src_col)
            if not is_missing_raw_value(raw_src_v) and str(raw_src_v).strip() != "":
                norm_src_v = str(raw_src_v).strip().lower().replace("-", "_").replace(" ", "_")
                if norm_src_v in DISALLOWED_PST2_LABEL_SOURCES:
                    disallowed_src_val = str(raw_src_v)
                    break

        if disallowed_src_val is not None:
            canon = replace(
                canon,
                disposition=DISPOSITION_QUARANTINED,
                padded_slots=tuple([None] * resolved_capacity),
                issues=tuple(dict.fromkeys((*canon.issues, "disallowed_derived_pst2_label"))),
                issue_details=(
                    *canon.issue_details,
                    {"issue": "disallowed_derived_pst2_label", "label_source": disallowed_src_val},
                ),
            )

        if canon.had_duplicates:
            rows_with_dups += 1
        for iss in canon.issues:
            issue_counts[iss] = issue_counts.get(iss, 0) + 1

        if canon.disposition == DISPOSITION_VALID:
            occ_mask = True
            sparse_ids = tuple(sorted(label_map[code] for code in canon.distinct_machine_codes))
            seq_target = encode_canonical_sequence(
                canon.distinct_machine_codes,
                slot_capacity=resolved_capacity,
                component_width=resolved_width,
                map_char_idx=token_map,
                within_block_sep=",",
                special_ids=special_ids,
            )
        else:
            occ_mask = False
            sparse_ids = ()
            seq_target = encode_canonical_sequence(
                (),
                slot_capacity=resolved_capacity,
                component_width=resolved_width,
                map_char_idx=token_map,
                within_block_sep=",",
                special_ids=special_ids,
            )

        count_hist[canon.distinct_count] = count_hist.get(canon.distinct_count, 0) + 1
        provenance = {c: row.get(c) for c in provenance_cols}

        rec = PreparedTargetRecord(
            row_index=row_idx,
            row_id=row_id,
            raw_text=prepared_in.raw_text,
            normalized_text=prepared_in.normalized_text,
            lang=prepared_in.normalized_lang,
            model_input=prepared_in.model_input,
            is_overlength=prepared_in.is_overlength,
            truncated_token_count=prepared_in.truncated_token_count,
            disposition=canon.disposition,
            occupational_loss_mask=occ_mask,
            distinct_uuids=canon.distinct_uuids,
            distinct_curies=canon.distinct_curies,
            distinct_machine_codes=canon.distinct_machine_codes,
            distinct_exact_codes=canon.distinct_exact_codes,
            sparse_flat_ids=sparse_ids,
            distinct_count=canon.distinct_count,
            padded_slots=canon.padded_slots,
            sequence_target=seq_target,
            had_duplicates=canon.had_duplicates,
            is_overflow=canon.is_overflow,
            issues=canon.issues,
            issue_details=canon.issue_details,
            foreign_curies=canon.foreign_curies,
            raw_slots=canon.raw_slots,
            provenance=provenance,
        )
        records.append(rec)

        if canon.disposition == DISPOSITION_VALID:
            valid_records.append(rec)
        elif canon.disposition == DISPOSITION_EMPTY:
            empty_records.append(rec)
        elif canon.disposition == DISPOSITION_OVERFLOW:
            lost_overflow_uuids.update(canon.distinct_uuids)
            overflow_ledger.append(
                _make_ledger_entry(rec, slot_capacity=resolved_capacity, raw_curies=raw_curies_str)
            )
        else:
            entry = _make_ledger_entry(
                rec, slot_capacity=resolved_capacity, raw_curies=raw_curies_str
            )
            quarantine_ledger.append(entry)
            if canon.is_overflow:
                lost_overflow_uuids.update(canon.distinct_uuids)
                overflow_ledger.append(entry)

    # Note: overflow_rows counts rows whose primary disposition is overflow;
    # rows that had BOTH curie_slot_mismatch AND overflow are counted in quarantined_rows
    # so valid + empty + overflow + quarantined == total_rows reconciles exactly,
    # while overflow_ledger preserves every overflowed row for audit.
    overflow_primary_count = sum(1 for r in records if r.disposition == DISPOSITION_OVERFLOW)
    summary = DispositionSummary(
        total_rows=len(records),
        valid_rows=len(valid_records),
        empty_rows=len(empty_records),
        overflow_rows=overflow_primary_count,
        quarantined_rows=len(quarantine_ledger),
        rows_with_duplicates=rows_with_dups,
        overlength_rows=overlength_rows,
        distinct_count_histogram=count_hist,
        issue_counts=issue_counts,
        lost_overflow_uuids=tuple(sorted(lost_overflow_uuids)),
    )

    return PreparedDatasetResult(
        profile=prof.name,
        target_cols=resolved_target_cols,
        slot_capacity=resolved_capacity,
        component_width=resolved_width,
        label_map=label_map,
        index_to_code=index_to_code,
        scheme_digest=resolved_lookup.sha256,
        records=tuple(records),
        valid_records=tuple(valid_records),
        empty_records=tuple(empty_records),
        overflow_ledger=tuple(overflow_ledger),
        quarantine_ledger=tuple(quarantine_ledger),
        summary=summary,
        provenance_columns=provenance_cols,
        input_source_path=input_source_path,
        scheme_source_path=scheme_table.source_path if scheme_table is not None else None,
    )


def scatter_sparse_flat_targets(
    sparse_flat_ids_batch: Sequence[Sequence[int]],
    num_classes_flat: int,
) -> np.ndarray:
    """Scatter per-row sparse flat code IDs into a dense ``float32`` target matrix.

    Safely produces an all-zeros row/matrix when rows (or the entire batch) have
    no valid occupational targets.
    """
    if num_classes_flat < 0:
        raise ValueError(f"num_classes_flat must be >= 0, got {num_classes_flat}.")
    dense = np.zeros((len(sparse_flat_ids_batch), num_classes_flat), dtype=np.float32)
    for row_idx, ids in enumerate(sparse_flat_ids_batch):
        for class_idx in ids:
            idx_int = int(class_idx)
            if idx_int < 0 or idx_int >= num_classes_flat:
                raise IndexError(
                    f"Flat class index {idx_int} out of bounds for num_classes_flat={num_classes_flat}."
                )
            dense[row_idx, idx_int] = 1.0
    return dense


def compute_masked_batch_loss_weight(
    occupational_loss_mask: Sequence[bool] | np.ndarray,
) -> tuple[int, float]:
    """Compute valid-target count and safe normalization weight for a batch.

    Returns ``(0, 0.0)`` for empty / no-valid-target batches so distributed loss
    aggregation never divides by zero or produces NaN.
    """
    mask_arr = np.asarray(occupational_loss_mask, dtype=bool)
    valid_count = int(mask_arr.sum())
    if valid_count == 0:
        return 0, 0.0
    return valid_count, 1.0 / float(valid_count)


def collate_prepared_target_batch(
    records: Sequence[PreparedTargetRecord],
    num_classes_flat: int,
) -> dict[str, Any]:
    """Collate prepared records into dense numpy batch arrays with explicit masks.

    Handles batches containing zero valid occupational targets cleanly (zero
    flat targets, all-False ``occupational_loss_mask``, ``valid_target_count=0``,
    finite ``loss_norm_weight=0.0``).
    """
    if not records:
        return {
            "row_ids": [],
            "languages": [],
            "model_inputs": [],
            "sequence_targets": np.zeros((0, 0), dtype=np.int64),
            "flat_targets": np.zeros((0, num_classes_flat), dtype=np.float32),
            "sparse_flat_ids": [],
            "distinct_counts": np.zeros((0,), dtype=np.int64),
            "occupational_loss_mask": np.zeros((0,), dtype=bool),
            "dispositions": [],
            "valid_target_count": 0,
            "has_valid_targets": False,
            "loss_norm_weight": 0.0,
        }

    seq_targets = np.asarray([r.sequence_target for r in records], dtype=np.int64)
    sparse_ids = [r.sparse_flat_ids for r in records]
    flat_targets = scatter_sparse_flat_targets(sparse_ids, num_classes_flat)
    distinct_counts = np.asarray([r.distinct_count for r in records], dtype=np.int64)
    occ_mask = np.asarray([r.occupational_loss_mask for r in records], dtype=bool)
    valid_count, norm_weight = compute_masked_batch_loss_weight(occ_mask)

    return {
        "row_ids": [r.row_id for r in records],
        "languages": [r.lang for r in records],
        "model_inputs": [r.model_input for r in records],
        "sequence_targets": seq_targets,
        "flat_targets": flat_targets,
        "sparse_flat_ids": sparse_ids,
        "distinct_counts": distinct_counts,
        "occupational_loss_mask": occ_mask,
        "dispositions": [r.disposition for r in records],
        "valid_target_count": valid_count,
        "has_valid_targets": valid_count > 0,
        "loss_norm_weight": norm_weight,
    }


def _records_to_output_csv_rows(
    records: Sequence[PreparedTargetRecord],
    *,
    target_cols: Sequence[str],
    provenance_cols: Sequence[str],
    include_canonical_metadata_cols: bool,
) -> tuple[list[str], list[dict[str, Any]]]:
    fieldnames: list[str] = ["occ1", *target_cols, "lang"]
    if include_canonical_metadata_cols:
        for meta_col in (
            "RowID",
            "disposition",
            "occupational_loss_mask",
            "distinct_count",
            "sparse_flat_ids",
            "is_overlength",
            "truncated_token_count",
        ):
            if meta_col not in fieldnames:
                fieldnames.append(meta_col)
    for col in provenance_cols:
        if col not in fieldnames:
            fieldnames.append(col)

    out_rows: list[dict[str, Any]] = []
    for rec in records:
        row_out: dict[str, Any] = {
            "occ1": "" if rec.raw_text is None else rec.raw_text,
            "lang": rec.lang,
        }
        for col, slot_val in zip(target_cols, rec.padded_slots):
            row_out[col] = "" if slot_val is None else slot_val
        if include_canonical_metadata_cols:
            row_out["RowID"] = rec.row_id
            row_out["disposition"] = rec.disposition
            row_out["occupational_loss_mask"] = "1" if rec.occupational_loss_mask else "0"
            row_out["distinct_count"] = str(rec.distinct_count)
            row_out["sparse_flat_ids"] = ";".join(str(i) for i in rec.sparse_flat_ids)
            row_out["is_overlength"] = "1" if rec.is_overlength else "0"
            row_out["truncated_token_count"] = str(rec.truncated_token_count)
        for col in provenance_cols:
            val = rec.provenance.get(col)
            if col not in row_out or row_out[col] == "":
                row_out[col] = "" if val is None else val
        out_rows.append(row_out)

    return fieldnames, out_rows


def _split_records(
    records: Sequence[PreparedTargetRecord],
    *,
    share_val: float,
    split_seed: int,
    split_col: str | None,
    require_explicit_splits: bool = False,
    verify_zero_overlap: bool = True,
) -> tuple[list[PreparedTargetRecord], list[PreparedTargetRecord]]:
    has_explicit_split = (
        split_col is not None
        and bool(records)
        and any(
            not is_missing_raw_value(r.provenance.get(split_col))
            and str(r.provenance.get(split_col)).strip() != ""
            for r in records
        )
    )
    if has_explicit_split:
        train_rows: list[PreparedTargetRecord] = []
        val_rows: list[PreparedTargetRecord] = []
        cal_rows: list[PreparedTargetRecord] = []
        test_rows: list[PreparedTargetRecord] = []
        missing_split_ids: list[str] = []
        for rec in records:
            raw_split = str(rec.provenance.get(split_col, "")).strip().lower()
            if raw_split in {"val", "validation", "dev"}:
                val_rows.append(rec)
            elif raw_split == "train":
                train_rows.append(rec)
            elif raw_split in {"cal", "calibration"}:
                cal_rows.append(rec)
            elif raw_split == "test":
                test_rows.append(rec)
            elif require_explicit_splits:
                missing_split_ids.append(rec.row_id)
        if missing_split_ids:
            raise ProvenanceError(
                f"Explicit repo-held split column {split_col!r} has missing/unknown values "
                f"for {len(missing_split_ids)} row(s): {missing_split_ids[:5]}. "
                "Silent random fallback splitting is disabled under pst2_v2."
            )
        if verify_zero_overlap:
            splits_map: dict[str, list[PreparedTargetRecord]] = {}
            if train_rows:
                splits_map["train"] = train_rows
            if val_rows:
                splits_map["val"] = val_rows
            if cal_rows:
                splits_map["cal"] = cal_rows
            if test_rows:
                splits_map["test"] = test_rows
            if len(splits_map) >= 2:
                verify_zero_split_overlap(splits_map, require_designated_holdouts=True)
        if train_rows or val_rows:
            return train_rows, val_rows

    if require_explicit_splits:
        raise ProvenanceError(
            f"Explicit repo-held split column {split_col!r} with designated 'train'/'val' "
            "assignments is REQUIRED under pst2_v2. Silent random fallback splitting is "
            "disabled so evaluation/calibration use only designated repo-held holdouts."
        )

    n_total = len(records)
    if n_total == 0:
        return [], []

    # Respect train_only / split_policy='train_only' markers (e.g. LLM training data/):
    # train-only rows MUST NEVER be sampled into val even in non-explicit split mode.
    def _is_train_only(rec: PreparedTargetRecord) -> bool:
        prov = rec.provenance or {}
        to_val = prov.get("train_only", prov.get("is_train_only"))
        if not is_missing_raw_value(to_val) and str(to_val).strip().lower() in {"1", "true", "yes"}:
            return True
        pol_val = prov.get("split_policy", prov.get("split_restriction"))
        if not is_missing_raw_value(pol_val) and str(pol_val).strip().lower() == "train_only":
            return True
        return False

    locked_train = [r for r in records if _is_train_only(r)]
    splittable = [r for r in records if not _is_train_only(r)]

    indices = list(range(len(splittable)))
    rng = random.Random(split_seed)
    rng.shuffle(indices)
    n_val = int(len(splittable) * share_val)
    val_idx_set = set(indices[:n_val])

    val_rows = [splittable[i] for i in range(len(splittable)) if i in val_idx_set]
    train_rows = locked_train + [splittable[i] for i in range(len(splittable)) if i not in val_idx_set]
    rng_train = random.Random(split_seed)
    rng_train.shuffle(train_rows)
    return train_rows, val_rows


def _read_key_csv(path: Path) -> dict[str, int]:
    _, rows = _read_csv_preserving_literals(path)
    mapping: dict[str, int] = {}
    for row in rows:
        mapping[str(row["system_code"])] = int(row["code"])
    return normalize_label_map(mapping)


def _compute_in_memory_dataset_sha256(dataset: Any) -> str:
    """Deterministic content digest for in-memory sequences or DataFrames."""
    columns, rows, _ = _load_rows_from_dataset(dataset)
    digest = hashlib.sha256()
    digest.update(json.dumps(columns, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    digest.update(b"\n")
    for row in rows:
        row_values = [
            None if is_missing_raw_value(row.get(col)) else str(row.get(col))
            for col in columns
        ]
        digest.update(
            json.dumps(row_values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def prepare_and_write_finetuning_data(
    dataset: str | os.PathLike | Sequence[Mapping[str, Any]] | Any,
    *,
    save_path: str | os.PathLike,
    profile: str | InputProfile = PST2_V2_PROFILE,
    input_col: str = "occ1",
    target_cols: Sequence[str] | None = None,
    share_val: float = 0.1,
    split_seed: int = 42,
    split_col: str | None = "split",
    language: str = "unk",
    language_col: str | None = "lang",
    curies_col: str | None = "curies",
    row_id_col: str = "RowID",
    lookup: PST2Lookup | str | os.PathLike | None = None,
    expected_lookup_sha256: str | None = None,
    scheme_csv_path: str | os.PathLike | None = None,
    scheme_code_col: str | None = None,
    slot_capacity: int | None = None,
    component_width: int | None = None,
    formatter: Any | None = None,
    strict_csv_contract: bool = False,
    drop_bad_rows: bool = False,
    allow_codes_shorter_than_block_size: bool = False,
    fill_missing_first_slot_with_question_mark: bool = False,
    include_empty_rows: bool = False,
    source_version: str = "",
    rebuild_cache: bool = False,
    allow_legacy_unmanifested: bool = False,
    preserve_line_breaks: bool | None = None,
    allowed_data_root: str | os.PathLike | None = None,
    allowlist_manifest: str | os.PathLike | Mapping[str, Any] | None = None,
    require_explicit_splits: bool | None = None,
) -> PreparedFinetuningArtifacts:
    """Consolidated manifest-verified cache + target preparation writer.

    Validates provenance (rejecting OCCPAST/external paths), verifies an existing
    cache directory via ``CacheManifest`` before reusing it (rejecting mismatched
    caches unless ``rebuild_cache=True``), enforces exact 5-slot capacity under
    ``pst2_v2`` and explicit zero-overlap repo-held splits, and atomically writes
    ``data_train.csv``, ``data_val.csv``, ``key.csv``, ``disposition_summary.json``,
    ``quarantine_ledger.jsonl``, ``overflow_audit.jsonl``, and ``cache_manifest.json``.
    """
    prof = get_input_profile(profile)
    out_dir = Path(save_path)
    eff_require_explicit_splits = (
        prof.name == PST2_V2_PROFILE
        if require_explicit_splits is None
        else bool(require_explicit_splits)
    )

    if isinstance(dataset, (str, os.PathLike)):
        validated_ds = validate_no_occpast_occupational_path(dataset, role="dataset")
        if allowed_data_root is not None:
            validated_ds = validate_repo_data_path(
                validated_ds,
                allowed_data_root=allowed_data_root,
                role="dataset",
                allowlist_manifest=allowlist_manifest,
            )
        dataset = validated_ds

    if scheme_csv_path is not None:
        validated_scheme = validate_no_occpast_occupational_path(scheme_csv_path, role="scheme_csv")
        if allowed_data_root is not None:
            validated_scheme = validate_repo_data_path(
                validated_scheme,
                allowed_data_root=allowed_data_root,
                role="scheme_csv",
                allowlist_manifest=allowlist_manifest,
            )
        scheme_csv_path = validated_scheme

    # Resolve lookup up front so its SHA-256 enters the cache fingerprint.
    resolved_lookup: PST2Lookup | None = None
    if lookup is not None:
        if isinstance(lookup, PST2Lookup):
            if lookup.source_path is not None and prof.name == PST2_V2_PROFILE:
                validate_no_occpast_occupational_path(lookup.source_path, role="pst2_lookup")
                if allowed_data_root is not None:
                    validate_repo_data_path(
                        lookup.source_path,
                        allowed_data_root=allowed_data_root,
                        role="pst2_lookup",
                        allowlist_manifest=allowlist_manifest,
                    )
            resolved_lookup = lookup
        else:
            lookup_path = validate_no_occpast_occupational_path(lookup, role="pst2_lookup")
            if allowed_data_root is not None:
                lookup_path = validate_repo_data_path(
                    lookup_path,
                    allowed_data_root=allowed_data_root,
                    role="pst2_lookup",
                    allowlist_manifest=allowlist_manifest,
                )
            resolved_lookup = PST2Lookup.from_json_file(
                lookup_path,
                profile=prof,
                expected_sha256=expected_lookup_sha256,
            )

    input_files_map: dict[str, str | Path] = {}
    input_hashes_map: dict[str, str] = {}
    if isinstance(dataset, (str, os.PathLike)):
        input_files_map["dataset"] = Path(dataset)
    else:
        input_hashes_map["dataset_in_memory"] = _compute_in_memory_dataset_sha256(dataset)
    if scheme_csv_path is not None:
        input_files_map["scheme_csv"] = Path(scheme_csv_path)
    if resolved_lookup is not None and resolved_lookup.source_path is not None:
        input_files_map["lookup_json"] = resolved_lookup.source_path

    resolved_capacity = (
        int(slot_capacity)
        if slot_capacity is not None
        else (
            len(target_cols)
            if target_cols is not None
            else (
                int(getattr(formatter, "max_num_codes", prof.default_slot_capacity))
                if formatter is not None
                else prof.default_slot_capacity
            )
        )
    )
    resolved_target_cols = (
        tuple(str(c) for c in target_cols)
        if target_cols is not None
        else (
            tuple(str(c) for c in formatter.target_cols)
            if formatter is not None and getattr(formatter, "target_cols", None)
            else tuple(
                f"{'pst2' if prof.system == 'pst' else prof.system}_{i}"
                for i in range(1, resolved_capacity + 1)
            )
        )
    )
    resolved_width = (
        int(component_width)
        if component_width is not None
        else (
            CANONICAL_PST2_CODE_WIDTH
            if prof.name == PST2_V2_PROFILE
            else int(getattr(formatter, "block_size", prof.canonical_code_width or LEGACY_PST2_CODE_WIDTH))
        )
    )

    scheme_digest = (
        resolved_lookup.sha256
        if resolved_lookup is not None
        else (expected_lookup_sha256.strip().lower() if expected_lookup_sha256 else None)
    )
    expected_label_map_for_fp = (
        resolved_lookup.to_machine_code_to_index()
        if resolved_lookup is not None
        else None
    )

    target_rules = {
        "input_col": input_col,
        "target_cols": list(resolved_target_cols),
        "slot_capacity": resolved_capacity,
        "component_width": resolved_width,
        "language": language,
        "language_col": language_col,
        "curies_col": curies_col,
        "row_id_col": row_id_col,
        "share_val": float(share_val),
        "split_col": split_col,
        "strict_csv_contract": bool(strict_csv_contract),
        "drop_bad_rows": bool(drop_bad_rows),
        "allow_codes_shorter_than_block_size": bool(allow_codes_shorter_than_block_size),
        "fill_missing_first_slot_with_question_mark": bool(fill_missing_first_slot_with_question_mark),
        "include_empty_rows": bool(include_empty_rows),
        "preserve_line_breaks": preserve_line_breaks,
        "scheme_code_col": scheme_code_col,
        "require_explicit_splits": bool(eff_require_explicit_splits),
    }

    expected_manifest = build_cache_manifest(
        input_files=input_files_map if input_files_map else None,
        input_file_hashes=input_hashes_map if input_hashes_map else None,
        scheme_digest=scheme_digest,
        input_profile=prof,
        target_rules=target_rules,
        split_seed=split_seed,
        source_version=source_version,
        label_map=expected_label_map_for_fp,
    )

    train_csv_path = out_dir / "data_train.csv"
    val_csv_path = out_dir / "data_val.csv"
    key_csv_path = out_dir / "key.csv"
    manifest_path = out_dir / DEFAULT_CACHE_MANIFEST_FILENAME
    summary_path = out_dir / "disposition_summary.json"
    quarantine_path = out_dir / "quarantine_ledger.jsonl"
    overflow_path = out_dir / "overflow_audit.jsonl"
    heldout_keys_path = out_dir / DEFAULT_HELDOUT_KEYS_FILENAME

    validation = validate_or_require_rebuild(
        out_dir,
        expected_manifest,
        required_files=("data_train.csv", "data_val.csv", "key.csv"),
        rebuild=rebuild_cache,
        allow_legacy_unmanifested=allow_legacy_unmanifested,
    )

    if validation.is_valid and not validation.needs_rebuild:
        cached_map = _read_key_csv(key_csv_path)
        if (
            expected_manifest.label_map_digest is not None
            and compute_label_map_digest(cached_map) != expected_manifest.label_map_digest
        ):
            raise CacheManifestMismatchError(
                f"Cached key.csv at {key_csv_path} does not match expected key order/mapping. "
                "Pass rebuild_cache=True or use a separate save directory."
            )
        return PreparedFinetuningArtifacts(
            save_path=out_dir,
            train_csv_path=train_csv_path,
            val_csv_path=val_csv_path,
            key_csv_path=key_csv_path,
            cache_manifest_path=manifest_path,
            disposition_summary_path=summary_path if summary_path.is_file() else None,
            quarantine_ledger_path=quarantine_path if quarantine_path.is_file() else None,
            overflow_audit_path=overflow_path if overflow_path.is_file() else None,
            label_map=cached_map,
            cache_manifest=validation.existing_manifest or expected_manifest,
            cache_validation=validation,
            reused_cache=True,
            prepared_result=None,
            heldout_grouping_keys_path=heldout_keys_path if heldout_keys_path.is_file() else None,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    prepared = prepare_targets(
        dataset,
        profile=prof,
        input_col=input_col,
        target_cols=resolved_target_cols,
        language=language,
        language_col=language_col,
        curies_col=curies_col,
        row_id_col=row_id_col,
        lookup=resolved_lookup,
        expected_lookup_sha256=expected_lookup_sha256,
        scheme_csv_path=scheme_csv_path,
        scheme_code_col=scheme_code_col,
        slot_capacity=resolved_capacity,
        component_width=resolved_width,
        formatter=formatter,
        strict_csv_contract=strict_csv_contract,
        drop_bad_rows=drop_bad_rows,
        allow_codes_shorter_than_block_size=allow_codes_shorter_than_block_size,
        fill_missing_first_slot_with_question_mark=fill_missing_first_slot_with_question_mark,
        preserve_line_breaks=preserve_line_breaks,
        allowed_data_root=allowed_data_root,
        allowlist_manifest=allowlist_manifest,
    )

    selected_records: list[PreparedTargetRecord] = list(prepared.valid_records)
    if include_empty_rows:
        selected_records = [
            r
            for r in prepared.records
            if r.disposition in {DISPOSITION_VALID, DISPOSITION_EMPTY}
        ]

    train_records, val_records = _split_records(
        selected_records,
        share_val=share_val,
        split_seed=split_seed,
        split_col=split_col,
        require_explicit_splits=eff_require_explicit_splits,
        verify_zero_overlap=True,
    )

    include_meta_cols = prof.name == PST2_V2_PROFILE
    train_fields, train_rows = _records_to_output_csv_rows(
        train_records,
        target_cols=prepared.target_cols,
        provenance_cols=prepared.provenance_columns,
        include_canonical_metadata_cols=include_meta_cols,
    )
    val_fields, val_rows = _records_to_output_csv_rows(
        val_records,
        target_cols=prepared.target_cols,
        provenance_cols=prepared.provenance_columns,
        include_canonical_metadata_cols=include_meta_cols,
    )

    _atomic_write_csv_rows(train_rows, train_fields, train_csv_path)
    _atomic_write_csv_rows(val_rows, val_fields, val_csv_path)

    key_rows = [
        {"system_code": code, "code": str(idx)}
        for code, idx in sorted(prepared.label_map.items(), key=lambda kv: kv[1])
    ]
    _atomic_write_csv_rows(key_rows, ("system_code", "code"), key_csv_path)

    _atomic_write_text_file(
        json.dumps(prepared.summary.to_dict(), indent=2, ensure_ascii=False) + "\n",
        summary_path,
    )
    _atomic_write_jsonl([e.to_dict() for e in prepared.quarantine_ledger], quarantine_path)
    _atomic_write_jsonl([e.to_dict() for e in prepared.overflow_ledger], overflow_path)

    # Persist text-only grouping keys from ALL held-out splits (val/cal/test) with ZERO
    # held-out labels so active D1 augmentation guards can be wired safely from cache.
    heldout_keys_set: set[tuple[str, str]] = set()
    splits_included: set[str] = set()
    heldout_row_count = 0
    heldout_split_aliases = {
        "val": "val",
        "validation": "val",
        "dev": "val",
        "cal": "cal",
        "calibration": "cal",
        "test": "test",
    }
    if split_col is not None:
        for rec in prepared.records:
            raw_sp = str((rec.provenance or {}).get(split_col, "")).strip().lower()
            canon_sp = heldout_split_aliases.get(raw_sp)
            if canon_sp is not None:
                splits_included.add(canon_sp)
                heldout_row_count += 1
                gkey = make_grouping_key(rec.raw_text, rec.lang)
                if gkey[1]:
                    heldout_keys_set.add(gkey)
    for rec in val_records:
        splits_included.add("val")
        gkey = make_grouping_key(rec.raw_text, rec.lang)
        if gkey[1]:
            heldout_keys_set.add(gkey)
    if heldout_row_count == 0:
        heldout_row_count = len(val_records)

    sorted_heldout_keys = sorted(heldout_keys_set)
    heldout_keys_payload = {
        "schema_version": 1,
        "splits_included": sorted(splits_included),
        "heldout_row_count": heldout_row_count,
        "heldout_grouping_key_count": len(sorted_heldout_keys),
        "heldout_grouping_keys": [[lang, key] for lang, key in sorted_heldout_keys],
    }
    _atomic_write_text_file(
        json.dumps(heldout_keys_payload, indent=2, ensure_ascii=False) + "\n",
        heldout_keys_path,
    )

    final_manifest = build_cache_manifest(
        input_files=input_files_map if input_files_map else None,
        input_file_hashes=input_hashes_map if input_hashes_map else None,
        scheme_digest=prepared.scheme_digest or scheme_digest,
        input_profile=prof,
        target_rules=target_rules,
        split_seed=split_seed,
        source_version=source_version,
        label_map=prepared.label_map if expected_label_map_for_fp is not None else None,
    )
    final_manifest.save(manifest_path)

    return PreparedFinetuningArtifacts(
        save_path=out_dir,
        train_csv_path=train_csv_path,
        val_csv_path=val_csv_path,
        key_csv_path=key_csv_path,
        cache_manifest_path=manifest_path,
        disposition_summary_path=summary_path,
        quarantine_ledger_path=quarantine_path,
        overflow_audit_path=overflow_path,
        label_map=dict(prepared.label_map),
        cache_manifest=final_manifest,
        cache_validation=validation,
        reused_cache=False,
        prepared_result=prepared,
        heldout_grouping_keys_path=heldout_keys_path,
    )


def load_augmentation_guard_maps_from_cache(
    cache_dir: str | os.PathLike,
    *,
    train_filename: str = "data_train.csv",
    target_cols: Sequence[str] | None = None,
    input_col: str = "occ1",
    language_col: str = "lang",
) -> tuple[frozenset[tuple[str, str]], dict[tuple[str, str], frozenset[str]]]:
    """Load text-only held-out grouping keys and training-only known-title targets from cache.

    Reads strictly inside ``cache_dir`` (never outside the prepared cache/allowed repo):
    - ``heldout_grouping_keys`` from ``heldout_grouping_keys.json`` (text-only keys across
      all held-out splits ``val``/``cal``/``test``; zero held-out labels). Returns empty if
      ``heldout_grouping_keys.json`` is missing so callers fail closed instead of assuming
      incomplete holdout coverage.
    - ``known_title_targets`` from ``data_train.csv`` (training split ONLY; never leaks
      held-out labels). Conflicting training titles map to a conflict sentinel so augmented
      candidates cannot silently land on an ambiguous title.
    """
    base = Path(cache_dir)
    heldout_path = base / DEFAULT_HELDOUT_KEYS_FILENAME
    if train_filename not in {"data_train.csv","data_train_names.csv"}:
        raise ValueError("Unexpected training cache name")
    train_csv_path = base / train_filename

    heldout_keys: set[tuple[str, str]] = set()
    if heldout_path.is_file():
        parsed = json.loads(heldout_path.read_text(encoding="utf-8"))
        if isinstance(parsed, Mapping):
            raw_list = parsed.get("heldout_grouping_keys")
            if isinstance(raw_list, list):
                for item in raw_list:
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        norm_l = normalize_language_tag(item[0])
                        norm_k = str(item[1]).strip()
                        if norm_k:
                            heldout_keys.add((norm_l, norm_k))

    known_title_targets: dict[tuple[str, str], frozenset[str]] = {}
    conflict_sentinel = frozenset({"__conflicting_training_title__"})
    if train_csv_path.is_file():
        columns, rows = _read_csv_preserving_literals(train_csv_path)
        t_cols = (
            tuple(target_cols)
            if target_cols is not None
            else tuple(c for c in columns if c.startswith("pst2_") and c[5:].isdigit())
        )
        if not t_cols:
            t_cols = tuple(c for c in ("pst2_1", "pst2_2", "pst2_3", "pst2_4", "pst2_5") if c in columns)
        for row in rows:
            occ_mask_raw = str(row.get("occupational_loss_mask", "1")).strip().lower()
            if occ_mask_raw in {"0", "false", "no"}:
                continue
            raw_text = row.get(input_col)
            raw_lang = row.get(language_col, "unk")
            gkey = make_grouping_key(raw_text, raw_lang)
            if not gkey[1]:
                continue
            codes = frozenset(
                c
                for c in (
                    clean_target_value(row.get(col), allow_question_mark=False)
                    for col in t_cols
                )
                if c is not None
            )
            if not codes:
                continue
            prev = known_title_targets.get(gkey)
            if prev is None:
                known_title_targets[gkey] = codes
            elif prev != codes:
                known_title_targets[gkey] = conflict_sentinel

    return frozenset(heldout_keys), known_title_targets


__all__ = [
    "CSVContractError",
    "DEFAULT_HELDOUT_KEYS_FILENAME",
    "DISPOSITION_EMPTY",
    "DISPOSITION_OVERFLOW",
    "DISPOSITION_QUARANTINED",
    "DISPOSITION_VALID",
    "DispositionSummary",
    "LedgerEntry",
    "PST2_V2_REQUIRED_COLUMNS",
    "PreparedDatasetResult",
    "PreparedFinetuningArtifacts",
    "PreparedTargetRecord",
    "SchemeTable",
    "SchemeValidationError",
    "TargetPrepError",
    "collate_prepared_target_batch",
    "compute_masked_batch_loss_weight",
    "encode_canonical_sequence",
    "load_augmentation_guard_maps_from_cache",
    "load_scheme_csv",
    "prepare_and_write_finetuning_data",
    "prepare_targets",
    "scatter_sparse_flat_targets",
]
