"""OCCMOD data contract ingestion, strict annotation masking, split checks, and collator.

Pure-Python + NumPy implementation (optional ``torch``, ``pyarrow``, ``pandas``).

Key invariants enforced:
- Uses stdlib ``csv.DictReader`` so literal occupation strings like ``"NA"`` are
  never silently coerced to missing values.
- Unannotated rows (``occmod_annotated=0`` or all-missing binary cells when no
  mask column is supplied) ALWAYS receive ``target_mask=0.0`` and are NEVER
  treated as negative ("no modifier") examples.
- Fully annotated empty label sets (``occmod_annotated=1`` with ``""`` / ``"[]"``
  or all-zero binary columns) are preserved as valid negative / no-modifier
  examples (``targets=0.0, target_mask=1.0``).
- Within-dimension multi-label cases (e.g., multiple ``Q`` modifiers) are
  preserved identically in both canonical label-field and 28-binary-column formats.
- Completely independent of PST2 targets, lookup tables, sampler quotas, losses,
  and promotion gates.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python environment without torch
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

    class Dataset:  # type: ignore[no-redef]
        """Minimal fallback Dataset base class when PyTorch is absent."""
        pass

from ..input_profiles import (
    DEFAULT_MAX_INPUT_LEN,
    DEFAULT_UNK_LANG,
    PST2_V2_PROFILE,
    InputProfile,
    build_model_input,
    is_missing_raw_value,
    normalize_language_tag,
)
from ..provenance import (
    validate_no_occpast_occupational_path,
    validate_repo_data_path,
    verify_zero_split_overlap,
)
from .schema import (
    OCCMOD_DIMENSIONS,
    OCCMOD_TOTAL_LEAVES,
    OccmodSchema,
    OccmodSchemaError,
)

DEFAULT_INPUT_COL = "occ1"
DEFAULT_LANG_COL = "lang"
DEFAULT_LABEL_COL = "occmod_codes"
DEFAULT_ANNOTATED_COL = "occmod_annotated"
ALT_ANNOTATED_COL = "occmod_loss_mask"
DEFAULT_SPLIT_COL = "split"
DEFAULT_ROW_ID_COL = "row_id"
DEFAULT_FAMILY_ID_COL = "family_id"
DEFAULT_SOURCE_COL = "source"
DEFAULT_ORIGIN_COL = "origin"

_TRUTHY_TOKENS: frozenset[str] = frozenset({"1", "1.0", "true", "yes", "y"})
_FALSY_TOKENS: frozenset[str] = frozenset({"0", "0.0", "false", "no", "n"})
_MISSING_BINARY_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "none", "null", "<na>", "-1"}
)
_SUSPICIOUS_LABEL_MISSING_TOKENS: frozenset[str] = frozenset(
    {"na", "n/a", "nan", "null", "<na>", "none"}
)
_VALID_TARGET_FORMATS: frozenset[str] = frozenset({"auto", "binary_columns", "label_field"})
_AUTO_ANNOTATED_SENTINEL = "__auto__"


class OccmodContractError(ValueError):
    """Raised when OCCMOD input data violates schema, masking, or provenance contracts."""


@dataclass(frozen=True)
class OccmodRecord:
    """Single prepared OCCMOD row carrying explicit per-leaf target & loss mask."""

    row_id: str
    raw_text: str
    normalized_text: str
    lang: str
    model_input: str
    targets: np.ndarray
    target_mask: np.ndarray
    occmod_annotated: bool
    codes: tuple[str, ...]
    split: str | None = None
    family_id: str | None = None
    source: str = ""
    origin: str = ""
    is_overlength: bool = False

    @property
    def is_fully_annotated(self) -> bool:
        return bool(np.all(self.target_mask > 0.0))

    @property
    def is_partially_annotated(self) -> bool:
        has_any = bool(np.any(self.target_mask > 0.0))
        return has_any and not self.is_fully_annotated


@dataclass(frozen=True)
class OccmodDatasetSummary:
    """Structured dataset audit & coverage summary for OCCMOD."""

    total_rows: int
    annotated_rows: int
    fully_annotated_rows: int
    partially_annotated_rows: int
    unannotated_rows: int
    positive_rows: int
    no_modifier_rows: int
    within_dim_multilabel_rows: int
    within_dim_multilabel_by_dim: dict[str, int]
    per_dimension_positive_rows: dict[str, int]
    per_leaf_positive_counts: dict[str, int]
    counts_by_lang: dict[str, int]
    counts_by_origin: dict[str, int]
    overlength_rows: int
    target_format_used: str
    annotated_col_used: str | None
    schema_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "annotated_rows": self.annotated_rows,
            "fully_annotated_rows": self.fully_annotated_rows,
            "partially_annotated_rows": self.partially_annotated_rows,
            "unannotated_rows": self.unannotated_rows,
            "positive_rows": self.positive_rows,
            "no_modifier_rows": self.no_modifier_rows,
            "within_dim_multilabel_rows": self.within_dim_multilabel_rows,
            "within_dim_multilabel_by_dim": dict(self.within_dim_multilabel_by_dim),
            "per_dimension_positive_rows": dict(self.per_dimension_positive_rows),
            "per_leaf_positive_counts": dict(self.per_leaf_positive_counts),
            "counts_by_lang": dict(self.counts_by_lang),
            "counts_by_origin": dict(self.counts_by_origin),
            "overlength_rows": self.overlength_rows,
            "target_format_used": self.target_format_used,
            "annotated_col_used": self.annotated_col_used,
            "schema_digest": self.schema_digest,
        }


def _clean_optional_str(value: Any) -> str | None:
    if is_missing_raw_value(value):
        return None
    text = str(value).strip()
    return text if text else None


def _parse_strict_bool(value: Any, *, field_name: str, row_idx: int) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
        raise OccmodContractError(
            f"Row {row_idx}: invalid boolean value {value!r} in {field_name!r}; expected 0/1 or true/false."
        )
    if is_missing_raw_value(value):
        raise OccmodContractError(
            f"Row {row_idx}: missing/blank value in required mask column {field_name!r}."
        )
    norm = str(value).strip().lower()
    if norm in _TRUTHY_TOKENS:
        return True
    if norm in _FALSY_TOKENS:
        return False
    raise OccmodContractError(
        f"Row {row_idx}: invalid boolean value {value!r} in {field_name!r}; "
        f"expected one of {sorted(_TRUTHY_TOKENS | _FALSY_TOKENS)}."
    )


def _parse_binary_cell(value: Any, *, column: str, row_idx: int) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and np.isnan(value):
            return None
        if value == 1:
            return 1.0
        if value == 0:
            return 0.0
        if value == -1:
            return None
        raise OccmodContractError(
            f"Row {row_idx}: invalid binary value {value!r} in column {column!r}; expected 0, 1, or missing."
        )
    if is_missing_raw_value(value):
        return None
    norm = str(value).strip().lower()
    if norm in _TRUTHY_TOKENS:
        return 1.0
    if norm in _FALSY_TOKENS:
        return 0.0
    if norm in _MISSING_BINARY_TOKENS:
        return None
    raise OccmodContractError(
        f"Row {row_idx}: invalid binary value {value!r} in column {column!r}; expected 0, 1, or missing."
    )


def _read_rows_from_file(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"OCCMOD dataset file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            if not reader.fieldnames:
                raise OccmodContractError(f"OCCMOD dataset at {path} has no header row.")
            headers = list(reader.fieldnames)
            rows = [dict(row) for row in reader]
        return headers, rows
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore

            table = pq.read_table(str(path))
            return list(table.column_names), table.to_pylist()
        except ImportError:
            pass
        try:
            import pandas as pd  # type: ignore

            df = pd.read_parquet(str(path))
            return list(df.columns), df.to_dict(orient="records")
        except ImportError as exc:
            raise ImportError(
                f"Reading parquet file {path} requires 'pyarrow' or 'pandas'."
            ) from exc
    raise OccmodContractError(
        f"Unsupported OCCMOD dataset format {suffix!r} for {path}; expected .csv, .tsv, or .parquet."
    )


def _resolve_headers_and_rows(
    path_or_rows: str | os.PathLike | Sequence[Mapping[str, Any]],
    *,
    allowed_data_root: str | os.PathLike | None = None,
    allowlist_manifest: str | os.PathLike | Mapping[str, Any] | None = None,
) -> tuple[list[str], list[Mapping[str, Any]]]:
    if isinstance(path_or_rows, (str, os.PathLike)):
        resolved = validate_no_occpast_occupational_path(path_or_rows, role="occmod_dataset")
        if allowed_data_root is not None:
            resolved = validate_repo_data_path(
                resolved,
                allowed_data_root=allowed_data_root,
                role="occmod_dataset",
                allowlist_manifest=allowlist_manifest,
            )
        return _read_rows_from_file(resolved)

    rows = list(path_or_rows)
    headers: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise OccmodContractError(f"Expected mapping rows, got {type(row).__name__}.")
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                headers.append(str(key))
    return headers, rows


def _resolve_annotated_cols(
    headers: Sequence[str],
    annotated_col: str | None,
) -> list[str]:
    header_set = set(headers)
    if annotated_col == _AUTO_ANNOTATED_SENTINEL:
        found: list[str] = []
        if DEFAULT_ANNOTATED_COL in header_set:
            found.append(DEFAULT_ANNOTATED_COL)
        if ALT_ANNOTATED_COL in header_set:
            found.append(ALT_ANNOTATED_COL)
        return found
    if annotated_col is None:
        return []
    col = str(annotated_col).strip()
    if not col:
        return []
    if col not in header_set:
        raise OccmodContractError(
            f"Requested annotation mask column {col!r} not found in dataset headers: {sorted(header_set)}."
        )
    return [col]


def _resolve_dim_mask_cols(
    headers: Sequence[str],
    dim_mask_cols: Mapping[str, str] | Sequence[str] | None,
) -> dict[str, str] | None:
    header_set = set(headers)
    if dim_mask_cols is not None:
        if isinstance(dim_mask_cols, Mapping):
            resolved: dict[str, str] = {}
            for dim in OCCMOD_DIMENSIONS:
                col = dim_mask_cols.get(dim) or dim_mask_cols.get(dim.lower())
                if not col:
                    raise OccmodContractError(
                        f"dim_mask_cols must define all 5 dimensions {OCCMOD_DIMENSIONS}; missing {dim!r}."
                    )
                if col not in header_set:
                    raise OccmodContractError(
                        f"Per-dimension mask column {col!r} for dimension {dim!r} not found in headers."
                    )
                resolved[dim] = col
            return resolved
        cols_list = [str(c).strip() for c in dim_mask_cols]
        if len(cols_list) != len(OCCMOD_DIMENSIONS):
            raise OccmodContractError(
                f"dim_mask_cols must have length {len(OCCMOD_DIMENSIONS)} in order {OCCMOD_DIMENSIONS}, "
                f"got {len(cols_list)}."
            )
        for dim, col in zip(OCCMOD_DIMENSIONS, cols_list):
            if col not in header_set:
                raise OccmodContractError(
                    f"Per-dimension mask column {col!r} for dimension {dim!r} not found in headers."
                )
        return dict(zip(OCCMOD_DIMENSIONS, cols_list))

    for prefix in ("occmod_annotated_", "occmod_mask_"):
        present = {dim: f"{prefix}{dim}" for dim in OCCMOD_DIMENSIONS if f"{prefix}{dim}" in header_set}
        if present:
            if len(present) != len(OCCMOD_DIMENSIONS):
                missing = [dim for dim in OCCMOD_DIMENSIONS if dim not in present]
                raise OccmodContractError(
                    f"Incomplete per-dimension mask columns with prefix {prefix!r}: missing {missing}."
                )
            return present
    return None


def _summarize_records(
    records: Sequence[OccmodRecord],
    schema: OccmodSchema,
    *,
    target_format_used: str,
    annotated_col_used: str | None,
) -> OccmodDatasetSummary:
    total_rows = len(records)
    annotated_rows = 0
    fully_annotated_rows = 0
    partially_annotated_rows = 0
    unannotated_rows = 0
    positive_rows = 0
    no_modifier_rows = 0
    within_dim_multilabel_rows = 0
    overlength_rows = 0

    multilabel_by_dim: dict[str, int] = {d: 0 for d in OCCMOD_DIMENSIONS}
    pos_rows_by_dim: dict[str, int] = {d: 0 for d in OCCMOD_DIMENSIONS}
    leaf_counts = np.zeros(OCCMOD_TOTAL_LEAVES, dtype=np.int64)
    lang_counter: Counter[str] = Counter()
    origin_counter: Counter[str] = Counter()

    for rec in records:
        lang_counter[rec.lang] += 1
        origin_counter[rec.origin or "unspecified"] += 1
        if rec.is_overlength:
            overlength_rows += 1

        if not np.any(rec.target_mask > 0.0):
            unannotated_rows += 1
            continue

        annotated_rows += 1
        if rec.is_fully_annotated:
            fully_annotated_rows += 1
        else:
            partially_annotated_rows += 1

        active_supervised = (rec.targets > 0.5) & (rec.target_mask > 0.0)
        leaf_counts += active_supervised.astype(np.int64)

        if bool(np.any(active_supervised)):
            positive_rows += 1
        elif rec.is_fully_annotated:
            no_modifier_rows += 1

        row_has_multilabel = False
        for dim in OCCMOD_DIMENSIONS:
            start, end = schema.dimension_slices[dim]
            n_pos = int(np.sum(active_supervised[start:end]))
            if n_pos > 0:
                pos_rows_by_dim[dim] += 1
            if n_pos > 1:
                multilabel_by_dim[dim] += 1
                row_has_multilabel = True
        if row_has_multilabel:
            within_dim_multilabel_rows += 1

    per_leaf_counts = {
        schema.leaves[idx].code: int(leaf_counts[idx])
        for idx in range(OCCMOD_TOTAL_LEAVES)
    }
    return OccmodDatasetSummary(
        total_rows=total_rows,
        annotated_rows=annotated_rows,
        fully_annotated_rows=fully_annotated_rows,
        partially_annotated_rows=partially_annotated_rows,
        unannotated_rows=unannotated_rows,
        positive_rows=positive_rows,
        no_modifier_rows=no_modifier_rows,
        within_dim_multilabel_rows=within_dim_multilabel_rows,
        within_dim_multilabel_by_dim=multilabel_by_dim,
        per_dimension_positive_rows=pos_rows_by_dim,
        per_leaf_positive_counts=per_leaf_counts,
        counts_by_lang=dict(sorted(lang_counter.items())),
        counts_by_origin=dict(sorted(origin_counter.items())),
        overlength_rows=overlength_rows,
        target_format_used=target_format_used,
        annotated_col_used=annotated_col_used,
        schema_digest=schema.schema_digest,
    )


def load_occmod_records(
    path_or_rows: str | os.PathLike | Sequence[Mapping[str, Any]],
    schema: OccmodSchema,
    *,
    input_col: str = DEFAULT_INPUT_COL,
    language_col: str | None = DEFAULT_LANG_COL,
    default_language: str = DEFAULT_UNK_LANG,
    target_format: str = "auto",
    label_col: str = DEFAULT_LABEL_COL,
    annotated_col: str | None = _AUTO_ANNOTATED_SENTINEL,
    dim_mask_cols: Mapping[str, str] | Sequence[str] | None = None,
    allow_partial_label_mask: bool = False,
    split_col: str | None = DEFAULT_SPLIT_COL,
    row_id_col: str | None = DEFAULT_ROW_ID_COL,
    family_id_col: str | None = DEFAULT_FAMILY_ID_COL,
    source_col: str | None = DEFAULT_SOURCE_COL,
    origin_col: str | None = DEFAULT_ORIGIN_COL,
    input_profile: str | InputProfile = PST2_V2_PROFILE,
    tokenizer: Any = None,
    max_input_len: int = DEFAULT_MAX_INPUT_LEN,
    allowed_data_root: str | os.PathLike | None = None,
    allowlist_manifest: str | os.PathLike | Mapping[str, Any] | None = None,
) -> tuple[list[OccmodRecord], OccmodDatasetSummary]:
    """Load, validate, normalize, and mask OCCMOD rows into ``OccmodRecord`` objects.

    Refuses to silently interpret missing/unannotated labels as negatives.
    """
    fmt = str(target_format).strip().lower()
    if fmt not in _VALID_TARGET_FORMATS:
        raise OccmodContractError(
            f"Unsupported target_format {target_format!r}; expected one of {sorted(_VALID_TARGET_FORMATS)}."
        )

    headers, rows = _resolve_headers_and_rows(
        path_or_rows,
        allowed_data_root=allowed_data_root,
        allowlist_manifest=allowlist_manifest,
    )
    header_set = set(headers)

    if rows and input_col not in header_set:
        raise OccmodContractError(
            f"Required input_col {input_col!r} not found in dataset headers: {sorted(header_set)}."
        )
    if not rows and headers and input_col not in header_set:
        raise OccmodContractError(
            f"Required input_col {input_col!r} not found in dataset headers: {sorted(header_set)}."
        )

    schema_cols = schema.columns
    present_binary_cols = [col for col in schema_cols if col in header_set]
    has_all_binary = len(present_binary_cols) == OCCMOD_TOTAL_LEAVES
    has_some_binary = len(present_binary_cols) > 0
    has_label_col = label_col in header_set

    check_dual_consistency = False
    if fmt == "binary_columns":
        if not has_all_binary:
            missing = [col for col in schema_cols if col not in header_set]
            raise OccmodContractError(
                f"target_format='binary_columns' requires all {OCCMOD_TOTAL_LEAVES} schema columns; "
                f"missing {len(missing)}: {missing[:10]}."
            )
        resolved_format = "binary_columns"
    elif fmt == "label_field":
        if not has_label_col:
            raise OccmodContractError(
                f"target_format='label_field' requires label column {label_col!r}, "
                f"not found in headers: {sorted(header_set)}."
            )
        resolved_format = "label_field"
    else:
        if has_all_binary:
            resolved_format = "binary_columns"
            check_dual_consistency = has_label_col
        elif has_some_binary:
            missing = [col for col in schema_cols if col not in header_set]
            raise OccmodContractError(
                f"Found {len(present_binary_cols)} of {OCCMOD_TOTAL_LEAVES} OCCMOD binary columns; "
                f"missing {missing[:10]}. Supply all 28 binary columns or use label_field format."
            )
        elif has_label_col:
            resolved_format = "label_field"
        else:
            raise OccmodContractError(
                f"Could not detect OCCMOD targets in headers {sorted(header_set)}. "
                f"Provide all {OCCMOD_TOTAL_LEAVES} schema binary columns or label column {label_col!r}."
            )

    ann_cols = _resolve_annotated_cols(headers, annotated_col)
    resolved_dim_mask_cols = _resolve_dim_mask_cols(headers, dim_mask_cols)
    annotated_col_used = (
        "+".join(ann_cols)
        if ann_cols
        else ("dim_masks" if resolved_dim_mask_cols is not None else None)
    )

    if resolved_format == "label_field" and not ann_cols and resolved_dim_mask_cols is None:
        raise OccmodContractError(
            "Refusing to interpret empty label fields as negative modifiers without an explicit "
            f"{DEFAULT_ANNOTATED_COL!r}/{ALT_ANNOTATED_COL!r} column (or all 5 per-dimension mask columns)."
        )

    records: list[OccmodRecord] = []
    for row_idx, row in enumerate(rows):
        raw_text_obj = row.get(input_col)
        raw_text = "" if is_missing_raw_value(raw_text_obj) else str(raw_text_obj)
        raw_lang = (
            row.get(language_col)
            if (language_col is not None and language_col in header_set)
            else default_language
        )
        prepared = build_model_input(
            raw_text,
            raw_lang,
            profile=input_profile,
            tokenizer=tokenizer,
            max_input_len=max_input_len,
        )

        # Row-level annotation flag (when present)
        row_ann_flag: bool | None = None
        if ann_cols:
            parsed_flags = [
                _parse_strict_bool(row.get(col), field_name=col, row_idx=row_idx)
                for col in ann_cols
            ]
            if len(set(parsed_flags)) > 1:
                raise OccmodContractError(
                    f"Row {row_idx}: contradictory mask columns {dict(zip(ann_cols, parsed_flags))}."
                )
            row_ann_flag = parsed_flags[0]

        # Per-dimension mask flags (when present)
        dim_flags: dict[str, bool] | None = None
        if resolved_dim_mask_cols is not None:
            dim_flags = {
                dim: _parse_strict_bool(
                    row.get(resolved_dim_mask_cols[dim]),
                    field_name=resolved_dim_mask_cols[dim],
                    row_idx=row_idx,
                )
                for dim in OCCMOD_DIMENSIONS
            }

        targets = np.zeros(OCCMOD_TOTAL_LEAVES, dtype=np.float32)
        target_mask = np.zeros(OCCMOD_TOTAL_LEAVES, dtype=np.float32)

        if resolved_format == "binary_columns":
            parsed_cells = [
                _parse_binary_cell(row.get(col), column=col, row_idx=row_idx)
                for col in schema_cols
            ]
            if row_ann_flag is None and dim_flags is None:
                all_missing = all(cell is None for cell in parsed_cells)
                all_present = all(cell is not None for cell in parsed_cells)
                if all_missing:
                    pass  # target_mask stays all 0.0 -> unannotated, never negative!
                elif all_present:
                    for j, cell in enumerate(parsed_cells):
                        targets[j] = float(cell)  # type: ignore[arg-type]
                        target_mask[j] = 1.0
                else:
                    if not allow_partial_label_mask:
                        missing_cols = [schema_cols[j] for j, c in enumerate(parsed_cells) if c is None]
                        raise OccmodContractError(
                            f"Row {row_idx}: partially missing binary columns without mask column: "
                            f"{missing_cols[:8]}. Pass allow_partial_label_mask=True to mask missing leaves."
                        )
                    for j, cell in enumerate(parsed_cells):
                        if cell is not None:
                            targets[j] = float(cell)
                            target_mask[j] = 1.0
            else:
                for dim in OCCMOD_DIMENSIONS:
                    start, end = schema.dimension_slices[dim]
                    dim_sup = True
                    if row_ann_flag is not None and not row_ann_flag:
                        dim_sup = False
                    if dim_flags is not None and not dim_flags[dim]:
                        dim_sup = False

                    for j in range(start, end):
                        cell = parsed_cells[j]
                        if not dim_sup:
                            if cell == 1.0:
                                raise OccmodContractError(
                                    f"Row {row_idx}: unannotated/masked-out column {schema_cols[j]!r} "
                                    "carries contradictory positive label 1."
                                )
                            targets[j] = 0.0
                            target_mask[j] = 0.0
                        else:
                            if cell is None:
                                if not allow_partial_label_mask:
                                    raise OccmodContractError(
                                        f"Row {row_idx}: missing value in annotated column {schema_cols[j]!r}. "
                                        "Set occmod_annotated=0 for unannotated rows or pass allow_partial_label_mask=True."
                                    )
                                targets[j] = 0.0
                                target_mask[j] = 0.0
                            else:
                                targets[j] = float(cell)
                                target_mask[j] = 1.0

            if check_dual_consistency and bool(np.any(target_mask > 0.0)):
                raw_label = row.get(label_col)
                label_str = "" if is_missing_raw_value(raw_label) else str(raw_label).strip()
                if label_str.lower() in _SUSPICIOUS_LABEL_MISSING_TOKENS:
                    raise OccmodContractError(
                        f"Row {row_idx}: annotated row has suspicious missing marker {label_str!r} "
                        f"in dual-present label column {label_col!r}."
                    )
                try:
                    parsed_codes = schema.parse_label_field(raw_label)
                except OccmodSchemaError as exc:
                    raise OccmodContractError(f"Row {row_idx}: {exc}") from exc
                label_vec = schema.encode_codes_to_vector(parsed_codes)
                sup_indices = np.nonzero(target_mask > 0.0)[0]
                if not np.array_equal(label_vec[sup_indices], targets[sup_indices]):
                    bin_codes = tuple(
                        schema.leaves[int(j)].code for j in sup_indices if targets[int(j)] > 0.5
                    )
                    raise OccmodContractError(
                        f"Row {row_idx}: mismatch between binary columns {bin_codes} and "
                        f"label column {label_col!r} {parsed_codes}."
                    )
        else:
            # label_field format (guaranteed to have row_ann_flag and/or dim_flags)
            raw_label = row.get(label_col)
            label_str = "" if is_missing_raw_value(raw_label) else str(raw_label).strip()
            effective_any_dim = (
                bool(row_ann_flag) if row_ann_flag is not None else False
            )
            if dim_flags is not None:
                dim_active_map = {
                    d: (bool(dim_flags[d]) and (True if row_ann_flag is None else bool(row_ann_flag)))
                    for d in OCCMOD_DIMENSIONS
                }
                effective_any_dim = any(dim_active_map.values())
            else:
                dim_active_map = {d: bool(row_ann_flag) for d in OCCMOD_DIMENSIONS}

            if not effective_any_dim:
                if label_str and label_str.lower() not in _SUSPICIOUS_LABEL_MISSING_TOKENS and label_str not in {"[]", "{}"}:
                    raise OccmodContractError(
                        f"Row {row_idx}: unannotated row carries contradictory non-empty label {raw_label!r}."
                    )
                # target_mask remains all 0.0
            else:
                if label_str.lower() in _SUSPICIOUS_LABEL_MISSING_TOKENS:
                    raise OccmodContractError(
                        f"Row {row_idx}: annotated row has suspicious missing marker {raw_label!r} "
                        f"in {label_col!r}. Use empty string '' or '[]' for no modifier, "
                        f"or set {DEFAULT_ANNOTATED_COL}=0 for unannotated rows."
                    )
                try:
                    parsed_codes = schema.parse_label_field(raw_label)
                except OccmodSchemaError as exc:
                    raise OccmodContractError(f"Row {row_idx}: {exc}") from exc

                for dim in OCCMOD_DIMENSIONS:
                    start, end = schema.dimension_slices[dim]
                    if dim_active_map[dim]:
                        target_mask[start:end] = 1.0
                    else:
                        bad_in_dim = [c for c in parsed_codes if schema.dimension_for_code(c) == dim]
                        if bad_in_dim:
                            raise OccmodContractError(
                                f"Row {row_idx}: masked-out dimension {dim!r} carries contradictory codes {bad_in_dim}."
                            )
                for code in parsed_codes:
                    targets[schema.code_to_index[code]] = 1.0

        active_codes = tuple(
            schema.leaves[idx].code
            for idx in range(OCCMOD_TOTAL_LEAVES)
            if target_mask[idx] > 0.0 and targets[idx] > 0.5
        )
        row_id = (
            _clean_optional_str(row.get(row_id_col))
            if (row_id_col is not None and row_id_col in header_set)
            else None
        ) or str(row_idx)
        family_id = (
            _clean_optional_str(row.get(family_id_col))
            if (family_id_col is not None and family_id_col in header_set)
            else None
        )
        split_val = (
            _clean_optional_str(row.get(split_col))
            if (split_col is not None and split_col in header_set)
            else None
        )
        source_val = (
            (_clean_optional_str(row.get(source_col)) or "")
            if (source_col is not None and source_col in header_set)
            else ""
        )
        origin_val = (
            (_clean_optional_str(row.get(origin_col)) or "")
            if (origin_col is not None and origin_col in header_set)
            else ""
        )

        records.append(
            OccmodRecord(
                row_id=row_id,
                raw_text=raw_text,
                normalized_text=prepared.normalized_text,
                lang=prepared.normalized_lang,
                model_input=prepared.model_input,
                targets=targets,
                target_mask=target_mask,
                occmod_annotated=bool(np.any(target_mask > 0.0)),
                codes=active_codes,
                split=split_val,
                family_id=family_id,
                source=source_val,
                origin=origin_val,
                is_overlength=bool(prepared.is_overlength),
            )
        )

    summary = _summarize_records(
        records,
        schema,
        target_format_used=resolved_format,
        annotated_col_used=annotated_col_used,
    )
    return records, summary


def split_occmod_records_by_column(
    records: Sequence[OccmodRecord],
) -> dict[str, list[OccmodRecord]]:
    """Group ``OccmodRecord`` rows by their declared ``split`` field."""
    grouped: dict[str, list[OccmodRecord]] = {}
    for rec in records:
        if rec.split is None or not rec.split.strip():
            raise OccmodContractError(
                f"Record {rec.row_id!r} is missing a declared split value; "
                "provide --train-data/--val-data or populate the split column."
            )
        key = rec.split.strip().lower()
        grouped.setdefault(key, []).append(rec)
    return grouped


def validate_occmod_split_integrity(
    splits_by_name: Mapping[str, Sequence[OccmodRecord]],
    *,
    require_designated_holdouts: bool = True,
    check_cross_lang_text_overlap: bool = True,
) -> dict[str, Any]:
    """Verify zero split overlap across OCCMOD splits.

    Sanitizes rows to identity/text/split keys before invoking
    ``histocc.provenance.verify_zero_split_overlap`` so OCCMOD records carrying
    ``label_source='occmod'`` are NOT rejected by PST2's derivation policy.
    """
    sanitized: dict[str, list[dict[str, Any]]] = {}
    for split_name, recs in splits_by_name.items():
        sanitized[split_name] = [
            {
                "row_id": rec.row_id,
                "family_id": rec.family_id,
                "raw_text": rec.raw_text,
                "lang": rec.lang,
                "split": rec.split,
            }
            for rec in recs
        ]
    return verify_zero_split_overlap(
        sanitized,
        require_designated_holdouts=require_designated_holdouts,
        check_cross_lang_text_overlap=check_cross_lang_text_overlap,
    )


class OccmodDataset(Dataset):
    """Lightweight dataset wrapper over ``OccmodRecord`` objects."""

    def __init__(
        self,
        records: Sequence[OccmodRecord],
        *,
        drop_unannotated: bool = True,
        require_non_empty_annotated: bool = True,
    ) -> None:
        if drop_unannotated:
            kept = [rec for rec in records if rec.occmod_annotated]
        else:
            kept = list(records)
        annotated_count = sum(1 for rec in kept if rec.occmod_annotated)
        if require_non_empty_annotated and annotated_count == 0:
            raise OccmodContractError(
                "OCCMOD dataset split contains 0 annotated rows. "
                "Unannotated rows cannot be trained or evaluated as negative modifiers."
            )
        self.records: list[OccmodRecord] = kept
        self.annotated_count: int = annotated_count
        self.dropped_unannotated_count: int = len(records) - len(kept) if drop_unannotated else 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        return {
            "model_input": rec.model_input,
            "raw_text": rec.raw_text,
            "normalized_text": rec.normalized_text,
            "lang": rec.lang,
            "row_id": rec.row_id,
            "targets": rec.targets,
            "target_mask": rec.target_mask,
            "occmod_annotated": rec.occmod_annotated,
            "valid": True,
            "true_codes": rec.codes,
            "source": rec.source,
            "origin": rec.origin,
            "is_overlength": rec.is_overlength,
        }


class OccmodBatchCollator:
    """Batch-level tokenizer and tensor collator for OCCMOD training/evaluation.

    Mirrors ``BatchTokenizingCollator`` from ``histocc.dataloader`` with a
    pure-Python Unicode codepoint fallback when ``tokenizer=None``.
    """

    def __init__(
        self,
        tokenizer: Any = None,
        *,
        max_input_len: int = DEFAULT_MAX_INPUT_LEN,
        padding: str | bool = "max_length",
        return_tensors: str | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_input_len = int(max_input_len)
        self.padding = padding
        if return_tensors is None:
            self.return_tensors = "pt" if _HAS_TORCH else "np"
        else:
            self.return_tensors = str(return_tensors)

    def _tokenize_batch(self, model_inputs: list[str]) -> tuple[Any, Any]:
        if self.tokenizer is None:
            batch_size = len(model_inputs)
            pad_len = (
                self.max_input_len
                if self.padding == "max_length"
                else max(1, max((min(len(s) + 2, self.max_input_len) for s in model_inputs), default=1))
            )
            input_ids = np.zeros((batch_size, pad_len), dtype=np.int64)
            attn_mask = np.zeros((batch_size, pad_len), dtype=np.int64)
            for i, text in enumerate(model_inputs):
                codes = [1] + [ord(ch) for ch in text[: max(0, pad_len - 2)]] + [2]
                length = min(len(codes), pad_len)
                input_ids[i, :length] = codes[:length]
                attn_mask[i, :length] = 1
            if self.return_tensors == "pt" and _HAS_TORCH and torch is not None:
                return torch.from_numpy(input_ids), torch.from_numpy(attn_mask)
            return input_ids, attn_mask

        encoded = self.tokenizer(
            model_inputs,
            add_special_tokens=True,
            padding=self.padding,
            max_length=self.max_input_len,
            truncation=True,
            return_token_type_ids=False,
            return_attention_mask=True,
            return_tensors="pt" if (self.return_tensors == "pt" and _HAS_TORCH) else "np",
        )
        return encoded["input_ids"], encoded["attention_mask"]

    def __call__(self, batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        model_inputs = [str(item["model_input"]) for item in batch]
        input_ids, attention_mask = self._tokenize_batch(model_inputs)

        targets_np = np.asarray([item["targets"] for item in batch], dtype=np.float32)
        target_mask_np = np.asarray([item["target_mask"] for item in batch], dtype=np.float32)
        occmod_annotated_np = np.asarray(
            [bool(item.get("occmod_annotated", np.any(item["target_mask"] > 0.0))) for item in batch],
            dtype=bool,
        )
        valid_mask_np = np.asarray([bool(item.get("valid", True)) for item in batch], dtype=bool)

        if self.return_tensors == "pt" and _HAS_TORCH and torch is not None:
            targets: Any = torch.from_numpy(targets_np)
            target_mask: Any = torch.from_numpy(target_mask_np)
            occmod_annotated: Any = torch.from_numpy(occmod_annotated_np)
            valid_mask: Any = torch.from_numpy(valid_mask_np)
        else:
            targets = targets_np
            target_mask = target_mask_np
            occmod_annotated = occmod_annotated_np
            valid_mask = valid_mask_np

        return {
            "model_input": model_inputs,
            "raw_text": [item["raw_text"] for item in batch],
            "normalized_text": [item["normalized_text"] for item in batch],
            "lang": [normalize_language_tag(item["lang"]) for item in batch],
            "row_id": [item["row_id"] for item in batch],
            "origin": [item.get("origin", "") for item in batch],
            "source": [item.get("source", "") for item in batch],
            "true_codes": [item.get("true_codes", ()) for item in batch],
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "targets": targets,
            "target_mask": target_mask,
            "occmod_annotated": occmod_annotated,
            "valid_mask": valid_mask,
        }


__all__ = [
    "ALT_ANNOTATED_COL",
    "DEFAULT_ANNOTATED_COL",
    "DEFAULT_FAMILY_ID_COL",
    "DEFAULT_INPUT_COL",
    "DEFAULT_LABEL_COL",
    "DEFAULT_LANG_COL",
    "DEFAULT_ORIGIN_COL",
    "DEFAULT_ROW_ID_COL",
    "DEFAULT_SOURCE_COL",
    "DEFAULT_SPLIT_COL",
    "OccmodBatchCollator",
    "OccmodContractError",
    "OccmodDataset",
    "OccmodDatasetSummary",
    "OccmodRecord",
    "load_occmod_records",
    "split_occmod_records_by_column",
    "validate_occmod_split_integrity",
]
