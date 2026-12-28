"""OCCMOD 5-dimension, 28-leaf taxonomy schema and canonical label contract.

Pure-Python + NumPy implementation (no PyTorch or pandas dependency).
Defines the structural taxonomy invariant ONLY:
- E (employer_relationship): 5 leaves
- L (location): 8 leaves
- P (payment): 3 leaves
- Q (qualification): 8 leaves
- R (periodicity): 4 leaves
- Total: 28 independent binary sigmoid targets (preserving within-dimension multi-label cases).

No real/external taxonomy leaf names or training rows are bundled in OCCPAST;
production runs load an external OCCMOD schema JSON/CSV file pinned by SHA-256.
Synthetic placeholder helpers exist solely for unit tests and dry-run validation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import unicodedata

import numpy as np

from ..pst2_lookup import compute_file_sha256

OCCMOD_CONTRACT_VERSION = "occmod_contract_v1"
OCCMOD_DIMENSIONS: tuple[str, ...] = ("E", "L", "P", "Q", "R")
OCCMOD_DIMENSION_NAMES: dict[str, str] = {
    "E": "employer_relationship",
    "L": "location",
    "P": "payment",
    "Q": "qualification",
    "R": "periodicity",
}
OCCMOD_DIMENSION_LEAF_COUNTS: dict[str, int] = {
    "E": 5,
    "L": 8,
    "P": 3,
    "Q": 8,
    "R": 4,
}
OCCMOD_TOTAL_LEAVES = sum(OCCMOD_DIMENSION_LEAF_COUNTS.values())  # 28

_DIM_ORDER_MAP: dict[str, int] = {d: i for i, d in enumerate(OCCMOD_DIMENSIONS)}
_LABEL_SPLIT_RE = re.compile(r"[;|,]")
_SEMICOLON_PIPE_SPLIT_RE = re.compile(r"[;|]")
_SHORT_LABEL_DIM_RE = re.compile(r"^([ELPQR])(?:[,._\-\s:/]\S.*|\d+.*)$", re.IGNORECASE)
_BINARY_COL_PREFIX_RE = re.compile(r"^occmod[_-]([ELPQR])(?:[_.\-].*|\d.*)?$", re.IGNORECASE)
_BINARY_COL_BARE_RE = re.compile(r"^([ELPQR])(?:[_.\-].*|\d.*)$")


class OccmodSchemaError(ValueError):
    """Raised when an OCCMOD taxonomy schema or label value violates the contract."""


def _nfc_strip(value: object) -> str:
    return unicodedata.normalize("NFC", str(value)).strip()


def _parse_aliases(raw_aliases: Any) -> tuple[str, ...]:
    if raw_aliases is None:
        return ()
    if isinstance(raw_aliases, str):
        text = raw_aliases.strip()
        if not text:
            return ()
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise OccmodSchemaError(f"Invalid JSON aliases value {raw_aliases!r}: {exc}") from exc
            if not isinstance(parsed, list):
                raise OccmodSchemaError(f"Expected list for aliases JSON, got {type(parsed).__name__}.")
            parts = [_nfc_strip(item) for item in parsed]
        else:
            parts = [_nfc_strip(p) for p in re.split(r"[;|]", text)]
    elif isinstance(raw_aliases, Sequence) and not isinstance(raw_aliases, (bytes, bytearray)):
        parts = [_nfc_strip(item) for item in raw_aliases]
    else:
        raise OccmodSchemaError(f"Unsupported aliases type: {type(raw_aliases).__name__}.")

    deduped: list[str] = []
    seen: set[str] = set()
    for part in parts:
        if part and part not in seen:
            seen.add(part)
            deduped.append(part)
    return tuple(deduped)


def _compute_schema_digest(leaves: Sequence[OccmodLeaf]) -> str:
    payload = [
        [leaf.dimension, leaf.code, leaf.column, leaf.index]
        for leaf in leaves
    ]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _extract_dimension_from_short_label(label: str) -> str:
    """Extract canonical OCCMOD dimension (E/L/P/Q/R) from a leaf short label like ``E,1``."""
    text = _nfc_strip(label)
    match = _SHORT_LABEL_DIM_RE.match(text)
    if not match:
        raise OccmodSchemaError(
            f"Cannot derive OCCMOD dimension from leaf short label {label!r}; "
            f"expected a prefix in {OCCMOD_DIMENSIONS} followed by a separator or digits (e.g. 'E,1')."
        )
    return match.group(1).upper()


def _normalize_row_keys(raw_entry: Mapping[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for k, v in raw_entry.items():
        if k is None:
            continue
        key = _nfc_strip(k).lstrip("\ufeff").lower()
        if key:
            normalized[key] = v
    return normalized


def _is_flat_parent_scheme_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """Detect flat OCCMOD CSV/dict rows with ``value,name,label,description,parent`` shape."""
    keys: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            return False
        keys.update(_normalize_row_keys(entry).keys())
    has_explicit_dim = "dimension" in keys or "dim" in keys
    has_explicit_code = any(k in keys for k in ("code", "leaf_code", "id"))
    return {"value", "label", "parent"}.issubset(keys) and not has_explicit_dim and not has_explicit_code


def _parse_flat_parent_scheme_entries(
    entries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Convert flat parent-child OCCMOD scheme rows into validated leaf entries.

    Expects:
    - 5 root rows with blank ``parent``, root slug/ID in ``value``, and dimension
      letter (``E``, ``L``, ``P``, ``Q``, ``R``) in ``label`` (ignored as non-targets).
    - 28 leaf rows with canonical leaf UUID in ``value``, display name in ``name``,
      short hierarchical code (e.g. ``E,1``) in ``label``, and matching root ``value``
      in ``parent``.
    """
    normalized_rows: list[tuple[int, dict[str, Any]]] = []
    for pos, raw_entry in enumerate(entries):
        if not isinstance(raw_entry, Mapping):
            raise OccmodSchemaError(f"Schema entry at position {pos} must be a mapping.")
        norm = _normalize_row_keys(raw_entry)
        if all(v is None or _nfc_strip(v) == "" for v in norm.values()):
            continue
        normalized_rows.append((pos, norm))

    if not normalized_rows:
        raise OccmodSchemaError("OCCMOD flat scheme contains no non-empty rows.")

    root_rows: list[tuple[int, dict[str, Any]]] = []
    leaf_rows: list[tuple[int, dict[str, Any]]] = []
    for pos, row in normalized_rows:
        parent_raw = row.get("parent")
        parent_val = "" if parent_raw is None else _nfc_strip(parent_raw)
        if not parent_val:
            root_rows.append((pos, row))
        else:
            leaf_rows.append((pos, row))

    root_value_to_dim: dict[str, str] = {}
    root_value_lower_seen: dict[str, str] = {}
    seen_root_dims: dict[str, str] = {}

    for pos, row in root_rows:
        raw_val = row.get("value")
        root_val = "" if raw_val is None else _nfc_strip(raw_val)
        if not root_val:
            raise OccmodSchemaError(f"Flat OCCMOD root row at position {pos} is missing 'value'.")
        raw_lbl = row.get("label")
        root_lbl = "" if raw_lbl is None else _nfc_strip(raw_lbl).upper()
        if root_lbl not in _DIM_ORDER_MAP:
            raise OccmodSchemaError(
                f"Flat OCCMOD root row at position {pos} (value={root_val!r}) has invalid "
                f"dimension label {raw_lbl!r}; expected one of {OCCMOD_DIMENSIONS}."
            )
        if root_val.lower() in root_value_lower_seen:
            raise OccmodSchemaError(
                f"Duplicate flat OCCMOD root value {root_val!r} (conflicts with "
                f"{root_value_lower_seen[root_val.lower()]!r})."
            )
        if root_lbl in seen_root_dims:
            raise OccmodSchemaError(
                f"Duplicate flat OCCMOD root dimension {root_lbl!r} "
                f"(values {seen_root_dims[root_lbl]!r} and {root_val!r})."
            )
        root_value_to_dim[root_val] = root_lbl
        root_value_lower_seen[root_val.lower()] = root_val
        seen_root_dims[root_lbl] = root_val

    missing_roots = [dim for dim in OCCMOD_DIMENSIONS if dim not in seen_root_dims]
    if missing_roots or len(root_rows) != len(OCCMOD_DIMENSIONS):
        raise OccmodSchemaError(
            f"Flat OCCMOD scheme must define exactly {len(OCCMOD_DIMENSIONS)} root rows for "
            f"{OCCMOD_DIMENSIONS}; found {len(root_rows)} (missing dimensions: {missing_roots})."
        )

    parsed_leaves: list[dict[str, Any]] = []
    seen_short_labels_lower: dict[str, str] = {}
    leaf_codes_lower: set[str] = set()
    name_counts: dict[str, int] = {}

    for pos, row in leaf_rows:
        raw_val = row.get("value")
        leaf_code = "" if raw_val is None else _nfc_strip(raw_val)
        if not leaf_code:
            raise OccmodSchemaError(f"Flat OCCMOD leaf row at position {pos} is missing 'value'.")
        if leaf_code in root_value_to_dim or leaf_code.lower() in root_value_lower_seen:
            raise OccmodSchemaError(
                f"Flat OCCMOD leaf row at position {pos} reuses root value {leaf_code!r} as leaf code."
            )

        raw_lbl = row.get("label")
        short_label = "" if raw_lbl is None else _nfc_strip(raw_lbl)
        if not short_label:
            raise OccmodSchemaError(
                f"Flat OCCMOD leaf row at position {pos} (value={leaf_code!r}) is missing 'label'."
            )
        label_dim = _extract_dimension_from_short_label(short_label)

        parent_val = _nfc_strip(row.get("parent") or "")
        if parent_val not in root_value_to_dim:
            raise OccmodSchemaError(
                f"Flat OCCMOD leaf row at position {pos} (value={leaf_code!r}, label={short_label!r}) "
                f"references unknown parent {parent_val!r}; expected one of {sorted(root_value_to_dim)}."
            )
        parent_dim = root_value_to_dim[parent_val]
        if label_dim != parent_dim:
            raise OccmodSchemaError(
                f"Flat OCCMOD leaf row at position {pos} (value={leaf_code!r}) has label "
                f"{short_label!r} (dimension {label_dim!r}) that does not match parent "
                f"{parent_val!r} (dimension {parent_dim!r})."
            )

        lbl_lower = short_label.lower()
        if lbl_lower in seen_short_labels_lower:
            raise OccmodSchemaError(
                f"Duplicate flat OCCMOD leaf short label {short_label!r} for codes "
                f"{seen_short_labels_lower[lbl_lower]!r} and {leaf_code!r}."
            )
        seen_short_labels_lower[lbl_lower] = leaf_code
        leaf_codes_lower.add(leaf_code.lower())

        raw_name = row.get("name")
        display_name = "" if raw_name is None else _nfc_strip(raw_name)
        if display_name:
            name_key = display_name.lower()
            name_counts[name_key] = name_counts.get(name_key, 0) + 1

        raw_col = row.get("column") if row.get("column") is not None else row.get("target_col")
        explicit_col = _nfc_strip(raw_col) if (raw_col is not None and _nfc_strip(raw_col)) else None
        extra_aliases = _parse_aliases(row.get("aliases"))

        parsed_leaves.append(
            {
                "code": leaf_code,
                "dimension": label_dim,
                "column": explicit_col,
                "name": display_name,
                "short_label": short_label,
                "extra_aliases": extra_aliases,
            }
        )

    out_entries: list[dict[str, Any]] = []
    for item in parsed_leaves:
        aliases: list[str] = []
        seen_local: set[str] = set()

        def _add_alias(candidate: str) -> None:
            cand = _nfc_strip(candidate)
            if not cand:
                return
            key = cand.lower()
            if key == item["code"].lower() or key in seen_local:
                return
            seen_local.add(key)
            aliases.append(cand)

        _add_alias(item["short_label"])
        display_name = item["name"]
        if (
            display_name
            and name_counts.get(display_name.lower(), 0) == 1
            and display_name.lower() not in leaf_codes_lower
            and display_name.lower() not in seen_short_labels_lower
        ):
            _add_alias(display_name)
        for alias in item["extra_aliases"]:
            _add_alias(alias)

        entry: dict[str, Any] = {
            "code": item["code"],
            "dimension": item["dimension"],
            "name": display_name,
            "aliases": aliases,
        }
        if item["column"] is not None:
            entry["column"] = item["column"]
        out_entries.append(entry)

    return out_entries


def _verify_file_sha256(path: Path, expected_sha256: str | None) -> str:
    actual = compute_file_sha256(path).lower()
    if expected_sha256 is not None:
        expected = expected_sha256.strip().lower()
        if len(expected) != 64 or not all(ch in "0123456789abcdef" for ch in expected):
            raise OccmodSchemaError(
                f"Invalid expected_sha256 digest format: {expected_sha256!r} (expected 64 hex chars)."
            )
        if actual != expected:
            raise OccmodSchemaError(
                f"OCCMOD schema file SHA-256 mismatch for {path}: expected {expected}, got {actual}."
            )
    return actual


@dataclass(frozen=True)
class OccmodLeaf:
    """Single leaf modifier in one of the five OCCMOD dimensions."""

    code: str
    dimension: str
    index: int
    dim_index: int
    column: str
    name: str = ""
    aliases: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "dimension": self.dimension,
            "index": self.index,
            "dim_index": self.dim_index,
            "column": self.column,
            "name": self.name,
            "aliases": list(self.aliases),
        }


@dataclass(frozen=True)
class OccmodSchema:
    """Validated 5-dimension, 28-leaf OCCMOD taxonomy schema."""

    leaves: tuple[OccmodLeaf, ...]
    dimension_slices: dict[str, tuple[int, int]]
    code_to_index: dict[str, int]
    alias_to_code: dict[str, str]
    column_to_index: dict[str, int]
    schema_digest: str
    schema_version: str = OCCMOD_CONTRACT_VERSION
    source_path: str | None = None
    is_placeholder: bool = False

    def __post_init__(self) -> None:
        if len(self.leaves) != OCCMOD_TOTAL_LEAVES:
            raise OccmodSchemaError(
                f"OCCMOD schema must define exactly {OCCMOD_TOTAL_LEAVES} leaves, got {len(self.leaves)}."
            )
        if tuple(self.dimension_slices.keys()) != OCCMOD_DIMENSIONS:
            raise OccmodSchemaError(
                f"OCCMOD dimension_slices keys must be {OCCMOD_DIMENSIONS}, "
                f"got {tuple(self.dimension_slices.keys())}."
            )
        expected_start = 0
        for dim in OCCMOD_DIMENSIONS:
            start, end = self.dimension_slices[dim]
            expected_end = expected_start + OCCMOD_DIMENSION_LEAF_COUNTS[dim]
            if (start, end) != (expected_start, expected_end):
                raise OccmodSchemaError(
                    f"Dimension {dim!r} slice must be ({expected_start}, {expected_end}), got {(start, end)}."
                )
            for offset, leaf in enumerate(self.leaves[start:end]):
                if leaf.dimension != dim or leaf.index != start + offset or leaf.dim_index != offset:
                    raise OccmodSchemaError(
                        f"Leaf ordering mismatch at index {start + offset}: got {leaf!r}."
                    )
            expected_start = expected_end

    @property
    def num_leaves(self) -> int:
        return len(self.leaves)

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(leaf.code for leaf in self.leaves)

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(leaf.column for leaf in self.leaves)

    def leaves_for_dimension(self, dimension: str) -> tuple[OccmodLeaf, ...]:
        dim = _nfc_strip(dimension).upper()
        if dim not in self.dimension_slices:
            raise OccmodSchemaError(f"Unknown OCCMOD dimension {dimension!r}; expected one of {OCCMOD_DIMENSIONS}.")
        start, end = self.dimension_slices[dim]
        return self.leaves[start:end]

    def codes_for_dimension(self, dimension: str) -> tuple[str, ...]:
        return tuple(leaf.code for leaf in self.leaves_for_dimension(dimension))

    def columns_for_dimension(self, dimension: str) -> tuple[str, ...]:
        return tuple(leaf.column for leaf in self.leaves_for_dimension(dimension))

    def dimension_for_code(self, code: str) -> str:
        canonical = self.resolve_code(code)
        return self.leaves[self.code_to_index[canonical]].dimension

    def resolve_code(self, raw_token: object) -> str:
        if raw_token is None:
            raise OccmodSchemaError("Cannot resolve None as an OCCMOD leaf code.")
        token = _nfc_strip(raw_token)
        if not token:
            raise OccmodSchemaError("Cannot resolve empty string as an OCCMOD leaf code.")
        if token in self.code_to_index:
            return token
        lowered = token.lower()
        if lowered in self.alias_to_code:
            return self.alias_to_code[lowered]
        # Accept optional "occmod:" CURIE prefix when unambiguous.
        if lowered.startswith("occmod:"):
            stripped = token[len("occmod:") :].strip()
            if stripped in self.code_to_index:
                return stripped
            if stripped.lower() in self.alias_to_code:
                return self.alias_to_code[stripped.lower()]
        raise OccmodSchemaError(
            f"Unknown OCCMOD leaf code {raw_token!r} for schema digest {self.schema_digest[:12]}."
        )

    def parse_label_field(self, raw_value: Any) -> tuple[str, ...]:
        """Parse a canonical label field into sorted, deduplicated leaf codes.

        Preserves within-dimension multi-label sets (e.g., two Q modifiers).
        Empty string / whitespace / ``[]`` / ``{}`` / ``None`` return ``()``.
        Unknown leaf codes raise ``OccmodSchemaError`` strictly.
        """
        if raw_value is None:
            return ()

        tokens: list[Any]
        if isinstance(raw_value, str):
            text = _nfc_strip(raw_value)
            if not text or text in {"[]", "{}"}:
                return ()
            if text.startswith("[") and text.endswith("]"):
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise OccmodSchemaError(
                        f"Malformed JSON list in OCCMOD label field {raw_value!r}: {exc}"
                    ) from exc
                if not isinstance(parsed, list):
                    raise OccmodSchemaError(
                        f"Expected JSON array in OCCMOD label field, got {type(parsed).__name__}."
                    )
                tokens = parsed
            else:
                # Check direct single-code/alias match first before splitting on delimiters.
                try:
                    single = self.resolve_code(text)
                    return (single,)
                except OccmodSchemaError:
                    pass
                # Preserve internal commas in short hierarchical labels (e.g. "E,1;Q,2")
                # by splitting only on ';'/'|' when either delimiter is present.
                if ";" in text or "|" in text:
                    tokens = [part.strip() for part in _SEMICOLON_PIPE_SPLIT_RE.split(text) if part.strip()]
                else:
                    tokens = [part.strip() for part in _LABEL_SPLIT_RE.split(text) if part.strip()]
                if not tokens:
                    return ()
        elif isinstance(raw_value, (list, tuple, set, frozenset)):
            tokens = list(raw_value)
        else:
            raise OccmodSchemaError(
                f"Unsupported OCCMOD label field type {type(raw_value).__name__}: {raw_value!r}."
            )

        resolved_indices: set[int] = set()
        for tok in tokens:
            if tok is None or (isinstance(tok, str) and not tok.strip()):
                continue
            code = self.resolve_code(tok)
            resolved_indices.add(self.code_to_index[code])
        return tuple(self.leaves[idx].code for idx in sorted(resolved_indices))

    def encode_codes_to_vector(self, codes: Sequence[str]) -> np.ndarray:
        """Encode OCCMOD leaf codes to a dense float32 binary vector of shape ``(28,)``."""
        vec = np.zeros(OCCMOD_TOTAL_LEAVES, dtype=np.float32)
        for raw_code in codes:
            canonical = self.resolve_code(raw_code)
            vec[self.code_to_index[canonical]] = 1.0
        return vec

    def resolve_thresholds(
        self,
        thresholds: float | Sequence[float] | np.ndarray | Mapping[str, float] = 0.5,
        *,
        is_logits: bool = False,
    ) -> np.ndarray:
        """Resolve scalar, per-dimension, per-leaf, or 28-element thresholds to shape ``(28,)``."""
        def _validate(val: Any, label: str) -> float:
            if isinstance(val, bool):
                raise OccmodSchemaError(f"Threshold for {label} cannot be bool: {val!r}.")
            try:
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise OccmodSchemaError(f"Invalid threshold for {label}: {val!r}.") from exc
            if not math.isfinite(fval):
                raise OccmodSchemaError(f"Threshold for {label} must be finite, got {fval!r}.")
            if not is_logits and not (0.0 < fval < 1.0):
                raise OccmodSchemaError(
                    f"Probability threshold for {label} must lie strictly in (0, 1), got {fval!r}."
                )
            return fval

        if isinstance(thresholds, Mapping):
            arr = np.full(OCCMOD_TOTAL_LEAVES, 0.0 if is_logits else 0.5, dtype=np.float32)
            default_key = None
            for k in ("default", "*"):
                if k in thresholds:
                    default_key = k
                    break
            if default_key is not None:
                arr.fill(_validate(thresholds[default_key], f"'{default_key}'"))
            # Apply dimension-level overrides first, then leaf-specific overrides.
            for raw_k, raw_v in thresholds.items():
                key = _nfc_strip(raw_k)
                if key in {"default", "*"}:
                    continue
                if key.upper() in self.dimension_slices and key not in self.code_to_index:
                    start, end = self.dimension_slices[key.upper()]
                    arr[start:end] = _validate(raw_v, f"dimension {key.upper()!r}")
            for raw_k, raw_v in thresholds.items():
                key = _nfc_strip(raw_k)
                if key in {"default", "*"}:
                    continue
                if key.upper() in self.dimension_slices and key not in self.code_to_index:
                    continue
                canonical = self.resolve_code(key)
                arr[self.code_to_index[canonical]] = _validate(raw_v, f"leaf {canonical!r}")
            return arr

        if isinstance(thresholds, (np.ndarray, Sequence)) and not isinstance(thresholds, (str, bytes)):
            arr_raw = np.asarray(thresholds, dtype=np.float64)
            if arr_raw.shape != (OCCMOD_TOTAL_LEAVES,):
                raise OccmodSchemaError(
                    f"Threshold sequence must have shape ({OCCMOD_TOTAL_LEAVES},), got {arr_raw.shape}."
                )
            out = np.empty(OCCMOD_TOTAL_LEAVES, dtype=np.float32)
            for idx in range(OCCMOD_TOTAL_LEAVES):
                out[idx] = _validate(arr_raw[idx], f"index {idx} ({self.leaves[idx].code})")
            return out

        scalar = _validate(thresholds, "scalar")
        return np.full(OCCMOD_TOTAL_LEAVES, scalar, dtype=np.float32)

    def decode_vector_to_codes(
        self,
        values: Sequence[float] | np.ndarray,
        thresholds: float | Sequence[float] | np.ndarray | Mapping[str, float] = 0.5,
        *,
        is_logits: bool = False,
    ) -> dict[str, Any]:
        """Decode a 28-element probability (or logit) vector into multi-label OCCMOD codes."""
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape != (OCCMOD_TOTAL_LEAVES,):
            raise OccmodSchemaError(
                f"Expected vector of shape ({OCCMOD_TOTAL_LEAVES},), got {arr.shape}."
            )
        thresh = self.resolve_thresholds(thresholds, is_logits=is_logits)
        active = arr >= thresh

        codes: list[str] = []
        by_dimension: dict[str, tuple[str, ...]] = {}
        multilabel_dims: list[str] = []
        for dim in OCCMOD_DIMENSIONS:
            start, end = self.dimension_slices[dim]
            dim_codes = tuple(
                self.leaves[idx].code
                for idx in range(start, end)
                if bool(active[idx])
            )
            by_dimension[dim] = dim_codes
            codes.extend(dim_codes)
            if len(dim_codes) > 1:
                multilabel_dims.append(dim)

        return {
            "codes": tuple(codes),
            "by_dimension": by_dimension,
            "is_no_modifier": len(codes) == 0,
            "within_dim_multilabel_dims": tuple(multilabel_dims),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "schema_digest": self.schema_digest,
            "dimensions": list(OCCMOD_DIMENSIONS),
            "dimension_names": dict(OCCMOD_DIMENSION_NAMES),
            "dimension_leaf_counts": dict(OCCMOD_DIMENSION_LEAF_COUNTS),
            "total_leaves": OCCMOD_TOTAL_LEAVES,
            "is_placeholder": self.is_placeholder,
            "source_path": self.source_path,
            "leaves": [leaf.to_dict() for leaf in self.leaves],
        }

    @classmethod
    def from_entries(
        cls,
        entries: Sequence[Mapping[str, Any]],
        *,
        source_path: str | None = None,
        schema_version: str = OCCMOD_CONTRACT_VERSION,
        is_placeholder: bool = False,
        column_prefix: str = "occmod_",
    ) -> "OccmodSchema":
        if not entries:
            raise OccmodSchemaError("OCCMOD schema entries cannot be empty.")

        if _is_flat_parent_scheme_entries(entries):
            entries = _parse_flat_parent_scheme_entries(entries)

        grouped: dict[str, list[dict[str, Any]]] = {d: [] for d in OCCMOD_DIMENSIONS}
        for pos, raw_entry in enumerate(entries):
            if not isinstance(raw_entry, Mapping):
                raise OccmodSchemaError(f"Schema entry at position {pos} must be a mapping.")
            raw_dim = raw_entry.get("dimension") if raw_entry.get("dimension") is not None else raw_entry.get("dim")
            if raw_dim is None or not _nfc_strip(raw_dim):
                raise OccmodSchemaError(f"Schema entry at position {pos} is missing 'dimension'.")
            dim = _nfc_strip(raw_dim).upper()
            if dim not in _DIM_ORDER_MAP:
                raise OccmodSchemaError(
                    f"Unknown OCCMOD dimension {raw_dim!r} at position {pos}; expected one of {OCCMOD_DIMENSIONS}."
                )

            raw_code = (
                raw_entry.get("code")
                if raw_entry.get("code") is not None
                else (raw_entry.get("leaf_code") if raw_entry.get("leaf_code") is not None else raw_entry.get("id"))
            )
            if raw_code is None or not _nfc_strip(raw_code):
                raise OccmodSchemaError(f"Schema entry at position {pos} (dim={dim}) is missing 'code'.")
            code = _nfc_strip(raw_code)

            raw_col = (
                raw_entry.get("column")
                if raw_entry.get("column") is not None
                else raw_entry.get("target_col")
            )
            column = _nfc_strip(raw_col) if (raw_col is not None and _nfc_strip(raw_col)) else f"{column_prefix}{code}"

            raw_name = raw_entry.get("name") if raw_entry.get("name") is not None else raw_entry.get("label", "")
            name = _nfc_strip(raw_name) if raw_name is not None else ""
            aliases = _parse_aliases(raw_entry.get("aliases"))
            explicit_order = raw_entry.get("dim_index")
            grouped[dim].append(
                {
                    "code": code,
                    "dimension": dim,
                    "column": column,
                    "name": name,
                    "aliases": aliases,
                    "dim_index": explicit_order,
                    "input_pos": pos,
                }
            )

        # Validate exact leaf counts per dimension before assigning global indices.
        bad_counts = {
            dim: (len(grouped[dim]), OCCMOD_DIMENSION_LEAF_COUNTS[dim])
            for dim in OCCMOD_DIMENSIONS
            if len(grouped[dim]) != OCCMOD_DIMENSION_LEAF_COUNTS[dim]
        }
        if bad_counts:
            details = ", ".join(
                f"{dim}: got {got}, expected {exp}" for dim, (got, exp) in bad_counts.items()
            )
            raise OccmodSchemaError(
                f"OCCMOD schema leaf count mismatch ({details}). "
                f"Required counts: {OCCMOD_DIMENSION_LEAF_COUNTS} (total {OCCMOD_TOTAL_LEAVES})."
            )

        leaves: list[OccmodLeaf] = []
        dimension_slices: dict[str, tuple[int, int]] = {}
        code_to_index: dict[str, int] = {}
        column_to_index: dict[str, int] = {}
        alias_to_code: dict[str, str] = {}

        global_idx = 0
        for dim in OCCMOD_DIMENSIONS:
            dim_items = grouped[dim]
            if all(item["dim_index"] is not None for item in dim_items):
                dim_items = sorted(dim_items, key=lambda item: (int(item["dim_index"]), int(item["input_pos"])))
            start = global_idx
            for dim_idx, item in enumerate(dim_items):
                code = item["code"]
                column = item["column"]
                if code in code_to_index:
                    raise OccmodSchemaError(f"Duplicate OCCMOD leaf code {code!r}.")
                if column in column_to_index:
                    raise OccmodSchemaError(f"Duplicate OCCMOD binary target column {column!r}.")
                leaf = OccmodLeaf(
                    code=code,
                    dimension=dim,
                    index=global_idx,
                    dim_index=dim_idx,
                    column=column,
                    name=item["name"],
                    aliases=item["aliases"],
                )
                leaves.append(leaf)
                code_to_index[code] = global_idx
                column_to_index[column] = global_idx
                global_idx += 1
            dimension_slices[dim] = (start, global_idx)

        # Register lowercased canonical codes first, then explicit aliases, checking collisions.
        for leaf in leaves:
            canon_lower = leaf.code.lower()
            existing = alias_to_code.get(canon_lower)
            if existing is not None and existing != leaf.code:
                raise OccmodSchemaError(
                    f"Case-insensitive code collision between {existing!r} and {leaf.code!r}."
                )
            alias_to_code[canon_lower] = leaf.code

        for leaf in leaves:
            for alias in leaf.aliases:
                key = alias.lower()
                existing = alias_to_code.get(key)
                if existing is not None and existing != leaf.code:
                    raise OccmodSchemaError(
                        f"Alias collision for {alias!r}: mapped to both {existing!r} and {leaf.code!r}."
                    )
                alias_to_code[key] = leaf.code

        digest = _compute_schema_digest(leaves)
        return cls(
            leaves=tuple(leaves),
            dimension_slices=dimension_slices,
            code_to_index=code_to_index,
            alias_to_code=alias_to_code,
            column_to_index=column_to_index,
            schema_digest=digest,
            schema_version=schema_version,
            source_path=source_path,
            is_placeholder=bool(is_placeholder),
        )

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        source_path: str | None = None,
    ) -> "OccmodSchema":
        if isinstance(payload, list):
            return cls.from_entries(payload, source_path=source_path)

        if not isinstance(payload, Mapping):
            raise OccmodSchemaError(f"Unsupported OCCMOD schema JSON root type: {type(payload).__name__}.")

        schema_version = str(payload.get("schema_version") or OCCMOD_CONTRACT_VERSION)
        is_placeholder = bool(payload.get("is_placeholder", False))
        column_prefix = str(payload.get("column_prefix", "occmod_"))
        resolved_source = source_path if source_path is not None else payload.get("source_path")

        if "leaves" in payload:
            raw_leaves = payload["leaves"]
            if not isinstance(raw_leaves, list):
                raise OccmodSchemaError("Schema 'leaves' field must be a list.")
            schema = cls.from_entries(
                raw_leaves,
                source_path=resolved_source,
                schema_version=schema_version,
                is_placeholder=is_placeholder,
                column_prefix=column_prefix,
            )
        elif "dimensions" in payload and isinstance(payload["dimensions"], Mapping):
            dims_obj = payload["dimensions"]
            unknown_dims = sorted(
                str(k) for k in dims_obj.keys() if _nfc_strip(k).upper() not in _DIM_ORDER_MAP
            )
            if unknown_dims:
                raise OccmodSchemaError(
                    f"Unknown OCCMOD dimensions in schema JSON: {unknown_dims}. Expected {OCCMOD_DIMENSIONS}."
                )
            entries: list[dict[str, Any]] = []
            for dim_key, dim_items in dims_obj.items():
                dim = _nfc_strip(dim_key).upper()
                if not isinstance(dim_items, list):
                    raise OccmodSchemaError(f"Dimension {dim!r} value must be a list of leaves.")
                for item in dim_items:
                    if isinstance(item, str):
                        entries.append({"code": item, "dimension": dim})
                    elif isinstance(item, Mapping):
                        entry = dict(item)
                        entry.setdefault("dimension", dim)
                        entries.append(entry)
                    else:
                        raise OccmodSchemaError(
                            f"Unsupported leaf entry in dimension {dim!r}: {type(item).__name__}."
                        )
            schema = cls.from_entries(
                entries,
                source_path=resolved_source,
                schema_version=schema_version,
                is_placeholder=is_placeholder,
                column_prefix=column_prefix,
            )
        else:
            raise OccmodSchemaError(
                "OCCMOD schema JSON must contain 'leaves' list, 'dimensions' mapping, or be a top-level list of leaves."
            )

        expected_digest = payload.get("schema_digest")
        if expected_digest is not None and str(expected_digest).strip().lower() != schema.schema_digest.lower():
            raise OccmodSchemaError(
                f"OCCMOD schema_digest mismatch: declared {expected_digest!r}, computed {schema.schema_digest!r}."
            )
        return schema

    @classmethod
    def from_json_file(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> "OccmodSchema":
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"OCCMOD schema JSON file not found: {file_path}")
        _verify_file_sha256(file_path, expected_sha256)
        with file_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload, source_path=str(file_path))

    @classmethod
    def from_csv_file(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> "OccmodSchema":
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"OCCMOD schema CSV file not found: {file_path}")
        _verify_file_sha256(file_path, expected_sha256)
        delimiter = "\t" if file_path.suffix.lower() == ".tsv" else ","
        with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            if not reader.fieldnames:
                raise OccmodSchemaError(f"OCCMOD schema CSV at {file_path} has no header row.")
            entries = [_normalize_row_keys(row) for row in reader]
        return cls.from_entries(entries, source_path=str(file_path))

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> "OccmodSchema":
        file_path = Path(path)
        suffix = file_path.suffix.lower()
        if suffix == ".json":
            return cls.from_json_file(file_path, expected_sha256=expected_sha256)
        if suffix in {".csv", ".tsv"}:
            return cls.from_csv_file(file_path, expected_sha256=expected_sha256)
        raise OccmodSchemaError(
            f"Unsupported OCCMOD schema file extension {suffix!r} for {file_path}; expected .json, .csv, or .tsv."
        )

    @classmethod
    def from_binary_columns(
        cls,
        columns: Sequence[str],
        *,
        dimension_map: Mapping[str, str] | None = None,
        source_path: str | None = None,
        is_placeholder: bool = False,
    ) -> "OccmodSchema":
        """Infer an ``OccmodSchema`` from 28 explicit binary target columns.

        Requires either an explicit ``dimension_map`` or unambiguous column names
        matching ``occmod_<D>_...``, ``occmod_<D><digits>``, ``<D>_...``, or
        ``<D><digits>`` for ``D in {E, L, P, Q, R}``. Fails fast on ambiguity or
        wrong leaf counts.
        """
        entries: list[dict[str, Any]] = []
        for col_raw in columns:
            col = _nfc_strip(col_raw)
            if not col:
                raise OccmodSchemaError("Binary column name cannot be empty.")
            dim: str | None = None
            if dimension_map is not None:
                if col not in dimension_map:
                    raise OccmodSchemaError(f"Column {col!r} is missing from dimension_map.")
                dim = _nfc_strip(dimension_map[col]).upper()
            else:
                m_pref = _BINARY_COL_PREFIX_RE.match(col)
                if m_pref:
                    dim = m_pref.group(1).upper()
                else:
                    m_bare = _BINARY_COL_BARE_RE.match(col)
                    if m_bare:
                        dim = m_bare.group(1).upper()
            if dim is None or dim not in _DIM_ORDER_MAP:
                raise OccmodSchemaError(
                    f"Cannot unambiguously infer OCCMOD dimension for binary column {col!r}. "
                    "Pass an explicit --occmod-schema file or dimension_map."
                )
            code = col
            if code.lower().startswith(("occmod_", "occmod-")):
                code = col[len("occmod_") :]
            entries.append({"code": code, "dimension": dim, "column": col})
        return cls.from_entries(entries, source_path=source_path, is_placeholder=is_placeholder)


def build_synthetic_occmod_schema(column_prefix: str = "occmod_") -> OccmodSchema:
    """Build a placeholder 28-leaf schema (E1..E5, L1..L8, P1..P3, Q1..Q8, R1..R4).

    Strictly for unit tests and dry-run pipeline verification — never represents
    real external OCCMOD taxonomy leaf labels.
    """
    entries: list[dict[str, Any]] = []
    for dim in OCCMOD_DIMENSIONS:
        count = OCCMOD_DIMENSION_LEAF_COUNTS[dim]
        for idx in range(1, count + 1):
            code = f"{dim}{idx}"
            entries.append(
                {
                    "code": code,
                    "dimension": dim,
                    "column": f"{column_prefix}{code}",
                    "name": f"Synthetic {OCCMOD_DIMENSION_NAMES[dim]} leaf {idx}",
                    "dim_index": idx - 1,
                }
            )
    return OccmodSchema.from_entries(entries, source_path=None, is_placeholder=True)


__all__ = [
    "OCCMOD_CONTRACT_VERSION",
    "OCCMOD_DIMENSIONS",
    "OCCMOD_DIMENSION_LEAF_COUNTS",
    "OCCMOD_DIMENSION_NAMES",
    "OCCMOD_TOTAL_LEAVES",
    "OccmodLeaf",
    "OccmodSchema",
    "OccmodSchemaError",
    "build_synthetic_occmod_schema",
]
