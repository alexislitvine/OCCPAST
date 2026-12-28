# format preds for occ past
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import os
import random
import re
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Tuple
import unicodedata

from tqdm import tqdm

from histocc.input_profiles import (
    HARD_MAX_PREDICTED_CODES,
    LEGACY_PST2_V1_PROFILE,
    PST2_V2_PROFILE,
    InputProfile,
    get_input_profile,
    normalize_input_text,
    normalize_language_tag,
)
from histocc.pst2_lookup import (
    PST2Lookup,
    compute_file_sha256,
    strip_pst2_prefix,
)


OUTPUT_MODE_RECORD = "record"
OUTPUT_MODE_DICTIONARY = "dictionary"
VALID_OUTPUT_MODES = (OUTPUT_MODE_RECORD, OUTPUT_MODE_DICTIONARY)

RUN_METADATA_SCHEMA_VERSION = "occ_run_metadata_v1"

MAPPING_STATUS_COMPLETE = "complete"
MAPPING_STATUS_INCOMPLETE = "incomplete_uri_mapping"
MAPPING_STATUS_RULE_ROUTED = "rule_routed"

_PST_SLOT_COL_RE = re.compile(r"^(?:pst|pst2)_(\d+)$")
_HISCO_SLOT_COL_RE = re.compile(r"^hisco_(\d+)$")
_LANG_SEP_PREFIX_RE = re.compile(r"^([A-Za-z0-9_-]{1,16})\[SEP\](.*)$", re.DOTALL)


@dataclass
class Prediction:
    uris: List[str]
    conf: str | float | int | None
    system: str | None = None
    input_status: str | None = None
    reason: str | None = None
    decision_method: str | None = None
    policy_version: str | None = None
    scheme_digest: str | None = None
    learned_score: float | None = None
    codes: List[str] | None = None
    unmapped_codes: List[str] | None = None
    # Package B1/B2/F2/F3 structured fields (None in legacy mode for exact parity)
    original_predicted_codes: List[str] | None = None
    mapping_status: str | None = None
    uri_mapping_complete: bool | None = None
    hit_slot_cap: bool | None = None
    is_overlength: bool | None = None
    truncated_token_count: int | None = None
    calibrated_prob: float | None = None
    confidence_is_calibrated: bool | None = None
    review_status: str | None = None
    review_reasons: List[str] | None = None
    raw_score_summary: Dict[str, Any] | None = None


@dataclass
class FormattedEntry:
    string: str
    predictions: List[Prediction]
    # Package B2 record & v2 dictionary identity fields (None in legacy mode)
    lang: str | None = None
    model_text: str | None = None
    row_ordinal: int | None = None
    record_id: str | None = None
    is_duplicate_id: bool | None = None
    source_file: str | None = None
    original_variants: List[str] | None = None
    row_links: List[Dict[str, Any]] | None = None
    row_count: int | None = None


@dataclass
class FormatStats:
    total_predictions_processed: int
    failures: int
    duplicate_strings: List[Tuple[str, int]]  # [(string, count), ...]
    scheme_digest: str | None = None
    profile: str = LEGACY_PST2_V1_PROFILE
    output_mode: str = OUTPUT_MODE_DICTIONARY
    incomplete_uri_mappings: int = 0
    total_source_rows: int = 0
    total_output_entries: int = 0
    duplicate_id_rows: int = 0


@dataclass
class RunMetadata:
    """Sidecar metadata emitted by predict_OCCPAST.py to safely pair --format-only runs."""

    run_id: str
    timestamp: str
    source_file: str
    source_sha256: str | None = None
    input_row_count: int | None = None
    input_profile: str = LEGACY_PST2_V1_PROFILE
    output_mode: str = OUTPUT_MODE_DICTIONARY
    hisco_csv: str | None = None
    pst_csv: str | None = None
    cleaned_csv: str | None = None
    lookup_path: str | None = None
    lookup_sha256: str | None = None
    weights_id: str | None = None
    slot_capacity: int | None = None
    max_num_codes: int | None = None
    source_policy_cache_key: str | None = None
    decoder_version: str | None = None
    calibration_version: str | None = None
    schema_version: str = RUN_METADATA_SCHEMA_VERSION
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.slot_capacity is not None:
            if (
                isinstance(self.slot_capacity, bool)
                or not isinstance(self.slot_capacity, int)
                or self.slot_capacity < 1
                or self.slot_capacity > HARD_MAX_PREDICTED_CODES
            ):
                raise ValueError(
                    f"RunMetadata.slot_capacity must be within [1, {HARD_MAX_PREDICTED_CODES}], "
                    f"got {self.slot_capacity!r}."
                )
        if self.max_num_codes is not None:
            cap = self.slot_capacity if self.slot_capacity is not None else HARD_MAX_PREDICTED_CODES
            if (
                isinstance(self.max_num_codes, bool)
                or not isinstance(self.max_num_codes, int)
                or self.max_num_codes < 1
                or self.max_num_codes > cap
                or self.max_num_codes > HARD_MAX_PREDICTED_CODES
            ):
                raise ValueError(
                    f"RunMetadata.max_num_codes must be within [1, {min(cap, HARD_MAX_PREDICTED_CODES)}], "
                    f"got {self.max_num_codes!r}."
                )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "source_file": self.source_file,
            "source_sha256": self.source_sha256,
            "input_row_count": self.input_row_count,
            "input_profile": self.input_profile,
            "output_mode": self.output_mode,
            "hisco_csv": self.hisco_csv,
            "pst_csv": self.pst_csv,
            "cleaned_csv": self.cleaned_csv,
            "lookup_path": self.lookup_path,
            "lookup_sha256": self.lookup_sha256,
            "weights_id": self.weights_id,
            "slot_capacity": self.slot_capacity,
            "max_num_codes": self.max_num_codes,
            "source_policy_cache_key": self.source_policy_cache_key,
            "decoder_version": self.decoder_version,
            "calibration_version": self.calibration_version,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunMetadata":
        return cls(
            schema_version=str(data.get("schema_version", RUN_METADATA_SCHEMA_VERSION)),
            run_id=str(data["run_id"]),
            timestamp=str(data["timestamp"]),
            source_file=str(data["source_file"]),
            source_sha256=data.get("source_sha256"),
            input_row_count=None if data.get("input_row_count") is None else int(data["input_row_count"]),
            input_profile=str(data.get("input_profile", LEGACY_PST2_V1_PROFILE)),
            output_mode=str(data.get("output_mode", OUTPUT_MODE_DICTIONARY)),
            hisco_csv=data.get("hisco_csv"),
            pst_csv=data.get("pst_csv"),
            cleaned_csv=data.get("cleaned_csv"),
            lookup_path=data.get("lookup_path"),
            lookup_sha256=data.get("lookup_sha256"),
            weights_id=data.get("weights_id"),
            slot_capacity=None if data.get("slot_capacity") is None else int(data["slot_capacity"]),
            max_num_codes=None if data.get("max_num_codes") is None else int(data["max_num_codes"]),
            source_policy_cache_key=data.get("source_policy_cache_key"),
            decoder_version=data.get("decoder_version"),
            calibration_version=data.get("calibration_version"),
            extra=dict(data.get("extra") or {}),
        )


def _ensure_output_path_writable(path: Path, *, overwrite: bool) -> None:
    """Prevent silent overwrites of existing/legacy output files unless explicitly requested."""
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing output file {path}; "
            "pass overwrite=True / --overwrite or specify a distinct output path."
        )


def write_run_metadata(path: Path, metadata: RunMetadata, *, overwrite: bool = False) -> Path:
    path = Path(path)
    _ensure_output_path_writable(path, overwrite=overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = json.dumps(metadata.to_dict(), ensure_ascii=False, indent=2).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def load_run_metadata(path: Path) -> RunMetadata:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Invalid run metadata JSON at {path}: expected object.")
    return RunMetadata.from_dict(raw)


def _resolve_metadata_path(base_dir: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def validate_run_metadata_pairing(
    metadata: RunMetadata,
    *,
    metadata_dir: Path | None = None,
    hisco_csv_path: Path | None = None,
    pst2_csv_path: Path | None = None,
    expected_lookup_sha256: str | None = None,
    profile: str | InputProfile | None = None,
) -> None:
    """Validate that CSVs, lookup digest, and profile agree with run metadata sidecar."""
    if profile is not None:
        req_profile = get_input_profile(profile).name
        meta_profile = get_input_profile(metadata.input_profile).name
        if req_profile != meta_profile:
            raise ValueError(
                f"Run metadata profile mismatch: metadata recorded {meta_profile!r}, "
                f"requested {req_profile!r}."
            )

    if expected_lookup_sha256 is not None and metadata.lookup_sha256 is not None:
        if expected_lookup_sha256.strip().lower() != metadata.lookup_sha256.strip().lower():
            raise ValueError(
                f"Run metadata lookup SHA-256 mismatch: metadata has {metadata.lookup_sha256}, "
                f"requested {expected_lookup_sha256}."
            )

    if hisco_csv_path is not None and metadata.hisco_csv is not None:
        expected_hisco = (
            _resolve_metadata_path(metadata_dir, metadata.hisco_csv)
            if metadata_dir is not None
            else Path(metadata.hisco_csv)
        )
        if expected_hisco is not None and Path(hisco_csv_path).name != expected_hisco.name:
            raise ValueError(
                f"HISCO CSV {Path(hisco_csv_path).name!r} does not match run metadata "
                f"HISCO CSV {expected_hisco.name!r} (run_id={metadata.run_id})."
            )

    if pst2_csv_path is not None and metadata.pst_csv is not None:
        expected_pst = (
            _resolve_metadata_path(metadata_dir, metadata.pst_csv)
            if metadata_dir is not None
            else Path(metadata.pst_csv)
        )
        if expected_pst is not None and Path(pst2_csv_path).name != expected_pst.name:
            raise ValueError(
                f"PST CSV {Path(pst2_csv_path).name!r} does not match run metadata "
                f"PST CSV {expected_pst.name!r} (run_id={metadata.run_id})."
            )


# -----------------------
# Utilities
# -----------------------
def _norm_key(k: str) -> str:
    # strip BOM on first column if present + trim spaces
    return k.replace("\ufeff", "").strip()


def read_csv_dicts(path: Path, encoding: str = "utf-8") -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding=encoding, newline="") as f:
        reader = csv.DictReader(f)
        # normalize fieldnames in-place so DictReader uses clean keys
        if reader.fieldnames:
            reader.fieldnames = [_norm_key(fn) for fn in reader.fieldnames]
        for row in tqdm(reader, desc=f"Reading {path.name}", unit="row"):
            row = {_norm_key(k): v for k, v in row.items()}
            rows.append(row)
    return rows


def _normalize_occ1(
    occ1: str,
    *,
    profile: str | InputProfile = LEGACY_PST2_V1_PROFILE,
    lang: str | None = None,
) -> str:
    """Normalize display title according to profile.

    - Legacy profile: remove leading 'unk[SEP]', replace slashes with spaces,
      strip, and normalize to NFC (exact Node/legacy parity).
    - PST2 v2 profile: preserve original punctuation (including slashes), strip
      only a known leading '<lang>[SEP]' prefix when present, and normalize to NFC.
    """
    prof = get_input_profile(profile)
    if prof.replace_slash_with_space_on_export:
        if occ1.startswith("unk[SEP]"):
            occ1 = occ1[len("unk[SEP]") :]
        occ1 = occ1.replace("/", " ").strip()
        return unicodedata.normalize("NFC", occ1)

    text = str(occ1)
    if lang:
        prefix = f"{lang}[SEP]"
        if text.startswith(prefix):
            text = text[len(prefix) :]
    elif text.startswith("unk[SEP]"):
        text = text[len("unk[SEP]") :]
    else:
        m = _LANG_SEP_PREFIX_RE.match(text)
        if m:
            text = m.group(2)
    return unicodedata.normalize("NFC", text)


def _extract_entry_lang(entry: dict, *, profile: InputProfile) -> str:
    raw_lang = entry.get("lang")
    if raw_lang is not None and str(raw_lang).strip() != "":
        return normalize_language_tag(raw_lang, fallback=profile.default_unk_lang)
    occ1 = str(entry.get("occ1", "") or "")
    m = _LANG_SEP_PREFIX_RE.match(occ1)
    if m:
        return normalize_language_tag(m.group(1), fallback=profile.default_unk_lang)
    return profile.default_unk_lang


def _extract_entry_string(entry: dict, *, profile: InputProfile) -> str:
    if not profile.replace_slash_with_space_on_export:
        for col in ("occ1_raw", "raw_text", "occ1_original"):
            if col in entry and entry[col] is not None:
                return unicodedata.normalize("NFC", str(entry[col]))
        lang_val = _extract_entry_lang(entry, profile=profile)
        return _normalize_occ1(
            str(entry.get("occ1", "") or ""),
            profile=profile,
            lang=lang_val,
        )
    occ1 = entry.get("occ1", "") or ""
    return _normalize_occ1(str(occ1), profile=profile)


def _extract_model_text(entry: dict, raw_string: str, *, profile: InputProfile) -> str:
    if "occ1_clean" in entry and entry["occ1_clean"] is not None:
        return normalize_input_text(entry["occ1_clean"], profile=profile)
    return normalize_input_text(raw_string, profile=profile)


def _normalize_pst_code(code: str, width: int = 8) -> str:
    """Ensure the PST code has the lookup's comma-separated width by right-padding with ',0'."""
    parts = code.split(",")
    while len(parts) < width:
        parts.append("0")
    return ",".join(parts)


def _pst_lookup_width(pst2_lookup: Dict[str, str]) -> int:
    """Return the maximum hierarchy width represented by a PST2 lookup."""
    return max((len(code.split(",")) for code in pst2_lookup), default=8)


def _is_valid_val(val: str | None, scheme: str) -> bool:
    """
    Match the JS guards for whether a predicted code should be used.
    - PST: reject None, "nan", "0", "-1"
    - HISCO: reject None, "nan", "-1"
    """
    if val is None:
        return False
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return False
    if scheme == "pst":
        if s in {"0", "-1"}:
            return False
    else:  # hisco
        if s in {"-1"}:
            return False
    return True


def validate_export_max_num_codes(max_num_codes: int | None) -> int:
    """Validate export ``max_num_codes`` strictly within ``[1, HARD_MAX_PREDICTED_CODES]``."""
    if max_num_codes is None:
        return HARD_MAX_PREDICTED_CODES
    if isinstance(max_num_codes, bool) or not isinstance(max_num_codes, int):
        raise ValueError(
            f"max_num_codes must be an integer within [1, {HARD_MAX_PREDICTED_CODES}], "
            f"got {max_num_codes!r}."
        )
    if max_num_codes < 1 or max_num_codes > HARD_MAX_PREDICTED_CODES:
        raise ValueError(
            f"max_num_codes={max_num_codes} is out of valid range [1, {HARD_MAX_PREDICTED_CODES}] "
            f"(hard maximum predicted occupation codes is {HARD_MAX_PREDICTED_CODES})."
        )
    return max_num_codes


def _ordered_slot_columns(entry: Mapping[str, Any], scheme: str, *, max_num_codes: int | None = None) -> List[str]:
    """Return slot columns ordered by 1-based slot index, hard-capped at ``HARD_MAX_PREDICTED_CODES`` (5)."""
    eff_cap = validate_export_max_num_codes(max_num_codes)
    pattern = _PST_SLOT_COL_RE if scheme == "pst" else _HISCO_SLOT_COL_RE
    slots_by_idx: Dict[int, str] = {}
    for key in entry.keys():
        m = pattern.match(key)
        if not m:
            continue
        idx = int(m.group(1))
        if idx < 1 or idx > eff_cap:
            continue
        # Prefer pst_<i> over pst2_<i> if both exist, else keep whichever is present.
        if idx not in slots_by_idx or key.startswith("pst_"):
            slots_by_idx[idx] = key
    return [slots_by_idx[idx] for idx in sorted(slots_by_idx)]


def _escape_title_for_csv(title: str) -> str:
    t = title.replace('"', '""')
    if any(c in t for c in [",", '"', "\n", "\r"]):
        return f'"{t}"'
    return t


# -----------------------
# IO
# -----------------------

def write_json(path: Path, data, *, overwrite: bool = False) -> None:
    path = Path(path)
    _ensure_output_path_writable(path, overwrite=overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_formatted_entries_streaming(
    path: Path,
    entries: Iterable[FormattedEntry],
    *,
    overwrite: bool = False,
) -> int:
    """Stream formatted entries to a JSON array file without building a full in-memory copy."""
    path = Path(path)
    _ensure_output_path_writable(path, overwrite=overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("[\n")
            for entry in entries:
                if count > 0:
                    handle.write(",\n")
                json.dump(_serialize_entry(entry), handle, ensure_ascii=False)
                count += 1
            handle.write("\n]\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return count


def write_csv(path: Path, titles: Iterable[str], encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding=encoding, newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["title"])
        for t in titles:
            writer.writerow([unicodedata.normalize("NFC", t)])


# -----------------------
# Core: PST2 lookup
# -----------------------

def load_pst2_code_lookup(
    path: Path,
    *,
    expected_sha256: str | None = None,
) -> Dict[str, str]:
    """
    Load updatedPST2CodeDict.json, which is shaped like {id: {code: 'a,b,c,...'}} in your JS.
    Then invert to {code_string -> id} (exactly as in the JS reduce()).
    """
    if expected_sha256 is not None:
        actual = compute_file_sha256(path)
        if actual != expected_sha256.strip().lower():
            raise ValueError(
                f"PST2 lookup SHA-256 mismatch for {path}: "
                f"expected {expected_sha256.strip().lower()}, got {actual}."
            )

    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    inverted: Dict[str, str] = {}
    for _id, entry in raw.items():
        code = entry.get("code")
        if isinstance(code, str) and code:
            inverted[code] = _id
    return inverted


def _parse_optional_list_cell(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "[]"}:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if str(v).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in text.split(";") if part.strip()]


def _parse_optional_float_cell(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    return float(text)


def _parse_optional_int_cell(value: object) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    return int(float(text))


def _parse_optional_bool_cell(value: object) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "null"}:
        return None
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def _parse_optional_json_dict(value: object) -> Dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return dict(value)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, Mapping):
            return dict(parsed)
    except json.JSONDecodeError:
        pass
    return None


# -----------------------
# Prediction builder (Node parity + PST2 v2 complete URI validation)
# -----------------------

def _check_overflow_slots_in_row(
    entry: Mapping[str, Any],
    scheme: str,
    *,
    eff_cap: int,
) -> None:
    """Reject any non-empty predicted code in a slot index > eff_cap when strict_slot_cap=True."""
    pattern = _PST_SLOT_COL_RE if scheme == "pst" else _HISCO_SLOT_COL_RE
    for key, val in entry.items():
        m = pattern.match(key)
        if not m:
            continue
        idx = int(m.group(1))
        if idx > eff_cap and _is_valid_val(val, scheme):
            raise ValueError(
                f"Prediction row contains non-empty slot '{key}'={val!r} exceeding "
                f"max_num_codes={eff_cap} (hard maximum {HARD_MAX_PREDICTED_CODES})."
            )


def _build_prediction(
    entry: dict,
    scheme: str,
    pst2_lookup: Dict[str, str] | PST2Lookup | None,
    counters: Dict[str, int],
    *,
    profile: InputProfile,
    lookup_width: int | None = None,
    max_num_codes: int | None = None,
    strict_slot_cap: bool = False,
) -> Prediction:
    eff_cap = validate_export_max_num_codes(max_num_codes)
    if strict_slot_cap:
        _check_overflow_slots_in_row(entry, scheme, eff_cap=eff_cap)
    is_v2 = profile.name == PST2_V2_PROFILE
    raw_conf = entry.get("conf")
    conf_val: str | float | int | None = raw_conf
    if is_v2 and (raw_conf is None or str(raw_conf).strip().lower() in {"", "nan", "none", "null"}):
        conf_val = None

    if scheme == "pst":
        if pst2_lookup is None:
            raise ValueError("pst2_lookup is required for PST processing")

        slot_cols = _ordered_slot_columns(entry, "pst", max_num_codes=eff_cap)

        if is_v2:
            if not isinstance(pst2_lookup, PST2Lookup):
                raise TypeError("PST2Lookup instance is required for PST2 v2 formatting.")

            raw_codes_cell = _parse_optional_list_cell(entry.get("codes"))
            if len(raw_codes_cell) > HARD_MAX_PREDICTED_CODES:
                raise ValueError(
                    f"Prediction row 'codes' cell contains {len(raw_codes_cell)} entries, "
                    f"exceeding hard maximum {HARD_MAX_PREDICTED_CODES}."
                )

            input_status_raw = str(entry.get("input_status", "") or "").strip() or None
            reason_raw = str(entry.get("reason", "") or "").strip() or None
            decision_method_raw = str(entry.get("decision_method", "") or "").strip() or None
            policy_version_raw = str(entry.get("policy_version", "") or "").strip() or None
            learned_score_val = _parse_optional_float_cell(entry.get("learned_score"))
            hit_slot_cap_val = _parse_optional_bool_cell(entry.get("hit_slot_cap"))
            is_overlength_val = _parse_optional_bool_cell(entry.get("is_overlength"))
            truncated_tokens_val = _parse_optional_int_cell(entry.get("truncated_token_count"))
            calibrated_prob_val = _parse_optional_float_cell(entry.get("calibrated_prob"))
            conf_is_cal_val = _parse_optional_bool_cell(entry.get("confidence_is_calibrated"))
            review_status_raw = str(entry.get("review_status", "") or "").strip() or None
            review_reasons_list = _parse_optional_list_cell(entry.get("review_reasons"))
            raw_score_summary = _parse_optional_json_dict(entry.get("raw_score_summary"))

            is_rule_routed = (
                input_status_raw in {"missing", "needs_context", "no_signal", "needs_review"}
                and decision_method_raw != "model"
            )

            uris: List[str] = []
            exact_codes: List[str] = []
            original_predicted_codes: List[str] = []
            unmapped_codes: List[str] = []

            if is_rule_routed:
                # Never fabricate model confidence for rule-routed rows.
                conf_val = None
                learned_score_val = None
                calibrated_prob_val = None
                conf_is_cal_val = False if conf_is_cal_val is not None else None
                raw_uris = _parse_optional_list_cell(entry.get("uris"))
                if len(raw_uris) > HARD_MAX_PREDICTED_CODES:
                    raise ValueError(
                        f"Rule-routed row 'uris' cell contains {len(raw_uris)} URIs, "
                        f"exceeding hard maximum {HARD_MAX_PREDICTED_CODES}."
                    )
                for raw_uri in raw_uris[:eff_cap]:
                    counters["count"] += 1
                    original_predicted_codes.append(raw_uri)
                    rec = pst2_lookup.resolve_uuid(strip_pst2_prefix(raw_uri))
                    if rec is not None:
                        if rec.curie not in uris:
                            uris.append(rec.curie)
                            exact_codes.append(rec.exact_code)
                    else:
                        unmapped_codes.append(raw_uri)
                        counters["failure_count"] += 1
                if not uris and not unmapped_codes:
                    for code_prop in slot_cols:
                        if _is_valid_val(entry.get(code_prop), "pst"):
                            counters["count"] += 1
                            raw_code = str(entry[code_prop]).strip()
                            original_predicted_codes.append(raw_code)
                            rec = pst2_lookup.resolve_machine_code(raw_code)
                            if rec is not None:
                                if rec.curie not in uris:
                                    uris.append(rec.curie)
                                    exact_codes.append(rec.exact_code)
                            else:
                                unmapped_codes.append(raw_code)
                                counters["failure_count"] += 1
            else:
                for code_prop in slot_cols:
                    if _is_valid_val(entry.get(code_prop), "pst"):
                        counters["count"] += 1
                        raw_code = str(entry[code_prop]).strip()
                        original_predicted_codes.append(raw_code)
                        rec = pst2_lookup.resolve_machine_code(raw_code)
                        if rec is not None:
                            if rec.curie not in uris:
                                uris.append(rec.curie)
                                exact_codes.append(rec.exact_code)
                        else:
                            unmapped_codes.append(raw_code)
                            counters["failure_count"] += 1

            if len(uris) > eff_cap or len(uris) > HARD_MAX_PREDICTED_CODES:
                raise ValueError(
                    f"Formatted prediction emitted {len(uris)} URIs, exceeding cap {eff_cap}."
                )

            # Complete URI mapping validation (B2): if ANY URI is missing, a partially
            # mapped set MUST NOT count as complete; retain original prediction & reason.
            has_unmapped = len(unmapped_codes) > 0
            if has_unmapped:
                counters["incomplete_mappings"] = counters.get("incomplete_mappings", 0) + 1
                mapping_status = MAPPING_STATUS_INCOMPLETE
                uri_mapping_complete = False
                eff_review_status = MAPPING_STATUS_INCOMPLETE
                eff_reason = MAPPING_STATUS_INCOMPLETE
                if MAPPING_STATUS_INCOMPLETE not in review_reasons_list:
                    review_reasons_list.append(MAPPING_STATUS_INCOMPLETE)
                if reason_raw and reason_raw != MAPPING_STATUS_INCOMPLETE and reason_raw not in review_reasons_list:
                    review_reasons_list.append(reason_raw)
            else:
                mapping_status = MAPPING_STATUS_RULE_ROUTED if is_rule_routed else MAPPING_STATUS_COMPLETE
                uri_mapping_complete = True
                eff_review_status = review_status_raw
                eff_reason = reason_raw or ("usable_text" if not is_rule_routed else None)

            return Prediction(
                uris=uris,
                conf=conf_val,
                system="pst",
                input_status=input_status_raw or "usable",
                reason=eff_reason,
                decision_method=decision_method_raw or "model",
                policy_version=policy_version_raw,
                scheme_digest=pst2_lookup.sha256,
                learned_score=learned_score_val,
                codes=exact_codes,
                unmapped_codes=unmapped_codes or None,
                original_predicted_codes=original_predicted_codes if original_predicted_codes else None,
                mapping_status=mapping_status,
                uri_mapping_complete=uri_mapping_complete,
                hit_slot_cap=hit_slot_cap_val,
                is_overlength=is_overlength_val,
                truncated_token_count=truncated_tokens_val if (truncated_tokens_val and truncated_tokens_val > 0) else None,
                calibrated_prob=calibrated_prob_val if conf_is_cal_val is not False else None,
                confidence_is_calibrated=conf_is_cal_val,
                review_status=eff_review_status,
                review_reasons=review_reasons_list or None,
                raw_score_summary=raw_score_summary,
            )

        # Legacy PST2 v1 compatibility path.
        pred = Prediction(uris=[], conf=conf_val)
        if isinstance(pst2_lookup, PST2Lookup):
            legacy_map = pst2_lookup.to_legacy_inverted_dict()
        else:
            legacy_map = pst2_lookup
        eff_width = lookup_width if lookup_width is not None else _pst_lookup_width(legacy_map)
        for code_prop in slot_cols:
            if _is_valid_val(entry.get(code_prop), "pst"):
                counters["count"] += 1
                code = _normalize_pst_code(str(entry[code_prop]), eff_width)
                pst2_code = legacy_map.get(code)
                if pst2_code:
                    pred.uris.append("pst2:" + pst2_code)
                else:
                    counters["failure_count"] += 1
        return pred

    # HISCO (strictly isolated from PST2 lookup and PST2 no-signal fallback)
    hisco_cols = _ordered_slot_columns(entry, "hisco", max_num_codes=max_num_codes)
    hisco_uris: List[str] = []
    for code_prop in hisco_cols:
        if _is_valid_val(entry.get(code_prop), "hisco"):
            hisco_uris.append("hisco:" + str(entry[code_prop]))
    return Prediction(
        uris=hisco_uris,
        conf=conf_val,
        system="hisco" if is_v2 else None,
    )


def _extract_row_identity(
    entry: dict,
    fallback_ordinal: int,
    *,
    profile: InputProfile,
) -> Dict[str, Any]:
    raw_ord = _parse_optional_int_cell(entry.get("row_ordinal"))
    row_ordinal = raw_ord if raw_ord is not None else fallback_ordinal
    raw_id = entry.get("id")
    if raw_id is None or str(raw_id) == "":
        raw_id = entry.get("RowID")
    if raw_id is None or str(raw_id) == "":
        raw_id = entry.get("row_id")
    record_id = None if raw_id is None or str(raw_id) == "" else str(raw_id)
    is_dup_id = _parse_optional_bool_cell(entry.get("is_duplicate_id"))
    source_file = str(entry.get("source_file", "") or "").strip() or None
    raw_text = _extract_entry_string(entry, profile=profile)
    lang = _extract_entry_lang(entry, profile=profile)
    model_text = _extract_model_text(entry, raw_text, profile=profile)
    return {
        "row_ordinal": row_ordinal,
        "id": record_id,
        "is_duplicate_id": is_dup_id,
        "source_file": source_file,
        "raw_text": raw_text,
        "lang": lang,
        "model_text": model_text,
    }


def _annotate_duplicate_ids(identities: List[Dict[str, Any]]) -> int:
    """Populate ``is_duplicate_id`` from observed ID counts if not already set; return duplicate count."""
    id_counts: Dict[str, int] = {}
    for ident in identities:
        rid = ident.get("id")
        if rid is not None and rid != "":
            id_counts[rid] = id_counts.get(rid, 0) + 1
    dup_rows = 0
    for ident in identities:
        rid = ident.get("id")
        if ident.get("is_duplicate_id") is None:
            if rid is not None and rid != "":
                ident["is_duplicate_id"] = id_counts[rid] > 1
            else:
                ident["is_duplicate_id"] = False
        if ident["is_duplicate_id"]:
            dup_rows += 1
    return dup_rows


def _process_entry(
    entry: dict,
    scheme: str,
    pst2_lookup: Dict[str, str] | PST2Lookup | None,
    formatted_entries: List[FormattedEntry],
    counters: Dict[str, int],
    *,
    profile: str | InputProfile = LEGACY_PST2_V1_PROFILE,
    lookup_width: int | None = None,
    entries_by_key: Dict[Any, FormattedEntry] | None = None,
    entries_by_string: Dict[str, FormattedEntry] | None = None,
    row_identity: Dict[str, Any] | None = None,
    max_num_codes: int | None = None,
    seen_row_links_by_key: Dict[Any, set] | None = None,
    strict_slot_cap: bool = False,
) -> None:
    """Mutates formatted_entries and updates counters for dictionary mode."""
    prof = get_input_profile(profile)
    is_v2 = prof.name == PST2_V2_PROFILE
    string_val = _extract_entry_string(entry, profile=prof)
    pred = _build_prediction(
        entry,
        scheme,
        pst2_lookup,
        counters,
        profile=prof,
        lookup_width=lookup_width,
        max_num_codes=max_num_codes,
        strict_slot_cap=strict_slot_cap,
    )

    if is_v2:
        lang_val = row_identity["lang"] if row_identity is not None else _extract_entry_lang(entry, profile=prof)
        model_text_val = (
            row_identity["model_text"]
            if row_identity is not None
            else _extract_model_text(entry, string_val, profile=prof)
        )
        dict_key: Any = (lang_val, model_text_val)
        index_map = entries_by_key if entries_by_key is not None else entries_by_string

        row_link = None
        row_link_sig = None
        if row_identity is not None:
            row_link = {
                "row_ordinal": row_identity["row_ordinal"],
                "id": row_identity["id"],
                "raw_text": row_identity["raw_text"],
            }
            if row_identity.get("source_file") is not None:
                row_link["source_file"] = row_identity["source_file"]
            if row_identity.get("is_duplicate_id") is not None:
                row_link["is_duplicate_id"] = row_identity["is_duplicate_id"]
            row_link_sig = (row_identity["row_ordinal"], row_identity["id"], row_identity["raw_text"])

        existing = index_map.get(dict_key) if index_map is not None else None
        if existing is not None:
            new_sig = (
                pred.system,
                tuple(sorted(set(pred.uris))),
                tuple(sorted(set(pred.original_predicted_codes or ()))),
                pred.input_status,
                pred.reason,
                pred.decision_method,
                pred.mapping_status,
            )
            has_same = any(
                (
                    p.system,
                    tuple(sorted(set(p.uris))),
                    tuple(sorted(set(p.original_predicted_codes or ()))),
                    p.input_status,
                    p.reason,
                    p.decision_method,
                    p.mapping_status,
                )
                == new_sig
                for p in existing.predictions
            )
            if not has_same:
                existing.predictions.append(pred)

            if existing.original_variants is not None and string_val not in existing.original_variants:
                existing.original_variants.append(string_val)

            if row_link is not None and existing.row_links is not None:
                seen_set = (
                    seen_row_links_by_key.setdefault(dict_key, set())
                    if seen_row_links_by_key is not None
                    else None
                )
                if seen_set is None or row_link_sig not in seen_set:
                    if seen_set is not None:
                        seen_set.add(row_link_sig)
                    existing.row_links.append(row_link)
                    existing.row_count = len(existing.row_links)
        else:
            row_links = [row_link] if row_link is not None else None
            if seen_row_links_by_key is not None and row_link_sig is not None:
                seen_row_links_by_key[dict_key] = {row_link_sig}
            formatted = FormattedEntry(
                string=string_val,
                predictions=[pred],
                lang=lang_val,
                model_text=model_text_val,
                original_variants=[string_val],
                row_links=row_links,
                row_count=len(row_links) if row_links is not None else None,
            )
            formatted_entries.append(formatted)
            if index_map is not None:
                index_map[dict_key] = formatted
        return

    # Legacy compatibility path (keyed by string only)
    formatted = FormattedEntry(string=string_val, predictions=[pred])
    index_map = entries_by_string if entries_by_string is not None else entries_by_key
    existing = (
        index_map.get(formatted.string)
        if index_map is not None
        else next((e for e in formatted_entries if e.string == formatted.string), None)
    )
    if existing:
        new_uris_join = "".join(pred.uris)
        has_same = any("".join(p.uris) == new_uris_join for p in existing.predictions)
        if not has_same:
            existing.predictions.extend(formatted.predictions)
    else:
        formatted_entries.append(formatted)
        if index_map is not None:
            index_map[formatted.string] = formatted


def _find_duplicates(entries: List[FormattedEntry]) -> List[Tuple[str, int]]:
    counts: Dict[str, int] = {}
    for e in entries:
        counts[e.string] = counts.get(e.string, 0) + 1
    dupes = [(s, c) for s, c in counts.items() if c > 1]
    dupes.sort(key=lambda x: (-x[1], x[0]))
    return dupes


def _format_record_mode(
    raw_pst2: List[dict] | None,
    raw_hisco: List[dict] | None,
    pst2_lookup_obj: Dict[str, str] | PST2Lookup | None,
    lookup_width: int | None,
    *,
    profile: InputProfile,
    counters: Dict[str, int],
    max_num_codes: int | None = None,
    strict_slot_cap: bool = False,
) -> Tuple[List[FormattedEntry], int, int]:
    """Build 1:1 record-mode outputs matching input row count and order exactly."""
    if raw_pst2 is not None and raw_hisco is not None and len(raw_pst2) != len(raw_hisco):
        raise ValueError(
            f"Record mode requires equal row counts across paired CSVs: "
            f"PST has {len(raw_pst2)} rows, HISCO has {len(raw_hisco)} rows."
        )

    primary_rows = raw_pst2 if raw_pst2 is not None else raw_hisco
    assert primary_rows is not None
    n_rows = len(primary_rows)

    identities = [
        _extract_row_identity(primary_rows[i], i, profile=profile)
        for i in range(n_rows)
    ]
    dup_id_rows = _annotate_duplicate_ids(identities)

    # Index secondary CSV by row_ordinal (falling back to positional index).
    hisco_by_ord: Dict[int, dict] = {}
    if raw_hisco is not None and raw_pst2 is not None:
        for idx, hrow in enumerate(raw_hisco):
            h_ord = _parse_optional_int_cell(hrow.get("row_ordinal"))
            key = h_ord if h_ord is not None else idx
            hisco_by_ord[key] = hrow

    entries: List[FormattedEntry] = []
    for idx in range(n_rows):
        ident = identities[idx]
        preds: List[Prediction] = []

        if raw_pst2 is not None:
            preds.append(
                _build_prediction(
                    raw_pst2[idx],
                    "pst",
                    pst2_lookup_obj,
                    counters,
                    profile=profile,
                    lookup_width=lookup_width,
                    max_num_codes=max_num_codes,
                    strict_slot_cap=strict_slot_cap,
                )
            )
            if raw_hisco is not None:
                hrow = hisco_by_ord.get(ident["row_ordinal"], raw_hisco[idx])
                h_id = hrow.get("id")
                if ident["id"] is not None and h_id is not None and str(h_id) != "" and str(h_id) != ident["id"]:
                    raise ValueError(
                        f"Record alignment ID mismatch at row_ordinal={ident['row_ordinal']}: "
                        f"PST id={ident['id']!r} vs HISCO id={str(h_id)!r}."
                    )
                preds.append(
                    _build_prediction(
                        hrow,
                        "hisco",
                        None,
                        counters,
                        profile=profile,
                        max_num_codes=max_num_codes,
                        strict_slot_cap=strict_slot_cap,
                    )
                )
        elif raw_hisco is not None:
            preds.append(
                _build_prediction(
                    raw_hisco[idx],
                    "hisco",
                    None,
                    counters,
                    profile=profile,
                    max_num_codes=max_num_codes,
                    strict_slot_cap=strict_slot_cap,
                )
            )

        entries.append(
            FormattedEntry(
                string=ident["raw_text"],
                predictions=preds,
                lang=ident["lang"],
                model_text=ident["model_text"],
                row_ordinal=ident["row_ordinal"],
                record_id=ident["id"],
                is_duplicate_id=ident["is_duplicate_id"],
                source_file=ident["source_file"],
            )
        )

    return entries, n_rows, dup_id_rows


def format_predictions(
    hisco_csv_path: Path | None = None,
    pst2_csv_path: Path | None = None,
    pst2_lookup_json_path: Path | None = None,
    csv_encoding: str = "utf-8",
    *,
    profile: str | InputProfile = LEGACY_PST2_V1_PROFILE,
    expected_lookup_sha256: str | None = None,
    output_mode: str = OUTPUT_MODE_DICTIONARY,
    max_num_codes: int | None = None,
    metadata_path: Path | None = None,
    allowed_data_root: str | Path | None = None,
    strict_slot_cap: bool = False,
) -> Tuple[List[FormattedEntry], FormatStats]:
    if output_mode not in VALID_OUTPUT_MODES:
        raise ValueError(
            f"Unsupported output_mode {output_mode!r}. Expected one of {VALID_OUTPUT_MODES}."
        )
    if max_num_codes is not None:
        max_num_codes = validate_export_max_num_codes(max_num_codes)

    if metadata_path is not None:
        meta = load_run_metadata(Path(metadata_path))
        meta_dir = Path(metadata_path).parent
        if max_num_codes is None and meta.max_num_codes is not None:
            max_num_codes = validate_export_max_num_codes(meta.max_num_codes)
        if hisco_csv_path is None and meta.hisco_csv:
            hisco_csv_path = _resolve_metadata_path(meta_dir, meta.hisco_csv)
        if pst2_csv_path is None and meta.pst_csv:
            pst2_csv_path = _resolve_metadata_path(meta_dir, meta.pst_csv)
        if pst2_lookup_json_path is None and meta.lookup_path:
            pst2_lookup_json_path = _resolve_metadata_path(meta_dir, meta.lookup_path)
        if expected_lookup_sha256 is None and meta.lookup_sha256:
            expected_lookup_sha256 = meta.lookup_sha256
        validate_run_metadata_pairing(
            meta,
            metadata_dir=meta_dir,
            hisco_csv_path=hisco_csv_path,
            pst2_csv_path=pst2_csv_path,
            expected_lookup_sha256=expected_lookup_sha256,
            profile=profile,
        )

    if hisco_csv_path is None and pst2_csv_path is None:
        raise ValueError("At least one prediction CSV path is required.")

    prof = get_input_profile(profile)
    counters: Dict[str, int] = {"count": 0, "failure_count": 0, "incomplete_mappings": 0}
    scheme_digest: str | None = None

    raw_pst2: List[dict] | None = None
    pst2_lookup_obj: Dict[str, str] | PST2Lookup | None = None
    lookup_width: int | None = None

    if pst2_csv_path is not None:
        if pst2_lookup_json_path is None:
            raise ValueError("pst2_lookup_json_path is required when formatting PST predictions.")
        raw_pst2 = read_csv_dicts(pst2_csv_path, encoding=csv_encoding)
        if prof.name == PST2_V2_PROFILE:
            pst2_lookup_obj = PST2Lookup.from_json_file(
                pst2_lookup_json_path,
                profile=prof,
                expected_sha256=expected_lookup_sha256,
                allowed_data_root=allowed_data_root,
            )
            scheme_digest = pst2_lookup_obj.sha256
        else:
            pst2_lookup_obj = load_pst2_code_lookup(
                pst2_lookup_json_path,
                expected_sha256=expected_lookup_sha256,
            )
            scheme_digest = compute_file_sha256(pst2_lookup_json_path)
            lookup_width = _pst_lookup_width(pst2_lookup_obj)

    raw_hisco: List[dict] | None = None
    if hisco_csv_path is not None:
        raw_hisco = read_csv_dicts(hisco_csv_path, encoding=csv_encoding)

    if output_mode == OUTPUT_MODE_RECORD:
        formatted, total_source_rows, dup_id_rows = _format_record_mode(
            raw_pst2,
            raw_hisco,
            pst2_lookup_obj,
            lookup_width,
            profile=prof,
            counters=counters,
            max_num_codes=max_num_codes,
            strict_slot_cap=strict_slot_cap,
        )
        duplicates = _find_duplicates(formatted)
        stats = FormatStats(
            total_predictions_processed=counters["count"],
            failures=counters["failure_count"],
            duplicate_strings=duplicates,
            scheme_digest=scheme_digest,
            profile=prof.name,
            output_mode=output_mode,
            incomplete_uri_mappings=counters["incomplete_mappings"],
            total_source_rows=total_source_rows,
            total_output_entries=len(formatted),
            duplicate_id_rows=dup_id_rows,
        )
        return formatted, stats

    # Dictionary mode
    formatted: List[FormattedEntry] = []
    entries_by_key: Dict[Any, FormattedEntry] = {}
    seen_row_links_by_key: Dict[Any, set] = {}
    total_source_rows = 0
    dup_id_rows = 0

    if raw_pst2 is not None:
        pst_identities = [
            _extract_row_identity(row, idx, profile=prof)
            for idx, row in enumerate(raw_pst2)
        ]
        dup_id_rows = _annotate_duplicate_ids(pst_identities)
        total_source_rows = len(raw_pst2)
        for row, ident in zip(
            tqdm(raw_pst2, desc="Processing PST2 predictions", unit="row"),
            pst_identities,
        ):
            _process_entry(
                row,
                "pst",
                pst2_lookup_obj,
                formatted,
                counters,
                profile=prof,
                lookup_width=lookup_width,
                entries_by_key=entries_by_key,
                row_identity=ident if prof.name == PST2_V2_PROFILE else None,
                max_num_codes=max_num_codes,
                seen_row_links_by_key=seen_row_links_by_key,
                strict_slot_cap=strict_slot_cap,
            )

    if raw_hisco is not None:
        hisco_identities = [
            _extract_row_identity(row, idx, profile=prof)
            for idx, row in enumerate(raw_hisco)
        ]
        if raw_pst2 is None:
            dup_id_rows = _annotate_duplicate_ids(hisco_identities)
            total_source_rows = len(raw_hisco)
        for row, ident in zip(
            tqdm(raw_hisco, desc="Processing HISCO predictions", unit="row"),
            hisco_identities,
        ):
            _process_entry(
                row,
                "hisco",
                pst2_lookup=None,
                formatted_entries=formatted,
                counters=counters,
                profile=prof,
                entries_by_key=entries_by_key,
                row_identity=ident if prof.name == PST2_V2_PROFILE else None,
                max_num_codes=max_num_codes,
                seen_row_links_by_key=seen_row_links_by_key,
                strict_slot_cap=strict_slot_cap,
            )

    duplicates = _find_duplicates(formatted)
    stats = FormatStats(
        total_predictions_processed=counters["count"],
        failures=counters["failure_count"],
        duplicate_strings=duplicates,
        scheme_digest=scheme_digest,
        profile=prof.name,
        output_mode=output_mode,
        incomplete_uri_mappings=counters["incomplete_mappings"],
        total_source_rows=total_source_rows,
        total_output_entries=len(formatted),
        duplicate_id_rows=dup_id_rows,
    )
    return formatted, stats


def format_predictions_from_metadata(
    metadata_path: Path,
    *,
    output_mode: str | None = None,
    csv_encoding: str = "utf-8-sig",
    pst2_lookup_json_path: Path | None = None,
    expected_lookup_sha256: str | None = None,
) -> Tuple[List[FormattedEntry], FormatStats, RunMetadata]:
    """Pair and format prediction CSVs using a run metadata sidecar."""
    meta = load_run_metadata(Path(metadata_path))
    eff_mode = output_mode if output_mode is not None else meta.output_mode
    entries, stats = format_predictions(
        pst2_lookup_json_path=pst2_lookup_json_path,
        csv_encoding=csv_encoding,
        profile=meta.input_profile,
        expected_lookup_sha256=expected_lookup_sha256,
        output_mode=eff_mode,
        max_num_codes=meta.max_num_codes,
        metadata_path=Path(metadata_path),
    )
    return entries, stats, meta


def _iter_csv_dicts(path: Path, encoding: str = "utf-8") -> Iterable[dict]:
    with path.open("r", encoding=encoding, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames:
            reader.fieldnames = [_norm_key(fn) for fn in reader.fieldnames]
        for row in reader:
            yield {_norm_key(k): v for k, v in row.items()}


def stream_format_record_mode_to_json(
    output_json_path: Path,
    *,
    hisco_csv_path: Path | None = None,
    pst2_csv_path: Path | None = None,
    pst2_lookup_json_path: Path | None = None,
    csv_encoding: str = "utf-8",
    profile: str | InputProfile = PST2_V2_PROFILE,
    expected_lookup_sha256: str | None = None,
    max_num_codes: int | None = None,
    metadata_path: Path | None = None,
    allowed_data_root: str | Path | None = None,
    strict_slot_cap: bool = False,
    overwrite: bool = False,
) -> FormatStats:
    """Stream 1:1 record-mode CSV rows directly to a JSON file in O(1) entry memory."""
    _ensure_output_path_writable(Path(output_json_path), overwrite=overwrite)
    if max_num_codes is not None:
        max_num_codes = validate_export_max_num_codes(max_num_codes)
    if metadata_path is not None:
        meta = load_run_metadata(Path(metadata_path))
        meta_dir = Path(metadata_path).parent
        if max_num_codes is None and meta.max_num_codes is not None:
            max_num_codes = validate_export_max_num_codes(meta.max_num_codes)
        if hisco_csv_path is None and meta.hisco_csv:
            hisco_csv_path = _resolve_metadata_path(meta_dir, meta.hisco_csv)
        if pst2_csv_path is None and meta.pst_csv:
            pst2_csv_path = _resolve_metadata_path(meta_dir, meta.pst_csv)
        if pst2_lookup_json_path is None and meta.lookup_path:
            pst2_lookup_json_path = _resolve_metadata_path(meta_dir, meta.lookup_path)
        if expected_lookup_sha256 is None and meta.lookup_sha256:
            expected_lookup_sha256 = meta.lookup_sha256
        validate_run_metadata_pairing(
            meta,
            metadata_dir=meta_dir,
            hisco_csv_path=hisco_csv_path,
            pst2_csv_path=pst2_csv_path,
            expected_lookup_sha256=expected_lookup_sha256,
            profile=profile,
        )

    if hisco_csv_path is None and pst2_csv_path is None:
        raise ValueError("At least one prediction CSV path is required.")

    prof = get_input_profile(profile)
    counters: Dict[str, int] = {"count": 0, "failure_count": 0, "incomplete_mappings": 0}
    scheme_digest: str | None = None
    pst2_lookup_obj: Dict[str, str] | PST2Lookup | None = None
    lookup_width: int | None = None

    if pst2_csv_path is not None:
        if pst2_lookup_json_path is None:
            raise ValueError("pst2_lookup_json_path is required when formatting PST predictions.")
        if prof.name == PST2_V2_PROFILE:
            pst2_lookup_obj = PST2Lookup.from_json_file(
                pst2_lookup_json_path,
                profile=prof,
                expected_sha256=expected_lookup_sha256,
                allowed_data_root=allowed_data_root,
            )
            scheme_digest = pst2_lookup_obj.sha256
        else:
            pst2_lookup_obj = load_pst2_code_lookup(
                pst2_lookup_json_path,
                expected_sha256=expected_lookup_sha256,
            )
            scheme_digest = compute_file_sha256(pst2_lookup_json_path)
            lookup_width = _pst_lookup_width(pst2_lookup_obj)

    primary_path = pst2_csv_path if pst2_csv_path is not None else hisco_csv_path
    assert primary_path is not None

    # Lightweight pre-scan only if CSV lacks explicit is_duplicate_id annotations.
    id_counts: Dict[str, int] = {}
    need_id_scan = False
    with primary_path.open("r", encoding=csv_encoding, newline="") as f_hdr:
        hdr_reader = csv.DictReader(f_hdr)
        norm_fields = {_norm_key(fn) for fn in (hdr_reader.fieldnames or ())}
        need_id_scan = "id" in norm_fields and "is_duplicate_id" not in norm_fields
    if need_id_scan:
        for row in _iter_csv_dicts(primary_path, encoding=csv_encoding):
            rid = row.get("id")
            if rid is not None and str(rid) != "":
                id_counts[str(rid)] = id_counts.get(str(rid), 0) + 1

    total_rows = 0
    dup_id_rows = 0

    def _entry_generator() -> Iterable[FormattedEntry]:
        nonlocal total_rows, dup_id_rows
        if pst2_csv_path is not None and hisco_csv_path is not None:
            pst_iter = iter(_iter_csv_dicts(pst2_csv_path, encoding=csv_encoding))
            hisco_iter = iter(_iter_csv_dicts(hisco_csv_path, encoding=csv_encoding))
            idx = 0
            while True:
                p_row = next(pst_iter, None)
                h_row = next(hisco_iter, None)
                if p_row is None and h_row is None:
                    break
                if p_row is None or h_row is None:
                    raise ValueError(
                        "Record mode requires equal row counts across paired PST and HISCO CSVs."
                    )
                ident = _extract_row_identity(p_row, idx, profile=prof)
                if ident["is_duplicate_id"] is None:
                    rid = ident["id"]
                    ident["is_duplicate_id"] = bool(rid and id_counts.get(rid, 0) > 1)
                if ident["is_duplicate_id"]:
                    dup_id_rows += 1
                h_id = h_row.get("id")
                if ident["id"] is not None and h_id is not None and str(h_id) != "" and str(h_id) != ident["id"]:
                    raise ValueError(
                        f"Record alignment ID mismatch at row_ordinal={ident['row_ordinal']}: "
                        f"PST id={ident['id']!r} vs HISCO id={str(h_id)!r}."
                    )
                preds = [
                    _build_prediction(
                        p_row,
                        "pst",
                        pst2_lookup_obj,
                        counters,
                        profile=prof,
                        lookup_width=lookup_width,
                        max_num_codes=max_num_codes,
                        strict_slot_cap=strict_slot_cap,
                    ),
                    _build_prediction(
                        h_row,
                        "hisco",
                        None,
                        counters,
                        profile=prof,
                        max_num_codes=max_num_codes,
                        strict_slot_cap=strict_slot_cap,
                    ),
                ]
                total_rows += 1
                idx += 1
                yield FormattedEntry(
                    string=ident["raw_text"],
                    predictions=preds,
                    lang=ident["lang"],
                    model_text=ident["model_text"],
                    row_ordinal=ident["row_ordinal"],
                    record_id=ident["id"],
                    is_duplicate_id=ident["is_duplicate_id"],
                    source_file=ident["source_file"],
                )
        else:
            scheme = "pst" if pst2_csv_path is not None else "hisco"
            for idx, row in enumerate(_iter_csv_dicts(primary_path, encoding=csv_encoding)):
                ident = _extract_row_identity(row, idx, profile=prof)
                if ident["is_duplicate_id"] is None:
                    rid = ident["id"]
                    ident["is_duplicate_id"] = bool(rid and id_counts.get(rid, 0) > 1)
                if ident["is_duplicate_id"]:
                    dup_id_rows += 1
                pred = _build_prediction(
                    row,
                    scheme,
                    pst2_lookup_obj if scheme == "pst" else None,
                    counters,
                    profile=prof,
                    lookup_width=lookup_width if scheme == "pst" else None,
                    max_num_codes=max_num_codes,
                    strict_slot_cap=strict_slot_cap,
                )
                total_rows += 1
                yield FormattedEntry(
                    string=ident["raw_text"],
                    predictions=[pred],
                    lang=ident["lang"],
                    model_text=ident["model_text"],
                    row_ordinal=ident["row_ordinal"],
                    record_id=ident["id"],
                    is_duplicate_id=ident["is_duplicate_id"],
                    source_file=ident["source_file"],
                )

    written = write_formatted_entries_streaming(
        output_json_path,
        _entry_generator(),
        overwrite=overwrite,
    )
    return FormatStats(
        total_predictions_processed=counters["count"],
        failures=counters["failure_count"],
        duplicate_strings=[],
        scheme_digest=scheme_digest,
        profile=prof.name,
        output_mode=OUTPUT_MODE_RECORD,
        incomplete_uri_mappings=counters["incomplete_mappings"],
        total_source_rows=total_rows,
        total_output_entries=written,
        duplicate_id_rows=dup_id_rows,
    )


# -----------------------
# Chunking & CSV export (Node parity)
# -----------------------

def split_into_quarters(seq: List[FormattedEntry]) -> List[List[FormattedEntry]]:
    total = len(seq)
    qsize = total // 4
    return [
        seq[:qsize],
        seq[qsize : 2 * qsize],
        seq[2 * qsize : 3 * qsize],
        seq[3 * qsize :],
    ]


def sample_from_each_quarter(
    quarters: List[List[FormattedEntry]],
    sample_size: int = 300,
    seed: int | None = 42,
) -> List[List[FormattedEntry]]:
    rng = random.Random(seed)
    samples: List[List[FormattedEntry]] = []
    for q in quarters:
        q_copy = q[:]
        rng.shuffle(q_copy)
        samples.append(q_copy[:sample_size])
    return samples


def entries_to_titles(entries: Iterable[FormattedEntry]) -> List[str]:
    return [e.string for e in entries]


def write_quarter_samples(
    formatted_entries: List[FormattedEntry],
    out_dir: Path,
    base_name: str,
    sample_size: int = 300,
    seed: int | None = 42,
    csv_encoding: str = "utf-8-sig",
) -> List[Tuple[Path, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)

    def to_plain(e: FormattedEntry) -> dict:
        return {
            "string": e.string,
            "predictions": [{"uris": p.uris, "conf": p.conf} for p in e.predictions],
        }

    quarters = split_into_quarters(formatted_entries)
    samples = sample_from_each_quarter(quarters, sample_size=sample_size, seed=seed)

    results: List[Tuple[Path, Path]] = []
    for i, sample in enumerate(samples, start=1):
        json_path = out_dir / f"{base_name}_chunk{i}.json"
        csv_path = out_dir / f"{base_name}_titles_chunk{i}.csv"

        json_data = [to_plain(e) for e in sample]
        write_json(json_path, json_data)

        titles = entries_to_titles(sample)
        write_csv(csv_path, titles, encoding=csv_encoding)

        unique_count = len(set(titles))
        tqdm.write(f"Quarter {i}: JSON and CSV written.")
        tqdm.write(f"Quarter {i}: Unique titles in CSV: {unique_count}")

        results.append((json_path, csv_path))

    return results


# -----------------------
# JSON round-trip helpers
# -----------------------

def _serialize_prediction(p: Prediction) -> dict:
    item: dict = {"uris": p.uris, "conf": p.conf}
    has_structured = any(
        val is not None
        for val in (
            p.system,
            p.input_status,
            p.reason,
            p.decision_method,
            p.policy_version,
            p.scheme_digest,
            p.learned_score,
            p.codes,
            p.unmapped_codes,
            p.original_predicted_codes,
            p.mapping_status,
            p.uri_mapping_complete,
            p.hit_slot_cap,
            p.is_overlength,
            p.truncated_token_count,
            p.calibrated_prob,
            p.confidence_is_calibrated,
            p.review_status,
            p.review_reasons,
            p.raw_score_summary,
        )
    )
    if has_structured:
        if p.system is not None:
            item["system"] = p.system
        if p.input_status is not None:
            item["input_status"] = p.input_status
        if p.reason is not None:
            item["reason"] = p.reason
        if p.decision_method is not None:
            item["decision_method"] = p.decision_method
        if p.policy_version is not None:
            item["policy_version"] = p.policy_version
        if p.scheme_digest is not None:
            item["scheme_digest"] = p.scheme_digest
        if p.input_status is not None or p.learned_score is not None:
            item["learned_score"] = p.learned_score
        if p.codes is not None:
            item["codes"] = p.codes
        if p.unmapped_codes:
            item["unmapped_codes"] = p.unmapped_codes
        if p.original_predicted_codes is not None:
            item["original_predicted_codes"] = p.original_predicted_codes
        if p.mapping_status is not None:
            item["mapping_status"] = p.mapping_status
        if p.uri_mapping_complete is not None:
            item["uri_mapping_complete"] = p.uri_mapping_complete
        if p.hit_slot_cap is not None:
            item["hit_slot_cap"] = p.hit_slot_cap
        if p.is_overlength is not None:
            item["is_overlength"] = p.is_overlength
        if p.truncated_token_count is not None:
            item["truncated_token_count"] = p.truncated_token_count
        if p.calibrated_prob is not None:
            item["calibrated_prob"] = p.calibrated_prob
        if p.confidence_is_calibrated is not None:
            item["confidence_is_calibrated"] = p.confidence_is_calibrated
        if p.review_status is not None:
            item["review_status"] = p.review_status
        if p.review_reasons:
            item["review_reasons"] = p.review_reasons
        if p.raw_score_summary is not None:
            item["raw_score_summary"] = p.raw_score_summary
    return item


def _serialize_entry(e: FormattedEntry) -> dict:
    item: dict = {
        "string": e.string,
        "predictions": [_serialize_prediction(p) for p in e.predictions],
    }
    if e.lang is not None:
        item["lang"] = e.lang
    if e.model_text is not None:
        item["model_text"] = e.model_text
    if e.row_ordinal is not None:
        item["row_ordinal"] = e.row_ordinal
    if e.record_id is not None:
        item["id"] = e.record_id
    if e.is_duplicate_id is not None:
        item["is_duplicate_id"] = e.is_duplicate_id
    if e.source_file is not None:
        item["source_file"] = e.source_file
    if e.original_variants is not None:
        item["original_variants"] = e.original_variants
    if e.row_links is not None:
        item["row_links"] = e.row_links
    if e.row_count is not None:
        item["row_count"] = e.row_count
    return item


def serialize_formatted_entries(entries: List[FormattedEntry]) -> List[dict]:
    return [_serialize_entry(e) for e in entries]


def deserialize_formatted_entries(data: List[dict]) -> List[FormattedEntry]:
    out: List[FormattedEntry] = []
    for item in data:
        preds = [
            Prediction(
                uris=p.get("uris", []),
                conf=p.get("conf"),
                system=p.get("system"),
                input_status=p.get("input_status"),
                reason=p.get("reason"),
                decision_method=p.get("decision_method"),
                policy_version=p.get("policy_version"),
                scheme_digest=p.get("scheme_digest"),
                learned_score=p.get("learned_score"),
                codes=p.get("codes"),
                unmapped_codes=p.get("unmapped_codes"),
                original_predicted_codes=p.get("original_predicted_codes"),
                mapping_status=p.get("mapping_status"),
                uri_mapping_complete=p.get("uri_mapping_complete"),
                hit_slot_cap=p.get("hit_slot_cap"),
                is_overlength=p.get("is_overlength"),
                truncated_token_count=p.get("truncated_token_count"),
                calibrated_prob=p.get("calibrated_prob"),
                confidence_is_calibrated=p.get("confidence_is_calibrated"),
                review_status=p.get("review_status"),
                review_reasons=p.get("review_reasons"),
                raw_score_summary=p.get("raw_score_summary"),
            )
            for p in item.get("predictions", [])
        ]
        out.append(
            FormattedEntry(
                string=item.get("string", ""),
                predictions=preds,
                lang=item.get("lang"),
                model_text=item.get("model_text"),
                row_ordinal=item.get("row_ordinal"),
                record_id=item.get("id"),
                is_duplicate_id=item.get("is_duplicate_id"),
                source_file=item.get("source_file"),
                original_variants=item.get("original_variants"),
                row_links=item.get("row_links"),
                row_count=item.get("row_count"),
            )
        )
    return out


# -----------------------
# Simple CLI (optional)
# -----------------------

def main_cli(
    hisco_csv: str | None,
    pst2_csv: str | None,
    pst2_lookup_json: str | None,
    output_formatted_json: str,
    chunk_out_dir: str | None = None,
    chunk_base_name: str = "census_below_preds",
    sample_size: int = 300,
    seed: int | None = 42,
    profile: str = LEGACY_PST2_V1_PROFILE,
    expected_lookup_sha256: str | None = None,
    output_mode: str = OUTPUT_MODE_DICTIONARY,
    metadata_path: str | None = None,
    max_num_codes: int | None = HARD_MAX_PREDICTED_CODES,
    allowed_data_root: str | None = None,
    strict_slot_cap: bool = False,
    overwrite: bool = False,
) -> None:
    eff_max_num_codes = validate_export_max_num_codes(max_num_codes)
    hisco_csv_path = Path(hisco_csv) if hisco_csv else None
    pst2_csv_path = Path(pst2_csv) if pst2_csv else None
    pst2_lookup_path = Path(pst2_lookup_json) if pst2_lookup_json else None
    meta_path = Path(metadata_path) if metadata_path else None
    out_json_path = Path(output_formatted_json)
    _ensure_output_path_writable(out_json_path, overwrite=overwrite)

    entries, stats = format_predictions(
        hisco_csv_path,
        pst2_csv_path,
        pst2_lookup_path,
        profile=profile,
        expected_lookup_sha256=expected_lookup_sha256,
        output_mode=output_mode,
        max_num_codes=eff_max_num_codes,
        metadata_path=meta_path,
        allowed_data_root=allowed_data_root,
        strict_slot_cap=strict_slot_cap,
    )

    if stats.duplicate_strings:
        tqdm.write("Duplicate entries found for the following strings:")
        for s, c in stats.duplicate_strings:
            tqdm.write(f'"{s}" occurs {c} times')
    else:
        tqdm.write("No duplicate entries found.")

    write_json(out_json_path, serialize_formatted_entries(entries), overwrite=overwrite)

    tqdm.write("Data processing and export completed successfully.")
    tqdm.write(
        f"Total predictions processed: {stats.total_predictions_processed} "
        f"Failures: {stats.failures} "
        f"Incomplete URI mappings: {stats.incomplete_uri_mappings}"
    )

    if chunk_out_dir:
        write_quarter_samples(
            entries,
            out_dir=Path(chunk_out_dir),
            base_name=chunk_base_name,
            sample_size=sample_size,
            seed=seed,
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Format predictions and create quarter samples + CSVs")
    p.add_argument("--hisco", default=None, help="Path to predictions_hisco.csv")
    p.add_argument("--pst2", default=None, help="Path to predictions_pst2.csv")
    p.add_argument("--lookup", default=None, help="Path to pinned PST2 lookup JSON (e.g., PST2_Code_Lookup.json)")
    p.add_argument("--metadata", default=None, help="Optional run metadata sidecar JSON for paired --format-only.")
    p.add_argument("--out", required=True, help="Output JSON for formatted predictions")
    p.add_argument("--chunks", default=None, help="Directory to write quarter chunk files (optional)")
    p.add_argument("--base", default="census_below_preds", help="Base name for chunk files")
    p.add_argument("--n", type=int, default=300, help="Sample size per quarter")
    p.add_argument("--seed", type=int, default=42, help="Random seed for sampling (or omit to be non-deterministic)")
    p.add_argument(
        "--profile",
        choices=[LEGACY_PST2_V1_PROFILE, PST2_V2_PROFILE],
        default=LEGACY_PST2_V1_PROFILE,
        help="Formatting profile (legacy_pst2_v1 preserves archived behavior; pst2_v2 preserves punctuation and canonical 9-component lookup).",
    )
    p.add_argument(
        "--output-mode",
        choices=list(VALID_OUTPUT_MODES),
        default=OUTPUT_MODE_DICTIONARY,
        help="Export mode: 'record' (1:1 row order & IDs) or 'dictionary' (keyed by (lang, model_text) in pst2_v2 with variants & row links).",
    )
    p.add_argument(
        "--expected-lookup-sha256",
        default=None,
        help="Optional pinned SHA-256 digest for the PST2 lookup JSON.",
    )
    p.add_argument(
        "--max-num-codes",
        type=int,
        default=HARD_MAX_PREDICTED_CODES,
        help=f"Maximum number of predicted codes per entry (1..{HARD_MAX_PREDICTED_CODES}, default {HARD_MAX_PREDICTED_CODES}).",
    )
    p.add_argument(
        "--allowed-data-root",
        default=None,
        help="Optional root directory enforcing strict PST2 lookup path containment under pst2_v2.",
    )
    p.add_argument(
        "--strict-slot-cap",
        action="store_true",
        default=False,
        help="Fail explicitly if any input prediction CSV row contains a non-empty code beyond --max-num-codes.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Explicitly allow overwriting an existing output JSON file.",
    )
    args = p.parse_args()

    main_cli(
        hisco_csv=args.hisco,
        pst2_csv=args.pst2,
        pst2_lookup_json=args.lookup,
        output_formatted_json=args.out,
        chunk_out_dir=args.chunks,
        chunk_base_name=args.base,
        sample_size=args.n,
        seed=args.seed,
        profile=args.profile,
        expected_lookup_sha256=args.expected_lookup_sha256,
        output_mode=args.output_mode,
        metadata_path=args.metadata,
        max_num_codes=args.max_num_codes,
        allowed_data_root=args.allowed_data_root,
        strict_slot_cap=args.strict_slot_cap,
        overwrite=args.overwrite,
    )
