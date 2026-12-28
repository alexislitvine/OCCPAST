# run_predictions_and_format.py
from __future__ import annotations

from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass, field
import datetime
import json
import os
import re
import tempfile
from typing import Any, Callable, Mapping, Sequence
import unicodedata
import uuid

from tqdm import tqdm

try:
    import pandas as pd
except ImportError:  # pragma: no cover - pure-Python environment without pandas
    pd = None  # type: ignore[assignment]

from histocc.artifact_manifest import load_artifact_manifest
from histocc.calibration import SetCorrectnessCalibrator
from histocc.input_profiles import (
    HARD_MAX_PREDICTED_CODES,
    LEGACY_HISCO_PROFILE,
    LEGACY_PST2_V1_PROFILE,
    PST2_V2_PROFILE,
    InputProfile,
    build_model_input,
    get_input_profile,
    is_missing_raw_value,
    normalize_input_text,
    normalize_language_tag,
    read_csv_kwargs_no_na_coercion,
)
from histocc.pst2_lookup import PST2Lookup, compute_file_sha256
from histocc.no_signal import (
    DEFAULT_FREE_TEXT_POLICY,
    SourcePolicy,
    make_free_text_policy,
    make_numeric_id_policy,
    screen_batch,
)
from histocc.prediction_assets import (
    BoundedInferenceCache,
    build_inference_cache_key,
    validate_decode_mode,
)
from histocc.utils.decoder import DECODER_VERSION, validate_max_num_codes

MAX_PARALLEL_SYSTEMS = 2
HOW_MANY_PREDS = HARD_MAX_PREDICTED_CODES
DEFAULT_PREDICTION_COLUMN = "occ1_original"
DEFAULT_CACHE_MAX_ENTRIES = 50_000


def _require_pandas(feature: str) -> None:
    if pd is None:
        raise ImportError(f"pandas is required for {feature}, but 'pandas' is not installed.")


@dataclass
class FormatOnlyDataset:
    base: str
    hisco_csv: Path | None = None
    pst_csv: Path | None = None
    metadata_path: Path | None = None


@dataclass
class StreamingRunResult:
    """Structured summary returned by ``stream_predict_csv``."""

    source_file: Path
    output_dir: Path
    input_profile: str
    output_mode: str
    slot_capacity: int
    max_num_codes: int
    total_source_rows: int
    unique_model_inputs: int
    cache_hits: int
    cache_misses: int
    cache_evictions: int
    truncated_rows: int
    rule_routed_rows: int
    duplicate_id_rows: int
    uri_failures: int
    incomplete_uri_mappings: int
    review_rows: int
    pst_csv_path: Path | None = None
    hisco_csv_path: Path | None = None
    output_json_path: Path | None = None
    metadata_path: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def derive_slot_capacity(
    model: Any | None = None,
    *,
    model_bin: str | Path | None = None,
    profile: str | InputProfile = LEGACY_PST2_V1_PROFILE,
) -> int:
    """Derive slot capacity from loaded model or artifact manifest before falling back to profile."""
    resolved: int | None = None
    if model is not None:
        cap = getattr(model, "slot_capacity", None)
        if cap is not None:
            resolved = int(cap)
        else:
            fmt = getattr(model, "formatter", None)
            if fmt is not None and getattr(fmt, "max_num_codes", None) is not None:
                resolved = int(fmt.max_num_codes)

    if resolved is None and model_bin is not None:
        manifest = load_artifact_manifest(model_bin, inspect_checkpoint=False)
        if manifest is not None:
            resolved = int(manifest.slot_capacity)

    if resolved is None:
        resolved = int(get_input_profile(profile).default_slot_capacity)

    if resolved < 1 or resolved > HARD_MAX_PREDICTED_CODES:
        raise ValueError(
            f"Derived slot_capacity={resolved} exceeds hard maximum {HARD_MAX_PREDICTED_CODES}."
        )
    return resolved


def validate_cli_max_num_codes(
    max_num_codes: int | None,
    slot_capacity: int,
) -> int:
    """Validate CLI ``--max-num-codes`` strictly within ``[1, slot_capacity]``."""
    return validate_max_num_codes(max_num_codes, slot_capacity)

def sanitize_filename_component(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._-")
    return s or "unknown_model"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got: {value}")
    return parsed


def detect_encoding(p: Path, sample_size: int = 1024 * 1024) -> str:
    """
    Minimal, dependency-free probe. Tries common encodings in order.
    Returns the first that cleanly decodes.
    """
    candidates = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    with p.open("rb") as f:
        data = f.read(sample_size)
    for enc in candidates:
        try:
            data.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin1"  # last-resort fallback

def normalize_series_nfc(s):
    return s.astype(str).map(lambda x: unicodedata.normalize("NFC", x))

# cleaning function (legacy removes , ; : . / \; pst2_v2 preserves punctuation)
def clean_string(
    text: str,
    *,
    profile: str | InputProfile = LEGACY_PST2_V1_PROFILE,
) -> str:
    prof = get_input_profile(profile)
    if prof.name == PST2_V2_PROFILE:
        return normalize_input_text(text, profile=prof)
    if text is None:
        return ""
    # Normalize to NFC first to avoid mixed accent forms
    s = unicodedata.normalize("NFC", str(text))
    # Remove , ; : . / and backslash \
    s = re.sub(r"[,\.;:/\\]", "", s)
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _build_source_policy_from_args(args) -> SourcePolicy | None:
    profile_name = getattr(args, "input_profile", LEGACY_PST2_V1_PROFILE)
    policy_choice = getattr(args, "source_policy", "auto")
    emit_singleton = bool(getattr(args, "emit_no_signal_singleton", False))

    if policy_choice == "none":
        if emit_singleton:
            raise ValueError("--emit-no-signal-singleton cannot be used with --source-policy none.")
        return None
    if policy_choice == "auto":
        if profile_name != PST2_V2_PROFILE and not emit_singleton:
            return None
        return make_free_text_policy(emit_singleton_on_no_signal=emit_singleton)
    if policy_choice == "free_text":
        return make_free_text_policy(emit_singleton_on_no_signal=emit_singleton)
    if policy_choice == "numeric_id":
        return make_numeric_id_policy(emit_singleton_on_no_signal=emit_singleton)
    raise ValueError(f"Unsupported --source-policy value: {policy_choice}")


def _normalize_fallback_language(value: str) -> str:
    lang = str(value).strip().lower()
    if not lang:
        raise ValueError("--unk-lang must be a non-empty string.")
    return lang


def _normalize_required_language(value: str, *, arg_name: str) -> str:
    lang = str(value).strip().lower()
    if not lang:
        raise ValueError(f"{arg_name} must be a non-empty string.")
    return lang


def _normalize_optional_language(value, fallback: str) -> str:
    if value is None:
        return fallback
    lang = str(value).strip().lower()
    if lang in {"", "nan", "none", "null", "<na>", "na"}:
        return fallback
    return lang


def _validate_language_mode_args(args) -> None:
    if args.format_only:
        return

    has_single_language = args.language is not None
    has_multilingual = args.language_column is not None

    if has_single_language == has_multilingual:
        raise ValueError(
            "Specify exactly one language mode: --language (single-language dataset) "
            "or --language-column (multilingual dataset with fallback)."
        )

    args.unk_lang = _normalize_fallback_language(args.unk_lang)

    if has_single_language:
        args.language = _normalize_required_language(args.language, arg_name="--language")
    else:
        args.language_column = str(args.language_column).strip()
        if not args.language_column:
            raise ValueError("--language-column must be a non-empty column name.")

# import the formatting module:
from format_preds import (
    OUTPUT_MODE_DICTIONARY,
    OUTPUT_MODE_RECORD,
    VALID_OUTPUT_MODES,
    RunMetadata,
    format_predictions,
    format_predictions_from_metadata,
    load_run_metadata,
    serialize_formatted_entries,
    stream_format_record_mode_to_json,
    validate_export_max_num_codes,
    write_formatted_entries_streaming,
    write_quarter_samples,
    write_json,
    write_run_metadata,
)

def _parse_csv_selection(selection: str, max_index: int) -> list[int]:
    selection = selection.strip().lower()
    if selection in {"all", "*"}:
        return list(range(1, max_index + 1))

    indexes: list[int] = []
    seen: set[int] = set()
    parts = re.split(r"[\s,]+", selection)
    for part in parts:
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if start > end:
                start, end = end, start
            expanded = range(start, end + 1)
        else:
            expanded = [int(part)]

        for idx in expanded:
            if idx < 1 or idx > max_index:
                raise ValueError(f"Selection {idx} is outside the available range 1-{max_index}.")
            if idx not in seen:
                indexes.append(idx)
                seen.add(idx)

    if not indexes:
        raise ValueError("No CSV files selected.")
    return indexes


def select_csv_files(directory: Path) -> list[Path]:
    directory = Path(directory)
    csv_files = sorted(directory.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {directory}")
        raise SystemExit(1)
    print("Available CSV files:")
    for idx, file in enumerate(csv_files, start=1):
        print(f"{idx}. {file.name}")
    while True:
        choice = input("Enter file number(s) to predict, separated by commas, e.g. 1,3-5 or all: ").strip()
        try:
            selected = _parse_csv_selection(choice, len(csv_files))
            return [csv_files[idx - 1] for idx in selected]
        except ValueError as exc:
            print(exc)


def input_csv_files(input_arg: str) -> list[Path]:
    csv_files = [Path(part.strip()) for part in input_arg.split(",") if part.strip()]
    if not csv_files:
        raise ValueError("--input did not contain any CSV paths.")
    for csv_file in csv_files:
        if not csv_file.exists():
            raise FileNotFoundError(f"Input CSV not found: {csv_file}")
    return csv_files


def _ensure_output_writable(path: Path | None, *, overwrite: bool) -> None:
    """Prevent silent overwrites of existing or legacy output files unless overwrite=True."""
    if path is not None and path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing output file {path}; "
            "pass overwrite=True / --overwrite or choose a distinct output path/directory."
        )


def _reject_overflow_model_slots(
    model_row: Mapping[str, Any],
    *,
    system: str,
    eff_max_codes: int,
) -> None:
    """Reject any predictor row containing non-empty predicted codes beyond ``eff_max_codes`` (<=5)."""
    slot_re = re.compile(r"^(?:pst|pst2)_(\d+)$") if system == "pst" else re.compile(r"^hisco_(\d+)$")
    for col_name, val in model_row.items():
        m = slot_re.match(str(col_name))
        if not m:
            continue
        idx = int(m.group(1))
        if idx > eff_max_codes or idx > HARD_MAX_PREDICTED_CODES:
            if not is_missing_raw_value(val):
                val_str = str(val).strip()
                if val_str and val_str.lower() not in {"nan", "none", "null"} and val_str not in {"0", "-1"}:
                    raise ValueError(
                        f"Predictor emitted non-empty slot '{col_name}'={val_str!r}, "
                        f"exceeding max_num_codes={eff_max_codes} (hard maximum {HARD_MAX_PREDICTED_CODES})."
                    )
    for list_col in ("codes", "uris"):
        raw_list = model_row.get(list_col)
        if isinstance(raw_list, (list, tuple)) and len(raw_list) > min(eff_max_codes, HARD_MAX_PREDICTED_CODES):
            raise ValueError(
                f"Predictor emitted {len(raw_list)} items in '{list_col}', "
                f"exceeding max_num_codes={eff_max_codes} (hard maximum {HARD_MAX_PREDICTED_CODES})."
            )


def prediction_output_dir(
    csv_file: Path,
    output_dir: str | None,
    *,
    profile: str | InputProfile = LEGACY_PST2_V1_PROFILE,
) -> Path:
    if output_dir:
        return Path(output_dir)
    prof = get_input_profile(profile)
    if prof.name == PST2_V2_PROFILE:
        return csv_file.parent.parent / "predicted_pst2_v2"
    return csv_file.parent.parent / "predicted"


def _csv_columns(csv_file: Path, encoding: str) -> list[str]:
    with csv_file.open("r", encoding=encoding, newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
    if not header:
        return []
    return [col.replace("\ufeff", "") for col in header]


def _format_available_columns(columns: list[str]) -> str:
    return "\n".join(f"{idx}. {column}" for idx, column in enumerate(columns, start=1))


def _prompt_for_prediction_column(csv_file: Path, columns: list[str]) -> str:
    print(f"{csv_file.name} does not contain '{DEFAULT_PREDICTION_COLUMN}'.")
    print("Available columns:")
    print(_format_available_columns(columns))

    while True:
        choice = input("Enter the column number or name to use for predicting: ").strip()
        if not choice:
            print("Please enter a column number or name.")
            continue

        if choice in columns:
            return choice

        try:
            idx = int(choice)
        except ValueError:
            idx = None

        if idx is not None and 1 <= idx <= len(columns):
            return columns[idx - 1]

        print(f"Column not found. Choose a number between 1 and {len(columns)}, or an exact column name.")


def _resolve_prediction_column(
    csv_file: Path,
    columns: list[str],
    requested_column: str | None = None,
) -> str:
    if requested_column:
        if requested_column not in columns:
            available = ", ".join(columns)
            raise ValueError(
                f"{csv_file} does not contain requested prediction column "
                f"'{requested_column}'. Available columns: {available}"
            )
        return requested_column

    if DEFAULT_PREDICTION_COLUMN in columns:
        return DEFAULT_PREDICTION_COLUMN

    return _prompt_for_prediction_column(csv_file, columns)


def _latest_prediction_csv(search_dir: Path, system: str) -> Path | None:
    pattern = f"*_predictions_{system}_*.csv"
    matches = list(search_dir.glob(pattern))
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0]


def _prediction_csv_parts(path: Path) -> tuple[str, str] | None:
    m = re.match(r"^(.+)_predictions_(hisco|pst)_.+$", path.stem)
    if not m:
        return None
    base, system = m.groups()
    return base, system


def _preferred_prediction_csv(current: Path | None, candidate: Path) -> Path:
    if current is None:
        return candidate
    try:
        return candidate if candidate.stat().st_mtime > current.stat().st_mtime else current
    except OSError:
        return current


def _discover_format_only_datasets(search_dir: Path, predict_system: str) -> list[FormatOnlyDataset]:
    wanted_systems = {"hisco", "pst"} if predict_system == "both" else {predict_system}
    datasets: dict[str, FormatOnlyDataset] = {}

    for csv_path in sorted(search_dir.glob("*_predictions_*_*.csv")):
        parts = _prediction_csv_parts(csv_path)
        if parts is None:
            continue
        base, system = parts
        if system not in wanted_systems:
            continue

        dataset = datasets.setdefault(base, FormatOnlyDataset(base=base))
        if system == "hisco":
            dataset.hisco_csv = _preferred_prediction_csv(dataset.hisco_csv, csv_path)
        else:
            dataset.pst_csv = _preferred_prediction_csv(dataset.pst_csv, csv_path)

    # Attach latest matching RunMetadata sidecar if present.
    for meta_path in sorted(search_dir.glob("*_run_metadata_*.json")):
        m = re.match(r"^(.+)_run_metadata_.+$", meta_path.stem)
        if not m:
            continue
        base = m.group(1)
        if base in datasets:
            datasets[base].metadata_path = _preferred_prediction_csv(datasets[base].metadata_path, meta_path)

    return sorted(datasets.values(), key=lambda item: item.base)


def _format_dataset_label(dataset: FormatOnlyDataset) -> str:
    systems = []
    if dataset.hisco_csv is not None:
        systems.append(f"HISCO: {dataset.hisco_csv.name}")
    if dataset.pst_csv is not None:
        systems.append(f"PST: {dataset.pst_csv.name}")
    if dataset.metadata_path is not None:
        systems.append(f"META: {dataset.metadata_path.name}")
    return f"{dataset.base} [{' | '.join(systems)}]"


def _select_format_only_datasets(datasets: list[FormatOnlyDataset]) -> list[FormatOnlyDataset]:
    if not datasets:
        raise ValueError("No prediction datasets available to format.")

    print("Available prediction datasets:")
    for idx, dataset in enumerate(datasets, start=1):
        print(f"{idx}. {_format_dataset_label(dataset)}")

    while True:
        choice = input("Enter dataset number(s) to format, separated by commas, e.g. 1,3-5 or all: ").strip()
        try:
            selected = _parse_csv_selection(choice, len(datasets))
            return [datasets[idx - 1] for idx in selected]
        except ValueError as exc:
            print(exc)


def _explicit_format_only_dataset(args) -> FormatOnlyDataset | None:
    meta_arg = getattr(args, "run_metadata", None)
    meta_path = Path(meta_arg) if meta_arg else None
    hisco_out = Path(args.hisco_csv) if args.hisco_csv and args.predict_system in {"both", "hisco"} else None
    pst_out = Path(args.pst_csv) if args.pst_csv and args.predict_system in {"both", "pst"} else None

    if meta_path is not None:
        meta = load_run_metadata(meta_path)
        meta_dir = meta_path.parent
        if hisco_out is None and meta.hisco_csv and args.predict_system in {"both", "hisco"}:
            p = Path(meta.hisco_csv)
            hisco_out = p if p.is_absolute() else (meta_dir / p).resolve()
        if pst_out is None and meta.pst_csv and args.predict_system in {"both", "pst"}:
            p = Path(meta.pst_csv)
            pst_out = p if p.is_absolute() else (meta_dir / p).resolve()
        base = Path(meta.source_file).stem if meta.source_file else re.sub(r"_run_metadata_.*$", "", meta_path.stem)
        return FormatOnlyDataset(
            base=base,
            hisco_csv=hisco_out,
            pst_csv=pst_out,
            metadata_path=meta_path,
        )

    if hisco_out is None and pst_out is None:
        return None

    source_out = pst_out or hisco_out
    base = re.sub(r"_predictions_(hisco|pst)_.*$", "", source_out.stem)
    return FormatOnlyDataset(base=base, hisco_csv=hisco_out, pst_csv=pst_out)

def _extract_prediction_metadata(path: Path, system: str) -> tuple[str | None, str | None]:
    m = re.match(rf".*_predictions_{re.escape(system)}_(.+)$", path.stem)
    if not m:
        return None, None

    rest = m.group(1)
    ts_match = re.match(
        r"^(\d{4}-\d{2}-\d{2}(?:_\d{6}| \d{2}:\d{2}:\d{2}))(?:_(.+))?$",
        rest,
    )
    if not ts_match:
        return None, None
    return ts_match.group(1), ts_match.group(2)


def _select_pst_model(args) -> tuple[str | None, Path | None]:
    if args.predict_system not in {"both", "pst"}:
        return None, None

    if args.model_bin:
        chosen_bin = Path(args.model_bin)
        if not chosen_bin.exists():
            raise FileNotFoundError(f"PST model not found: {chosen_bin}")
        return chosen_bin.parent.name, chosen_bin

    if not args.model_root:
        raise ValueError("Specify --model-bin or --model-root explicitly when predicting PST.")
    model_root = Path(args.model_root)
    if not model_root.exists():
        raise FileNotFoundError(f"Model root not found: {model_root}")

    candidates: list[tuple[str, Path, float]] = []
    for entry in model_root.iterdir():
        if entry.is_dir():
            bin_path = entry / "last.bin"
            if bin_path.exists():
                try:
                    mtime = bin_path.stat().st_mtime
                except Exception:
                    mtime = 0.0
                candidates.append((entry.name, bin_path, mtime))

    if not candidates:
        raise SystemExit(f"No models with last.bin found under {model_root}")

    print("Available PST models (with last.bin):")
    candidates.sort(key=lambda x: x[2], reverse=True)
    for i, (name, bin_path, mtime) in enumerate(candidates, start=1):
        saved_at = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
        print(f"{i}. {name}  [last.bin saved: {saved_at}] -> {bin_path}")

    while True:
        try:
            sel = input("Select PST model number (default 1): ").strip()
            idx = 1 if sel == "" else int(sel)
            if 1 <= idx <= len(candidates):
                break
            print(f"Please enter a number between 1 and {len(candidates)}.")
        except ValueError:
            print("Please enter a valid number.")

    chosen_name, chosen_bin, _chosen_mtime = candidates[idx - 1]
    return chosen_name, chosen_bin


def _flag_duplicate_ids_list(ids: Sequence[Any]) -> list[bool]:
    counts: dict[str, int] = {}
    norm_ids: list[str] = []
    for raw in ids:
        s = "" if raw is None else str(raw)
        norm_ids.append(s)
        if s != "":
            counts[s] = counts.get(s, 0) + 1
    return [bool(s != "" and counts.get(s, 0) > 1) for s in norm_ids]


def _scan_csv_ids_and_count(
    csv_file: Path,
    encoding: str,
    *,
    sqlite_path: Path | None = None,
) -> tuple[int, set[str], int]:
    """Stream CSV once to count rows and find all repeated non-empty string IDs."""
    total_rows = 0
    if sqlite_path is not None:
        import sqlite3

        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(sqlite_path))
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS id_counts (rid TEXT PRIMARY KEY, cnt INTEGER NOT NULL)")
            conn.execute("DELETE FROM id_counts")
            batch: list[tuple[str]] = []
            with csv_file.open("r", encoding=encoding, newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames:
                    reader.fieldnames = [fn.replace("\ufeff", "") for fn in reader.fieldnames]
                for row in reader:
                    total_rows += 1
                    rid = row.get("id")
                    if rid is not None and str(rid) != "":
                        batch.append((str(rid),))
                    if len(batch) >= 5000:
                        conn.executemany(
                            "INSERT INTO id_counts(rid, cnt) VALUES (?, 1) "
                            "ON CONFLICT(rid) DO UPDATE SET cnt = cnt + 1",
                            batch,
                        )
                        batch.clear()
            if batch:
                conn.executemany(
                    "INSERT INTO id_counts(rid, cnt) VALUES (?, 1) "
                    "ON CONFLICT(rid) DO UPDATE SET cnt = cnt + 1",
                    batch,
                )
            conn.commit()
            rows = conn.execute("SELECT rid, cnt FROM id_counts WHERE cnt > 1").fetchall()
            dup_ids = {str(r[0]) for r in rows}
            dup_row_count = sum(int(r[1]) for r in rows)
            return total_rows, dup_ids, dup_row_count
        finally:
            conn.close()

    id_counts: dict[str, int] = {}
    with csv_file.open("r", encoding=encoding, newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames:
            reader.fieldnames = [fn.replace("\ufeff", "") for fn in reader.fieldnames]
        for row in reader:
            total_rows += 1
            rid = row.get("id")
            if rid is not None and str(rid) != "":
                s = str(rid)
                id_counts[s] = id_counts.get(s, 0) + 1
    dup_ids = {rid for rid, cnt in id_counts.items() if cnt > 1}
    dup_row_count = sum(cnt for cnt in id_counts.values() if cnt > 1)
    return total_rows, dup_ids, dup_row_count


def _extract_predictor_rows(raw_output: Any) -> list[dict[str, Any]]:
    """Convert either a pandas DataFrame or a list of dicts into a list of row dicts."""
    if pd is not None and isinstance(raw_output, pd.DataFrame):
        return raw_output.to_dict(orient="records")
    if isinstance(raw_output, list):
        return [dict(item) for item in raw_output]
    raise TypeError(
        f"Predictor must return a pandas.DataFrame or list[dict], got {type(raw_output).__name__}."
    )


def _call_predictor(
    model: Callable,
    texts: list[str],
    langs: list[str],
    *,
    k_pred: int,
    debug: bool,
    max_num_codes: int,
) -> list[dict[str, Any]]:
    raw = model(
        texts,
        lang=langs,
        k_pred=k_pred,
        debug=debug,
        max_num_codes=max_num_codes,
    )
    rows = _extract_predictor_rows(raw)
    if len(rows) != len(texts):
        raise ValueError(
            f"Predictor returned {len(rows)} row(s) for {len(texts)} input(s)."
        )
    return rows


def _csv_cell_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        if value != value:  # NaN
            return ""
        return str(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def stream_predict_csv(
    csv_file: Path,
    *,
    output_dir: Path,
    pst_model: Callable | None = None,
    hisco_model: Callable | None = None,
    pst_model_slug: str | None = None,
    pst_model_bin: str | Path | None = None,
    lookup_path: str | Path | None = None,
    expected_lookup_sha256: str | None = None,
    profile: str | InputProfile = PST2_V2_PROFILE,
    output_mode: str = OUTPUT_MODE_RECORD,
    prediction_column: str | None = None,
    language: str | None = None,
    language_column: str | None = None,
    unk_lang: str = "unk",
    source_policy: SourcePolicy | None = None,
    max_num_codes: int | None = None,
    slot_capacity: int | None = None,
    chunksize: int = 10_000,
    k_pred: int = HARD_MAX_PREDICTED_CODES,
    debug: bool = False,
    out_enc: str = "utf-8-sig",
    ts: str | None = None,
    cache_max_entries: int = DEFAULT_CACHE_MAX_ENTRIES,
    cache_sqlite_path: str | Path | None = None,
    weights_id: str | None = None,
    decoding_options: Mapping[str, Any] | None = None,
    calibration_version: str | None = None,
    allowed_data_root: str | Path | None = None,
    overwrite: bool = False,
) -> StreamingRunResult:
    """Stream input CSV in bounded chunks with bounded LRU / SQLite dedup cache (Packages B1/B2/F4).

    Pure-Python implementation (no ``pandas`` required) that:
    - Derives slot capacity from artifact/model and validates ``max_num_codes`` in ``[1, capacity]``.
    - Preserves string IDs (including leading zeros), literal ``"NA"``, ``row_ordinal``,
      ``source_file``, and cross-chunk ``is_duplicate_id`` flags without dropping rows.
    - Screens raw titles BEFORE normalization/deduplication (PST2 only; HISCO strictly isolated).
    - Deduplicates across chunks using ``BoundedInferenceCache`` keyed by
      ``(weights_id, input_profile, source_policy_cache_key, lookup_sha256, decoding_options, lang, model_text)``.
    - Streams CSV chunks directly to disk and writes a ``RunMetadata`` sidecar for ``--format-only`` pairing.
    - Streams 1:1 record-mode JSON directly via ``stream_format_record_mode_to_json`` (or writes
      full row-accounting dictionary-mode JSON).
    """
    csv_file = Path(csv_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_mode not in VALID_OUTPUT_MODES:
        raise ValueError(
            f"Unsupported output_mode {output_mode!r}. Expected one of {VALID_OUTPUT_MODES}."
        )
    if chunksize < 1:
        raise ValueError(f"chunksize must be >= 1, got {chunksize}.")
    if pst_model is None and hisco_model is None:
        raise ValueError("At least one of pst_model or hisco_model must be provided.")

    prof = get_input_profile(profile)
    eff_slot_cap = (
        int(slot_capacity)
        if slot_capacity is not None
        else derive_slot_capacity(pst_model, model_bin=pst_model_bin, profile=prof)
    )
    if (
        isinstance(slot_capacity, bool)
        or eff_slot_cap < 1
        or eff_slot_cap > HARD_MAX_PREDICTED_CODES
    ):
        raise ValueError(
            f"slot_capacity must be within [1, {HARD_MAX_PREDICTED_CODES}], got {eff_slot_cap!r}."
        )
    eff_max_codes = validate_cli_max_num_codes(max_num_codes, eff_slot_cap)
    if (
        isinstance(k_pred, bool)
        or not isinstance(k_pred, int)
        or k_pred < 1
        or k_pred > HARD_MAX_PREDICTED_CODES
    ):
        raise ValueError(
            f"k_pred must be an integer within [1, {HARD_MAX_PREDICTED_CODES}], got {k_pred!r}."
        )

    if language is None and language_column is None:
        raise ValueError("Specify either language or language_column.")
    if language is not None and language_column is not None:
        raise ValueError("Specify only one of language or language_column.")

    source_enc = detect_encoding(csv_file)
    columns = _csv_columns(csv_file, source_enc)
    source_column = _resolve_prediction_column(csv_file, columns, prediction_column)

    required_cols = {"id", source_column}
    if language_column is not None:
        required_cols.add(language_column)
    missing_cols = required_cols - set(columns)
    if missing_cols:
        raise ValueError(f"{csv_file} is missing required column(s): {', '.join(sorted(missing_cols))}")

    pst2_lookup: PST2Lookup | None = None
    lookup_path_obj = Path(lookup_path) if lookup_path is not None else None
    if pst_model is not None and lookup_path_obj is not None:
        if not lookup_path_obj.exists():
            raise FileNotFoundError(f"Lookup not found: {lookup_path_obj}")
        pst2_lookup = PST2Lookup.from_json_file(
            lookup_path_obj,
            profile=prof,
            expected_sha256=expected_lookup_sha256,
            allowed_data_root=allowed_data_root,
        )
    lookup_sha = pst2_lookup.sha256 if pst2_lookup is not None else (
        compute_file_sha256(lookup_path_obj) if lookup_path_obj is not None and lookup_path_obj.exists() else None
    )

    active_policy = source_policy
    if active_policy is None:
        active_policy = DEFAULT_FREE_TEXT_POLICY
    policy_cache_key = active_policy.cache_key(scheme_digest=lookup_sha)

    resolved_weights_id = (
        weights_id
        or getattr(pst_model, "weights_id", None)
        or (compute_file_sha256(pst_model_bin) if pst_model_bin and Path(pst_model_bin).is_file() else None)
        or pst_model_slug
        or "default_pst_weights"
    )
    resolved_decoding_opts: dict[str, Any] = {
        "slot_capacity": eff_slot_cap,
        "max_num_codes": eff_max_codes,
        "decoder_version": DECODER_VERSION,
        **(dict(decoding_options) if decoding_options else {}),
    }

    run_ts = ts or datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    file_base = csv_file.stem
    model_slug = sanitize_filename_component(
        pst_model_slug or ("both" if (pst_model and hisco_model) else ("pst" if pst_model else "hisco"))
    )

    # Lightweight cross-chunk ID scan (SQLite-backed if sqlite cache requested).
    temp_sqlite_dir: tempfile.TemporaryDirectory | None = None
    id_scan_sqlite: Path | None = None
    eff_cache_sqlite: Path | None = None
    if cache_sqlite_path is not None:
        if str(cache_sqlite_path).strip().lower() == "auto":
            temp_sqlite_dir = tempfile.TemporaryDirectory(prefix="occpast_stream_cache_")
            eff_cache_sqlite = Path(temp_sqlite_dir.name) / "inference_cache.sqlite"
            id_scan_sqlite = Path(temp_sqlite_dir.name) / "id_scan.sqlite"
        else:
            eff_cache_sqlite = Path(cache_sqlite_path)
            id_scan_sqlite = eff_cache_sqlite.with_suffix(".ids.sqlite")

    source_sha256 = compute_file_sha256(csv_file)
    total_source_rows, duplicate_id_set, duplicate_id_rows = _scan_csv_ids_and_count(
        csv_file,
        source_enc,
        sqlite_path=id_scan_sqlite,
    )
    if total_source_rows == 0:
        if temp_sqlite_dir is not None:
            temp_sqlite_dir.cleanup()
        raise ValueError(f"No rows found in {csv_file}")

    pst_csv_path = (
        output_dir / f"{file_base}_predictions_pst_{run_ts}_{model_slug}.csv"
        if pst_model is not None
        else None
    )
    hisco_csv_path = (
        output_dir / f"{file_base}_predictions_hisco_{run_ts}.csv"
        if hisco_model is not None
        else None
    )
    metadata_path = output_dir / f"{file_base}_run_metadata_{run_ts}_{model_slug}.json"
    planned_json_path = (
        output_dir / f"{file_base}_processedPredictions_{run_ts}_{model_slug}.json"
        if (pst_csv_path is not None and lookup_path_obj is not None)
        or (pst_csv_path is None and hisco_csv_path is not None)
        else None
    )
    for planned_out in (pst_csv_path, hisco_csv_path, metadata_path, planned_json_path):
        _ensure_output_writable(planned_out, overwrite=overwrite)

    # Fixed schema columns for streaming PST2 CSV (includes all slots 1..eff_max_codes).
    pst_fieldnames: list[str] = [
        "row_ordinal",
        "id",
        "is_duplicate_id",
        "source_file",
        "occ1",
        "occ1_raw",
        "occ1_clean",
        "lang",
    ]
    for slot_i in range(1, eff_max_codes + 1):
        pst_fieldnames.extend([f"pst_{slot_i}", f"desc_{slot_i}"])
    pst_fieldnames.extend(
        [
            "conf",
            "input_status",
            "reason",
            "decision_method",
            "policy_version",
            "scheme_digest",
            "learned_score",
            "codes",
            "uris",
            "is_overlength",
            "truncated_token_count",
            "hit_slot_cap",
            "log_prob_sum",
            "mean_log_prob",
            "stop_log_prob",
            "min_margin",
            "predicted_count",
            "discarded_prob_mass",
            "flat_head_agreement",
            "calibrated_prob",
            "confidence_is_calibrated",
            "calibration_scope",
            "review_status",
            "review_reasons",
            "raw_score_summary",
            "decoder_version",
        ]
    )

    hisco_fieldnames: list[str] = [
        "row_ordinal",
        "id",
        "is_duplicate_id",
        "source_file",
        "occ1",
        "occ1_raw",
        "occ1_clean",
        "lang",
    ]
    for slot_i in range(1, HARD_MAX_PREDICTED_CODES + 1):
        hisco_fieldnames.extend([f"hisco_{slot_i}", f"desc_{slot_i}"])
    hisco_fieldnames.append("conf")

    truncated_rows = 0
    rule_routed_rows = 0
    review_rows = 0
    unique_model_inputs_seen: set[str] = set()

    pst_cache = BoundedInferenceCache(
        max_entries=cache_max_entries,
        sqlite_path=eff_cache_sqlite,
    )
    hisco_cache = BoundedInferenceCache(
        max_entries=cache_max_entries,
        sqlite_path=(
            eff_cache_sqlite.with_suffix(".hisco.sqlite")
            if eff_cache_sqlite is not None
            else None
        ),
    )

    pst_handle = pst_csv_path.open("w", encoding=out_enc, newline="") if pst_csv_path is not None else None
    hisco_handle = hisco_csv_path.open("w", encoding=out_enc, newline="") if hisco_csv_path is not None else None
    try:
        pst_writer = csv.DictWriter(pst_handle, fieldnames=pst_fieldnames, extrasaction="ignore") if pst_handle else None
        hisco_writer = csv.DictWriter(hisco_handle, fieldnames=hisco_fieldnames, extrasaction="ignore") if hisco_handle else None
        if pst_writer is not None:
            pst_writer.writeheader()
        if hisco_writer is not None:
            hisco_writer.writeheader()

        with csv_file.open("r", encoding=source_enc, newline="") as in_handle:
            reader = csv.DictReader(in_handle)
            if reader.fieldnames:
                reader.fieldnames = [fn.replace("\ufeff", "") for fn in reader.fieldnames]

            global_ordinal = 0
            while True:
                chunk_rows: list[dict[str, str]] = []
                for _ in range(chunksize):
                    row = next(reader, None)
                    if row is None:
                        break
                    chunk_rows.append(row)
                if not chunk_rows:
                    break

                chunk_ordinals = list(range(global_ordinal, global_ordinal + len(chunk_rows)))
                global_ordinal += len(chunk_rows)

                chunk_ids = [str(r.get("id", "")) for r in chunk_rows]
                chunk_dup_flags = [rid in duplicate_id_set for rid in chunk_ids]
                chunk_raw = [r.get(source_column, "") for r in chunk_rows]
                if language_column is None:
                    norm_single = normalize_language_tag(language, fallback=unk_lang)
                    chunk_langs = [norm_single] * len(chunk_rows)
                else:
                    chunk_langs = [
                        normalize_language_tag(r.get(language_column), fallback=unk_lang)
                        for r in chunk_rows
                    ]

                # --- PST2 streaming branch ---
                if pst_model is not None and pst_writer is not None:
                    if active_policy is not None:
                        decisions = screen_batch(chunk_raw, policy=active_policy, lookup=pst2_lookup)
                    else:
                        decisions = screen_batch(
                            chunk_raw,
                            policy=DEFAULT_FREE_TEXT_POLICY,
                            lookup=pst2_lookup,
                        )
                    prepared = [
                        build_model_input(
                            d.resolved_text if d.resolved_text is not None else raw_v,
                            lng_v,
                            profile=prof,
                        )
                        for raw_v, lng_v, d in zip(chunk_raw, chunk_langs, decisions)
                    ]

                    # Resolve cache hits and collect only uncached unique usable inputs in this chunk.
                    chunk_cache_keys: dict[int, str] = {}
                    cached_payloads: dict[int, dict[str, Any]] = {}
                    miss_key_to_uidx: dict[str, int] = {}
                    miss_unique_keys: list[str] = []
                    miss_unique_texts: list[str] = []
                    miss_unique_langs: list[str] = []
                    miss_row_to_uidx: dict[int, int] = {}

                    for local_i, (dec, prep) in enumerate(zip(decisions, prepared)):
                        if prep.is_overlength:
                            truncated_rows += 1
                        if dec.skip_encoder:
                            rule_routed_rows += 1
                            continue
                        ck = build_inference_cache_key(
                            weights_id=resolved_weights_id,
                            input_profile=prof,
                            source_policy_cache_key=policy_cache_key,
                            lookup_sha256=lookup_sha,
                            decoding_options=resolved_decoding_opts,
                            lang=prep.normalized_lang,
                            model_text=prep.normalized_text,
                            calibration_version=calibration_version,
                        )
                        chunk_cache_keys[local_i] = ck
                        unique_model_inputs_seen.add(ck)
                        if ck in miss_key_to_uidx:
                            # Already scheduled in this chunk's uncached batch -> in-chunk dedup hit.
                            pst_cache.hits += 1
                            miss_row_to_uidx[local_i] = miss_key_to_uidx[ck]
                        else:
                            hit = pst_cache.get(ck)
                            if hit is not None:
                                cached_payloads[local_i] = hit
                            else:
                                miss_key_to_uidx[ck] = len(miss_unique_keys)
                                miss_unique_keys.append(ck)
                                miss_unique_texts.append(prep.normalized_text)
                                miss_unique_langs.append(prep.normalized_lang)
                                miss_row_to_uidx[local_i] = miss_key_to_uidx[ck]

                    if miss_unique_texts:
                        pred_dicts = _call_predictor(
                            pst_model,
                            miss_unique_texts,
                            miss_unique_langs,
                            k_pred=k_pred,
                            debug=debug,
                            max_num_codes=eff_max_codes,
                        )
                        for uidx, pred_d in enumerate(pred_dicts):
                            ck = miss_unique_keys[uidx]
                            pst_cache.put(ck, pred_d)
                        for local_i, uidx in miss_row_to_uidx.items():
                            cached_payloads[local_i] = pred_dicts[uidx]

                    for local_i, (dec, prep) in enumerate(zip(decisions, prepared)):
                        if local_i in cached_payloads:
                            model_row = dict(cached_payloads[local_i])
                            _reject_overflow_model_slots(
                                model_row,
                                system="pst",
                                eff_max_codes=eff_max_codes,
                            )
                            pred_codes: list[str] = []
                            pred_uris: list[str] = []
                            unmapped_here: list[str] = []
                            for slot_i in range(1, eff_max_codes + 1):
                                cval = model_row.get(f"pst_{slot_i}")
                                if not is_missing_raw_value(cval):
                                    cstr = str(cval).strip()
                                    if cstr and cstr.lower() != "nan" and cstr != "0":
                                        if pst2_lookup is not None:
                                            rec = pst2_lookup.resolve_machine_code(cstr)
                                            if rec is not None:
                                                pred_codes.append(rec.exact_code)
                                                pred_uris.append(rec.curie)
                                            else:
                                                pred_codes.append(cstr)
                                                unmapped_here.append(cstr)
                                        else:
                                            pred_codes.append(cstr)
                            method = (
                                "source_dictionary+model"
                                if dec.decision_method == "source_dictionary"
                                else "model"
                            )
                            rev_status = model_row.get("review_status")
                            rev_reasons = model_row.get("review_reasons")
                            if isinstance(rev_reasons, str) and rev_reasons.startswith("["):
                                try:
                                    rev_reasons_list = list(json.loads(rev_reasons))
                                except json.JSONDecodeError:
                                    rev_reasons_list = []
                            elif isinstance(rev_reasons, list):
                                rev_reasons_list = list(rev_reasons)
                            else:
                                rev_reasons_list = []
                            if prep.is_overlength and "truncated_input" not in rev_reasons_list:
                                rev_reasons_list.append("truncated_input")
                            if unmapped_here and "incomplete_uri_mapping" not in rev_reasons_list:
                                rev_reasons_list.append("incomplete_uri_mapping")
                            if unmapped_here:
                                rev_status = "incomplete_uri_mapping"
                            elif rev_reasons_list and rev_status in {None, "", "accepted"}:
                                rev_status = "review"
                            elif not rev_status:
                                rev_status = "accepted"
                            if rev_status not in {"accepted", "missing", "no_signal"}:
                                review_rows += 1

                            out_row = {
                                **model_row,
                                "row_ordinal": chunk_ordinals[local_i],
                                "id": chunk_ids[local_i],
                                "is_duplicate_id": chunk_dup_flags[local_i],
                                "source_file": csv_file.name,
                                "occ1": chunk_raw[local_i],
                                "occ1_raw": chunk_raw[local_i],
                                "occ1_clean": prep.normalized_text,
                                "lang": prep.normalized_lang,
                                "input_status": dec.input_status,
                                "reason": dec.reason,
                                "decision_method": method,
                                "policy_version": dec.policy_version,
                                "scheme_digest": dec.scheme_digest or lookup_sha,
                                "learned_score": model_row.get("learned_score"),
                                "codes": json.dumps(pred_codes, ensure_ascii=False),
                                "uris": json.dumps(pred_uris, ensure_ascii=False),
                                "is_overlength": prep.is_overlength,
                                "truncated_token_count": prep.truncated_token_count,
                                "review_status": rev_status,
                                "review_reasons": json.dumps(rev_reasons_list, ensure_ascii=False),
                                "decoder_version": model_row.get("decoder_version") or DECODER_VERSION,
                            }
                        else:
                            if dec.input_status in {"needs_context", "needs_review"}:
                                review_rows += 1
                            out_row = {
                                "row_ordinal": chunk_ordinals[local_i],
                                "id": chunk_ids[local_i],
                                "is_duplicate_id": chunk_dup_flags[local_i],
                                "source_file": csv_file.name,
                                "occ1": chunk_raw[local_i],
                                "occ1_raw": chunk_raw[local_i],
                                "occ1_clean": prep.normalized_text,
                                "lang": prep.normalized_lang,
                                "conf": None,
                                "input_status": dec.input_status,
                                "reason": dec.reason,
                                "decision_method": dec.decision_method,
                                "policy_version": dec.policy_version,
                                "scheme_digest": dec.scheme_digest or lookup_sha,
                                "learned_score": None,
                                "codes": json.dumps(list(dec.codes), ensure_ascii=False),
                                "uris": json.dumps(list(dec.uris), ensure_ascii=False),
                                "is_overlength": prep.is_overlength,
                                "truncated_token_count": prep.truncated_token_count,
                                "calibrated_prob": None,
                                "confidence_is_calibrated": False,
                                "review_status": (
                                    "review"
                                    if dec.input_status == "needs_review"
                                    else dec.input_status
                                ),
                                "review_reasons": json.dumps([dec.reason], ensure_ascii=False),
                                "decoder_version": DECODER_VERSION,
                            }
                            for slot_i, cval in enumerate(dec.codes[:eff_max_codes], start=1):
                                out_row[f"pst_{slot_i}"] = cval
                                out_row[f"desc_{slot_i}"] = "Rule routed"

                        pst_writer.writerow({k: _csv_cell_str(out_row.get(k)) for k in pst_fieldnames})

                # --- HISCO streaming branch (strictly isolated from PST2 lookup & fallback) ---
                if hisco_model is not None and hisco_writer is not None:
                    hisco_clean = [
                        normalize_input_text(rv, profile=LEGACY_HISCO_PROFILE, stage="cli")
                        for rv in chunk_raw
                    ]
                    h_cached: dict[int, dict[str, Any]] = {}
                    h_miss_map: dict[str, int] = {}
                    h_miss_keys: list[str] = []
                    h_miss_texts: list[str] = []
                    h_miss_langs: list[str] = []
                    h_miss_rows: dict[int, int] = {}

                    for local_i, (htxt, hlng) in enumerate(zip(hisco_clean, chunk_langs)):
                        if not htxt.strip():
                            continue
                        hck = build_inference_cache_key(
                            weights_id=getattr(hisco_model, "weights_id", None) or "hisco_default",
                            input_profile=LEGACY_HISCO_PROFILE,
                            source_policy_cache_key="hisco_passthrough",
                            lookup_sha256="none",
                            decoding_options={"max_num_codes": eff_max_codes},
                            lang=hlng,
                            model_text=htxt,
                        )
                        if hck in h_miss_map:
                            hisco_cache.hits += 1
                            h_miss_rows[local_i] = h_miss_map[hck]
                        else:
                            hit = hisco_cache.get(hck)
                            if hit is not None:
                                h_cached[local_i] = hit
                            else:
                                h_miss_map[hck] = len(h_miss_keys)
                                h_miss_keys.append(hck)
                                h_miss_texts.append(htxt)
                                h_miss_langs.append(hlng)
                                h_miss_rows[local_i] = h_miss_map[hck]

                    if h_miss_texts:
                        h_preds = _call_predictor(
                            hisco_model,
                            h_miss_texts,
                            h_miss_langs,
                            k_pred=k_pred,
                            debug=debug,
                            max_num_codes=eff_max_codes,
                        )
                        for uidx, hd in enumerate(h_preds):
                            hisco_cache.put(h_miss_keys[uidx], hd)
                        for local_i, uidx in h_miss_rows.items():
                            h_cached[local_i] = h_preds[uidx]

                    for local_i in range(len(chunk_rows)):
                        base_h = dict(h_cached.get(local_i, {}))
                        _reject_overflow_model_slots(
                            base_h,
                            system="hisco",
                            eff_max_codes=eff_max_codes,
                        )
                        base_h.update(
                            {
                                "row_ordinal": chunk_ordinals[local_i],
                                "id": chunk_ids[local_i],
                                "is_duplicate_id": chunk_dup_flags[local_i],
                                "source_file": csv_file.name,
                                "occ1": chunk_raw[local_i],
                                "occ1_raw": chunk_raw[local_i],
                                "occ1_clean": hisco_clean[local_i],
                                "lang": chunk_langs[local_i],
                            }
                        )
                        hisco_writer.writerow({k: _csv_cell_str(base_h.get(k)) for k in hisco_fieldnames})
    finally:
        if pst_handle is not None:
            pst_handle.close()
        if hisco_handle is not None:
            hisco_handle.close()
        cache_stats = pst_cache.stats()
        pst_cache.close()
        hisco_cache.close()
        if id_scan_sqlite is not None and id_scan_sqlite.exists():
            try:
                id_scan_sqlite.unlink()
            except OSError:
                pass
        if temp_sqlite_dir is not None:
            temp_sqlite_dir.cleanup()

    # Emit RunMetadata sidecar for safe --format-only pairing.
    run_meta = RunMetadata(
        run_id=f"{file_base}_{run_ts}_{uuid.uuid4().hex[:8]}",
        timestamp=run_ts,
        source_file=csv_file.name,
        source_sha256=source_sha256,
        input_row_count=total_source_rows,
        input_profile=prof.name,
        output_mode=output_mode,
        hisco_csv=hisco_csv_path.name if hisco_csv_path is not None else None,
        pst_csv=pst_csv_path.name if pst_csv_path is not None else None,
        lookup_path=str(lookup_path_obj) if lookup_path_obj is not None else None,
        lookup_sha256=lookup_sha,
        weights_id=resolved_weights_id,
        slot_capacity=eff_slot_cap,
        max_num_codes=eff_max_codes,
        source_policy_cache_key=policy_cache_key,
        decoder_version=DECODER_VERSION,
        calibration_version=calibration_version,
        extra={
            "streaming": True,
            "chunksize": chunksize,
            "cache_max_entries": cache_max_entries,
            "cache_backend": "sqlite" if cache_sqlite_path is not None else "lru_memory",
        },
    )
    write_run_metadata(metadata_path, run_meta, overwrite=overwrite)

    # Format JSON output (streaming record mode or full-accounting dictionary mode).
    output_json_path: Path | None = None
    uri_failures = 0
    incomplete_uri_mappings = 0
    if planned_json_path is not None:
        output_json_path = planned_json_path
        if output_mode == OUTPUT_MODE_RECORD:
            fmt_stats = stream_format_record_mode_to_json(
                output_json_path,
                hisco_csv_path=hisco_csv_path,
                pst2_csv_path=pst_csv_path,
                pst2_lookup_json_path=lookup_path_obj,
                csv_encoding=out_enc,
                profile=prof,
                expected_lookup_sha256=lookup_sha,
                max_num_codes=eff_max_codes,
                metadata_path=metadata_path,
                allowed_data_root=allowed_data_root,
                overwrite=overwrite,
            )
        else:
            entries, fmt_stats = format_predictions(
                hisco_csv_path=hisco_csv_path,
                pst2_csv_path=pst_csv_path,
                pst2_lookup_json_path=lookup_path_obj,
                csv_encoding=out_enc,
                profile=prof,
                expected_lookup_sha256=lookup_sha,
                output_mode=OUTPUT_MODE_DICTIONARY,
                max_num_codes=eff_max_codes,
                metadata_path=metadata_path,
                allowed_data_root=allowed_data_root,
            )
            write_formatted_entries_streaming(output_json_path, entries, overwrite=overwrite)
        uri_failures = fmt_stats.failures
        incomplete_uri_mappings = fmt_stats.incomplete_uri_mappings

    return StreamingRunResult(
        source_file=csv_file,
        output_dir=output_dir,
        input_profile=prof.name,
        output_mode=output_mode,
        slot_capacity=eff_slot_cap,
        max_num_codes=eff_max_codes,
        total_source_rows=total_source_rows,
        unique_model_inputs=len(unique_model_inputs_seen),
        cache_hits=cache_stats["hits"],
        cache_misses=cache_stats["misses"],
        cache_evictions=cache_stats["evictions"],
        truncated_rows=truncated_rows,
        rule_routed_rows=rule_routed_rows,
        duplicate_id_rows=duplicate_id_rows,
        uri_failures=uri_failures,
        incomplete_uri_mappings=incomplete_uri_mappings,
        review_rows=review_rows,
        pst_csv_path=pst_csv_path,
        hisco_csv_path=hisco_csv_path,
        output_json_path=output_json_path,
        metadata_path=metadata_path,
    )


def _preprocess_dataset(
    csv_file: Path,
    predicted_dir: Path,
    file_base: str,
    ts: str,
    out_enc: str,
    chunksize: int,
    prediction_column: str | None = None,
    language: str | None = None,
    language_column: str | None = None,
    unk_lang: str = "unk",
    *,
    profile: str | InputProfile = LEGACY_PST2_V1_PROFILE,
    source_policy: SourcePolicy | None = None,
    pst2_lookup: PST2Lookup | None = None,
    overwrite: bool = False,
):
    _require_pandas("_preprocess_dataset")
    print(f"Preprocessing data from {csv_file.name}…")
    prof = get_input_profile(profile)

    source_enc = detect_encoding(csv_file)
    print(f"Detected input encoding: {source_enc}")
    source_column = _resolve_prediction_column(
        csv_file,
        _csv_columns(csv_file, source_enc),
        prediction_column,
    )
    if source_column != DEFAULT_PREDICTION_COLUMN:
        print(f"Using '{source_column}' for prediction input.")

    if prof.name == PST2_V2_PROFILE:
        # PST2 v2 lossless preprocessing:
        # - Keep literal "NA" and leading-zero IDs (no pandas NA coercion).
        # - Never drop empty, punctuation-only, digits-only, or duplicate rows.
        # - Flag duplicate IDs explicitly (`is_duplicate_id`) and retain `source_file`.
        # - Screen RAW titles BEFORE normalization/prefixing/deduplication.
        # - Keep HISCO cleaning derived independently from raw text.
        reader = pd.read_csv(
            csv_file,
            chunksize=chunksize,
            encoding=source_enc,
            **read_csv_kwargs_no_na_coercion(),
        )
        chunks = []
        for chunk in tqdm(reader, desc="Reading chunks (pst2_v2)", unit="chunk"):
            required_cols = {"id", source_column}
            if language_column is not None:
                required_cols.add(language_column)
            missing_cols = required_cols - set(chunk.columns)
            if missing_cols:
                missing = ", ".join(sorted(missing_cols))
                raise ValueError(f"{csv_file} is missing required column(s): {missing}")
            chunk = chunk.copy()
            if source_column != DEFAULT_PREDICTION_COLUMN:
                chunk[DEFAULT_PREDICTION_COLUMN] = chunk[source_column]
            chunks.append(chunk)

        if not chunks:
            raise ValueError(f"No rows found in {csv_file}")

        df = pd.concat(chunks, ignore_index=True)
        df.insert(0, "row_ordinal", list(range(len(df))))
        df["is_duplicate_id"] = _flag_duplicate_ids_list(df["id"].tolist())
        df["source_file"] = csv_file.name

        if language_column is None:
            if language is None:
                raise ValueError("Single-language mode requires --language.")
            df["lang"] = normalize_language_tag(language, fallback=unk_lang)
        else:
            normalized_lang = df[language_column].map(
                lambda x: normalize_language_tag(x, fallback=unk_lang)
            )
            fallback_count = int((normalized_lang == unk_lang).sum())
            if fallback_count:
                print(
                    f"Applied '{unk_lang}' fallback for {fallback_count} row(s) with missing/invalid language."
                )
            df["lang"] = normalized_lang

        raw_values = df[DEFAULT_PREDICTION_COLUMN].tolist()
        df["occ1_raw"] = raw_values

        active_policy = source_policy if source_policy is not None else DEFAULT_FREE_TEXT_POLICY
        decisions = screen_batch(raw_values, policy=active_policy, lookup=pst2_lookup)

        prepared_rows = [
            build_model_input(
                d.resolved_text if d.resolved_text is not None else raw_val,
                lang_val,
                profile=prof,
            )
            for raw_val, lang_val, d in zip(raw_values, df["lang"].tolist(), decisions)
        ]

        df["occ1_clean"] = [p.normalized_text for p in prepared_rows]
        df["occ1_hisco_clean"] = [
            normalize_input_text(raw_val, profile=LEGACY_HISCO_PROFILE, stage="cli")
            for raw_val in raw_values
        ]
        df["input_status"] = [d.input_status for d in decisions]
        df["reason"] = [d.reason for d in decisions]
        df["decision_method"] = [d.decision_method for d in decisions]
        df["policy_version"] = [d.policy_version for d in decisions]
        df["scheme_digest"] = [d.scheme_digest for d in decisions]
        df["learned_score"] = [d.learned_score for d in decisions]
        df["rule_codes"] = [json.dumps(list(d.codes), ensure_ascii=False) for d in decisions]
        df["rule_uris"] = [json.dumps(list(d.uris), ensure_ascii=False) for d in decisions]
        df["skip_encoder"] = [d.skip_encoder for d in decisions]
        df["is_overlength"] = [p.is_overlength for p in prepared_rows]
        df["truncated_token_count"] = [p.truncated_token_count for p in prepared_rows]

        cleaned_csv_out = predicted_dir / f"{file_base}_cleaned_{ts}.csv"
        _ensure_output_writable(cleaned_csv_out, overwrite=overwrite)
        df.to_csv(cleaned_csv_out, index=False, encoding=out_enc)
        print(f"→ Saved lossless pst2_v2 preprocessed CSV: {cleaned_csv_out.name}")
        return df

    reader = pd.read_csv(csv_file, chunksize=chunksize, encoding=source_enc)
    clean_chunks = []

    for chunk in tqdm(reader, desc="Preprocessing chunks", unit="chunk"):
        required_cols = {"id", source_column}
        if language_column is not None:
            required_cols.add(language_column)
        missing_cols = required_cols - set(chunk.columns)
        if missing_cols:
            missing = ", ".join(sorted(missing_cols))
            raise ValueError(f"{csv_file} is missing required column(s): {missing}")

        mask = (
            chunk[source_column].notna()
            & chunk[source_column].astype(str).str.strip().astype(bool)
        )
        chunk = chunk.loc[mask].copy()
        if not chunk.empty:
            if source_column != DEFAULT_PREDICTION_COLUMN:
                chunk[DEFAULT_PREDICTION_COLUMN] = chunk[source_column]
            clean_chunks.append(chunk)

    if not clean_chunks:
        raise ValueError(f"No non-empty {source_column} values found in {csv_file}")

    df = pd.concat(clean_chunks, ignore_index=True)
    df = df.drop_duplicates(subset=["id"])

    if language_column is None:
        if language is None:
            raise ValueError("Single-language mode requires --language.")
        df["lang"] = language
    else:
        normalized_lang = df[language_column].map(lambda x: _normalize_optional_language(x, unk_lang))
        fallback_count = int((normalized_lang == unk_lang).sum())
        if fallback_count:
            print(
                f"Applied '{unk_lang}' fallback for {fallback_count} row(s) with missing/invalid language."
            )
        df["lang"] = normalized_lang

    # Normalize accents first
    df[DEFAULT_PREDICTION_COLUMN] = normalize_series_nfc(df[DEFAULT_PREDICTION_COLUMN])

    # Clean strings
    df["occ1_clean"] = df[DEFAULT_PREDICTION_COLUMN].progress_map(clean_string)
    df = df[df["occ1_clean"].astype(str).str.strip().astype(bool)]

    # Deduplicate by cleaned (string, language) pair BEFORE saving and predicting
    before = len(df)
    df = df.drop_duplicates(subset=["occ1_clean", "lang"], keep="first")
    after = len(df)
    print(f"Removed {before - after} duplicate row(s) based on ('occ1_clean', 'lang').")

    cleaned_csv_out = predicted_dir / f"{file_base}_cleaned_{ts}.csv"
    _ensure_output_writable(cleaned_csv_out, overwrite=overwrite)
    df.to_csv(cleaned_csv_out, index=False, encoding=out_enc)
    print(f"→ Saved cleaned & deduplicated CSV: {cleaned_csv_out.name}")

    if len(df["id"].unique()) != len(df):
        raise ValueError("Non unique ids after preprocessing!")

    return df


def _run_system_predictions(
    system: str,
    model,
    occ1_clean: list[str],
    langs: list[str],
    ids: list,
    occ1_original: list[str],
    out_dir: Path,
    file_base: str,
    ts: str,
    out_enc: str,
    k_pred: int,
    debug: bool,
    max_num_codes: int | None,
    pst_model_slug: str | None = None,
    *,
    profile: str | InputProfile = LEGACY_PST2_V1_PROFILE,
    source_policy: SourcePolicy | None = None,
    pst2_lookup: PST2Lookup | None = None,
    row_ordinals: list[int] | None = None,
    is_duplicate_ids: list[bool] | None = None,
    source_file: str | None = None,
    overwrite: bool = False,
) -> tuple[str, Path]:
    _require_pandas("_run_system_predictions")
    print(f"Running {system.upper()} predictions…")
    prof = get_input_profile(profile)
    slot_cap = derive_slot_capacity(
        model,
        profile=(LEGACY_HISCO_PROFILE if system == "hisco" else prof),
    )
    eff_max_codes = validate_cli_max_num_codes(max_num_codes, slot_cap)
    if (
        isinstance(k_pred, bool)
        or not isinstance(k_pred, int)
        or k_pred < 1
        or k_pred > HARD_MAX_PREDICTED_CODES
    ):
        raise ValueError(
            f"k_pred must be an integer within [1, {HARD_MAX_PREDICTED_CODES}], got {k_pred!r}."
        )
    max_num_codes = eff_max_codes
    dup_flags = is_duplicate_ids if is_duplicate_ids is not None else _flag_duplicate_ids_list(ids)

    if system == "hisco":
        out_path = out_dir / f"{file_base}_predictions_hisco_{ts}.csv"
    elif system == "pst":
        out_path = out_dir / f"{file_base}_predictions_pst_{ts}_{pst_model_slug}.csv"
    else:
        raise ValueError(f"Unknown prediction system: {system}")
    _ensure_output_writable(out_path, overwrite=overwrite)

    if system == "pst" and (prof.name == PST2_V2_PROFILE or source_policy is not None):
        active_policy = source_policy if source_policy is not None else DEFAULT_FREE_TEXT_POLICY
        decisions = screen_batch(occ1_original, policy=active_policy, lookup=pst2_lookup)
        prepared_rows = [
            build_model_input(
                d.resolved_text if d.resolved_text is not None else raw_val,
                lang_val,
                profile=prof,
            )
            for raw_val, lang_val, d in zip(occ1_original, langs, decisions)
        ]

        usable_indices = [idx for idx, d in enumerate(decisions) if not d.skip_encoder]
        usable_preds_df: pd.DataFrame | None = None
        if usable_indices:
            # Deduplicate usable rows losslessly via integer inverse index.
            pair_to_uidx: dict[tuple[str, str], int] = {}
            unique_texts: list[str] = []
            unique_langs: list[str] = []
            inv_idx: list[int] = []
            for orig_idx in usable_indices:
                pair = (prepared_rows[orig_idx].normalized_text, prepared_rows[orig_idx].normalized_lang)
                if pair not in pair_to_uidx:
                    pair_to_uidx[pair] = len(unique_texts)
                    unique_texts.append(pair[0])
                    unique_langs.append(pair[1])
                inv_idx.append(pair_to_uidx[pair])

            raw_model_preds = model(
                unique_texts,
                lang=unique_langs,
                k_pred=k_pred,
                debug=debug,
                max_num_codes=max_num_codes,
            )
            usable_preds_df = raw_model_preds.iloc[inv_idx].reset_index(drop=True)

        base_cols = (
            list(usable_preds_df.columns)
            if usable_preds_df is not None
            else ["occ1", "pst_1", "desc_1", "conf"]
        )
        max_rule_codes = max((len(d.codes) for d in decisions), default=0)
        for slot_i in range(1, max_rule_codes + 1):
            if f"pst_{slot_i}" not in base_cols:
                base_cols.append(f"pst_{slot_i}")
            if f"desc_{slot_i}" not in base_cols:
                base_cols.append(f"desc_{slot_i}")
        if "conf" not in base_cols:
            base_cols.append("conf")

        usable_pos = {orig_idx: pos for pos, orig_idx in enumerate(usable_indices)}
        assembled_rows: list[dict] = []
        for idx, (decision, prep) in enumerate(zip(decisions, prepared_rows)):
            if idx in usable_pos and usable_preds_df is not None:
                row_dict = usable_preds_df.iloc[usable_pos[idx]].to_dict()
                _reject_overflow_model_slots(
                    row_dict,
                    system="pst",
                    eff_max_codes=eff_max_codes,
                )
                pred_codes: list[str] = []
                pred_uris: list[str] = []
                for slot_i in range(1, eff_max_codes + 1):
                    if f"pst_{slot_i}" not in row_dict:
                        continue
                    val = row_dict[f"pst_{slot_i}"]
                    if not is_missing_raw_value(val):
                        val_str = str(val).strip()
                        if val_str and val_str.lower() != "nan" and val_str != "0":
                            if pst2_lookup is not None:
                                rec = pst2_lookup.resolve_machine_code(val_str)
                                if rec is not None:
                                    pred_codes.append(rec.exact_code)
                                    pred_uris.append(rec.curie)
                                else:
                                    pred_codes.append(val_str)
                            else:
                                pred_codes.append(val_str)
                method = (
                    "source_dictionary+model"
                    if decision.decision_method == "source_dictionary"
                    else "model"
                )
                row_dict.update(
                    {
                        "row_ordinal": row_ordinals[idx] if row_ordinals is not None else idx,
                        "id": ids[idx],
                        "is_duplicate_id": dup_flags[idx],
                        "source_file": source_file or f"{file_base}.csv",
                        "occ1": occ1_original[idx],
                        "occ1_raw": occ1_original[idx],
                        "occ1_clean": prep.normalized_text,
                        "lang": prep.normalized_lang,
                        "input_status": decision.input_status,
                        "reason": decision.reason,
                        "decision_method": method,
                        "policy_version": decision.policy_version,
                        "scheme_digest": decision.scheme_digest,
                        "learned_score": None,
                        "codes": json.dumps(pred_codes, ensure_ascii=False),
                        "uris": json.dumps(pred_uris, ensure_ascii=False),
                        "is_overlength": prep.is_overlength,
                        "truncated_token_count": prep.truncated_token_count,
                    }
                )
            else:
                row_dict = {col: None for col in base_cols}
                row_dict["conf"] = None  # Never fabricate confidence for rule decisions.
                for slot_i, code_val in enumerate(decision.codes, start=1):
                    row_dict[f"pst_{slot_i}"] = code_val
                    row_dict[f"desc_{slot_i}"] = "Rule routed"
                row_dict.update(
                    {
                        "row_ordinal": row_ordinals[idx] if row_ordinals is not None else idx,
                        "id": ids[idx],
                        "is_duplicate_id": dup_flags[idx],
                        "source_file": source_file or f"{file_base}.csv",
                        "occ1": occ1_original[idx],
                        "occ1_raw": occ1_original[idx],
                        "occ1_clean": prep.normalized_text,
                        "lang": prep.normalized_lang,
                        "input_status": decision.input_status,
                        "reason": decision.reason,
                        "decision_method": decision.decision_method,
                        "policy_version": decision.policy_version,
                        "scheme_digest": decision.scheme_digest,
                        "learned_score": None,
                        "codes": json.dumps(list(decision.codes), ensure_ascii=False),
                        "uris": json.dumps(list(decision.uris), ensure_ascii=False),
                        "is_overlength": prep.is_overlength,
                        "truncated_token_count": prep.truncated_token_count,
                    }
                )
            assembled_rows.append(row_dict)

        preds = pd.DataFrame(assembled_rows)
    elif system == "hisco" and prof.name == PST2_V2_PROFILE:
        # Strict HISCO isolation: derive HISCO inputs independently from raw text,
        # NEVER apply PST2 no-signal fallback or PST2 singleton UUID to HISCO,
        # and preserve exact row count/order when running alongside pst2_v2.
        hisco_clean = [
            normalize_input_text(raw_val, profile=LEGACY_HISCO_PROFILE, stage="cli")
            for raw_val in occ1_original
        ]
        non_empty_indices = [idx for idx, val in enumerate(hisco_clean) if val.strip()]
        hisco_preds_df: pd.DataFrame | None = None
        if non_empty_indices:
            pair_to_uidx: dict[tuple[str, str], int] = {}
            unique_texts: list[str] = []
            unique_langs: list[str] = []
            inv_idx: list[int] = []
            for orig_idx in non_empty_indices:
                pair = (hisco_clean[orig_idx], langs[orig_idx])
                if pair not in pair_to_uidx:
                    pair_to_uidx[pair] = len(unique_texts)
                    unique_texts.append(pair[0])
                    unique_langs.append(pair[1])
                inv_idx.append(pair_to_uidx[pair])
            raw_hisco = model(
                unique_texts,
                lang=unique_langs,
                k_pred=k_pred,
                debug=debug,
                max_num_codes=max_num_codes,
            )
            hisco_preds_df = raw_hisco.iloc[inv_idx].reset_index(drop=True)

        base_cols = (
            list(hisco_preds_df.columns)
            if hisco_preds_df is not None
            else ["occ1", "hisco_1", "desc_1", "conf"]
        )
        non_empty_pos = {orig_idx: pos for pos, orig_idx in enumerate(non_empty_indices)}
        assembled_hisco: list[dict] = []
        for idx in range(len(occ1_original)):
            if idx in non_empty_pos and hisco_preds_df is not None:
                row_dict = hisco_preds_df.iloc[non_empty_pos[idx]].to_dict()
            else:
                row_dict = {col: None for col in base_cols}
            row_dict.update(
                {
                    "row_ordinal": row_ordinals[idx] if row_ordinals is not None else idx,
                    "id": ids[idx],
                    "is_duplicate_id": dup_flags[idx],
                    "source_file": source_file or f"{file_base}.csv",
                    "occ1": occ1_original[idx],
                    "occ1_raw": occ1_original[idx],
                    "occ1_clean": hisco_clean[idx],
                    "lang": langs[idx],
                }
            )
            assembled_hisco.append(row_dict)
        preds = pd.DataFrame(assembled_hisco)
    else:
        preds = model(
            occ1_clean,
            lang=langs,
            k_pred=k_pred,
            debug=debug,
            max_num_codes=max_num_codes,
        )
        preds["id"] = ids
        preds["occ1"] = occ1_original
        preds["occ1_clean"] = occ1_clean
        preds["lang"] = langs

    preds.to_csv(out_path, index=False, encoding=out_enc)
    print(f"→ Saved {system.upper()} to {out_path.name}")
    return system, out_path


def _predict_csv_file(
    csv_file: Path,
    args,
    mod_hisco,
    mod_pst,
    pst_model_slug: str | None,
    ts: str,
    out_enc: str,
    chunksize: int,
    k_pred: int,
) -> None:
    file_base = csv_file.stem
    input_profile = getattr(args, "input_profile", LEGACY_PST2_V1_PROFILE)
    predicted_dir = prediction_output_dir(csv_file, args.output_dir, profile=input_profile)
    predicted_dir.mkdir(parents=True, exist_ok=True)
    overwrite_outputs = bool(getattr(args, "overwrite", False))
    allowed_data_root = getattr(args, "allowed_data_root", None)
    output_mode = getattr(args, "output_mode", OUTPUT_MODE_DICTIONARY)
    expected_lookup_sha256 = getattr(args, "expected_lookup_sha256", None)
    source_policy = _build_source_policy_from_args(args)

    slot_cap = derive_slot_capacity(
        mod_pst,
        model_bin=getattr(args, "model_bin", None),
        profile=(LEGACY_HISCO_PROFILE if mod_pst is None and mod_hisco is not None else input_profile),
    )
    eff_max_num_codes = validate_cli_max_num_codes(args.max_num_codes, slot_cap)

    # Under pst2_v2, use bounded streaming chunked I/O + bounded LRU/SQLite dedup cache
    # so large files never accumulate all chunks, predictions, or JSON entries in RAM.
    if input_profile == PST2_V2_PROFILE and not getattr(args, "parallel_systems", False):
        if mod_pst is not None and not getattr(args, "lookup", None):
            raise ValueError("--lookup must be specified explicitly when predicting PST.")
        lookup_path_arg = Path(args.lookup) if mod_pst is not None else None
        cal_version = None
        if mod_pst is not None and getattr(mod_pst, "calibrator", None) is not None:
            cal_version = mod_pst.calibrator.binding.calibrator_version
        result = stream_predict_csv(
            csv_file,
            output_dir=predicted_dir,
            pst_model=mod_pst,
            hisco_model=mod_hisco,
            pst_model_slug=pst_model_slug,
            pst_model_bin=getattr(args, "model_bin", None),
            lookup_path=lookup_path_arg,
            expected_lookup_sha256=expected_lookup_sha256,
            profile=input_profile,
            output_mode=output_mode,
            prediction_column=args.prediction_column,
            language=args.language,
            language_column=args.language_column,
            unk_lang=args.unk_lang,
            source_policy=source_policy,
            max_num_codes=eff_max_num_codes,
            slot_capacity=slot_cap,
            chunksize=chunksize,
            k_pred=k_pred,
            debug=args.debug,
            out_enc=out_enc,
            ts=ts,
            cache_max_entries=getattr(args, "cache_max_entries", DEFAULT_CACHE_MAX_ENTRIES),
            cache_sqlite_path=getattr(args, "cache_sqlite", None),
            calibration_version=cal_version,
            allowed_data_root=allowed_data_root,
            overwrite=overwrite_outputs,
        )
        print(
            f"→ Streaming run complete ({result.output_mode} mode): "
            f"source_rows={result.total_source_rows} | unique_inputs={result.unique_model_inputs} | "
            f"cache_hits={result.cache_hits} | duplicate_ids={result.duplicate_id_rows} | "
            f"uri_failures={result.uri_failures} | incomplete_uri={result.incomplete_uri_mappings}"
        )
        if result.metadata_path is not None:
            print(f"→ Wrote run metadata sidecar: {result.metadata_path.name}")
        if result.output_json_path is not None:
            print(f"→ Wrote formatted JSON: {result.output_json_path.name}")
        return

    pst2_lookup = None
    if mod_pst is not None and (
        input_profile == PST2_V2_PROFILE
        or expected_lookup_sha256 is not None
        or (source_policy is not None and source_policy.emit_singleton_on_no_signal)
    ):
        if not getattr(args, "lookup", None):
            raise ValueError("--lookup must be specified explicitly when predicting PST.")
        lookup_path_pre = Path(args.lookup)
        if not lookup_path_pre.exists():
            raise FileNotFoundError(f"Lookup not found: {lookup_path_pre}")
        pst2_lookup = PST2Lookup.from_json_file(
            lookup_path_pre,
            profile=input_profile,
            expected_sha256=expected_lookup_sha256,
            allowed_data_root=allowed_data_root,
        )

    df = _preprocess_dataset(
        csv_file,
        predicted_dir,
        file_base,
        ts,
        out_enc,
        chunksize,
        args.prediction_column,
        args.language,
        args.language_column,
        args.unk_lang,
        profile=input_profile,
        source_policy=source_policy,
        pst2_lookup=pst2_lookup,
        overwrite=overwrite_outputs,
    )

    hisco_out = None
    pst_out = None
    occ1_clean_values = df["occ1_clean"].tolist()
    lang_values = df["lang"].tolist()
    id_values = df["id"].tolist()
    occ1_original_values = (
        df["occ1_raw"].tolist() if "occ1_raw" in df.columns else df["occ1_original"].tolist()
    )
    row_ordinals = df["row_ordinal"].tolist() if "row_ordinal" in df.columns else None
    is_dup_ids = df["is_duplicate_id"].tolist() if "is_duplicate_id" in df.columns else None

    if args.parallel_systems and mod_hisco is not None and mod_pst is not None:
        print("Running HISCO and PST predictions in parallel…")
        max_workers = min(args.parallel_workers, MAX_PARALLEL_SYSTEMS)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_system = {
                executor.submit(
                    _run_system_predictions,
                    "hisco",
                    mod_hisco,
                    occ1_clean_values,
                    lang_values,
                    id_values,
                    occ1_original_values,
                    predicted_dir,
                    file_base,
                    ts,
                    out_enc,
                    k_pred,
                    args.debug,
                    eff_max_num_codes,
                    profile=input_profile,
                    row_ordinals=row_ordinals,
                    is_duplicate_ids=is_dup_ids,
                    source_file=csv_file.name,
                    overwrite=overwrite_outputs,
                ): "hisco",
                executor.submit(
                    _run_system_predictions,
                    "pst",
                    mod_pst,
                    occ1_clean_values,
                    lang_values,
                    id_values,
                    occ1_original_values,
                    predicted_dir,
                    file_base,
                    ts,
                    out_enc,
                    k_pred,
                    args.debug,
                    eff_max_num_codes,
                    pst_model_slug,
                    profile=input_profile,
                    source_policy=source_policy,
                    pst2_lookup=pst2_lookup,
                    row_ordinals=row_ordinals,
                    is_duplicate_ids=is_dup_ids,
                    source_file=csv_file.name,
                    overwrite=overwrite_outputs,
                ): "pst",
            }
            for future in as_completed(future_to_system):
                expected_system = future_to_system[future]
                try:
                    system_name, out_path = future.result()
                except Exception as exc:
                    raise RuntimeError(
                        f"Parallel inference failed for expected {expected_system.upper()} task "
                        f"({type(exc).__name__}: {exc})"
                    ) from exc
                if system_name == "hisco":
                    hisco_out = out_path
                else:
                    pst_out = out_path
    else:
        if mod_hisco is not None:
            _, hisco_out = _run_system_predictions(
                "hisco",
                mod_hisco,
                occ1_clean_values,
                lang_values,
                id_values,
                occ1_original_values,
                predicted_dir,
                file_base,
                ts,
                out_enc,
                k_pred,
                args.debug,
                eff_max_num_codes,
                profile=input_profile,
                row_ordinals=row_ordinals,
                is_duplicate_ids=is_dup_ids,
                source_file=csv_file.name,
                overwrite=overwrite_outputs,
            )

        if mod_pst is not None:
            _, pst_out = _run_system_predictions(
                "pst",
                mod_pst,
                occ1_clean_values,
                lang_values,
                id_values,
                occ1_original_values,
                predicted_dir,
                file_base,
                ts,
                out_enc,
                k_pred,
                args.debug,
                eff_max_num_codes,
                pst_model_slug,
                profile=input_profile,
                source_policy=source_policy,
                pst2_lookup=pst2_lookup,
                row_ordinals=row_ordinals,
                is_duplicate_ids=is_dup_ids,
                source_file=csv_file.name,
                overwrite=overwrite_outputs,
            )

    if hisco_out is not None or pst_out is not None:
        lookup_path = None
        lookup_sha = None
        if pst_out is not None:
            if not getattr(args, "lookup", None):
                raise ValueError("--lookup must be specified explicitly when formatting PST predictions.")
            lookup_path = Path(args.lookup)
            if not lookup_path.exists():
                raise FileNotFoundError(f"Lookup not found: {lookup_path}")
            lookup_sha = pst2_lookup.sha256 if pst2_lookup is not None else compute_file_sha256(lookup_path)
        if args.predict_system == "both" and (hisco_out is None or pst_out is None):
            raise RuntimeError("Both prediction outputs are required to format combined results.")

        model_suffix = pst_model_slug or args.predict_system or "unknown_model"
        metadata_path = predicted_dir / f"{file_base}_run_metadata_{ts}_{model_suffix}.json"
        run_meta = RunMetadata(
            run_id=f"{file_base}_{ts}_{uuid.uuid4().hex[:8]}",
            timestamp=ts,
            source_file=csv_file.name,
            source_sha256=compute_file_sha256(csv_file),
            input_row_count=len(df),
            input_profile=input_profile,
            output_mode=output_mode,
            hisco_csv=hisco_out.name if hisco_out is not None else None,
            pst_csv=pst_out.name if pst_out is not None else None,
            cleaned_csv=f"{file_base}_cleaned_{ts}.csv",
            lookup_path=str(lookup_path) if lookup_path is not None else None,
            lookup_sha256=lookup_sha,
            weights_id=getattr(mod_pst, "weights_id", None) if mod_pst is not None else None,
            slot_capacity=slot_cap,
            max_num_codes=eff_max_num_codes,
            source_policy_cache_key=(
                source_policy.cache_key(scheme_digest=lookup_sha)
                if source_policy is not None
                else None
            ),
            decoder_version=DECODER_VERSION,
        )
        write_run_metadata(metadata_path, run_meta, overwrite=overwrite_outputs)
        print(f"→ Wrote run metadata sidecar: {metadata_path.name}")

        print("Formatting predictions…")
        combined_json = predicted_dir / f"{file_base}_processedPredictions_{ts}_{model_suffix}.json"
        if output_mode == OUTPUT_MODE_RECORD:
            stats = stream_format_record_mode_to_json(
                combined_json,
                hisco_csv_path=hisco_out,
                pst2_csv_path=pst_out,
                pst2_lookup_json_path=lookup_path,
                csv_encoding=out_enc,
                profile=input_profile,
                expected_lookup_sha256=expected_lookup_sha256,
                max_num_codes=eff_max_num_codes,
                metadata_path=metadata_path,
                allowed_data_root=allowed_data_root,
                overwrite=overwrite_outputs,
            )
        else:
            entries, stats = format_predictions(
                hisco_csv_path=hisco_out,
                pst2_csv_path=pst_out,
                pst2_lookup_json_path=lookup_path,
                csv_encoding=out_enc,
                profile=input_profile,
                expected_lookup_sha256=expected_lookup_sha256,
                output_mode=output_mode,
                max_num_codes=eff_max_num_codes,
                metadata_path=metadata_path,
                allowed_data_root=allowed_data_root,
            )
            if stats.duplicate_strings:
                print("Duplicate entries found for the following strings:")
                for s, c in stats.duplicate_strings:
                    print(f'"{s}" occurs {c} times')
            else:
                print("No duplicate entries found.")
            write_formatted_entries_streaming(combined_json, entries, overwrite=overwrite_outputs)

        print(f"→ Wrote formatted JSON: {combined_json.name}")
        print(
            f"Total predictions processed: {stats.total_predictions_processed} | "
            f"Failures: {stats.failures} | Incomplete URI mappings: {stats.incomplete_uri_mappings}"
        )


def _format_prediction_dataset(
    dataset: FormatOnlyDataset,
    args,
    csv_encoding: str = "utf-8-sig",
    *,
    overwrite: bool | None = None,
) -> Path:
    hisco_out = dataset.hisco_csv
    pst_out = dataset.pst_csv
    meta_path = dataset.metadata_path
    eff_overwrite = bool(getattr(args, "overwrite", False)) if overwrite is None else bool(overwrite)
    allowed_data_root = getattr(args, "allowed_data_root", None)

    if meta_path is None and getattr(args, "run_metadata", None):
        meta_path = Path(args.run_metadata)

    args_max_num_codes = getattr(args, "max_num_codes", None)
    if meta_path is not None:
        meta = load_run_metadata(meta_path)
        meta_dir = meta_path.parent
        if hisco_out is None and meta.hisco_csv and getattr(args, "predict_system", "both") in {"both", "hisco"}:
            p = Path(meta.hisco_csv)
            hisco_out = p if p.is_absolute() else (meta_dir / p).resolve()
        if pst_out is None and meta.pst_csv and getattr(args, "predict_system", "both") in {"both", "pst"}:
            p = Path(meta.pst_csv)
            pst_out = p if p.is_absolute() else (meta_dir / p).resolve()
        eff_profile = getattr(args, "input_profile", None) or meta.input_profile
        eff_output_mode = getattr(args, "output_mode", None) or meta.output_mode
        eff_max_num_codes = args_max_num_codes if args_max_num_codes is not None else meta.max_num_codes
    else:
        meta = None
        eff_profile = getattr(args, "input_profile", LEGACY_PST2_V1_PROFILE)
        eff_output_mode = getattr(args, "output_mode", OUTPUT_MODE_DICTIONARY)
        eff_max_num_codes = args_max_num_codes

    if eff_max_num_codes is not None:
        eff_max_num_codes = validate_export_max_num_codes(eff_max_num_codes)

    if hisco_out is None and pst_out is None:
        raise RuntimeError(f"No prediction CSV selected for formatting dataset '{dataset.base}'.")
    if hisco_out is not None and not hisco_out.exists():
        raise FileNotFoundError(f"HISCO CSV not found: {hisco_out}")
    if pst_out is not None and not pst_out.exists():
        raise FileNotFoundError(f"PST CSV not found: {pst_out}")

    lookup_path = None
    if pst_out is not None:
        raw_lookup = getattr(args, "lookup", None)
        if raw_lookup and Path(raw_lookup).exists():
            lookup_path = Path(raw_lookup)
        elif meta is not None and meta.lookup_path:
            lp = Path(meta.lookup_path)
            lookup_path = lp if lp.is_absolute() else (meta_path.parent / lp).resolve()
        elif raw_lookup:
            lookup_path = Path(raw_lookup)
        if lookup_path is None or not lookup_path.exists():
            raise FileNotFoundError(f"Lookup not found: {lookup_path}")

    source_out = pst_out or hisco_out
    predicted_dir = Path(args.output_dir) if args.output_dir else source_out.parent
    predicted_dir.mkdir(parents=True, exist_ok=True)

    ts_from_csv, model_from_csv = (None, None)
    if pst_out is not None:
        ts_from_csv, model_from_csv = _extract_prediction_metadata(pst_out, "pst")
    if ts_from_csv is None and hisco_out is not None:
        ts_from_csv, hisco_model_from_csv = _extract_prediction_metadata(hisco_out, "hisco")
        model_from_csv = model_from_csv or hisco_model_from_csv
    ts = ts_from_csv or (meta.timestamp if meta is not None else datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    selected_system_suffix = (
        "both"
        if hisco_out is not None and pst_out is not None
        else "hisco"
        if hisco_out is not None
        else "pst"
    )
    model_suffix = sanitize_filename_component(model_from_csv or selected_system_suffix)
    file_base = dataset.base

    print(f"Formatting predictions for {file_base} ({eff_output_mode} mode)...")
    combined_json = predicted_dir / f"{file_base}_processedPredictions_{ts}_{model_suffix}.json"
    _ensure_output_writable(combined_json, overwrite=eff_overwrite)
    if eff_output_mode == OUTPUT_MODE_RECORD:
        stats = stream_format_record_mode_to_json(
            combined_json,
            hisco_csv_path=hisco_out,
            pst2_csv_path=pst_out,
            pst2_lookup_json_path=lookup_path,
            csv_encoding=csv_encoding,
            profile=eff_profile,
            expected_lookup_sha256=getattr(args, "expected_lookup_sha256", None),
            max_num_codes=eff_max_num_codes,
            metadata_path=meta_path,
            allowed_data_root=allowed_data_root,
            overwrite=eff_overwrite,
        )
    else:
        entries, stats = format_predictions(
            hisco_csv_path=hisco_out,
            pst2_csv_path=pst_out,
            pst2_lookup_json_path=lookup_path,
            csv_encoding=csv_encoding,
            profile=eff_profile,
            expected_lookup_sha256=getattr(args, "expected_lookup_sha256", None),
            output_mode=eff_output_mode,
            max_num_codes=eff_max_num_codes,
            metadata_path=meta_path,
            allowed_data_root=allowed_data_root,
        )
        if stats.duplicate_strings:
            print("Duplicate entries found for the following strings:")
            for s, c in stats.duplicate_strings:
                print(f'"{s}" occurs {c} times')
        else:
            print("No duplicate entries found.")
        write_formatted_entries_streaming(combined_json, entries, overwrite=eff_overwrite)

    print(f"→ Wrote formatted JSON: {combined_json.name}")
    print(
        f"Total predictions processed: {stats.total_predictions_processed} | "
        f"Failures: {stats.failures} | Incomplete URI mappings: {stats.incomplete_uri_mappings}"
    )
    return combined_json


def main():
    # CLI flags
    parser = argparse.ArgumentParser(
        description="Run OccCANINE predictions and format outputs"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print raw greedy outputs from the predictor",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to one CSV file, or comma-separated CSV paths, to predict. If omitted, you'll be prompted to pick file(s) from --input-dir."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Directory containing CSV files to choose from when --input is not provided."
    )
    parser.add_argument(
        "--prediction-column",
        type=str,
        default=None,
        help=(
            "Column containing occupation strings to predict. Defaults to "
            f"'{DEFAULT_PREDICTION_COLUMN}'; if that column is missing, you will be prompted."
        ),
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help=(
            "Single-language dataset mode: apply this language to all rows "
            "(e.g., en, fr, unk). Mutually exclusive with --language-column."
        ),
    )
    parser.add_argument(
        "--language-column",
        type=str,
        default=None,
        help=(
            "Multilingual dataset mode: column with row-level language values. "
            "Missing/invalid values fall back to --unk-lang."
        ),
    )
    parser.add_argument(
        "--unk-lang",
        type=str,
        default="unk",
        help="Fallback language code used in multilingual mode when language values are missing/invalid.",
    )
    parser.add_argument(
        "--lookup",
        type=str,
        default=None,
        help="Path to pinned PST2 lookup JSON (e.g., PST2_Code_Lookup.json)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write outputs. Defaults to sibling 'predicted' folder next to the input file."
    )
    parser.add_argument(
        "--model-root",
        type=str,
        default=None,
        help="Root directory containing PST models in subfolders. Each model folder should contain a last.bin file."
    )
    parser.add_argument(
        "--disallow-pad-inside-block",
        action="store_true",
        default=False,
        help="Disallow PAD during greedy decoding inside code blocks (seq2seq inference)."
    )
    parser.add_argument(
        "--disallow-zero-at-block-start",
        action="store_true",
        default=False,
        help="Disallow predicting token '0' at the start of each block during greedy decoding."
    )
    parser.add_argument(
        "--max-num-codes",
        type=int,
        default=None,
        help="Override max_num_codes for greedy decoding during prediction."
    )
    parser.add_argument(
        "--predict-system",
        type=str,
        choices=["both", "pst", "hisco"],
        default="both",
        help="Which system(s) to predict: both (default), pst only, or hisco only.",
    )
    parser.add_argument(
        "--model-bin",
        type=str,
        default=None,
        help="Optional direct path to a PST model .bin file. If set, skips interactive model selection.",
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=256,
        help="Batch size used during model inference (must be > 0).",
    )
    parser.add_argument(
        "--parallel-systems",
        action="store_true",
        help="Run HISCO and PST inference concurrently when --predict-system both is selected (GPU-bound workloads recommended).",
    )
    parser.add_argument(
        "--parallel-workers",
        type=positive_int,
        default=2,
        help="Worker count for --parallel-systems (must be > 0, capped at 2 for HISCO+PST).",
    )
    parser.add_argument(
        "--format-only",
        action="store_true",
        help="Skip preprocessing/inference and only format existing HISCO/PST CSV predictions into final JSON.",
    )
    parser.add_argument(
        "--hisco-csv",
        type=str,
        default=None,
        help="Path to an existing HISCO predictions CSV (used with --format-only).",
    )
    parser.add_argument(
        "--pst-csv",
        type=str,
        default=None,
        help="Path to an existing PST predictions CSV (used with --format-only).",
    )
    parser.add_argument(
        "--input-profile",
        type=str,
        choices=[LEGACY_PST2_V1_PROFILE, PST2_V2_PROFILE],
        default=LEGACY_PST2_V1_PROFILE,
        help=(
            "Named PST2 compatibility profile. Defaults to 'legacy_pst2_v1' to preserve "
            "archived checkpoint behavior; use 'pst2_v2' for punctuation-preserving input, "
            "9-component canonical lookup, and lossless pre-encoder screening."
        ),
    )
    parser.add_argument(
        "--expected-lookup-sha256",
        type=str,
        default=None,
        help="Optional pinned SHA-256 digest for the PST2 lookup JSON.",
    )
    parser.add_argument(
        "--source-policy",
        type=str,
        choices=["auto", "none", "free_text", "numeric_id"],
        default="auto",
        help=(
            "Pre-encoder source-aware screening policy for PST2 (never applied to HISCO). "
            "'auto' keeps legacy off under legacy_pst2_v1 and enables status-only free_text under pst2_v2."
        ),
    )
    parser.add_argument(
        "--emit-no-signal-singleton",
        action="store_true",
        default=False,
        help=(
            "Explicit opt-in to emit the configured PST2 no-signal singleton UUID "
            "(resolved dynamically from the active lookup) on confirmed no_signal inputs. "
            "Defaults to False (empty code list)."
        ),
    )
    parser.add_argument(
        "--output-mode",
        type=str,
        choices=list(VALID_OUTPUT_MODES),
        default=OUTPUT_MODE_DICTIONARY,
        help=(
            "Export mode: 'record' (1:1 row order, leading-zero IDs, duplicate-ID flags) "
            "or 'dictionary' (keyed by (lang, model_text) in pst2_v2 with original variants & row links)."
        ),
    )
    parser.add_argument(
        "--run-metadata",
        type=str,
        default=None,
        help="Optional run metadata sidecar JSON emitted by a prediction run for safe --format-only pairing.",
    )
    parser.add_argument(
        "--chunksize",
        type=positive_int,
        default=10_000,
        help="Number of input CSV rows processed per streaming chunk (default: 10000).",
    )
    parser.add_argument(
        "--cache-max-entries",
        type=positive_int,
        default=DEFAULT_CACHE_MAX_ENTRIES,
        help="Maximum entries kept in bounded inference deduplication cache (default: 50000).",
    )
    parser.add_argument(
        "--cache-sqlite",
        type=str,
        default=None,
        help="Optional SQLite path (or 'auto' for temp file) for on-disk bounded cross-chunk dedup cache.",
    )
    parser.add_argument(
        "--calibrator",
        type=str,
        default=None,
        help="Optional SetCorrectnessCalibrator JSON artifact path bound to checkpoint weights & decoder.",
    )
    parser.add_argument(
        "--allowed-data-root",
        type=str,
        default=None,
        help="Optional root directory enforcing strict PST2 lookup path containment under pst2_v2.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Explicitly allow overwriting existing output CSV/JSON/metadata files.",
    )
    args = parser.parse_args()
    _validate_language_mode_args(args)

    if pd is not None:
        tqdm.pandas(desc="Cleaning strings")

    # Format-only flow: merge existing prediction CSVs into final JSON without inference.
    if args.format_only:
        explicit_dataset = _explicit_format_only_dataset(args)
        if explicit_dataset is not None:
            datasets_to_format = [explicit_dataset]
        else:
            if args.output_dir:
                auto_search_dir = Path(args.output_dir)
            elif args.input_dir:
                auto_search_dir = Path(args.input_dir).parent / "predicted"
            else:
                raise ValueError(
                    "Specify --output-dir, --input-dir, --run-metadata, or explicit --pst-csv/--hisco-csv in --format-only mode."
                )
            available_datasets = _discover_format_only_datasets(auto_search_dir, args.predict_system)
            if not available_datasets:
                wanted = "HISCO or PST" if args.predict_system == "both" else args.predict_system.upper()
                raise FileNotFoundError(f"No {wanted} prediction CSV found in {auto_search_dir}.")
            datasets_to_format = _select_format_only_datasets(available_datasets)

        for idx, dataset in enumerate(datasets_to_format, start=1):
            print(f"\n=== Formatting dataset {idx}/{len(datasets_to_format)}: {dataset.base} ===")
            _format_prediction_dataset(dataset, args)
        print("All done ✅")
        return

    if args.input:
        csv_files = input_csv_files(args.input)
    else:
        if args.input_dir:
            default_input_dir = Path(args.input_dir)
            user_dir = input(f"Enter the directory containing CSV files [{default_input_dir}]: ").strip()
            data_dir = Path(user_dir) if user_dir else default_input_dir
        else:
            user_dir = input("Enter the directory containing CSV files: ").strip()
            if not user_dir:
                raise ValueError("An input CSV (--input) or input directory (--input-dir) must be specified.")
            data_dir = Path(user_dir)
        csv_files = select_csv_files(data_dir)

    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")

    chunksize = args.chunksize
    EXCEL_FRIENDLY = True
    out_enc = "utf-8-sig" if EXCEL_FRIENDLY else "utf-8"

    chosen_name, chosen_bin = _select_pst_model(args)

    # Validate --max-num-codes early against manifest/profile slot capacity before loading weights.
    pre_profile = LEGACY_HISCO_PROFILE if args.predict_system == "hisco" else args.input_profile
    pre_slot_capacity = derive_slot_capacity(model_bin=chosen_bin, profile=pre_profile)
    validate_cli_max_num_codes(args.max_num_codes, pre_slot_capacity)

    # Import here to avoid slow startup before prompting the user.
    from histocc.prediction_assets import OccCANINE

    mod_hisco = None
    if args.predict_system in {"both", "hisco"}:
        mod_hisco = OccCANINE(
            verbose=True,
            batch_size=args.batch_size,
            disallow_pad_inside_block=args.disallow_pad_inside_block,
            disallow_zero_at_block_start=args.disallow_zero_at_block_start,
        )

    mod_pst = None
    pst_model_slug = None
    if chosen_bin is not None:
        print(f"Using PST model: {chosen_name} ({chosen_bin})")
        pst_model_slug = sanitize_filename_component(chosen_name)
        pst_lookup_arg = None
        if args.input_profile == PST2_V2_PROFILE or args.expected_lookup_sha256 is not None:
            if not args.lookup:
                raise ValueError("--lookup must be specified explicitly for PST2 v2 or pinned lookup verification.")
            lookup_candidate = Path(args.lookup)
            if not lookup_candidate.exists():
                raise FileNotFoundError(f"Lookup not found: {lookup_candidate}")
            pst_lookup_arg = lookup_candidate

        pst_manifest = load_artifact_manifest(chosen_bin, inspect_checkpoint=False)
        pst_target_cols = list(pst_manifest.target_cols) if (pst_manifest and pst_manifest.target_cols) else None
        eff_cal_scheme_digest = (
            args.expected_lookup_sha256
            or (compute_file_sha256(pst_lookup_arg) if pst_lookup_arg is not None else None)
            or (pst_manifest.scheme_digest if pst_manifest is not None else None)
        )
        eff_cal_weights_digest = pst_manifest.weights_digest if pst_manifest is not None else None
        calibrator_obj = (
            SetCorrectnessCalibrator.load_json(
                args.calibrator,
                expected_weights_digest=eff_cal_weights_digest,
                expected_decoder_version=DECODER_VERSION,
                expected_scheme_digest=eff_cal_scheme_digest,
            )
            if args.calibrator
            else None
        )
        mod_pst = OccCANINE(
            str(chosen_bin),
            hf=False,
            system="pst",
            batch_size=args.batch_size,
            use_within_block_sep=True,
            target_cols=pst_target_cols,
            verbose=True,
            disallow_pad_inside_block=args.disallow_pad_inside_block,
            disallow_zero_at_block_start=args.disallow_zero_at_block_start,
            input_profile=args.input_profile,
            pst2_lookup=pst_lookup_arg,
            expected_lookup_sha256=args.expected_lookup_sha256,
            calibrator=calibrator_obj,
            allowed_data_root=args.allowed_data_root,
        )
        # Re-validate --max-num-codes against the loaded artifact's actual slot capacity.
        validate_cli_max_num_codes(args.max_num_codes, derive_slot_capacity(mod_pst, profile=args.input_profile))

    for idx, csv_file in enumerate(csv_files, start=1):
        print(f"\n=== Dataset {idx}/{len(csv_files)}: {csv_file.name} ===")
        _predict_csv_file(
            csv_file=csv_file,
            args=args,
            mod_hisco=mod_hisco,
            mod_pst=mod_pst,
            pst_model_slug=pst_model_slug,
            ts=ts,
            out_enc=out_enc,
            chunksize=chunksize,
            k_pred=HOW_MANY_PREDS,
        )

    # # 6) Create 4 sampled chunks as JSON + CSV (titles) beside the combined JSON
    # print("Writing 4 sampled quarter-chunks (JSON + CSV)…")
    # write_quarter_samples(
    #     formatted_entries=entries,
    #     out_dir=predicted_dir,
    #     base_name=f"{file_base}_titles",
    #     sample_size=300,
    #     seed=42,
    #     csv_encoding=out_enc,
    # )
    print("All done ✅")

if __name__ == "__main__":
    main()
