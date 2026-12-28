"""Target cell cleaning and distinct-code counting helpers (Package A2).

Pure-Python importable (``pandas`` is optional) so target preparation,
formatting, and unit tests run with or without ``pandas`` installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

from .input_profiles import is_missing_raw_value
from .pst2_lookup import LookupValidationError, canonicalize_pst2_code, is_tbd_code

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd


NULL_LIKE_STRINGS = frozenset({"", "nan", "none", "null", "<na>"})


def clean_target_value(value: object, *, allow_question_mark: bool = True) -> str | None:
    """Canonicalize a target cell value used in train/eval/probe.

    Returns ``None`` for genuine missing values (``None``, ``NaN``, ``pd.NA``)
    and null-like strings (``""``, ``"nan"``, ``"NaN"``, ``"none"``, ``"null"``,
    ``"<na>"``, and whitespace-only strings). Preserves literal strings such as
    ``"NA"`` unless they are in ``NULL_LIKE_STRINGS``.
    """
    if is_missing_raw_value(value):
        return None
    text = str(value).strip()
    if text.lower() in NULL_LIKE_STRINGS:
        return None
    if not allow_question_mark and text == "?":
        return None
    return text


def extract_non_empty_slot_values(
    values: Sequence[object],
    *,
    stop_at_blank: bool = False,
    allow_question_mark: bool = False,
) -> list[str]:
    """Extract cleaned non-empty slot values from a row's target slots.

    Parameters
    ----------
    values:
        Raw target slot values in column order.
    stop_at_blank:
        When ``False`` (canonical PST2 v2 default), scans ALL slots without
        stopping at middle blanks so missing-middle labels are never silently
        discarded. Set ``True`` only for legacy compatibility callers.
    allow_question_mark:
        When ``False`` (default), treats ``"?"`` as missing/not a real code.
    """
    extracted: list[str] = []
    for value in values:
        normalized = clean_target_value(value, allow_question_mark=allow_question_mark)
        if normalized is None:
            if stop_at_blank:
                break
            continue
        extracted.append(normalized)
    return extracted


def prepare_target_columns(
    df: Any,
    target_cols: Sequence[str],
    *,
    allow_question_mark: bool = True,
) -> Any:
    """Apply ``clean_target_value`` across ``target_cols`` on a DataFrame or list of dicts."""
    if hasattr(df, "copy") and hasattr(df, "columns"):
        cleaned = df.copy()
        for col in target_cols:
            cleaned[col] = cleaned[col].map(
                lambda v: clean_target_value(v, allow_question_mark=allow_question_mark)
            )
        return cleaned

    if isinstance(df, Sequence):
        cleaned_rows: list[dict[str, Any]] = []
        for row in df:
            row_copy = dict(row)
            for col in target_cols:
                if col in row_copy:
                    row_copy[col] = clean_target_value(
                        row_copy[col],
                        allow_question_mark=allow_question_mark,
                    )
            cleaned_rows.append(row_copy)
        return cleaned_rows

    raise TypeError(
        f"prepare_target_columns expects a DataFrame or sequence of row mappings, got {type(df).__name__}."
    )


def get_gold_num_codes_from_values(
    values: Sequence[object],
    *,
    stop_at_blank: bool = True,
    deduplicate: bool = False,
    allow_question_mark: bool = False,
) -> int:
    """Count present gold codes from slot values.

    Defaults (``stop_at_blank=True, deduplicate=False, allow_question_mark=False``)
    preserve exact legacy behavior for existing callers. Canonical PST2 v2 callers
    should use ``count_distinct_valid_codes`` or pass ``stop_at_blank=False, deduplicate=True``.
    """
    extracted = extract_non_empty_slot_values(
        values,
        stop_at_blank=stop_at_blank,
        allow_question_mark=allow_question_mark,
    )
    if deduplicate:
        return len(dict.fromkeys(extracted))
    return len(extracted)


def count_distinct_valid_codes(
    values: Sequence[object],
    *,
    canonicalize_width: int | None = None,
    allow_shorter_than_8: bool = False,
) -> int:
    """Count distinct valid codes across ALL slots (never stopping at blanks, ignoring '?'/'TBD').

    For example, ``[A, A, B]`` yields ``2`` distinct codes. When
    ``canonicalize_width`` is set (e.g. ``9`` for ``pst2_v2``), 8-component codes
    are canonicalized to 9-component machine vectors before deduplicating so an
    8-component code and its 9-component equivalent count as one code.
    """
    seen: set[str] = set()
    for raw in extract_non_empty_slot_values(
        values,
        stop_at_blank=False,
        allow_question_mark=False,
    ):
        if is_tbd_code(raw):
            continue
        if canonicalize_width is not None:
            try:
                code = canonicalize_pst2_code(
                    raw,
                    width=canonicalize_width,
                    allow_shorter_than_8=allow_shorter_than_8,
                )
            except LookupValidationError:
                continue
        else:
            code = raw
        seen.add(code)
    return len(seen)


__all__ = [
    "NULL_LIKE_STRINGS",
    "clean_target_value",
    "count_distinct_valid_codes",
    "extract_non_empty_slot_values",
    "get_gold_num_codes_from_values",
    "prepare_target_columns",
]
