"""Sequence, token, and strict canonical set accuracy metrics (Package C2).

Pure-Python canonical set evaluation APIs (``canonicalize_code_set``,
``strict_exact_set_match``, ``evaluate_code_set_prediction``,
``strict_order_invariant_accuracy``) work without PyTorch or pandas, while
preserving the legacy ``Averager``, ``seq2seq_sequence_accuracy``, and
``order_invariant_accuracy`` interfaces for existing callers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

try:
    import torch
    from torch import Tensor
except ImportError:  # pragma: no cover - pure-Python environment without torch
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

from histocc.input_profiles import is_missing_raw_value
from histocc.pst2_lookup import (
    CANONICAL_PST2_CODE_WIDTH,
    LEGACY_PST2_V1_PROFILE,
    CanonicalTargetResult,
    LookupValidationError,
    PST2Lookup,
    canonicalize_pst2_code,
    is_tbd_code,
)


DEFAULT_STRUCTURAL_PAD_STRINGS: frozenset[str] = frozenset(
    {"", "nan", "none", "null", "<na>", "<pad>", "pad"}
)

_MALFORMED_SENTINEL_STRINGS: frozenset[str] = frozenset(
    {"?", "<unk>", "unk", "tbd"}
)


class Averager:
    def __init__(self):
        self.sum: int | float = 0
        self.count: int = 0

    @property
    def avg(self) -> float:
        return self.sum / self.count

    def update(self, val: int | float, num: int = 1):
        self.sum += val * num
        self.count += num


@dataclass(frozen=True)
class CanonicalCodeSet:
    """Canonicalized set of occupational codes plus raw quality diagnostics."""

    codes: frozenset[str]
    ordered_codes: tuple[str, ...]
    raw_non_empty: tuple[str, ...]
    duplicate_codes: tuple[str, ...] = ()
    malformed_entries: tuple[str, ...] = ()
    unknown_codes: tuple[str, ...] = ()
    structural_issues: tuple[str, ...] = ()
    slot_count_seen: int = 0

    @property
    def has_duplicates(self) -> bool:
        return bool(self.duplicate_codes)

    @property
    def has_malformed(self) -> bool:
        return bool(self.malformed_entries or self.unknown_codes or self.structural_issues)

    @property
    def is_clean(self) -> bool:
        return not self.has_duplicates and not self.has_malformed

    @property
    def is_auto_acceptable(self) -> bool:
        return self.is_clean

    def __len__(self) -> int:
        return len(self.codes)

    def __iter__(self):
        return iter(self.ordered_codes)

    def __contains__(self, item: object) -> bool:
        return item in self.codes

    def to_dict(self) -> dict[str, Any]:
        return {
            "codes": list(self.ordered_codes),
            "raw_non_empty": list(self.raw_non_empty),
            "duplicate_codes": list(self.duplicate_codes),
            "malformed_entries": list(self.malformed_entries),
            "unknown_codes": list(self.unknown_codes),
            "structural_issues": list(self.structural_issues),
            "slot_count_seen": self.slot_count_seen,
            "has_duplicates": self.has_duplicates,
            "has_malformed": self.has_malformed,
            "is_auto_acceptable": self.is_auto_acceptable,
        }


@dataclass(frozen=True)
class CodeSetEvaluation:
    """Strict order-invariant evaluation of one predicted code set against gold."""

    pred: CanonicalCodeSet
    true: CanonicalCodeSet
    exact_set_match: bool
    canonical_set_equal: bool
    auto_accepted: bool
    has_duplicates: bool
    has_malformed: bool
    pred_count: int
    true_count: int
    raw_pred_count: int
    tp: int
    fp: int
    fn: int
    matched_codes: tuple[str, ...]
    missed_codes: tuple[str, ...]
    extra_codes: tuple[str, ...]
    duplicate_codes: tuple[str, ...]
    malformed_entries: tuple[str, ...]
    unknown_codes: tuple[str, ...]
    error_type: str
    is_count_correct: bool
    is_count_correct_wrong_code: bool
    is_missed_code: bool
    is_extra_code: bool
    is_false_multiple_on_single: bool
    is_multi_true: bool
    is_multi_detected: bool
    is_multi_full_recovery: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "exact_set_match": self.exact_set_match,
            "canonical_set_equal": self.canonical_set_equal,
            "auto_accepted": self.auto_accepted,
            "has_duplicates": self.has_duplicates,
            "has_malformed": self.has_malformed,
            "pred_codes": list(self.pred.ordered_codes),
            "true_codes": list(self.true.ordered_codes),
            "pred_count": self.pred_count,
            "true_count": self.true_count,
            "raw_pred_count": self.raw_pred_count,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "matched_codes": list(self.matched_codes),
            "missed_codes": list(self.missed_codes),
            "extra_codes": list(self.extra_codes),
            "duplicate_codes": list(self.duplicate_codes),
            "malformed_entries": list(self.malformed_entries),
            "unknown_codes": list(self.unknown_codes),
            "error_type": self.error_type,
            "is_count_correct": self.is_count_correct,
            "is_count_correct_wrong_code": self.is_count_correct_wrong_code,
            "is_missed_code": self.is_missed_code,
            "is_extra_code": self.is_extra_code,
            "is_false_multiple_on_single": self.is_false_multiple_on_single,
            "is_multi_true": self.is_multi_true,
            "is_multi_detected": self.is_multi_detected,
            "is_multi_full_recovery": self.is_multi_full_recovery,
        }


@dataclass(frozen=True)
class StrictBatchAccuracyResult:
    """Detailed batch output from ``strict_order_invariant_accuracy``."""

    seq_acc: float
    token_acc: float
    exact_matches: int
    total_valid: int
    duplicate_count: int
    malformed_count: int
    count_correct_wrong_code_count: int
    missed_code_count: int
    extra_code_count: int
    per_row_results: tuple[CodeSetEvaluation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_acc": self.seq_acc,
            "token_acc": self.token_acc,
            "exact_matches": self.exact_matches,
            "total_valid": self.total_valid,
            "duplicate_count": self.duplicate_count,
            "malformed_count": self.malformed_count,
            "count_correct_wrong_code_count": self.count_correct_wrong_code_count,
            "missed_code_count": self.missed_code_count,
            "extra_code_count": self.extra_code_count,
        }


def _canonicalize_single_entry(
    raw_value: object,
    *,
    lookup: PST2Lookup | None,
    legal_set: frozenset[str] | None,
    code_width: int | None,
    allow_8_to_9_pad: bool,
    allow_shorter_than_8: bool,
) -> tuple[str | None, str | None]:
    """Return ``(canonical_code, failure_kind)`` for one non-padding entry.

    ``failure_kind`` is ``None`` on success, ``"malformed"`` on syntactic/sentinel
    violation, or ``"unknown"`` when syntactically valid but absent from the active
    lookup / legal set.
    """
    text = str(raw_value).strip()
    lowered = text.lower()
    if lowered in _MALFORMED_SENTINEL_STRINGS or is_tbd_code(text):
        return None, "malformed"

    canonical: str | None = None

    if lookup is not None:
        # First try exact UUID / CURIE resolution.
        rec = lookup.resolve_uuid(text)
        if rec is not None:
            canonical = rec.machine_code
        else:
            effective_width = lookup.code_width if code_width is None else int(code_width)
            allow_short = allow_shorter_than_8 or (lookup.profile == LEGACY_PST2_V1_PROFILE)
            parts = [part.strip() for part in text.split(",")]
            if (
                effective_width == CANONICAL_PST2_CODE_WIDTH
                and not allow_8_to_9_pad
                and len(parts) != CANONICAL_PST2_CODE_WIDTH
            ):
                return None, "malformed"
            try:
                machine = canonicalize_pst2_code(
                    text,
                    width=effective_width,
                    allow_shorter_than_8=allow_short,
                )
            except LookupValidationError:
                return None, "malformed"
            rec = lookup.by_machine_code.get(machine)
            if rec is None:
                return None, "unknown"
            canonical = rec.machine_code
    elif code_width is not None:
        parts = [part.strip() for part in text.split(",")]
        if (
            int(code_width) == CANONICAL_PST2_CODE_WIDTH
            and not allow_8_to_9_pad
            and len(parts) != CANONICAL_PST2_CODE_WIDTH
        ):
            return None, "malformed"
        try:
            canonical = canonicalize_pst2_code(
                text,
                width=int(code_width),
                allow_shorter_than_8=allow_shorter_than_8,
            )
        except LookupValidationError:
            return None, "malformed"
    else:
        canonical = text

    if legal_set is not None and canonical not in legal_set:
        return None, "unknown"

    return canonical, None


def _normalize_legal_codes(
    legal_codes: Iterable[object] | None,
    *,
    lookup: PST2Lookup | None,
    code_width: int | None,
    allow_8_to_9_pad: bool,
    allow_shorter_than_8: bool,
) -> frozenset[str] | None:
    if legal_codes is None:
        return None
    normalized: set[str] = set()
    for item in legal_codes:
        if is_missing_raw_value(item):
            continue
        code, err = _canonicalize_single_entry(
            item,
            lookup=lookup,
            legal_set=None,
            code_width=code_width,
            allow_8_to_9_pad=allow_8_to_9_pad,
            allow_shorter_than_8=allow_shorter_than_8,
        )
        if err is None and code is not None:
            normalized.add(code)
        else:
            stripped = str(item).strip()
            if stripped:
                normalized.add(stripped)
    return frozenset(normalized)


def canonicalize_code_set(
    codes: object,
    *,
    lookup: PST2Lookup | None = None,
    legal_codes: Iterable[object] | None = None,
    code_width: int | None = None,
    allow_8_to_9_pad: bool = True,
    allow_shorter_than_8: bool = False,
    sep_value: str | None = None,
    slot_capacity: int | None = None,
    pad_tokens: Iterable[str] | None = None,
    flag_missing_middle: bool = False,
) -> CanonicalCodeSet:
    """Canonicalize a raw prediction or gold target into a strict ``CanonicalCodeSet``.

    - Discards structural padding (``None``, NaN, empty/whitespace, ``"nan"``,
      ``"none"``, ``"null"``, ``"<na>"``, ``"<pad>"``).
    - Canonicalizes legal codes (including PST2 8->9 right-zero-padding when
      ``lookup`` or ``code_width=9`` is supplied).
    - Tracks duplicate raw emissions, malformed tokens (e.g. ``TBD``, ``?``,
      ``<UNK>``, bad PST2 syntax), unknown/illegal codes, and structural issues
      separately so raw defective predictions are disallowed from automatic
      acceptance.
    """
    prior_malformed: list[str] = []
    prior_unknown: list[str] = []
    prior_duplicates: list[str] = []
    if isinstance(codes, CanonicalCodeSet):
        if legal_codes is None and lookup is None and code_width is None:
            if slot_capacity is None or codes.slot_count_seen <= int(slot_capacity):
                return codes
            issues_with_cap = tuple(
                dict.fromkeys((*codes.structural_issues, "exceeded_slot_capacity"))
            )
            return CanonicalCodeSet(
                codes=codes.codes,
                ordered_codes=codes.ordered_codes,
                raw_non_empty=codes.raw_non_empty,
                duplicate_codes=codes.duplicate_codes,
                malformed_entries=codes.malformed_entries,
                unknown_codes=codes.unknown_codes,
                structural_issues=issues_with_cap,
                slot_count_seen=codes.slot_count_seen,
            )
        # Re-validate against newly provided constraints while preserving prior diagnostics.
        raw_items: list[object] = list(codes.raw_non_empty)
        prior_issues = list(codes.structural_issues)
        prior_malformed = list(codes.malformed_entries)
        prior_unknown = list(codes.unknown_codes)
        prior_duplicates = list(codes.duplicate_codes)
    elif isinstance(codes, CanonicalTargetResult):
        issues: list[str] = []
        if codes.disposition == "quarantined":
            issues.extend(codes.issues)
        dup_codes: tuple[str, ...] = ()
        if codes.had_duplicates:
            dup_codes = codes.distinct_machine_codes
        ordered = tuple(sorted(codes.distinct_machine_codes))
        return CanonicalCodeSet(
            codes=frozenset(ordered),
            ordered_codes=ordered,
            raw_non_empty=tuple(codes.distinct_machine_codes),
            duplicate_codes=dup_codes,
            malformed_entries=(),
            unknown_codes=(),
            structural_issues=tuple(dict.fromkeys(issues)),
            slot_count_seen=len(codes.distinct_machine_codes),
        )
    elif codes is None or is_missing_raw_value(codes):
        raw_items = []
        prior_issues = []
    elif isinstance(codes, str):
        if sep_value:
            raw_items = codes.split(sep_value)
        else:
            raw_items = [codes]
        prior_issues = []
    elif isinstance(codes, (set, frozenset)):
        raw_items = sorted(codes, key=lambda x: str(x))
        prior_issues = []
    elif isinstance(codes, Iterable):
        raw_items = list(codes)
        prior_issues = []
    else:
        raw_items = [codes]
        prior_issues = []

    pad_set = (
        frozenset(str(p).strip().lower() for p in pad_tokens)
        if pad_tokens is not None
        else DEFAULT_STRUCTURAL_PAD_STRINGS
    )
    legal_set = _normalize_legal_codes(
        legal_codes,
        lookup=lookup,
        code_width=code_width,
        allow_8_to_9_pad=allow_8_to_9_pad,
        allow_shorter_than_8=allow_shorter_than_8,
    )

    valid_codes: set[str] = set()
    raw_non_empty: list[str] = []
    duplicates: list[str] = list(prior_duplicates)
    malformed: list[str] = list(prior_malformed)
    unknown: list[str] = list(prior_unknown)
    structural_issues: list[str] = list(prior_issues)

    seen_non_empty = False
    seen_pad_after_value = False

    for entry in raw_items:
        if is_missing_raw_value(entry):
            if seen_non_empty:
                seen_pad_after_value = True
            continue
        text = str(entry).strip()
        if text.lower() in pad_set:
            if seen_non_empty:
                seen_pad_after_value = True
            continue

        if flag_missing_middle and seen_pad_after_value:
            structural_issues.append("missing_middle")
        seen_non_empty = True
        raw_non_empty.append(text)

        canonical, failure_kind = _canonicalize_single_entry(
            text,
            lookup=lookup,
            legal_set=legal_set,
            code_width=code_width,
            allow_8_to_9_pad=allow_8_to_9_pad,
            allow_shorter_than_8=allow_shorter_than_8,
        )
        if failure_kind == "malformed":
            malformed.append(text)
            continue
        if failure_kind == "unknown":
            unknown.append(text)
            continue
        assert canonical is not None
        if canonical in valid_codes:
            duplicates.append(canonical)
        else:
            valid_codes.add(canonical)

    if slot_capacity is not None and len(raw_non_empty) > int(slot_capacity):
        structural_issues.append("exceeded_slot_capacity")

    ordered_codes = tuple(sorted(valid_codes))
    return CanonicalCodeSet(
        codes=frozenset(ordered_codes),
        ordered_codes=ordered_codes,
        raw_non_empty=tuple(raw_non_empty),
        duplicate_codes=tuple(dict.fromkeys(duplicates)),
        malformed_entries=tuple(malformed),
        unknown_codes=tuple(unknown),
        structural_issues=tuple(dict.fromkeys(structural_issues)),
        slot_count_seen=len(raw_non_empty),
    )


def canonicalize_token_block_sequence(
    tokens: Sequence[int],
    *,
    pad_idx: int,
    nb_blocks: int,
    block_size: int,
    eos_idx: int | None = None,
    bos_idx: int | None = None,
    has_bos: bool = False,
    legal_blocks: Iterable[Sequence[int]] | None = None,
    token_decoder: Callable[[tuple[int, ...]], str] | None = None,
) -> CanonicalCodeSet:
    """Strictly parse a fixed-block token sequence into a ``CanonicalCodeSet``.

    Enforces:
    - All-``pad_idx`` blocks are structural padding and discarded.
    - Once an all-``pad_idx`` block occurs (STOP), any subsequent non-pad block
      is flagged as ``non_pad_after_stop`` (malformed).
    - ``pad_idx`` inside an active block is flagged as ``pad_inside_block``
      (partial block / malformed).
    - Duplicate blocks are tracked in ``duplicate_codes`` and disallowed from
      automatic acceptance.
    - Blocks absent from ``legal_blocks`` (when supplied) are flagged in
      ``unknown_codes``.
    """
    seq = [int(t) for t in tokens]
    offset = 1 if has_bos else 0
    required_len = offset + nb_blocks * block_size
    structural_issues: list[str] = []
    if len(seq) < required_len:
        structural_issues.append("truncated_sequence")

    legal_block_set: frozenset[tuple[int, ...]] | None = None
    if legal_blocks is not None:
        legal_block_set = frozenset(tuple(int(t) for t in blk) for blk in legal_blocks)

    valid_codes: set[str] = set()
    raw_non_empty: list[str] = []
    duplicates: list[str] = []
    malformed: list[str] = []
    unknown: list[str] = []

    seen_stop_pad = False
    for block_idx in range(nb_blocks):
        start = offset + block_idx * block_size
        end = start + block_size
        if start >= len(seq):
            break
        block = tuple(seq[start:end])
        if len(block) < block_size:
            structural_issues.append("partial_block")
            malformed.append(",".join(str(t) for t in block))
            continue

        if all(t == pad_idx for t in block):
            seen_stop_pad = True
            continue

        block_str = (
            token_decoder(block)
            if token_decoder is not None
            else ",".join(str(t) for t in block)
        )
        raw_non_empty.append(block_str)

        if seen_stop_pad:
            structural_issues.append("non_pad_after_stop")

        if pad_idx in block:
            structural_issues.append("pad_inside_block")
            malformed.append(block_str)
            continue

        if bos_idx is not None and bos_idx in block:
            structural_issues.append("bos_inside_block")
            malformed.append(block_str)
            continue

        if eos_idx is not None and all(t == eos_idx for t in block):
            structural_issues.append("eos_block_instead_of_pad")
            malformed.append(block_str)
            continue

        if legal_block_set is not None and block not in legal_block_set:
            unknown.append(block_str)
            continue

        if block_str in valid_codes:
            duplicates.append(block_str)
        else:
            valid_codes.add(block_str)

    ordered = tuple(sorted(valid_codes))
    return CanonicalCodeSet(
        codes=frozenset(ordered),
        ordered_codes=ordered,
        raw_non_empty=tuple(raw_non_empty),
        duplicate_codes=tuple(dict.fromkeys(duplicates)),
        malformed_entries=tuple(malformed),
        unknown_codes=tuple(unknown),
        structural_issues=tuple(dict.fromkeys(structural_issues)),
        slot_count_seen=len(raw_non_empty),
    )


def evaluate_code_set_prediction(
    pred_codes: object,
    true_codes: object,
    *,
    lookup: PST2Lookup | None = None,
    legal_codes: Iterable[object] | None = None,
    code_width: int | None = None,
    allow_8_to_9_pad: bool = True,
    allow_shorter_than_8: bool = False,
    sep_value: str | None = None,
    slot_capacity: int | None = None,
    require_clean: bool = True,
) -> CodeSetEvaluation:
    """Strictly evaluate a predicted code set against a ground-truth code set.

    Guarantees:
    - Order invariance (``B+A == A+B``).
    - Complete set equality (``A`` incomplete, ``A+B+C`` excessive, wrong 5th
      code, and extra 2nd code all fail exact match).
    - Duplicate or malformed raw predictions are tracked separately and
      disallowed from automatic acceptance (``auto_accepted=False``) and, when
      ``require_clean=True`` (default), fail ``exact_set_match``.
    - Explicitly distinguishes ``count_correct_wrong_code`` from
      ``missed_code`` and ``extra_code``.
    """
    pred = canonicalize_code_set(
        pred_codes,
        lookup=lookup,
        legal_codes=legal_codes,
        code_width=code_width,
        allow_8_to_9_pad=allow_8_to_9_pad,
        allow_shorter_than_8=allow_shorter_than_8,
        sep_value=sep_value,
        slot_capacity=slot_capacity,
    )
    true = canonicalize_code_set(
        true_codes,
        lookup=lookup,
        legal_codes=legal_codes,
        code_width=code_width,
        allow_8_to_9_pad=allow_8_to_9_pad,
        allow_shorter_than_8=allow_shorter_than_8,
        sep_value=sep_value,
        slot_capacity=None,  # Never truncate or reject gold sets with >slot_capacity here
    )

    matched = tuple(sorted(pred.codes & true.codes))
    missed = tuple(sorted(true.codes - pred.codes))
    extra = tuple(sorted(pred.codes - true.codes))

    tp = len(matched)
    fn = len(missed)
    fp = len(extra)

    pred_count = len(pred.codes)
    true_count = len(true.codes)
    canonical_equal = pred.codes == true.codes
    auto_accepted = pred.is_auto_acceptable
    exact_match = canonical_equal and (auto_accepted if require_clean else True)

    if pred.has_malformed:
        error_type = "malformed_output"
    elif canonical_equal:
        error_type = "duplicate_output" if pred.has_duplicates else "exact_match"
    elif pred_count == true_count:
        error_type = "count_correct_wrong_code"
    elif pred_count < true_count and not extra:
        error_type = "missed_code"
    elif pred_count > true_count and not missed:
        error_type = "extra_code"
    elif pred_count < true_count:
        error_type = "missed_and_wrong_code"
    else:
        error_type = "extra_and_wrong_code"

    return CodeSetEvaluation(
        pred=pred,
        true=true,
        exact_set_match=exact_match,
        canonical_set_equal=canonical_equal,
        auto_accepted=auto_accepted,
        has_duplicates=pred.has_duplicates,
        has_malformed=pred.has_malformed,
        pred_count=pred_count,
        true_count=true_count,
        raw_pred_count=pred.slot_count_seen,
        tp=tp,
        fp=fp,
        fn=fn,
        matched_codes=matched,
        missed_codes=missed,
        extra_codes=extra,
        duplicate_codes=pred.duplicate_codes,
        malformed_entries=pred.malformed_entries,
        unknown_codes=pred.unknown_codes,
        error_type=error_type,
        is_count_correct=(pred_count == true_count),
        is_count_correct_wrong_code=(
            pred_count == true_count and not canonical_equal and not pred.has_malformed
        ),
        is_missed_code=(fn > 0 and pred_count < true_count and not pred.has_malformed),
        is_extra_code=(fp > 0 and pred_count > true_count and not pred.has_malformed),
        is_false_multiple_on_single=(true_count == 1 and pred_count >= 2),
        is_multi_true=(true_count >= 2),
        is_multi_detected=(true_count >= 2 and pred_count >= 2),
        is_multi_full_recovery=(true_count >= 2 and exact_match),
    )


def strict_exact_set_match(
    pred_codes: object,
    true_codes: object,
    *,
    lookup: PST2Lookup | None = None,
    legal_codes: Iterable[object] | None = None,
    code_width: int | None = None,
    allow_8_to_9_pad: bool = True,
    allow_shorter_than_8: bool = False,
    sep_value: str | None = None,
    slot_capacity: int | None = None,
    require_clean: bool = True,
) -> bool:
    """Return True iff ``pred_codes`` strictly equals ``true_codes`` as a canonical set."""
    return evaluate_code_set_prediction(
        pred_codes,
        true_codes,
        lookup=lookup,
        legal_codes=legal_codes,
        code_width=code_width,
        allow_8_to_9_pad=allow_8_to_9_pad,
        allow_shorter_than_8=allow_shorter_than_8,
        sep_value=sep_value,
        slot_capacity=slot_capacity,
        require_clean=require_clean,
    ).exact_set_match


def _extract_2d_int_rows(arr: Any, *, argmax_if_3d: bool = False) -> tuple[list[list[int]], bool]:
    """Convert torch Tensor / numpy ndarray / nested list into ``(rows, is_torch)``."""
    is_torch_tensor = torch is not None and isinstance(arr, torch.Tensor)
    if is_torch_tensor:
        tensor = arr.detach().cpu()
        if argmax_if_3d and tensor.ndim == 3:
            tensor = torch.argmax(tensor, dim=2)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        return [[int(x) for x in row] for row in tensor.tolist()], True

    if np is not None and isinstance(arr, np.ndarray):
        ndarray = arr
        if argmax_if_3d and ndarray.ndim == 3:
            ndarray = np.argmax(ndarray, axis=2)
        if ndarray.ndim == 1:
            ndarray = ndarray[np.newaxis, :]
        return [[int(x) for x in row] for row in ndarray.tolist()], False

    raw = list(arr)
    if not raw:
        return [], False
    first = raw[0]
    if isinstance(first, (int, float)):
        return [[int(x) for x in raw]], False
    if argmax_if_3d and isinstance(first, Sequence) and first and isinstance(first[0], Sequence):
        rows: list[list[int]] = []
        for row in raw:
            row_ids: list[int] = []
            for step_logits in row:
                best_idx = 0
                best_val = step_logits[0]
                for idx, val in enumerate(step_logits):
                    if val > best_val:
                        best_val = val
                        best_idx = idx
                row_ids.append(best_idx)
            rows.append(row_ids)
        return rows, False
    return [[int(x) for x in row] for row in raw], False


def _extract_bool_mask(valid_mask: Any, expected_len: int) -> list[bool]:
    if valid_mask is None:
        return [True] * expected_len
    if torch is not None and isinstance(valid_mask, torch.Tensor):
        vals = [bool(x) for x in valid_mask.detach().cpu().tolist()]
    elif np is not None and isinstance(valid_mask, np.ndarray):
        vals = [bool(x) for x in valid_mask.tolist()]
    else:
        vals = [bool(x) for x in valid_mask]
    if len(vals) != expected_len:
        raise ValueError(
            f"valid_mask length ({len(vals)}) does not match batch size ({expected_len})."
        )
    return vals


def _one_to_one_block_token_accuracy(
    pred_blocks: Sequence[tuple[int, ...]],
    gold_blocks: Sequence[tuple[int, ...]],
    block_size: int,
) -> float:
    """Compute non-pad 1-to-1 block token accuracy without candidate block reuse."""
    n_pred = len(pred_blocks)
    n_gold = len(gold_blocks)
    denom_blocks = max(n_pred, n_gold)
    if denom_blocks == 0:
        return 1.0

    used_pred: set[int] = set()
    used_gold: set[int] = set()
    matched_tokens = 0

    # First consume exact matches 1-to-1.
    for g_idx, g_blk in enumerate(gold_blocks):
        for p_idx, p_blk in enumerate(pred_blocks):
            if p_idx in used_pred:
                continue
            if p_blk == g_blk:
                used_pred.add(p_idx)
                used_gold.add(g_idx)
                matched_tokens += block_size
                break

    # Greedily match remaining blocks 1-to-1 by token overlap.
    rem_gold = [g_idx for g_idx in range(n_gold) if g_idx not in used_gold]
    rem_pred = [p_idx for p_idx in range(n_pred) if p_idx not in used_pred]
    if rem_gold and rem_pred:
        pairs: list[tuple[int, int, int]] = []
        for g_idx in rem_gold:
            g_blk = gold_blocks[g_idx]
            for p_idx in rem_pred:
                p_blk = pred_blocks[p_idx]
                overlap = sum(1 for a, b in zip(p_blk, g_blk) if a == b)
                pairs.append((overlap, g_idx, p_idx))
        pairs.sort(key=lambda item: item[0], reverse=True)
        for overlap, g_idx, p_idx in pairs:
            if g_idx in used_gold or p_idx in used_pred:
                continue
            used_gold.add(g_idx)
            used_pred.add(p_idx)
            matched_tokens += overlap

    return matched_tokens / float(denom_blocks * block_size)


def _extract_nonpad_blocks(
    tokens: Sequence[int],
    *,
    pad_idx: int,
    nb_blocks: int,
    block_size: int,
    has_bos: bool = False,
) -> list[tuple[int, ...]]:
    offset = 1 if has_bos else 0
    blocks: list[tuple[int, ...]] = []
    for block_idx in range(nb_blocks):
        start = offset + block_idx * block_size
        end = start + block_size
        if end > len(tokens):
            break
        block = tuple(int(t) for t in tokens[start:end])
        if all(t == pad_idx for t in block):
            continue
        blocks.append(block)
    return blocks


def strict_order_invariant_accuracy(
    output: Any,
    target: Any,
    pad_idx: int,
    nb_blocks: int = 5,
    block_size: int = 5,
    *,
    eos_idx: int | None = None,
    bos_idx: int | None = None,
    legal_blocks: Iterable[Sequence[int]] | None = None,
    valid_mask: Any = None,
    has_bos: bool = False,
    return_details: bool = False,
) -> tuple[Any, Any] | StrictBatchAccuracyResult:
    """Strict order-invariant block-set accuracy (Package C2).

    Unlike legacy ``order_invariant_accuracy``, this function:
    - Discards structural all-``pad_idx`` padding blocks (never inflating token
      accuracy with padding).
    - Never reuses one candidate block to satisfy two gold blocks.
    - Rejects extra blocks, missed blocks, wrong blocks in any slot (including
      the 5th slot or an extra 2nd slot), duplicate blocks, partial blocks with
      internal ``pad_idx``, non-pad blocks emitted after stopping, and illegal
      blocks (when ``legal_blocks`` is supplied).
    - Excludes padded DDP rows where ``valid_mask[i]`` is False.

    Works on PyTorch tensors, NumPy arrays, and nested Python lists.
    """
    pred_rows, is_torch_out = _extract_2d_int_rows(output, argmax_if_3d=True)
    gold_rows, _ = _extract_2d_int_rows(target, argmax_if_3d=False)
    if len(pred_rows) != len(gold_rows):
        raise ValueError(
            f"output batch size ({len(pred_rows)}) != target batch size ({len(gold_rows)})."
        )
    mask = _extract_bool_mask(valid_mask, len(pred_rows))

    exact_matches = 0
    total_valid = 0
    token_acc_sum = 0.0
    duplicate_count = 0
    malformed_count = 0
    count_correct_wrong_code_count = 0
    missed_code_count = 0
    extra_code_count = 0
    per_row_results: list[CodeSetEvaluation] = []

    for pred_seq, gold_seq, is_valid in zip(pred_rows, gold_rows, mask):
        if not is_valid:
            continue
        total_valid += 1

        pred_set = canonicalize_token_block_sequence(
            pred_seq,
            pad_idx=pad_idx,
            nb_blocks=nb_blocks,
            block_size=block_size,
            eos_idx=eos_idx,
            bos_idx=bos_idx,
            has_bos=has_bos,
            legal_blocks=legal_blocks,
        )
        gold_set = canonicalize_token_block_sequence(
            gold_seq,
            pad_idx=pad_idx,
            nb_blocks=nb_blocks,
            block_size=block_size,
            eos_idx=eos_idx,
            bos_idx=bos_idx,
            has_bos=has_bos,
            legal_blocks=None,
        )
        row_eval = evaluate_code_set_prediction(pred_set, gold_set, require_clean=True)
        per_row_results.append(row_eval)

        if row_eval.exact_set_match:
            exact_matches += 1
        if row_eval.has_duplicates:
            duplicate_count += 1
        if row_eval.has_malformed:
            malformed_count += 1
        if row_eval.is_count_correct_wrong_code:
            count_correct_wrong_code_count += 1
        if row_eval.is_missed_code:
            missed_code_count += 1
        if row_eval.is_extra_code:
            extra_code_count += 1

        pred_nonpad = _extract_nonpad_blocks(
            pred_seq,
            pad_idx=pad_idx,
            nb_blocks=nb_blocks,
            block_size=block_size,
            has_bos=has_bos,
        )
        gold_nonpad = _extract_nonpad_blocks(
            gold_seq,
            pad_idx=pad_idx,
            nb_blocks=nb_blocks,
            block_size=block_size,
            has_bos=has_bos,
        )
        token_acc_sum += _one_to_one_block_token_accuracy(
            pred_nonpad, gold_nonpad, block_size
        )

    seq_acc_val = 100.0 * exact_matches / total_valid if total_valid > 0 else 0.0
    token_acc_val = 100.0 * token_acc_sum / total_valid if total_valid > 0 else 0.0

    if return_details:
        return StrictBatchAccuracyResult(
            seq_acc=seq_acc_val,
            token_acc=token_acc_val,
            exact_matches=exact_matches,
            total_valid=total_valid,
            duplicate_count=duplicate_count,
            malformed_count=malformed_count,
            count_correct_wrong_code_count=count_correct_wrong_code_count,
            missed_code_count=missed_code_count,
            extra_code_count=extra_code_count,
            per_row_results=tuple(per_row_results),
        )

    if is_torch_out and torch is not None:
        return (
            torch.tensor(seq_acc_val, dtype=torch.float64),
            torch.tensor(token_acc_val, dtype=torch.float64),
        )
    return seq_acc_val, token_acc_val


def seq2seq_sequence_accuracy(
        output: Tensor,
        target: Tensor,
        pad_idx: int,
        ) -> tuple[Tensor, Tensor]:
    """
    Calculate the sequence and token accuracies of a seq2seq-style output and
    target. In both calculations, all indexes of `target` that correspond to
    padding are omitted from the calculations. Note that the token accuracy
    weighs longer sequences higher (proportional to length). However, as this
    function is likely called on batches (rather than entire data set), this
    will only be true in a batch-wise sense and the final token accuracy will
    weigh observations proportional to their length within batches but
    uniformly across batches.

    Parameters
    ----------
    output : Tensor
        [B, SeqLen, Features]-shaped model output.
    target : Tensor
        [B, SeqLen]-shaped targets.
    pad_idx : int
        Which index used to represent padding.

    Returns
    -------
    (Tensor, Tensor)
        1-element tensors with the sequence and token accuracy, respectively.

    """
    if torch is None:
        raise ImportError("seq2seq_sequence_accuracy requires PyTorch.")

    max_index = torch.argmax(output, dim=2).detach().cpu()  # pylint: disable=E1101
    _target = target.clone()  # To allow in-place operations to not change input

    # Padded elements should not be accounted for in calculation; set to -1 to
    # ensure they match, allowing the calculation of sequence accuracy used
    target_padding_mask = (_target == pad_idx)
    max_index[target_padding_mask] = -1
    _target[target_padding_mask] = -1

    is_eq = max_index == _target.detach().cpu()
    seq_acc = 100 * is_eq.all(axis=1).float().mean()

    # When calculating token accuracy, make sure not to inflate with the padded
    # values; hence remove those from both numerator and enumerator
    token_acc = 100 * (is_eq.float().sum() - target_padding_mask.sum()) / (~target_padding_mask).sum()

    return seq_acc, token_acc


def _get_best_block_hits(
        max_index: Tensor,  # [BATCH_SIZE, SEQ-LEN]
        target_block: Tensor,  # [BATCH_SIZE, BLOCK-LEN]
        nb_blocks: int,
        block_size: int,
) -> Tensor:
    hits = []

    for candidate_block in range(nb_blocks):
        candidate_start_idx = candidate_block * block_size
        candidate_end_idx = candidate_start_idx + block_size

        mask = max_index[:, candidate_start_idx:candidate_end_idx] == target_block
        score = mask.double().mean(axis=1, keepdims=True)

        hits.append(score)

    hits = torch.concat(hits, axis=1)
    hits, _ = hits.max(axis=1, keepdims=True)

    return hits


def order_invariant_accuracy(
        output: Tensor,
        target: Tensor,
        pad_idx: int,
        nb_blocks: int = 5,
        block_size: int = 5,
        *,
        strict: bool = False,
        eos_idx: int | None = None,
        bos_idx: int | None = None,
        legal_blocks: Iterable[Sequence[int]] | None = None,
        valid_mask: Any = None,
        has_bos: bool = False,
) -> tuple[Any, Any]:
    """Order-invariant block accuracy.

    Preserves legacy behavior by default (``strict=False``) for backward
    compatibility with existing callers. Pass ``strict=True`` (or call
    ``strict_order_invariant_accuracy`` directly) for strict Package C2
    canonical set equality without candidate reuse, padding inflation, or
    accepted duplicates/extra codes.
    """
    if strict:
        res = strict_order_invariant_accuracy(
            output=output,
            target=target,
            pad_idx=pad_idx,
            nb_blocks=nb_blocks,
            block_size=block_size,
            eos_idx=eos_idx,
            bos_idx=bos_idx,
            legal_blocks=legal_blocks,
            valid_mask=valid_mask,
            has_bos=has_bos,
            return_details=False,
        )
        assert isinstance(res, tuple)
        return res

    if torch is None:
        raise ImportError(
            "Legacy order_invariant_accuracy(strict=False) requires PyTorch; "
            "pass strict=True or use strict_order_invariant_accuracy for pure-Python inputs."
        )

    max_index = torch.argmax(output, dim=2).detach().cpu()
    _target = target.detach().cpu()

    hits = []

    for target_block in range(nb_blocks):
        start_idx = target_block * block_size
        end_idx = start_idx + block_size

        block_hits = _get_best_block_hits(
            max_index=max_index,
            target_block=_target[:, start_idx:end_idx],
            nb_blocks=nb_blocks,
            block_size=block_size,
        )
        hits.append(block_hits)

    hits = torch.concat(hits, axis=1)

    # Each block has same size, hence we can directly average over all
    # rows and blocks at once
    token_acc = 100 * hits.mean()

    # Sequence classified as correct if each target block have a 100%
    # match with some candidate block
    seq_acc = 100 * (hits == 1.0).all(axis=1).double().mean()

    return seq_acc, token_acc
