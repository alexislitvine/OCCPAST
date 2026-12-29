"""Comprehensive PST2 evaluation metrics, distributed aggregation, and N4 reporting.

Implements Packages C3, C4, and N4 in OCCPAST while preserving the legacy
``EvalEngine`` class for backward compatibility:
- Pure-Python importable without ``torch``, ``pandas``, or ``scipy``.
- ``DistributedMetricAccumulator``: sums numerators, denominators, TP/FP/FN,
  per-code counts, count-confusion matrices, weighted losses, aggregate
  occupation shares, distinct-title aggregates, N4 counts, and errors across
  ranks BEFORE computing ratios.
- Validity mask support to exclude DDP padded validation copies.
- Common ordered set of language keys across ranks (including zeros for
  languages absent on a given rank).
- Strict separation of human core judgments vs inherited translations,
  row-weighted vs distinct-title metrics, end-to-end vs eligible denominators,
  and real-data vs stress-test N4 metrics with Wilson confidence intervals and
  false-rejection budget gating.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import importlib.util
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence
import unicodedata

try:
    import torch
    import torch.distributed as dist
except ImportError:  # pragma: no cover - pure-Python environment without torch
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]

from .input_profiles import is_missing_raw_value, normalize_language_tag
from .pst2_lookup import (
    CANONICAL_PST2_SLOT_CAPACITY,
    HARD_MAX_PREDICTED_CODES,
    PST2Lookup,
    validate_slot_capacity,
)


def _load_utils_metrics_module():
    """Import ``histocc.utils.metrics`` cleanly even if ``histocc.utils.__init__`` needs torch."""
    try:
        from .utils import metrics as metrics_mod

        return metrics_mod
    except ImportError:
        cached = sys.modules.get("_histocc_utils_metrics_standalone")
        if cached is not None:
            return cached
        metrics_path = Path(__file__).resolve().parent / "utils" / "metrics.py"
        spec = importlib.util.spec_from_file_location(
            "_histocc_utils_metrics_standalone",
            metrics_path,
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load metrics module from {metrics_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["_histocc_utils_metrics_standalone"] = module
        spec.loader.exec_module(module)
        return module


_metrics_mod = _load_utils_metrics_module()

Averager = _metrics_mod.Averager
CanonicalCodeSet = _metrics_mod.CanonicalCodeSet
CodeSetEvaluation = _metrics_mod.CodeSetEvaluation
StrictBatchAccuracyResult = _metrics_mod.StrictBatchAccuracyResult
canonicalize_code_set = _metrics_mod.canonicalize_code_set
canonicalize_token_block_sequence = _metrics_mod.canonicalize_token_block_sequence
evaluate_code_set_prediction = _metrics_mod.evaluate_code_set_prediction
strict_exact_set_match = _metrics_mod.strict_exact_set_match
strict_order_invariant_accuracy = _metrics_mod.strict_order_invariant_accuracy


# ---------------------------------------------------------------------------
# Pure-Python statistics helpers (Wilson CI, N4 false-rejection budget gate)
# ---------------------------------------------------------------------------

_KNOWN_Z_SCORES: dict[float, float] = {
    0.80: 1.2815515655446004,
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
    0.975: 2.241402727604947,
    0.98: 2.3263478740408408,
    0.99: 2.5758293035489004,
    0.995: 2.807033768343811,
    0.999: 3.2905267314919255,
}


def _inv_standard_normal_cdf(p: float) -> float:
    """Acklam's rational approximation to the inverse standard normal CDF."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must lie in (0, 1), got {p!r}.")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    )


def z_score_for_confidence(confidence: float = 0.95) -> float:
    """Return the two-sided normal z-score for ``confidence`` in ``(0, 1)``."""
    conf = float(confidence)
    if not (0.0 < conf < 1.0):
        raise ValueError(f"confidence must lie in (0, 1), got {confidence!r}.")
    if conf in _KNOWN_Z_SCORES:
        return _KNOWN_Z_SCORES[conf]
    return _inv_standard_normal_cdf(0.5 + conf / 2.0)


@dataclass(frozen=True)
class WilsonInterval:
    """Wilson score confidence interval for a binomial proportion."""

    successes: int
    total: int
    rate: float
    lower: float
    upper: float
    confidence: float
    z: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "successes": self.successes,
            "total": self.total,
            "rate": self.rate,
            "lower": self.lower,
            "upper": self.upper,
            "confidence": self.confidence,
            "z": self.z,
        }


def wilson_confidence_interval(
    successes: int,
    total: int,
    *,
    confidence: float = 0.95,
    z: float | None = None,
) -> WilsonInterval:
    """Compute a Wilson score confidence interval in pure Python.

    For ``total == 0`` (no evidence), returns ``rate=0.0, lower=0.0, upper=1.0``
    so sparse-evidence checks never pass an upper-bound risk gate by accident.
    """
    k = int(successes)
    n = int(total)
    if n < 0 or k < 0 or k > n:
        raise ValueError(
            f"Invalid binomial counts: successes={successes}, total={total}."
        )
    z_val = z_score_for_confidence(confidence) if z is None else float(z)
    if z_val < 0.0:
        raise ValueError(f"z-score must be non-negative, got {z_val!r}.")

    if n == 0:
        return WilsonInterval(
            successes=0,
            total=0,
            rate=0.0,
            lower=0.0,
            upper=1.0,
            confidence=float(confidence),
            z=z_val,
        )

    p_hat = k / float(n)
    z2 = z_val * z_val
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    margin = (z_val / denom) * math.sqrt(
        max(0.0, (p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))
    )
    lower = 0.0 if k == 0 else max(0.0, center - margin)
    upper = 1.0 if k == n else min(1.0, center + margin)
    return WilsonInterval(
        successes=k,
        total=n,
        rate=p_hat,
        lower=lower,
        upper=upper,
        confidence=float(confidence),
        z=z_val,
    )


@dataclass(frozen=True)
class N4BudgetDecision:
    """Gate decision for activating automated N4 no-signal rejection."""

    passed: bool
    recommended_mode: str  # "active_auto_reject" | "review_only"
    false_rejection_ci: WilsonInterval
    max_false_rejection_rate: float
    min_usable_support: int
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "recommended_mode": self.recommended_mode,
            "false_rejection_ci": self.false_rejection_ci.to_dict(),
            "max_false_rejection_rate": self.max_false_rejection_rate,
            "min_usable_support": self.min_usable_support,
            "reasons": list(self.reasons),
        }


def check_n4_false_rejection_budget(
    false_rejections: int,
    usable_total: int,
    *,
    max_false_rejection_rate: float = 0.005,
    min_usable_support: int = 100,
    confidence: float = 0.95,
) -> N4BudgetDecision:
    """Evaluate the N4 false-rejection upper-confidence-bound gate.

    Keeps ``review_only`` mode whenever evidence is sparse
    (``usable_total < min_usable_support``) or the Wilson upper confidence
    bound exceeds ``max_false_rejection_rate``.
    """
    ci = wilson_confidence_interval(
        false_rejections,
        usable_total,
        confidence=confidence,
    )
    reasons: list[str] = []
    if usable_total < min_usable_support:
        reasons.append("sparse_evidence")
    if ci.upper > max_false_rejection_rate:
        reasons.append("upper_ci_exceeds_budget")

    passed = len(reasons) == 0
    return N4BudgetDecision(
        passed=passed,
        recommended_mode="active_auto_reject" if passed else "review_only",
        false_rejection_ci=ci,
        max_false_rejection_rate=float(max_false_rejection_rate),
        min_usable_support=int(min_usable_support),
        reasons=tuple(reasons),
    )


# ---------------------------------------------------------------------------
# Metadata normalization & stratification helpers
# ---------------------------------------------------------------------------

DISPOSITION_ELIGIBLE = "eligible"
DISPOSITION_OVERFLOW = "overflow"
DISPOSITION_ROUTED_MISSING = "routed_missing"
DISPOSITION_ROUTED_NEEDS_CONTEXT = "routed_needs_context"
DISPOSITION_ROUTED_NO_SIGNAL = "routed_no_signal"
DISPOSITION_ROUTED_REVIEW = "routed_needs_review"
DISPOSITION_ABSTAINED = "abstained"
DISPOSITION_QUARANTINED = "quarantined"

_DISPOSITION_ALIASES: dict[str, str] = {
    "eligible": DISPOSITION_ELIGIBLE,
    "decoded": DISPOSITION_ELIGIBLE,
    "overflow": DISPOSITION_OVERFLOW,
    "unresolved_overflow": DISPOSITION_OVERFLOW,
    "missing": DISPOSITION_ROUTED_MISSING,
    "routed_missing": DISPOSITION_ROUTED_MISSING,
    "needs_context": DISPOSITION_ROUTED_NEEDS_CONTEXT,
    "routed_needs_context": DISPOSITION_ROUTED_NEEDS_CONTEXT,
    "no_signal": DISPOSITION_ROUTED_NO_SIGNAL,
    "routed_no_signal": DISPOSITION_ROUTED_NO_SIGNAL,
    "needs_review": DISPOSITION_ROUTED_REVIEW,
    "routed_needs_review": DISPOSITION_ROUTED_REVIEW,
    "abstained": DISPOSITION_ABSTAINED,
    "quarantined": DISPOSITION_QUARANTINED,
}

ALL_DISPOSITIONS: tuple[str, ...] = (
    DISPOSITION_ELIGIBLE,
    DISPOSITION_OVERFLOW,
    DISPOSITION_ROUTED_MISSING,
    DISPOSITION_ROUTED_NEEDS_CONTEXT,
    DISPOSITION_ROUTED_NO_SIGNAL,
    DISPOSITION_ROUTED_REVIEW,
    DISPOSITION_ABSTAINED,
    DISPOSITION_QUARANTINED,
)

_ORIGIN_CORE_ALIASES = frozenset(
    {"core", "human_core", "core_human", "original_core", "original", "human"}
)
_ORIGIN_TRANSLATION_ALIASES = frozenset(
    {
        "translation",
        "translations",
        "inherited_translation",
        "translated",
        "inherited",
    }
)
_NULL_PERIOD_VALUES = frozenset({"", "na", "nan", "none", "null", "unknown", "<na>"})


def text_has_punctuation(text: object) -> bool:
    """Return True if ``text`` contains any Unicode punctuation char (category ``P*``)."""
    if is_missing_raw_value(text):
        return False
    return any(unicodedata.category(ch).startswith("P") for ch in str(text))


has_unicode_punctuation = text_has_punctuation


def detect_script_family(text: object) -> str:
    """Classify the primary writing-script family of an occupation string."""
    if is_missing_raw_value(text):
        return "Unknown"
    raw = str(text)
    if not raw.strip():
        return "Unknown"

    scripts: set[str] = set()
    for ch in raw:
        if not unicodedata.category(ch).startswith("L"):
            continue
        codepoint = ord(ch)
        if 0x3040 <= codepoint <= 0x30FF or 0x31F0 <= codepoint <= 0x31FF:
            scripts.add("Japanese")
        elif (
            0x4E00 <= codepoint <= 0x9FFF
            or 0x3400 <= codepoint <= 0x4DBF
            or 0xF900 <= codepoint <= 0xFAFF
        ):
            scripts.add("Han")
        elif 0x0400 <= codepoint <= 0x052F:
            scripts.add("Cyrillic")
        elif 0x0600 <= codepoint <= 0x06FF or 0x0750 <= codepoint <= 0x077F:
            scripts.add("Arabic")
        else:
            name = unicodedata.name(ch, "")
            if "LATIN" in name:
                scripts.add("Latin")
            elif "CYRILLIC" in name:
                scripts.add("Cyrillic")
            elif "ARABIC" in name:
                scripts.add("Arabic")
            elif "CJK" in name or "IDEOGRAPH" in name:
                scripts.add("Han")
            elif "HIRAGANA" in name or "KATAKANA" in name:
                scripts.add("Japanese")
            elif "GREEK" in name:
                scripts.add("Greek")
            else:
                scripts.add("Other")

    if not scripts:
        return "NonLetter"
    if scripts == {"Japanese", "Han"}:
        return "Japanese"
    if len(scripts) == 1:
        return next(iter(scripts))
    return "Mixed"


def normalize_origin_label(origin: object) -> str:
    """Normalize provenance origin while strictly separating core vs inherited translations."""
    if is_missing_raw_value(origin):
        return "unknown"
    text = str(origin).strip().lower()
    if not text:
        return "unknown"
    if text in _ORIGIN_CORE_ALIASES:
        return "core"
    if text in _ORIGIN_TRANSLATION_ALIASES:
        return "inherited_translation"
    return text


def normalize_period_label(period: object) -> str | None:
    """Return a clean period label or ``None`` for missing/placeholder values like ``'NA'``."""
    if is_missing_raw_value(period):
        return None
    text = str(period).strip()
    if text.lower() in _NULL_PERIOD_VALUES:
        return None
    return text


def make_distinct_title_key(
    *,
    lang: str,
    raw_text: object = None,
    normalized_text: object = None,
    title_key: object = None,
    record_id: str | None = None,
    fallback_index: int | None = None,
) -> str:
    """Build a deterministic string key for distinct-title deduplication across ranks."""
    if title_key is not None and not is_missing_raw_value(title_key):
        if isinstance(title_key, tuple):
            return "\t".join(str(x) for x in title_key)
        return str(title_key)

    text_part: str | None = None
    if normalized_text is not None and not is_missing_raw_value(normalized_text):
        text_part = " ".join(unicodedata.normalize("NFC", str(normalized_text)).split())
    elif raw_text is not None and not is_missing_raw_value(raw_text):
        text_part = " ".join(unicodedata.normalize("NFC", str(raw_text)).split())

    if text_part is not None:
        return f"{lang}\t{text_part}"
    if record_id is not None:
        return f"{lang}\t__record__:{record_id}"
    return f"{lang}\t__row__:{fallback_index if fallback_index is not None else 0}"


def _safe_div(num: float, denom: float) -> float:
    return float(num) / float(denom) if denom > 0 else 0.0


def _compute_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return precision, recall, f1


# ---------------------------------------------------------------------------
# EvalRecord & Additive Counter Monoids
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvalRecord:
    """Single row input for ``DistributedMetricAccumulator``."""

    pred_codes: Any = ()
    true_codes: Any = ()
    record_id: str | None = None
    raw_text: str | None = None
    normalized_text: str | None = None
    valid: bool = True
    row_status: str = "eligible"
    is_overflow: bool = False
    input_status: str | None = None
    route: str | None = None
    abstained: bool = False
    routed_for_review: bool = False
    lookup_failed: bool = False
    is_invalid_output: bool | None = None
    is_duplicate_output: bool | None = None
    auto_accepted: bool | None = None
    lang: str = "unk"
    source: str = "unknown"
    origin: str = "unknown"
    is_rollup: bool | None = None
    has_punctuation: bool | None = None
    is_rare_label: bool | None = None
    title_novelty: str | None = None
    period: str | None = None
    title_key: Any = None
    gold_signal_label: str | None = None
    pred_signal_decision: str | None = None
    emitted_no_signal_singleton: bool = False
    script: str | None = None
    is_short_title: bool | None = None
    is_status_term: bool | None = None
    status_label: str | None = None
    noise_family: str | None = None
    is_stress_test: bool = False
    is_truncated: bool = False
    hit_slot_cap: bool = False
    loss: float | None = None
    loss_linear: float | None = None
    loss_seq2seq: float | None = None
    loss_weight: float = 1.0
    extra_losses: Mapping[str, float] | None = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "EvalRecord":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        # Accept common field aliases gracefully without mutating caller mappings.
        if "record_id" not in filtered:
            for alias in ("row_id", "RowID"):
                if alias in data and data[alias] is not None:
                    filtered["record_id"] = str(data[alias])
                    break
        if "true_codes" not in filtered and "gold_codes" in data:
            filtered["true_codes"] = data["gold_codes"]
        if "valid" not in filtered and "is_valid" in data and data["is_valid"] is not None:
            filtered["valid"] = bool(data["is_valid"])
        if "row_status" not in filtered and "row_disposition" in data and data["row_disposition"] is not None:
            filtered["row_status"] = str(data["row_disposition"])
        if "abstained" not in filtered and "is_abstained" in data and data["is_abstained"] is not None:
            filtered["abstained"] = bool(data["is_abstained"])
        if "routed_for_review" not in filtered and "needs_review" in data and data["needs_review"] is not None:
            filtered["routed_for_review"] = bool(data["needs_review"])
        if "is_rollup" not in filtered and "rollup" in data:
            filtered["is_rollup"] = data["rollup"]
        if "is_rare_label" not in filtered and "rare_label" in data:
            filtered["is_rare_label"] = data["rare_label"]
        if "gold_signal_label" not in filtered and data.get("true_is_no_signal") is not None:
            filtered["gold_signal_label"] = (
                "no_signal" if bool(data["true_is_no_signal"]) else "usable"
            )
        if "pred_signal_decision" not in filtered and data.get("pred_is_no_signal") is not None:
            filtered["pred_signal_decision"] = (
                "auto_reject" if bool(data["pred_is_no_signal"]) else "decode"
            )
        if "status_label" not in filtered and "is_status_term" not in filtered and data.get("status_flag") is not None:
            sf = data["status_flag"]
            if isinstance(sf, bool):
                filtered["is_status_term"] = sf
            else:
                filtered["status_label"] = str(sf)
        return cls(**filtered)


@dataclass
class _SliceCounters:
    """Strictly additive metric counters for one slice (merges across ranks cleanly)."""

    total_rows: int = 0
    eligible_rows: int = 0
    overflow_rows: int = 0
    routed_missing_rows: int = 0
    routed_needs_context_rows: int = 0
    routed_no_signal_rows: int = 0
    routed_needs_review_rows: int = 0
    abstained_rows: int = 0
    quarantined_rows: int = 0

    exact_set_matches_end_to_end: int = 0
    exact_set_matches_eligible: int = 0
    canonical_set_equal_eligible: int = 0
    auto_accepted_rows: int = 0
    auto_accepted_exact_matches: int = 0

    tp: int = 0
    fp: int = 0
    fn: int = 0
    e2e_tp: int = 0
    e2e_fp: int = 0
    e2e_fn: int = 0

    per_code_tp: dict[str, int] = field(default_factory=dict)
    per_code_fp: dict[str, int] = field(default_factory=dict)
    per_code_fn: dict[str, int] = field(default_factory=dict)
    count_confusion: dict[str, int] = field(default_factory=dict)

    gate_counts: Counter = field(default_factory=Counter)
    single_true_rows: int = 0
    single_exact_matches: int = 0
    false_multiple_on_singles: int = 0
    multi_true_rows: int = 0
    multi_detected_rows: int = 0
    multi_full_recovery_rows: int = 0
    multi_tp: int = 0
    multi_fp: int = 0
    multi_fn: int = 0
    predicted_code_count_counts: dict[str, int] = field(default_factory=dict)
    exceeded_hard_max_codes_rows: int = 0

    duplicate_output_rows: int = 0
    malformed_output_rows: int = 0
    invalid_output_rows: int = 0
    review_rows: int = 0
    lookup_failure_rows: int = 0
    truncated_rows: int = 0
    hit_slot_cap_rows: int = 0

    count_correct_wrong_code_rows: int = 0
    missed_code_rows: int = 0
    extra_code_rows: int = 0
    missed_and_wrong_code_rows: int = 0
    extra_and_wrong_code_rows: int = 0
    error_type_counts: dict[str, int] = field(default_factory=dict)

    def add_observation(
        self,
        *,
        disposition: str,
        eval_res: CodeSetEvaluation,
        exact_e2e: bool,
        auto_accepted: bool,
        is_duplicate: bool,
        is_malformed: bool,
        is_invalid: bool,
        routed_for_review: bool,
        lookup_failed: bool,
        is_truncated: bool = False,
        hit_slot_cap: bool = False,
    ) -> None:
        self.total_rows += 1

        # These denominators include routed rows. A rejection on a true pair is a miss.
        counts = self.gate_counts
        accepted = (disposition == "eligible" and not
                    (is_invalid or lookup_failed or is_duplicate or routed_for_review))
        n = eval_res.true_count
        multiple = accepted and eval_res.pred_count >= 2
        if n == 1:
            counts["single"] += 1
            counts["fp"] += int(multiple)
        elif n >= 2:
            counts["multi"] += 1
            counts[f"support_{n}"] += 1
            counts[f"exact_{n}"] += int(accepted and eval_res.exact_set_match)
            counts[f"missed_{n}"] += n - (int(eval_res.tp) if accepted else 0)
            counts["tp"] += int(multiple)
            counts["gold_codes"] += n
            counts["correct_codes"] += int(eval_res.tp) if accepted else 0
            counts["exact"] += int(accepted and eval_res.exact_set_match)
            if n == 2:
                counts["double"] += 1
                counts["double_tp"] += int(multiple)
                counts["pair"] += int(accepted and eval_res.exact_set_match)
                counts["collapsed"] += int(accepted and eval_res.pred_count == 1)

        if disposition == "eligible":
            self.eligible_rows += 1
        elif disposition == "overflow":
            self.overflow_rows += 1
        elif disposition == "routed_missing":
            self.routed_missing_rows += 1
        elif disposition == "routed_needs_context":
            self.routed_needs_context_rows += 1
        elif disposition == "routed_no_signal":
            self.routed_no_signal_rows += 1
        elif disposition == "routed_needs_review":
            self.routed_needs_review_rows += 1
        elif disposition == "abstained":
            self.abstained_rows += 1
        elif disposition == "quarantined":
            self.quarantined_rows += 1

        if exact_e2e:
            self.exact_set_matches_end_to_end += 1

        if auto_accepted:
            self.auto_accepted_rows += 1
            if exact_e2e:
                self.auto_accepted_exact_matches += 1

        if is_duplicate:
            self.duplicate_output_rows += 1
        if is_malformed:
            self.malformed_output_rows += 1
        if is_invalid:
            self.invalid_output_rows += 1
        if routed_for_review or disposition == "routed_needs_review":
            self.review_rows += 1
        if lookup_failed:
            self.lookup_failure_rows += 1
        if is_truncated:
            self.truncated_rows += 1
        if hit_slot_cap:
            self.hit_slot_cap_rows += 1

        self.e2e_tp += eval_res.tp
        self.e2e_fp += eval_res.fp
        self.e2e_fn += eval_res.fn

        if disposition == "eligible":
            if eval_res.exact_set_match and not is_invalid and not lookup_failed:
                self.exact_set_matches_eligible += 1
            if eval_res.canonical_set_equal:
                self.canonical_set_equal_eligible += 1

            self.tp += eval_res.tp
            self.fp += eval_res.fp
            self.fn += eval_res.fn

            for code in eval_res.matched_codes:
                self.per_code_tp[code] = self.per_code_tp.get(code, 0) + 1
            for code in eval_res.extra_codes:
                self.per_code_fp[code] = self.per_code_fp.get(code, 0) + 1
            for code in eval_res.missed_codes:
                self.per_code_fn[code] = self.per_code_fn.get(code, 0) + 1

            conf_key = f"{eval_res.true_count}->{eval_res.pred_count}"
            self.count_confusion[conf_key] = self.count_confusion.get(conf_key, 0) + 1
            pred_c_key = str(eval_res.pred_count)
            self.predicted_code_count_counts[pred_c_key] = (
                self.predicted_code_count_counts.get(pred_c_key, 0) + 1
            )
            if eval_res.pred_count > HARD_MAX_PREDICTED_CODES:
                self.exceeded_hard_max_codes_rows += 1

            if eval_res.true_count == 1:
                self.single_true_rows += 1
                if eval_res.exact_set_match and not is_invalid and not lookup_failed:
                    self.single_exact_matches += 1
                if eval_res.is_false_multiple_on_single:
                    self.false_multiple_on_singles += 1
            if eval_res.is_multi_true:
                self.multi_true_rows += 1
                self.multi_tp += eval_res.tp
                self.multi_fp += eval_res.fp
                self.multi_fn += eval_res.fn
                if eval_res.is_multi_detected:
                    self.multi_detected_rows += 1
                if eval_res.is_multi_full_recovery and not is_invalid and not lookup_failed:
                    self.multi_full_recovery_rows += 1

            if eval_res.is_count_correct_wrong_code:
                self.count_correct_wrong_code_rows += 1
            if eval_res.error_type == "missed_code":
                self.missed_code_rows += 1
            elif eval_res.error_type == "extra_code":
                self.extra_code_rows += 1
            elif eval_res.error_type == "missed_and_wrong_code":
                self.missed_and_wrong_code_rows += 1
            elif eval_res.error_type == "extra_and_wrong_code":
                self.extra_and_wrong_code_rows += 1

            self.error_type_counts[eval_res.error_type] = (
                self.error_type_counts.get(eval_res.error_type, 0) + 1
            )

    def merge_in_place(self, other: "_SliceCounters") -> None:
        self.total_rows += other.total_rows
        self.eligible_rows += other.eligible_rows
        self.overflow_rows += other.overflow_rows
        self.routed_missing_rows += other.routed_missing_rows
        self.routed_needs_context_rows += other.routed_needs_context_rows
        self.routed_no_signal_rows += other.routed_no_signal_rows
        self.routed_needs_review_rows += other.routed_needs_review_rows
        self.abstained_rows += other.abstained_rows
        self.quarantined_rows += other.quarantined_rows

        self.exact_set_matches_end_to_end += other.exact_set_matches_end_to_end
        self.exact_set_matches_eligible += other.exact_set_matches_eligible
        self.canonical_set_equal_eligible += other.canonical_set_equal_eligible
        self.auto_accepted_rows += other.auto_accepted_rows
        self.auto_accepted_exact_matches += other.auto_accepted_exact_matches

        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.e2e_tp += other.e2e_tp
        self.e2e_fp += other.e2e_fp
        self.e2e_fn += other.e2e_fn

        for k, v in other.per_code_tp.items():
            self.per_code_tp[k] = self.per_code_tp.get(k, 0) + v
        for k, v in other.per_code_fp.items():
            self.per_code_fp[k] = self.per_code_fp.get(k, 0) + v
        for k, v in other.per_code_fn.items():
            self.per_code_fn[k] = self.per_code_fn.get(k, 0) + v
        for k, v in other.count_confusion.items():
            self.count_confusion[k] = self.count_confusion.get(k, 0) + v

        self.gate_counts.update(other.gate_counts)
        self.single_true_rows += other.single_true_rows
        self.single_exact_matches += other.single_exact_matches
        self.false_multiple_on_singles += other.false_multiple_on_singles
        self.multi_true_rows += other.multi_true_rows
        self.multi_detected_rows += other.multi_detected_rows
        self.multi_full_recovery_rows += other.multi_full_recovery_rows
        self.multi_tp += other.multi_tp
        self.multi_fp += other.multi_fp
        self.multi_fn += other.multi_fn
        for k, v in other.predicted_code_count_counts.items():
            self.predicted_code_count_counts[k] = self.predicted_code_count_counts.get(k, 0) + v
        self.exceeded_hard_max_codes_rows += other.exceeded_hard_max_codes_rows

        self.duplicate_output_rows += other.duplicate_output_rows
        self.malformed_output_rows += other.malformed_output_rows
        self.invalid_output_rows += other.invalid_output_rows
        self.review_rows += other.review_rows
        self.lookup_failure_rows += other.lookup_failure_rows
        self.truncated_rows += other.truncated_rows
        self.hit_slot_cap_rows += other.hit_slot_cap_rows

        self.count_correct_wrong_code_rows += other.count_correct_wrong_code_rows
        self.missed_code_rows += other.missed_code_rows
        self.extra_code_rows += other.extra_code_rows
        self.missed_and_wrong_code_rows += other.missed_and_wrong_code_rows
        self.extra_and_wrong_code_rows += other.extra_and_wrong_code_rows

        for k, v in other.error_type_counts.items():
            self.error_type_counts[k] = self.error_type_counts.get(k, 0) + v

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "eligible_rows": self.eligible_rows,
            "overflow_rows": self.overflow_rows,
            "routed_missing_rows": self.routed_missing_rows,
            "routed_needs_context_rows": self.routed_needs_context_rows,
            "routed_no_signal_rows": self.routed_no_signal_rows,
            "routed_needs_review_rows": self.routed_needs_review_rows,
            "abstained_rows": self.abstained_rows,
            "quarantined_rows": self.quarantined_rows,
            "exact_set_matches_end_to_end": self.exact_set_matches_end_to_end,
            "exact_set_matches_eligible": self.exact_set_matches_eligible,
            "canonical_set_equal_eligible": self.canonical_set_equal_eligible,
            "auto_accepted_rows": self.auto_accepted_rows,
            "auto_accepted_exact_matches": self.auto_accepted_exact_matches,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "e2e_tp": self.e2e_tp,
            "e2e_fp": self.e2e_fp,
            "e2e_fn": self.e2e_fn,
            "per_code_tp": dict(sorted(self.per_code_tp.items())),
            "per_code_fp": dict(sorted(self.per_code_fp.items())),
            "per_code_fn": dict(sorted(self.per_code_fn.items())),
            "count_confusion": dict(sorted(self.count_confusion.items())),
            "gate_counts": dict(self.gate_counts),
            "single_true_rows": self.single_true_rows,
            "single_exact_matches": self.single_exact_matches,
            "false_multiple_on_singles": self.false_multiple_on_singles,
            "multi_true_rows": self.multi_true_rows,
            "multi_detected_rows": self.multi_detected_rows,
            "multi_full_recovery_rows": self.multi_full_recovery_rows,
            "multi_tp": self.multi_tp,
            "multi_fp": self.multi_fp,
            "multi_fn": self.multi_fn,
            "predicted_code_count_counts": dict(sorted(self.predicted_code_count_counts.items())),
            "exceeded_hard_max_codes_rows": self.exceeded_hard_max_codes_rows,
            "duplicate_output_rows": self.duplicate_output_rows,
            "malformed_output_rows": self.malformed_output_rows,
            "invalid_output_rows": self.invalid_output_rows,
            "review_rows": self.review_rows,
            "lookup_failure_rows": self.lookup_failure_rows,
            "truncated_rows": self.truncated_rows,
            "hit_slot_cap_rows": self.hit_slot_cap_rows,
            "count_correct_wrong_code_rows": self.count_correct_wrong_code_rows,
            "missed_code_rows": self.missed_code_rows,
            "extra_code_rows": self.extra_code_rows,
            "missed_and_wrong_code_rows": self.missed_and_wrong_code_rows,
            "extra_and_wrong_code_rows": self.extra_and_wrong_code_rows,
            "error_type_counts": dict(sorted(self.error_type_counts.items())),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "_SliceCounters":
        return cls(
            total_rows=int(state.get("total_rows", 0)),
            eligible_rows=int(state.get("eligible_rows", 0)),
            overflow_rows=int(state.get("overflow_rows", 0)),
            routed_missing_rows=int(state.get("routed_missing_rows", 0)),
            routed_needs_context_rows=int(state.get("routed_needs_context_rows", 0)),
            routed_no_signal_rows=int(state.get("routed_no_signal_rows", 0)),
            routed_needs_review_rows=int(state.get("routed_needs_review_rows", 0)),
            abstained_rows=int(state.get("abstained_rows", 0)),
            quarantined_rows=int(state.get("quarantined_rows", 0)),
            exact_set_matches_end_to_end=int(state.get("exact_set_matches_end_to_end", 0)),
            exact_set_matches_eligible=int(state.get("exact_set_matches_eligible", 0)),
            canonical_set_equal_eligible=int(state.get("canonical_set_equal_eligible", 0)),
            auto_accepted_rows=int(state.get("auto_accepted_rows", 0)),
            auto_accepted_exact_matches=int(state.get("auto_accepted_exact_matches", 0)),
            tp=int(state.get("tp", 0)),
            fp=int(state.get("fp", 0)),
            fn=int(state.get("fn", 0)),
            e2e_tp=int(state.get("e2e_tp", 0)),
            e2e_fp=int(state.get("e2e_fp", 0)),
            e2e_fn=int(state.get("e2e_fn", 0)),
            per_code_tp={str(k): int(v) for k, v in state.get("per_code_tp", {}).items()},
            per_code_fp={str(k): int(v) for k, v in state.get("per_code_fp", {}).items()},
            per_code_fn={str(k): int(v) for k, v in state.get("per_code_fn", {}).items()},
            count_confusion={str(k): int(v) for k, v in state.get("count_confusion", {}).items()},
            gate_counts=Counter(state.get("gate_counts", {})),
            single_true_rows=int(state.get("single_true_rows", 0)),
            single_exact_matches=int(state.get("single_exact_matches", 0)),
            false_multiple_on_singles=int(state.get("false_multiple_on_singles", 0)),
            multi_true_rows=int(state.get("multi_true_rows", 0)),
            multi_detected_rows=int(state.get("multi_detected_rows", 0)),
            multi_full_recovery_rows=int(state.get("multi_full_recovery_rows", 0)),
            multi_tp=int(state.get("multi_tp", 0)),
            multi_fp=int(state.get("multi_fp", 0)),
            multi_fn=int(state.get("multi_fn", 0)),
            predicted_code_count_counts={
                str(k): int(v) for k, v in state.get("predicted_code_count_counts", {}).items()
            },
            exceeded_hard_max_codes_rows=int(state.get("exceeded_hard_max_codes_rows", 0)),
            duplicate_output_rows=int(state.get("duplicate_output_rows", 0)),
            malformed_output_rows=int(state.get("malformed_output_rows", 0)),
            invalid_output_rows=int(state.get("invalid_output_rows", 0)),
            review_rows=int(state.get("review_rows", 0)),
            lookup_failure_rows=int(state.get("lookup_failure_rows", 0)),
            truncated_rows=int(state.get("truncated_rows", 0)),
            hit_slot_cap_rows=int(state.get("hit_slot_cap_rows", 0)),
            count_correct_wrong_code_rows=int(state.get("count_correct_wrong_code_rows", 0)),
            missed_code_rows=int(state.get("missed_code_rows", 0)),
            extra_code_rows=int(state.get("extra_code_rows", 0)),
            missed_and_wrong_code_rows=int(state.get("missed_and_wrong_code_rows", 0)),
            extra_and_wrong_code_rows=int(state.get("extra_and_wrong_code_rows", 0)),
            error_type_counts={str(k): int(v) for k, v in state.get("error_type_counts", {}).items()},
        )

    def gate_summary(self):
        c = self.gate_counts

        def ratio(num, denom):
            return num / denom if denom else None

        return {
            "single": c["single"], "multi": c["multi"], "double": c["double"],
            "precision": ratio(c["tp"], c["tp"] + c["fp"]),
            "recall": ratio(c["tp"], c["multi"]),
            "f1": ratio(2 * c["tp"], c["multi"] + c["tp"] + c["fp"]) if c["multi"] else None,
            "false_multiple": ratio(c["fp"], c["single"]),
            "double_recall": ratio(c["double_tp"], c["double"]),
            "pair_exact": ratio(c["pair"], c["double"]),
            "pair_to_single": ratio(c["collapsed"], c["double"]),
            "code_recall": ratio(c["correct_codes"], c["gold_codes"]),
            "multi_exact": ratio(c["exact"], c["multi"]),
            "by_count": {
                str(n): dict(support=c[f"support_{n}"], missed_codes=c[f"missed_{n}"],
                             exact=ratio(c[f"exact_{n}"], c[f"support_{n}"]))
                for n in range(2, HARD_MAX_PREDICTED_CODES + 1)
            },
        }

    def summarize(self) -> dict[str, Any]:
        micro_p, micro_r, micro_f1 = _compute_prf(self.tp, self.fp, self.fn)
        e2e_micro_p, e2e_micro_r, e2e_micro_f1 = _compute_prf(
            self.e2e_tp, self.e2e_fp, self.e2e_fn
        )

        all_codes = sorted(
            set(self.per_code_tp) | set(self.per_code_fp) | set(self.per_code_fn)
        )
        macro_p_sum = 0.0
        macro_r_sum = 0.0
        macro_f1_sum = 0.0
        gold_code_count = 0
        gold_macro_f1_sum = 0.0
        for code in all_codes:
            c_tp = self.per_code_tp.get(code, 0)
            c_fp = self.per_code_fp.get(code, 0)
            c_fn = self.per_code_fn.get(code, 0)
            cp, cr, cf1 = _compute_prf(c_tp, c_fp, c_fn)
            macro_p_sum += cp
            macro_r_sum += cr
            macro_f1_sum += cf1
            if (c_tp + c_fn) > 0:
                gold_code_count += 1
                gold_macro_f1_sum += cf1

        n_codes = len(all_codes)
        nested_confusion: dict[int, dict[int, int]] = {}
        for key, count in sorted(self.count_confusion.items()):
            true_c_str, pred_c_str = key.split("->", 1)
            true_c = int(true_c_str)
            pred_c = int(pred_c_str)
            nested_confusion.setdefault(true_c, {})[pred_c] = count

        routed_rows = (
            self.routed_missing_rows
            + self.routed_needs_context_rows
            + self.routed_no_signal_rows
            + self.routed_needs_review_rows
        )

        pred_count_counts: dict[str, int] = {
            str(k): int(self.predicted_code_count_counts.get(str(k), 0))
            for k in range(0, HARD_MAX_PREDICTED_CODES + 1)
        }
        for k_str, v_cnt in self.predicted_code_count_counts.items():
            if k_str not in pred_count_counts:
                pred_count_counts[k_str] = int(v_cnt)
        pred_count_shares: dict[str, float] = {
            k_str: _safe_div(v_cnt, self.eligible_rows)
            for k_str, v_cnt in pred_count_counts.items()
        }
        pred_multi_rows = sum(
            v_cnt for k_str, v_cnt in pred_count_counts.items() if int(k_str) >= 2
        )
        multi_p, multi_r, multi_f1 = _compute_prf(self.multi_tp, self.multi_fp, self.multi_fn)
        single_exact_acc = _safe_div(self.single_exact_matches, self.single_true_rows)
        multi_exact_acc = _safe_div(self.multi_full_recovery_rows, self.multi_true_rows)

        return {
            "support": self.total_rows,
            "gate": self.gate_summary(),
            "eligible_support": self.eligible_rows,
            "routed_rows": routed_rows,
            "exact_set_match": _safe_div(
                self.exact_set_matches_eligible, self.eligible_rows
            ),
            "exact_set_match_end_to_end": _safe_div(
                self.exact_set_matches_end_to_end, self.total_rows
            ),
            "canonical_set_equal_eligible": _safe_div(
                self.canonical_set_equal_eligible, self.eligible_rows
            ),
            "accepted_accuracy": _safe_div(
                self.auto_accepted_exact_matches, self.auto_accepted_rows
            ),
            "acceptance_rate": _safe_div(self.auto_accepted_rows, self.total_rows),
            "micro_precision": micro_p,
            "micro_recall": micro_r,
            "micro_f1": micro_f1,
            "end_to_end_micro_precision": e2e_micro_p,
            "end_to_end_micro_recall": e2e_micro_r,
            "end_to_end_micro_f1": e2e_micro_f1,
            "macro_precision": _safe_div(macro_p_sum, n_codes),
            "macro_recall": _safe_div(macro_r_sum, n_codes),
            "macro_f1": _safe_div(macro_f1_sum, n_codes),
            "macro_f1_gold_codes": _safe_div(gold_macro_f1_sum, gold_code_count),
            "macro_num_codes": n_codes,
            "macro_num_gold_codes": gold_code_count,
            "count_confusion": dict(sorted(self.count_confusion.items())),
            "count_confusion_matrix": nested_confusion,
            "predicted_code_count_distribution": {
                "counts": pred_count_counts,
                "shares": pred_count_shares,
                "predicted_multi_rows": pred_multi_rows,
                "predicted_multi_share": _safe_div(pred_multi_rows, self.eligible_rows),
            },
            "single_true_support": self.single_true_rows,
            "single_target_exact_set_accuracy": single_exact_acc,
            "false_multiple_rate_on_singles": _safe_div(
                self.false_multiple_on_singles, self.single_true_rows
            ),
            "multi_true_support": self.multi_true_rows,
            "multiple_detection_recall": _safe_div(
                self.multi_detected_rows, self.multi_true_rows
            ),
            "multi_full_recovery_rate": multi_exact_acc,
            "multi_target_exact_set_accuracy": multi_exact_acc,
            "multi_target_recall": multi_r,
            "multi_target_precision": multi_p,
            "multi_target_f1": multi_f1,
            "exceeded_hard_max_codes_rows": self.exceeded_hard_max_codes_rows,
            "duplicate_output_rate": _safe_div(
                self.duplicate_output_rows, self.eligible_rows
            ),
            "duplicate_output_rate_end_to_end": _safe_div(
                self.duplicate_output_rows, self.total_rows
            ),
            "malformed_output_rate": _safe_div(
                self.malformed_output_rows, self.total_rows
            ),
            "invalid_output_rate": _safe_div(self.invalid_output_rows, self.total_rows),
            "review_rate": _safe_div(self.review_rows, self.total_rows),
            "lookup_failure_rate": _safe_div(self.lookup_failure_rows, self.total_rows),
            "truncated_rate": _safe_div(self.truncated_rows, self.total_rows),
            "hit_slot_cap_rate": _safe_div(self.hit_slot_cap_rows, self.eligible_rows),
            "counts": {
                "total_rows": self.total_rows,
                "eligible_rows": self.eligible_rows,
                "routed_rows": routed_rows,
                "exact_set_matches_eligible": self.exact_set_matches_eligible,
                "exact_set_matches_end_to_end": self.exact_set_matches_end_to_end,
                "auto_accepted_rows": self.auto_accepted_rows,
                "auto_accepted_exact_matches": self.auto_accepted_exact_matches,
                "tp": self.tp,
                "fp": self.fp,
                "fn": self.fn,
                "e2e_tp": self.e2e_tp,
                "e2e_fp": self.e2e_fp,
                "e2e_fn": self.e2e_fn,
                "single_true_rows": self.single_true_rows,
                "false_multiple_on_singles": self.false_multiple_on_singles,
                "multi_true_rows": self.multi_true_rows,
                "multi_detected_rows": self.multi_detected_rows,
                "multi_full_recovery_rows": self.multi_full_recovery_rows,
                "duplicate_output_rows": self.duplicate_output_rows,
                "malformed_output_rows": self.malformed_output_rows,
                "invalid_output_rows": self.invalid_output_rows,
                "review_rows": self.review_rows,
                "lookup_failure_rows": self.lookup_failure_rows,
                "truncated_rows": self.truncated_rows,
                "hit_slot_cap_rows": self.hit_slot_cap_rows,
            },
            "dispositions": {
                "eligible": self.eligible_rows,
                "overflow": self.overflow_rows,
                "routed_missing": self.routed_missing_rows,
                "routed_needs_context": self.routed_needs_context_rows,
                "routed_no_signal": self.routed_no_signal_rows,
                "routed_needs_review": self.routed_needs_review_rows,
                "abstained": self.abstained_rows,
                "quarantined": self.quarantined_rows,
            },
            "error_breakdown": {
                "count_correct_wrong_code": self.count_correct_wrong_code_rows,
                "missed_code": self.missed_code_rows,
                "extra_code": self.extra_code_rows,
                "missed_and_wrong_code": self.missed_and_wrong_code_rows,
                "extra_and_wrong_code": self.extra_and_wrong_code_rows,
                "by_type": dict(sorted(self.error_type_counts.items())),
            },
        }


@dataclass
class _TitleAggregate:
    """Additive per-distinct-title aggregate (merges cleanly across ranks)."""

    lang: str = "unk"
    row_count: int = 0
    eligible_row_count: int = 0
    exact_e2e_count: int = 0
    exact_eligible_count: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def merge_in_place(self, other: "_TitleAggregate") -> None:
        self.row_count += other.row_count
        self.eligible_row_count += other.eligible_row_count
        self.exact_e2e_count += other.exact_e2e_count
        self.exact_eligible_count += other.exact_eligible_count
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "lang": self.lang,
            "row_count": self.row_count,
            "eligible_row_count": self.eligible_row_count,
            "exact_e2e_count": self.exact_e2e_count,
            "exact_eligible_count": self.exact_eligible_count,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "_TitleAggregate":
        return cls(
            lang=str(state.get("lang", "unk")),
            row_count=int(state.get("row_count", 0)),
            eligible_row_count=int(state.get("eligible_row_count", 0)),
            exact_e2e_count=int(state.get("exact_e2e_count", 0)),
            exact_eligible_count=int(state.get("exact_eligible_count", 0)),
            tp=int(state.get("tp", 0)),
            fp=int(state.get("fp", 0)),
            fn=int(state.get("fn", 0)),
        )


@dataclass
class _ShareCounters:
    """Additive occupation code frequency counters for aggregate share error."""

    n_rows: int = 0
    true_code_counts: dict[str, int] = field(default_factory=dict)
    pred_code_counts: dict[str, int] = field(default_factory=dict)

    def add(self, true_codes: Iterable[str], pred_codes: Iterable[str]) -> None:
        self.n_rows += 1
        for c in true_codes:
            self.true_code_counts[c] = self.true_code_counts.get(c, 0) + 1
        for c in pred_codes:
            self.pred_code_counts[c] = self.pred_code_counts.get(c, 0) + 1

    def merge_in_place(self, other: "_ShareCounters") -> None:
        self.n_rows += other.n_rows
        for k, v in other.true_code_counts.items():
            self.true_code_counts[k] = self.true_code_counts.get(k, 0) + v
        for k, v in other.pred_code_counts.items():
            self.pred_code_counts[k] = self.pred_code_counts.get(k, 0) + v

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "true_code_counts": dict(sorted(self.true_code_counts.items())),
            "pred_code_counts": dict(sorted(self.pred_code_counts.items())),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "_ShareCounters":
        return cls(
            n_rows=int(state.get("n_rows", 0)),
            true_code_counts={
                str(k): int(v) for k, v in state.get("true_code_counts", {}).items()
            },
            pred_code_counts={
                str(k): int(v) for k, v in state.get("pred_code_counts", {}).items()
            },
        )

    def summarize(self) -> dict[str, Any]:
        total_true = sum(self.true_code_counts.values())
        total_pred = sum(self.pred_code_counts.values())
        all_codes = sorted(set(self.true_code_counts) | set(self.pred_code_counts))

        l1_error = 0.0
        max_abs_error = 0.0
        max_error_code: str | None = None
        for code in all_codes:
            p_true = _safe_div(self.true_code_counts.get(code, 0), total_true)
            p_pred = _safe_div(self.pred_code_counts.get(code, 0), total_pred)
            diff = abs(p_pred - p_true)
            l1_error += diff
            if diff > max_abs_error:
                max_abs_error = diff
                max_error_code = code

        return {
            "n_rows": self.n_rows,
            "total_true_assignments": total_true,
            "total_pred_assignments": total_pred,
            "n_codes_union": len(all_codes),
            "l1_error": l1_error,
            "tvd": 0.5 * l1_error,
            "max_abs_error": max_abs_error,
            "max_error_code": max_error_code,
        }


@dataclass
class _N4Counters:
    """Additive N4 no-signal & abstention counters (supports Wilson CIs after merge)."""

    total_rows: int = 0
    exact_set_matches_end_to_end: int = 0
    review_rows: int = 0

    gold_usable_total: int = 0
    gold_usable_false_rejected: int = 0
    gold_usable_sent_to_review: int = 0

    gold_no_signal_total: int = 0
    gold_no_signal_assigned_job: int = 0
    gold_no_signal_detected_auto_reject: int = 0
    gold_no_signal_detected_or_reviewed: int = 0

    pred_no_signal_reviewed_total: int = 0
    pred_no_signal_tp: int = 0
    pred_no_signal_fp: int = 0

    gold_needs_context_total: int = 0
    gold_missing_total: int = 0

    def add(
        self,
        *,
        gold_signal_label: str | None,
        pred_signal_decision: str,
        assigned_job: bool,
        routed_for_review: bool,
        exact_e2e: bool,
    ) -> None:
        self.total_rows += 1
        if exact_e2e:
            self.exact_set_matches_end_to_end += 1
        if routed_for_review or pred_signal_decision == "review":
            self.review_rows += 1

        is_auto_reject = pred_signal_decision in {"auto_reject", "no_signal"}

        if gold_signal_label == "usable":
            self.gold_usable_total += 1
            if is_auto_reject:
                self.gold_usable_false_rejected += 1
            if routed_for_review or pred_signal_decision == "review":
                self.gold_usable_sent_to_review += 1
        elif gold_signal_label == "no_signal":
            self.gold_no_signal_total += 1
            if assigned_job:
                self.gold_no_signal_assigned_job += 1
            if is_auto_reject:
                self.gold_no_signal_detected_auto_reject += 1
            if is_auto_reject or routed_for_review or pred_signal_decision == "review":
                self.gold_no_signal_detected_or_reviewed += 1
        elif gold_signal_label == "needs_context":
            self.gold_needs_context_total += 1
        elif gold_signal_label == "missing":
            self.gold_missing_total += 1

        if is_auto_reject and gold_signal_label is not None:
            self.pred_no_signal_reviewed_total += 1
            if gold_signal_label == "no_signal":
                self.pred_no_signal_tp += 1
            else:
                self.pred_no_signal_fp += 1

    def merge_in_place(self, other: "_N4Counters") -> None:
        self.total_rows += other.total_rows
        self.exact_set_matches_end_to_end += other.exact_set_matches_end_to_end
        self.review_rows += other.review_rows
        self.gold_usable_total += other.gold_usable_total
        self.gold_usable_false_rejected += other.gold_usable_false_rejected
        self.gold_usable_sent_to_review += other.gold_usable_sent_to_review
        self.gold_no_signal_total += other.gold_no_signal_total
        self.gold_no_signal_assigned_job += other.gold_no_signal_assigned_job
        self.gold_no_signal_detected_auto_reject += other.gold_no_signal_detected_auto_reject
        self.gold_no_signal_detected_or_reviewed += other.gold_no_signal_detected_or_reviewed
        self.pred_no_signal_reviewed_total += other.pred_no_signal_reviewed_total
        self.pred_no_signal_tp += other.pred_no_signal_tp
        self.pred_no_signal_fp += other.pred_no_signal_fp
        self.gold_needs_context_total += other.gold_needs_context_total
        self.gold_missing_total += other.gold_missing_total

    def to_state_dict(self) -> dict[str, int]:
        return {
            "total_rows": self.total_rows,
            "exact_set_matches_end_to_end": self.exact_set_matches_end_to_end,
            "review_rows": self.review_rows,
            "gold_usable_total": self.gold_usable_total,
            "gold_usable_false_rejected": self.gold_usable_false_rejected,
            "gold_usable_sent_to_review": self.gold_usable_sent_to_review,
            "gold_no_signal_total": self.gold_no_signal_total,
            "gold_no_signal_assigned_job": self.gold_no_signal_assigned_job,
            "gold_no_signal_detected_auto_reject": self.gold_no_signal_detected_auto_reject,
            "gold_no_signal_detected_or_reviewed": self.gold_no_signal_detected_or_reviewed,
            "pred_no_signal_reviewed_total": self.pred_no_signal_reviewed_total,
            "pred_no_signal_tp": self.pred_no_signal_tp,
            "pred_no_signal_fp": self.pred_no_signal_fp,
            "gold_needs_context_total": self.gold_needs_context_total,
            "gold_missing_total": self.gold_missing_total,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "_N4Counters":
        return cls(**{k: int(state.get(k, 0)) for k in cls.__dataclass_fields__})  # type: ignore[attr-defined]

    def summarize(
        self,
        *,
        confidence: float = 0.95,
        max_false_rejection_rate: float = 0.005,
        min_usable_support: int = 100,
    ) -> dict[str, Any]:
        gate = check_n4_false_rejection_budget(
            self.gold_usable_false_rejected,
            self.gold_usable_total,
            max_false_rejection_rate=max_false_rejection_rate,
            min_usable_support=min_usable_support,
            confidence=confidence,
        )
        return {
            "counts": self.to_state_dict(),
            "junk_assigned_job_rate": wilson_confidence_interval(
                self.gold_no_signal_assigned_job,
                self.gold_no_signal_total,
                confidence=confidence,
            ).to_dict(),
            "no_signal_precision": wilson_confidence_interval(
                self.pred_no_signal_tp,
                self.pred_no_signal_reviewed_total,
                confidence=confidence,
            ).to_dict(),
            "no_signal_recall": wilson_confidence_interval(
                self.gold_no_signal_detected_auto_reject,
                self.gold_no_signal_total,
                confidence=confidence,
            ).to_dict(),
            "no_signal_caught_or_reviewed_recall": wilson_confidence_interval(
                self.gold_no_signal_detected_or_reviewed,
                self.gold_no_signal_total,
                confidence=confidence,
            ).to_dict(),
            "false_rejection_rate": gate.false_rejection_ci.to_dict(),
            "usable_review_rate": wilson_confidence_interval(
                self.gold_usable_sent_to_review,
                self.gold_usable_total,
                confidence=confidence,
            ).to_dict(),
            "review_rate": wilson_confidence_interval(
                self.review_rows,
                self.total_rows,
                confidence=confidence,
            ).to_dict(),
            "end_to_end_set_accuracy": wilson_confidence_interval(
                self.exact_set_matches_end_to_end,
                self.total_rows,
                confidence=confidence,
            ).to_dict(),
            "false_rejection_budget_gate": gate.to_dict(),
        }


def _merge_counter_maps(
    target: dict[str, Any],
    source: Mapping[str, Any],
    factory: Any,
) -> None:
    for key, val in source.items():
        if key not in target:
            target[key] = factory()
        target[key].merge_in_place(val)


def _normalize_disposition(record: EvalRecord, *, slot_capacity: int, true_count: int) -> str:
    raw_status = str(record.row_status or "eligible").strip().lower()
    mapped = _DISPOSITION_ALIASES.get(raw_status)
    if mapped is None:
        raise ValueError(
            f"Unsupported row_status {record.row_status!r}; "
            f"expected one of {sorted(_DISPOSITION_ALIASES)}."
        )
    if mapped != "eligible":
        return mapped
    if record.is_overflow or true_count > slot_capacity:
        return "overflow"
    if record.input_status in {"missing", "needs_context", "no_signal", "needs_review"}:
        return _DISPOSITION_ALIASES[record.input_status]
    if record.abstained:
        return "abstained"
    return "eligible"


def _normalize_signal_label(value: object) -> str | None:
    if is_missing_raw_value(value):
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text in {"usable", "job", "positive", "decode"}:
        return "usable"
    if text in {"no_signal", "junk", "negative", "auto_reject"}:
        return "no_signal"
    if text in {"needs_context", "context"}:
        return "needs_context"
    if text in {"missing", "empty", "blank"}:
        return "missing"
    return text


def _infer_pred_signal_decision(record: EvalRecord, disposition: str) -> str:
    if record.pred_signal_decision is not None and not is_missing_raw_value(
        record.pred_signal_decision
    ):
        text = str(record.pred_signal_decision).strip().lower()
        if text in {"auto_reject", "no_signal", "reject"}:
            return "auto_reject"
        if text in {"review", "needs_review"}:
            return "review"
        if text in {"decode", "usable", "accept"}:
            return "decode"
        return text
    if disposition == "routed_no_signal" or disposition == "abstained":
        return "auto_reject"
    if disposition == "routed_needs_review" or record.routed_for_review:
        return "review"
    if disposition == "routed_missing":
        return "missing"
    if disposition == "routed_needs_context":
        return "needs_context"
    return "decode"


# ---------------------------------------------------------------------------
# DistributedMetricAccumulator (C3 + C4 + N4)
# ---------------------------------------------------------------------------

class DistributedMetricAccumulator:
    """Rank-safe additive accumulator for Packages C3, C4, and N4.

    Sums every numerator, denominator, TP/FP/FN, per-code counter,
    count-confusion entry, weighted loss, aggregate occupation share counter,
    distinct-title entry, N4 counter, and rank error across all ranks BEFORE
    computing any ratio.
    """

    def __init__(
        self,
        *,
        lookup: PST2Lookup | None = None,
        legal_codes: Iterable[object] | None = None,
        code_width: int | None = None,
        allow_8_to_9_pad: bool = True,
        slot_capacity: int = CANONICAL_PST2_SLOT_CAPACITY,
        known_languages: Sequence[str] | None = None,
        rare_codes: Iterable[object] | None = None,
        seen_titles: Iterable[tuple[str, str] | str] | None = None,
        singleton_no_signal_codes: Iterable[object] | None = None,
        short_title_max_chars: int = 6,
        n4_confidence: float = 0.95,
        n4_max_false_rejection_rate: float = 0.005,
        n4_min_usable_support: int = 100,
    ) -> None:
        self.lookup = lookup
        self.legal_codes = list(legal_codes) if legal_codes is not None else None
        self.code_width = code_width
        self.allow_8_to_9_pad = bool(allow_8_to_9_pad)
        self.slot_capacity = validate_slot_capacity(int(slot_capacity))
        self.short_title_max_chars = int(short_title_max_chars)
        self.n4_confidence = float(n4_confidence)
        self.n4_max_false_rejection_rate = float(n4_max_false_rejection_rate)
        self.n4_min_usable_support = int(n4_min_usable_support)

        self.known_languages: set[str] = {
            normalize_language_tag(lang) for lang in (known_languages or ())
        }

        self.rare_codes: frozenset[str] = frozenset(
            canonicalize_code_set(
                list(rare_codes) if rare_codes is not None else [],
                lookup=lookup,
                code_width=code_width,
                allow_8_to_9_pad=self.allow_8_to_9_pad,
            ).codes
        )
        self.seen_titles: frozenset[str] = frozenset(
            (
                f"{normalize_language_tag(item[0])}\t{' '.join(unicodedata.normalize('NFC', str(item[1])).split())}"
                if isinstance(item, tuple) and len(item) == 2
                else " ".join(unicodedata.normalize("NFC", str(item)).split())
            )
            for item in (seen_titles or ())
        )
        self.singleton_no_signal_codes: frozenset[str] = frozenset(
            canonicalize_code_set(
                list(singleton_no_signal_codes) if singleton_no_signal_codes is not None else [],
                lookup=lookup,
                code_width=code_width,
                allow_8_to_9_pad=self.allow_8_to_9_pad,
            ).codes
        )

        self.overall = _SliceCounters()
        self.by_lang: dict[str, _SliceCounters] = {
            lang: _SliceCounters() for lang in sorted(self.known_languages)
        }
        self.by_source: dict[str, _SliceCounters] = {}
        self.by_origin: dict[str, _SliceCounters] = {}
        self.by_rollup: dict[str, _SliceCounters] = {}
        self.by_has_punctuation: dict[str, _SliceCounters] = {}
        self.by_rare_label: dict[str, _SliceCounters] = {}
        self.by_title_novelty: dict[str, _SliceCounters] = {}

        self.titles: dict[str, _TitleAggregate] = {}

        self.shares_overall = _ShareCounters()
        self.shares_by_source: dict[str, _ShareCounters] = {}
        self.shares_by_source_period: dict[str, _ShareCounters] = {}

        # Weighted losses: name -> (weighted_sum, total_denominator)
        self.loss_weighted_sums: dict[str, float] = {}
        self.loss_denominators: dict[str, float] = {}

        # N4 counters (real data strictly separated from synthetic stress tests)
        self.n4_real = _N4Counters()
        self.n4_real_strata: dict[str, dict[str, _N4Counters]] = {
            "route": {},
            "lang": {},
            "source": {},
            "script": {},
            "short_title": {},
            "status": {},
            "input_status": {},
            "noise_family": {},
        }
        self.n4_stress = _N4Counters()
        self.n4_stress_strata: dict[str, dict[str, _N4Counters]] = {
            "route": {},
            "lang": {},
            "source": {},
            "script": {},
            "short_title": {},
            "status": {},
            "input_status": {},
            "noise_family": {},
        }

        self.ignored_padded_rows: int = 0
        self.errors: list[dict[str, Any]] = []
        self._row_seq: int = 0

    def _get_slice(self, mapping: dict[str, _SliceCounters], key: str) -> _SliceCounters:
        bucket = mapping.get(key)
        if bucket is None:
            bucket = _SliceCounters()
            mapping[key] = bucket
        return bucket

    def _get_n4_slice(
        self,
        strata: dict[str, dict[str, _N4Counters]],
        dim: str,
        key: str,
    ) -> _N4Counters:
        dim_map = strata.setdefault(dim, {})
        bucket = dim_map.get(key)
        if bucket is None:
            bucket = _N4Counters()
            dim_map[key] = bucket
        return bucket

    def register_languages(self, languages: Iterable[object]) -> None:
        """Register language keys so zero-support languages stay aligned across ranks."""
        for lang in languages:
            norm = normalize_language_tag(lang)
            self.known_languages.add(norm)
            self.by_lang.setdefault(norm, _SliceCounters())

    def record_error(
        self,
        message: str,
        *,
        rank: int | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        """Record an evaluation error from any rank so cross-rank reduction captures it."""
        self.errors.append(
            {
                "message": str(message),
                "rank": rank,
                "context": dict(context) if context is not None else {},
            }
        )

    def update_loss(
        self,
        name: str,
        value: float,
        denominator: float,
        *,
        is_mean: bool = True,
    ) -> None:
        """Accumulate a loss weighted by its true sample/token denominator."""
        denom = float(denominator)
        if denom <= 0.0:
            return
        val = float(value)
        weighted = (val * denom) if is_mean else val
        self.loss_weighted_sums[name] = self.loss_weighted_sums.get(name, 0.0) + weighted
        self.loss_denominators[name] = self.loss_denominators.get(name, 0.0) + denom

    def update(
        self,
        record: EvalRecord | Mapping[str, Any],
        *,
        valid: bool | None = None,
    ) -> CodeSetEvaluation | None:
        """Accumulate one evaluation record (skipping padded rows when ``valid=False``)."""
        rec = record if isinstance(record, EvalRecord) else EvalRecord.from_mapping(record)
        is_valid = rec.valid if valid is None else bool(valid)
        if not is_valid:
            self.ignored_padded_rows += 1
            return None

        self._row_seq += 1

        eval_res = evaluate_code_set_prediction(
            rec.pred_codes,
            rec.true_codes,
            lookup=self.lookup,
            legal_codes=self.legal_codes,
            code_width=self.code_width,
            allow_8_to_9_pad=self.allow_8_to_9_pad,
            slot_capacity=self.slot_capacity,
            require_clean=True,
        )

        disposition = _normalize_disposition(
            rec,
            slot_capacity=self.slot_capacity,
            true_count=eval_res.true_count,
        )

        emitted_no_signal_singleton = bool(rec.emitted_no_signal_singleton) or (
            disposition in {DISPOSITION_ROUTED_NO_SIGNAL, DISPOSITION_ABSTAINED}
            and bool(self.singleton_no_signal_codes)
            and eval_res.pred_count == 1
            and eval_res.pred.codes.issubset(self.singleton_no_signal_codes)
        )

        is_duplicate = (
            bool(rec.is_duplicate_output) or eval_res.has_duplicates
            if rec.is_duplicate_output is not None
            else eval_res.has_duplicates
        )
        is_malformed = eval_res.has_malformed or (eval_res.pred_count > HARD_MAX_PREDICTED_CODES)
        is_invalid = (
            bool(rec.is_invalid_output) or is_malformed
            if rec.is_invalid_output is not None
            else is_malformed
        )
        routed_for_review = bool(rec.routed_for_review) or (
            disposition == "routed_needs_review"
        )
        lookup_failed = bool(rec.lookup_failed)

        # End-to-end exact match:
        # - For routed no_signal or learned abstention where gold is no_signal
        #   and system emitted either empty set or the configured singleton -> match.
        # - For routed missing / needs_context matching missing / needs_context
        #   with empty codes -> match.
        # - Unresolved review-deferred or quarantined rows are NOT automated exact matches.
        # - For eligible / overflow rows -> strict exact_set_match without invalid/lookup failures.
        gold_signal = _normalize_signal_label(rec.gold_signal_label)
        if disposition in {DISPOSITION_ROUTED_REVIEW, DISPOSITION_QUARANTINED}:
            exact_e2e = False
        elif disposition in {DISPOSITION_ROUTED_NO_SIGNAL, DISPOSITION_ABSTAINED}:
            exact_e2e = (
                (gold_signal == "no_signal" or (gold_signal is None and eval_res.true_count == 0))
                and (emitted_no_signal_singleton or eval_res.pred_count == 0)
                and not is_invalid
                and not lookup_failed
            )
        elif disposition in {DISPOSITION_ROUTED_MISSING, DISPOSITION_ROUTED_NEEDS_CONTEXT}:
            exact_e2e = (
                (
                    gold_signal in {"missing", "needs_context"}
                    or (gold_signal is None and eval_res.true_count == 0)
                )
                and eval_res.pred_count == 0
                and not is_invalid
                and not lookup_failed
            )
        else:
            exact_e2e = (
                eval_res.exact_set_match
                and not is_invalid
                and not is_duplicate
                and not lookup_failed
            )

        if rec.auto_accepted is not None:
            auto_accepted = (
                bool(rec.auto_accepted)
                and not is_duplicate
                and not is_invalid
                and not lookup_failed
            )
        else:
            auto_accepted = (
                eval_res.auto_accepted
                and not is_duplicate
                and not is_invalid
                and not routed_for_review
                and not lookup_failed
                and disposition not in {"abstained", "routed_needs_review", "quarantined"}
            )

        lang = normalize_language_tag(rec.lang)
        self.known_languages.add(lang)
        source = (
            "unknown"
            if is_missing_raw_value(rec.source) or not str(rec.source).strip()
            else str(rec.source).strip()
        )
        origin = normalize_origin_label(rec.origin)
        rollup_key = (
            "unknown"
            if rec.is_rollup is None
            else ("rollup" if bool(rec.is_rollup) else "unmodified")
        )
        if rec.has_punctuation is not None:
            punct_flag = bool(rec.has_punctuation)
        elif rec.raw_text is not None:
            punct_flag = text_has_punctuation(rec.raw_text)
        elif rec.normalized_text is not None:
            punct_flag = text_has_punctuation(rec.normalized_text)
        else:
            punct_flag = None
        punct_key = (
            "unknown"
            if punct_flag is None
            else ("with_punctuation" if punct_flag else "without_punctuation")
        )

        if rec.is_rare_label is not None:
            rare_key = "rare" if bool(rec.is_rare_label) else "common"
        elif self.rare_codes and eval_res.true_count > 0:
            rare_key = (
                "rare"
                if any(c in self.rare_codes for c in eval_res.true.codes)
                else "common"
            )
        else:
            rare_key = "unknown"

        if not is_missing_raw_value(rec.title_novelty) and str(rec.title_novelty).strip():
            novelty_key = str(rec.title_novelty).strip().lower()
        elif self.seen_titles:
            ref_title_text = rec.normalized_text if rec.normalized_text is not None else rec.raw_text
            if ref_title_text is not None and not is_missing_raw_value(ref_title_text):
                norm_title = " ".join(unicodedata.normalize("NFC", str(ref_title_text)).split())
                if f"{lang}\t{norm_title}" in self.seen_titles or norm_title in self.seen_titles:
                    novelty_key = "seen"
                else:
                    novelty_key = "unseen"
            else:
                novelty_key = "unknown"
        else:
            novelty_key = "unknown"

        obs_kwargs = dict(
            disposition=disposition,
            eval_res=eval_res,
            exact_e2e=exact_e2e,
            auto_accepted=auto_accepted,
            is_duplicate=is_duplicate,
            is_malformed=is_malformed,
            is_invalid=is_invalid,
            routed_for_review=routed_for_review,
            lookup_failed=lookup_failed,
            is_truncated=bool(rec.is_truncated),
            hit_slot_cap=bool(rec.hit_slot_cap),
        )

        self.overall.add_observation(**obs_kwargs)
        self._get_slice(self.by_lang, lang).add_observation(**obs_kwargs)
        self._get_slice(self.by_source, source).add_observation(**obs_kwargs)
        self._get_slice(self.by_origin, origin).add_observation(**obs_kwargs)
        self._get_slice(self.by_rollup, rollup_key).add_observation(**obs_kwargs)
        self._get_slice(self.by_has_punctuation, punct_key).add_observation(**obs_kwargs)
        self._get_slice(self.by_rare_label, rare_key).add_observation(**obs_kwargs)
        self._get_slice(self.by_title_novelty, novelty_key).add_observation(**obs_kwargs)

        # Distinct-title aggregate (merges deterministically across ranks).
        tkey = make_distinct_title_key(
            lang=lang,
            raw_text=rec.raw_text,
            normalized_text=rec.normalized_text,
            title_key=rec.title_key,
            record_id=rec.record_id,
            fallback_index=self._row_seq,
        )
        t_agg = self.titles.get(tkey)
        if t_agg is None:
            t_agg = _TitleAggregate(lang=lang)
            self.titles[tkey] = t_agg
        t_agg.row_count += 1
        if exact_e2e:
            t_agg.exact_e2e_count += 1
        if disposition == "eligible":
            t_agg.eligible_row_count += 1
            if eval_res.exact_set_match and not is_invalid and not lookup_failed:
                t_agg.exact_eligible_count += 1
            t_agg.tp += eval_res.tp
            t_agg.fp += eval_res.fp
            t_agg.fn += eval_res.fn

        # Aggregate occupation share error by source and optional genuine period.
        self.shares_overall.add(eval_res.true.ordered_codes, eval_res.pred.ordered_codes)
        src_share = self.shares_by_source.get(source)
        if src_share is None:
            src_share = _ShareCounters()
            self.shares_by_source[source] = src_share
        src_share.add(eval_res.true.ordered_codes, eval_res.pred.ordered_codes)

        period = normalize_period_label(rec.period)
        if period is not None:
            sp_key = f"{source}|{period}"
            sp_share = self.shares_by_source_period.get(sp_key)
            if sp_share is None:
                sp_share = _ShareCounters()
                self.shares_by_source_period[sp_key] = sp_share
            sp_share.add(eval_res.true.ordered_codes, eval_res.pred.ordered_codes)

        # Weighted losses (only for valid rows!).
        weight = float(rec.loss_weight)
        if rec.loss is not None:
            self.update_loss("loss", rec.loss, weight)
        if rec.loss_linear is not None:
            self.update_loss("loss_linear", rec.loss_linear, weight)
        if rec.loss_seq2seq is not None:
            self.update_loss("loss_seq2seq", rec.loss_seq2seq, weight)
        if rec.extra_losses:
            for loss_name, loss_val in rec.extra_losses.items():
                if loss_val is not None:
                    self.update_loss(str(loss_name), float(loss_val), weight)

        # N4 no-signal / abstention evaluation tracking (real vs stress separated).
        pred_signal = _infer_pred_signal_decision(rec, disposition)
        assigned_job = (
            eval_res.pred_count > 0
            and not emitted_no_signal_singleton
            and pred_signal == "decode"
        )
        route_key = (
            str(rec.route).strip()
            if rec.route is not None and str(rec.route).strip()
            else disposition
        )
        script_key = (
            str(rec.script).strip()
            if rec.script is not None and str(rec.script).strip()
            else detect_script_family(
                rec.raw_text if rec.raw_text is not None else rec.normalized_text
            )
        )
        if rec.is_short_title is not None:
            short_key = "short" if bool(rec.is_short_title) else "non_short"
        else:
            ref_txt = rec.raw_text if rec.raw_text is not None else rec.normalized_text
            if ref_txt is None or is_missing_raw_value(ref_txt):
                short_key = "unknown"
            else:
                short_key = (
                    "short"
                    if len(str(ref_txt).strip()) <= self.short_title_max_chars
                    else "non_short"
                )
        if rec.status_label is not None and not is_missing_raw_value(rec.status_label) and str(rec.status_label).strip():
            status_key = str(rec.status_label).strip().lower()
        elif rec.is_status_term is not None:
            status_key = "status_term" if bool(rec.is_status_term) else "non_status"
        else:
            status_key = "unknown"
        input_status_key = (
            str(rec.input_status).strip().lower()
            if rec.input_status is not None and str(rec.input_status).strip()
            else disposition
        )
        noise_key = (
            str(rec.noise_family).strip()
            if rec.noise_family is not None and str(rec.noise_family).strip()
            else ("clean" if gold_signal == "usable" else "unknown")
        )

        n4_root = self.n4_stress if rec.is_stress_test else self.n4_real
        n4_strata = self.n4_stress_strata if rec.is_stress_test else self.n4_real_strata

        n4_kwargs = dict(
            gold_signal_label=gold_signal,
            pred_signal_decision=pred_signal,
            assigned_job=assigned_job,
            routed_for_review=routed_for_review,
            exact_e2e=exact_e2e,
        )
        n4_root.add(**n4_kwargs)
        self._get_n4_slice(n4_strata, "route", route_key).add(**n4_kwargs)
        self._get_n4_slice(n4_strata, "lang", lang).add(**n4_kwargs)
        self._get_n4_slice(n4_strata, "source", source).add(**n4_kwargs)
        self._get_n4_slice(n4_strata, "script", script_key).add(**n4_kwargs)
        self._get_n4_slice(n4_strata, "short_title", short_key).add(**n4_kwargs)
        self._get_n4_slice(n4_strata, "status", status_key).add(**n4_kwargs)
        self._get_n4_slice(n4_strata, "input_status", input_status_key).add(**n4_kwargs)
        self._get_n4_slice(n4_strata, "noise_family", noise_key).add(**n4_kwargs)

        return eval_res

    def update_records(
        self,
        records: Sequence[EvalRecord | Mapping[str, Any]],
        *,
        valid_mask: Sequence[bool] | None = None,
    ) -> int:
        """Accumulate a sequence of records and return the number of valid rows ingested."""
        if valid_mask is not None and len(valid_mask) != len(records):
            raise ValueError(
                f"valid_mask length ({len(valid_mask)}) != records length ({len(records)})."
            )
        ingested = 0
        for idx, rec in enumerate(records):
            mask_val = None if valid_mask is None else bool(valid_mask[idx])
            if self.update(rec, valid=mask_val) is not None:
                ingested += 1
        return ingested

    def update_batch(
        self,
        records: Sequence[EvalRecord | Mapping[str, Any]] | None = None,
        *,
        pred_codes: Sequence[Any] | None = None,
        true_codes: Sequence[Any] | None = None,
        valid_mask: Sequence[bool] | None = None,
        losses: Mapping[str, float] | None = None,
        loss_denominators: Mapping[str, float] | None = None,
        **batch_metadata: Any,
    ) -> list[CodeSetEvaluation | None]:
        """Accumulate either a sequence of ``EvalRecord``s or columnar batch arrays."""
        if records is not None:
            if valid_mask is not None and len(valid_mask) != len(records):
                raise ValueError(
                    f"valid_mask length ({len(valid_mask)}) != records length ({len(records)})."
                )
            results: list[CodeSetEvaluation | None] = []
            valid_count = 0
            for idx, rec in enumerate(records):
                mask_val = None if valid_mask is None else bool(valid_mask[idx])
                res = self.update(rec, valid=mask_val)
                results.append(res)
                if res is not None:
                    valid_count += 1
            if losses:
                for loss_name, loss_val in losses.items():
                    denom = (
                        float(loss_denominators[loss_name])
                        if loss_denominators and loss_name in loss_denominators
                        else float(valid_count)
                    )
                    self.update_loss(str(loss_name), float(loss_val), denom, is_mean=True)
            return results

        if pred_codes is None or true_codes is None:
            raise ValueError(
                "update_batch requires either 'records' or both 'pred_codes' and 'true_codes'."
            )
        batch_size = len(pred_codes)
        if len(true_codes) != batch_size:
            raise ValueError(
                f"pred_codes length ({batch_size}) != true_codes length ({len(true_codes)})."
            )
        if valid_mask is not None and len(valid_mask) != batch_size:
            raise ValueError(
                f"valid_mask length ({len(valid_mask)}) != batch size ({batch_size})."
            )

        # Normalize plural metadata keys (e.g., langs -> lang) to per-row EvalRecord fields.
        plural_map = {
            "langs": "lang",
            "sources": "source",
            "origins": "origin",
            "periods": "period",
            "raw_texts": "raw_text",
            "normalized_texts": "normalized_text",
            "record_ids": "record_id",
            "row_ids": "record_id",
            "rollups": "is_rollup",
            "has_punctuations": "has_punctuation",
            "rare_labels": "is_rare_label",
            "title_novelties": "title_novelty",
            "row_statuses": "row_status",
            "row_dispositions": "row_status",
            "is_overflows": "is_overflow",
            "input_statuses": "input_status",
            "routes": "route",
            "needs_reviews": "routed_for_review",
            "lookup_faileds": "lookup_failed",
            "true_is_no_signals": "true_is_no_signal",
            "gold_signal_labels": "gold_signal_label",
            "pred_signal_decisions": "pred_signal_decision",
            "scripts": "script",
            "is_short_titles": "is_short_title",
            "status_flags": "status_flag",
            "noise_families": "noise_family",
        }
        col_data: dict[str, Sequence[Any]] = {}
        for k, v in batch_metadata.items():
            if v is None:
                continue
            target_key = plural_map.get(k, k)
            if isinstance(v, (list, tuple)) and len(v) == batch_size:
                col_data[target_key] = v
            else:
                col_data[target_key] = [v] * batch_size

        results = []
        valid_count = 0
        for idx in range(batch_size):
            row_dict: dict[str, Any] = {
                "pred_codes": pred_codes[idx],
                "true_codes": true_codes[idx],
            }
            for col_k, col_vals in col_data.items():
                row_dict[col_k] = col_vals[idx]
            mask_val = None if valid_mask is None else bool(valid_mask[idx])
            res = self.update(row_dict, valid=mask_val)
            results.append(res)
            if res is not None:
                valid_count += 1

        if losses:
            for loss_name, loss_val in losses.items():
                denom = (
                    float(loss_denominators[loss_name])
                    if loss_denominators and loss_name in loss_denominators
                    else float(valid_count)
                )
                self.update_loss(str(loss_name), float(loss_val), denom, is_mean=True)
        return results

    def merge_in_place(self, other: "DistributedMetricAccumulator") -> "DistributedMetricAccumulator":
        """Merge another rank's accumulator into this one by summing raw counters."""
        self.known_languages.update(other.known_languages)
        for lang in sorted(self.known_languages):
            self.by_lang.setdefault(lang, _SliceCounters())

        self.overall.merge_in_place(other.overall)
        _merge_counter_maps(self.by_lang, other.by_lang, _SliceCounters)
        _merge_counter_maps(self.by_source, other.by_source, _SliceCounters)
        _merge_counter_maps(self.by_origin, other.by_origin, _SliceCounters)
        _merge_counter_maps(self.by_rollup, other.by_rollup, _SliceCounters)
        _merge_counter_maps(self.by_has_punctuation, other.by_has_punctuation, _SliceCounters)
        _merge_counter_maps(self.by_rare_label, other.by_rare_label, _SliceCounters)
        _merge_counter_maps(self.by_title_novelty, other.by_title_novelty, _SliceCounters)

        for tkey, agg in other.titles.items():
            if tkey not in self.titles:
                self.titles[tkey] = _TitleAggregate(lang=agg.lang)
            self.titles[tkey].merge_in_place(agg)

        self.shares_overall.merge_in_place(other.shares_overall)
        _merge_counter_maps(self.shares_by_source, other.shares_by_source, _ShareCounters)
        _merge_counter_maps(
            self.shares_by_source_period,
            other.shares_by_source_period,
            _ShareCounters,
        )

        for name, val in other.loss_weighted_sums.items():
            self.loss_weighted_sums[name] = self.loss_weighted_sums.get(name, 0.0) + val
        for name, denom in other.loss_denominators.items():
            self.loss_denominators[name] = self.loss_denominators.get(name, 0.0) + denom

        self.n4_real.merge_in_place(other.n4_real)
        for dim, dim_map in other.n4_real_strata.items():
            target_dim = self.n4_real_strata.setdefault(dim, {})
            _merge_counter_maps(target_dim, dim_map, _N4Counters)

        self.n4_stress.merge_in_place(other.n4_stress)
        for dim, dim_map in other.n4_stress_strata.items():
            target_dim = self.n4_stress_strata.setdefault(dim, {})
            _merge_counter_maps(target_dim, dim_map, _N4Counters)

        self.ignored_padded_rows += other.ignored_padded_rows
        self.errors.extend(other.errors)
        return self

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize all raw additive counters to a pure-Python JSON-safe dictionary."""
        return {
            "allow_8_to_9_pad": self.allow_8_to_9_pad,
            "slot_capacity": self.slot_capacity,
            "short_title_max_chars": self.short_title_max_chars,
            "n4_confidence": self.n4_confidence,
            "n4_max_false_rejection_rate": self.n4_max_false_rejection_rate,
            "n4_min_usable_support": self.n4_min_usable_support,
            "known_languages": sorted(self.known_languages),
            "singleton_no_signal_codes": sorted(self.singleton_no_signal_codes),
            "overall": self.overall.to_state_dict(),
            "by_lang": {k: v.to_state_dict() for k, v in sorted(self.by_lang.items())},
            "by_source": {k: v.to_state_dict() for k, v in sorted(self.by_source.items())},
            "by_origin": {k: v.to_state_dict() for k, v in sorted(self.by_origin.items())},
            "by_rollup": {k: v.to_state_dict() for k, v in sorted(self.by_rollup.items())},
            "by_has_punctuation": {
                k: v.to_state_dict() for k, v in sorted(self.by_has_punctuation.items())
            },
            "by_rare_label": {
                k: v.to_state_dict() for k, v in sorted(self.by_rare_label.items())
            },
            "by_title_novelty": {
                k: v.to_state_dict() for k, v in sorted(self.by_title_novelty.items())
            },
            "titles": {k: v.to_state_dict() for k, v in sorted(self.titles.items())},
            "shares_overall": self.shares_overall.to_state_dict(),
            "shares_by_source": {
                k: v.to_state_dict() for k, v in sorted(self.shares_by_source.items())
            },
            "shares_by_source_period": {
                k: v.to_state_dict()
                for k, v in sorted(self.shares_by_source_period.items())
            },
            "loss_weighted_sums": dict(sorted(self.loss_weighted_sums.items())),
            "loss_denominators": dict(sorted(self.loss_denominators.items())),
            "n4_real": self.n4_real.to_state_dict(),
            "n4_real_strata": {
                dim: {k: v.to_state_dict() for k, v in sorted(dim_map.items())}
                for dim, dim_map in sorted(self.n4_real_strata.items())
            },
            "n4_stress": self.n4_stress.to_state_dict(),
            "n4_stress_strata": {
                dim: {k: v.to_state_dict() for k, v in sorted(dim_map.items())}
                for dim, dim_map in sorted(self.n4_stress_strata.items())
            },
            "ignored_padded_rows": self.ignored_padded_rows,
            "errors": list(self.errors),
        }

    @classmethod
    def from_state_dict(
        cls,
        state: Mapping[str, Any],
        *,
        lookup: PST2Lookup | None = None,
        legal_codes: Iterable[object] | None = None,
        code_width: int | None = None,
    ) -> "DistributedMetricAccumulator":
        acc = cls(
            lookup=lookup,
            legal_codes=legal_codes,
            code_width=code_width,
            allow_8_to_9_pad=bool(state.get("allow_8_to_9_pad", True)),
            slot_capacity=int(state.get("slot_capacity", CANONICAL_PST2_SLOT_CAPACITY)),
            known_languages=state.get("known_languages", ()),
            singleton_no_signal_codes=state.get("singleton_no_signal_codes", ()),
            short_title_max_chars=int(state.get("short_title_max_chars", 6)),
            n4_confidence=float(state.get("n4_confidence", 0.95)),
            n4_max_false_rejection_rate=float(
                state.get("n4_max_false_rejection_rate", 0.005)
            ),
            n4_min_usable_support=int(state.get("n4_min_usable_support", 100)),
        )
        acc.overall = _SliceCounters.from_state_dict(state.get("overall", {}))
        acc.by_lang = {
            str(k): _SliceCounters.from_state_dict(v)
            for k, v in state.get("by_lang", {}).items()
        }
        for lang in acc.known_languages:
            acc.by_lang.setdefault(lang, _SliceCounters())
        acc.by_source = {
            str(k): _SliceCounters.from_state_dict(v)
            for k, v in state.get("by_source", {}).items()
        }
        acc.by_origin = {
            str(k): _SliceCounters.from_state_dict(v)
            for k, v in state.get("by_origin", {}).items()
        }
        acc.by_rollup = {
            str(k): _SliceCounters.from_state_dict(v)
            for k, v in state.get("by_rollup", {}).items()
        }
        acc.by_has_punctuation = {
            str(k): _SliceCounters.from_state_dict(v)
            for k, v in state.get("by_has_punctuation", {}).items()
        }
        acc.by_rare_label = {
            str(k): _SliceCounters.from_state_dict(v)
            for k, v in state.get("by_rare_label", {}).items()
        }
        acc.by_title_novelty = {
            str(k): _SliceCounters.from_state_dict(v)
            for k, v in state.get("by_title_novelty", {}).items()
        }
        acc.titles = {
            str(k): _TitleAggregate.from_state_dict(v)
            for k, v in state.get("titles", {}).items()
        }
        acc.shares_overall = _ShareCounters.from_state_dict(
            state.get("shares_overall", {})
        )
        acc.shares_by_source = {
            str(k): _ShareCounters.from_state_dict(v)
            for k, v in state.get("shares_by_source", {}).items()
        }
        acc.shares_by_source_period = {
            str(k): _ShareCounters.from_state_dict(v)
            for k, v in state.get("shares_by_source_period", {}).items()
        }
        acc.loss_weighted_sums = {
            str(k): float(v) for k, v in state.get("loss_weighted_sums", {}).items()
        }
        acc.loss_denominators = {
            str(k): float(v) for k, v in state.get("loss_denominators", {}).items()
        }
        acc.n4_real = _N4Counters.from_state_dict(state.get("n4_real", {}))
        acc.n4_real_strata = {
            str(dim): {
                str(k): _N4Counters.from_state_dict(v)
                for k, v in dim_map.items()
            }
            for dim, dim_map in state.get("n4_real_strata", {}).items()
        }
        acc.n4_stress = _N4Counters.from_state_dict(state.get("n4_stress", {}))
        acc.n4_stress_strata = {
            str(dim): {
                str(k): _N4Counters.from_state_dict(v)
                for k, v in dim_map.items()
            }
            for dim, dim_map in state.get("n4_stress_strata", {}).items()
        }
        acc.ignored_padded_rows = int(state.get("ignored_padded_rows", 0))
        acc.errors = list(state.get("errors", []))
        return acc

    @classmethod
    def merge(
        cls,
        accumulators: Sequence["DistributedMetricAccumulator"],
        *,
        known_languages: Sequence[str] | None = None,
    ) -> "DistributedMetricAccumulator":
        """Merge a sequence of per-rank accumulators into one exact global accumulator."""
        if not accumulators:
            return cls(known_languages=known_languages)
        first = accumulators[0]
        union_langs = set(first.known_languages)
        if known_languages:
            union_langs.update(normalize_language_tag(lang) for lang in known_languages)
        for acc in accumulators[1:]:
            union_langs.update(acc.known_languages)

        merged = cls(
            lookup=first.lookup,
            legal_codes=first.legal_codes,
            code_width=first.code_width,
            allow_8_to_9_pad=first.allow_8_to_9_pad,
            slot_capacity=first.slot_capacity,
            known_languages=sorted(union_langs),
            rare_codes=first.rare_codes,
            seen_titles=first.seen_titles,
            singleton_no_signal_codes=first.singleton_no_signal_codes,
            short_title_max_chars=first.short_title_max_chars,
            n4_confidence=first.n4_confidence,
            n4_max_false_rejection_rate=first.n4_max_false_rejection_rate,
            n4_min_usable_support=first.n4_min_usable_support,
        )
        for acc in accumulators:
            merged.merge_in_place(acc)
        return merged

    @classmethod
    def merge_states(
        cls,
        states: Sequence[Mapping[str, Any]],
        *,
        known_languages: Sequence[str] | None = None,
    ) -> "DistributedMetricAccumulator":
        """Merge serialized rank state dicts into one exact global accumulator."""
        accs = [cls.from_state_dict(state) for state in states]
        return cls.merge(accs, known_languages=known_languages)

    def reduce_distributed(
        self,
        *,
        process_group: Any = None,
    ) -> "DistributedMetricAccumulator":
        """Reduce across all ranks via ``torch.distributed`` (no-op in single-rank mode).

        Guarantees identical global counts, aligned common ordered language keys
        (including zeros for absent languages), weighted losses, aggregate share
        errors, distinct-title metrics, and reduced errors across every rank.
        """
        if dist is None or not dist.is_available() or not dist.is_initialized():
            return DistributedMetricAccumulator.merge([self])
        world_size = dist.get_world_size(group=process_group)
        if world_size <= 1:
            return DistributedMetricAccumulator.merge([self])
        gathered: list[dict[str, Any] | None] = [None] * world_size
        dist.all_gather_object(gathered, self.to_state_dict(), group=process_group)
        valid_states = [s for s in gathered if s is not None]
        return DistributedMetricAccumulator.merge_states(valid_states)

    sync_distributed = reduce_distributed

    def _summarize_distinct_titles(self) -> dict[str, Any]:
        num_titles = len(self.titles)
        num_eligible_titles = 0
        e2e_score_sum = 0.0
        eligible_score_sum = 0.0
        micro_tp_sum = 0.0
        micro_fp_sum = 0.0
        micro_fn_sum = 0.0

        by_lang_counts: dict[str, dict[str, float]] = defaultdict(
            lambda: {
                "num_distinct_titles": 0.0,
                "num_distinct_eligible_titles": 0.0,
                "e2e_score_sum": 0.0,
                "eligible_score_sum": 0.0,
            }
        )

        for _, agg in sorted(self.titles.items()):
            title_e2e = _safe_div(agg.exact_e2e_count, agg.row_count)
            e2e_score_sum += title_e2e

            lang_entry = by_lang_counts[agg.lang]
            lang_entry["num_distinct_titles"] += 1.0
            lang_entry["e2e_score_sum"] += title_e2e

            if agg.eligible_row_count > 0:
                num_eligible_titles += 1
                title_elig = _safe_div(agg.exact_eligible_count, agg.eligible_row_count)
                eligible_score_sum += title_elig
                lang_entry["num_distinct_eligible_titles"] += 1.0
                lang_entry["eligible_score_sum"] += title_elig
                # Weight each distinct title equally for title-level micro P/R/F1.
                inv_rows = 1.0 / float(agg.eligible_row_count)
                micro_tp_sum += agg.tp * inv_rows
                micro_fp_sum += agg.fp * inv_rows
                micro_fn_sum += agg.fn * inv_rows

        prec = _safe_div(micro_tp_sum, micro_tp_sum + micro_fp_sum)
        rec = _safe_div(micro_tp_sum, micro_tp_sum + micro_fn_sum)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

        lang_summary: dict[str, dict[str, Any]] = {}
        for lang in sorted(self.known_languages | set(by_lang_counts)):
            entry = by_lang_counts.get(lang)
            if entry is None:
                lang_summary[lang] = {
                    "num_distinct_titles": 0,
                    "num_distinct_eligible_titles": 0,
                    "exact_set_match": 0.0,
                    "exact_set_match_end_to_end": 0.0,
                }
            else:
                n_all = int(entry["num_distinct_titles"])
                n_elig = int(entry["num_distinct_eligible_titles"])
                lang_summary[lang] = {
                    "num_distinct_titles": n_all,
                    "num_distinct_eligible_titles": n_elig,
                    "exact_set_match": _safe_div(entry["eligible_score_sum"], n_elig),
                    "exact_set_match_end_to_end": _safe_div(
                        entry["e2e_score_sum"], n_all
                    ),
                }

        return {
            "num_distinct_titles": num_titles,
            "num_distinct_eligible_titles": num_eligible_titles,
            "exact_set_match": _safe_div(eligible_score_sum, num_eligible_titles),
            "exact_set_match_end_to_end": _safe_div(e2e_score_sum, num_titles),
            "micro_precision": prec,
            "micro_recall": rec,
            "micro_f1": f1,
            "by_lang": lang_summary,
        }

    def _summarize_n4_block(
        self,
        root: _N4Counters,
        strata: Mapping[str, Mapping[str, _N4Counters]],
    ) -> dict[str, Any]:
        kw = dict(
            confidence=self.n4_confidence,
            max_false_rejection_rate=self.n4_max_false_rejection_rate,
            min_usable_support=self.n4_min_usable_support,
        )
        return {
            "overall": root.summarize(**kw),
            "by_route": {
                k: v.summarize(**kw) for k, v in sorted(strata.get("route", {}).items())
            },
            "by_lang": {
                k: v.summarize(**kw) for k, v in sorted(strata.get("lang", {}).items())
            },
            "by_source": {
                k: v.summarize(**kw) for k, v in sorted(strata.get("source", {}).items())
            },
            "by_script": {
                k: v.summarize(**kw) for k, v in sorted(strata.get("script", {}).items())
            },
            "by_short_title": {
                k: v.summarize(**kw)
                for k, v in sorted(strata.get("short_title", {}).items())
            },
            "by_status": {
                k: v.summarize(**kw) for k, v in sorted(strata.get("status", {}).items())
            },
            "by_input_status": {
                k: v.summarize(**kw)
                for k, v in sorted(strata.get("input_status", {}).items())
            },
            "by_noise_family": {
                k: v.summarize(**kw)
                for k, v in sorted(strata.get("noise_family", {}).items())
            },
        }

    def compute(self) -> dict[str, Any]:
        """Compute final ratios and disaggregated reports from accumulated sums."""
        ordered_languages = sorted(self.known_languages | set(self.by_lang))
        by_lang_summary = {
            lang: self.by_lang.get(lang, _SliceCounters()).summarize()
            for lang in ordered_languages
        }

        by_origin_summary = {
            k: v.summarize() for k, v in sorted(self.by_origin.items())
        }
        core_summary = self.by_origin.get("core", _SliceCounters()).summarize()
        translation_summary = self.by_origin.get(
            "inherited_translation", _SliceCounters()
        ).summarize()
        has_mixed_origins = (
            core_summary["support"] > 0 and translation_summary["support"] > 0
        )

        losses: dict[str, float] = {}
        loss_details: dict[str, dict[str, float]] = {}
        for name in sorted(set(self.loss_weighted_sums) | set(self.loss_denominators)):
            w_sum = self.loss_weighted_sums.get(name, 0.0)
            denom = self.loss_denominators.get(name, 0.0)
            mean_val = _safe_div(w_sum, denom) if denom > 0.0 else float("nan")
            losses[name] = mean_val
            loss_details[name] = {
                "mean": mean_val,
                "weighted_sum": w_sum,
                "denominator": denom,
            }

        share_by_source_period: dict[str, dict[str, Any]] = {}
        for sp_key, counter in sorted(self.shares_by_source_period.items()):
            src, per = sp_key.split("|", 1)
            entry = counter.summarize()
            entry["source"] = src
            entry["period"] = per
            share_by_source_period[sp_key] = entry

        overall_summary = self.overall.summarize()
        return {
            "overall": overall_summary,
            "row_weighted": overall_summary,
            "distinct_title": self._summarize_distinct_titles(),
            "losses": losses,
            "loss_details": loss_details,
            "ordered_languages": ordered_languages,
            "by_lang": by_lang_summary,
            "by_source": {
                k: v.summarize() for k, v in sorted(self.by_source.items())
            },
            "by_origin": by_origin_summary,
            "origin_separation": {
                "core_human": core_summary,
                "inherited_translation": translation_summary,
                "has_mixed_origins": has_mixed_origins,
                "provenance_note": (
                    "Inherited translations share parent supervision and are reported "
                    "separately from independent human core judgments."
                ),
            },
            "by_rollup": {
                k: v.summarize() for k, v in sorted(self.by_rollup.items())
            },
            "by_has_punctuation": {
                k: v.summarize() for k, v in sorted(self.by_has_punctuation.items())
            },
            "by_rare_label": {
                k: v.summarize() for k, v in sorted(self.by_rare_label.items())
            },
            "by_title_novelty": {
                k: v.summarize() for k, v in sorted(self.by_title_novelty.items())
            },
            "aggregate_share_error": {
                "overall": self.shares_overall.summarize(),
                "by_source": {
                    k: v.summarize()
                    for k, v in sorted(self.shares_by_source.items())
                },
                "by_source_period": share_by_source_period,
            },
            "n4_no_signal": {
                "real_data": self._summarize_n4_block(
                    self.n4_real, self.n4_real_strata
                ),
                "stress_test": self._summarize_n4_block(
                    self.n4_stress, self.n4_stress_strata
                ),
            },
            "ignored_padded_rows": self.ignored_padded_rows,
            "errors": list(self.errors),
            "failure_count": len(self.errors),
        }


def all_reduce_language_metric_tensors(
    local_lang_stats: Mapping[str, Mapping[str, float]],
    *,
    ordered_languages: Sequence[str],
    metric_fields: Sequence[str] = ("count", "exact_matches", "tp", "fp", "fn"),
    device: Any = None,
    process_group: Any = None,
) -> dict[str, dict[str, float]]:
    """Reduce per-language additive counts across ranks over a common ordered key set.

    Fills zeros for any language absent on the local rank so every rank reduces
    an identically shaped tensor before dividing any ratio. Works cleanly in
    single-rank mode without PyTorch.
    """
    langs = [normalize_language_tag(lang) for lang in ordered_languages]
    fields = list(metric_fields)

    if (
        torch is None
        or dist is None
        or not dist.is_available()
        or not dist.is_initialized()
    ):
        return {
            lang: {
                f: float(local_lang_stats.get(lang, {}).get(f, 0.0))
                for f in fields
            }
            for lang in langs
        }

    matrix = [
        [float(local_lang_stats.get(lang, {}).get(f, 0.0)) for f in fields]
        for lang in langs
    ]
    tensor = torch.tensor(matrix, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=process_group)
    reduced_rows = tensor.detach().cpu().tolist()
    return {
        lang: {f: float(val) for f, val in zip(fields, row)}
        for lang, row in zip(langs, reduced_rows)
    }


def check_distributed_errors(
    local_errors: Sequence[str | Mapping[str, Any]],
    *,
    rank: int | None = None,
    process_group: Any = None,
) -> list[dict[str, Any]]:
    """Gather evaluation errors from EVERY rank (never only rank 0)."""
    normalized = [
        {"rank": rank, "message": str(err)}
        if not isinstance(err, Mapping)
        else {"rank": err.get("rank", rank), **dict(err)}
        for err in local_errors
    ]
    if dist is None or not dist.is_available() or not dist.is_initialized():
        return normalized
    world_size = dist.get_world_size(group=process_group)
    gathered: list[list[dict[str, Any]] | None] = [None] * world_size
    dist.all_gather_object(gathered, normalized, group=process_group)
    combined: list[dict[str, Any]] = []
    for chunk in gathered:
        if chunk:
            combined.extend(chunk)
    return combined


# ---------------------------------------------------------------------------
# Legacy EvalEngine (preserved intact for backward compatibility)
# ---------------------------------------------------------------------------

class EvalEngine:
    '''
    Evaluate the performance of a model
    model: model object (instance of OccCANINE)
    ground_truth: pd.DataFrame
    predicitons: pd.DataFrame
    pred_col: str (prefix of the columns contain the predictions)
    '''

    def __init__(self, model, ground_truth, predicitons, pred_col, digits=None):
        """
        Initialize the evaluation metrics class.
        Args:
            model (object): The model object containing formatter, block_size, and system attributes.
            ground_truth (pd.DataFrame): The ground truth data.
            predicitons (pd.DataFrame): The predicted data.
            pred_col (str): The prefix of the columns to be used for predictions and ground truth.
            digits (int, optional): The number of digits to use for each occupational code. Defaults to None (which then includes all).
        Attributes:
            pred_col (str): The prefix of the columns to be used for predictions and ground truth.
            y_pred (pd.DataFrame): The filtered predictions based on pred_col.
            y_true (pd.DataFrame): The filtered ground truth based on pred_col.
            formatter (object): The formatter object from the model.
            block_size (int): The block size from the model's formatter.
            system (object): The system object from the model.
            use_within_block_sep (bool): A flag indicating whether to use within block separation.
        """
        self.pred_col = pred_col

        # Extract cols starting with pred_col
        self.y_pred = predicitons.filter(regex=pred_col)
        self.y_true = ground_truth.filter(regex=pred_col)

        # No label
        self.no_label = ground_truth.filter(regex=pred_col).shape[1] == 0

        # Get things from model
        self.formatter = model.formatter
        self.block_size = model.formatter.block_size
        self.system = model.system
        self.use_within_block_sep = False

        # Format
        self.y_pred = self.format(self.y_pred)
        self.y_true = self.format(self.y_true)

        self.digits = digits  # All if none

    def update_data(self, ground_truth, predicitons):
        """
        Update the ground truth and predictions data.
        Args:
            ground_truth (pd.DataFrame): The new ground truth data.
            predicitons (pd.DataFrame): The new predicted data.
        """
        self.y_pred = predicitons.filter(regex=self.pred_col)
        self.y_true = ground_truth.filter(regex=self.pred_col)
        self.y_pred = self.format(self.y_pred)
        self.y_true = self.format(self.y_true)

    def format(self, y):
        """
        Formats the columns of the given DataFrame by ensuring that each element in the columns
        has a length equal to `self.block_size`. If an element's length is one less than `self.block_size`,
        a '0' is prepended to the element.
        Parameters:
        y (pd.DataFrame): The DataFrame to be formatted. Each element in the DataFrame is expected to be
                          convertible to a string.
        Returns:
        pd.DataFrame: The formatted DataFrame with updated column values.
        """
        y = y.astype(str)
        for j in y.columns:
            col_j = y[j].tolist()
            for i in range(len(col_j)):
                if len(col_j[i]) == (self.block_size - 1):
                    col_j[i] = '0' + col_j[i]
                if len(col_j[i]) == 2:
                    if col_j[i][0] == '-':
                        # Should handle e.g. -1, -2, -3, etc. to become -0001, -0002, -0003
                        col_j[i] = col_j[i][0] + '0' * (self.block_size - 2) + col_j[i][1]

            # Store updated column
            y.loc[:, j] = col_j

        return y

    def _acc(self, y_true, y_pred, digits=None):
        '''
        Calculate the accuracy of **one observation**.
        The accuracy is determined by averaging precision-like and recall-like metrics:
        - Precision-like: proportion of predictions that are in the true values
        - Recall-like: proportion of true values that are in the predictions
        '''
        if self.no_label:
            return float('NaN')

        # Remove digits
        if digits is not None:
            y_true = [x[:digits] for x in y_true]
            y_pred = [x[:digits] for x in y_pred]

        # Discard duplicates in labels (and pred, though this does not tend to occur)
        y_true = list(set(y_true))
        y_pred = list(set(y_pred))

        # Handle edge cases
        if len(y_pred) == 0 and len(y_true) == 0:
            return 1.0
        if len(y_pred) == 0 or len(y_true) == 0:
            return 0.0

        # Count number of y_pred in y_true
        pred_in_true = sum([x in y_true for x in y_pred])

        # Count number of y_true in y_pred
        true_in_pred = sum([x in y_pred for x in y_true])

        precision_like = pred_in_true / len(y_pred)
        recall_like = true_in_pred / len(y_true)
        res = (precision_like + recall_like) / 2

        return res

    def accuracy(self, return_per_obs=False):
        if self.no_label:
            if return_per_obs:
                return float('NaN') * len(self.y_pred)
            else:
                return float('NaN')

        correct_predictions = 0
        per_obs_accuracy = []
        for i in range(len(self.y_true)):
            y_true_i = self.y_true.iloc[i].tolist()
            y_pred_i = self.y_pred.iloc[i].tolist()

            y_true_i = [x for x in y_true_i if str(x) != 'nan']
            y_pred_i = [x for x in y_pred_i if str(x) != 'nan']

            y_true_i = [x for x in y_true_i if x != " "]
            y_pred_i = [x for x in y_pred_i if x != " "]

            acc = self._acc(y_true_i, y_pred_i, self.digits)
            correct_predictions += acc
            per_obs_accuracy.append(acc)

        if return_per_obs:
            return per_obs_accuracy
        else:
            return correct_predictions / len(self.y_true)

    def _prec(self, y_true, y_pred, digits=None):
        if self.no_label:
            return float('NaN')

        if digits is not None:
            y_true = [x[:digits] for x in y_true]
            y_pred = [x[:digits] for x in y_pred]

        y_true = list(set(y_true))
        y_pred = list(set(y_pred))

        if len(y_pred) == 0:
            return 0

        pred_in_true = sum([1 for pred in y_pred if pred in y_true])
        return pred_in_true / len(y_pred)

    def precision(self, return_per_obs=False):
        if self.no_label:
            if return_per_obs:
                return float('NaN') * len(self.y_pred)
            else:
                return float('NaN')

        total_precision = 0
        per_obs_precision = []
        for i in range(len(self.y_true)):
            y_true_i = self.y_true.iloc[i].tolist()
            y_pred_i = self.y_pred.iloc[i].tolist()

            y_true_i = [x for x in y_true_i if str(x) != 'nan']
            y_pred_i = [x for x in y_pred_i if str(x) != 'nan']

            y_true_i = [x for x in y_true_i if x != " "]
            y_pred_i = [x for x in y_pred_i if x != " "]

            prec = self._prec(y_true_i, y_pred_i, self.digits)
            total_precision += prec
            per_obs_precision.append(prec)

        if return_per_obs:
            return per_obs_precision
        else:
            return total_precision / len(self.y_true)

    def recall(self, return_per_obs=False):
        if self.no_label:
            if return_per_obs:
                return float('NaN') * len(self.y_pred)
            else:
                return float('NaN')

        total_recall = 0
        per_obs_recall = []
        for i in range(len(self.y_true)):
            y_true_i = self.y_true.iloc[i].tolist()
            y_pred_i = self.y_pred.iloc[i].tolist()

            y_true_i = [x for x in y_true_i if str(x) != 'nan']
            y_pred_i = [x for x in y_pred_i if str(x) != 'nan']

            y_true_i = [x for x in y_true_i if x != " "]
            y_pred_i = [x for x in y_pred_i if x != " "]

            rec = self._recall(y_true_i, y_pred_i, self.digits)
            total_recall += rec
            per_obs_recall.append(rec)

        if return_per_obs:
            return per_obs_recall
        else:
            return total_recall / len(self.y_true)

    def _recall(self, y_true, y_pred, digits=None):
        if self.no_label:
            return float('NaN')

        if digits is not None:
            y_true = [x[:digits] for x in y_true]
            y_pred = [x[:digits] for x in y_pred]

        y_true = list(set(y_true))
        y_pred = list(set(y_pred))

        if len(y_true) == 0:
            return 0
        true_in_pred = sum([1 for true in y_true if true in y_pred])
        return true_in_pred / len(y_true)

    def f1(self, return_per_obs=False):
        if self.no_label:
            if return_per_obs:
                return float('NaN') * len(self.y_pred)
            else:
                return float('NaN')

        total_f1 = 0
        per_obs_f1 = []
        for i in range(len(self.y_true)):
            y_true_i = self.y_true.iloc[i].tolist()
            y_pred_i = self.y_pred.iloc[i].tolist()

            y_true_i = [x for x in y_true_i if str(x) != 'nan']
            y_pred_i = [x for x in y_pred_i if str(x) != 'nan']

            y_true_i = [x for x in y_true_i if x != " "]
            y_pred_i = [x for x in y_pred_i if x != " "]

            f1_score = self._f1(y_true_i, y_pred_i, self.digits)
            total_f1 += f1_score
            per_obs_f1.append(f1_score)

        if return_per_obs:
            return per_obs_f1
        else:
            return total_f1 / len(self.y_true)

    def _f1(self, y_true, y_pred, digits=None):
        if self.no_label:
            return float('NaN')

        if digits is not None:
            y_true = [x[:digits] for x in y_true]
            y_pred = [x[:digits] for x in y_pred]

        y_true = list(set(y_true))
        y_pred = list(set(y_pred))

        precision = self._prec(y_true, y_pred, self.digits)
        recall = self._recall(y_true, y_pred, self.digits)

        if precision + recall == 0:
            return 0
        else:
            return 2 * (precision * recall) / (precision + recall)
