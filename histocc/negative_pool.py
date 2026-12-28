"""Multilingual negative pool loader, validator, and exposure controller (Package N3).

Implements:
- Read-only loader and validator for the audited multilingual negative pool
  artifacts (``multilingual_negatives.csv``, ``hard_positives.csv``,
  ``rule_fixtures.csv``, ``manifest.json``) without modifying dataset files.
- Clean migration of reusable ASCII gibberish generator logic and provenance
  metadata from ``histocc/adversarial_occupations.py:406-471`` (while keeping
  the legacy file untouched for Package G's final decision). Under strict
  in-repo provenance (Req 1), OCCPAST's obsolete archive
  ``predictions/OLD_PST_data/adversarial_data/merged_results.csv`` is
  unconditionally REJECTED; only audited negative pools residing inside
  ``/home/alexis/pst2-training-pipeline`` are accepted, with any legacy
  PSTI/HISCO columns strictly discarded.
- ``NegativeExposureController`` enforcing controlled synthetic exposure caps
  (0% default, max 1% of total training draws in the first pilot, counting
  archived synthetic examples inside the same cap and keeping N3 separate from
  D1's ordinary augmentation allocation), excluding negatives from multi-job
  quotas and D1 ordinary augmentation, supporting whole generator-family
  holdouts for stress tests, applying independent ``unk`` language masking to
  both negatives and hard positives (protecting ``xqz smith 17``), and emitting
  complete auditable exposure logs.

Pure-Python implementation: importable without ``torch`` or ``pandas``.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import string
from typing import Any, Mapping, Sequence

from .augmentation import detect_text_script, make_record_rng
from .input_profiles import (
    DEFAULT_UNK_LANG,
    PST2_V2_PROFILE,
    make_grouping_key,
    normalize_input_text,
    normalize_language_tag,
)
from .no_signal import (
    STATUS_MISSING,
    STATUS_NEEDS_CONTEXT,
    STATUS_NEEDS_REVIEW,
    STATUS_NO_SIGNAL,
    STATUS_USABLE,
    VALID_INPUT_STATUSES,
    has_unicode_letter,
)
from .pst2_lookup import compute_file_sha256, parse_pst2_curies
from .target_cleaning import clean_target_value
from .provenance import (
    ProvenanceError,
    validate_no_occpast_occupational_path,
    validate_repo_data_path,
)


PILOT_MAX_SYNTHETIC_NEGATIVE_SHARE = 0.01
HARD_POSITIVE_EMBEDDED_NOISE_EXAMPLE = "xqz smith 17"

# Explicit repository-declared N3 CSV outcome label normalization map.
NEGATIVE_POOL_OUTCOME_ALIASES: dict[str, str] = {
    # no_signal variants
    "no_signal": STATUS_NO_SIGNAL,
    "nosignal": STATUS_NO_SIGNAL,
    "negative": STATUS_NO_SIGNAL,
    "junk": STATUS_NO_SIGNAL,
    "gibberish": STATUS_NO_SIGNAL,
    "unusable": STATUS_NO_SIGNAL,
    "no_usable_signal": STATUS_NO_SIGNAL,
    "no_signal_synthetic_candidate": STATUS_NO_SIGNAL,
    "no_signal_rule": STATUS_NO_SIGNAL,
    "no_signal_real": STATUS_NO_SIGNAL,
    "no_signal_real_candidate": STATUS_NO_SIGNAL,
    "no_signal_synthetic": STATUS_NO_SIGNAL,
    "no_signal_archived_synthetic": STATUS_NO_SIGNAL,
    "no_signal_candidate": STATUS_NO_SIGNAL,
    "no_signal_curated": STATUS_NO_SIGNAL,
    "no_signal_confirmed": STATUS_NO_SIGNAL,
    "no_signal_reviewed": STATUS_NO_SIGNAL,
    "no_signal_digits_only": STATUS_NO_SIGNAL,
    "no_signal_punctuation_only": STATUS_NO_SIGNAL,
    "no_signal_ocr_damage": STATUS_NO_SIGNAL,
    "no_signal_gibberish": STATUS_NO_SIGNAL,
    # usable / hard_positive variants
    "usable": STATUS_USABLE,
    "positive": STATUS_USABLE,
    "hard_positive": STATUS_USABLE,
    "usable_hard_positive": STATUS_USABLE,
    "usable_positive": STATUS_USABLE,
    "usable_occupation": STATUS_USABLE,
    "usable_status": STATUS_USABLE,
    "usable_short_title": STATUS_USABLE,
    "usable_embedded_noise": STATUS_USABLE,
    "usable_rule": STATUS_USABLE,
    "usable_candidate": STATUS_USABLE,
    "valid": STATUS_USABLE,
    "occupation": STATUS_USABLE,
    "decode": STATUS_USABLE,
    "ordinary": STATUS_USABLE,
    # needs_context variants
    "needs_context": STATUS_NEEDS_CONTEXT,
    "context": STATUS_NEEDS_CONTEXT,
    "needs_context_rule": STATUS_NEEDS_CONTEXT,
    "needs_context_fixture": STATUS_NEEDS_CONTEXT,
    "needs_context_candidate": STATUS_NEEDS_CONTEXT,
    "needs_context_ditto": STATUS_NEEDS_CONTEXT,
    "needs_context_placeholder": STATUS_NEEDS_CONTEXT,
    "needs_context_continuation": STATUS_NEEDS_CONTEXT,
    "needs_context_numeric_id": STATUS_NEEDS_CONTEXT,
    # needs_review variants
    "needs_review": STATUS_NEEDS_REVIEW,
    "review": STATUS_NEEDS_REVIEW,
    "disputed": STATUS_NEEDS_REVIEW,
    "needs_review_rule": STATUS_NEEDS_REVIEW,
    "needs_review_candidate": STATUS_NEEDS_REVIEW,
    "needs_review_mixed_symbols": STATUS_NEEDS_REVIEW,
    "needs_review_ambiguous": STATUS_NEEDS_REVIEW,
    "needs_review_disputed": STATUS_NEEDS_REVIEW,
    # missing variants
    "missing": STATUS_MISSING,
    "empty": STATUS_MISSING,
    "missing_rule": STATUS_MISSING,
    "missing_empty": STATUS_MISSING,
    "missing_whitespace": STATUS_MISSING,
    "missing_value": STATUS_MISSING,
}

# Explicit split / split_recommendation values excluded from training exposure.
EXCLUDED_TRAINING_SPLIT_RECOMMENDATIONS: frozenset[str] = frozenset(
    {
        "heldout_generator_stress",
        "paired_hard_positive_eval",
        "rule_regression_test",
        "val",
        "validation",
        "dev",
        "cal",
        "calibration",
        "test",
        "eval",
        "evaluation",
        "holdout",
        "heldout",
        "stress",
        "stress_test",
        "heldout_stress",
        "eval_only",
        "exclude",
        "excluded",
        "quarantine",
        "quarantined",
        "review_only",
        "do_not_train",
    }
)

TRAIN_ELIGIBLE_SPLIT_VALUES: frozenset[str] = frozenset(
    {
        "train",
        "training",
        "train_only",
        "train_candidate",
        "pilot_train_candidate",
        "train_negative",
        "train_hard_positive",
        "train_pool",
    }
)


def _normalize_token_key(raw: str | None) -> str:
    if raw is None:
        return ""
    return str(raw).strip().lower().replace("-", "_").replace(" ", "_")


def origin_implies_synthetic(origin: str | None) -> bool:
    """Return True if an origin tag represents synthetic or archived synthetic data."""
    norm = _normalize_token_key(origin)
    if not norm or norm.startswith(("non_", "not_")):
        return False
    if norm in {
        "synthetic",
        "archived_synthetic",
        "synthetic_candidate",
        "archived_adversarial",
        "generated",
        "generated_synthetic",
    }:
        return True
    return "synthetic" in norm


def is_training_eligible_negative_split(
    split: str | None,
    split_recommendation: str | None = None,
) -> bool:
    """Return True iff neither ``split`` nor ``split_recommendation`` excludes training exposure."""
    rec_norm = _normalize_token_key(split_recommendation)
    if rec_norm:
        if rec_norm in EXCLUDED_TRAINING_SPLIT_RECOMMENDATIONS:
            return False
        if any(
            marker in rec_norm
            for marker in ("heldout", "holdout", "eval", "test", "stress", "exclude", "quarantine")
        ):
            return False
        if rec_norm not in TRAIN_ELIGIBLE_SPLIT_VALUES:
            return False

    split_norm = _normalize_token_key(split)
    if not split_norm:
        return True
    if split_norm in EXCLUDED_TRAINING_SPLIT_RECOMMENDATIONS:
        return False
    return split_norm in TRAIN_ELIGIBLE_SPLIT_VALUES

# Migrated provenance & language-tag mapping from histocc/adversarial_occupations.py:34-49,406-471.
LEGACY_ADVERSARIAL_LANG_MAP: dict[str, str] = {
    "ca": "ca",
    "da": "da",
    "ge": "de",  # Legacy OccCANINE code for German -> ISO 'de'
    "en": "en",
    "es": "es",
    "fr": "fr",
    "gr": "el",  # Legacy OccCANINE code for Greek -> ISO 'el'
    "is": "is",
    "it": "it",
    "nl": "nl",
    "no": "no",
    "pt": "pt",
    "se": "sv",  # Legacy OccCANINE code for Swedish -> ISO 'sv'
    "unk": "unk",
}

LEGACY_ASCII_GIBBERISH_PROVENANCE: dict[str, Any] = {
    "source_module": "histocc/adversarial_occupations.py",
    "source_lines": "406-471",
    "original_functions": ("generate_advanced_gibberish", "generate_random_strings"),
    "archived_dataset_relpath": "predictions/OLD_PST_data/adversarial_data/merged_results.csv",
    "archived_row_count": 20000,
    "generator": "legacy_ascii_gibberish",
    "generator_family": "legacy_ascii_gibberish",
    "script": "latin",
    "legacy_languages": tuple(k for k in LEGACY_ADVERSARIAL_LANG_MAP if k != "unk"),
    "label_policy": "prohibited_occpast_archive_must_not_enter_training_eval_or_caches",
    "notes": (
        "Historical provenance record ONLY. OCCPAST's archived "
        "predictions/OLD_PST_data/adversarial_data/merged_results.csv is OBSOLETE "
        "and STRICTLY PROHIBITED from entering training, augmentation, evaluation, "
        "validation, calibration, synthetic generation, or caches (Req 1). "
        "Use ONLY audited negative pools residing inside /home/alexis/pst2-training-pipeline."
    ),
}


class NegativePoolValidationError(ValueError):
    """Raised when negative pool CSVs or manifest fail schema/integrity checks."""


# ---------------------------------------------------------------------------
# Migrated Pure-Python ASCII Gibberish Generator (from adversarial_occupations.py:406-471)
# ---------------------------------------------------------------------------


def generate_legacy_ascii_gibberish(
    rng: random.Random,
    *,
    min_words: int = 1,
    max_words: int = 10,
    min_length: int = 1,
    max_length: int = 10,
    punctuation_prob: float = 0.5,
) -> str:
    """Deterministic seeded migration of ``adversarial_occupations.generate_advanced_gibberish``.

    Preserves the exact word-count, word-length, and character-pool semantics of
    ``histocc/adversarial_occupations.py:406-439`` using an explicit ``random.Random``
    instance (never mutating global RNG state and never attaching HISCO/PSTI labels).
    """
    if min_words < 1 or max_words < min_words:
        raise ValueError(f"Invalid word count range: [{min_words}, {max_words}].")
    if min_length < 1 or max_length < min_length:
        raise ValueError(f"Invalid word length range: [{min_length}, {max_length}].")
    if not (0.0 <= punctuation_prob <= 1.0):
        raise ValueError(f"punctuation_prob must lie in [0, 1]; got {punctuation_prob}.")

    num_words = rng.randint(min_words, max_words)
    word_lengths = [rng.randint(min_length, max_length) for _ in range(num_words)]

    char_pool = string.ascii_lowercase
    if rng.random() < punctuation_prob:
        char_pool += string.ascii_lowercase + string.punctuation + string.digits

    words = ["".join(rng.choices(char_pool, k=length)) for length in word_lengths]
    return " ".join(words)


# ---------------------------------------------------------------------------
# Canonical N3 Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NegativePoolRecord:
    """One audited record from the multilingual negative pool, hard positives, or rule fixtures."""

    record_id: str
    text: str
    lang: str
    script: str
    pool_kind: str  # "negative", "hard_positive", "rule_fixture", "archived_synthetic"
    outcome: str  # "no_signal", "usable", "needs_context", "needs_review", "missing"
    source: str
    origin: str  # "real", "synthetic", "archived_synthetic", "curated"
    is_synthetic: bool
    generator: str
    generator_family: str
    parent_id: str | None = None
    seed: str | int | None = None
    reviewer: str | None = None
    review_status: str = "reviewed"
    expected_reason: str | None = None
    targets: tuple[str, ...] = ()
    split: str = "train"
    split_recommendation: str | None = None
    notes: str = ""
    extra: Mapping[str, str] = field(default_factory=dict)

    @property
    def is_negative(self) -> bool:
        return self.pool_kind in {"negative", "archived_synthetic"} or self.outcome == STATUS_NO_SIGNAL

    @property
    def is_hard_positive(self) -> bool:
        return self.pool_kind == "hard_positive" and self.outcome == STATUS_USABLE

    @property
    def is_archived_synthetic(self) -> bool:
        norm_origin = _normalize_token_key(self.origin)
        return (
            norm_origin in {"archived_synthetic", "archived_adversarial"}
            or ("archived" in norm_origin and bool(self.is_synthetic))
            or self.pool_kind == "archived_synthetic"
        )

    @property
    def is_training_eligible_split(self) -> bool:
        """False for heldout_generator_stress, paired_hard_positive_eval, rule_regression_test, etc."""
        return is_training_eligible_negative_split(self.split, self.split_recommendation)

    @property
    def is_reviewed(self) -> bool:
        status = str(self.review_status).strip().lower()
        return status in {"reviewed", "approved", "verified", "adjudicated", "1", "true", "yes"}

    @property
    def eligible_for_multi_job_quota(self) -> bool:
        """Negatives are strictly excluded from multi-job quotas."""
        return not self.is_negative

    @property
    def eligible_for_d1_augmentation(self) -> bool:
        """Negatives are strictly excluded from D1 ordinary augmentation."""
        return not self.is_negative

    @property
    def occupational_loss_mask(self) -> int:
        """0 for no-signal negatives (empty occupational targets); 1 for usable hard positives."""
        return 0 if self.is_negative else 1

    @property
    def abstention_target(self) -> int | None:
        """1 for reviewed no_signal negatives, 0 for reviewed usable rows, None for unresolved."""
        if not self.is_reviewed:
            return None
        if self.outcome == STATUS_NO_SIGNAL:
            return 1
        if self.outcome == STATUS_USABLE:
            return 0
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "text": self.text,
            "lang": self.lang,
            "script": self.script,
            "pool_kind": self.pool_kind,
            "outcome": self.outcome,
            "source": self.source,
            "origin": self.origin,
            "is_synthetic": self.is_synthetic,
            "generator": self.generator,
            "generator_family": self.generator_family,
            "parent_id": self.parent_id,
            "seed": self.seed,
            "reviewer": self.reviewer,
            "review_status": self.review_status,
            "expected_reason": self.expected_reason,
            "targets": list(self.targets),
            "split": self.split,
            "split_recommendation": self.split_recommendation,
            "is_training_eligible_split": self.is_training_eligible_split,
            "notes": self.notes,
            "eligible_for_multi_job_quota": self.eligible_for_multi_job_quota,
            "eligible_for_d1_augmentation": self.eligible_for_d1_augmentation,
            "occupational_loss_mask": self.occupational_loss_mask,
            "abstention_target": self.abstention_target,
        }


def generate_legacy_ascii_gibberish_records(
    num_strings: int,
    *,
    seed: int = 42,
    langs: Sequence[str] = ("en", "es", "fr", "de", "it", "sv", "da", "pl"),
    reviewer: str | None = None,
    review_status: str = "unreviewed",
    source: str = "migrated_legacy_ascii_gibberish",
) -> list[NegativePoolRecord]:
    """Generate deterministic N3-compliant ASCII gibberish records with zero inherited labels."""
    valid_langs = [normalize_language_tag(l) for l in langs if normalize_language_tag(l) != "unk"]
    if not valid_langs:
        raise ValueError("langs must contain at least one non-'unk' language.")
    rng = random.Random(int(seed))
    records: list[NegativePoolRecord] = []
    for i in range(int(num_strings)):
        text = generate_legacy_ascii_gibberish(rng)
        lang = rng.choice(valid_langs)
        records.append(
            NegativePoolRecord(
                record_id=f"legacy_gibberish_{seed}_{i}",
                text=text,
                lang=lang,
                script="latin",
                pool_kind="negative",
                outcome=STATUS_NO_SIGNAL,
                source=source,
                origin="synthetic",
                is_synthetic=True,
                generator="legacy_ascii_gibberish",
                generator_family="legacy_ascii_gibberish",
                parent_id=None,
                seed=int(seed),
                reviewer=reviewer,
                review_status=review_status,
                targets=(),
                split="train",
                notes="Migrated from histocc/adversarial_occupations.py:406-471; no inherited labels.",
            )
        )
    return records


# ---------------------------------------------------------------------------
# Read-only CSV / Manifest Loader & Validator
# ---------------------------------------------------------------------------


def _first_present(row: Mapping[str, str], aliases: Sequence[str], default: str = "") -> str:
    lower_map = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for alias in aliases:
        val = lower_map.get(alias.lower())
        if val is not None and val.strip() != "":
            return val.strip()
    return default


def _first_raw(row: Mapping[str, str], aliases: Sequence[str]) -> str | None:
    """Preserve exact whitespace/empty strings for text fields."""
    lower_map = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for alias in aliases:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    return None


def _normalize_outcome(raw_outcome: str, *, default: str) -> str:
    val = _normalize_token_key(raw_outcome)
    if not val:
        return default
    normalized = NEGATIVE_POOL_OUTCOME_ALIASES.get(val, val)
    if normalized not in VALID_INPUT_STATUSES:
        raise NegativePoolValidationError(
            f"Unsupported N3 outcome {raw_outcome!r}; expected one of {sorted(VALID_INPUT_STATUSES)} "
            f"or a declared alias in NEGATIVE_POOL_OUTCOME_ALIASES."
        )
    return normalized


def _parse_bool_flag(raw: str, *, default: bool = False) -> bool:
    val = raw.strip().lower()
    if not val:
        return default
    if val in {"1", "true", "yes", "y", "synthetic", "archived_synthetic"}:
        return True
    if val in {"0", "false", "no", "n", "real", "human", "curated"}:
        return False
    return default


_MISSING_TARGET_SENTINELS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "none", "null", "<na>", "[]", "()", "-"}
)


def _clean_negative_pool_target_cell(raw: object) -> str | None:
    cleaned = clean_target_value(raw, allow_question_mark=False)
    if cleaned is None:
        return None
    if cleaned.strip().lower() in _MISSING_TARGET_SENTINELS:
        return None
    return cleaned


def _extract_targets_from_row(row: Mapping[str, str]) -> tuple[str, ...]:
    targets: list[str] = []
    curie_val_raw = _first_present(row, ("curies", "expected_curies", "targets", "expected_targets"))
    curie_val = _clean_negative_pool_target_cell(curie_val_raw)
    if curie_val:
        uuids, foreign = parse_pst2_curies(curie_val)
        targets.extend(
            f"pst2:{u}"
            for u in uuids
            if _clean_negative_pool_target_cell(u) is not None
        )
        targets.extend(
            f_item
            for f_item in foreign
            if _clean_negative_pool_target_cell(f_item) is not None
        )
    for slot in range(1, 6):
        slot_val_raw = _first_present(row, (f"pst2_{slot}", f"code_{slot}", f"expected_code_{slot}"))
        slot_val = _clean_negative_pool_target_cell(slot_val_raw)
        if slot_val and slot_val not in targets:
            targets.append(slot_val)
    return tuple(sorted(set(targets)))


def _parse_csv_records(
    csv_path: Path,
    *,
    pool_kind: str,
    default_outcome: str,
    default_origin: str,
    default_is_synthetic: bool,
    heldout_grouping_keys: frozenset[tuple[str, str]] = frozenset(),
    known_positive_titles: frozenset[tuple[str, str]] = frozenset(),
    strict: bool = True,
) -> tuple[list[NegativePoolRecord], list[str]]:
    records: list[NegativePoolRecord] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise NegativePoolValidationError(f"Negative pool CSV has no header: {csv_path}")

        for row_num, row in enumerate(reader, start=2):
            raw_text = _first_raw(row, ("text", "occ1", "raw_text", "title", "input", "string"))
            if raw_text is None:
                raise NegativePoolValidationError(
                    f"{csv_path.name}:{row_num} missing required text column "
                    f"(expected one of text/occ1/raw_text/title/input)."
                )
            text = raw_text

            raw_id = _first_present(
                row,
                ("record_id", "id", "row_id", "rowid", "example_id", "fixture_id"),
                default=f"{pool_kind}_{row_num - 1}",
            )
            if raw_id in seen_ids:
                if strict:
                    raise NegativePoolValidationError(
                        f"Duplicate record_id {raw_id!r} in {csv_path.name}:{row_num}."
                    )
                warnings.append(f"duplicate_record_id:{csv_path.name}:{raw_id}")
            seen_ids.add(raw_id)

            raw_lang = _first_present(row, ("lang", "language"), default=DEFAULT_UNK_LANG)
            norm_lang = normalize_language_tag(raw_lang)
            if norm_lang in LEGACY_ADVERSARIAL_LANG_MAP and raw_lang.lower() in {"ge", "se", "gr"}:
                norm_lang = LEGACY_ADVERSARIAL_LANG_MAP[raw_lang.lower()]

            raw_script = _first_present(row, ("script",))
            script = raw_script.lower() if raw_script else detect_text_script(text, norm_lang)

            raw_outcome = _first_present(
                row,
                (
                    "outcome",
                    "expected_outcome",
                    "expected_status",
                    "input_status",
                    "label",
                    "status",
                    "outcome_label",
                    "expected_label",
                ),
            )
            raw_outcome_norm = _normalize_token_key(raw_outcome)
            outcome = _normalize_outcome(raw_outcome, default=default_outcome)

            source = _first_present(
                row, ("source", "source_name", "dataset", "origin_source"), default=csv_path.stem
            )
            raw_origin = _first_present(row, ("origin", "data_origin", "source_origin"), default="").lower()
            raw_is_synth = _first_present(row, ("is_synthetic", "synthetic"), default="")
            generator = _first_present(
                row, ("generator", "adversarial_method", "method", "generator_name"), default=""
            )
            gen_lower = _normalize_token_key(generator)
            generator_family = _first_present(
                row,
                ("generator_family", "family", "noise_family", "category"),
                default=(generator if generator else ("real" if not default_is_synthetic else "synthetic")),
            )

            non_synthetic_generators = {"real", "human", "none", "rule", "curated", "manual", "natural"}
            if raw_is_synth:
                is_synthetic = _parse_bool_flag(raw_is_synth, default=default_is_synthetic)
                if raw_origin:
                    origin = raw_origin
                elif is_synthetic:
                    origin = "archived_synthetic" if pool_kind == "archived_synthetic" else "synthetic"
                elif gen_lower == "rule" or raw_outcome_norm.endswith("_rule"):
                    origin = "rule"
                else:
                    origin = "curated" if pool_kind in {"hard_positive", "rule_fixture"} else "real"
            elif raw_origin:
                origin = raw_origin
                is_synthetic = origin_implies_synthetic(origin)
            elif "synthetic" in raw_outcome_norm and not raw_outcome_norm.startswith(("non_", "not_")):
                is_synthetic = True
                origin = "archived_synthetic" if "archived" in raw_outcome_norm else "synthetic"
            elif raw_outcome_norm in {"no_signal_real", "no_signal_real_candidate"}:
                is_synthetic = False
                origin = "real"
            elif raw_outcome_norm.endswith("_rule"):
                is_synthetic = False
                origin = "rule"
            elif gen_lower:
                if gen_lower in non_synthetic_generators:
                    is_synthetic = False
                    if gen_lower == "rule":
                        origin = "rule"
                    elif gen_lower in {"curated", "manual"}:
                        origin = "curated"
                    else:
                        origin = "real"
                else:
                    is_synthetic = True
                    origin = "archived_synthetic" if pool_kind == "archived_synthetic" else "synthetic"
            else:
                origin = default_origin
                is_synthetic = default_is_synthetic

            if not generator:
                generator = (
                    "rule" if pool_kind == "rule_fixture"
                    else ("real" if not is_synthetic else generator_family)
                )

            parent_id = _first_present(row, ("parent_id", "source_id", "string_id", "parent")) or None
            seed_str = _first_present(row, ("seed", "rng_seed")) or None
            reviewer = _first_present(row, ("reviewer", "reviewed_by", "adjudicator")) or None
            has_review_col = any(
                k is not None and k.strip().lower() in {"review_status", "reviewed", "adjudication_status"}
                for k in row.keys()
            )
            is_candidate_label = raw_outcome_norm.endswith("_candidate")
            default_review_status = (
                "reviewed"
                if reviewer
                else ("unreviewed" if (has_review_col or is_candidate_label) else "reviewed")
            )
            review_status = _first_present(
                row,
                ("review_status", "reviewed", "adjudication_status"),
                default=default_review_status,
            )
            expected_reason = _first_present(row, ("expected_reason", "reason")) or None
            raw_split_rec = _first_present(
                row, ("split_recommendation", "recommended_split"), default=""
            )
            split_recommendation = _normalize_token_key(raw_split_rec) or None
            raw_split = _first_present(row, ("split", "assigned_split"), default="")
            if raw_split:
                split = _normalize_token_key(raw_split)
            elif split_recommendation is not None:
                split = split_recommendation
            else:
                split = "train"
            notes = _first_present(row, ("notes", "comment", "rationale"))
            targets = _extract_targets_from_row(row)

            # Enforce N3 semantic invariants.
            if pool_kind == "negative" and outcome == STATUS_NO_SIGNAL and targets:
                raise NegativePoolValidationError(
                    f"Negative row {raw_id!r} in {csv_path.name}:{row_num} must have empty "
                    f"occupational targets; found {targets}."
                )
            if pool_kind == "hard_positive" and outcome != STATUS_USABLE:
                raise NegativePoolValidationError(
                    f"Hard positive row {raw_id!r} in {csv_path.name}:{row_num} must have "
                    f"outcome='usable' (never converted to no_signal); got {outcome!r}."
                )

            # Screen synthetic negatives against protected held-out keys and known positive trades.
            if pool_kind in {"negative", "archived_synthetic"} and is_synthetic:
                gkey = make_grouping_key(text, norm_lang)
                if gkey in heldout_grouping_keys:
                    warnings.append(f"filtered_heldout_collision:{raw_id}")
                    continue
                if gkey in known_positive_titles:
                    warnings.append(f"filtered_known_positive_collision:{raw_id}")
                    continue

            known_cols = {
                "record_id", "id", "row_id", "rowid", "example_id", "fixture_id",
                "text", "occ1", "raw_text", "title", "input", "string",
                "lang", "language", "script", "outcome", "expected_outcome",
                "expected_status", "input_status", "label", "status",
                "outcome_label", "expected_label", "source", "source_name",
                "dataset", "origin_source", "origin", "data_origin", "source_origin",
                "is_synthetic", "synthetic", "generator", "adversarial_method",
                "method", "generator_name", "generator_family", "family",
                "noise_family", "category", "parent_id", "source_id", "string_id",
                "parent", "seed", "rng_seed", "reviewer", "reviewed_by", "adjudicator",
                "review_status", "reviewed", "adjudication_status",
                "expected_reason", "reason", "curies", "expected_curies",
                "targets", "expected_targets", "split", "split_recommendation",
                "recommended_split", "assigned_split", "notes", "comment", "rationale",
                "pst2_1", "pst2_2", "pst2_3", "pst2_4", "pst2_5",
            }
            extra = {
                k: v for k, v in row.items()
                if k is not None and k.strip().lower() not in known_cols and v is not None
            }
            if raw_outcome and raw_outcome_norm != outcome:
                extra["raw_outcome"] = raw_outcome

            records.append(
                NegativePoolRecord(
                    record_id=raw_id,
                    text=text,
                    lang=norm_lang,
                    script=script,
                    pool_kind=pool_kind,
                    outcome=outcome,
                    source=source,
                    origin=origin,
                    is_synthetic=is_synthetic,
                    generator=generator,
                    generator_family=generator_family,
                    parent_id=parent_id,
                    seed=seed_str,
                    reviewer=reviewer,
                    review_status=review_status,
                    expected_reason=expected_reason,
                    targets=targets,
                    split=split,
                    split_recommendation=split_recommendation,
                    notes=notes,
                    extra=extra,
                )
            )

    return records, warnings


def load_archived_adversarial_csv(
    csv_path: str | Path,
    *,
    max_rows: int | None = None,
    reviewer: str | None = None,
    review_status: str = "unreviewed",
    heldout_grouping_keys: Sequence[tuple[str, str]] | frozenset[tuple[str, str]] = (),
    known_positive_titles: Sequence[tuple[str, str]] | frozenset[tuple[str, str]] = (),
    allowed_data_root: str | Path | None = None,
    allowlist_manifest: str | Path | Mapping[str, Any] | None = None,
) -> tuple[list[NegativePoolRecord], list[str]]:
    """Load a repo-owned archived negative CSV ONLY after strict provenance validation.

    STRICT PROVENANCE POLICY (Req 1):
    - Unconditionally REJECTS ``predictions/OLD_PST_data/adversarial_data/merged_results.csv``
      and ANY file resolving inside ``/home/alexis/OCCPAST`` or obsolete OCCPAST paths with
      ``ProvenanceError``.
    - When ``allowed_data_root`` is supplied, enforces strict ``realpath`` containment inside
      the designated training repository.
    - Discards any legacy PSTI/HISCO labels if loading an approved repo-owned synthetic fixture.
    """
    path = validate_no_occpast_occupational_path(csv_path, role="negative_pool_file")
    if allowed_data_root is not None:
        path = validate_repo_data_path(
            path,
            allowed_data_root=allowed_data_root,
            role="negative_pool_file",
            allowlist_manifest=allowlist_manifest,
        )
    heldout_set = frozenset((normalize_language_tag(l), str(k)) for l, k in heldout_grouping_keys)
    known_pos_set = frozenset((normalize_language_tag(l), str(k)) for l, k in known_positive_titles)

    records: list[NegativePoolRecord] = []
    warnings: list[str] = []

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise NegativePoolValidationError(f"Archived adversarial CSV has no header: {path}")

        for idx, row in enumerate(reader, start=1):
            if max_rows is not None and len(records) >= max_rows:
                break
            raw_text = row.get("occ1")
            if raw_text is None:
                raise NegativePoolValidationError(
                    f"Archived adversarial CSV {path} missing 'occ1' column at row {idx + 1}."
                )
            raw_lang = (row.get("lang") or DEFAULT_UNK_LANG).strip()
            norm_lang = LEGACY_ADVERSARIAL_LANG_MAP.get(
                raw_lang.lower(), normalize_language_tag(raw_lang)
            )

            gkey = make_grouping_key(raw_text, norm_lang)
            if gkey in heldout_set:
                warnings.append(f"archived_heldout_collision:row_{idx}")
                continue
            if gkey in known_pos_set:
                warnings.append(f"archived_known_positive_collision:row_{idx}")
                continue

            method = (row.get("Adversarial_method") or "gibberish").strip()
            discarded_label = (row.get("PSTI_1") or row.get("hisco_1") or "").strip()

            records.append(
                NegativePoolRecord(
                    record_id=f"archived_adv_{idx}",
                    text=raw_text,
                    lang=norm_lang,
                    script=detect_text_script(raw_text, norm_lang),
                    pool_kind="archived_synthetic",
                    outcome=STATUS_NO_SIGNAL,
                    source=path.name,
                    origin="archived_synthetic",
                    is_synthetic=True,
                    generator=f"archived_{method}",
                    generator_family="legacy_ascii_gibberish",
                    parent_id=None,
                    seed=None,
                    reviewer=reviewer,
                    review_status=review_status,
                    targets=(),  # Inherited PSTI 6,0,... / HISCO -1 labels strictly discarded!
                    split="train",
                    notes="Archived adversarial text only; inherited PSTI/HISCO labels discarded.",
                    extra={
                        "raw_lang": raw_lang,
                        "discarded_legacy_label": discarded_label,
                    },
                )
            )

    return records, warnings


@dataclass(frozen=True)
class NegativePoolBundle:
    """Validated bundle of multilingual negative pool files and optional archived synthetics."""

    pool_dir: Path | None
    manifest: Mapping[str, Any]
    negatives: tuple[NegativePoolRecord, ...]
    hard_positives: tuple[NegativePoolRecord, ...]
    rule_fixtures: tuple[NegativePoolRecord, ...]
    archived_synthetics: tuple[NegativePoolRecord, ...] = ()
    validation_warnings: tuple[str, ...] = ()
    file_hashes: Mapping[str, str] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "pool_dir": str(self.pool_dir) if self.pool_dir is not None else None,
            "negatives_count": len(self.negatives),
            "hard_positives_count": len(self.hard_positives),
            "rule_fixtures_count": len(self.rule_fixtures),
            "archived_synthetics_count": len(self.archived_synthetics),
            "warning_count": len(self.validation_warnings),
            "file_hashes": dict(self.file_hashes),
        }


def _verify_manifest_integrity(
    pool_dir: Path,
    manifest: Mapping[str, Any],
    file_hashes: Mapping[str, str],
    row_counts: Mapping[str, int],
) -> None:
    """Verify any SHA-256 digests or row counts declared in manifest.json."""
    files_meta = manifest.get("files") or manifest.get("artifacts")
    if isinstance(files_meta, Mapping):
        for fname, meta in files_meta.items():
            base = Path(fname).name
            key = fname if fname in file_hashes else base
            if isinstance(meta, str):
                expected_sha = meta.strip().lower()
                if expected_sha and key in file_hashes and expected_sha != file_hashes[key]:
                    raise NegativePoolValidationError(
                        f"Manifest SHA-256 mismatch for {fname}: expected "
                        f"{expected_sha}, got {file_hashes[key]}."
                    )
                continue
            if not isinstance(meta, Mapping):
                continue
            expected_sha = meta.get("sha256")
            if expected_sha and key in file_hashes:
                if str(expected_sha).strip().lower() != file_hashes[key]:
                    raise NegativePoolValidationError(
                        f"Manifest SHA-256 mismatch for {fname}: expected "
                        f"{str(expected_sha).strip().lower()}, got {file_hashes[key]}."
                    )
            rkey = fname if fname in row_counts else base
            expected_rows = meta.get("rows", meta.get("row_count", meta.get("count")))
            if expected_rows is not None and rkey in row_counts:
                if int(expected_rows) != row_counts[rkey]:
                    raise NegativePoolValidationError(
                        f"Manifest row count mismatch for {fname}: expected "
                        f"{int(expected_rows)}, got {row_counts[rkey]}."
                    )
    elif isinstance(files_meta, list):
        for meta in files_meta:
            if not isinstance(meta, Mapping):
                continue
            fname = str(meta.get("file") or meta.get("name") or meta.get("path") or "")
            if not fname:
                continue
            base = Path(fname).name
            expected_sha = meta.get("sha256")
            if expected_sha and base in file_hashes:
                if str(expected_sha).strip().lower() != file_hashes[base]:
                    raise NegativePoolValidationError(
                        f"Manifest SHA-256 mismatch for {base}: expected "
                        f"{str(expected_sha).strip().lower()}, got {file_hashes[base]}."
                    )
            expected_rows = meta.get("rows", meta.get("row_count", meta.get("count")))
            if expected_rows is not None and base in row_counts:
                if int(expected_rows) != row_counts[base]:
                    raise NegativePoolValidationError(
                        f"Manifest row count mismatch for {base}: expected "
                        f"{int(expected_rows)}, got {row_counts[base]}."
                    )


def load_negative_pool(
    pool_dir: str | Path,
    *,
    archived_csv_path: str | Path | None = None,
    archived_max_rows: int | None = None,
    archived_reviewer: str | None = None,
    archived_review_status: str = "unreviewed",
    verify_manifest_hashes: bool = True,
    heldout_grouping_keys: Sequence[tuple[str, str]] | frozenset[tuple[str, str]] = (),
    known_positive_titles: Sequence[tuple[str, str]] | frozenset[tuple[str, str]] = (),
    strict: bool = True,
    allowed_data_root: str | Path | None = None,
    allowlist_manifest: str | Path | Mapping[str, Any] | None = None,
) -> NegativePoolBundle:
    """Load and validate audited N3 multilingual negative pool artifacts read-only.

    Expects ``multilingual_negatives.csv``, ``hard_positives.csv``,
    ``rule_fixtures.csv``, and ``manifest.json`` inside ``pool_dir``. Never
    modifies any file in ``pool_dir``.

    Enforces Req 1 provenance checks: unconditionally rejects any path inside
    ``/home/alexis/OCCPAST`` or obsolete OCCPAST archive directories, and when
    ``allowed_data_root`` is supplied, requires strict containment inside the
    training repository.
    """
    base_dir = validate_no_occpast_occupational_path(pool_dir, role="negative_pool_dir")
    if allowed_data_root is not None:
        base_dir = validate_repo_data_path(
            base_dir,
            allowed_data_root=allowed_data_root,
            role="negative_pool_dir",
            allowlist_manifest=allowlist_manifest,
        )
    if not base_dir.is_dir():
        raise NegativePoolValidationError(f"Negative pool directory does not exist: {base_dir}")

    heldout_set = frozenset((normalize_language_tag(l), str(k)) for l, k in heldout_grouping_keys)
    known_pos_set = frozenset((normalize_language_tag(l), str(k)) for l, k in known_positive_titles)

    manifest_path = base_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    file_hashes: dict[str, str] = {}
    row_counts: dict[str, int] = {}
    warnings: list[str] = []

    if manifest_path.is_file():
        file_hashes["manifest.json"] = compute_file_sha256(manifest_path)
        with manifest_path.open("r", encoding="utf-8") as handle:
            parsed = json.load(handle)
        if not isinstance(parsed, dict):
            raise NegativePoolValidationError(f"Expected JSON object in {manifest_path}")
        manifest = parsed
    elif strict:
        raise NegativePoolValidationError(f"Missing required manifest.json in {base_dir}")

    neg_path = base_dir / "multilingual_negatives.csv"
    hp_path = base_dir / "hard_positives.csv"
    rf_path = base_dir / "rule_fixtures.csv"
    if allowed_data_root is not None and allowlist_manifest is not None:
        for csv_path in (neg_path, hp_path, rf_path):
            if csv_path.is_file():
                validate_repo_data_path(
                    csv_path,
                    allowed_data_root=allowed_data_root,
                    role="negative_pool_file",
                    allowlist_manifest=allowlist_manifest,
                    must_exist=True,
                )

    negatives: list[NegativePoolRecord] = []
    hard_positives: list[NegativePoolRecord] = []
    rule_fixtures: list[NegativePoolRecord] = []

    # Load hard positives first so synthetic negatives can also be screened against them.
    if hp_path.is_file():
        file_hashes[hp_path.name] = compute_file_sha256(hp_path)
        hard_positives, w = _parse_csv_records(
            hp_path,
            pool_kind="hard_positive",
            default_outcome=STATUS_USABLE,
            default_origin="curated",
            default_is_synthetic=False,
            strict=strict,
        )
        with hp_path.open("r", encoding="utf-8", newline="") as fh:
            row_counts[hp_path.name] = max(0, sum(1 for _ in csv.reader(fh)) - 1)
        warnings.extend(w)
    elif strict:
        raise NegativePoolValidationError(f"Missing required {hp_path.name} in {base_dir}")

    effective_known_pos = known_pos_set | frozenset(
        make_grouping_key(hp.text, hp.lang) for hp in hard_positives
    )

    if neg_path.is_file():
        file_hashes[neg_path.name] = compute_file_sha256(neg_path)
        negatives, w = _parse_csv_records(
            neg_path,
            pool_kind="negative",
            default_outcome=STATUS_NO_SIGNAL,
            default_origin="synthetic",
            default_is_synthetic=True,
            heldout_grouping_keys=heldout_set,
            known_positive_titles=effective_known_pos,
            strict=strict,
        )
        # Count raw rows (including filtered collision rows) for manifest row check.
        with neg_path.open("r", encoding="utf-8", newline="") as fh:
            row_counts[neg_path.name] = max(0, sum(1 for _ in csv.reader(fh)) - 1)
        warnings.extend(w)
    elif strict:
        raise NegativePoolValidationError(f"Missing required {neg_path.name} in {base_dir}")

    if rf_path.is_file():
        file_hashes[rf_path.name] = compute_file_sha256(rf_path)
        rule_fixtures, w = _parse_csv_records(
            rf_path,
            pool_kind="rule_fixture",
            default_outcome=STATUS_NO_SIGNAL,
            default_origin="curated",
            default_is_synthetic=False,
            strict=strict,
        )
        with rf_path.open("r", encoding="utf-8", newline="") as fh:
            row_counts[rf_path.name] = max(0, sum(1 for _ in csv.reader(fh)) - 1)
        warnings.extend(w)
    elif strict:
        raise NegativePoolValidationError(f"Missing required {rf_path.name} in {base_dir}")

    if verify_manifest_hashes and manifest:
        _verify_manifest_integrity(base_dir, manifest, file_hashes, row_counts)

    archived_synthetics: list[NegativePoolRecord] = []
    if archived_csv_path is not None:
        arch_path = validate_no_occpast_occupational_path(
            archived_csv_path, role="negative_pool_file"
        )
        if allowed_data_root is not None:
            arch_path = validate_repo_data_path(
                arch_path,
                allowed_data_root=allowed_data_root,
                role="negative_pool_file",
                allowlist_manifest=allowlist_manifest,
            )
        file_hashes[arch_path.name] = compute_file_sha256(arch_path)
        archived_synthetics, w = load_archived_adversarial_csv(
            arch_path,
            max_rows=archived_max_rows,
            reviewer=archived_reviewer,
            review_status=archived_review_status,
            heldout_grouping_keys=heldout_set,
            known_positive_titles=effective_known_pos,
            allowed_data_root=allowed_data_root,
            allowlist_manifest=allowlist_manifest,
        )
        warnings.extend(w)

    return NegativePoolBundle(
        pool_dir=base_dir,
        manifest=manifest,
        negatives=tuple(negatives),
        hard_positives=tuple(hard_positives),
        rule_fixtures=tuple(rule_fixtures),
        archived_synthetics=tuple(archived_synthetics),
        validation_warnings=tuple(warnings),
        file_hashes=file_hashes,
    )


# ---------------------------------------------------------------------------
# Negative Exposure Policy, Draw Plan, and Controller
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NegativeExposurePolicy:
    """Controls N3 negative exposure independently of D1 ordinary augmentation."""

    max_synthetic_share: float = 0.0  # 0% default!
    pilot_max_synthetic_share: float = PILOT_MAX_SYNTHETIC_NEGATIVE_SHARE  # 1% max in first pilot
    enforce_pilot_cap: bool = True
    include_real_negatives: bool = True
    max_real_negative_share: float | None = None
    max_total_negative_share: float | None = None
    require_reviewed_real_negatives: bool = True
    require_reviewed_synthetic_negatives: bool = False
    heldout_generator_families: frozenset[str] = frozenset()
    unk_lang_prob: float = 0.0
    run_seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 <= self.max_synthetic_share <= 1.0):
            raise ValueError(
                f"max_synthetic_share must lie in [0, 1]; got {self.max_synthetic_share}."
            )
        if self.enforce_pilot_cap and self.max_synthetic_share > self.pilot_max_synthetic_share + 1e-12:
            raise ValueError(
                f"max_synthetic_share ({self.max_synthetic_share:.4f}) exceeds first-pilot cap "
                f"({self.pilot_max_synthetic_share:.4f}). Set enforce_pilot_cap=False only after "
                "real-data validation approves a higher budget."
            )
        if self.max_real_negative_share is not None and not (0.0 <= self.max_real_negative_share <= 1.0):
            raise ValueError("max_real_negative_share must lie in [0, 1].")
        if self.max_total_negative_share is not None and not (0.0 <= self.max_total_negative_share <= 1.0):
            raise ValueError("max_total_negative_share must lie in [0, 1].")
        if not (0.0 <= self.unk_lang_prob <= 1.0):
            raise ValueError(f"unk_lang_prob must lie in [0, 1]; got {self.unk_lang_prob}.")


@dataclass(frozen=True)
class NegativeDrawItem:
    """One selected negative or hard-positive draw with masking and routing flags."""

    record: NegativePoolRecord
    effective_lang: str
    lang_masked_to_unk: bool
    repeat_index: int
    occupational_loss_mask: int
    abstention_target: int | None
    eligible_for_multi_job_quota: bool
    eligible_for_d1_augmentation: bool

    def to_log_dict(self) -> dict[str, Any]:
        rec = self.record
        return {
            "record_id": rec.record_id,
            "source": rec.source,
            "lang": rec.lang,
            "effective_lang": self.effective_lang,
            "lang_masked_to_unk": self.lang_masked_to_unk,
            "script": rec.script,
            "generator": rec.generator,
            "generator_family": rec.generator_family,
            "parent_id": rec.parent_id,
            "seed": rec.seed,
            "reviewer": rec.reviewer,
            "outcome": rec.outcome,
            "origin": rec.origin,
            "is_synthetic": rec.is_synthetic,
            "repeat_index": self.repeat_index,
            "occupational_loss_mask": self.occupational_loss_mask,
            "abstention_target": self.abstention_target,
            "eligible_for_multi_job_quota": self.eligible_for_multi_job_quota,
            "eligible_for_d1_augmentation": self.eligible_for_d1_augmentation,
        }


@dataclass(frozen=True)
class NegativeExposureAuditReport:
    """Complete auditable exposure report for N3 negative & hard-positive draws."""

    epoch: int
    total_training_draws: int
    ordinary_training_draws: int
    real_negative_draws: int
    synthetic_negative_draws: int
    archived_synthetic_draws: int
    total_synthetic_draws: int
    total_negative_draws: int
    capped_synthetic_budget: int
    realized_synthetic_share: float
    realized_total_negative_share: float
    heldout_generator_families: tuple[str, ...]
    excluded_by_holdout_count: int
    unk_masked_negative_count: int
    unk_masked_negative_share: float
    hard_positive_draws: int
    unk_masked_hard_positive_count: int
    unk_masked_hard_positive_share: float
    by_source: Mapping[str, int]
    by_lang: Mapping[str, int]
    by_script: Mapping[str, int]
    by_generator: Mapping[str, int]
    by_generator_family: Mapping[str, int]
    by_outcome: Mapping[str, int]
    repeat_counts: Mapping[str, int]
    max_repeats: int
    entries: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "total_training_draws": self.total_training_draws,
            "ordinary_training_draws": self.ordinary_training_draws,
            "real_negative_draws": self.real_negative_draws,
            "synthetic_negative_draws": self.synthetic_negative_draws,
            "archived_synthetic_draws": self.archived_synthetic_draws,
            "total_synthetic_draws": self.total_synthetic_draws,
            "total_negative_draws": self.total_negative_draws,
            "capped_synthetic_budget": self.capped_synthetic_budget,
            "realized_synthetic_share": self.realized_synthetic_share,
            "realized_total_negative_share": self.realized_total_negative_share,
            "heldout_generator_families": list(self.heldout_generator_families),
            "excluded_by_holdout_count": self.excluded_by_holdout_count,
            "unk_masked_negative_count": self.unk_masked_negative_count,
            "unk_masked_negative_share": self.unk_masked_negative_share,
            "hard_positive_draws": self.hard_positive_draws,
            "unk_masked_hard_positive_count": self.unk_masked_hard_positive_count,
            "unk_masked_hard_positive_share": self.unk_masked_hard_positive_share,
            "by_source": dict(self.by_source),
            "by_lang": dict(self.by_lang),
            "by_script": dict(self.by_script),
            "by_generator": dict(self.by_generator),
            "by_generator_family": dict(self.by_generator_family),
            "by_outcome": dict(self.by_outcome),
            "repeat_counts": dict(self.repeat_counts),
            "max_repeats": self.max_repeats,
            "entries": list(self.entries),
        }


@dataclass(frozen=True)
class NegativeSelectionPlan:
    """Result of one epoch's controlled N3 draw selection."""

    negative_draws: tuple[NegativeDrawItem, ...]
    hard_positive_draws: tuple[NegativeDrawItem, ...]
    ordinary_training_draws: int
    audit: NegativeExposureAuditReport


class NegativeExposureController:
    """Enforces N3 exposure caps, generator-family holdouts, and independent unk masking."""

    def __init__(
        self,
        bundle: NegativePoolBundle | None = None,
        *,
        negatives: Sequence[NegativePoolRecord] = (),
        hard_positives: Sequence[NegativePoolRecord] = (),
        archived_synthetics: Sequence[NegativePoolRecord] = (),
        policy: NegativeExposurePolicy | None = None,
    ) -> None:
        self.policy = policy if policy is not None else NegativeExposurePolicy()

        all_neg: list[NegativePoolRecord] = []
        all_hp: list[NegativePoolRecord] = []
        if bundle is not None:
            all_neg.extend(bundle.negatives)
            all_neg.extend(bundle.archived_synthetics)
            all_hp.extend(bundle.hard_positives)
        all_neg.extend(negatives)
        all_neg.extend(archived_synthetics)
        all_hp.extend(hard_positives)

        self._all_negatives: tuple[NegativePoolRecord, ...] = tuple(all_neg)
        self._hard_positives: tuple[NegativePoolRecord, ...] = tuple(all_hp)

        # Partition negatives into training-eligible vs generator-family holdout stress test.
        heldout_fams = frozenset(f.strip().lower() for f in self.policy.heldout_generator_families)
        train_real: list[NegativePoolRecord] = []
        train_synth: list[NegativePoolRecord] = []
        stress: list[NegativePoolRecord] = []
        excluded_holdout = 0

        for rec in self._all_negatives:
            if rec.outcome != STATUS_NO_SIGNAL:
                continue
            fam_norm = rec.generator_family.strip().lower()
            rec_split_norm = _normalize_token_key(rec.split_recommendation or rec.split)
            if fam_norm in heldout_fams or rec_split_norm == "heldout_generator_stress":
                stress.append(rec)
                excluded_holdout += 1
                continue
            if not rec.is_training_eligible_split:
                excluded_holdout += 1
                continue
            if rec.is_synthetic or rec.is_archived_synthetic:
                if self.policy.require_reviewed_synthetic_negatives and not rec.is_reviewed:
                    continue
                train_synth.append(rec)
            else:
                if self.policy.require_reviewed_real_negatives and not rec.is_reviewed:
                    continue
                train_real.append(rec)

        self._train_real_negatives: tuple[NegativePoolRecord, ...] = tuple(train_real)
        self._train_synthetic_negatives: tuple[NegativePoolRecord, ...] = tuple(train_synth)
        self._stress_test_records: tuple[NegativePoolRecord, ...] = tuple(stress)
        self._excluded_by_holdout_count: int = excluded_holdout

        self._train_hard_positives: tuple[NegativePoolRecord, ...] = tuple(
            rec for rec in self._hard_positives if rec.is_training_eligible_split
        )
        self._eval_hard_positives: tuple[NegativePoolRecord, ...] = tuple(
            rec for rec in self._hard_positives if not rec.is_training_eligible_split
        )

    def training_real_negatives(self) -> tuple[NegativePoolRecord, ...]:
        return self._train_real_negatives

    def training_synthetic_negatives(self) -> tuple[NegativePoolRecord, ...]:
        """Includes both newly generated AND archived synthetic negatives under one cap."""
        return self._train_synthetic_negatives

    def stress_test_records(self) -> tuple[NegativePoolRecord, ...]:
        """Negatives held out by generator family or split_recommendation for stress evaluation."""
        return self._stress_test_records

    def hard_positives(self) -> tuple[NegativePoolRecord, ...]:
        """All loaded verified usable hard positives (including 'xqz smith 17')."""
        return self._hard_positives

    def training_hard_positives(self) -> tuple[NegativePoolRecord, ...]:
        """Training-eligible usable hard positives (excludes paired_hard_positive_eval, etc.)."""
        return self._train_hard_positives

    def eval_hard_positives(self) -> tuple[NegativePoolRecord, ...]:
        """Held-out evaluation hard positives (e.g. paired_hard_positive_eval)."""
        return self._eval_hard_positives

    @staticmethod
    def is_eligible_for_multi_job_quota(record: NegativePoolRecord) -> bool:
        return record.eligible_for_multi_job_quota

    @staticmethod
    def is_eligible_for_ordinary_augmentation(record: NegativePoolRecord) -> bool:
        return record.eligible_for_d1_augmentation

    def compute_synthetic_cap(self, total_training_draws: int) -> int:
        """Maximum combined (new + archived) synthetic negative draws for *total_training_draws*."""
        if total_training_draws <= 0 or self.policy.max_synthetic_share <= 0.0:
            return 0
        return int(math.floor(total_training_draws * self.policy.max_synthetic_share + 1e-12))

    def apply_independent_unk_mask(
        self,
        record: NegativePoolRecord,
        *,
        epoch: int = 0,
        draw_idx: int = 0,
    ) -> tuple[str, bool]:
        """Apply ``unk`` language masking identically to negatives and hard positives.

        Uses a deterministic per-record RNG keyed by ``(run_seed, epoch, record_id,
        draw_idx)`` without conditioning on negative vs hard-positive label so
        ``unk`` never correlates with the negative class.
        """
        norm_lang = normalize_language_tag(record.lang)
        if self.policy.unk_lang_prob <= 0.0:
            return norm_lang, False
        rng = make_record_rng(
            self.policy.run_seed,
            epoch,
            record.record_id,
            draw_idx,
            stream="n3_unk_lang",
        )
        if rng.random() < self.policy.unk_lang_prob:
            return DEFAULT_UNK_LANG, True
        return norm_lang, False

    def prepare_hard_positive_draws(
        self,
        *,
        epoch: int = 0,
        draw_offset: int = 0,
        only_train_split: bool = False,
    ) -> tuple[NegativeDrawItem, ...]:
        """Prepare hard positives with independent unk masking and preserved usability."""
        items: list[NegativeDrawItem] = []
        for idx, rec in enumerate(self._hard_positives):
            if only_train_split and not rec.is_training_eligible_split:
                continue
            if rec.outcome != STATUS_USABLE:
                raise NegativePoolValidationError(
                    f"Hard positive {rec.record_id!r} cannot have outcome={rec.outcome!r}."
                )
            eff_lang, masked = self.apply_independent_unk_mask(
                rec, epoch=epoch, draw_idx=draw_offset + idx
            )
            items.append(
                NegativeDrawItem(
                    record=rec,
                    effective_lang=eff_lang,
                    lang_masked_to_unk=masked,
                    repeat_index=1,
                    occupational_loss_mask=1,
                    abstention_target=0 if rec.is_reviewed else None,
                    eligible_for_multi_job_quota=True,
                    eligible_for_d1_augmentation=True,
                )
            )
        return tuple(items)

    def select_training_draws(
        self,
        total_training_draws: int,
        *,
        epoch: int = 0,
        draw_offset: int = 0,
        include_hard_positives_audit: bool = True,
    ) -> NegativeSelectionPlan:
        """Select capped N3 negative draws for one epoch, separate from D1 augmentation."""
        if total_training_draws < 0:
            raise ValueError(f"total_training_draws must be >= 0; got {total_training_draws}.")

        rng = make_record_rng(self.policy.run_seed, epoch, "n3_selection", draw_offset, stream="n3")

        # 1. Reviewed real negatives (start from reviewed real negatives).
        real_selected: list[NegativePoolRecord] = []
        if self.policy.include_real_negatives and self._train_real_negatives and total_training_draws > 0:
            if self.policy.max_real_negative_share is not None:
                real_cap = int(
                    math.floor(total_training_draws * self.policy.max_real_negative_share + 1e-12)
                )
            else:
                real_cap = min(len(self._train_real_negatives), total_training_draws)
            if real_cap > 0:
                pool = list(self._train_real_negatives)
                rng.shuffle(pool)
                if real_cap <= len(pool):
                    real_selected = pool[:real_cap]
                else:
                    # Cycle deterministically if budget exceeds pool size.
                    while len(real_selected) < real_cap:
                        chunk = list(pool)
                        rng.shuffle(chunk)
                        need = real_cap - len(real_selected)
                        real_selected.extend(chunk[:need])

        # 2. Combined synthetic + archived synthetic negatives strictly capped.
        synth_cap = self.compute_synthetic_cap(total_training_draws)
        synth_selected: list[NegativePoolRecord] = []
        if synth_cap > 0 and self._train_synthetic_negatives:
            pool = list(self._train_synthetic_negatives)
            rng.shuffle(pool)
            if synth_cap <= len(pool):
                synth_selected = pool[:synth_cap]
            else:
                while len(synth_selected) < synth_cap:
                    chunk = list(pool)
                    rng.shuffle(chunk)
                    need = synth_cap - len(synth_selected)
                    synth_selected.extend(chunk[:need])

        # 3. Optional total negative share cap (prefers keeping reviewed real negatives first).
        if self.policy.max_total_negative_share is not None:
            total_cap = int(
                math.floor(total_training_draws * self.policy.max_total_negative_share + 1e-12)
            )
            if len(real_selected) > total_cap:
                real_selected = real_selected[:total_cap]
                synth_selected = []
            elif len(real_selected) + len(synth_selected) > total_cap:
                synth_selected = synth_selected[: max(0, total_cap - len(real_selected))]

        combined = real_selected + synth_selected
        rng.shuffle(combined)

        # Build draw items with independent unk masking and per-record repeat tracking.
        repeat_counter: Counter[str] = Counter()
        neg_items: list[NegativeDrawItem] = []
        by_source: Counter[str] = Counter()
        by_lang: Counter[str] = Counter()
        by_script: Counter[str] = Counter()
        by_generator: Counter[str] = Counter()
        by_generator_family: Counter[str] = Counter()
        by_outcome: Counter[str] = Counter()

        real_draws = 0
        new_synth_draws = 0
        archived_synth_draws = 0
        unk_neg_count = 0

        for idx, rec in enumerate(combined):
            repeat_counter[rec.record_id] += 1
            eff_lang, masked = self.apply_independent_unk_mask(
                rec, epoch=epoch, draw_idx=draw_offset + idx
            )
            if masked:
                unk_neg_count += 1
            if rec.is_archived_synthetic:
                archived_synth_draws += 1
            elif rec.is_synthetic:
                new_synth_draws += 1
            else:
                real_draws += 1

            by_source[rec.source] += 1
            by_lang[rec.lang] += 1
            by_script[rec.script] += 1
            by_generator[rec.generator] += 1
            by_generator_family[rec.generator_family] += 1
            by_outcome[rec.outcome] += 1

            neg_items.append(
                NegativeDrawItem(
                    record=rec,
                    effective_lang=eff_lang,
                    lang_masked_to_unk=masked,
                    repeat_index=repeat_counter[rec.record_id],
                    occupational_loss_mask=0,
                    abstention_target=rec.abstention_target,
                    eligible_for_multi_job_quota=False,
                    eligible_for_d1_augmentation=False,
                )
            )

        hp_items: tuple[NegativeDrawItem, ...] = (
            self.prepare_hard_positive_draws(epoch=epoch, draw_offset=draw_offset)
            if include_hard_positives_audit
            else ()
        )
        unk_hp_count = sum(1 for item in hp_items if item.lang_masked_to_unk)

        total_synth_draws = new_synth_draws + archived_synth_draws
        total_neg_draws = len(neg_items)
        ordinary_draws = max(0, total_training_draws - total_neg_draws)

        audit = NegativeExposureAuditReport(
            epoch=epoch,
            total_training_draws=total_training_draws,
            ordinary_training_draws=ordinary_draws,
            real_negative_draws=real_draws,
            synthetic_negative_draws=new_synth_draws,
            archived_synthetic_draws=archived_synth_draws,
            total_synthetic_draws=total_synth_draws,
            total_negative_draws=total_neg_draws,
            capped_synthetic_budget=synth_cap,
            realized_synthetic_share=(
                total_synth_draws / total_training_draws if total_training_draws else 0.0
            ),
            realized_total_negative_share=(
                total_neg_draws / total_training_draws if total_training_draws else 0.0
            ),
            heldout_generator_families=tuple(sorted(self.policy.heldout_generator_families)),
            excluded_by_holdout_count=self._excluded_by_holdout_count,
            unk_masked_negative_count=unk_neg_count,
            unk_masked_negative_share=(unk_neg_count / total_neg_draws if total_neg_draws else 0.0),
            hard_positive_draws=len(hp_items),
            unk_masked_hard_positive_count=unk_hp_count,
            unk_masked_hard_positive_share=(unk_hp_count / len(hp_items) if hp_items else 0.0),
            by_source=dict(by_source),
            by_lang=dict(by_lang),
            by_script=dict(by_script),
            by_generator=dict(by_generator),
            by_generator_family=dict(by_generator_family),
            by_outcome=dict(by_outcome),
            repeat_counts=dict(repeat_counter),
            max_repeats=max(repeat_counter.values(), default=0),
            entries=tuple(item.to_log_dict() for item in neg_items),
        )

        return NegativeSelectionPlan(
            negative_draws=tuple(neg_items),
            hard_positive_draws=hp_items,
            ordinary_training_draws=ordinary_draws,
            audit=audit,
        )
