"""Shared pre-encoder, source-aware no-signal screening and routing (Package N1/N2).

Applied to RAW occupation titles BEFORE text normalization, language prefixing,
deduplication, or encoder/decoder invocation.

Follows the exact N2 decision order:
1. Missing / empty / whitespace -> ``input_status="missing"``, empty codes,
   no inferred occupation (literal ``"NA"`` preserved for source-specific rules).
2. Source-configured ditto marks, continuation signs, numeric IDs, or source
   placeholders -> source dictionary if configured, else
   ``input_status="needs_context"`` (never guess previous occupation).
3. Digits-only (Unicode decimal digits ``Nd`` + whitespace) or punctuation-only
   (Unicode punctuation ``P*`` + whitespace) in a documented free-text policy ->
   ``input_status="no_signal"`` with ``reason="digits_only"`` or
   ``"punctuation_only"``, skip encoder.
4. Mixed numbers/marks/symbols without Unicode letters (e.g. ``12/34``, ``£5``,
   ``+++``) -> documented source rule or ``input_status="needs_review"``
   (never blindly treated as confirmed ``no_signal``).
5. Letter-bearing titles and hard positives (``Ag. lab.``, ``M.D.``,
   ``PRIVATE 1/16 REGIMENT``, ``...SERVANT``, ``農``, ``smith/baker``,
   ``retired``, ``xqz smith 17``, etc.) -> ``input_status="usable"``, ordinary
   coding path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any, Mapping, Sequence
import unicodedata

from .input_profiles import HARD_MAX_PREDICTED_CODES, is_missing_raw_value
from .pst2_lookup import (
    PST2_NO_SIGNAL_SINGLETON_CURIE,
    PST2Lookup,
)


NO_SIGNAL_POLICY_VERSION = "pst2_no_signal_v1"

STATUS_MISSING = "missing"
STATUS_NEEDS_CONTEXT = "needs_context"
STATUS_NO_SIGNAL = "no_signal"
STATUS_NEEDS_REVIEW = "needs_review"
STATUS_USABLE = "usable"

VALID_INPUT_STATUSES = frozenset(
    {
        STATUS_MISSING,
        STATUS_NEEDS_CONTEXT,
        STATUS_NO_SIGNAL,
        STATUS_NEEDS_REVIEW,
        STATUS_USABLE,
    }
)


@dataclass(frozen=True)
class SourceDictionaryEntry:
    """Explicit source-level resolution for a configured token, ID, or symbol rule."""

    input_status: str = STATUS_USABLE
    reason: str = "source_dictionary_mapped"
    resolved_text: str | None = None
    uuids: tuple[str, ...] = ()
    skip_encoder: bool | None = None

    def __post_init__(self) -> None:
        if self.input_status not in VALID_INPUT_STATUSES:
            raise ValueError(
                f"Invalid input_status {self.input_status!r}; "
                f"expected one of {sorted(VALID_INPUT_STATUSES)}."
            )
        if len(self.uuids) > HARD_MAX_PREDICTED_CODES:
            raise ValueError(
                f"SourceDictionaryEntry.uuids has {len(self.uuids)} entries, "
                f"exceeding hard maximum {HARD_MAX_PREDICTED_CODES}."
            )


@dataclass(frozen=True)
class MixedSymbolRule:
    """Documented regex rule for mixed non-letter strings (e.g., wages, dates)."""

    name: str
    pattern: str
    entry: SourceDictionaryEntry


@dataclass(frozen=True)
class SourcePolicy:
    """Source-aware pre-encoder screening policy (N1/N2)."""

    name: str = "free_text_status_only"
    policy_version: str = NO_SIGNAL_POLICY_VERSION
    system: str = "pst"
    emit_singleton_on_no_signal: bool = False
    singleton_uuid: str = PST2_NO_SIGNAL_SINGLETON_CURIE
    treat_digits_as_numeric_id: bool = False
    numeric_id_regex: str | None = None
    allow_digits_only_no_signal: bool = True
    allow_punctuation_only_no_signal: bool = True
    ditto_marks: frozenset[str] = frozenset()
    continuation_signs: frozenset[str] = frozenset()
    source_placeholders: frozenset[str] = frozenset()
    case_insensitive_source_tokens: bool = False
    source_dictionary: Mapping[str, SourceDictionaryEntry | str] = field(default_factory=dict)
    mixed_symbol_rules: tuple[MixedSymbolRule, ...] = ()

    def __post_init__(self) -> None:
        norm_system = str(self.system).strip().lower()
        object.__setattr__(self, "system", norm_system)
        if norm_system == "hisco" and self.emit_singleton_on_no_signal:
            raise ValueError(
                "PST2 no-signal singleton emission MUST NOT be enabled for HISCO policies."
            )

    def cache_key(self, *, scheme_digest: str | None = None) -> str:
        """Return a deterministic digest identifying this source policy for caching."""
        payload = {
            "name": self.name,
            "policy_version": self.policy_version,
            "system": self.system,
            "emit_singleton_on_no_signal": self.emit_singleton_on_no_signal,
            "singleton_uuid": self.singleton_uuid if self.emit_singleton_on_no_signal else None,
            "treat_digits_as_numeric_id": self.treat_digits_as_numeric_id,
            "numeric_id_regex": self.numeric_id_regex,
            "allow_digits_only_no_signal": self.allow_digits_only_no_signal,
            "allow_punctuation_only_no_signal": self.allow_punctuation_only_no_signal,
            "ditto_marks": sorted(self.ditto_marks),
            "continuation_signs": sorted(self.continuation_signs),
            "source_placeholders": sorted(self.source_placeholders),
            "case_insensitive_source_tokens": self.case_insensitive_source_tokens,
            "source_dictionary": sorted(
                (
                    k,
                    v
                    if isinstance(v, str)
                    else {
                        "input_status": v.input_status,
                        "reason": v.reason,
                        "resolved_text": v.resolved_text,
                        "uuids": list(v.uuids),
                        "skip_encoder": v.skip_encoder,
                    },
                )
                for k, v in self.source_dictionary.items()
            ),
            "mixed_symbol_rules": [
                {
                    "name": rule.name,
                    "pattern": rule.pattern,
                    "input_status": rule.entry.input_status,
                    "reason": rule.entry.reason,
                    "resolved_text": rule.entry.resolved_text,
                    "uuids": list(rule.entry.uuids),
                }
                for rule in self.mixed_symbol_rules
            ],
            "scheme_digest": scheme_digest if self.system != "hisco" else None,
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class NoSignalDecision:
    """Structured pre-encoder routing outcome (never fabricates model confidence)."""

    raw_text: str | None
    input_status: str
    reason: str
    decision_method: str
    policy_version: str
    scheme_digest: str | None
    learned_score: float | None = None
    codes: tuple[str, ...] = ()
    machine_codes: tuple[str, ...] = ()
    uris: tuple[str, ...] = ()
    skip_encoder: bool = False
    resolved_text: str | None = None
    policy_name: str = ""
    system: str = "pst"

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "input_status": self.input_status,
            "reason": self.reason,
            "decision_method": self.decision_method,
            "policy_version": self.policy_version,
            "scheme_digest": self.scheme_digest,
            "learned_score": self.learned_score,
            "codes": list(self.codes),
            "machine_codes": list(self.machine_codes),
            "uris": list(self.uris),
            "skip_encoder": self.skip_encoder,
            "resolved_text": self.resolved_text,
            "policy_name": self.policy_name,
            "system": self.system,
        }


DEFAULT_FREE_TEXT_POLICY = SourcePolicy(
    name="free_text_status_only",
    policy_version=NO_SIGNAL_POLICY_VERSION,
    system="pst",
    emit_singleton_on_no_signal=False,
    treat_digits_as_numeric_id=False,
    allow_digits_only_no_signal=True,
    allow_punctuation_only_no_signal=True,
)

HISCO_PASSTHROUGH_POLICY = SourcePolicy(
    name="hisco_passthrough",
    policy_version=NO_SIGNAL_POLICY_VERSION,
    system="hisco",
    emit_singleton_on_no_signal=False,
    treat_digits_as_numeric_id=False,
    allow_digits_only_no_signal=False,
    allow_punctuation_only_no_signal=False,
)


def make_free_text_policy(
    *,
    name: str = "free_text_status_only",
    emit_singleton_on_no_signal: bool = False,
    singleton_uuid: str = PST2_NO_SIGNAL_SINGLETON_CURIE,
    ditto_marks: Sequence[str] = (),
    continuation_signs: Sequence[str] = (),
    source_placeholders: Sequence[str] = (),
    case_insensitive_source_tokens: bool = False,
    source_dictionary: Mapping[str, SourceDictionaryEntry | str] | None = None,
    mixed_symbol_rules: Sequence[MixedSymbolRule] = (),
    allow_digits_only_no_signal: bool = True,
    allow_punctuation_only_no_signal: bool = True,
    policy_version: str = NO_SIGNAL_POLICY_VERSION,
) -> SourcePolicy:
    """Build a documented free-text PST2 screening policy (singleton opt-in defaults False)."""
    return SourcePolicy(
        name=name,
        policy_version=policy_version,
        system="pst",
        emit_singleton_on_no_signal=emit_singleton_on_no_signal,
        singleton_uuid=singleton_uuid,
        treat_digits_as_numeric_id=False,
        allow_digits_only_no_signal=allow_digits_only_no_signal,
        allow_punctuation_only_no_signal=allow_punctuation_only_no_signal,
        ditto_marks=frozenset(unicodedata.normalize("NFC", s).strip() for s in ditto_marks),
        continuation_signs=frozenset(unicodedata.normalize("NFC", s).strip() for s in continuation_signs),
        source_placeholders=frozenset(unicodedata.normalize("NFC", s).strip() for s in source_placeholders),
        case_insensitive_source_tokens=case_insensitive_source_tokens,
        source_dictionary=dict(source_dictionary) if source_dictionary else {},
        mixed_symbol_rules=tuple(mixed_symbol_rules),
    )


def make_numeric_id_policy(
    *,
    name: str = "numeric_id_source",
    source_dictionary: Mapping[str, SourceDictionaryEntry | str] | None = None,
    numeric_id_regex: str | None = None,
    ditto_marks: Sequence[str] = (),
    continuation_signs: Sequence[str] = (),
    source_placeholders: Sequence[str] = (),
    case_insensitive_source_tokens: bool = False,
    mixed_symbol_rules: Sequence[MixedSymbolRule] = (),
    allow_punctuation_only_no_signal: bool = True,
    emit_singleton_on_no_signal: bool = False,
    singleton_uuid: str = PST2_NO_SIGNAL_SINGLETON_CURIE,
    policy_version: str = NO_SIGNAL_POLICY_VERSION,
) -> SourcePolicy:
    """Build a source policy where numeric strings represent source IDs, not no-signal junk."""
    return SourcePolicy(
        name=name,
        policy_version=policy_version,
        system="pst",
        emit_singleton_on_no_signal=emit_singleton_on_no_signal,
        singleton_uuid=singleton_uuid,
        treat_digits_as_numeric_id=True,
        numeric_id_regex=numeric_id_regex,
        allow_digits_only_no_signal=False,
        allow_punctuation_only_no_signal=allow_punctuation_only_no_signal,
        ditto_marks=frozenset(unicodedata.normalize("NFC", s).strip() for s in ditto_marks),
        continuation_signs=frozenset(unicodedata.normalize("NFC", s).strip() for s in continuation_signs),
        source_placeholders=frozenset(unicodedata.normalize("NFC", s).strip() for s in source_placeholders),
        case_insensitive_source_tokens=case_insensitive_source_tokens,
        source_dictionary=dict(source_dictionary) if source_dictionary else {},
        mixed_symbol_rules=tuple(mixed_symbol_rules),
    )


def is_digits_only(text: str) -> bool:
    """Return True if all non-whitespace chars are Unicode decimal digits (category ``Nd``)."""
    non_ws = [ch for ch in text if not ch.isspace()]
    return bool(non_ws) and all(unicodedata.category(ch) == "Nd" for ch in non_ws)


def is_punctuation_only(text: str) -> bool:
    """Return True if all non-whitespace chars are Unicode punctuation (category ``P*``)."""
    non_ws = [ch for ch in text if not ch.isspace()]
    return bool(non_ws) and all(unicodedata.category(ch).startswith("P") for ch in non_ws)


def has_unicode_letter(text: str) -> bool:
    """Return True if text contains at least one Unicode letter (category ``L*``)."""
    return any(unicodedata.category(ch).startswith("L") for ch in text)


def _match_token_set(token: str, token_set: frozenset[str], *, case_insensitive: bool) -> bool:
    if not token_set:
        return False
    if token in token_set:
        return True
    if case_insensitive:
        folded = token.casefold()
        return any(candidate.casefold() == folded for candidate in token_set)
    return False


def _lookup_source_dictionary(
    token: str,
    source_dictionary: Mapping[str, SourceDictionaryEntry | str],
    *,
    case_insensitive: bool,
) -> SourceDictionaryEntry | None:
    if not source_dictionary:
        return None
    raw_hit = source_dictionary.get(token)
    if raw_hit is None and case_insensitive:
        folded = token.casefold()
        for key, value in source_dictionary.items():
            if unicodedata.normalize("NFC", key).strip().casefold() == folded:
                raw_hit = value
                break
    if raw_hit is None:
        return None
    if isinstance(raw_hit, str):
        return SourceDictionaryEntry(
            input_status=STATUS_USABLE,
            reason="source_dictionary_mapped",
            resolved_text=raw_hit,
            skip_encoder=False,
        )
    return raw_hit


def _resolve_dictionary_entry(
    raw_str: str,
    entry: SourceDictionaryEntry,
    *,
    policy: SourcePolicy,
    lookup: PST2Lookup | None,
    scheme_digest: str | None,
    decision_method: str,
) -> NoSignalDecision:
    codes: list[str] = []
    machine_codes: list[str] = []
    uris: list[str] = []
    if entry.uuids:
        if policy.system == "hisco":
            raise ValueError("Cannot resolve PST2 UUIDs under a HISCO policy.")
        if lookup is None:
            raise ValueError(
                "An active PST2Lookup is required to resolve source_dictionary UUIDs dynamically."
            )
        for uid in entry.uuids:
            rec = lookup.require_uuid(uid)
            codes.append(rec.exact_code)
            machine_codes.append(rec.machine_code)
            uris.append(rec.curie)
        if len(uris) > HARD_MAX_PREDICTED_CODES:
            raise ValueError(
                f"Resolved source dictionary entry has {len(uris)} URIs, "
                f"exceeding hard maximum {HARD_MAX_PREDICTED_CODES}."
            )
    elif entry.input_status == STATUS_NO_SIGNAL and policy.emit_singleton_on_no_signal:
        if policy.system == "hisco":
            raise ValueError("PST2 no-signal singleton emission MUST NOT be applied to HISCO.")
        if lookup is None:
            raise ValueError(
                "An active PST2Lookup is required when emit_singleton_on_no_signal=True so "
                "the singleton UUID is resolved dynamically rather than hardcoded."
            )
        rec = lookup.resolve_singleton_no_signal(policy.singleton_uuid)
        codes.append(rec.exact_code)
        machine_codes.append(rec.machine_code)
        uris.append(rec.curie)

    if entry.skip_encoder is not None:
        skip = entry.skip_encoder
    elif uris:
        skip = True
    else:
        skip = entry.input_status != STATUS_USABLE

    return NoSignalDecision(
        raw_text=raw_str,
        input_status=entry.input_status,
        reason=entry.reason,
        decision_method=decision_method,
        policy_version=policy.policy_version,
        scheme_digest=scheme_digest,
        learned_score=None,
        codes=tuple(codes),
        machine_codes=tuple(machine_codes),
        uris=tuple(uris),
        skip_encoder=skip,
        resolved_text=entry.resolved_text,
        policy_name=policy.name,
        system=policy.system,
    )


def _build_no_signal_decision(
    raw_str: str,
    reason: str,
    *,
    policy: SourcePolicy,
    lookup: PST2Lookup | None,
    scheme_digest: str | None,
) -> NoSignalDecision:
    codes: tuple[str, ...] = ()
    machine_codes: tuple[str, ...] = ()
    uris: tuple[str, ...] = ()

    if policy.emit_singleton_on_no_signal:
        if policy.system == "hisco":
            raise ValueError("PST2 no-signal singleton emission MUST NOT be applied to HISCO.")
        if lookup is None:
            raise ValueError(
                "An active PST2Lookup is required when emit_singleton_on_no_signal=True so "
                "the singleton UUID is resolved dynamically rather than hardcoded."
            )
        rec = lookup.resolve_singleton_no_signal(policy.singleton_uuid)
        codes = (rec.exact_code,)
        machine_codes = (rec.machine_code,)
        uris = (rec.curie,)

    return NoSignalDecision(
        raw_text=raw_str,
        input_status=STATUS_NO_SIGNAL,
        reason=reason,
        decision_method="rule",
        policy_version=policy.policy_version,
        scheme_digest=scheme_digest,
        learned_score=None,
        codes=codes,
        machine_codes=machine_codes,
        uris=uris,
        skip_encoder=True,
        resolved_text=None,
        policy_name=policy.name,
        system=policy.system,
    )


def screen_input(
    raw_text: object,
    *,
    policy: SourcePolicy = DEFAULT_FREE_TEXT_POLICY,
    lookup: PST2Lookup | None = None,
) -> NoSignalDecision:
    """Screen a single RAW occupation string in exact N2 order before encoding.

    Never fabricates model confidence (``learned_score=None`` for all rule
    decisions) and never applies PST2 no-signal fallback to HISCO.
    """
    is_hisco = policy.system == "hisco"
    scheme_digest = None if is_hisco else (lookup.sha256 if lookup is not None else None)

    # Step 1: Missing, empty, or whitespace-only (preserve literal "NA" for source rules).
    if is_missing_raw_value(raw_text):
        return NoSignalDecision(
            raw_text=None,
            input_status=STATUS_MISSING,
            reason="missing_value",
            decision_method="rule",
            policy_version=policy.policy_version,
            scheme_digest=scheme_digest,
            learned_score=None,
            codes=(),
            machine_codes=(),
            uris=(),
            skip_encoder=True,
            resolved_text=None,
            policy_name=policy.name,
            system=policy.system,
        )

    raw_str = str(raw_text)
    if raw_str.strip() == "":
        return NoSignalDecision(
            raw_text=raw_str,
            input_status=STATUS_MISSING,
            reason="empty_or_whitespace",
            decision_method="rule",
            policy_version=policy.policy_version,
            scheme_digest=scheme_digest,
            learned_score=None,
            codes=(),
            machine_codes=(),
            uris=(),
            skip_encoder=True,
            resolved_text=None,
            policy_name=policy.name,
            system=policy.system,
        )

    # Strict HISCO isolation: never apply PST2 no-signal fallback or singleton UUID to HISCO.
    if is_hisco:
        return NoSignalDecision(
            raw_text=raw_str,
            input_status=STATUS_USABLE,
            reason="hisco_passthrough",
            decision_method="rule",
            policy_version=policy.policy_version,
            scheme_digest=None,
            learned_score=None,
            codes=(),
            machine_codes=(),
            uris=(),
            skip_encoder=False,
            resolved_text=None,
            policy_name=policy.name,
            system="hisco",
        )

    trimmed_nfc = unicodedata.normalize("NFC", raw_str).strip()

    # Step 2: Source dictionary, ditto marks, continuation signs, placeholders, numeric IDs.
    dict_entry = _lookup_source_dictionary(
        trimmed_nfc,
        policy.source_dictionary,
        case_insensitive=policy.case_insensitive_source_tokens,
    )
    if dict_entry is not None:
        return _resolve_dictionary_entry(
            raw_str,
            dict_entry,
            policy=policy,
            lookup=lookup,
            scheme_digest=scheme_digest,
            decision_method="source_dictionary",
        )

    if _match_token_set(
        trimmed_nfc,
        policy.ditto_marks,
        case_insensitive=policy.case_insensitive_source_tokens,
    ):
        return NoSignalDecision(
            raw_text=raw_str,
            input_status=STATUS_NEEDS_CONTEXT,
            reason="source_ditto_mark",
            decision_method="rule",
            policy_version=policy.policy_version,
            scheme_digest=scheme_digest,
            learned_score=None,
            skip_encoder=True,
            policy_name=policy.name,
            system=policy.system,
        )

    if _match_token_set(
        trimmed_nfc,
        policy.continuation_signs,
        case_insensitive=policy.case_insensitive_source_tokens,
    ):
        return NoSignalDecision(
            raw_text=raw_str,
            input_status=STATUS_NEEDS_CONTEXT,
            reason="source_continuation_sign",
            decision_method="rule",
            policy_version=policy.policy_version,
            scheme_digest=scheme_digest,
            learned_score=None,
            skip_encoder=True,
            policy_name=policy.name,
            system=policy.system,
        )

    if _match_token_set(
        trimmed_nfc,
        policy.source_placeholders,
        case_insensitive=policy.case_insensitive_source_tokens,
    ):
        return NoSignalDecision(
            raw_text=raw_str,
            input_status=STATUS_NEEDS_CONTEXT,
            reason="source_placeholder",
            decision_method="rule",
            policy_version=policy.policy_version,
            scheme_digest=scheme_digest,
            learned_score=None,
            skip_encoder=True,
            policy_name=policy.name,
            system=policy.system,
        )

    if policy.treat_digits_as_numeric_id:
        is_num_id = is_digits_only(trimmed_nfc) or (
            policy.numeric_id_regex is not None
            and re.fullmatch(policy.numeric_id_regex, trimmed_nfc) is not None
        )
        if is_num_id:
            return NoSignalDecision(
                raw_text=raw_str,
                input_status=STATUS_NEEDS_CONTEXT,
                reason="source_numeric_id",
                decision_method="rule",
                policy_version=policy.policy_version,
                scheme_digest=scheme_digest,
                learned_score=None,
                skip_encoder=True,
                policy_name=policy.name,
                system=policy.system,
            )

    # Step 3: Digits-only (Nd + whitespace) or punctuation-only (P* + whitespace).
    if is_digits_only(trimmed_nfc):
        if policy.allow_digits_only_no_signal:
            return _build_no_signal_decision(
                raw_str,
                "digits_only",
                policy=policy,
                lookup=lookup,
                scheme_digest=scheme_digest,
            )
        return NoSignalDecision(
            raw_text=raw_str,
            input_status=STATUS_NEEDS_REVIEW,
            reason="digits_only_review",
            decision_method="rule",
            policy_version=policy.policy_version,
            scheme_digest=scheme_digest,
            learned_score=None,
            skip_encoder=True,
            policy_name=policy.name,
            system=policy.system,
        )

    if is_punctuation_only(trimmed_nfc):
        if policy.allow_punctuation_only_no_signal:
            return _build_no_signal_decision(
                raw_str,
                "punctuation_only",
                policy=policy,
                lookup=lookup,
                scheme_digest=scheme_digest,
            )
        return NoSignalDecision(
            raw_text=raw_str,
            input_status=STATUS_NEEDS_REVIEW,
            reason="punctuation_only_review",
            decision_method="rule",
            policy_version=policy.policy_version,
            scheme_digest=scheme_digest,
            learned_score=None,
            skip_encoder=True,
            policy_name=policy.name,
            system=policy.system,
        )

    # Step 4: Mixed numbers/marks/symbols without any Unicode letter (12/34, £5, +++).
    if not has_unicode_letter(trimmed_nfc):
        for rule in policy.mixed_symbol_rules:
            if re.fullmatch(rule.pattern, trimmed_nfc) is not None:
                return _resolve_dictionary_entry(
                    raw_str,
                    rule.entry,
                    policy=policy,
                    lookup=lookup,
                    scheme_digest=scheme_digest,
                    decision_method=f"source_rule:{rule.name}",
                )
        return NoSignalDecision(
            raw_text=raw_str,
            input_status=STATUS_NEEDS_REVIEW,
            reason="mixed_non_letter_symbols",
            decision_method="rule",
            policy_version=policy.policy_version,
            scheme_digest=scheme_digest,
            learned_score=None,
            codes=(),
            machine_codes=(),
            uris=(),
            skip_encoder=True,
            resolved_text=None,
            policy_name=policy.name,
            system=policy.system,
        )

    # Step 5: Protect hard positives and all letter-bearing titles -> ordinary coding path.
    return NoSignalDecision(
        raw_text=raw_str,
        input_status=STATUS_USABLE,
        reason="usable_text",
        decision_method="rule",
        policy_version=policy.policy_version,
        scheme_digest=scheme_digest,
        learned_score=None,
        codes=(),
        machine_codes=(),
        uris=(),
        skip_encoder=False,
        resolved_text=None,
        policy_name=policy.name,
        system=policy.system,
    )


def screen_batch(
    raw_texts: Sequence[object],
    *,
    policy: SourcePolicy = DEFAULT_FREE_TEXT_POLICY,
    lookup: PST2Lookup | None = None,
) -> list[NoSignalDecision]:
    """Screen a batch of raw occupation strings, preserving exact count and row order."""
    return [screen_input(value, policy=policy, lookup=lookup) for value in raw_texts]
