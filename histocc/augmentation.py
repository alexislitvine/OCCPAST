"""Controlled training-only augmentation and verified synthetic combinations (Package D1).

Replaces indiscriminate legacy character/word attacks on the ``pst2_v2`` path with
a policy-driven, deterministic, auditable augmenter:
- Versioned 11-language connector & script-specific spacing/punctuation table
  (``LANG_CONNECTORS_V1``) covering ``en, es, fr, de, it, zh, ja, sv, da, pl, ru``
  (including Russian ``"и"`` and CJK connectors without erroneous ASCII spaces).
  Composition is disabled for unsupported languages (never falls back to ``"and"``).
- Provisional pilot budgets per 100 ordinary training rows (after separate N3
  allocation): 80 original, 8 OCR/handwriting, 6 punctuation/spacing,
  4 abbreviation/case, <=2 verified combinations. Unused or disabled budgets
  return to original. Composition stays OFF until source provenance is provided.
- Deterministic per-record RNG seeded from ``(run_seed, epoch, record_id, draw_idx)``
  so edits are invariant to DataLoader worker count while varying reproducibly
  across epochs and repeated draws.
- Guardrails protecting short titles, military ranks/units, initials, names,
  numbers, ambiguous abbreviations, non-Latin scripts, held-out keys, known
  conflicting titles, slot capacity (<=5), and CANINE input length (<=128).
- Refuses double-combining any record already carrying ``synthetic_combination=1``.
- Independent ``unk`` language masking logged separately from text edits.
- Zero stochastic transformations on non-training splits (val/calibration/test).

Pure-Python implementation: importable without ``torch`` or ``pandas``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import random
import re
from typing import Any, Mapping, Sequence
import unicodedata

from .attacker import assert_no_stacked_augmentation
from .input_profiles import (
    DEFAULT_MAX_INPUT_LEN,
    DEFAULT_UNK_LANG,
    PST2_V2_PROFILE,
    build_model_input,
    make_grouping_key,
    normalize_input_text,
    normalize_language_tag,
)
from .no_signal import STATUS_USABLE, has_unicode_letter, screen_input
from .pst2_lookup import CANONICAL_PST2_SLOT_CAPACITY


LANG_CONNECTORS_VERSION = "v1"
HISTORICAL_REPLAY_SEED = 20260514

SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "en",
    "es",
    "fr",
    "de",
    "it",
    "zh",
    "ja",
    "sv",
    "da",
    "pl",
    "ru",
)

# Operator identifiers.
OP_ORIGINAL = "original"
OP_OCR_HANDWRITING = "ocr_handwriting"
OP_PUNCTUATION_SPACING = "punctuation_spacing"
OP_ABBREVIATION = "abbreviation"
OP_HISTORICAL_SPELLING_CASE = "historical_spelling_case"
OP_VERIFIED_COMBINATION = "verified_combination"

ALL_OPERATORS: tuple[str, ...] = (
    OP_ORIGINAL,
    OP_OCR_HANDWRITING,
    OP_PUNCTUATION_SPACING,
    OP_ABBREVIATION,
    OP_HISTORICAL_SPELLING_CASE,
    OP_VERIFIED_COMBINATION,
)


class DoubleCombinationError(ValueError):
    """Raised when synthetic combination is attempted on a row with synthetic_combination=1."""


class AugmentationGuardError(ValueError):
    """Raised when active text-mutating augmentation is requested without required leakage/conflict guards."""


@dataclass(frozen=True)
class LanguageConnectorSpec:
    """Versioned script-aware connectors, punctuation, and join templates for one language."""

    lang: str
    script: str
    primary_conjunction: str
    conjunctions: tuple[str, ...]
    separators: tuple[str, ...]
    clause_punctuation: tuple[str, ...]
    uses_ascii_word_spaces: bool
    join_templates: tuple[str, ...]
    is_bicameral: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "lang": self.lang,
            "script": self.script,
            "primary_conjunction": self.primary_conjunction,
            "conjunctions": list(self.conjunctions),
            "separators": list(self.separators),
            "clause_punctuation": list(self.clause_punctuation),
            "uses_ascii_word_spaces": self.uses_ascii_word_spaces,
            "join_templates": list(self.join_templates),
            "is_bicameral": self.is_bicameral,
        }


LANG_CONNECTORS_V1: dict[str, LanguageConnectorSpec] = {
    "en": LanguageConnectorSpec(
        lang="en",
        script="latin",
        primary_conjunction="and",
        conjunctions=("and", "&"),
        separators=(", ", " & ", " / ", "; "),
        clause_punctuation=(",", "&", "/", ";"),
        uses_ascii_word_spaces=True,
        join_templates=("{a} and {b}", "{a}, {b}", "{a} & {b}", "{a} / {b}"),
        is_bicameral=True,
    ),
    "es": LanguageConnectorSpec(
        lang="es",
        script="latin",
        primary_conjunction="y",
        conjunctions=("y", "e"),
        separators=(", ", " / ", "; "),
        clause_punctuation=(",", "/", ";"),
        uses_ascii_word_spaces=True,
        join_templates=("{a} y {b}", "{a}, {b}", "{a} / {b}"),
        is_bicameral=True,
    ),
    "fr": LanguageConnectorSpec(
        lang="fr",
        script="latin",
        primary_conjunction="et",
        conjunctions=("et",),
        separators=(", ", " / ", "; "),
        clause_punctuation=(",", "/", ";"),
        uses_ascii_word_spaces=True,
        join_templates=("{a} et {b}", "{a}, {b}", "{a} / {b}"),
        is_bicameral=True,
    ),
    "de": LanguageConnectorSpec(
        lang="de",
        script="latin",
        primary_conjunction="und",
        conjunctions=("und", "&"),
        separators=(", ", " & ", " / ", "; "),
        clause_punctuation=(",", "&", "/", ";"),
        uses_ascii_word_spaces=True,
        join_templates=("{a} und {b}", "{a}, {b}", "{a} & {b}", "{a} / {b}"),
        is_bicameral=True,
    ),
    "it": LanguageConnectorSpec(
        lang="it",
        script="latin",
        primary_conjunction="e",
        conjunctions=("e", "ed"),
        separators=(", ", " / ", "; "),
        clause_punctuation=(",", "/", ";"),
        uses_ascii_word_spaces=True,
        join_templates=("{a} e {b}", "{a}, {b}", "{a} / {b}"),
        is_bicameral=True,
    ),
    "zh": LanguageConnectorSpec(
        lang="zh",
        script="han",
        primary_conjunction="和",
        conjunctions=("和", "及", "与"),
        separators=("、", "，", "／"),
        clause_punctuation=("、", "，", "／", "・"),
        uses_ascii_word_spaces=False,
        join_templates=("{a}和{b}", "{a}、{b}", "{a}，{b}", "{a}及{b}"),
        is_bicameral=False,
    ),
    "ja": LanguageConnectorSpec(
        lang="ja",
        script="japanese_mixed",
        primary_conjunction="と",
        conjunctions=("と", "及び"),
        separators=("・", "、", "，", "／"),
        clause_punctuation=("・", "、", "，", "／"),
        uses_ascii_word_spaces=False,
        join_templates=("{a}と{b}", "{a}・{b}", "{a}、{b}", "{a}／{b}"),
        is_bicameral=False,
    ),
    "sv": LanguageConnectorSpec(
        lang="sv",
        script="latin",
        primary_conjunction="och",
        conjunctions=("och", "&"),
        separators=(", ", " / ", " & ", "; "),
        clause_punctuation=(",", "&", "/", ";"),
        uses_ascii_word_spaces=True,
        join_templates=("{a} och {b}", "{a}, {b}", "{a} / {b}"),
        is_bicameral=True,
    ),
    "da": LanguageConnectorSpec(
        lang="da",
        script="latin",
        primary_conjunction="og",
        conjunctions=("og", "&"),
        separators=(", ", " / ", " & ", "; "),
        clause_punctuation=(",", "&", "/", ";"),
        uses_ascii_word_spaces=True,
        join_templates=("{a} og {b}", "{a}, {b}", "{a} / {b}"),
        is_bicameral=True,
    ),
    "pl": LanguageConnectorSpec(
        lang="pl",
        script="latin",
        primary_conjunction="i",
        conjunctions=("i", "oraz"),
        separators=(", ", " / ", "; "),
        clause_punctuation=(",", "/", ";"),
        uses_ascii_word_spaces=True,
        join_templates=("{a} i {b}", "{a}, {b}", "{a} / {b}"),
        is_bicameral=True,
    ),
    "ru": LanguageConnectorSpec(
        lang="ru",
        script="cyrillic",
        primary_conjunction="и",
        conjunctions=("и",),
        separators=(", ", " / ", "; "),
        clause_punctuation=(",", "/", ";"),
        uses_ascii_word_spaces=True,
        join_templates=("{a} и {b}", "{a}, {b}", "{a} / {b}"),
        is_bicameral=True,
    ),
}


@dataclass(frozen=True)
class AdjudicationPanelFixture:
    """One adjudication panel contrast example from PST2_REDESIGN_PLAN Section D1."""

    text: str
    lang: str
    contrast_group: str
    category: str
    notes: str


ADJUDICATION_PANEL_FIXTURES: tuple[AdjudicationPanelFixture, ...] = (
    AdjudicationPanelFixture(
        text="farmer & carrier.,",
        lang="en",
        contrast_group="ampersand_pair",
        category="multi_occupation_with_trailing_punctuation",
        notes="Two occupations joined by '&' with trailing historical punctuation '.,'.",
    ),
    AdjudicationPanelFixture(
        text="china & glass warehouseman",
        lang="en",
        contrast_group="ampersand_pair",
        category="single_occupation_joined_products",
        notes="'&' joins two goods/products modifying one warehouseman occupation.",
    ),
    AdjudicationPanelFixture(
        text="draper, grocer",
        lang="en",
        contrast_group="comma_pair",
        category="multi_occupation_comma",
        notes="Two distinct retail trades separated by comma.",
    ),
    AdjudicationPanelFixture(
        text="Hosier, Bachelor",
        lang="en",
        contrast_group="comma_pair",
        category="occupation_plus_marital_status",
        notes="Occupation paired with marital status; comma alone does not imply two jobs.",
    ),
    AdjudicationPanelFixture(
        text="Wine/spirit Merchant",
        lang="en",
        contrast_group="slash_pair",
        category="single_occupation_slash_product",
        notes="Slash joins product qualifiers for a single merchant role.",
    ),
    AdjudicationPanelFixture(
        text="Farmer/Spinster",
        lang="en",
        contrast_group="slash_pair",
        category="occupation_plus_status_slash",
        notes="Slash joins occupation with marital/status descriptor.",
    ),
    AdjudicationPanelFixture(
        text="PRIVATE 1/16 REGIMENT",
        lang="en",
        contrast_group="rank_unit_vs_multi_office",
        category="military_rank_and_unit_fraction",
        notes="Protected military rank and '1/16' unit designation; never split or mutate.",
    ),
    AdjudicationPanelFixture(
        text="Stadtrat,Kirchenpfleger, Rittmeister",
        lang="de",
        contrast_group="rank_unit_vs_multi_office",
        category="multi_office_mixed_spacing",
        notes="German multi-office/rank title with tight and spaced commas.",
    ),
)

ADJUDICATION_PANEL_EXAMPLES: tuple[str, ...] = tuple(
    fixture.text for fixture in ADJUDICATION_PANEL_FIXTURES
)


def get_language_connectors(lang: object) -> LanguageConnectorSpec | None:
    """Return the versioned connector spec for *lang*, or None if unsupported."""
    norm = normalize_language_tag(lang)
    return LANG_CONNECTORS_V1.get(norm)


def is_composition_supported_language(lang: object) -> bool:
    """Return True iff *lang* is in the versioned 11-language connector table."""
    return get_language_connectors(lang) is not None


def format_combined_title(
    left: str,
    right: str,
    lang: str,
    *,
    template: str | None = None,
    connector: str | None = None,
) -> str:
    """Compose two titles using script-aware spacing and language connectors.

    Raises ``ValueError`` for languages outside ``LANG_CONNECTORS_V1`` so
    composition never silently falls back to English ``"and"``.
    """
    spec = get_language_connectors(lang)
    if spec is None:
        raise ValueError(
            f"Synthetic combination is disabled for unsupported language {lang!r}. "
            f"Supported languages: {SUPPORTED_LANGUAGES}."
        )
    a = normalize_input_text(left, profile=PST2_V2_PROFILE)
    b = normalize_input_text(right, profile=PST2_V2_PROFILE)
    if not a or not b:
        raise ValueError("Both component titles must be non-empty after normalization.")

    if template is not None:
        if "{a}" not in template or "{b}" not in template:
            raise ValueError(f"Invalid join template {template!r}: expected '{{a}}' and '{{b}}'.")
        composed = template.format(a=a, b=b)
    elif connector is not None:
        if not spec.uses_ascii_word_spaces:
            clean_conn = connector.strip()
            composed = f"{a}{clean_conn}{b}"
        elif connector in {",", ";"}:
            composed = f"{a}{connector} {b}"
        else:
            clean_conn = connector.strip()
            composed = f"{a} {clean_conn} {b}"
    else:
        composed = spec.join_templates[0].format(a=a, b=b)

    if not spec.uses_ascii_word_spaces:
        # Guardrail: never introduce erroneous ASCII spaces around CJK connectors/punctuation.
        composed = re.sub(r"[ ]+(及び|[、，／・和及与と])", r"\1", composed)
        composed = re.sub(r"(及び|[、，／・和及与と])[ ]+", r"\1", composed)
    return normalize_input_text(composed, profile=PST2_V2_PROFILE)


def make_record_rng(
    run_seed: int,
    epoch: int,
    record_id: str | int,
    draw_idx: int = 0,
    *,
    stream: str = "aug",
) -> random.Random:
    """Create a deterministic per-record RNG independent of DataLoader worker count."""
    payload = f"{int(run_seed)}|{int(epoch)}|{record_id}|{int(draw_idx)}|{stream}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    seed_int = int.from_bytes(digest[:8], "big")
    return random.Random(seed_int)


def detect_text_script(text: str, lang: str | None = None) -> str:
    """Detect dominant writing script of *text* without mutating characters."""
    has_latin = False
    has_cyrillic = False
    has_han = False
    has_kana = False
    has_other_letter = False

    for ch in text:
        cat = unicodedata.category(ch)
        if not cat.startswith("L"):
            continue
        code = ord(ch)
        if (0x3040 <= code <= 0x309F) or (0x30A0 <= code <= 0x30FF) or (0x31F0 <= code <= 0x31FF):
            has_kana = True
        elif (
            (0x4E00 <= code <= 0x9FFF)
            or (0x3400 <= code <= 0x4DBF)
            or (0xF900 <= code <= 0xFAFF)
        ):
            has_han = True
        elif (0x0400 <= code <= 0x052F) or (0x2DE0 <= code <= 0x2DFF) or (0xA640 <= code <= 0xA69F):
            has_cyrillic = True
        elif "LATIN" in unicodedata.name(ch, ""):
            has_latin = True
        else:
            has_other_letter = True

    if not (has_latin or has_cyrillic or has_han or has_kana or has_other_letter):
        return "non_letter"

    if has_kana and not (has_latin or has_cyrillic or has_other_letter):
        return "japanese_mixed"

    norm_lang = normalize_language_tag(lang) if lang is not None else ""
    if has_han and not (has_latin or has_cyrillic or has_other_letter):
        return "japanese_mixed" if norm_lang == "ja" else "han"

    active_scripts = []
    if has_latin:
        active_scripts.append("latin")
    if has_cyrillic:
        active_scripts.append("cyrillic")
    if has_han or has_kana:
        active_scripts.append("japanese_mixed" if (has_kana or norm_lang == "ja") else "han")
    if has_other_letter:
        active_scripts.append("other")

    if len(active_scripts) == 1:
        return active_scripts[0]
    return "mixed"


# ---------------------------------------------------------------------------
# Protected spans, verified abbreviations, spelling variants, OCR tables
# ---------------------------------------------------------------------------

DEFAULT_PROTECTED_MILITARY_TERMS: frozenset[str] = frozenset(
    {
        "private",
        "pvt",
        "corporal",
        "cpl",
        "sergeant",
        "sgt",
        "lieutenant",
        "lt",
        "captain",
        "capt",
        "major",
        "maj",
        "colonel",
        "col",
        "general",
        "gen",
        "admiral",
        "ensign",
        "regiment",
        "battalion",
        "brigade",
        "corps",
        "squadron",
        "cavalry",
        "infantry",
        "artillery",
        "rittmeister",
        "feldwebel",
        "leutnant",
        "hauptmann",
        "oberst",
        "soldat",
        "offizier",
        "grenadier",
        "fusilier",
        "hussar",
        "dragoon",
        "royal",
    }
)

DEFAULT_AMBIGUOUS_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "lab",
        "lab.",
        "m.d.",
        "md",
        "dr",
        "dr.",
        "st",
        "st.",
        "no",
        "no.",
        "co",
        "co.",
        "pt",
        "pt.",
        "in",
        "in.",
        "j.p.",
        "jp",
        "r.n.",
        "rn",
        "pvt",
        "pvt.",
        "cpl",
        "cpl.",
        "sgt",
        "sgt.",
        "lt",
        "lt.",
        "capt",
        "capt.",
        "maj",
        "maj.",
        "col",
        "col.",
        "gen",
        "gen.",
        "arb",
        "arb.",
    }
)

_NUMBER_OR_UNIT_RE = re.compile(
    r"(?<!\w)(?:\d+(?:[./-]\d+)*(?:st|nd|rd|th)?)(?!\w)",
    re.IGNORECASE,
)
_INITIALS_CLUSTER_RE = re.compile(r"(?<!\w)(?:[A-Za-z]\.\s*){2,}")
_SINGLE_INITIAL_RE = re.compile(r"(?<!\w)[A-Z]\.(?=\s+[A-Z]|$)")
_PROPER_NAME_PREFIX_RE = re.compile(
    r"(?<!\w)(?:O['’][A-Z][a-z]+|Mc[A-Z][a-z]+|Mac[A-Z][a-z]+)(?!\w)"
)
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def find_protected_spans(
    text: str,
    *,
    extra_protected_terms: frozenset[str] = frozenset(),
) -> list[tuple[int, int]]:
    """Return character spans ``(start, end)`` that augmentation operators must not mutate.

    Protects numbers/unit fractions (e.g. ``1/16``), military ranks/units
    (e.g. ``PRIVATE``, ``REGIMENT``, ``Rittmeister``), initials (e.g. ``M.D.``,
    ``J. Smith``), surname-prefix proper names (e.g. ``O'Neill``), and caller
    supplied protected terms.
    """
    spans: list[tuple[int, int]] = []
    for regex in (_NUMBER_OR_UNIT_RE, _INITIALS_CLUSTER_RE, _SINGLE_INITIAL_RE, _PROPER_NAME_PREFIX_RE):
        for match in regex.finditer(text):
            spans.append((match.start(), match.end()))

    protected_words = DEFAULT_PROTECTED_MILITARY_TERMS | {
        t.casefold() for t in extra_protected_terms
    }
    for match in _WORD_RE.finditer(text):
        word = match.group(0)
        if word.casefold() in protected_words:
            spans.append((match.start(), match.end()))

    # Merge overlapping spans.
    if not spans:
        return []
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for start, end in spans[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _overlaps_any(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    for s, e in spans:
        if start < e and s < end:
            return True
    return False


@dataclass(frozen=True)
class AbbreviationRule:
    """Verified language/source/period-specific abbreviation pair."""

    lang: str
    short_form: str
    long_form: str
    sources: frozenset[str] | None = None
    periods: frozenset[str] | None = None

    def applies_to(self, lang: str, source: str | None, period: str | None) -> bool:
        if normalize_language_tag(self.lang) != normalize_language_tag(lang):
            return False
        if self.sources is not None:
            if not source or source not in self.sources:
                return False
        if self.periods is not None:
            if not period or period not in self.periods:
                return False
        return True


DEFAULT_VERIFIED_ABBREVIATIONS: tuple[AbbreviationRule, ...] = (
    AbbreviationRule("en", "ag. lab.", "agricultural labourer"),
    AbbreviationRule("en", "ag lab", "agricultural labourer"),
    AbbreviationRule("en", "carp.", "carpenter"),
    AbbreviationRule("en", "blksm.", "blacksmith"),
    AbbreviationRule("en", "shoemkr.", "shoemaker"),
    AbbreviationRule("en", "dom. serv.", "domestic servant"),
    AbbreviationRule("en", "merch.", "merchant"),
    AbbreviationRule("en", "gard.", "gardener"),
    AbbreviationRule("de", "Kaufm.", "Kaufmann"),
    AbbreviationRule("de", "Landw.", "Landwirt"),
    AbbreviationRule("fr", "cultiv.", "cultivateur"),
    AbbreviationRule("fr", "journ.", "journalier"),
    AbbreviationRule("it", "bracc.", "bracciante"),
    AbbreviationRule("it", "contad.", "contadino"),
    AbbreviationRule("da", "arbejdsm.", "arbejdsmand"),
    AbbreviationRule("sv", "snick.", "snickare"),
    AbbreviationRule("pl", "roln.", "rolnik"),
    AbbreviationRule("ru", "крест.", "крестьянин"),
)


@dataclass(frozen=True)
class SpellingVariantRule:
    """Verified historical spelling pair scoped by language, source, and period."""

    lang: str
    form_a: str
    form_b: str
    sources: frozenset[str] | None = None
    periods: frozenset[str] | None = None

    def applies_to(self, lang: str, source: str | None, period: str | None) -> bool:
        if normalize_language_tag(self.lang) != normalize_language_tag(lang):
            return False
        if self.sources is not None and (not source or source not in self.sources):
            return False
        if self.periods is not None and (not period or period not in self.periods):
            return False
        return True


DEFAULT_HISTORICAL_SPELLING_RULES: tuple[SpellingVariantRule, ...] = (
    SpellingVariantRule("en", "labourer", "laborer"),
    SpellingVariantRule("en", "ploughman", "plowman"),
    SpellingVariantRule("en", "waggoner", "wagoner"),
    SpellingVariantRule("en", "woollen", "woolen"),
    SpellingVariantRule("en", "jeweller", "jeweler"),
    SpellingVariantRule("en", "traveller", "traveler"),
    SpellingVariantRule("de", "Kaufmann", "Kauffmann"),
    SpellingVariantRule("de", "Wirt", "Wirth"),
    SpellingVariantRule("de", "Tierarzt", "Thierarzt"),
)


DEFAULT_OCR_CONFUSIONS_BY_SCRIPT: dict[str, tuple[tuple[str, str], ...]] = {
    "latin": (
        ("rn", "m"),
        ("m", "rn"),
        ("cl", "d"),
        ("d", "cl"),
        ("vv", "w"),
        ("w", "vv"),
        ("ii", "u"),
        ("ſ", "s"),
    ),
    "cyrillic": (
        ("п", "л"),
        ("л", "п"),
        ("ш", "щ"),
        ("щ", "ш"),
        ("и", "й"),
        ("й", "и"),
        ("т", "г"),
        ("г", "т"),
    ),
    "han": (
        ("木", "本"),
        ("本", "木"),
        ("土", "士"),
        ("士", "土"),
        ("日", "曰"),
        ("曰", "日"),
    ),
    "japanese_mixed": (
        ("シ", "ツ"),
        ("ツ", "シ"),
        ("ソ", "ン"),
        ("ン", "ソ"),
        ("木", "本"),
        ("本", "木"),
    ),
}


def _match_case_style(replacement: str, template: str) -> str:
    """Transfer coarse case style (UPPER / Title / lower) from *template* to *replacement*."""
    if not template or not replacement:
        return replacement
    letters = [c for c in template if c.isalpha()]
    if not letters:
        return replacement
    if all(c.isupper() for c in letters):
        return replacement.upper()
    if all(c.islower() for c in letters):
        return replacement.lower()
    if letters[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


# ---------------------------------------------------------------------------
# Policy, Records, Results, and Audit Report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AugmentationPolicy:
    """Policy governing D1 controlled augmentation and verified combinations.

    Default pilot provisional budgets per 100 ordinary training rows (after
    separate N3 allocation):
      - 80 original
      - 8 OCR/handwriting
      - 6 punctuation/spacing
      - 4 abbreviation/case (2 abbreviation + 2 historical spelling/case)
      - <=2 verified combinations (OFF until ``enable_composition=True`` and
        source provenance is provided; unused budget returns to original)
    """

    enabled: bool = True
    split: str = "train"
    run_seed: int = 42
    input_profile: str = PST2_V2_PROFILE
    max_input_len: int = DEFAULT_MAX_INPUT_LEN
    slot_capacity: int = CANONICAL_PST2_SLOT_CAPACITY

    # Provisional per-100 shares (must sum to <= 1.0; remainder returns to original).
    original_share: float = 0.80
    ocr_share: float = 0.08
    punctuation_spacing_share: float = 0.06
    abbreviation_case_share: float = 0.04
    abbreviation_within_bucket_ratio: float = 0.50
    combination_share: float = 0.02
    max_combination_share: float = 0.02

    # Pilot sequence switches.
    enable_ocr: bool = True
    enable_punctuation_spacing: bool = True
    enable_abbreviation: bool = True
    enable_historical_spelling_case: bool = True
    enable_composition: bool = False
    require_source_provenance_for_composition: bool = True

    # Independent unknown-language masking (logged separately from text edits).
    unk_lang_prob: float = 0.0

    # Operator guardrails.
    min_ocr_title_len: int = 5
    min_ocr_letter_count: int = 4
    max_ocr_spans: int = 1
    allow_ocr_word_break_fuse: bool = True
    allow_separator_substitution: bool = False
    composition_mode: str = "within_lang_source"
    historical_replay_seed: int = HISTORICAL_REPLAY_SEED
    strict_refuse_double_combination: bool = True

    def __post_init__(self) -> None:
        shares = (
            self.original_share,
            self.ocr_share,
            self.punctuation_spacing_share,
            self.abbreviation_case_share,
            self.combination_share,
        )
        if any(s < 0.0 or s > 1.0 for s in shares):
            raise ValueError(f"All operator shares must lie in [0, 1]; got {shares}.")
        non_orig = (
            self.ocr_share
            + self.punctuation_spacing_share
            + self.abbreviation_case_share
            + self.combination_share
        )
        if non_orig > 1.0 + 1e-9:
            raise ValueError(f"Non-original augmentation shares sum to {non_orig:.4f} > 1.0.")
        if self.combination_share > self.max_combination_share + 1e-9:
            raise ValueError(
                f"combination_share ({self.combination_share}) exceeds "
                f"max_combination_share ({self.max_combination_share})."
            )
        if not (0.0 <= self.unk_lang_prob <= 1.0):
            raise ValueError(f"unk_lang_prob must lie in [0, 1]; got {self.unk_lang_prob}.")
        if not (0.0 <= self.abbreviation_within_bucket_ratio <= 1.0):
            raise ValueError("abbreviation_within_bucket_ratio must lie in [0, 1].")
        if self.max_ocr_spans < 1:
            raise ValueError("max_ocr_spans must be >= 1.")
        if self.composition_mode not in {"within_lang_source", "historical_en_replay"}:
            raise ValueError(
                f"Unsupported composition_mode {self.composition_mode!r}; "
                "expected 'within_lang_source' or 'historical_en_replay'."
            )

    @property
    def is_training_split(self) -> bool:
        return str(self.split).strip().lower() == "train"

    @property
    def has_active_text_operators(self) -> bool:
        """Return True iff at least one text-mutating operator is enabled on the training split."""
        if not self.enabled or not self.is_training_split:
            return False
        return bool(
            (self.enable_ocr and self.ocr_share > 0.0)
            or (self.enable_punctuation_spacing and self.punctuation_spacing_share > 0.0)
            or (
                (self.enable_abbreviation or self.enable_historical_spelling_case)
                and self.abbreviation_case_share > 0.0
            )
            or (self.enable_composition and self.combination_share > 0.0)
        )

    def effective_budgets(self, *, has_source_provenance: bool = False) -> dict[str, float]:
        """Return active per-operator probabilities with unused budgets returned to original."""
        if not self.enabled or not self.is_training_split:
            return {op: (1.0 if op == OP_ORIGINAL else 0.0) for op in ALL_OPERATORS}

        ocr = self.ocr_share if self.enable_ocr else 0.0
        punct = self.punctuation_spacing_share if self.enable_punctuation_spacing else 0.0

        abbrev_base = self.abbreviation_case_share * self.abbreviation_within_bucket_ratio
        case_base = self.abbreviation_case_share * (1.0 - self.abbreviation_within_bucket_ratio)
        abbrev = abbrev_base if self.enable_abbreviation else 0.0
        spell_case = case_base if self.enable_historical_spelling_case else 0.0

        can_compose = self.enable_composition and (
            has_source_provenance or not self.require_source_provenance_for_composition
        )
        combo = min(self.combination_share, self.max_combination_share) if can_compose else 0.0

        active_non_orig = ocr + punct + abbrev + spell_case + combo
        original = max(0.0, 1.0 - active_non_orig)
        return {
            OP_ORIGINAL: original,
            OP_OCR_HANDWRITING: ocr,
            OP_PUNCTUATION_SPACING: punct,
            OP_ABBREVIATION: abbrev,
            OP_HISTORICAL_SPELLING_CASE: spell_case,
            OP_VERIFIED_COMBINATION: combo,
        }

    @classmethod
    def clean_baseline(
        cls,
        *,
        run_seed: int = 42,
        split: str = "train",
        **overrides: Any,
    ) -> "AugmentationPolicy":
        """Pilot step 0: all edits and language dropout OFF."""
        params: dict[str, Any] = dict(
            enabled=True,
            split=split,
            run_seed=run_seed,
            enable_ocr=False,
            enable_punctuation_spacing=False,
            enable_abbreviation=False,
            enable_historical_spelling_case=False,
            enable_composition=False,
            unk_lang_prob=0.0,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def default_pilot(
        cls,
        *,
        run_seed: int = 42,
        enable_composition: bool = False,
        unk_lang_prob: float = 0.0,
        **overrides: Any,
    ) -> "AugmentationPolicy":
        """Provisional pilot configuration (80/8/6/4/<=2; composition OFF by default)."""
        params: dict[str, Any] = dict(
            enabled=True,
            split="train",
            run_seed=run_seed,
            original_share=0.80,
            ocr_share=0.08,
            punctuation_spacing_share=0.06,
            abbreviation_case_share=0.04,
            combination_share=0.02,
            max_combination_share=0.02,
            enable_ocr=True,
            enable_punctuation_spacing=True,
            enable_abbreviation=True,
            enable_historical_spelling_case=True,
            enable_composition=enable_composition,
            require_source_provenance_for_composition=True,
            unk_lang_prob=unk_lang_prob,
        )
        params.update(overrides)
        return cls(**params)


@dataclass(frozen=True)
class AugmentationRecord:
    """Structured training record passed to ControlledAugmenter."""

    record_id: str
    text: str
    lang: str
    targets: tuple[str, ...]
    source: str | None = None
    parent_id: str | None = None
    period: str | None = None
    synthetic_combination: int | bool = 0
    is_rollup: bool = False
    is_status_only: bool = False
    is_junk: bool = False
    is_doubtful_translation: bool = False
    is_modifier_or_alternative: bool = False
    is_relative: bool = False
    hides_multiple_jobs: bool = False
    origin: str = "core"
    input_status: str = STATUS_USABLE
    clause_boundaries: tuple[int, ...] = ()

    @property
    def effective_parent_id(self) -> str:
        return str(self.parent_id if self.parent_id is not None else self.record_id)

    @property
    def is_synthetic_combination(self) -> bool:
        val = self.synthetic_combination
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return int(val) != 0
        return str(val).strip().lower() in {"1", "true", "yes"}


@dataclass(frozen=True)
class AugmentationResult:
    """Structured output of one controlled augmentation draw."""

    text: str
    lang: str
    targets: tuple[str, ...]
    operator: str
    parent_ids: tuple[str, ...]
    skipped_reason: str | None
    is_overlength: bool
    modified: bool
    original_text: str = ""
    original_lang: str = ""
    lang_masked_to_unk: bool = False
    presentation_order: tuple[str, ...] = ()
    connector_used: str | None = None
    distinct_target_count: int = 0
    target_count_changed: bool = False
    attempted_operator: str | None = None

    def __post_init__(self) -> None:
        if self.distinct_target_count == 0 and self.targets:
            object.__setattr__(self, "distinct_target_count", len(set(self.targets)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "lang": self.lang,
            "targets": list(self.targets),
            "operator": self.operator,
            "parent_ids": list(self.parent_ids),
            "skipped_reason": self.skipped_reason,
            "is_overlength": self.is_overlength,
            "modified": self.modified,
            "original_text": self.original_text,
            "original_lang": self.original_lang,
            "lang_masked_to_unk": self.lang_masked_to_unk,
            "presentation_order": list(self.presentation_order),
            "connector_used": self.connector_used,
            "distinct_target_count": self.distinct_target_count,
            "target_count_changed": self.target_count_changed,
            "attempted_operator": self.attempted_operator,
        }


@dataclass
class AugmentationAuditReport:
    """Auditable summary of augmentation behavior across draws."""

    total_draws: int = 0
    unmodified_count: int = 0
    modified_count: int = 0
    operator_counts: dict[str, int] = field(default_factory=lambda: Counter())
    attempted_operator_counts: dict[str, int] = field(default_factory=lambda: Counter())
    skip_counts: dict[str, int] = field(default_factory=lambda: Counter())
    truncation_rejections: int = 0
    overlength_inputs: int = 0
    parent_draw_counts: dict[str, int] = field(default_factory=lambda: Counter())
    combination_pair_counts: dict[tuple[str, str], int] = field(default_factory=lambda: Counter())
    changed_target_count_draws: int = 0
    unk_lang_masked_count: int = 0
    by_language_counts: dict[str, int] = field(default_factory=lambda: Counter())

    def record(self, result: AugmentationResult) -> None:
        self.total_draws += 1
        if result.modified:
            self.modified_count += 1
        else:
            self.unmodified_count += 1

        self.operator_counts[result.operator] = self.operator_counts.get(result.operator, 0) + 1
        attempted = result.attempted_operator or result.operator
        self.attempted_operator_counts[attempted] = (
            self.attempted_operator_counts.get(attempted, 0) + 1
        )
        if result.skipped_reason:
            self.skip_counts[result.skipped_reason] = (
                self.skip_counts.get(result.skipped_reason, 0) + 1
            )
            if result.skipped_reason == "overlength":
                self.truncation_rejections += 1
        if result.is_overlength:
            self.overlength_inputs += 1
        if result.target_count_changed:
            self.changed_target_count_draws += 1
        if result.lang_masked_to_unk:
            self.unk_lang_masked_count += 1

        lang_key = result.original_lang or result.lang
        self.by_language_counts[lang_key] = self.by_language_counts.get(lang_key, 0) + 1

        for pid in result.parent_ids:
            self.parent_draw_counts[pid] = self.parent_draw_counts.get(pid, 0) + 1
        if result.operator == OP_VERIFIED_COMBINATION and len(result.parent_ids) == 2:
            pair_key = tuple(sorted(result.parent_ids))
            self.combination_pair_counts[pair_key] = (
                self.combination_pair_counts.get(pair_key, 0) + 1
            )

    @property
    def unmodified_share(self) -> float:
        return self.unmodified_count / self.total_draws if self.total_draws else 0.0

    @property
    def modified_share(self) -> float:
        return self.modified_count / self.total_draws if self.total_draws else 0.0

    @property
    def total_skips(self) -> int:
        return sum(self.skip_counts.values())

    @property
    def skip_rate(self) -> float:
        return self.total_skips / self.total_draws if self.total_draws else 0.0

    @property
    def unk_lang_masked_share(self) -> float:
        return self.unk_lang_masked_count / self.total_draws if self.total_draws else 0.0

    @property
    def distinct_parents_seen(self) -> int:
        return len(self.parent_draw_counts)

    @property
    def total_parent_references(self) -> int:
        return sum(self.parent_draw_counts.values())

    @property
    def repeated_parent_references(self) -> int:
        return max(0, self.total_parent_references - self.distinct_parents_seen)

    @property
    def parent_overlap_rate(self) -> float:
        refs = self.total_parent_references
        return self.repeated_parent_references / refs if refs else 0.0

    @property
    def changed_target_count_share(self) -> float:
        return self.changed_target_count_draws / self.total_draws if self.total_draws else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_draws": self.total_draws,
            "unmodified_count": self.unmodified_count,
            "unmodified_share": self.unmodified_share,
            "modified_count": self.modified_count,
            "modified_share": self.modified_share,
            "operator_counts": dict(self.operator_counts),
            "attempted_operator_counts": dict(self.attempted_operator_counts),
            "skip_counts": dict(self.skip_counts),
            "total_skips": self.total_skips,
            "skip_rate": self.skip_rate,
            "truncation_rejections": self.truncation_rejections,
            "overlength_inputs": self.overlength_inputs,
            "distinct_parents_seen": self.distinct_parents_seen,
            "total_parent_references": self.total_parent_references,
            "repeated_parent_references": self.repeated_parent_references,
            "parent_overlap_rate": self.parent_overlap_rate,
            "combination_unique_pairs": len(self.combination_pair_counts),
            "changed_target_count_draws": self.changed_target_count_draws,
            "changed_target_count_share": self.changed_target_count_share,
            "unk_lang_masked_count": self.unk_lang_masked_count,
            "unk_lang_masked_share": self.unk_lang_masked_share,
            "by_language_counts": dict(self.by_language_counts),
        }


# ---------------------------------------------------------------------------
# Eligibility & Guardrail Helpers
# ---------------------------------------------------------------------------


def check_combination_eligibility(record: AugmentationRecord) -> tuple[bool, str | None]:
    """Check whether *record* is eligible to participate in a verified combination."""
    if record.is_synthetic_combination:
        return False, "already_synthetic_combination"
    if record.is_rollup:
        return False, "ambiguous_rollup"
    if record.is_status_only:
        return False, "status_only"
    if record.is_junk or record.input_status != STATUS_USABLE:
        return False, "junk_or_no_signal"
    if record.is_doubtful_translation:
        return False, "doubtful_translation"
    if record.is_modifier_or_alternative:
        return False, "ineligible_qualifier_or_alternative"
    if record.is_relative:
        return False, "relative_or_kinship"
    if record.hides_multiple_jobs:
        return False, "hides_multiple_jobs"
    if not record.targets:
        return False, "empty_targets"
    norm_text = normalize_input_text(record.text, profile=PST2_V2_PROFILE)
    if not norm_text:
        return False, "empty_text"
    screen = screen_input(norm_text)
    if screen.input_status != STATUS_USABLE:
        return False, "junk_or_no_signal"
    return True, None


# ---------------------------------------------------------------------------
# ControlledAugmenter
# ---------------------------------------------------------------------------


class ControlledAugmenter:
    """Policy-driven, deterministic, auditable training-only augmenter (Package D1)."""

    is_legacy_attacker: bool = False

    def __init__(
        self,
        policy: AugmentationPolicy | None = None,
        *,
        heldout_grouping_keys: Sequence[tuple[str, str]] | frozenset[tuple[str, str]] = (),
        known_title_targets: Mapping[tuple[str, str], Sequence[str] | frozenset[str]] | None = None,
        abbreviation_rules: Sequence[AbbreviationRule] = DEFAULT_VERIFIED_ABBREVIATIONS,
        ambiguous_abbreviations: frozenset[str] = DEFAULT_AMBIGUOUS_ABBREVIATIONS,
        historical_spelling_rules: Sequence[SpellingVariantRule] = DEFAULT_HISTORICAL_SPELLING_RULES,
        ocr_confusions_by_script: Mapping[str, Sequence[tuple[str, str]]] | None = None,
        attested_source_separators: Mapping[str, frozenset[str]] | None = None,
        protected_terms: frozenset[str] = frozenset(),
        combination_pool: Sequence[AugmentationRecord] = (),
        legacy_attacker: object | None = None,
        tokenizer: Any = None,
        require_leakage_guards: bool = False,
    ) -> None:
        self.policy = policy if policy is not None else AugmentationPolicy.default_pilot()
        assert_no_stacked_augmentation(legacy_attacker, self)

        self.heldout_grouping_keys: frozenset[tuple[str, str]] = frozenset(
            (normalize_language_tag(lang), str(key))
            for lang, key in heldout_grouping_keys
        )
        self.known_title_targets: dict[tuple[str, str], frozenset[str]] = {}
        if known_title_targets is not None:
            for (lang, key), targets in known_title_targets.items():
                self.known_title_targets[(normalize_language_tag(lang), str(key))] = frozenset(
                    str(t) for t in targets
                )
        self.require_leakage_guards: bool = bool(require_leakage_guards)

        if self.require_leakage_guards and self.policy.has_active_text_operators:
            missing_guards: list[str] = []
            if not self.heldout_grouping_keys:
                missing_guards.append("heldout_grouping_keys")
            if not self.known_title_targets:
                missing_guards.append("known_title_targets")
            if missing_guards:
                raise AugmentationGuardError(
                    "Active controlled_pilot augmentation cannot bypass required leakage/conflict "
                    f"guards ({', '.join(missing_guards)} missing or empty). "
                    "Wire heldout_grouping_keys and training-only known_title_targets from the "
                    "prepared split/cache artifacts, or use --augmentation-mode clean_baseline."
                )

        self.abbreviation_rules: tuple[AbbreviationRule, ...] = tuple(abbreviation_rules)
        self.ambiguous_abbreviations: frozenset[str] = frozenset(
            a.casefold() for a in ambiguous_abbreviations
        )
        self.historical_spelling_rules: tuple[SpellingVariantRule, ...] = tuple(
            historical_spelling_rules
        )
        self.ocr_confusions_by_script: dict[str, tuple[tuple[str, str], ...]] = {
            script: tuple(pairs)
            for script, pairs in (
                ocr_confusions_by_script
                if ocr_confusions_by_script is not None
                else DEFAULT_OCR_CONFUSIONS_BY_SCRIPT
            ).items()
        }
        self.attested_source_separators: dict[str, frozenset[str]] = {
            str(src): frozenset(seps)
            for src, seps in (attested_source_separators or {}).items()
        }
        self.protected_terms: frozenset[str] = frozenset(t.casefold() for t in protected_terms)
        self.tokenizer = tokenizer

        self._pool_by_lang_source: dict[tuple[str, str], list[AugmentationRecord]] = defaultdict(list)
        self._pool_by_lang: dict[str, list[AugmentationRecord]] = defaultdict(list)
        self._all_eligible_pool: list[AugmentationRecord] = []
        if combination_pool:
            self.register_combination_pool(combination_pool)

        self.audit = AugmentationAuditReport()

    @property
    def enabled(self) -> bool:
        return self.policy.enabled and self.policy.is_training_split

    def reset_audit(self) -> None:
        self.audit = AugmentationAuditReport()

    def register_combination_pool(self, records: Sequence[AugmentationRecord]) -> int:
        """Index eligible training-only records for within-(lang, source) combination."""
        added = 0
        for rec in records:
            ok, _ = check_combination_eligibility(rec)
            if not ok:
                continue
            norm_lang = normalize_language_tag(rec.lang)
            if not is_composition_supported_language(norm_lang):
                continue
            if self.policy.require_source_provenance_for_composition and not rec.source:
                continue
            src = str(rec.source or "")
            self._pool_by_lang_source[(norm_lang, src)].append(rec)
            self._pool_by_lang[norm_lang].append(rec)
            self._all_eligible_pool.append(rec)
            added += 1
        return added

    def _check_candidate_guardrails(
        self,
        candidate_text: str,
        norm_lang: str,
        target_set: frozenset[str],
    ) -> tuple[bool, str | None, bool]:
        """Validate length (<=128 CANINE), usability, heldout keys, and known-title conflicts."""
        prepared = build_model_input(
            candidate_text,
            norm_lang,
            profile=self.policy.input_profile,
            tokenizer=self.tokenizer,
            max_input_len=self.policy.max_input_len,
        )
        if prepared.is_overlength:
            return False, "overlength", True

        if not has_unicode_letter(prepared.normalized_text):
            return False, "lost_letter_signal", False

        gkey = make_grouping_key(prepared.normalized_text, norm_lang)
        if gkey in self.heldout_grouping_keys:
            return False, "heldout_key_collision", False

        known = self.known_title_targets.get(gkey)
        if known is not None and known != target_set:
            return False, "conflicting_known_title", False

        return True, None, False

    def _apply_unk_lang_mask(
        self,
        norm_lang: str,
        *,
        epoch: int,
        record_id: str | int,
        draw_idx: int,
        unk_rng: random.Random | None = None,
    ) -> tuple[str, bool]:
        if not self.policy.is_training_split or not self.policy.enabled:
            return norm_lang, False
        if self.policy.unk_lang_prob <= 0.0:
            return norm_lang, False
        rng = (
            unk_rng
            if unk_rng is not None
            else make_record_rng(
                self.policy.run_seed, epoch, record_id, draw_idx, stream="unk_lang"
            )
        )
        if rng.random() < self.policy.unk_lang_prob:
            return DEFAULT_UNK_LANG, True
        return norm_lang, False

    def _choose_operator(
        self,
        rng: random.Random,
        *,
        has_source_provenance: bool,
    ) -> str:
        budgets = self.policy.effective_budgets(has_source_provenance=has_source_provenance)
        draw = rng.random()
        cumulative = 0.0
        for op in ALL_OPERATORS:
            cumulative += budgets[op]
            if draw < cumulative:
                return op
        return OP_ORIGINAL

    # ------------------------------------------------------------------
    # Individual Guardrailed Operators
    # ------------------------------------------------------------------

    def apply_punctuation_spacing(
        self,
        record: AugmentationRecord,
        rng: random.Random,
    ) -> tuple[str | None, str | None, bool]:
        """Toggle spacing around attested punctuation while preserving the punctuation mark."""
        norm_lang = normalize_language_tag(record.lang)
        spec = get_language_connectors(norm_lang)
        text = normalize_input_text(record.text, profile=self.policy.input_profile)
        protected = find_protected_spans(text, extra_protected_terms=self.protected_terms)

        if spec is not None and not spec.uses_ascii_word_spaces:
            # Never introduce ASCII spaces into CJK text.
            if self.policy.allow_separator_substitution and record.source in self.attested_source_separators:
                attested = self.attested_source_separators[record.source]
                cjk_seps = [s for s in spec.clause_punctuation if s in attested]
                candidates: list[str] = []
                for idx, ch in enumerate(text):
                    if ch in cjk_seps and not _overlaps_any(idx, idx + 1, protected):
                        for alt in cjk_seps:
                            if alt != ch:
                                candidates.append(text[:idx] + alt + text[idx + 1 :])
                if candidates:
                    cand = rng.choice(candidates)
                    ok, reason, is_ol = self._check_candidate_guardrails(
                        cand, norm_lang, frozenset(record.targets)
                    )
                    return (cand if ok else None), reason, is_ol
            return None, "no_applicable_cjk_spacing", False

        allowed_punct = set(spec.clause_punctuation) if spec is not None else {",", "&", "/", ";"}
        if record.source and record.source in self.attested_source_separators:
            source_seps = self.attested_source_separators[record.source]
            allowed_punct = allowed_punct & source_seps
            if not allowed_punct:
                return None, "no_attested_source_separator", False

        candidates = []
        blocked_by_protected = False
        n = len(text)
        for idx, ch in enumerate(text):
            if ch not in allowed_punct:
                continue
            if _overlaps_any(idx, idx + 1, protected):
                blocked_by_protected = True
                continue
            # Do not mutate leading/trailing punctuation (e.g. '.,' at end of 'farmer & carrier.,').
            if idx == 0 or idx >= n - 1:
                continue
            # Look for non-space neighbor characters on both sides.
            left_end = idx
            while left_end > 0 and text[left_end - 1] == " ":
                left_end -= 1
            right_start = idx + 1
            while right_start < n and text[right_start] == " ":
                right_start += 1
            if left_end == 0 or right_start >= n:
                continue
            left_char = text[left_end - 1]
            right_char = text[right_start]
            # Protect punctuation flanked by digits (e.g. '1/16') or other punctuation ('.,').
            if left_char.isdigit() or right_char.isdigit():
                blocked_by_protected = True
                continue
            if unicodedata.category(left_char).startswith("P") or unicodedata.category(right_char).startswith("P"):
                continue

            prefix = text[:left_end]
            suffix = text[right_start:]

            if ch in {",", ";"}:
                tight = f"{prefix}{ch}{suffix}"
                spaced = f"{prefix}{ch} {suffix}"
                variant = spaced if text == tight else tight
                if variant != text:
                    candidates.append(variant)
            elif ch in {"&", "/"}:
                tight = f"{prefix}{ch}{suffix}"
                spaced = f"{prefix} {ch} {suffix}"
                variant = spaced if text == tight else tight
                if variant != text:
                    candidates.append(variant)

            # Optional attested separator swap ONLY at verified clause boundaries.
            if (
                self.policy.allow_separator_substitution
                and idx in record.clause_boundaries
                and record.source in self.attested_source_separators
            ):
                for alt in sorted(allowed_punct):
                    if alt == ch:
                        continue
                    if alt in {",", ";"}:
                        candidates.append(f"{prefix}{alt} {suffix}")
                    elif alt in {"&", "/"}:
                        candidates.append(f"{prefix} {alt} {suffix}")

        if not candidates:
            if blocked_by_protected:
                return None, "protected_span", False
            return None, "no_applicable_punctuation_spacing", False

        rng.shuffle(candidates)
        last_reason: str | None = None
        last_ol = False
        target_set = frozenset(record.targets)
        for cand in candidates:
            ok, reason, is_ol = self._check_candidate_guardrails(cand, norm_lang, target_set)
            if ok:
                return cand, None, False
            last_reason = reason
            last_ol = last_ol or is_ol
        return None, last_reason or "guardrail_rejected", last_ol

    def apply_abbreviation(
        self,
        record: AugmentationRecord,
        rng: random.Random,
    ) -> tuple[str | None, str | None, bool]:
        """Apply a verified language/source/period abbreviation expansion or contraction."""
        norm_lang = normalize_language_tag(record.lang)
        text = normalize_input_text(record.text, profile=self.policy.input_profile)
        protected = find_protected_spans(text, extra_protected_terms=self.protected_terms)

        # Reject if the title consists only of an ambiguous abbreviation.
        if text.casefold() in self.ambiguous_abbreviations:
            return None, "ambiguous_abbreviation", False

        candidates: list[str] = []
        blocked_by_protected = False
        blocked_by_ambiguous = False

        for rule in self.abbreviation_rules:
            if not rule.applies_to(norm_lang, record.source, record.period):
                continue
            for src_form, dst_form in ((rule.short_form, rule.long_form), (rule.long_form, rule.short_form)):
                if src_form.casefold() in self.ambiguous_abbreviations:
                    blocked_by_ambiguous = True
                    continue
                if dst_form.casefold() in self.ambiguous_abbreviations:
                    blocked_by_ambiguous = True
                    continue
                pattern = re.compile(
                    r"(?<!\w)" + re.escape(src_form) + r"(?!\w)",
                    re.IGNORECASE | re.UNICODE,
                )
                for match in pattern.finditer(text):
                    start, end = match.span()
                    if _overlaps_any(start, end, protected):
                        blocked_by_protected = True
                        continue
                    matched_str = match.group(0)
                    if matched_str.casefold() in self.ambiguous_abbreviations:
                        blocked_by_ambiguous = True
                        continue
                    replacement = _match_case_style(dst_form, matched_str)
                    cand = text[:start] + replacement + text[end:]
                    if cand != text:
                        candidates.append(cand)

        if not candidates:
            if blocked_by_protected:
                return None, "protected_span", False
            if blocked_by_ambiguous:
                return None, "ambiguous_abbreviation", False
            return None, "no_verified_abbreviation_match", False

        rng.shuffle(candidates)
        last_reason: str | None = None
        last_ol = False
        target_set = frozenset(record.targets)
        for cand in candidates:
            ok, reason, is_ol = self._check_candidate_guardrails(cand, norm_lang, target_set)
            if ok:
                return cand, None, False
            last_reason = reason
            last_ol = last_ol or is_ol
        return None, last_reason or "guardrail_rejected", last_ol

    def apply_historical_spelling_case(
        self,
        record: AugmentationRecord,
        rng: random.Random,
    ) -> tuple[str | None, str | None, bool]:
        """Apply verified historical spelling variants or authentic capitalization (no transliteration)."""
        norm_lang = normalize_language_tag(record.lang)
        text = normalize_input_text(record.text, profile=self.policy.input_profile)
        protected = find_protected_spans(text, extra_protected_terms=self.protected_terms)
        spec = get_language_connectors(norm_lang)
        script = detect_text_script(text, norm_lang)

        candidates: list[str] = []
        blocked_by_protected = False

        # 1. Verified historical spelling pairs (preserving accents/script, never transliterating).
        for rule in self.historical_spelling_rules:
            if not rule.applies_to(norm_lang, record.source, record.period):
                continue
            for src_form, dst_form in ((rule.form_a, rule.form_b), (rule.form_b, rule.form_a)):
                pattern = re.compile(
                    r"(?<!\w)" + re.escape(src_form) + r"(?!\w)",
                    re.IGNORECASE | re.UNICODE,
                )
                for match in pattern.finditer(text):
                    start, end = match.span()
                    if _overlaps_any(start, end, protected):
                        blocked_by_protected = True
                        continue
                    replacement = _match_case_style(dst_form, match.group(0))
                    cand = text[:start] + replacement + text[end:]
                    if cand != text:
                        candidates.append(cand)

        # 2. Locally observed capitalization variants on bicameral scripts only (Latin/Cyrillic),
        #    leaving protected spans (ranks, units, initials, proper-name prefixes) intact.
        is_bicameral = (spec.is_bicameral if spec is not None else script in {"latin", "cyrillic"})
        if is_bicameral and script in {"latin", "cyrillic"}:
            def _case_outside_protected(fn: Any) -> str:
                if not protected:
                    return fn(text)
                parts: list[str] = []
                cursor = 0
                for ps, pe in protected:
                    if cursor < ps:
                        parts.append(fn(text[cursor:ps]))
                    parts.append(text[ps:pe])
                    cursor = pe
                if cursor < len(text):
                    parts.append(fn(text[cursor:]))
                return "".join(parts)

            case_options = [
                _case_outside_protected(str.upper),
                _case_outside_protected(str.lower),
                _case_outside_protected(str.title),
            ]
            for opt in case_options:
                if opt != text:
                    candidates.append(opt)
            if not candidates and protected:
                blocked_by_protected = True

        if not candidates:
            if blocked_by_protected:
                return None, "protected_span", False
            return None, "no_applicable_spelling_or_case_variant", False

        rng.shuffle(candidates)
        last_reason: str | None = None
        last_ol = False
        target_set = frozenset(record.targets)
        for cand in candidates:
            ok, reason, is_ol = self._check_candidate_guardrails(cand, norm_lang, target_set)
            if ok:
                return cand, None, False
            last_reason = reason
            last_ol = last_ol or is_ol
        return None, last_reason or "guardrail_rejected", last_ol

    def apply_ocr_handwriting(
        self,
        record: AugmentationRecord,
        rng: random.Random,
    ) -> tuple[str | None, str | None, bool]:
        """Apply at most one script-aware OCR/handwriting confusion or word break/fuse."""
        norm_lang = normalize_language_tag(record.lang)
        text = normalize_input_text(record.text, profile=self.policy.input_profile)

        letter_count = sum(1 for ch in text if unicodedata.category(ch).startswith("L"))
        if len(text) < self.policy.min_ocr_title_len or letter_count < self.policy.min_ocr_letter_count:
            return None, "title_too_short_for_ocr", False

        script = detect_text_script(text, norm_lang)
        confusions = self.ocr_confusions_by_script.get(script)
        if not confusions:
            return None, "unsupported_script_for_ocr", False

        protected = find_protected_spans(text, extra_protected_terms=self.protected_terms)
        candidates: list[str] = []
        blocked_by_protected = False

        # 1. Script-specific character/ligature confusion (single span).
        is_bicameral = script in {"latin", "cyrillic"}
        for src, dst in confusions:
            if is_bicameral:
                pattern = re.compile(re.escape(src), re.IGNORECASE | re.UNICODE)
                for match in pattern.finditer(text):
                    idx, end = match.span()
                    if _overlaps_any(idx, end, protected):
                        blocked_by_protected = True
                        continue
                    matched = match.group(0)
                    # Determine natural replacement casing from matched span & immediate neighbors.
                    if matched.islower():
                        repl = dst.lower()
                    elif matched.isupper():
                        next_is_lower = end < len(text) and text[end].islower()
                        prev_is_upper = idx > 0 and text[idx - 1].isupper()
                        if len(matched) == 1 and next_is_lower and not prev_is_upper:
                            repl = dst[0].upper() + dst[1:].lower()
                        else:
                            repl = dst.upper()
                    else:
                        repl = _match_case_style(dst, matched)
                    cand = text[:idx] + repl + text[end:]
                    if cand != text:
                        candidates.append(cand)
            else:
                search_start = 0
                while True:
                    idx = text.find(src, search_start)
                    if idx == -1:
                        break
                    end = idx + len(src)
                    search_start = idx + 1
                    if _overlaps_any(idx, end, protected):
                        blocked_by_protected = True
                        continue
                    cand = text[:idx] + dst + text[end:]
                    if cand != text:
                        candidates.append(cand)

        # 2. Broken / fused word OCR artifacts (ONLY on space-delimited scripts).
        spec = get_language_connectors(norm_lang)
        uses_spaces = spec.uses_ascii_word_spaces if spec is not None else (script in {"latin", "cyrillic"})
        if self.policy.allow_ocr_word_break_fuse and uses_spaces:
            # Fuse two adjacent unprotected alphabetic words.
            for match in re.finditer(r"([^\W\d_]{3,}) ([^\W\d_]{3,})", text, re.UNICODE):
                s, e = match.span()
                if _overlaps_any(s, e, protected):
                    blocked_by_protected = True
                    continue
                cand = text[: match.start(1)] + match.group(1) + match.group(2) + text[match.end(2) :]
                if cand != text:
                    candidates.append(cand)

            # Break one long unprotected alphabetic word (>= 7 chars) into two fragments.
            for match in _WORD_RE.finditer(text):
                word = match.group(0)
                s, e = match.span()
                if len(word) < 7 or _overlaps_any(s, e, protected):
                    if len(word) >= 7:
                        blocked_by_protected = True
                    continue
                split_pos = s + (len(word) // 2)
                cand = text[:split_pos] + " " + text[split_pos:]
                if cand != text:
                    candidates.append(cand)

        if not candidates:
            if blocked_by_protected:
                return None, "protected_span", False
            return None, "no_applicable_ocr_confusion", False

        rng.shuffle(candidates)
        last_reason: str | None = None
        last_ol = False
        target_set = frozenset(record.targets)
        for cand in candidates:
            ok, reason, is_ol = self._check_candidate_guardrails(cand, norm_lang, target_set)
            if ok:
                return cand, None, False
            last_reason = reason
            last_ol = last_ol or is_ol
        return None, last_reason or "guardrail_rejected", last_ol

    # ------------------------------------------------------------------
    # Verified Multi-Job Combinations
    # ------------------------------------------------------------------

    def compose_pair(
        self,
        primary: AugmentationRecord,
        partner: AugmentationRecord,
        *,
        rng: random.Random | None = None,
        epoch: int = 0,
        draw_idx: int = 0,
        allow_same_code_pair: bool = True,
        require_same_lang_and_source: bool = True,
        require_source_provenance: bool | None = None,
        strict_refuse_double_combination: bool | None = None,
        record_audit: bool = False,
    ) -> AugmentationResult:
        """Compose two explicitly paired training records with full D1 guardrails.

        - Refuses non-train splits.
        - Refuses (raises ``DoubleCombinationError`` when strict) if either parent
          already has ``synthetic_combination=1``.
        - Requires two distinct eligible parent IDs.
        - Retains genuine same-code pairs with 1 distinct label when
          ``allow_same_code_pair=True`` (explicit pairing), while automatic pool
          sampling passes ``allow_same_code_pair=False`` to require distinct UUIDs.
        - Recomputes sorted canonical union and distinct count; rejects >slot_capacity
          (>5), >max_input_len (>128 CANINE tokens), held-out collisions, and
          conflicting known titles.
        """
        strict_refuse = (
            self.policy.strict_refuse_double_combination
            if strict_refuse_double_combination is None
            else strict_refuse_double_combination
        )
        norm_lang = normalize_language_tag(primary.lang)
        orig_text = normalize_input_text(primary.text, profile=self.policy.input_profile)
        orig_targets = tuple(sorted(set(str(t) for t in primary.targets)))

        def _skip(reason: str, *, is_overlength: bool = False) -> AugmentationResult:
            res = AugmentationResult(
                text=orig_text,
                lang=norm_lang,
                targets=orig_targets,
                operator=OP_ORIGINAL,
                parent_ids=(primary.effective_parent_id,),
                skipped_reason=reason,
                is_overlength=is_overlength,
                modified=False,
                original_text=orig_text,
                original_lang=norm_lang,
                distinct_target_count=len(orig_targets),
                target_count_changed=False,
                attempted_operator=OP_VERIFIED_COMBINATION,
            )
            if record_audit:
                self.audit.record(res)
            return res

        # Hard refusal on double-combination.
        if primary.is_synthetic_combination or partner.is_synthetic_combination:
            if strict_refuse:
                raise DoubleCombinationError(
                    "Refusing to combine a record that already has synthetic_combination=1 "
                    f"(primary={primary.record_id!r}, partner={partner.record_id!r})."
                )
            return _skip("already_synthetic_combination")

        if not self.policy.is_training_split:
            return _skip("non_train_split")

        if not is_composition_supported_language(norm_lang):
            return _skip("unsupported_language")

        need_provenance = (
            self.policy.require_source_provenance_for_composition
            if require_source_provenance is None
            else require_source_provenance
        )
        if need_provenance:
            if not primary.source or not partner.source:
                return _skip("missing_source_provenance")

        partner_lang = normalize_language_tag(partner.lang)
        if require_same_lang_and_source:
            if partner_lang != norm_lang:
                return _skip("cross_language_pair_disallowed")
            if (primary.source or "") != (partner.source or ""):
                return _skip("cross_source_pair_disallowed")

        ok_primary, reason_primary = check_combination_eligibility(primary)
        if not ok_primary:
            return _skip(f"primary_{reason_primary}")

        ok_partner, reason_partner = check_combination_eligibility(partner)
        if not ok_partner:
            return _skip(f"partner_{reason_partner}")

        if primary.effective_parent_id == partner.effective_parent_id:
            return _skip("duplicate_parent_id")

        primary_set = frozenset(str(t) for t in primary.targets)
        partner_set = frozenset(str(t) for t in partner.targets)
        if not allow_same_code_pair and primary_set == partner_set:
            return _skip("identical_target_uuids")

        union_targets = tuple(sorted(primary_set | partner_set))
        if len(union_targets) > self.policy.slot_capacity:
            return _skip("over_capacity")

        effective_rng = (
            rng
            if rng is not None
            else make_record_rng(
                self.policy.run_seed,
                epoch,
                f"{primary.record_id}+{partner.record_id}",
                draw_idx,
                stream="compose",
            )
        )

        # Vary presentation order reproducibly and record pair + order.
        if effective_rng.random() < 0.5:
            first, second = primary, partner
            order_tag = "primary_first"
        else:
            first, second = partner, primary
            order_tag = "partner_first"

        spec = LANG_CONNECTORS_V1[norm_lang]
        template = effective_rng.choice(spec.join_templates)
        combined_text = format_combined_title(first.text, second.text, norm_lang, template=template)

        ok_guard, guard_reason, is_ol = self._check_candidate_guardrails(
            combined_text, norm_lang, frozenset(union_targets)
        )
        if not ok_guard:
            return _skip(guard_reason or "guardrail_rejected", is_overlength=is_ol)

        res = AugmentationResult(
            text=combined_text,
            lang=norm_lang,
            targets=union_targets,
            operator=OP_VERIFIED_COMBINATION,
            parent_ids=(first.effective_parent_id, second.effective_parent_id),
            skipped_reason=None,
            is_overlength=False,
            modified=True,
            original_text=orig_text,
            original_lang=norm_lang,
            presentation_order=(order_tag, first.effective_parent_id, second.effective_parent_id),
            connector_used=template,
            distinct_target_count=len(union_targets),
            target_count_changed=(len(union_targets) != len(orig_targets)),
            attempted_operator=OP_VERIFIED_COMBINATION,
        )
        if record_audit:
            self.audit.record(res)
        return res

    def _sample_combination(
        self,
        record: AugmentationRecord,
        rng: random.Random,
        *,
        epoch: int,
        draw_idx: int,
    ) -> AugmentationResult | None:
        norm_lang = normalize_language_tag(record.lang)
        if self.policy.require_source_provenance_for_composition and not record.source:
            return None
        if not is_composition_supported_language(norm_lang):
            return None

        ok_primary, reason_primary = check_combination_eligibility(record)
        if not ok_primary:
            orig_text = normalize_input_text(record.text, profile=self.policy.input_profile)
            orig_targets = tuple(sorted(set(str(t) for t in record.targets)))
            return AugmentationResult(
                text=orig_text,
                lang=norm_lang,
                targets=orig_targets,
                operator=OP_ORIGINAL,
                parent_ids=(record.effective_parent_id,),
                skipped_reason=f"primary_{reason_primary}",
                is_overlength=False,
                modified=False,
                original_text=orig_text,
                original_lang=norm_lang,
                distinct_target_count=len(orig_targets),
                target_count_changed=False,
                attempted_operator=OP_VERIFIED_COMBINATION,
            )

        src = str(record.source or "")
        candidates = (
            self._pool_by_lang_source.get((norm_lang, src), [])
            if self.policy.require_source_provenance_for_composition or src
            else self._pool_by_lang.get(norm_lang, [])
        )
        if not candidates:
            return None

        primary_set = frozenset(str(t) for t in record.targets)
        eligible_partners = [
            cand
            for cand in candidates
            if cand.effective_parent_id != record.effective_parent_id
            and frozenset(str(t) for t in cand.targets) != primary_set
            and len(primary_set | frozenset(str(t) for t in cand.targets)) <= self.policy.slot_capacity
        ]
        if not eligible_partners:
            return None

        # Try up to 5 deterministic draws to avoid overlength or held-out collisions.
        sampled_indices = list(range(len(eligible_partners)))
        rng.shuffle(sampled_indices)
        last_result: AugmentationResult | None = None
        for idx in sampled_indices[:5]:
            partner = eligible_partners[idx]
            attempt = self.compose_pair(
                record,
                partner,
                rng=rng,
                epoch=epoch,
                draw_idx=draw_idx,
                allow_same_code_pair=False,
                require_same_lang_and_source=bool(
                    self.policy.require_source_provenance_for_composition or src
                ),
                record_audit=False,
            )
            if attempt.modified:
                return attempt
            last_result = attempt
        return last_result

    def generate_historical_en_replay_combinations(
        self,
        en_records: Sequence[AugmentationRecord],
        translations_by_parent_and_lang: Mapping[tuple[str, str], AugmentationRecord],
        *,
        target_langs: Sequence[str] = SUPPORTED_LANGUAGES,
        max_pairs: int = 100,
        seed: int | None = None,
    ) -> list[AugmentationResult]:
        """Historical English-seeded replay mode (default seed 20260514).

        Pairs eligible English seed records deterministically and projects each
        accepted English pair into supported target languages using
        ``LANG_CONNECTORS_V1`` (disabling unsupported languages and preserving
        script-specific connectors like Russian ``"и"`` and space-free CJK).
        """
        if not self.policy.is_training_split:
            return []
        replay_seed = self.policy.historical_replay_seed if seed is None else int(seed)
        rng = random.Random(replay_seed)

        eligible_en: list[AugmentationRecord] = []
        for rec in en_records:
            if normalize_language_tag(rec.lang) != "en":
                continue
            if rec.is_synthetic_combination:
                if self.policy.strict_refuse_double_combination:
                    raise DoubleCombinationError(
                        f"Refusing historical replay input with synthetic_combination=1: {rec.record_id!r}"
                    )
                continue
            ok, _ = check_combination_eligibility(rec)
            if ok:
                eligible_en.append(rec)

        if len(eligible_en) < 2 or max_pairs <= 0:
            return []

        ordered_en = sorted(eligible_en, key=lambda r: (r.effective_parent_id, r.record_id))
        results: list[AugmentationResult] = []
        seen_pairs: set[tuple[str, str]] = set()
        attempts = 0
        max_attempts = max_pairs * 10

        while len(seen_pairs) < max_pairs and attempts < max_attempts:
            attempts += 1
            a = rng.choice(ordered_en)
            b = rng.choice(ordered_en)
            if a.effective_parent_id == b.effective_parent_id:
                continue
            pair_key = tuple(sorted((a.effective_parent_id, b.effective_parent_id)))
            if pair_key in seen_pairs:
                continue
            if frozenset(a.targets) == frozenset(b.targets):
                continue
            if len(frozenset(a.targets) | frozenset(b.targets)) > self.policy.slot_capacity:
                continue

            en_res = self.compose_pair(
                a,
                b,
                rng=rng,
                allow_same_code_pair=False,
                require_same_lang_and_source=False,
                record_audit=True,
            )
            if not en_res.modified:
                continue
            seen_pairs.add(pair_key)
            results.append(en_res)

            # Project into each supported non-English target language where both translations exist.
            for lang in target_langs:
                norm_lang = normalize_language_tag(lang)
                if norm_lang == "en" or not is_composition_supported_language(norm_lang):
                    continue
                t_a = translations_by_parent_and_lang.get((a.effective_parent_id, norm_lang))
                t_b = translations_by_parent_and_lang.get((b.effective_parent_id, norm_lang))
                if t_a is None or t_b is None:
                    continue
                proj_res = self.compose_pair(
                    t_a,
                    t_b,
                    rng=rng,
                    allow_same_code_pair=False,
                    require_same_lang_and_source=False,
                    record_audit=True,
                )
                if proj_res.modified:
                    results.append(proj_res)

        return results

    # ------------------------------------------------------------------
    # Main Entry Point
    # ------------------------------------------------------------------

    def augment(
        self,
        record: AugmentationRecord | None = None,
        *,
        text: str | None = None,
        lang: str | None = None,
        targets: Sequence[str] | None = None,
        source: str | None = None,
        record_id: str | int = "0",
        parent_id: str | None = None,
        period: str | None = None,
        synthetic_combination: int | bool = 0,
        epoch: int = 0,
        draw_idx: int = 0,
        rng: random.Random | None = None,
        unk_rng: random.Random | None = None,
        force_operator: str | None = None,
        record_audit: bool = True,
    ) -> AugmentationResult:
        """Apply policy-driven controlled augmentation to one record.

        Accepts either an ``AugmentationRecord`` or explicit keyword fields
        ``(text, lang, targets, source, record_id, ...)``.
        """
        if record is None:
            if text is None or lang is None or targets is None:
                raise ValueError("Provide either 'record' or (text, lang, targets).")
            record = AugmentationRecord(
                record_id=str(record_id),
                text=str(text),
                lang=str(lang),
                targets=tuple(str(t) for t in targets),
                source=source,
                parent_id=parent_id,
                period=period,
                synthetic_combination=synthetic_combination,
            )

        norm_lang = normalize_language_tag(record.lang)
        orig_text = normalize_input_text(record.text, profile=self.policy.input_profile)
        orig_targets = tuple(sorted(set(str(t) for t in record.targets)))
        orig_prepared = build_model_input(
            orig_text,
            norm_lang,
            profile=self.policy.input_profile,
            tokenizer=self.tokenizer,
            max_input_len=self.policy.max_input_len,
        )

        # Non-training splits or disabled policy: zero stochastic transforms or unk masking.
        if not self.policy.enabled or not self.policy.is_training_split:
            reason = "non_train_split" if not self.policy.is_training_split else "policy_disabled"
            res = AugmentationResult(
                text=orig_text,
                lang=norm_lang,
                targets=orig_targets,
                operator=OP_ORIGINAL,
                parent_ids=(record.effective_parent_id,),
                skipped_reason=reason if force_operator is not None else None,
                is_overlength=orig_prepared.is_overlength,
                modified=False,
                original_text=orig_text,
                original_lang=norm_lang,
                distinct_target_count=len(orig_targets),
                target_count_changed=False,
                attempted_operator=force_operator or OP_ORIGINAL,
            )
            if record_audit:
                self.audit.record(res)
            return res

        # Never augment non-usable/negative rows under D1 ordinary augmentation.
        if record.is_junk or record.input_status != STATUS_USABLE:
            res = AugmentationResult(
                text=orig_text,
                lang=norm_lang,
                targets=orig_targets,
                operator=OP_ORIGINAL,
                parent_ids=(record.effective_parent_id,),
                skipped_reason="non_usable_excluded_from_d1",
                is_overlength=orig_prepared.is_overlength,
                modified=False,
                original_text=orig_text,
                original_lang=norm_lang,
                distinct_target_count=len(orig_targets),
                target_count_changed=False,
                attempted_operator=force_operator or OP_ORIGINAL,
            )
            if record_audit:
                self.audit.record(res)
            return res

        effective_rng = (
            rng
            if rng is not None
            else make_record_rng(
                self.policy.run_seed, epoch, record.record_id, draw_idx, stream="aug"
            )
        )

        if force_operator is not None:
            if force_operator not in ALL_OPERATORS:
                raise ValueError(f"Unknown operator {force_operator!r}; expected one of {ALL_OPERATORS}.")
            chosen_op = force_operator
        else:
            chosen_op = self._choose_operator(
                effective_rng, has_source_provenance=bool(record.source)
            )

        out_text = orig_text
        out_targets = orig_targets
        applied_op = OP_ORIGINAL
        parent_ids: tuple[str, ...] = (record.effective_parent_id,)
        skipped_reason: str | None = None
        is_overlength = orig_prepared.is_overlength
        modified = False
        presentation_order: tuple[str, ...] = ()
        connector_used: str | None = None

        if chosen_op == OP_ORIGINAL:
            pass
        elif chosen_op == OP_PUNCTUATION_SPACING:
            cand, reason, ol = self.apply_punctuation_spacing(record, effective_rng)
            if cand is not None:
                out_text = cand
                applied_op = OP_PUNCTUATION_SPACING
                modified = True
            else:
                skipped_reason = reason
                is_overlength = is_overlength or ol
        elif chosen_op == OP_ABBREVIATION:
            cand, reason, ol = self.apply_abbreviation(record, effective_rng)
            if cand is not None:
                out_text = cand
                applied_op = OP_ABBREVIATION
                modified = True
            else:
                skipped_reason = reason
                is_overlength = is_overlength or ol
        elif chosen_op == OP_HISTORICAL_SPELLING_CASE:
            cand, reason, ol = self.apply_historical_spelling_case(record, effective_rng)
            if cand is not None:
                out_text = cand
                applied_op = OP_HISTORICAL_SPELLING_CASE
                modified = True
            else:
                skipped_reason = reason
                is_overlength = is_overlength or ol
        elif chosen_op == OP_OCR_HANDWRITING:
            cand, reason, ol = self.apply_ocr_handwriting(record, effective_rng)
            if cand is not None:
                out_text = cand
                applied_op = OP_OCR_HANDWRITING
                modified = True
            else:
                skipped_reason = reason
                is_overlength = is_overlength or ol
        elif chosen_op == OP_VERIFIED_COMBINATION:
            if record.is_synthetic_combination:
                if self.policy.strict_refuse_double_combination:
                    raise DoubleCombinationError(
                        f"Refusing to double-combine incoming row with synthetic_combination=1: {record.record_id!r}"
                    )
                skipped_reason = "already_synthetic_combination"
            elif self.policy.require_source_provenance_for_composition and not record.source:
                skipped_reason = "missing_source_provenance"
            elif not is_composition_supported_language(norm_lang):
                skipped_reason = "unsupported_language"
            else:
                combo_res = self._sample_combination(
                    record, effective_rng, epoch=epoch, draw_idx=draw_idx
                )
                if combo_res is not None and combo_res.modified:
                    out_text = combo_res.text
                    out_targets = combo_res.targets
                    applied_op = OP_VERIFIED_COMBINATION
                    parent_ids = combo_res.parent_ids
                    modified = True
                    presentation_order = combo_res.presentation_order
                    connector_used = combo_res.connector_used
                    is_overlength = combo_res.is_overlength
                elif combo_res is not None:
                    skipped_reason = combo_res.skipped_reason
                    is_overlength = is_overlength or combo_res.is_overlength
                else:
                    skipped_reason = "no_eligible_combination_partner"

        # Independent unk language masking (logged separately from text edits).
        out_lang, lang_masked = self._apply_unk_lang_mask(
            norm_lang,
            epoch=epoch,
            record_id=record.record_id,
            draw_idx=draw_idx,
            unk_rng=unk_rng,
        )

        res = AugmentationResult(
            text=out_text,
            lang=out_lang,
            targets=out_targets,
            operator=applied_op,
            parent_ids=parent_ids,
            skipped_reason=skipped_reason,
            is_overlength=is_overlength,
            modified=modified,
            original_text=orig_text,
            original_lang=norm_lang,
            lang_masked_to_unk=lang_masked,
            presentation_order=presentation_order,
            connector_used=connector_used,
            distinct_target_count=len(out_targets),
            target_count_changed=(len(out_targets) != len(orig_targets)),
            attempted_operator=chosen_op,
        )
        if record_audit:
            self.audit.record(res)
        return res
