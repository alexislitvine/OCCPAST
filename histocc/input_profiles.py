"""Named input/runtime profiles and shared text normalization for OCCPAST.

Implements Package A1 (shared punctuation-preserving input normalization) while
freezing existing archived checkpoint and HISCO behaviors behind explicit
compatibility profiles so archived weights never silently change behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import unicodedata
from typing import Any


LEGACY_HISCO_PROFILE = "legacy_hisco"
LEGACY_PST2_V1_PROFILE = "legacy_pst2_v1"
PST2_V2_PROFILE = "pst2_v2"

HARD_MAX_PREDICTED_CODES = 5
DEFAULT_MAX_INPUT_LEN = 128
DEFAULT_UNK_LANG = "unk"
INPUT_SEP_TOKEN = "[SEP]"

_LEGACY_CLI_PUNCT_RE = re.compile(r"[,\.;:/\\]")
_WHITESPACE_RE = re.compile(r"\s+")
_HORIZONTAL_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
_NULL_LANG_VALUES = frozenset({"", "nan", "none", "null", "<na>", "na"})


@dataclass(frozen=True)
class InputProfile:
    """Explicit named input/compatibility profile for OCCPAST pipelines."""

    name: str
    version: str
    system: str
    unicode_normalization: str = "NFC"
    collapse_whitespace: bool = True
    preserve_line_breaks: bool = False
    lowercase: bool = False
    transliterate_ascii: bool = False
    strip_legacy_cli_punctuation: bool = False
    strip_training_edge_chars: bool = False
    replace_slash_with_space_on_export: bool = False
    canonical_code_width: int | None = None
    default_slot_capacity: int = HARD_MAX_PREDICTED_CODES
    allow_trailing_zero_strip: bool = False
    max_input_len: int = DEFAULT_MAX_INPUT_LEN
    default_unk_lang: str = DEFAULT_UNK_LANG

    def __post_init__(self) -> None:
        if (
            isinstance(self.default_slot_capacity, bool)
            or not isinstance(self.default_slot_capacity, int)
            or self.default_slot_capacity < 1
            or self.default_slot_capacity > HARD_MAX_PREDICTED_CODES
        ):
            raise ValueError(
                f"InputProfile.default_slot_capacity must be in [1, {HARD_MAX_PREDICTED_CODES}], "
                f"got {self.default_slot_capacity!r}."
            )
        if self.name == PST2_V2_PROFILE:
            if self.default_slot_capacity != HARD_MAX_PREDICTED_CODES:
                raise ValueError(
                    f"InputProfile '{PST2_V2_PROFILE}' requires exact default_slot_capacity="
                    f"{HARD_MAX_PREDICTED_CODES}, got {self.default_slot_capacity!r}."
                )
            if self.canonical_code_width != 9:
                raise ValueError(
                    f"InputProfile '{PST2_V2_PROFILE}' requires canonical_code_width=9, "
                    f"got {self.canonical_code_width!r}."
                )


PROFILE_REGISTRY: dict[str, InputProfile] = {
    LEGACY_HISCO_PROFILE: InputProfile(
        name=LEGACY_HISCO_PROFILE,
        version="legacy_hisco_v1",
        system="hisco",
        unicode_normalization="NFC",
        collapse_whitespace=True,
        preserve_line_breaks=False,
        lowercase=True,
        transliterate_ascii=True,
        strip_legacy_cli_punctuation=True,
        strip_training_edge_chars=True,
        replace_slash_with_space_on_export=True,
        canonical_code_width=5,
        default_slot_capacity=5,
        allow_trailing_zero_strip=False,
        max_input_len=DEFAULT_MAX_INPUT_LEN,
        default_unk_lang=DEFAULT_UNK_LANG,
    ),
    LEGACY_PST2_V1_PROFILE: InputProfile(
        name=LEGACY_PST2_V1_PROFILE,
        version="legacy_pst2_v1",
        system="pst",
        unicode_normalization="NFC",
        collapse_whitespace=True,
        preserve_line_breaks=False,
        lowercase=True,
        transliterate_ascii=True,
        strip_legacy_cli_punctuation=True,
        strip_training_edge_chars=True,
        replace_slash_with_space_on_export=True,
        canonical_code_width=8,
        default_slot_capacity=4,
        allow_trailing_zero_strip=True,
        max_input_len=DEFAULT_MAX_INPUT_LEN,
        default_unk_lang=DEFAULT_UNK_LANG,
    ),
    PST2_V2_PROFILE: InputProfile(
        name=PST2_V2_PROFILE,
        version="pst2_v2.0",
        system="pst",
        unicode_normalization="NFC",
        collapse_whitespace=True,
        preserve_line_breaks=False,
        lowercase=False,
        transliterate_ascii=False,
        strip_legacy_cli_punctuation=False,
        strip_training_edge_chars=False,
        replace_slash_with_space_on_export=False,
        canonical_code_width=9,
        default_slot_capacity=5,
        allow_trailing_zero_strip=False,
        max_input_len=DEFAULT_MAX_INPUT_LEN,
        default_unk_lang=DEFAULT_UNK_LANG,
    ),
}


@dataclass(frozen=True)
class PreparedInput:
    """Structured model-input record preserving raw text and length diagnostics."""

    raw_text: str | None
    raw_lang: str | None
    normalized_lang: str
    normalized_text: str
    model_input: str
    profile_name: str
    profile_version: str
    estimated_token_length: int
    max_input_len: int
    is_overlength: bool
    truncated_token_count: int
    length_source: str


def get_input_profile(profile: str | InputProfile) -> InputProfile:
    """Resolve a profile name or InputProfile instance."""
    if isinstance(profile, InputProfile):
        return profile
    key = str(profile).strip().lower()
    if key not in PROFILE_REGISTRY:
        supported = ", ".join(sorted(PROFILE_REGISTRY))
        raise ValueError(f"Unknown input profile '{profile}'. Supported profiles: {supported}")
    return PROFILE_REGISTRY[key]


def default_profile_for_system(system: str) -> InputProfile:
    """Return the backward-compatible default profile for a system name."""
    if str(system).strip().lower() == "hisco":
        return PROFILE_REGISTRY[LEGACY_HISCO_PROFILE]
    return PROFILE_REGISTRY[LEGACY_PST2_V1_PROFILE]


def read_csv_kwargs_no_na_coercion() -> dict[str, Any]:
    """Safe pandas.read_csv kwargs that preserve literal strings like 'NA'."""
    return {
        "dtype": str,
        "keep_default_na": False,
        "na_filter": False,
    }


def is_missing_raw_value(value: object) -> bool:
    """Return True only for genuine missing/NaN values, NOT literal strings like 'NA'.

    Handles None, float NaN, numpy NaN, and pandas NA/NaT without requiring
    pandas or numpy to be imported.
    """
    if value is None:
        return True
    if isinstance(value, str):
        return False
    if isinstance(value, float):
        return math.isnan(value)
    type_name = type(value).__name__
    if type_name in {"NAType", "NaTType"}:
        return True
    try:
        # Scalar NaN objects (e.g. numpy.float64('nan')) satisfy value != value
        # without raising; guard against array-like objects where != returns array.
        eq = value == value
        if isinstance(eq, bool) and not eq:
            return True
    except Exception:
        pass
    return False


def normalize_language_tag(
    lang: object,
    fallback: str = DEFAULT_UNK_LANG,
) -> str:
    """Normalize a language tag once with an explicit fallback for missing tags."""
    fb = str(fallback).strip().lower()
    if not fb:
        raise ValueError("fallback language must be a non-empty string.")
    if is_missing_raw_value(lang):
        return fb
    normalized = unicodedata.normalize("NFC", str(lang)).strip().lower()
    if normalized in _NULL_LANG_VALUES:
        return fb
    return normalized


def _transliterate_legacy_ascii(text: str) -> str:
    try:
        from unidecode import unidecode  # type: ignore

        return unidecode(text)
    except ImportError:
        # Pure-stdlib fallback when optional unidecode is unavailable.
        return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _collapse_whitespace(text: str, *, preserve_line_breaks: bool) -> str:
    if not preserve_line_breaks:
        return _WHITESPACE_RE.sub(" ", text).strip()

    # Preserve meaningful line breaks as an explicit versioned exception.
    normalized_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cleaned_lines = [
        _HORIZONTAL_WHITESPACE_RE.sub(" ", line).strip()
        for line in normalized_lines
    ]
    # Remove leading/trailing completely empty lines while retaining internal breaks.
    while cleaned_lines and cleaned_lines[0] == "":
        cleaned_lines.pop(0)
    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()
    return "\n".join(cleaned_lines)


def normalize_input_text(
    value: object,
    profile: str | InputProfile = PST2_V2_PROFILE,
    *,
    preserve_line_breaks: bool | None = None,
    stage: str = "model",
) -> str:
    """Normalize a raw occupation string according to a named profile.

    Parameters
    ----------
    value:
        Raw input value (str, None, NaN, etc.). Missing values return ``""``
        before string conversion; literal ``"NA"`` is preserved as ``"NA"``.
    profile:
        Profile name or ``InputProfile`` instance. Defaults to ``pst2_v2``.
    preserve_line_breaks:
        Optional override to keep normalized ``\\n`` line breaks as an explicit
        input feature (only applies when collapsing whitespace).
    stage:
        ``"model"`` (default) or ``"cli"``. For ``pst2_v2``, both stages are
        identical (single shared punctuation-preserving function). For legacy
        profiles, ``"cli"`` matches ``predict_OCCPAST.clean_string`` while
        ``"model"`` matches ``OccCANINE._prep_str``.
    """
    prof = get_input_profile(profile)
    if is_missing_raw_value(value):
        return ""

    text = str(value)
    if prof.unicode_normalization:
        text = unicodedata.normalize(prof.unicode_normalization, text)

    keep_breaks = prof.preserve_line_breaks if preserve_line_breaks is None else preserve_line_breaks

    if prof.name == PST2_V2_PROFILE:
        if prof.collapse_whitespace:
            text = _collapse_whitespace(text, preserve_line_breaks=keep_breaks)
        return text

    # Legacy compatibility profiles preserve exact archived behavior by stage.
    if stage == "cli":
        if prof.strip_legacy_cli_punctuation:
            text = _LEGACY_CLI_PUNCT_RE.sub("", text)
        if prof.collapse_whitespace:
            text = _collapse_whitespace(text, preserve_line_breaks=keep_breaks)
        return text

    if stage == "model":
        if prof.lowercase:
            text = text.lower()
        if prof.transliterate_ascii:
            text = _transliterate_legacy_ascii(text)
        return text

    if stage == "cli_and_model":
        if prof.strip_legacy_cli_punctuation:
            text = _LEGACY_CLI_PUNCT_RE.sub("", text)
        if prof.collapse_whitespace:
            text = _collapse_whitespace(text, preserve_line_breaks=keep_breaks)
        if prof.lowercase:
            text = text.lower()
        if prof.transliterate_ascii:
            text = _transliterate_legacy_ascii(text)
        return text

    raise ValueError(f"Unsupported normalization stage '{stage}'. Expected 'model', 'cli', or 'cli_and_model'.")


def estimate_canine_token_length(
    normalized_lang: str,
    normalized_text: str,
    *,
    tokenizer: Any = None,
    model_input: str | None = None,
) -> tuple[int, str]:
    """Measure or estimate CANINE input token length including special tokens.

    If a tokenizer is provided, uses ``tokenizer.encode(..., add_special_tokens=True,
    truncation=False)`` without breaking existing tokenizers. Otherwise computes
    the character-level CANINE length: ``[CLS] + lang + [SEP] + text + [SEP]``.
    """
    seq = model_input if model_input is not None else f"{normalized_lang}{INPUT_SEP_TOKEN}{normalized_text}"
    if tokenizer is not None:
        if hasattr(tokenizer, "encode"):
            try:
                ids = tokenizer.encode(seq, add_special_tokens=True, truncation=False)
                return len(ids), "tokenizer"
            except TypeError:
                ids = tokenizer.encode(seq, add_special_tokens=True)
                return len(ids), "tokenizer"
        if hasattr(tokenizer, "encode_plus"):
            encoded = tokenizer.encode_plus(
                seq,
                add_special_tokens=True,
                truncation=False,
                padding=False,
            )
            return len(encoded["input_ids"]), "tokenizer"

    # CANINE encodes each Unicode codepoint as one token, plus [CLS], internal [SEP], and trailing [SEP].
    return len(normalized_lang) + 1 + len(normalized_text) + 2, "canine_char_estimate"


def build_model_input(
    raw_text: object,
    lang: object = DEFAULT_UNK_LANG,
    profile: str | InputProfile = PST2_V2_PROFILE,
    *,
    preserve_line_breaks: bool | None = None,
    tokenizer: Any = None,
    max_input_len: int | None = None,
    stage: str = "model",
) -> PreparedInput:
    """Construct ``lang[SEP]title`` exactly once while retaining raw fields & truncation risk."""
    prof = get_input_profile(profile)
    raw_str = None if is_missing_raw_value(raw_text) else str(raw_text)
    raw_lang_str = None if is_missing_raw_value(lang) else str(lang)

    normalized_lang = normalize_language_tag(lang, fallback=prof.default_unk_lang)
    normalized_text = normalize_input_text(
        raw_text,
        profile=prof,
        preserve_line_breaks=preserve_line_breaks,
        stage=stage,
    )
    model_input = f"{normalized_lang}{INPUT_SEP_TOKEN}{normalized_text}"

    effective_max_len = prof.max_input_len if max_input_len is None else int(max_input_len)
    token_len, length_source = estimate_canine_token_length(
        normalized_lang,
        normalized_text,
        tokenizer=tokenizer,
        model_input=model_input,
    )
    truncated_tokens = max(0, token_len - effective_max_len)

    return PreparedInput(
        raw_text=raw_str,
        raw_lang=raw_lang_str,
        normalized_lang=normalized_lang,
        normalized_text=normalized_text,
        model_input=model_input,
        profile_name=prof.name,
        profile_version=prof.version,
        estimated_token_length=token_len,
        max_input_len=effective_max_len,
        is_overlength=truncated_tokens > 0,
        truncated_token_count=truncated_tokens,
        length_source=length_source,
    )


def make_grouping_key(raw_text: object, lang: object = DEFAULT_UNK_LANG) -> tuple[str, str]:
    """Permissive grouping key for duplicate analysis only (NEVER pass to model)."""
    normalized_lang = normalize_language_tag(lang)
    if is_missing_raw_value(raw_text):
        return normalized_lang, ""
    text = unicodedata.normalize("NFC", str(raw_text)).casefold()
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return normalized_lang, text
