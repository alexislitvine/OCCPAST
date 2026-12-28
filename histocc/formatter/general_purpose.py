"""General-purpose blocky sequence formatter (Packages A2 & B1).

Supports both:
- Legacy ``BlockyFormatter`` behavior for existing callers/checkpoints (EOS-padding
  of shorter codes, legacy ``sanitize`` breaking at first blank, default
  ``construct_general_purpose_formatter``).
- Canonical fixed-width ``pst2_v2`` mode (``construct_pst2_v2_formatter`` or
  ``fixed_width_zero_pad=True`` / ``canonical_pst2_v2=True``):
  - Explicitly separates slot capacity (``slot_capacity`` / ``max_num_codes``,
    e.g. 5) from code width (``block_size`` / ``component_width``, e.g. 9).
  - Right-zero-pads 8-component codes to 9 REAL numeric tokens (``mapping["0"]``),
    NEVER EOS-padding inside code blocks.
  - Guarantees numeric ``"0"`` has an independent token ID distinct from
    ``UNK_IDX``, ``PAD_IDX``, ``BOS_IDX``, ``EOS_IDX``, and ``SEP_IDX``.
  - Treats multi-digit components (e.g. ``"35"``) as a single token.
  - Supports runtime ``max_num_codes`` bounding cleanly on both formatting and
    parsing (validating ``1 <= cap <= slot_capacity``) and permanent PAD-block stop.
  - Formats empty/no-valid-target rows cleanly to all-PAD blocks without inserting ``"?"``.

Pure-Python + NumPy importable (``pandas`` is optional).
"""

from __future__ import annotations

from functools import partial
import math
import string
from typing import Any, Callable, Mapping, Sequence

import numpy as np

try:
    import pandas as pd  # type: ignore
except ImportError:  # pragma: no cover
    pd = None  # type: ignore

from .constants import UNK_IDX, PAD_IDX, BOS_IDX, EOS_IDX, SEP_IDX
from ..input_profiles import HARD_MAX_PREDICTED_CODES


_SPECIAL_TOKEN_IDS = frozenset({UNK_IDX, PAD_IDX, BOS_IDX, EOS_IDX, SEP_IDX})
_NULL_SLOT_STRINGS = frozenset({"", "nan", "none", "null", "<na>"})


def default_general_purpose_chars(
    sep_value: str = "&",
    within_block_sep: str | None = ",",
) -> list[str]:
    """Return the exact default character/token vocabulary of ``construct_general_purpose_formatter``."""
    chars: list[int | str] = list(range(-999, 1000))
    chars += list(string.ascii_letters)
    chars += list(string.punctuation)
    excluded = {sep_value}
    if within_block_sep is not None:
        excluded.add(within_block_sep)
    return [str(c) for c in chars if str(c) not in excluded]


def build_mapping(chars: Sequence[int | str]) -> tuple[dict[str, int], dict[int, str]]:
    chars_str = [str(x) for x in chars]

    if not len(chars_str) == len(set(chars_str)):
        raise ValueError(f"Duplicate values in character-set: {chars_str}")

    for char in chars_str:
        if len(char) > 1:
            raise ValueError(f"Multi-character value in character-set: {chars_str}")

    map_char_idx = {
        str(x): i + SEP_IDX + 1 for i, x in enumerate(chars_str)
    }
    map_idx_char = {val: key for key, val in map_char_idx.items()}

    return map_char_idx, map_idx_char


def build_multichar_mapping(chars: Sequence[int | str]) -> tuple[dict[str, int], dict[int, str]]:
    chars_str = [str(x) for x in chars]

    if not len(chars_str) == len(set(chars_str)):
        raise ValueError(f"Duplicate values in character-set: {chars_str}")

    map_char_idx = {
        str(x): i + SEP_IDX + 1 for i, x in enumerate(chars_str)
    }
    map_idx_char = {val: key for key, val in map_char_idx.items()}

    return map_char_idx, map_idx_char


def format_code(
    raw_code: str,
    mapping: dict[str, int],
    block_size: int,
    within_block_sep: str | None = None,
    *,
    fixed_width_zero_pad: bool = False,
    min_unpadded_width: int | None = None,
    zero_pad_token: str = "0",
) -> list[int]:
    """Encode one occupational code string into ``block_size`` token IDs.

    In legacy mode (``fixed_width_zero_pad=False``), shorter codes are right-padded
    with ``EOS_IDX`` (preserving archived checkpoint behavior).

    In canonical fixed-width mode (``fixed_width_zero_pad=True``, e.g. ``pst2_v2``):
    - Splits on ``within_block_sep`` (trimming whitespace around each component token).
    - Rejects empty components, codes longer than ``block_size``, and codes shorter
      than ``min_unpadded_width`` (e.g. ``8`` for 8->9 PST2 v2).
    - Right-pads shorter codes with the REAL numeric token ``mapping[zero_pad_token]``
      (never ``EOS_IDX`` or ``PAD_IDX``), verifying it is distinct from all special IDs.
    - Encodes multi-digit tokens such as ``"35"`` as a single vocabulary token.
    """
    if fixed_width_zero_pad:
        if raw_code is None:
            raise ValueError("Cannot format None as a fixed-width code.")
        code_str = str(raw_code).strip()
        if not code_str:
            raise ValueError("Cannot format empty string as a fixed-width code.")
        if within_block_sep is not None:
            tokens = [part.strip() for part in code_str.split(within_block_sep)]
        else:
            tokens = list(code_str)
        if any(tok == "" for tok in tokens):
            raise ValueError(f"Empty token component in code {raw_code!r}.")
        if len(tokens) > block_size:
            raise ValueError(
                f"Code chunk {tokens} has {len(tokens)} tokens, longer than block size ({block_size})."
            )
        if min_unpadded_width is not None and len(tokens) < min_unpadded_width:
            raise ValueError(
                f"Code {raw_code!r} has {len(tokens)} components; expected at least "
                f"{min_unpadded_width} and at most {block_size} components."
            )
        if zero_pad_token not in mapping:
            raise ValueError(
                f"Zero-pad token {zero_pad_token!r} is missing from formatter mapping."
            )
        zero_id = mapping[zero_pad_token]
        if zero_id in _SPECIAL_TOKEN_IDS:
            raise ValueError(
                f"Zero-pad token {zero_pad_token!r} collides with special token ID {zero_id}."
            )
        while len(tokens) < block_size:
            tokens.append(zero_pad_token)
        label = []
        for tok in tokens:
            tok_id = mapping[tok]
            if tok_id in _SPECIAL_TOKEN_IDS:
                raise ValueError(
                    f"Code token {tok!r} mapped to reserved special ID {tok_id}."
                )
            label.append(tok_id)
        return label

    # Legacy behavior preserved verbatim for existing callers & checkpoints.
    label = []
    tokens_iter: Any = raw_code.split(within_block_sep) if within_block_sep is not None else raw_code

    for char in tokens_iter:
        label.append(mapping[char])

    if len(label) > block_size:
        raise ValueError(f"Code chunk {tokens_iter} longer than block size ({block_size})")

    padding = block_size - len(label)
    label.extend([EOS_IDX] * padding)

    return label


def clean_code(
    formatted_code: Sequence[int] | np.ndarray,
    rev_mapping: dict[int, str],
    within_block_sep: str | None = None,
    *,
    strict_fixed_width: bool = False,
    expected_block_size: int | None = None,
) -> str:
    """Decode one code block back to a code string.

    When ``strict_fixed_width=True``, rejects partial/corrupted blocks containing
    any special token ID (``UNK_IDX``, ``PAD_IDX``, ``BOS_IDX``, ``EOS_IDX``,
    ``SEP_IDX``), rejects unknown token IDs, and enforces exact ``expected_block_size``.
    """
    cleaned: list[str] = []

    if strict_fixed_width:
        code_ints = [int(idx) for idx in formatted_code]
        if expected_block_size is not None and len(code_ints) != expected_block_size:
            raise ValueError(
                f"Expected fixed-width block of length {expected_block_size}, got {len(code_ints)}."
            )
        for idx_int in code_ints:
            if idx_int in _SPECIAL_TOKEN_IDS:
                raise ValueError(
                    f"Partial or invalid fixed-width code block contains special token ID {idx_int}: {code_ints}"
                )
            if idx_int not in rev_mapping:
                raise ValueError(f"Unknown token ID {idx_int} in fixed-width code block: {code_ints}")
            cleaned.append(rev_mapping[idx_int])
    else:
        for idx in formatted_code:
            idx_int = int(idx)
            if idx_int in _SPECIAL_TOKEN_IDS:
                continue
            cleaned.append(rev_mapping.get(idx_int, "<UNK>"))

    join_char = within_block_sep if within_block_sep is not None else ""
    return join_char.join(cleaned)


def format_code_seq_blocky(
    raw_seq: str | Sequence[str],
    max_num_codes: int,
    block_size: int,
    mapping: dict[str, int],
    sep_value: str = "",
    within_block_sep: str | None = None,
    *,
    fixed_width_zero_pad: bool = False,
    min_unpadded_width: int | None = None,
    active_max_num_codes: int | None = None,
    allow_empty_seq: bool = False,
) -> np.ndarray:
    """Encode a sequence of 0..``max_num_codes`` codes into a fixed-length blocky array.

    Sequence layout is always ``[BOS_IDX] + (max_num_codes * block_size tokens) + [EOS_IDX]``.
    ``active_max_num_codes`` (if provided) enforces a runtime upper bound in
    ``[1, max_num_codes]`` on the number of emitted codes while preserving the
    checkpoint's full sequence tensor shape.
    """
    if isinstance(max_num_codes, bool) or max_num_codes < 1 or max_num_codes > HARD_MAX_PREDICTED_CODES:
        raise ValueError(
            f"max_num_codes must be within [1, {HARD_MAX_PREDICTED_CODES}], got {max_num_codes!r}."
        )
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}.")

    effective_cap = max_num_codes
    if active_max_num_codes is not None:
        if isinstance(active_max_num_codes, bool):
            raise ValueError(f"Runtime max_num_codes must be an integer, got {active_max_num_codes!r}.")
        effective_cap = int(active_max_num_codes)
        if effective_cap < 1 or effective_cap > max_num_codes or effective_cap > HARD_MAX_PREDICTED_CODES:
            raise ValueError(
                f"Runtime max_num_codes ({effective_cap}) must be within [1, {min(max_num_codes, HARD_MAX_PREDICTED_CODES)}]."
            )

    empty_allowed = bool(allow_empty_seq or fixed_width_zero_pad)

    if isinstance(raw_seq, str):
        if empty_allowed and raw_seq.strip() == "":
            seq: list[str] = []
        elif sep_value == "":
            seq = [raw_seq]
        else:
            seq = raw_seq.split(sep_value)
    else:
        seq = [str(code) for code in raw_seq if code is not None and str(code).strip() != ""]
        if not seq and not empty_allowed:
            raise ValueError("Empty code sequence is not allowed when allow_empty_seq=False.")

    if len(seq) > effective_cap:
        raise ValueError(
            f"Code sequence has {len(seq)} code(s), exceeding limit ({effective_cap}): {raw_seq!r}"
        )

    label = [BOS_IDX]

    for code in seq:
        label.extend(
            format_code(
                code,
                mapping,
                block_size,
                within_block_sep,
                fixed_width_zero_pad=fixed_width_zero_pad,
                min_unpadded_width=min_unpadded_width,
            )
        )

    # Pad unused slots to full model slot capacity (`max_num_codes`).
    padding = (max_num_codes - len(seq)) * block_size
    label.extend([PAD_IDX] * padding)

    label.append(EOS_IDX)

    return np.array(label, dtype=float)


def clean_code_seq_blocky(  # pylint: disable=C0116
    raw_pred: np.ndarray | Sequence[int],
    num_blocks: int,
    block_size: int,
    rev_mapping: dict[int, str],
    sep_value: str = "",
    within_block_sep: str | None = None,
    *,
    max_num_codes: int | None = None,
    stop_on_pad_block: bool = False,
    strict_fixed_width: bool = False,
) -> str:
    """Decode predicted blocky token IDs back to a joined code string.

    Runtime ``max_num_codes`` (if specified) validates ``1 <= max_num_codes <= num_blocks``
    and bounds the number of decoded blocks cleanly.
    """
    if isinstance(num_blocks, bool) or num_blocks < 1 or num_blocks > HARD_MAX_PREDICTED_CODES:
        raise ValueError(
            f"num_blocks must be within [1, {HARD_MAX_PREDICTED_CODES}], got {num_blocks!r}."
        )
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}.")

    effective_blocks = num_blocks
    if max_num_codes is not None:
        if isinstance(max_num_codes, bool):
            raise ValueError(f"Runtime max_num_codes must be an integer, got {max_num_codes!r}.")
        effective_blocks = int(max_num_codes)
        if effective_blocks < 1 or effective_blocks > num_blocks or effective_blocks > HARD_MAX_PREDICTED_CODES:
            raise ValueError(
                f"Runtime max_num_codes ({effective_blocks}) must be within [1, {min(num_blocks, HARD_MAX_PREDICTED_CODES)}]."
            )

    pred_arr = np.asarray(raw_pred)
    start_idx = 1  # skip initial BOS
    chunks: list[str] = []

    for _ in range(effective_blocks):
        end_idx = start_idx + block_size
        chunk = pred_arr[start_idx:end_idx]

        if len(chunk) == 0:
            break

        if (chunk == PAD_IDX).all():
            if stop_on_pad_block:
                break
        else:
            chunks.append(
                clean_code(
                    chunk,
                    rev_mapping,
                    within_block_sep,
                    strict_fixed_width=strict_fixed_width,
                    expected_block_size=block_size,
                )
            )

        start_idx = end_idx

    return sep_value.join(chunks)


def _is_missing_cell(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, str):
        return value.strip().lower() in _NULL_SLOT_STRINGS
    type_name = type(value).__name__
    if type_name in {"NAType", "NaTType"}:
        return True
    try:
        eq = value == value
        if isinstance(eq, bool) and not eq:
            return True
    except Exception:
        pass
    return False


class BlockyFormatter:
    """General-purpose formatter mapping occupational codes to fixed-width blocky sequences.

    Separates slot capacity (``slot_capacity`` / ``max_num_codes``) from code width
    (``block_size`` / ``component_width``) and supports runtime ``max_num_codes``
    caps during both formatting and decoding while preserving exact legacy behavior
    for existing callers and archived checkpoints.
    """

    format_seq: Callable
    clean_seq: Callable

    def __init__(
        self,
        target_cols: Sequence[str],
        block_size: int,
        map_char_idx: dict[str, int],
        map_idx_char: dict[int, str],
        sep_value: str = "",
        within_block_sep: str | None = None,
        *,
        max_num_codes: int | None = None,
        fixed_width_zero_pad: bool = False,
        min_unpadded_width: int | None = None,
        allow_empty_seq: bool | None = None,
        skip_blank_slots: bool = False,
        stop_on_pad_block: bool = False,
        strict_fixed_width: bool = False,
    ):
        self.target_cols = list(target_cols)
        if max_num_codes is not None:
            if isinstance(max_num_codes, bool):
                raise ValueError(f"max_num_codes must be an integer, got {max_num_codes!r}.")
            resolved_capacity = int(max_num_codes)
            if resolved_capacity < 1 or resolved_capacity > HARD_MAX_PREDICTED_CODES:
                raise ValueError(
                    f"max_num_codes must be within [1, {HARD_MAX_PREDICTED_CODES}], got {resolved_capacity}."
                )
            if self.target_cols and resolved_capacity != len(self.target_cols):
                raise ValueError(
                    f"Explicit max_num_codes ({resolved_capacity}) does not match "
                    f"len(target_cols) ({len(self.target_cols)})."
                )
        else:
            resolved_capacity = len(self.target_cols)
            if resolved_capacity < 1 or resolved_capacity > HARD_MAX_PREDICTED_CODES:
                raise ValueError(
                    f"BlockyFormatter requires 1..{HARD_MAX_PREDICTED_CODES} target_cols or "
                    f"explicit max_num_codes in [1, {HARD_MAX_PREDICTED_CODES}], got {resolved_capacity}."
                )

        if int(block_size) < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}.")

        self.max_num_codes = resolved_capacity
        self.block_size = int(block_size)

        self.map_char_idx = dict(map_char_idx)
        self.map_idx_char = dict(map_idx_char)

        # Ensure vocabulary IDs never collide with reserved special token IDs.
        colliding = set(self.map_idx_char.keys()).intersection(_SPECIAL_TOKEN_IDS)
        if colliding:
            raise ValueError(
                f"Formatter vocabulary IDs collide with special token IDs: {sorted(colliding)}"
            )

        if within_block_sep is not None and within_block_sep == sep_value:
            raise ValueError(
                f"Cannot use same separator for between as within chunks ({sep_value} == {within_block_sep})"
            )

        self.sep_value = sep_value
        self.within_block_sep = within_block_sep
        self.fixed_width_zero_pad = bool(fixed_width_zero_pad)
        self.min_unpadded_width = (
            None if min_unpadded_width is None else int(min_unpadded_width)
        )
        self.allow_empty_seq = (
            bool(self.fixed_width_zero_pad) if allow_empty_seq is None else bool(allow_empty_seq)
        )
        self.skip_blank_slots = bool(skip_blank_slots)
        self.stop_on_pad_block = bool(stop_on_pad_block)
        self.strict_fixed_width = bool(strict_fixed_width)

        if self.fixed_width_zero_pad:
            if "0" not in self.map_char_idx:
                raise ValueError(
                    "fixed_width_zero_pad=True requires numeric token '0' in map_char_idx."
                )
            zero_id = self.map_char_idx["0"]
            if zero_id in _SPECIAL_TOKEN_IDS:
                raise ValueError(
                    f"Numeric token '0' (id={zero_id}) must be distinct from special IDs."
                )

        # Codes have length self.block_size and we add BOS and EOS tokens.
        self._max_seq_len = self.max_num_codes * self.block_size + 2

        self.initialize()

    def __repr__(self) -> str:
        return (
            f"BlockyFormatter(\n"
            f"  target_cols={self.target_cols},\n"
            f"  max_num_codes={self.max_num_codes},\n"
            f"  block_size={self.block_size},\n"
            f"  sep_value='{self.sep_value}',\n"
            f"  within_block_sep={self.within_block_sep},\n"
            f"  fixed_width_zero_pad={self.fixed_width_zero_pad},\n"
            f"  max_seq_len={self._max_seq_len},\n"
            f"  num_classes={self.num_classes}\n"
            f")"
        )

    @property
    def slot_capacity(self) -> int:
        """Maximum number of code slots supported by this formatter (distinct from code width)."""
        return self.max_num_codes

    @property
    def component_width(self) -> int:
        """Number of tokens per code block (e.g. 9 for canonical PST2 v2, 8 for legacy PST2 v1)."""
        return self.block_size

    @property
    def max_seq_len(self) -> int:  # pylint: disable=C0116
        return self._max_seq_len

    @property
    def num_classes(self) -> list[int]:  # pylint: disable=C0116
        return [max(self.map_idx_char) + 1] * self._max_seq_len

    @property
    def token_order(self) -> tuple[str, ...]:
        """Ordered vocabulary tokens matching IDs ``SEP_IDX + 1 .. vocab_size - 1``."""
        return tuple(tok for _, tok in sorted(self.map_idx_char.items(), key=lambda kv: int(kv[0])))

    @property
    def special_ids(self) -> dict[str, int]:
        return {
            "unk": UNK_IDX,
            "pad": PAD_IDX,
            "bos": BOS_IDX,
            "eos": EOS_IDX,
            "sep": SEP_IDX,
        }

    def validate_runtime_max_num_codes(self, max_num_codes: int | None = None) -> int:
        """Validate an optional runtime slot cap against ``[1, self.slot_capacity]``."""
        if max_num_codes is None:
            return self.max_num_codes
        cap = int(max_num_codes)
        if cap < 1 or cap > self.max_num_codes:
            raise ValueError(
                f"Requested max_num_codes={cap} is out of bounds for formatter "
                f"slot_capacity={self.max_num_codes} (expected 1..{self.max_num_codes})."
            )
        return cap

    def initialize(self) -> None:  # pylint: disable=C0116
        self.format_seq = partial(
            format_code_seq_blocky,
            max_num_codes=self.max_num_codes,
            block_size=self.block_size,
            mapping=self.map_char_idx,
            sep_value=self.sep_value,
            within_block_sep=self.within_block_sep,
            fixed_width_zero_pad=self.fixed_width_zero_pad,
            min_unpadded_width=self.min_unpadded_width,
            allow_empty_seq=self.allow_empty_seq,
        )
        self.clean_seq = partial(
            clean_code_seq_blocky,
            num_blocks=self.max_num_codes,
            block_size=self.block_size,
            rev_mapping=self.map_idx_char,
            sep_value=self.sep_value,
            within_block_sep=self.within_block_sep,
            stop_on_pad_block=self.stop_on_pad_block,
            strict_fixed_width=self.strict_fixed_width,
        )

    def sanitize(
        self,
        raw_input: Any,
        *,
        max_num_codes: int | None = None,
    ) -> str | None:  # pylint: disable=C0116
        if raw_input is None or isinstance(raw_input, str):
            return raw_input

        cap = self.validate_runtime_max_num_codes(max_num_codes)

        # Allow direct sequence of code strings (e.g. from target_prep / decoder).
        if isinstance(raw_input, (list, tuple)):
            codes = [str(c).strip() for c in raw_input if not _is_missing_cell(c)]
            if len(codes) > cap:
                raise ValueError(
                    f"Input sequence has {len(codes)} codes, exceeding max_num_codes={cap}."
                )
            return self.sep_value.join(codes)

        sanitized: list[str] = []
        cols_to_read = self.target_cols if self.skip_blank_slots else self.target_cols[:cap]

        for target_col in cols_to_read:
            if isinstance(raw_input, Mapping):
                code = raw_input.get(target_col)
            else:
                code = raw_input[target_col]

            if pd is not None and isinstance(code, pd.Series):
                code = code.item()

            if self.skip_blank_slots:
                if _is_missing_cell(code):
                    continue
                if isinstance(code, float):
                    code = int(code)
                sanitized.append(str(code).strip())
            else:
                if code is None:
                    # Legacy behavior: stop at first None.
                    break
                if isinstance(code, float):
                    if math.isnan(code):
                        break
                    code = int(code)
                sanitized.append(str(code))

        if len(sanitized) > cap:
            raise ValueError(
                f"Sanitized row has {len(sanitized)} codes, exceeding max_num_codes={cap}."
            )

        return self.sep_value.join(sanitized)

    def transform_label(
        self,
        raw_input: Any,
        *,
        max_num_codes: int | None = None,
    ) -> np.ndarray | None:
        """Encode a string, code list, dict, or DataFrame/Series row to blocky token IDs."""
        cap = self.validate_runtime_max_num_codes(max_num_codes)
        seq = self.sanitize(raw_input, max_num_codes=cap)

        if seq is None:
            return None

        return self.format_seq(seq, active_max_num_codes=cap)

    def clean_pred(
        self,
        raw_pred: np.ndarray | Sequence[int],
        *,
        max_num_codes: int | None = None,
    ) -> str:
        """Decode a predicted token sequence bounded by optional runtime ``max_num_codes``."""
        cap = self.validate_runtime_max_num_codes(max_num_codes)
        return self.clean_seq(raw_pred, max_num_codes=cap)

    def parse_pred_codes(
        self,
        raw_pred: np.ndarray | Sequence[int],
        *,
        max_num_codes: int | None = None,
    ) -> list[str]:
        """Decode a predicted token sequence into a list of code strings bounded by ``max_num_codes``."""
        cleaned = self.clean_pred(raw_pred, max_num_codes=max_num_codes)
        if not cleaned:
            return []
        if self.sep_value:
            return [code for code in cleaned.split(self.sep_value) if code]
        return [cleaned]

    @classmethod
    def from_manifest(cls, manifest: Any) -> "BlockyFormatter":
        """Reconstruct a ``BlockyFormatter`` directly from an ``ArtifactManifest``."""
        expected_special = {
            "unk": UNK_IDX,
            "pad": PAD_IDX,
            "bos": BOS_IDX,
            "eos": EOS_IDX,
            "sep": SEP_IDX,
        }
        manifest_special = getattr(manifest, "special_ids", None)
        if manifest_special is not None:
            norm_special = {str(k).lower(): int(v) for k, v in manifest_special.items()}
            if norm_special != expected_special:
                raise ValueError(
                    f"ArtifactManifest special_ids {norm_special} do not match "
                    f"BlockyFormatter constants {expected_special}."
                )
        is_fixed_zero = (
            getattr(manifest, "input_profile", None) == "pst2_v2"
            or (getattr(manifest, "architecture_profile", {}) or {}).get("fixed_width_padding") == "zero"
        )
        token_order = list(manifest.token_order)
        map_char_idx, map_idx_char = build_multichar_mapping(token_order)
        target_cols = list(manifest.target_cols)
        slot_capacity = int(manifest.slot_capacity)
        block_size = int(manifest.component_width)
        return cls(
            target_cols=target_cols,
            block_size=block_size,
            map_char_idx=map_char_idx,
            map_idx_char=map_idx_char,
            sep_value=manifest.sep_value,
            within_block_sep=manifest.within_block_sep,
            max_num_codes=slot_capacity,
            fixed_width_zero_pad=is_fixed_zero,
            min_unpadded_width=8 if (is_fixed_zero and block_size >= 9) else None,
            allow_empty_seq=is_fixed_zero,
            skip_blank_slots=is_fixed_zero,
            stop_on_pad_block=is_fixed_zero,
            strict_fixed_width=is_fixed_zero,
        )


def construct_finetune_formatter(
    block_size: int,
    target_cols: list[str],
    chars: list[int | str] | None = None,
) -> BlockyFormatter:
    if chars is None:
        chars = list(range(0, 10)) + ["-"]

    map_char_idx, map_idx_char = build_mapping(chars)

    return BlockyFormatter(
        target_cols=target_cols,
        block_size=block_size,
        map_char_idx=map_char_idx,
        map_idx_char=map_idx_char,
        sep_value="&",
    )


def construct_general_purpose_formatter(
    block_size: int,
    target_cols: list[str],
    chars: list[int | str] | None = None,
    use_within_block_sep: bool = False,
    *,
    max_num_codes: int | None = None,
    fixed_width_zero_pad: bool = False,
    min_unpadded_width: int | None = None,
    canonical_pst2_v2: bool = False,
) -> BlockyFormatter:
    _sep_token = "&"
    _within_block_sep_token = ","

    if canonical_pst2_v2:
        use_within_block_sep = True
        fixed_width_zero_pad = True
        if min_unpadded_width is None and int(block_size) >= 9:
            min_unpadded_width = 8

    within_block_sep = _within_block_sep_token if use_within_block_sep else None

    if chars is None:
        chars = default_general_purpose_chars(
            sep_value=_sep_token,
            within_block_sep=_within_block_sep_token,
        )

    map_char_idx, map_idx_char = build_multichar_mapping(chars)

    return BlockyFormatter(
        target_cols=target_cols,
        block_size=block_size,
        map_char_idx=map_char_idx,
        map_idx_char=map_idx_char,
        sep_value=_sep_token,
        within_block_sep=within_block_sep,
        max_num_codes=max_num_codes,
        fixed_width_zero_pad=fixed_width_zero_pad,
        min_unpadded_width=min_unpadded_width,
        allow_empty_seq=fixed_width_zero_pad,
        skip_blank_slots=canonical_pst2_v2 or fixed_width_zero_pad,
        stop_on_pad_block=canonical_pst2_v2 or fixed_width_zero_pad,
        strict_fixed_width=canonical_pst2_v2 or fixed_width_zero_pad,
    )


def construct_pst2_v2_formatter(
    *,
    slot_capacity: int = HARD_MAX_PREDICTED_CODES,
    block_size: int = 9,
    target_cols: Sequence[str] | None = None,
    chars: list[int | str] | None = None,
) -> BlockyFormatter:
    """Construct the canonical fixed-width PST2 v2 formatter (5 slots x 9 numeric tokens).

    Separates ``slot_capacity`` (hard-enforced exact 5) from ``block_size`` (exact 9).
    Right-zero-pads 8-component codes with numeric token ``"0"`` (never ``EOS_IDX``),
    treats multi-digit components like ``"35"`` as single tokens, allows empty
    no-valid-target rows cleanly without ``"?"``, and enforces strict fixed-width
    block parsing with permanent PAD-block termination.
    """
    if isinstance(slot_capacity, bool) or int(slot_capacity) != HARD_MAX_PREDICTED_CODES:
        raise ValueError(
            f"PST2 v2 formatter requires exact slot_capacity={HARD_MAX_PREDICTED_CODES}, "
            f"got {slot_capacity!r}."
        )
    if isinstance(block_size, bool) or int(block_size) != 9:
        raise ValueError(
            f"PST2 v2 formatter requires exact block_size=9, got {block_size!r}."
        )
    cols = (
        list(target_cols)
        if target_cols is not None
        else [f"pst2_{i}" for i in range(1, HARD_MAX_PREDICTED_CODES + 1)]
    )
    if len(cols) != HARD_MAX_PREDICTED_CODES:
        raise ValueError(
            f"PST2 v2 formatter requires exactly {HARD_MAX_PREDICTED_CODES} target_cols, "
            f"got {len(cols)}."
        )
    return construct_general_purpose_formatter(
        block_size=9,
        target_cols=cols,
        chars=chars,
        use_within_block_sep=True,
        max_num_codes=HARD_MAX_PREDICTED_CODES,
        fixed_width_zero_pad=True,
        min_unpadded_width=8,
        canonical_pst2_v2=True,
    )


__all__ = [
    "BlockyFormatter",
    "build_mapping",
    "build_multichar_mapping",
    "clean_code",
    "clean_code_seq_blocky",
    "construct_finetune_formatter",
    "construct_general_purpose_formatter",
    "construct_pst2_v2_formatter",
    "default_general_purpose_chars",
    "format_code",
    "format_code_seq_blocky",
]
