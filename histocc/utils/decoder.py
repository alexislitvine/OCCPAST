"""Shared constrained set decoder, prefix compiler, and diagnostic search utilities.

Implements Packages B1, F1, F2, and F4:
- ``CompiledPrefixTable``: compiles legal canonical code blocks ONCE into a
  validated prefix trie / transition table, failing explicitly on empty tables,
  invalid keys, missing prefixes, or impossible transitions.
- ``ConstrainedSetDecoder``: pure-Python/NumPy-testable and PyTorch-accelerated
  constrained set decoder with:
  - strict ``max_num_codes`` validation in ``[1, slot_capacity]`` and ``hit_slot_cap``,
  - whole-code boundary STOP only (permanent once chosen; partial blocks forbidden),
  - duplicate-code prevention via exact subtree leaf counting while STILL
    allowing distinct legal codes that share a prefix,
  - active-decision log-space scoring (including stop decision, excluding forced
    padding): ``log_prob_sum``, ``mean_log_prob``, ``stop_log_prob``,
    ``min_margin``, ``discarded_prob_mass``, ``step_count``,
  - vectorized device-cached prefix masks, cached causal masks, early-stopping
    of finished rows, and a single encoder pass per batch (reusing pooled
    encoder memory for flat-head agreement),
- Fixed ``full_search_decoder_*`` (F1): deduplicates permutation paths, uses
  zero-initialized score tensors (never uninitialized ``torch.empty``), verifies
  complete path coverage, and is kept strictly diagnostic opt-in.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

try:
    import torch
    from torch import Tensor, nn
except ImportError:  # pragma: no cover - pure-Python environment without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]

try:
    from .masking import generate_square_subsequent_mask
except ImportError:  # pragma: no cover - standalone / pure-Python import
    generate_square_subsequent_mask = None  # type: ignore[assignment]

try:
    from .trie import TrieNode, build_trie
except ImportError:  # pragma: no cover - standalone import fallback
    class TrieNode:  # type: ignore[no-redef]
        def __init__(self):
            self.children = defaultdict(TrieNode)
            self.codes = []

        def count_end_nodes(self) -> int:
            if not self.children:
                return 1
            return sum(child.count_end_nodes() for child in self.children.values())

        def count_nodes(self) -> int:
            return 1 + sum(child.count_nodes() for child in self.children.values())

    def build_trie(codes_list):  # type: ignore[no-redef]
        root = TrieNode()
        for code in codes_list:
            node = root
            for number in code:
                node = node.children[number]
            node.codes.append(code)
        return root

try:
    from ..formatter.constants import BOS_IDX, EOS_IDX, PAD_IDX, SEP_IDX, UNK_IDX
except ImportError:  # pragma: no cover - standalone import fallback
    UNK_IDX = 0
    PAD_IDX = 1
    BOS_IDX = 2
    EOS_IDX = 3
    SEP_IDX = 4

try:
    from ..input_profiles import HARD_MAX_PREDICTED_CODES
except ImportError:  # pragma: no cover - standalone import fallback
    HARD_MAX_PREDICTED_CODES = 5

if TYPE_CHECKING:  # pragma: no cover
    from ..model_assets import (
        CANINEOccupationClassifier,
        Seq2SeqMixerOccCANINE,
        Seq2SeqOccCANINE,
    )


DECODER_VERSION = "pst2_constrained_set_decoder_v1"

# Guard dense [num_nonleaf_states, vocab_size] bool mask allocation (~20 MB max).
_MAX_DENSE_MASK_ELEMENTS = 20_000_000
_CAUSAL_MASK_CACHE: dict[tuple[int, str], Any] = {}
_MAX_CAUSAL_MASK_CACHE_ENTRIES = 256


def _require_torch(feature: str) -> None:
    if torch is None:
        raise ImportError(f"PyTorch is required for {feature}, but 'torch' is not installed.")


def unwrap_model(model: Any) -> Any:
    return model.module if hasattr(model, "module") else model


def _require_encode(model: Any) -> None:
    if not hasattr(model, "encode"):
        raise AttributeError(
            "Expected model to implement encode(); unwrap DDP with model.module "
            "or pass a Seq2Seq model with encode()."
        )


def _build_optional_memory_key_padding_mask(
    core: Any,
    input_attention_mask: Any,
    memory: Any,
) -> Any:
    """Build cross-attention ``memory_key_padding_mask`` ONLY when enabled on ``core``."""
    if (
        getattr(core, "use_encoder_padding_mask", False)
        and input_attention_mask is not None
        and hasattr(core, "build_memory_key_padding_mask")
    ):
        return core.build_memory_key_padding_mask(input_attention_mask, memory)
    return None


def _validate_linear_topk(linear_topk: int) -> int:
    if (
        isinstance(linear_topk, bool)
        or not isinstance(linear_topk, int)
        or linear_topk < 1
        or linear_topk > HARD_MAX_PREDICTED_CODES
    ):
        raise ValueError(
            f"linear_topk must be an integer within [1, {HARD_MAX_PREDICTED_CODES}], "
            f"got {linear_topk!r}."
        )
    return linear_topk


def validate_max_num_codes(max_num_codes: int | None, slot_capacity: int) -> int:
    """Validate requested ``max_num_codes`` against artifact ``slot_capacity`` and hard max 5."""
    if (
        isinstance(slot_capacity, bool)
        or not isinstance(slot_capacity, int)
        or slot_capacity < 1
        or slot_capacity > HARD_MAX_PREDICTED_CODES
    ):
        raise ValueError(
            f"slot_capacity must be an integer within [1, {HARD_MAX_PREDICTED_CODES}], "
            f"got {slot_capacity!r}."
        )
    if max_num_codes is None:
        return slot_capacity
    if isinstance(max_num_codes, bool) or not isinstance(max_num_codes, int):
        raise ValueError(f"max_num_codes must be an integer, got {max_num_codes!r}.")
    if max_num_codes < 1 or max_num_codes > slot_capacity or max_num_codes > HARD_MAX_PREDICTED_CODES:
        raise ValueError(
            f"max_num_codes={max_num_codes} is out of valid range [1, {min(slot_capacity, HARD_MAX_PREDICTED_CODES)}]."
        )
    return max_num_codes


def get_cached_causal_mask(seq_len: int, device: Any) -> Tensor:
    """Return a cached boolean causal attention mask of shape ``[seq_len, seq_len]``."""
    _require_torch("get_cached_causal_mask")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}.")
    dev = torch.device(device)
    key = (int(seq_len), str(dev))
    cached = _CAUSAL_MASK_CACHE.get(key)
    if cached is not None:
        return cached

    if generate_square_subsequent_mask is not None:
        mask = generate_square_subsequent_mask(seq_len, dev).to(dtype=torch.bool)
    else:
        mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=dev), diagonal=1)

    if len(_CAUSAL_MASK_CACHE) >= _MAX_CAUSAL_MASK_CACHE_ENTRIES:
        _CAUSAL_MASK_CACHE.clear()
    _CAUSAL_MASK_CACHE[key] = mask
    return mask


def clear_causal_mask_cache() -> None:
    """Clear the cached causal attention masks."""
    _CAUSAL_MASK_CACHE.clear()


@dataclass(frozen=True)
class DecodedRowScore:
    """Active-decision log-space score for one decoded row (excludes forced padding)."""

    log_prob_sum: float
    mean_log_prob: float
    constrained_log_prob_sum: float
    constrained_mean_log_prob: float
    stop_log_prob: float | None
    constrained_stop_log_prob: float | None
    min_margin: float
    min_constrained_margin: float | None
    discarded_prob_mass: float
    max_discarded_prob_mass: float
    total_discarded_prob_mass: float
    step_count: int
    predicted_count: int
    hit_slot_cap: bool
    stopped_cleanly: bool
    decoder_version: str = DECODER_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_prob_sum": self.log_prob_sum,
            "mean_log_prob": self.mean_log_prob,
            "constrained_log_prob_sum": self.constrained_log_prob_sum,
            "constrained_mean_log_prob": self.constrained_mean_log_prob,
            "stop_log_prob": self.stop_log_prob,
            "constrained_stop_log_prob": self.constrained_stop_log_prob,
            "min_margin": self.min_margin,
            "min_constrained_margin": self.min_constrained_margin,
            "discarded_prob_mass": self.discarded_prob_mass,
            "max_discarded_prob_mass": self.max_discarded_prob_mass,
            "total_discarded_prob_mass": self.total_discarded_prob_mass,
            "step_count": self.step_count,
            "predicted_count": self.predicted_count,
            "hit_slot_cap": self.hit_slot_cap,
            "stopped_cleanly": self.stopped_cleanly,
            "decoder_version": self.decoder_version,
        }


@dataclass
class DecodedBatchResult:
    """Structured batch output from ``ConstrainedSetDecoder``."""

    sequences: Any
    token_probs: Any
    blocks: list[tuple[tuple[int, ...], ...]]
    codes: list[tuple[str, ...]]
    scores: list[DecodedRowScore]
    flat_logits: Any | None = None
    flat_topk_indices: Any | None = None
    flat_topk_probs: Any | None = None
    flat_agreement: list[dict[str, Any]] | None = None
    early_stopped_step: int | None = None
    max_num_codes: int = 0
    slot_capacity: int = 0
    decoder_version: str = DECODER_VERSION


def compute_flat_head_agreement(
    predicted_codes: Sequence[str],
    flat_probs: Sequence[float] | np.ndarray,
    flat_index_to_code: Mapping[int, str],
    *,
    threshold: float = 0.5,
    topk: int = 5,
) -> dict[str, Any]:
    """Compare seq2seq predicted code set against flat-head probabilities from the same encoder pass."""
    probs = np.asarray(flat_probs, dtype=np.float64).reshape(-1)
    code_to_index = {str(code): int(idx) for idx, code in flat_index_to_code.items()}

    seq_set = {str(c) for c in predicted_codes if str(c)}
    flat_set = {
        str(flat_index_to_code[idx])
        for idx in range(len(probs))
        if idx in flat_index_to_code and float(probs[idx]) >= threshold
    }

    if not seq_set and not flat_set:
        jaccard = 1.0
    else:
        union = seq_set | flat_set
        jaccard = len(seq_set & flat_set) / len(union) if union else 0.0

    seq_supports: list[float] = []
    for code in sorted(seq_set):
        idx = code_to_index.get(code)
        if idx is not None and 0 <= idx < len(probs):
            seq_supports.append(float(probs[idx]))
        else:
            seq_supports.append(0.0)

    k = min(max(int(topk), len(seq_set), 1), len(probs)) if len(probs) > 0 else 0
    if k > 0:
        topk_idx = np.argsort(probs)[-k:]
        topk_codes = {
            str(flat_index_to_code[int(idx)])
            for idx in topk_idx
            if int(idx) in flat_index_to_code
        }
    else:
        topk_codes = set()

    in_topk_share = (
        len(seq_set & topk_codes) / len(seq_set)
        if seq_set
        else (1.0 if not flat_set else 0.0)
    )
    extra_flat_codes = sorted(flat_set - seq_set)

    return {
        "jaccard": float(jaccard),
        "exact_agreement": bool(seq_set == flat_set),
        "flat_min_support": float(min(seq_supports)) if seq_supports else None,
        "flat_mean_support": float(sum(seq_supports) / len(seq_supports)) if seq_supports else None,
        "seq2seq_in_flat_topk": float(in_topk_share),
        "flat_predicted_count": len(flat_set),
        "flat_extra_high_conf_count": len(extra_flat_codes),
        "flat_predicted_codes": sorted(flat_set),
    }


class CompiledPrefixTable:
    """Compiled legal prefix trie for fixed-width occupation code blocks.

    Compiles ONCE from canonical legal codes and supports:
    - O(1) prefix-state lookups and vectorized allowed-token masks (with per-device
      torch caching when PyTorch is available),
    - exact duplicate-code exclusion via subtree leaf counts without blocking
      other distinct codes that share a prefix,
    - explicit ``ValueError`` on empty tables, invalid keys, missing prefixes,
      or impossible transitions (never leaving logits unconstrained).
    """

    def __init__(
        self,
        *,
        block_size: int,
        vocab_size: int,
        pad_idx: int,
        bos_idx: int,
        eos_idx: int,
        valid_blocks: frozenset[tuple[int, ...]],
        block_to_code: dict[tuple[int, ...], str],
        state_prefix: tuple[tuple[int, ...], ...],
        state_depth: tuple[int, ...],
        state_transitions: tuple[dict[int, int], ...],
        state_allowed_tokens: tuple[tuple[int, ...], ...],
        state_parent: tuple[int, ...],
        state_subtree_leaf_count: tuple[int, ...],
        num_nonleaf_states: int,
        leaf_state_to_block: dict[int, tuple[int, ...]],
        block_to_leaf_state: dict[tuple[int, ...], int],
        prefix_to_state: dict[tuple[int, ...], int],
        prefix_to_next: dict[tuple[int, ...], tuple[int, ...]],
        table_digest: str,
    ):
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.valid_blocks = valid_blocks
        self.block_to_code = block_to_code
        self.code_to_block = {code: blk for blk, code in block_to_code.items()}
        self.state_prefix = state_prefix
        self.state_depth = state_depth
        self.state_transitions = state_transitions
        self.state_allowed_tokens = state_allowed_tokens
        self.state_parent = state_parent
        self.state_subtree_leaf_count = state_subtree_leaf_count
        self.num_nonleaf_states = num_nonleaf_states
        self.leaf_state_to_block = leaf_state_to_block
        self.block_to_leaf_state = block_to_leaf_state
        self.prefix_to_state = prefix_to_state
        self.prefix_to_next = prefix_to_next
        self.table_digest = table_digest

        self._base_mask_np: np.ndarray | None = None
        if self.num_nonleaf_states * self.vocab_size <= _MAX_DENSE_MASK_ELEMENTS:
            base_mask = np.zeros((self.num_nonleaf_states, self.vocab_size), dtype=np.bool_)
            for sid in range(self.num_nonleaf_states):
                allowed = self.state_allowed_tokens[sid]
                if allowed:
                    base_mask[sid, list(allowed)] = True
            self._base_mask_np = base_mask

        self._device_mask_cache: dict[str, Any] = {}

    @property
    def num_codes(self) -> int:
        return len(self.valid_blocks)

    @property
    def num_states(self) -> int:
        return len(self.state_depth)

    @classmethod
    def from_token_blocks(
        cls,
        valid_block_token_ids: Sequence[Sequence[int]] | None,
        *,
        block_size: int,
        vocab_size: int | None = None,
        pad_idx: int = PAD_IDX,
        bos_idx: int = BOS_IDX,
        eos_idx: int = EOS_IDX,
        code_strings: Sequence[str] | None = None,
        allow_eos_in_block: bool = False,
        forbid_unk_in_block: bool = True,
        unk_idx: int = UNK_IDX,
    ) -> "CompiledPrefixTable":
        """Compile legal prefix transitions from validated fixed-width token blocks."""
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError(f"block_size must be an integer >= 1, got {block_size!r}.")
        if not valid_block_token_ids:
            raise ValueError("Cannot compile prefix table from an empty legal code list.")
        if code_strings is not None and len(code_strings) != len(valid_block_token_ids):
            raise ValueError(
                f"code_strings length ({len(code_strings)}) must match "
                f"valid_block_token_ids length ({len(valid_block_token_ids)})."
            )

        forbidden_specials = {pad_idx, bos_idx}
        if not allow_eos_in_block:
            forbidden_specials.add(eos_idx)
        if forbid_unk_in_block:
            forbidden_specials.add(unk_idx)

        max_seen_tok = max(pad_idx, bos_idx, eos_idx)
        block_to_code: dict[tuple[int, ...], str] = {}
        unique_blocks: set[tuple[int, ...]] = set()

        for row_idx, raw_block in enumerate(valid_block_token_ids):
            if raw_block is None:
                raise ValueError(f"Invalid legal block at index {row_idx}: None.")
            if len(raw_block) != block_size:
                raise ValueError(
                    f"Invalid legal block at index {row_idx}: length {len(raw_block)} != block_size {block_size}."
                )
            parsed: list[int] = []
            for pos_idx, tok in enumerate(raw_block):
                if isinstance(tok, bool) or not isinstance(tok, (int, np.integer)):
                    raise ValueError(
                        f"Invalid token type in block {row_idx} position {pos_idx}: {tok!r}."
                    )
                tok_int = int(tok)
                if tok_int < 0:
                    raise ValueError(
                        f"Negative token ID {tok_int} in block {row_idx} position {pos_idx}."
                    )
                if tok_int in forbidden_specials:
                    raise ValueError(
                        f"Forbidden special token ID {tok_int} inside legal code block "
                        f"at index {row_idx}, position {pos_idx}."
                    )
                if vocab_size is not None and tok_int >= vocab_size:
                    raise ValueError(
                        f"Token ID {tok_int} at block {row_idx} position {pos_idx} "
                        f"exceeds vocab_size={vocab_size}."
                    )
                if tok_int > max_seen_tok:
                    max_seen_tok = tok_int
                parsed.append(tok_int)

            block_tuple = tuple(parsed)
            unique_blocks.add(block_tuple)
            if code_strings is not None:
                code_str = str(code_strings[row_idx]).strip()
                prev_code = block_to_code.get(block_tuple)
                if prev_code is not None and prev_code != code_str:
                    raise ValueError(
                        f"Conflicting code strings {prev_code!r} and {code_str!r} "
                        f"encode to identical token block {block_tuple}."
                    )
                block_to_code[block_tuple] = code_str

        if not unique_blocks:
            raise ValueError("Cannot compile prefix table: zero unique legal blocks.")

        effective_vocab_size = int(vocab_size) if vocab_size is not None else (max_seen_tok + 1)
        if effective_vocab_size <= max(pad_idx, bos_idx, eos_idx):
            raise ValueError(
                f"vocab_size={effective_vocab_size} is too small for special tokens "
                f"(pad={pad_idx}, bos={bos_idx}, eos={eos_idx})."
            )

        sorted_blocks = sorted(unique_blocks)

        # Build non-leaf states first (depth 0..block_size-1) so state IDs 0..num_nonleaf-1
        # map contiguously to dense mask rows, followed by leaf states (depth == block_size).
        prefixes_by_depth: list[set[tuple[int, ...]]] = [set() for _ in range(block_size + 1)]
        prefixes_by_depth[0].add(())
        for blk in sorted_blocks:
            for d in range(1, block_size + 1):
                prefixes_by_depth[d].add(blk[:d])

        state_prefix_list: list[tuple[int, ...]] = []
        state_depth_list: list[int] = []
        prefix_to_state: dict[tuple[int, ...], int] = {}

        for d in range(block_size):
            for pref in sorted(prefixes_by_depth[d]):
                sid = len(state_prefix_list)
                prefix_to_state[pref] = sid
                state_prefix_list.append(pref)
                state_depth_list.append(d)

        num_nonleaf_states = len(state_prefix_list)
        leaf_state_to_block: dict[int, tuple[int, ...]] = {}
        block_to_leaf_state: dict[tuple[int, ...], int] = {}
        for blk in sorted_blocks:
            sid = len(state_prefix_list)
            prefix_to_state[blk] = sid
            state_prefix_list.append(blk)
            state_depth_list.append(block_size)
            leaf_state_to_block[sid] = blk
            block_to_leaf_state[blk] = sid

        total_states = len(state_prefix_list)
        state_transitions_list: list[dict[int, int]] = [{} for _ in range(total_states)]
        state_parent_list: list[int] = [-1] * total_states
        state_subtree_leaf_count_list: list[int] = [0] * total_states

        for sid in range(1, total_states):
            pref = state_prefix_list[sid]
            parent_sid = prefix_to_state[pref[:-1]]
            tok = pref[-1]
            state_parent_list[sid] = parent_sid
            state_transitions_list[parent_sid][tok] = sid

        for blk in sorted_blocks:
            sid = block_to_leaf_state[blk]
            while sid != -1:
                state_subtree_leaf_count_list[sid] += 1
                sid = state_parent_list[sid]

        state_allowed_tokens_list: list[tuple[int, ...]] = [
            tuple(sorted(trans.keys())) for trans in state_transitions_list
        ]
        prefix_to_next: dict[tuple[int, ...], tuple[int, ...]] = {
            state_prefix_list[sid]: state_allowed_tokens_list[sid]
            for sid in range(num_nonleaf_states)
        }

        digest_hasher = hashlib.sha256()
        digest_hasher.update(
            f"bs={block_size};v={effective_vocab_size};p={pad_idx};b={bos_idx};e={eos_idx};".encode("utf-8")
        )
        for blk in sorted_blocks:
            digest_hasher.update((",".join(str(t) for t in blk) + "\n").encode("utf-8"))

        return cls(
            block_size=block_size,
            vocab_size=effective_vocab_size,
            pad_idx=pad_idx,
            bos_idx=bos_idx,
            eos_idx=eos_idx,
            valid_blocks=frozenset(sorted_blocks),
            block_to_code=block_to_code,
            state_prefix=tuple(state_prefix_list),
            state_depth=tuple(state_depth_list),
            state_transitions=tuple(state_transitions_list),
            state_allowed_tokens=tuple(state_allowed_tokens_list),
            state_parent=tuple(state_parent_list),
            state_subtree_leaf_count=tuple(state_subtree_leaf_count_list),
            num_nonleaf_states=num_nonleaf_states,
            leaf_state_to_block=leaf_state_to_block,
            block_to_leaf_state=block_to_leaf_state,
            prefix_to_state=prefix_to_state,
            prefix_to_next=prefix_to_next,
            table_digest=digest_hasher.hexdigest(),
        )

    @classmethod
    def from_code_strings(
        cls,
        codes: Sequence[str],
        formatter: Any,
        *,
        block_size: int | None = None,
        vocab_size: int | None = None,
        pad_idx: int = PAD_IDX,
        bos_idx: int = BOS_IDX,
        eos_idx: int = EOS_IDX,
        strict: bool = True,
        allow_eos_in_block: bool | None = None,
    ) -> "CompiledPrefixTable":
        """Compile legal prefix table from code strings using ``formatter``."""
        if not codes:
            raise ValueError("Cannot compile prefix table from an empty code list.")

        eff_block_size = int(block_size) if block_size is not None else int(formatter.block_size)
        if vocab_size is None:
            if hasattr(formatter, "num_classes") and formatter.num_classes:
                eff_vocab_size = int(max(formatter.num_classes)) + 1
            elif hasattr(formatter, "map_idx_char") and formatter.map_idx_char:
                eff_vocab_size = int(max(formatter.map_idx_char.keys())) + 2
            else:
                eff_vocab_size = None
        else:
            eff_vocab_size = int(vocab_size)

        eff_allow_eos = (not strict) if allow_eos_in_block is None else bool(allow_eos_in_block)
        sep_value = getattr(formatter, "sep_value", "")
        blocks: list[list[int]] = []
        valid_code_strings: list[str] = []

        for idx, raw_code in enumerate(codes):
            if raw_code is None:
                if strict:
                    raise ValueError(f"Invalid None code at index {idx} in prefix table.")
                continue
            code_str = str(raw_code).strip()
            if not code_str or code_str.lower() in {"nan", "none", "null"} or "TBD" in code_str.upper():
                if strict:
                    raise ValueError(f"Invalid or unassigned code {raw_code!r} at index {idx} in prefix table.")
                continue
            if sep_value and sep_value in code_str:
                if strict:
                    raise ValueError(
                        f"Multi-code string {code_str!r} is not a single legal block key."
                    )
                continue

            try:
                encoded = formatter.transform_label(code_str)
            except Exception as exc:
                if strict:
                    raise ValueError(
                        f"Failed to encode legal code {code_str!r} with formatter: {exc}"
                    ) from exc
                continue

            if encoded is None:
                if strict:
                    raise ValueError(f"Formatter returned None for legal code {code_str!r}.")
                continue

            enc_list = [int(tok) for tok in encoded]
            if len(enc_list) < 1 + eff_block_size:
                raise ValueError(
                    f"Encoded code {code_str!r} has length {len(enc_list)}, "
                    f"shorter than 1 + block_size ({1 + eff_block_size})."
                )
            block = enc_list[1:1 + eff_block_size]
            blocks.append(block)
            valid_code_strings.append(code_str)

        if not blocks:
            raise ValueError("Prefix table compilation yielded zero valid legal code blocks.")

        return cls.from_token_blocks(
            blocks,
            block_size=eff_block_size,
            vocab_size=eff_vocab_size,
            pad_idx=pad_idx,
            bos_idx=bos_idx,
            eos_idx=eos_idx,
            code_strings=valid_code_strings,
            allow_eos_in_block=eff_allow_eos,
        )

    @classmethod
    def from_lookup(
        cls,
        lookup: Any,
        formatter: Any,
        *,
        strict: bool = True,
        vocab_size: int | None = None,
    ) -> "CompiledPrefixTable":
        """Compile legal prefix table directly from a validated ``PST2Lookup``."""
        codes = [rec.machine_code for rec in lookup.records]
        return cls.from_code_strings(
            codes,
            formatter,
            block_size=int(lookup.code_width),
            vocab_size=vocab_size,
            strict=strict,
        )

    def state_for_prefix(self, prefix: Sequence[int]) -> int:
        """Resolve a token prefix tuple to its compiled state ID or raise ``ValueError``."""
        key = tuple(int(t) for t in prefix)
        sid = self.prefix_to_state.get(key)
        if sid is None:
            raise ValueError(f"Missing legal prefix {key} in compiled prefix table.")
        return sid

    def transition(self, state_id: int, token_id: int) -> int:
        """Return the next state ID for ``(state_id, token_id)`` or raise ``ValueError``."""
        if state_id < 0 or state_id >= self.num_nonleaf_states:
            raise ValueError(
                f"Invalid non-leaf state_id={state_id} (expected 0..{self.num_nonleaf_states - 1})."
            )
        next_sid = self.state_transitions[state_id].get(int(token_id))
        if next_sid is None:
            raise ValueError(
                f"Impossible transition: token {token_id} is not legal from prefix "
                f"{self.state_prefix[state_id]}."
            )
        return next_sid

    def compute_subtree_used_counts(
        self,
        completed_blocks: Sequence[Sequence[int]] | set[tuple[int, ...]],
    ) -> dict[int, int]:
        """Compute ancestor usage counts for a set of already-completed legal blocks."""
        counts: dict[int, int] = {}
        seen: set[tuple[int, ...]] = set()
        for blk in completed_blocks:
            key = tuple(int(t) for t in blk)
            if key in seen:
                continue
            leaf_sid = self.block_to_leaf_state.get(key)
            if leaf_sid is None:
                raise ValueError(f"Completed block {key} is not a legal block in prefix table.")
            seen.add(key)
            sid = leaf_sid
            while sid != -1:
                counts[sid] = counts.get(sid, 0) + 1
                sid = self.state_parent[sid]
        return counts

    def allowed_next_tokens_for_state(
        self,
        state_id: int,
        *,
        subtree_used: Mapping[int, int] | None = None,
        allow_stop: bool = False,
        disallow_zero: bool = False,
        zero_idx: int | None = None,
    ) -> tuple[int, ...]:
        """Return sorted legal next tokens from ``state_id`` excluding exhausted subtrees."""
        if state_id < 0 or state_id >= self.num_nonleaf_states:
            raise ValueError(f"Missing or non-transitionable prefix state_id={state_id}.")
        depth = self.state_depth[state_id]
        if allow_stop and depth != 0:
            raise ValueError(
                f"STOP (pad_idx={self.pad_idx}) is only allowed at a whole-code boundary "
                f"(depth=0), got depth={depth}."
            )

        allowed: list[int] = []
        transitions = self.state_transitions[state_id]
        used_map = subtree_used or {}
        leaf_counts = self.state_subtree_leaf_count

        for tok in self.state_allowed_tokens[state_id]:
            if disallow_zero and zero_idx is not None and tok == zero_idx:
                continue
            child_sid = transitions[tok]
            if used_map.get(child_sid, 0) < leaf_counts[child_sid]:
                allowed.append(tok)

        if allow_stop:
            allowed.append(self.pad_idx)
            allowed.sort()

        if not allowed:
            raise ValueError(
                f"Impossible transition: zero legal next tokens at prefix "
                f"{self.state_prefix[state_id]} (allow_stop={allow_stop})."
            )
        return tuple(allowed)

    def allowed_next_tokens(
        self,
        prefix: Sequence[int],
        *,
        completed_blocks: Sequence[Sequence[int]] | set[tuple[int, ...]] = (),
        allow_stop: bool = False,
        disallow_zero: bool = False,
        zero_idx: int | None = None,
    ) -> tuple[int, ...]:
        """Return sorted legal next tokens for ``prefix`` excluding already-completed blocks."""
        sid = self.state_for_prefix(prefix)
        if sid >= self.num_nonleaf_states:
            raise ValueError(f"Prefix {tuple(prefix)} is already a complete leaf block.")
        subtree_used = self.compute_subtree_used_counts(completed_blocks) if completed_blocks else None
        return self.allowed_next_tokens_for_state(
            sid,
            subtree_used=subtree_used,
            allow_stop=allow_stop,
            disallow_zero=disallow_zero,
            zero_idx=zero_idx,
        )

    def is_valid_block(self, block: Sequence[int]) -> bool:
        return tuple(int(t) for t in block) in self.valid_blocks

    def validate_decoded_blocks(
        self,
        blocks: Sequence[Sequence[int]],
        *,
        max_num_codes: int | None = None,
    ) -> tuple[str, ...]:
        """Re-validate decoded blocks for legality, distinctness, and hard 5-code slot cap."""
        if len(blocks) > HARD_MAX_PREDICTED_CODES:
            raise ValueError(
                f"Decoded {len(blocks)} blocks, exceeding hard maximum {HARD_MAX_PREDICTED_CODES}."
            )
        if max_num_codes is not None:
            if (
                isinstance(max_num_codes, bool)
                or not isinstance(max_num_codes, int)
                or max_num_codes < 1
                or max_num_codes > HARD_MAX_PREDICTED_CODES
            ):
                raise ValueError(
                    f"max_num_codes must be within [1, {HARD_MAX_PREDICTED_CODES}], got {max_num_codes!r}."
                )
            if len(blocks) > max_num_codes:
                raise ValueError(
                    f"Decoded {len(blocks)} blocks, exceeding max_num_codes={max_num_codes}."
                )
        seen: set[tuple[int, ...]] = set()
        codes: list[str] = []
        for idx, raw_blk in enumerate(blocks):
            blk = tuple(int(t) for t in raw_blk)
            if blk not in self.valid_blocks:
                raise ValueError(f"Decoded block {idx} ({blk}) is not in legal prefix table.")
            if blk in seen:
                raise ValueError(f"Duplicate decoded block {blk} at slot {idx}.")
            seen.add(blk)
            if blk in self.block_to_code:
                codes.append(self.block_to_code[blk])
        return tuple(codes)

    def get_base_mask_tensor(self, device: Any) -> Any | None:
        """Return cached device bool mask ``[num_nonleaf_states, vocab_size]`` if dense."""
        _require_torch("CompiledPrefixTable.get_base_mask_tensor")
        if self._base_mask_np is None:
            return None
        dev = torch.device(device)
        dev_key = str(dev)
        cached = self._device_mask_cache.get(dev_key)
        if cached is not None:
            return cached
        tensor = torch.from_numpy(self._base_mask_np).to(device=dev, dtype=torch.bool)
        self._device_mask_cache[dev_key] = tensor
        return tensor


def _row_step_score_np(
    row_logits: np.ndarray,
    allowed_tokens: tuple[int, ...],
) -> tuple[int, float, float, float, float, float | None, float]:
    """Numerically stable log-space scoring for one active decoding step (NumPy)."""
    logits_f64 = np.asarray(row_logits, dtype=np.float64)
    if logits_f64.ndim != 1:
        raise ValueError(f"Expected 1D logits vector, got shape {logits_f64.shape}.")
    if not np.all(np.isfinite(logits_f64)):
        raise ValueError("Non-finite logits encountered during constrained decoding.")

    max_l = float(np.max(logits_f64))
    shifted = logits_f64 - max_l
    exp_shifted = np.exp(shifted)
    log_z = max_l + math.log(float(np.sum(exp_shifted)))
    raw_log_probs = logits_f64 - log_z

    allowed_arr = np.asarray(allowed_tokens, dtype=np.int64)
    allowed_raw_lp = raw_log_probs[allowed_arr]

    # Discarded probability mass BEFORE constraints.
    allowed_raw_mass = float(np.clip(np.sum(np.exp(allowed_raw_lp)), 0.0, 1.0))
    step_discarded_mass = max(0.0, 1.0 - allowed_raw_mass)

    # Constrained log-softmax over allowed tokens.
    max_al = float(np.max(allowed_raw_lp))
    log_z_allowed = max_al + math.log(float(np.sum(np.exp(allowed_raw_lp - max_al))))
    constrained_lp = allowed_raw_lp - log_z_allowed

    # Deterministic argmax (allowed_tokens is sorted, so ties resolve to smallest token ID).
    best_local = int(np.argmax(allowed_raw_lp))
    chosen_tok = int(allowed_arr[best_local])
    chosen_raw_lp = float(allowed_raw_lp[best_local])
    chosen_constrained_lp = float(constrained_lp[best_local])
    chosen_constrained_prob = math.exp(chosen_constrained_lp)

    # Raw margin: chosen token vs best other token in full vocabulary.
    if logits_f64.shape[0] >= 2:
        saved = raw_log_probs[chosen_tok]
        raw_log_probs_copy = raw_log_probs.copy()
        raw_log_probs_copy[chosen_tok] = -np.inf
        best_other_raw_lp = float(np.max(raw_log_probs_copy))
        raw_margin = float(saved - best_other_raw_lp)
    else:
        raw_margin = 0.0

    # Constrained margin: top1 vs top2 among allowed tokens (None if only 1 legal token).
    if len(allowed_arr) >= 2:
        sorted_al = np.sort(allowed_raw_lp)
        constrained_margin: float | None = float(sorted_al[-1] - sorted_al[-2])
    else:
        constrained_margin = None

    return (
        chosen_tok,
        chosen_raw_lp,
        chosen_constrained_lp,
        chosen_constrained_prob,
        raw_margin,
        constrained_margin,
        step_discarded_mass,
    )


class ConstrainedSetDecoder:
    """Shared constrained set decoder usable in pure Python/NumPy and PyTorch."""

    def __init__(
        self,
        prefix_table: CompiledPrefixTable,
        *,
        slot_capacity: int,
        allow_empty_set: bool = False,
        disallow_zero_at_block_start: bool = False,
        zero_idx: int | None = None,
    ):
        if not isinstance(prefix_table, CompiledPrefixTable):
            raise TypeError("prefix_table must be a CompiledPrefixTable instance.")
        validate_max_num_codes(None, slot_capacity)
        self.prefix_table = prefix_table
        self.slot_capacity = int(slot_capacity)
        self.allow_empty_set = bool(allow_empty_set)
        self.disallow_zero_at_block_start = bool(disallow_zero_at_block_start)
        self.zero_idx = zero_idx

    def _finalize_scores(
        self,
        *,
        batch_size: int,
        effective_max_num_codes: int,
        stopped: list[bool],
        completed_blocks: list[list[tuple[int, ...]]],
        log_prob_sum: list[float],
        constrained_log_prob_sum: list[float],
        stop_log_prob: list[float | None],
        constrained_stop_log_prob: list[float | None],
        min_margin: list[float],
        min_constrained_margin: list[float],
        total_discarded_mass: list[float],
        max_discarded_mass: list[float],
        step_count: list[int],
    ) -> tuple[list[tuple[tuple[int, ...], ...]], list[tuple[str, ...]], list[DecodedRowScore]]:
        blocks_out: list[tuple[tuple[int, ...], ...]] = []
        codes_out: list[tuple[str, ...]] = []
        scores_out: list[DecodedRowScore] = []

        for r in range(batch_size):
            row_blocks = tuple(completed_blocks[r])
            row_codes = self.prefix_table.validate_decoded_blocks(
                row_blocks,
                max_num_codes=effective_max_num_codes,
            )
            assert len(row_blocks) <= HARD_MAX_PREDICTED_CODES, (
                f"Decoder emitted {len(row_blocks)} blocks (> {HARD_MAX_PREDICTED_CODES})."
            )
            assert len(row_codes) <= HARD_MAX_PREDICTED_CODES, (
                f"Decoder emitted {len(row_codes)} codes (> {HARD_MAX_PREDICTED_CODES})."
            )
            blocks_out.append(row_blocks)
            codes_out.append(row_codes)

            sc = step_count[r]
            mean_lp = log_prob_sum[r] / sc if sc > 0 else 0.0
            mean_clp = constrained_log_prob_sum[r] / sc if sc > 0 else 0.0
            mean_disc = total_discarded_mass[r] / sc if sc > 0 else 0.0
            row_min_margin = min_margin[r] if math.isfinite(min_margin[r]) else 0.0
            row_min_cmargin = (
                min_constrained_margin[r] if math.isfinite(min_constrained_margin[r]) else None
            )
            hit_cap = (not stopped[r]) and (len(row_blocks) == effective_max_num_codes)

            scores_out.append(
                DecodedRowScore(
                    log_prob_sum=float(log_prob_sum[r]),
                    mean_log_prob=float(mean_lp),
                    constrained_log_prob_sum=float(constrained_log_prob_sum[r]),
                    constrained_mean_log_prob=float(mean_clp),
                    stop_log_prob=stop_log_prob[r],
                    constrained_stop_log_prob=constrained_stop_log_prob[r],
                    min_margin=float(row_min_margin),
                    min_constrained_margin=row_min_cmargin,
                    discarded_prob_mass=float(mean_disc),
                    max_discarded_prob_mass=float(max_discarded_mass[r]),
                    total_discarded_prob_mass=float(total_discarded_mass[r]),
                    step_count=sc,
                    predicted_count=len(row_blocks),
                    hit_slot_cap=hit_cap,
                    stopped_cleanly=stopped[r],
                )
            )
        return blocks_out, codes_out, scores_out

    def decode_stepwise(
        self,
        step_logits_fn: Callable[[np.ndarray, list[int]], np.ndarray],
        batch_size: int,
        *,
        max_num_codes: int | None = None,
        max_len: int | None = None,
        flat_logits: np.ndarray | None = None,
        flat_index_to_code: Mapping[int, str] | None = None,
        flat_threshold: float = 0.5,
        flat_topk: int = 5,
    ) -> DecodedBatchResult:
        """Pure-Python/NumPy constrained decoding loop (works with or without torch).

        ``step_logits_fn(active_prefix_seq, active_row_indices)`` receives:
        - ``active_prefix_seq``: ``np.ndarray`` of shape ``[len(active_row_indices), cur_len]``
        - ``active_row_indices``: list of original batch indices still active (not stopped)
        and returns ``np.ndarray`` of shape ``[len(active_row_indices), vocab_size]``.
        """
        if batch_size < 0:
            raise ValueError(f"batch_size must be >= 0, got {batch_size}.")
        eff_max_codes = validate_max_num_codes(max_num_codes, self.slot_capacity)
        table = self.prefix_table
        block_size = table.block_size
        code_region_len = eff_max_codes * block_size
        full_seq_len = int(max_len) if max_len is not None else (self.slot_capacity * block_size + 2)
        if full_seq_len < 1 + code_region_len:
            raise ValueError(
                f"max_len={full_seq_len} is smaller than required 1 + max_num_codes*block_size "
                f"({1 + code_region_len})."
            )

        seq = np.full((batch_size, full_seq_len), table.pad_idx, dtype=np.int64)
        token_probs = np.ones((batch_size, full_seq_len), dtype=np.float32)
        if batch_size > 0:
            seq[:, 0] = table.bos_idx
            if full_seq_len > 1 + code_region_len:
                seq[:, -1] = table.eos_idx

        stopped = [False] * batch_size
        current_state = [0] * batch_size
        completed_blocks: list[list[tuple[int, ...]]] = [[] for _ in range(batch_size)]
        subtree_used: list[dict[int, int]] = [{} for _ in range(batch_size)]

        log_prob_sum = [0.0] * batch_size
        constrained_log_prob_sum = [0.0] * batch_size
        stop_log_prob: list[float | None] = [None] * batch_size
        constrained_stop_log_prob: list[float | None] = [None] * batch_size
        min_margin = [math.inf] * batch_size
        min_constrained_margin = [math.inf] * batch_size
        total_discarded_mass = [0.0] * batch_size
        max_discarded_mass = [0.0] * batch_size
        step_count = [0] * batch_size

        early_stopped_step: int | None = None

        for pos in range(code_region_len):
            active_rows = [r for r in range(batch_size) if not stopped[r]]
            if not active_rows:
                early_stopped_step = pos
                break

            block_idx = pos // block_size
            pos_in_block = pos % block_size
            allow_stop = (pos_in_block == 0) and (block_idx > 0 or self.allow_empty_set)
            disallow_zero = (pos_in_block == 0) and self.disallow_zero_at_block_start

            active_seq = seq[active_rows, : 1 + pos]
            active_logits = np.asarray(step_logits_fn(active_seq, active_rows), dtype=np.float64)
            if active_logits.shape != (len(active_rows), table.vocab_size):
                raise ValueError(
                    f"step_logits_fn returned shape {active_logits.shape}, "
                    f"expected {(len(active_rows), table.vocab_size)}."
                )

            for local_idx, r in enumerate(active_rows):
                sid = current_state[r]
                allowed = table.allowed_next_tokens_for_state(
                    sid,
                    subtree_used=subtree_used[r],
                    allow_stop=allow_stop,
                    disallow_zero=disallow_zero,
                    zero_idx=self.zero_idx,
                )
                (
                    chosen_tok,
                    chosen_raw_lp,
                    chosen_clp,
                    chosen_cprob,
                    raw_margin,
                    c_margin,
                    step_disc,
                ) = _row_step_score_np(active_logits[local_idx], allowed)

                step_count[r] += 1
                log_prob_sum[r] += chosen_raw_lp
                constrained_log_prob_sum[r] += chosen_clp
                total_discarded_mass[r] += step_disc
                if step_disc > max_discarded_mass[r]:
                    max_discarded_mass[r] = step_disc
                if raw_margin < min_margin[r]:
                    min_margin[r] = raw_margin
                if c_margin is not None and c_margin < min_constrained_margin[r]:
                    min_constrained_margin[r] = c_margin

                seq[r, 1 + pos] = chosen_tok
                token_probs[r, 1 + pos] = np.float32(chosen_cprob)

                if chosen_tok == table.pad_idx:
                    if not allow_stop:  # pragma: no cover - defensive invariant
                        raise ValueError("PAD/STOP selected outside a whole-code boundary.")
                    stopped[r] = True
                    stop_log_prob[r] = chosen_raw_lp
                    constrained_stop_log_prob[r] = chosen_clp
                else:
                    next_sid = table.transition(sid, chosen_tok)
                    if pos_in_block == block_size - 1:
                        blk = table.leaf_state_to_block[next_sid]
                        completed_blocks[r].append(blk)
                        anc = next_sid
                        used_r = subtree_used[r]
                        while anc != -1:
                            used_r[anc] = used_r.get(anc, 0) + 1
                            anc = table.state_parent[anc]
                        current_state[r] = 0
                    else:
                        current_state[r] = next_sid

        blocks_out, codes_out, scores_out = self._finalize_scores(
            batch_size=batch_size,
            effective_max_num_codes=eff_max_codes,
            stopped=stopped,
            completed_blocks=completed_blocks,
            log_prob_sum=log_prob_sum,
            constrained_log_prob_sum=constrained_log_prob_sum,
            stop_log_prob=stop_log_prob,
            constrained_stop_log_prob=constrained_stop_log_prob,
            min_margin=min_margin,
            min_constrained_margin=min_constrained_margin,
            total_discarded_mass=total_discarded_mass,
            max_discarded_mass=max_discarded_mass,
            step_count=step_count,
        )

        flat_agreement: list[dict[str, Any]] | None = None
        flat_topk_indices = None
        flat_topk_probs = None
        if flat_logits is not None and batch_size > 0:
            fl = np.asarray(flat_logits, dtype=np.float64)
            flat_probs = 1.0 / (1.0 + np.exp(-np.clip(fl, -80.0, 80.0)))
            k = min(int(flat_topk), flat_probs.shape[1]) if flat_probs.ndim == 2 and flat_probs.shape[1] > 0 else 0
            if k > 0:
                order = np.argsort(flat_probs, axis=1)[:, -k:][:, ::-1]
                flat_topk_indices = order.astype(np.int64)
                flat_topk_probs = np.take_along_axis(flat_probs, order, axis=1).astype(np.float32)
            if flat_index_to_code is not None:
                flat_agreement = [
                    compute_flat_head_agreement(
                        codes_out[r],
                        flat_probs[r],
                        flat_index_to_code,
                        threshold=flat_threshold,
                        topk=flat_topk,
                    )
                    for r in range(batch_size)
                ]

        return DecodedBatchResult(
            sequences=seq,
            token_probs=token_probs,
            blocks=blocks_out,
            codes=codes_out,
            scores=scores_out,
            flat_logits=flat_logits,
            flat_topk_indices=flat_topk_indices,
            flat_topk_probs=flat_topk_probs,
            flat_agreement=flat_agreement,
            early_stopped_step=early_stopped_step,
            max_num_codes=eff_max_codes,
            slot_capacity=self.slot_capacity,
        )

    def decode_torch(
        self,
        model: Any,
        descr: Tensor,
        input_attention_mask: Tensor,
        device: Any,
        *,
        max_num_codes: int | None = None,
        max_len: int | None = None,
        linear_topk: int = 5,
        flat_index_to_code: Mapping[int, str] | None = None,
        flat_threshold: float = 0.5,
    ) -> DecodedBatchResult:
        """PyTorch-accelerated constrained decoding with single encoder pass & cached masks."""
        _require_torch("ConstrainedSetDecoder.decode_torch")
        _validate_linear_topk(linear_topk)
        core = unwrap_model(model)
        _require_encode(core)

        dev = torch.device(device)
        batch_size = int(descr.size(0))
        eff_max_codes = validate_max_num_codes(max_num_codes, self.slot_capacity)
        table = self.prefix_table
        block_size = table.block_size
        code_region_len = eff_max_codes * block_size
        full_seq_len = int(max_len) if max_len is not None else (self.slot_capacity * block_size + 2)
        if full_seq_len < 1 + code_region_len:
            raise ValueError(
                f"max_len={full_seq_len} is smaller than required 1 + max_num_codes*block_size "
                f"({1 + code_region_len})."
            )

        # Single encoder pass per batch (reused for both seq2seq decoder and flat head).
        encoded = core.encode(descr, input_attention_mask)
        pooled_memory = None
        if isinstance(encoded, tuple):
            memory, pooled_memory = encoded[0], encoded[1]
        else:
            memory = encoded
        mem_pad_mask = _build_optional_memory_key_padding_mask(core, input_attention_mask, memory)

        flat_logits_t = None
        flat_topk_probs_t = None
        flat_topk_indices_t = None
        flat_probs_np = None
        if pooled_memory is not None and hasattr(core, "linear_decoder"):
            out_linear = core.linear_decoder(pooled_memory)
            if hasattr(core, "linear_decoder_drop"):
                out_linear = core.linear_decoder_drop(out_linear)
            flat_logits_t = out_linear.detach()
            flat_probs_t = torch.sigmoid(flat_logits_t)
            k = min(int(linear_topk), int(flat_probs_t.size(1)))
            if k > 0:
                flat_topk_probs_t, flat_topk_indices_t = flat_probs_t.topk(k, dim=1)
                flat_topk_probs_t = flat_topk_probs_t.detach()
                flat_topk_indices_t = flat_topk_indices_t.detach()
            if flat_index_to_code is not None:
                flat_probs_np = flat_probs_t.cpu().numpy()

        seq_t = torch.full((batch_size, full_seq_len), table.pad_idx, dtype=torch.long, device=dev)
        prob_t = torch.ones((batch_size, full_seq_len), dtype=torch.float32, device=dev)
        if batch_size > 0:
            seq_t[:, 0] = table.bos_idx
            if full_seq_len > 1 + code_region_len:
                seq_t[:, -1] = table.eos_idx

        base_mask_t = table.get_base_mask_tensor(dev)

        stopped = [False] * batch_size
        current_state = [0] * batch_size
        completed_blocks: list[list[tuple[int, ...]]] = [[] for _ in range(batch_size)]
        subtree_used: list[dict[int, int]] = [{} for _ in range(batch_size)]

        log_prob_sum = [0.0] * batch_size
        constrained_log_prob_sum = [0.0] * batch_size
        stop_log_prob: list[float | None] = [None] * batch_size
        constrained_stop_log_prob: list[float | None] = [None] * batch_size
        min_margin = [math.inf] * batch_size
        min_constrained_margin = [math.inf] * batch_size
        total_discarded_mass = [0.0] * batch_size
        max_discarded_mass = [0.0] * batch_size
        step_count = [0] * batch_size

        early_stopped_step: int | None = None
        active_rows = list(range(batch_size))

        for pos in range(code_region_len):
            if not active_rows:
                early_stopped_step = pos
                break

            block_idx = pos // block_size
            pos_in_block = pos % block_size
            allow_stop = (pos_in_block == 0) and (block_idx > 0 or self.allow_empty_set)
            disallow_zero = (pos_in_block == 0) and self.disallow_zero_at_block_start

            cur_len = 1 + pos
            target_mask = get_cached_causal_mask(cur_len, dev)

            if len(active_rows) == batch_size:
                mem_active = memory
                tgt_active = seq_t[:, :cur_len]
                mem_pad_active = mem_pad_mask
            else:
                active_idx_t = torch.tensor(active_rows, dtype=torch.long, device=dev)
                mem_active = memory.index_select(0, active_idx_t)
                tgt_active = seq_t.index_select(0, active_idx_t)[:, :cur_len]
                mem_pad_active = (
                    mem_pad_mask.index_select(0, active_idx_t)
                    if mem_pad_mask is not None
                    else None
                )

            decode_call_kwargs: dict[str, Any] = {
                "memory": mem_active,
                "target": tgt_active,
                "target_mask": target_mask,
                "target_padding_mask": None,
            }
            if mem_pad_active is not None:
                decode_call_kwargs["memory_key_padding_mask"] = mem_pad_active
            out_logits = core.decode(**decode_call_kwargs)[:, -1, :]

            if int(out_logits.size(-1)) != table.vocab_size:
                raise ValueError(
                    f"Decoder output vocab_size={int(out_logits.size(-1))} does not match "
                    f"CompiledPrefixTable vocab_size={table.vocab_size}."
                )

            # Build vectorized allowed mask on device for active rows.
            n_active = len(active_rows)
            if base_mask_t is not None:
                state_ids_t = torch.tensor(
                    [current_state[r] for r in active_rows],
                    dtype=torch.long,
                    device=dev,
                )
                allowed_mask = base_mask_t.index_select(0, state_ids_t).clone()
                if disallow_zero and self.zero_idx is not None:
                    allowed_mask[:, self.zero_idx] = False
                if block_idx > 0:
                    # Mask out transitions into fully exhausted subtrees only for rows with completions.
                    leaf_counts = table.state_subtree_leaf_count
                    for local_idx, r in enumerate(active_rows):
                        used_r = subtree_used[r]
                        if not used_r:
                            continue
                        sid = current_state[r]
                        for tok, child_sid in table.state_transitions[sid].items():
                            if used_r.get(child_sid, 0) >= leaf_counts[child_sid]:
                                allowed_mask[local_idx, tok] = False
                if allow_stop:
                    allowed_mask[:, table.pad_idx] = True
            else:
                allowed_mask = torch.zeros((n_active, table.vocab_size), dtype=torch.bool, device=dev)
                for local_idx, r in enumerate(active_rows):
                    allowed_toks = table.allowed_next_tokens_for_state(
                        current_state[r],
                        subtree_used=subtree_used[r],
                        allow_stop=allow_stop,
                        disallow_zero=disallow_zero,
                        zero_idx=self.zero_idx,
                    )
                    allowed_mask[local_idx, torch.tensor(allowed_toks, dtype=torch.long, device=dev)] = True

            if not bool(allowed_mask.any(dim=-1).all().item()):
                raise ValueError(
                    f"Impossible transition at block={block_idx}, pos_in_block={pos_in_block}: "
                    f"at least one active row has zero legal next tokens."
                )

            logits_f64 = out_logits.detach().to(dtype=torch.float64)
            if not bool(torch.isfinite(logits_f64).all().item()):
                raise ValueError("Non-finite logits encountered during constrained decoding.")

            raw_log_probs = torch.log_softmax(logits_f64, dim=-1)
            raw_probs = torch.exp(raw_log_probs)
            allowed_mass = torch.where(allowed_mask, raw_probs, torch.zeros_like(raw_probs)).sum(dim=-1)
            step_disc_t = torch.clamp(1.0 - allowed_mass, min=0.0, max=1.0)

            neg_inf = torch.full_like(logits_f64, float("-inf"))
            masked_logits = torch.where(allowed_mask, logits_f64, neg_inf)
            constrained_log_probs = torch.log_softmax(masked_logits, dim=-1)

            chosen_tok_t = torch.argmax(masked_logits, dim=-1)
            gather_idx = chosen_tok_t.unsqueeze(1)
            chosen_raw_lp_t = raw_log_probs.gather(1, gather_idx).squeeze(1)
            chosen_clp_t = constrained_log_probs.gather(1, gather_idx).squeeze(1)
            chosen_cprob_t = torch.exp(chosen_clp_t).to(dtype=torch.float32)

            # Raw margin: chosen vs best other token in full vocab.
            if table.vocab_size >= 2:
                other_raw = raw_log_probs.scatter(1, gather_idx, float("-inf"))
                raw_margin_t = chosen_raw_lp_t - other_raw.max(dim=-1).values
            else:
                raw_margin_t = torch.zeros(n_active, dtype=torch.float64, device=dev)

            # Constrained margin: top1 - top2 among allowed tokens.
            allowed_counts_t = allowed_mask.sum(dim=-1)
            if table.vocab_size >= 2:
                top2_vals = torch.topk(masked_logits, k=2, dim=-1).values
                c_margin_t = top2_vals[:, 0] - top2_vals[:, 1]
            else:
                c_margin_t = torch.zeros(n_active, dtype=torch.float64, device=dev)

            # Scatter chosen tokens & probabilities into output tensors.
            if len(active_rows) == batch_size:
                seq_t[:, cur_len] = chosen_tok_t
                prob_t[:, cur_len] = chosen_cprob_t
            else:
                active_idx_t = torch.tensor(active_rows, dtype=torch.long, device=dev)
                seq_t[active_idx_t, cur_len] = chosen_tok_t
                prob_t[active_idx_t, cur_len] = chosen_cprob_t

            # Single batched host transfer for lightweight scalar state updates.
            chosen_list = chosen_tok_t.cpu().tolist()
            raw_lp_list = chosen_raw_lp_t.cpu().tolist()
            clp_list = chosen_clp_t.cpu().tolist()
            raw_margin_list = raw_margin_t.cpu().tolist()
            c_margin_list = c_margin_t.cpu().tolist()
            allowed_counts_list = allowed_counts_t.cpu().tolist()
            disc_list = step_disc_t.cpu().tolist()

            next_active_rows: list[int] = []
            for local_idx, r in enumerate(active_rows):
                chosen_tok = int(chosen_list[local_idx])
                chosen_raw_lp = float(raw_lp_list[local_idx])
                chosen_clp = float(clp_list[local_idx])
                raw_m = float(raw_margin_list[local_idx])
                disc = float(disc_list[local_idx])

                step_count[r] += 1
                log_prob_sum[r] += chosen_raw_lp
                constrained_log_prob_sum[r] += chosen_clp
                total_discarded_mass[r] += disc
                if disc > max_discarded_mass[r]:
                    max_discarded_mass[r] = disc
                if raw_m < min_margin[r]:
                    min_margin[r] = raw_m
                if int(allowed_counts_list[local_idx]) >= 2:
                    cm = float(c_margin_list[local_idx])
                    if cm < min_constrained_margin[r]:
                        min_constrained_margin[r] = cm

                if chosen_tok == table.pad_idx:
                    if not allow_stop:  # pragma: no cover
                        raise ValueError("PAD/STOP selected outside a whole-code boundary.")
                    stopped[r] = True
                    stop_log_prob[r] = chosen_raw_lp
                    constrained_stop_log_prob[r] = chosen_clp
                else:
                    next_sid = table.transition(current_state[r], chosen_tok)
                    if pos_in_block == block_size - 1:
                        blk = table.leaf_state_to_block[next_sid]
                        completed_blocks[r].append(blk)
                        anc = next_sid
                        used_r = subtree_used[r]
                        while anc != -1:
                            used_r[anc] = used_r.get(anc, 0) + 1
                            anc = table.state_parent[anc]
                        current_state[r] = 0
                    else:
                        current_state[r] = next_sid
                    next_active_rows.append(r)

            active_rows = next_active_rows

        blocks_out, codes_out, scores_out = self._finalize_scores(
            batch_size=batch_size,
            effective_max_num_codes=eff_max_codes,
            stopped=stopped,
            completed_blocks=completed_blocks,
            log_prob_sum=log_prob_sum,
            constrained_log_prob_sum=constrained_log_prob_sum,
            stop_log_prob=stop_log_prob,
            constrained_stop_log_prob=constrained_stop_log_prob,
            min_margin=min_margin,
            min_constrained_margin=min_constrained_margin,
            total_discarded_mass=total_discarded_mass,
            max_discarded_mass=max_discarded_mass,
            step_count=step_count,
        )

        flat_agreement = None
        if flat_probs_np is not None and flat_index_to_code is not None:
            flat_agreement = [
                compute_flat_head_agreement(
                    codes_out[r],
                    flat_probs_np[r],
                    flat_index_to_code,
                    threshold=flat_threshold,
                    topk=linear_topk,
                )
                for r in range(batch_size)
            ]

        return DecodedBatchResult(
            sequences=seq_t,
            token_probs=prob_t,
            blocks=blocks_out,
            codes=codes_out,
            scores=scores_out,
            flat_logits=flat_logits_t,
            flat_topk_indices=flat_topk_indices_t,
            flat_topk_probs=flat_topk_probs_t,
            flat_agreement=flat_agreement,
            early_stopped_step=early_stopped_step,
            max_num_codes=eff_max_codes,
            slot_capacity=self.slot_capacity,
        )


def _infer_slot_capacity(
    *,
    max_len: int,
    block_size: int | None,
    max_num_codes: int | None,
    slot_capacity: int | None,
) -> int:
    if slot_capacity is not None:
        return int(slot_capacity)
    if block_size is not None and block_size > 0 and max_len >= 2:
        inferred = (max_len - 2) // block_size
        if inferred >= 1:
            return max(inferred, max_num_codes or 1)
    if max_num_codes is not None:
        return int(max_num_codes)
    return 1


def greedy_decode(
    model: "Seq2SeqOccCANINE",
    descr: Tensor,
    input_attention_mask: Tensor,
    device: Any,
    max_len: int,
    start_symbol: int,
    pad_idx: int | None = None,
    block_size: int | None = None,
    max_num_codes: int | None = None,
    disallow_pad_inside_block: bool = False,
    disallow_zero_at_block_start: bool = False,
    zero_idx: int | None = None,
    constrain_to_valid_blocks: bool = False,
    valid_block_token_ids: list[list[int]] | None = None,
    prefix_table: CompiledPrefixTable | None = None,
    slot_capacity: int | None = None,
    return_details: bool = False,
) -> tuple[Tensor, Tensor] | DecodedBatchResult:
    _require_torch("greedy_decode")
    core = unwrap_model(model)
    _require_encode(core)

    if constrain_to_valid_blocks:
        if block_size is None:
            raise ValueError("block_size is required when constrain_to_valid_blocks=True.")
        eff_pad = PAD_IDX if pad_idx is None else int(pad_idx)
        table = prefix_table
        if table is None:
            vocab_size = getattr(core, "vocab_size", None)
            table = CompiledPrefixTable.from_token_blocks(
                valid_block_token_ids,
                block_size=int(block_size),
                vocab_size=vocab_size,
                pad_idx=eff_pad,
                bos_idx=int(start_symbol),
                eos_idx=EOS_IDX,
            )
        eff_capacity = _infer_slot_capacity(
            max_len=max_len,
            block_size=table.block_size,
            max_num_codes=max_num_codes,
            slot_capacity=slot_capacity,
        )
        decoder = ConstrainedSetDecoder(
            table,
            slot_capacity=eff_capacity,
            disallow_zero_at_block_start=disallow_zero_at_block_start,
            zero_idx=zero_idx,
        )
        result = decoder.decode_torch(
            core,
            descr,
            input_attention_mask,
            device,
            max_num_codes=max_num_codes,
            max_len=max_len,
        )
        if return_details:
            return result
        return result.sequences, result.token_probs

    # Unconstrained legacy path (e.g. HISCO) with cached causal masks & permanent boundary stop.
    if slot_capacity is not None:
        validate_max_num_codes(max_num_codes, slot_capacity)
    elif max_num_codes is not None:
        validate_max_num_codes(max_num_codes, HARD_MAX_PREDICTED_CODES)
    memory = core.encode(descr, input_attention_mask)
    mem_pad_mask = _build_optional_memory_key_padding_mask(core, input_attention_mask, memory)
    batch_size = descr.size(0)
    dev = torch.device(device)

    seq = torch.full((batch_size, 1), start_symbol, dtype=torch.long, device=dev)
    prob_seq = torch.ones((batch_size, 1), dtype=torch.float32, device=dev)
    code_region_len = None
    if (disallow_pad_inside_block or disallow_zero_at_block_start) and block_size is not None and max_num_codes is not None:
        code_region_len = block_size * max_num_codes
    finished_code_region = torch.zeros(batch_size, dtype=torch.bool, device=dev)

    for _ in range(max_len - 1):
        target_mask = get_cached_causal_mask(seq.shape[1], dev)
        decode_kwargs: dict[str, Any] = {
            "memory": memory,
            "target": seq,
            "target_mask": target_mask,
            "target_padding_mask": None,
        }
        if mem_pad_mask is not None:
            decode_kwargs["memory_key_padding_mask"] = mem_pad_mask
        out = core.decode(**decode_kwargs)[:, -1:, :]

        pos = seq.shape[1] - 1
        if disallow_pad_inside_block and code_region_len is not None and pad_idx is not None and pos < code_region_len:
            if pos % block_size != 0:
                out[..., pad_idx] = torch.finfo(out.dtype).min
        if disallow_zero_at_block_start and zero_idx is not None and code_region_len is not None and pos < code_region_len:
            if pos % block_size == 0:
                out[..., zero_idx] = torch.finfo(out.dtype).min

        next_token = torch.argmax(out, dim=2).detach()
        next_prob = torch.max(nn.functional.softmax(out, dim=2), dim=2)[0].detach()

        if disallow_pad_inside_block and code_region_len is not None and pad_idx is not None and pos < code_region_len:
            pos_in_block = pos % block_size
            pad_at_boundary = (next_token.squeeze(1) == pad_idx) & (pos_in_block == 0)
            if pad_at_boundary.any():
                finished_code_region = finished_code_region | pad_at_boundary
            if finished_code_region.any():
                next_token = torch.where(
                    finished_code_region.unsqueeze(1),
                    torch.full_like(next_token, pad_idx),
                    next_token,
                )

        seq = torch.cat([seq, next_token], dim=1)
        prob_seq = torch.cat([prob_seq, next_prob], dim=1)

    return seq, prob_seq


def mixer_greedy_decode(
    model: "Seq2SeqMixerOccCANINE",
    descr: Tensor,
    input_attention_mask: Tensor,
    device: Any,
    max_len: int,
    start_symbol: int,
    linear_topk: int = 5,
    pad_idx: int | None = None,
    block_size: int | None = None,
    max_num_codes: int | None = None,
    disallow_pad_inside_block: bool = False,
    disallow_zero_at_block_start: bool = False,
    zero_idx: int | None = None,
    constrain_to_valid_blocks: bool = False,
    valid_block_token_ids: list[list[int]] | None = None,
    prefix_table: CompiledPrefixTable | None = None,
    slot_capacity: int | None = None,
    flat_index_to_code: Mapping[int, str] | None = None,
    flat_threshold: float = 0.5,
    return_details: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor] | DecodedBatchResult:
    _require_torch("mixer_greedy_decode")
    _validate_linear_topk(linear_topk)
    if slot_capacity is not None:
        validate_max_num_codes(max_num_codes, slot_capacity)
    elif max_num_codes is not None:
        validate_max_num_codes(max_num_codes, HARD_MAX_PREDICTED_CODES)
    core = unwrap_model(model)
    _require_encode(core)

    if constrain_to_valid_blocks:
        if block_size is None:
            raise ValueError("block_size is required when constrain_to_valid_blocks=True.")
        eff_pad = PAD_IDX if pad_idx is None else int(pad_idx)
        table = prefix_table
        if table is None:
            vocab_size = getattr(core, "vocab_size", None)
            table = CompiledPrefixTable.from_token_blocks(
                valid_block_token_ids,
                block_size=int(block_size),
                vocab_size=vocab_size,
                pad_idx=eff_pad,
                bos_idx=int(start_symbol),
                eos_idx=EOS_IDX,
            )
        eff_capacity = _infer_slot_capacity(
            max_len=max_len,
            block_size=table.block_size,
            max_num_codes=max_num_codes,
            slot_capacity=slot_capacity,
        )
        decoder = ConstrainedSetDecoder(
            table,
            slot_capacity=eff_capacity,
            disallow_zero_at_block_start=disallow_zero_at_block_start,
            zero_idx=zero_idx,
        )
        result = decoder.decode_torch(
            core,
            descr,
            input_attention_mask,
            device,
            max_num_codes=max_num_codes,
            max_len=max_len,
            linear_topk=linear_topk,
            flat_index_to_code=flat_index_to_code,
            flat_threshold=flat_threshold,
        )
        if return_details:
            return result
        return result.sequences, result.token_probs, result.flat_topk_indices, result.flat_topk_probs

    # Unconstrained legacy path (e.g. HISCO) with cached causal masks.
    memory, pooled_memory = core.encode(descr, input_attention_mask)
    mem_pad_mask = _build_optional_memory_key_padding_mask(core, input_attention_mask, memory)
    batch_size = descr.size(0)
    dev = torch.device(device)

    out_linear = core.linear_decoder(pooled_memory)
    out_linear = core.linear_decoder_drop(out_linear)
    k_lin = min(int(linear_topk), int(out_linear.size(1)))
    prob_linear_topk, linear_topk_idx = torch.sigmoid(out_linear).topk(k_lin, dim=1)
    prob_linear_topk, linear_topk_idx = prob_linear_topk.detach(), linear_topk_idx.detach()

    seq = torch.full((batch_size, 1), start_symbol, dtype=torch.long, device=dev)
    prob_seq = torch.ones((batch_size, 1), dtype=torch.float32, device=dev)
    code_region_len = None
    if (disallow_pad_inside_block or disallow_zero_at_block_start) and block_size is not None and max_num_codes is not None:
        code_region_len = block_size * max_num_codes
    finished_code_region = torch.zeros(batch_size, dtype=torch.bool, device=dev)

    for _ in range(max_len - 1):
        target_mask = get_cached_causal_mask(seq.shape[1], dev)
        decode_kwargs: dict[str, Any] = {
            "memory": memory,
            "target": seq,
            "target_mask": target_mask,
            "target_padding_mask": None,
        }
        if mem_pad_mask is not None:
            decode_kwargs["memory_key_padding_mask"] = mem_pad_mask
        out = core.decode(**decode_kwargs)[:, -1:, :]

        pos = seq.shape[1] - 1
        if disallow_pad_inside_block and code_region_len is not None and pad_idx is not None and pos < code_region_len:
            if pos % block_size != 0:
                out[..., pad_idx] = torch.finfo(out.dtype).min
        if disallow_zero_at_block_start and zero_idx is not None and code_region_len is not None and pos < code_region_len:
            if pos % block_size == 0:
                out[..., zero_idx] = torch.finfo(out.dtype).min

        next_token = torch.argmax(out, dim=2).detach()
        next_prob = torch.max(nn.functional.softmax(out, dim=2), dim=2)[0].detach()

        if disallow_pad_inside_block and code_region_len is not None and pad_idx is not None and pos < code_region_len:
            pos_in_block = pos % block_size
            pad_at_boundary = (next_token.squeeze(1) == pad_idx) & (pos_in_block == 0)
            if pad_at_boundary.any():
                finished_code_region = finished_code_region | pad_at_boundary
            if finished_code_region.any():
                next_token = torch.where(
                    finished_code_region.unsqueeze(1),
                    torch.full_like(next_token, pad_idx),
                    next_token,
                )

        seq = torch.cat([seq, next_token], dim=1)
        prob_seq = torch.cat([prob_seq, next_prob], dim=1)

    return seq, prob_seq, linear_topk_idx, prob_linear_topk


def _build_prefix_next_map(
    valid_block_token_ids: Sequence[Sequence[int]] | None,
) -> dict[tuple[int, ...], list[int]]:
    """Build prefix -> sorted legal next tokens map, failing loudly on empty/invalid inputs."""
    if not valid_block_token_ids:
        raise ValueError("Cannot build prefix map from empty valid_block_token_ids.")
    block_size = len(valid_block_token_ids[0])
    table = CompiledPrefixTable.from_token_blocks(
        valid_block_token_ids,
        block_size=block_size,
    )
    return {k: list(v) for k, v in table.prefix_to_next.items()}


def _apply_valid_block_constraint(
    logits: Tensor,
    seq: Tensor,
    pos: int,
    block_size: int,
    max_num_codes: int,
    pad_idx: int | None,
    inactive_blocks: Tensor,
    valid_prefix_to_next: Mapping[tuple[int, ...], Sequence[int]],
) -> None:
    """Apply explicit valid-block constraints, raising ValueError on missing prefixes/empty tables."""
    _require_torch("_apply_valid_block_constraint")
    validate_max_num_codes(max_num_codes, HARD_MAX_PREDICTED_CODES)
    if pos < 0 or pos >= block_size * max_num_codes:
        return
    if not valid_prefix_to_next:
        raise ValueError("valid_prefix_to_next cannot be empty when constraints are enabled.")

    block_idx = pos // block_size
    pos_in_block = pos % block_size
    seq_start = 1 + block_idx * block_size
    batch_size = seq.size(0)
    device = logits.device
    vocab_size = logits.size(-1)
    min_val = torch.finfo(logits.dtype).min

    for sample_idx in range(batch_size):
        if block_idx > 0 and bool(inactive_blocks[sample_idx, block_idx].item()):
            if pad_idx is None:
                raise ValueError("pad_idx is required when enforcing inactive blocks.")
            allowed = [pad_idx]
        else:
            prefix = tuple(int(tok) for tok in seq[sample_idx, seq_start:seq_start + pos_in_block].tolist())
            if prefix not in valid_prefix_to_next:
                raise ValueError(
                    f"Missing prefix {prefix} in valid_prefix_to_next at sample={sample_idx}, "
                    f"block={block_idx}, pos_in_block={pos_in_block}."
                )
            allowed = list(valid_prefix_to_next[prefix])
            if pos_in_block == 0 and block_idx > 0 and pad_idx is not None:
                allowed.append(pad_idx)
            if not allowed:
                raise ValueError(
                    f"Impossible transition: zero legal next tokens for prefix {prefix}."
                )

        mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        mask[torch.tensor(sorted(set(allowed)), dtype=torch.long, device=device)] = True
        logits[sample_idx, 0, ~mask] = min_val


def flat_decode_flat_model(
    model: "CANINEOccupationClassifier",
    descr: Tensor,
    input_attention_mask: Tensor,
):
    """Flat decoder for decoding based on 'flat' model (v1 of OccCANINE)."""
    _require_torch("flat_decode_flat_model")
    return model.forward(descr, input_attention_mask)


def flat_decode_mixer(
    model: "Seq2SeqMixerOccCANINE",
    descr: Tensor,
    input_attention_mask: Tensor,
):
    """Minimal decoder used for fast 'flat' decoding of mixed output models."""
    _require_torch("flat_decode_mixer")
    core = unwrap_model(model)
    _require_encode(core)
    _, pooled_memory = core.encode(descr, input_attention_mask)
    return core.linear_decoder(pooled_memory)


def greedy_decode_for_training(
    model: "Seq2SeqOccCANINE",
    descr: Tensor,
    input_attention_mask: Tensor,
    device: Any,
    max_len: int,
    start_symbol: int,
) -> Tensor:
    _require_torch("greedy_decode_for_training")
    core = unwrap_model(model)
    _require_encode(core)
    memory = core.encode(descr, input_attention_mask)
    mem_pad_mask = _build_optional_memory_key_padding_mask(core, input_attention_mask, memory)
    batch_size = descr.size(0)
    dev = torch.device(device)

    seq = torch.full((batch_size, 1), start_symbol, dtype=torch.long, device=dev).detach()
    output_seq = []

    for _ in range(max_len):
        target_mask = get_cached_causal_mask(seq.shape[1], dev)
        decode_kwargs: dict[str, Any] = {
            "memory": memory,
            "target": seq,
            "target_mask": target_mask,
            "target_padding_mask": None,
        }
        if mem_pad_mask is not None:
            decode_kwargs["memory_key_padding_mask"] = mem_pad_mask
        out = core.decode(**decode_kwargs)[:, -1:, :]
        next_token = torch.argmax(out, dim=2).detach()
        seq = torch.cat([seq, next_token], dim=1)
        output_seq.append(out)

    return torch.cat(output_seq, dim=1)


def _deduplicate_code_paths(
    codes_list: Sequence[Sequence[int]],
) -> tuple[list[tuple[int, ...]], list[int]]:
    """Deduplicate token paths while returning inverse index map to original list."""
    if not codes_list:
        raise ValueError("codes_list must be non-empty for full-search rescoring.")
    unique_paths: list[tuple[int, ...]] = []
    path_to_idx: dict[tuple[int, ...], int] = {}
    inverse_indices: list[int] = []
    for raw in codes_list:
        path = tuple(int(t) for t in raw)
        if not path:
            raise ValueError("Empty token path in codes_list.")
        idx = path_to_idx.get(path)
        if idx is None:
            idx = len(unique_paths)
            path_to_idx[path] = idx
            unique_paths.append(path)
        inverse_indices.append(idx)
    return unique_paths, inverse_indices


def rescore_paths_diagnostic(
    step_logits_fn: Callable[[np.ndarray], np.ndarray],
    codes_list: Sequence[Sequence[int]],
    *,
    start_symbol: int = BOS_IDX,
    batch_size: int = 1,
    deduplicate: bool = True,
) -> np.ndarray:
    """Pure-Python/NumPy diagnostic trie path rescorer (F1).

    Deduplicates identical permutation paths, zero-initializes every output
    score (never uninitialized memory), and verifies 100% path coverage.
    """
    unique_paths, inverse_indices = _deduplicate_code_paths(codes_list)
    trie = build_trie(unique_paths)

    unique_results = np.zeros((batch_size, len(unique_paths)), dtype=np.float64)
    covered = [False] * len(unique_paths)
    path_to_idx = {path: idx for idx, path in enumerate(unique_paths)}

    init_seq = np.full((batch_size, 1), int(start_symbol), dtype=np.int64)
    init_log_prob = np.zeros((batch_size,), dtype=np.float64)
    stack: list[tuple[Any, np.ndarray, np.ndarray]] = [(trie, init_seq, init_log_prob)]

    while stack:
        node, seq, log_prob = stack.pop()

        if node.codes:
            for code in node.codes:
                uidx = path_to_idx[tuple(code)]
                unique_results[:, uidx] = np.exp(log_prob)
                covered[uidx] = True

        if not node.children:
            continue

        # Evaluate decoder ONCE per trie node instead of once per child!
        logits = np.asarray(step_logits_fn(seq), dtype=np.float64)
        if logits.shape[0] != batch_size:
            raise ValueError(f"Expected batch_size={batch_size}, got {logits.shape[0]}.")
        max_l = np.max(logits, axis=-1, keepdims=True)
        log_probs = logits - (max_l + np.log(np.sum(np.exp(logits - max_l), axis=-1, keepdims=True)))

        for tok, child_node in node.children.items():
            tok_col = np.full((batch_size, 1), int(tok), dtype=np.int64)
            new_seq = np.concatenate([seq, tok_col], axis=1)
            new_log_prob = log_prob + log_probs[:, int(tok)]
            stack.append((child_node, new_seq, new_log_prob))

    if not all(covered):
        missing = [i for i, ok in enumerate(covered) if not ok]
        raise RuntimeError(f"Incomplete full-search rescoring coverage for unique path indices: {missing}")

    if deduplicate:
        return unique_results
    return unique_results[:, inverse_indices]


def _full_search_decode_torch_common(
    core: Any,
    memory: Tensor,
    device: Any,
    codes_list: Sequence[Sequence[int]],
    start_symbol: int,
    *,
    deduplicate: bool = True,
    memory_key_padding_mask: Tensor | None = None,
) -> Tensor:
    _require_torch("_full_search_decode_torch_common")
    dev = torch.device(device)
    batch_size = int(memory.size(0))

    unique_paths, inverse_indices = _deduplicate_code_paths(codes_list)
    trie = build_trie(unique_paths)

    # Zero-initialized (NEVER torch.empty!) + explicit coverage verification.
    unique_results = torch.zeros((batch_size, len(unique_paths)), dtype=torch.float32, device=dev)
    covered = [False] * len(unique_paths)
    path_to_idx = {path: idx for idx, path in enumerate(unique_paths)}

    seq = torch.full((batch_size, 1), int(start_symbol), dtype=torch.long, device=dev)
    log_prob_acc = torch.zeros((batch_size,), dtype=torch.float64, device=dev)
    stack = [(trie, seq, log_prob_acc)]

    while stack:
        node, cur_seq, cur_log_prob = stack.pop()

        if node.codes:
            probs_at_node = torch.exp(cur_log_prob).to(dtype=torch.float32)
            for code in node.codes:
                uidx = path_to_idx[tuple(code)]
                unique_results[:, uidx] = probs_at_node
                covered[uidx] = True

        if not node.children:
            continue

        # Single decode call per trie node + cached causal mask.
        target_mask = get_cached_causal_mask(cur_seq.shape[1], dev)
        decode_kwargs: dict[str, Any] = {
            "memory": memory,
            "target": cur_seq,
            "target_mask": target_mask,
            "target_padding_mask": None,
        }
        if memory_key_padding_mask is not None:
            decode_kwargs["memory_key_padding_mask"] = memory_key_padding_mask
        out = core.decode(**decode_kwargs)[:, -1, :]
        step_log_probs = torch.log_softmax(out.to(dtype=torch.float64), dim=-1)

        for number, child_node in node.children.items():
            tok_int = int(number)
            which_output = torch.full((batch_size, 1), tok_int, dtype=torch.long, device=dev)
            new_log_prob = cur_log_prob + step_log_probs[:, tok_int]
            new_seq = torch.cat([cur_seq, which_output], dim=1)
            stack.append((child_node, new_seq, new_log_prob))

    if not all(covered):
        missing = [i for i, ok in enumerate(covered) if not ok]
        raise RuntimeError(f"Incomplete full-search rescoring coverage for unique path indices: {missing}")

    if deduplicate:
        return unique_results
    idx_tensor = torch.tensor(inverse_indices, dtype=torch.long, device=dev)
    return unique_results.index_select(1, idx_tensor)


def full_search_decoder_seq2seq_optimized(
    model: "Seq2SeqOccCANINE",
    descr: Tensor,
    input_attention_mask: Tensor,
    device: Any,
    codes_list: list[list[int]],
    start_symbol: int,
    *,
    memory: Tensor | None = None,
    deduplicate: bool = True,
) -> Tensor:
    """Diagnostic exhaustive trie rescorer for seq2seq models (OFF by default in inference).

    Deduplicates paths, initializes all entries to 0.0 (no ``torch.empty``),
    verifies complete coverage, and optionally reuses precomputed ``memory``.
    """
    _require_torch("full_search_decoder_seq2seq_optimized")
    core = unwrap_model(model)
    _require_encode(core)
    if memory is None:
        memory = core.encode(descr, input_attention_mask)
        if isinstance(memory, tuple):
            memory = memory[0]
    mem_pad_mask = _build_optional_memory_key_padding_mask(core, input_attention_mask, memory)
    return _full_search_decode_torch_common(
        core=core,
        memory=memory,
        device=device,
        codes_list=codes_list,
        start_symbol=start_symbol,
        deduplicate=deduplicate,
        memory_key_padding_mask=mem_pad_mask,
    )


def full_search_decoder_mixer_optimized(
    model: "Seq2SeqMixerOccCANINE",
    descr: Tensor,
    input_attention_mask: Tensor,
    device: Any,
    codes_list: list[list[int]],
    start_symbol: int,
    *,
    memory: Tensor | None = None,
    deduplicate: bool = True,
) -> Tensor:
    """Diagnostic exhaustive trie rescorer for mixer models (OFF by default in inference).

    Deduplicates paths, initializes all entries to 0.0 (no ``torch.empty``),
    verifies complete coverage, and optionally reuses precomputed ``memory``.
    """
    _require_torch("full_search_decoder_mixer_optimized")
    core = unwrap_model(model)
    _require_encode(core)
    if memory is None:
        encoded = core.encode(descr, input_attention_mask)
        memory = encoded[0] if isinstance(encoded, tuple) else encoded
    mem_pad_mask = _build_optional_memory_key_padding_mask(core, input_attention_mask, memory)
    return _full_search_decode_torch_common(
        core=core,
        memory=memory,
        device=device,
        codes_list=codes_list,
        start_symbol=start_symbol,
        deduplicate=deduplicate,
        memory_key_padding_mask=mem_pad_mask,
    )
