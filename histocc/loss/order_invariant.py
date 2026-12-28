'''
Implementation of loss functions for seq2seq occupation coding models:

1. Legacy order-invariant losses (preserved for archived checkpoints & HISCO/v1):
   - ``OrderInvariantSeq2SeqCrossEntropy``
   - ``BlockOrderInvariantLoss`` (with opt-in ``guard_all_positive_gate`` fix)

2. Package E canonical PST2 v2 sequence objective:
   - ``CanonicalPST2TargetBatch`` & ``build_canonical_pst2_targets_and_masks``
     (pure-Python/NumPy testable)
   - ``CanonicalPST2SequenceLoss``:
     * Serializes distinct valid codes in canonical UUID order for teacher forcing.
     * Applies masked component cross-entropy ONLY on active blocks ``1..k``.
     * Explicitly supervises the first unused block's stop token (``PAD_IDX`` at
       block ``k + 1``, position ``0``) when ``1 <= k < slot_capacity``.
     * Masks all subsequent forced padding positions.
     * Terminates deterministically at capacity ``k == slot_capacity`` (zero stop loss).
     * Masks occupational loss cleanly on ``no_signal`` / empty / overflow / unknown
       rows so every loss is finite even when 0 rows in a batch have valid targets.
'''

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection, Mapping, Sequence

import numpy as np

try:
    import torch
    from torch import nn, Tensor
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python environments without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False

from ..formatter.constants import BOS_IDX, EOS_IDX, PAD_IDX
from ..formatter.general_purpose import construct_pst2_v2_formatter
from ..input_profiles import HARD_MAX_PREDICTED_CODES
from ..pst2_lookup import (
    CANONICAL_PST2_CODE_WIDTH,
    CANONICAL_PST2_SLOT_CAPACITY,
    LookupValidationError,
    PST2Lookup,
    canonicalize_pst2_code,
    canonicalize_pst2_targets,
    is_tbd_code,
)
from ..target_cleaning import clean_target_value

_ModuleBase = nn.Module if _HAS_TORCH else object


def _require_torch(cls_name: str) -> None:
    if not _HAS_TORCH:
        raise ImportError(
            f"PyTorch is required to instantiate {cls_name}, but 'torch' is not installed."
        )


# ---------------------------------------------------------------------------
# Package E: Pure-Python / NumPy Canonical Target & Mask Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CanonicalPST2TargetBatch:
    """Canonical PST2 v2 sequence targets and explicit component/stop/padding masks."""

    target_seq: np.ndarray              # [B, slot_capacity * block_size + 2] (BOS + code_region + EOS)
    code_region_targets: np.ndarray     # [B, slot_capacity * block_size]
    supervised_targets: np.ndarray      # [B, slot_capacity * block_size] (ignore_index on masked positions)
    component_mask: np.ndarray          # [B, slot_capacity * block_size] bool (active blocks 1..k)
    stop_mask: np.ndarray               # [B, slot_capacity * block_size] bool (block k+1 pos 0 if k < cap)
    forced_pad_mask: np.ndarray         # [B, slot_capacity * block_size] bool (masked forced padding)
    distinct_counts: np.ndarray         # [B] int64 in [0, slot_capacity]
    occupational_loss_mask: np.ndarray  # [B] bool (False on no_signal/empty/overflow/quarantined)
    canonical_codes: tuple[tuple[str, ...], ...]
    dispositions: tuple[str, ...]
    slot_capacity: int
    block_size: int
    pad_idx: int
    bos_idx: int
    eos_idx: int
    ignore_index: int

    @property
    def valid_row_count(self) -> int:
        return int(np.sum(self.occupational_loss_mask))

    @property
    def component_token_count(self) -> int:
        return int(np.sum(self.component_mask))

    @property
    def stop_token_count(self) -> int:
        return int(np.sum(self.stop_mask))


def _to_numpy_int_array(arr: Any) -> np.ndarray:
    if _HAS_TORCH and torch is not None and isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.int64)
    return np.asarray(arr, dtype=np.int64)


def _to_numpy_bool_array(arr: Any) -> np.ndarray:
    if _HAS_TORCH and torch is not None and isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(bool)
    return np.asarray(arr, dtype=bool)


def _infer_distinct_counts_from_code_region(
    code_region: np.ndarray,
    *,
    slot_capacity: int,
    block_size: int,
    pad_idx: int,
) -> np.ndarray:
    batch_size = code_region.shape[0]
    counts = np.zeros((batch_size,), dtype=np.int64)
    for i in range(batch_size):
        k = 0
        for block_idx in range(slot_capacity):
            start = block_idx * block_size
            end = start + block_size
            block = code_region[i, start:end]
            if np.all(block == pad_idx) or int(block[0]) == pad_idx:
                break
            k += 1
        counts[i] = k
    return counts


def build_canonical_pst2_targets_and_masks(
    *,
    code_sets: Sequence[Sequence[Any] | Mapping[str, Any] | None] | None = None,
    target_seq: Any | None = None,
    distinct_counts: Sequence[int] | Any | None = None,
    occupational_loss_mask: Sequence[bool | int | float] | Any | None = None,
    formatter: Any | None = None,
    lookup: PST2Lookup | None = None,
    valid_codes: Collection[str] | None = None,
    slot_capacity: int = CANONICAL_PST2_SLOT_CAPACITY,
    block_size: int = CANONICAL_PST2_CODE_WIDTH,
    pad_idx: int = PAD_IDX,
    bos_idx: int = BOS_IDX,
    eos_idx: int = EOS_IDX,
    ignore_index: int = -100,
) -> CanonicalPST2TargetBatch:
    """Build canonical PST2 v2 targets and exact component / stop / forced-pad masks.

    Provide either:
    - ``code_sets`` (raw slot code lists or ``{"slots": ..., "curies": ...}`` mappings per row), OR
    - ``target_seq`` (pre-encoded sequences of shape ``[B, slot_capacity * block_size + 2]`` with
      BOS/EOS or ``[B, slot_capacity * block_size]`` without BOS/EOS).

    Supervision rules on the code region of length ``L = slot_capacity * block_size``:
    - Masked rows (``occupational_loss_mask == False`` or ``k == 0``): all positions masked
      (``component_mask=False``, ``stop_mask=False``, ``forced_pad_mask=True``,
      ``supervised_targets=ignore_index``).
    - Valid rows with ``1 <= k < slot_capacity``:
      * ``component_mask[0 : k * block_size] = True`` (active blocks ``1..k``).
      * ``stop_mask[k * block_size] = True`` with ``supervised_targets[k * block_size] = pad_idx``
        (explicit stop supervision at block ``k + 1``, position ``0``).
      * ``forced_pad_mask[k * block_size + 1 :] = True`` with ``supervised_targets = ignore_index``.
    - Valid rows at capacity ``k == slot_capacity``:
      * ``component_mask[0 : slot_capacity * block_size] = True`` (all blocks supervised).
      * ``stop_mask[:] = False`` (deterministic termination at capacity).
      * ``forced_pad_mask[:] = False``.
    """
    if (code_sets is None) == (target_seq is None):
        raise ValueError("Provide exactly one of 'code_sets' or 'target_seq'.")

    if isinstance(slot_capacity, bool) or isinstance(block_size, bool):
        raise ValueError(f"slot_capacity and block_size must be integers, got {(slot_capacity, block_size)!r}.")
    slot_cap = int(slot_capacity)
    blk_size = int(block_size)
    if slot_cap < 1 or slot_cap > HARD_MAX_PREDICTED_CODES:
        raise ValueError(
            f"slot_capacity must be within [1, {HARD_MAX_PREDICTED_CODES}], got {slot_cap}."
        )
    if blk_size < 1:
        raise ValueError(f"block_size must be >= 1, got {blk_size}.")

    code_region_len = slot_cap * blk_size
    full_seq_len = code_region_len + 2

    canonical_codes_list: list[tuple[str, ...]] = []
    dispositions_list: list[str] = []

    if code_sets is not None:
        batch_size = len(code_sets)
        eff_formatter = (
            formatter
            if formatter is not None
            else construct_pst2_v2_formatter(slot_capacity=slot_cap, block_size=blk_size)
        )
        valid_code_set: set[str] | None = None
        if valid_codes is not None:
            valid_code_set = set()
            for vc in valid_codes:
                vc_clean = clean_target_value(vc, allow_question_mark=False)
                if vc_clean is None:
                    continue
                if blk_size == CANONICAL_PST2_CODE_WIDTH:
                    try:
                        vc_clean = canonicalize_pst2_code(
                            vc_clean, width=blk_size, allow_shorter_than_8=False
                        )
                    except LookupValidationError:
                        pass
                valid_code_set.add(vc_clean)

        full_targets = np.full((batch_size, full_seq_len), pad_idx, dtype=np.int64)
        full_targets[:, 0] = bos_idx
        full_targets[:, -1] = eos_idx
        counts_arr = np.zeros((batch_size,), dtype=np.int64)
        occ_mask_arr = np.zeros((batch_size,), dtype=bool)

        user_occ_mask = (
            _to_numpy_bool_array(occupational_loss_mask)
            if occupational_loss_mask is not None
            else None
        )
        if user_occ_mask is not None and len(user_occ_mask) != batch_size:
            raise ValueError(
                f"occupational_loss_mask length ({len(user_occ_mask)}) != batch_size ({batch_size})."
            )

        for i, raw_entry in enumerate(code_sets):
            if raw_entry is None:
                raw_slots: Sequence[Any] = ()
                raw_curies: Any = None
            elif isinstance(raw_entry, Mapping):
                raw_slots = raw_entry.get("slots", raw_entry.get("codes", ())) or ()
                raw_curies = raw_entry.get("curies")
            elif isinstance(raw_entry, str):
                raw_slots = (raw_entry,)
                raw_curies = None
            else:
                raw_slots = tuple(raw_entry)
                raw_curies = None

            if lookup is not None:
                res = canonicalize_pst2_targets(
                    raw_slots,
                    lookup,
                    curies=raw_curies,
                    slot_capacity=slot_cap,
                )
                if res.is_overflow or res.disposition == "overflow":
                    canonical_codes_list.append(())
                    dispositions_list.append("overflow")
                    counts_arr[i] = 0
                    occ_mask_arr[i] = False
                    continue
                if res.issues or res.disposition == "quarantined":
                    canonical_codes_list.append(())
                    dispositions_list.append("quarantined")
                    counts_arr[i] = 0
                    occ_mask_arr[i] = False
                    continue
                if res.distinct_count == 0 or res.disposition == "empty":
                    canonical_codes_list.append(())
                    dispositions_list.append("empty")
                    counts_arr[i] = 0
                    occ_mask_arr[i] = False
                    continue

                codes_canon = tuple(res.distinct_machine_codes)
                encoded = eff_formatter.transform_label(list(codes_canon))
                full_targets[i] = np.asarray(encoded, dtype=np.int64)
                counts_arr[i] = len(codes_canon)
                occ_mask_arr[i] = True if user_occ_mask is None else bool(user_occ_mask[i])
                canonical_codes_list.append(codes_canon)
                dispositions_list.append("valid" if occ_mask_arr[i] else "masked")
            else:
                cleaned_codes: list[str] = []
                had_invalid = False
                for raw_val in raw_slots:
                    val = clean_target_value(raw_val, allow_question_mark=False)
                    if val is None:
                        continue
                    if is_tbd_code(val):
                        had_invalid = True
                        break
                    if blk_size == CANONICAL_PST2_CODE_WIDTH and getattr(
                        eff_formatter, "fixed_width_zero_pad", False
                    ):
                        try:
                            val = canonicalize_pst2_code(
                                val, width=blk_size, allow_shorter_than_8=False
                            )
                        except LookupValidationError:
                            had_invalid = True
                            break
                    if valid_code_set is not None and val not in valid_code_set:
                        had_invalid = True
                        break
                    cleaned_codes.append(val)

                if had_invalid:
                    canonical_codes_list.append(())
                    dispositions_list.append("quarantined")
                    counts_arr[i] = 0
                    occ_mask_arr[i] = False
                    continue

                dedup_sorted = tuple(sorted(set(cleaned_codes)))
                if len(dedup_sorted) > slot_cap:
                    canonical_codes_list.append(())
                    dispositions_list.append("overflow")
                    counts_arr[i] = 0
                    occ_mask_arr[i] = False
                    continue
                if len(dedup_sorted) == 0:
                    canonical_codes_list.append(())
                    dispositions_list.append("empty")
                    counts_arr[i] = 0
                    occ_mask_arr[i] = False
                    continue

                try:
                    encoded = eff_formatter.transform_label(list(dedup_sorted))
                except Exception:
                    canonical_codes_list.append(())
                    dispositions_list.append("quarantined")
                    counts_arr[i] = 0
                    occ_mask_arr[i] = False
                    continue

                full_targets[i] = np.asarray(encoded, dtype=np.int64)
                counts_arr[i] = len(dedup_sorted)
                occ_mask_arr[i] = True if user_occ_mask is None else bool(user_occ_mask[i])
                canonical_codes_list.append(dedup_sorted)
                dispositions_list.append("valid" if occ_mask_arr[i] else "masked")

        code_region = full_targets[:, 1:-1]
    else:
        raw_seq = _to_numpy_int_array(target_seq)
        if raw_seq.ndim != 2:
            raise ValueError(f"target_seq must be 2D, got shape {raw_seq.shape}.")
        batch_size, seq_len = raw_seq.shape
        if seq_len == full_seq_len:
            full_targets = raw_seq.copy()
            code_region = full_targets[:, 1:-1]
        elif seq_len == code_region_len:
            code_region = raw_seq.copy()
            full_targets = np.full((batch_size, full_seq_len), pad_idx, dtype=np.int64)
            full_targets[:, 0] = bos_idx
            full_targets[:, 1:-1] = code_region
            full_targets[:, -1] = eos_idx
        else:
            raise ValueError(
                f"target_seq second dimension ({seq_len}) must equal "
                f"{full_seq_len} (with BOS/EOS) or {code_region_len} (code region)."
            )

        if distinct_counts is not None:
            counts_arr = _to_numpy_int_array(distinct_counts)
            if counts_arr.shape != (batch_size,):
                raise ValueError(
                    f"distinct_counts shape {counts_arr.shape} != ({batch_size},)."
                )
            counts_arr = np.clip(counts_arr, 0, slot_cap)
        else:
            counts_arr = _infer_distinct_counts_from_code_region(
                code_region,
                slot_capacity=slot_cap,
                block_size=blk_size,
                pad_idx=pad_idx,
            )

        if occupational_loss_mask is not None:
            occ_mask_arr = _to_numpy_bool_array(occupational_loss_mask)
            if occ_mask_arr.shape != (batch_size,):
                raise ValueError(
                    f"occupational_loss_mask shape {occ_mask_arr.shape} != ({batch_size},)."
                )
            occ_mask_arr = occ_mask_arr & (counts_arr > 0)
        else:
            occ_mask_arr = counts_arr > 0

        for i in range(batch_size):
            canonical_codes_list.append(())
            if occ_mask_arr[i]:
                dispositions_list.append("valid")
            elif counts_arr[i] == 0:
                dispositions_list.append("empty")
            else:
                dispositions_list.append("masked")

    # Build exact component, stop, and forced-padding masks.
    component_mask = np.zeros((batch_size, code_region_len), dtype=bool)
    stop_mask = np.zeros((batch_size, code_region_len), dtype=bool)
    forced_pad_mask = np.zeros((batch_size, code_region_len), dtype=bool)
    supervised_targets = np.full((batch_size, code_region_len), int(ignore_index), dtype=np.int64)

    for i in range(batch_size):
        k = int(counts_arr[i])
        if (not bool(occ_mask_arr[i])) or k <= 0:
            forced_pad_mask[i, :] = True
            continue

        k = min(k, slot_cap)
        cutoff = k * blk_size
        component_mask[i, :cutoff] = True
        supervised_targets[i, :cutoff] = code_region[i, :cutoff]

        if k < slot_cap:
            stop_mask[i, cutoff] = True
            supervised_targets[i, cutoff] = pad_idx
            if cutoff + 1 < code_region_len:
                forced_pad_mask[i, cutoff + 1:] = True
        # When k == slot_cap: deterministic termination at capacity -> no stop_mask, no forced_pad_mask.

    return CanonicalPST2TargetBatch(
        target_seq=full_targets,
        code_region_targets=code_region,
        supervised_targets=supervised_targets,
        component_mask=component_mask,
        stop_mask=stop_mask,
        forced_pad_mask=forced_pad_mask,
        distinct_counts=counts_arr,
        occupational_loss_mask=occ_mask_arr,
        canonical_codes=tuple(canonical_codes_list),
        dispositions=tuple(dispositions_list),
        slot_capacity=slot_cap,
        block_size=blk_size,
        pad_idx=pad_idx,
        bos_idx=bos_idx,
        eos_idx=eos_idx,
        ignore_index=int(ignore_index),
    )


# ---------------------------------------------------------------------------
# Package E: Canonical PST2 Sequence Loss (PyTorch)
# ---------------------------------------------------------------------------


class CanonicalPST2SequenceLoss(_ModuleBase):
    """Canonical-order teacher-forced sequence loss with explicit boundary stop supervision.

    Implements Package E objective item 1:
    - Applies masked component cross-entropy ONLY on active blocks ``1..k``.
    - Explicitly supervises the stop token (``PAD_IDX``) at block ``k + 1`` position ``0``
      whenever ``1 <= k < nb_blocks``.
    - Masks all subsequent forced padding tokens.
    - Terminates deterministically at capacity ``k == nb_blocks`` (zero stop supervision).
    - Masks occupational loss completely on ``no_signal`` / empty / overflow rows so every
      loss value is finite even when 0 rows in a batch have valid targets.
    """

    def __init__(
        self,
        pad_idx: int = PAD_IDX,
        nb_blocks: int = CANONICAL_PST2_SLOT_CAPACITY,
        block_size: int = CANONICAL_PST2_CODE_WIDTH,
        stop_loss_weight: float = 1.0,
        label_smoothing: float = 0.0,
        debug: bool = False,
    ):
        _require_torch("CanonicalPST2SequenceLoss")
        super().__init__()
        if (
            isinstance(nb_blocks, bool)
            or int(nb_blocks) < 1
            or int(nb_blocks) > HARD_MAX_PREDICTED_CODES
        ):
            raise ValueError(
                f"nb_blocks must be within [1, {HARD_MAX_PREDICTED_CODES}], got {nb_blocks!r}."
            )
        if isinstance(block_size, bool) or int(block_size) < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size!r}.")
        self.pad_idx = int(pad_idx)
        self.nb_blocks = int(nb_blocks)
        self.slot_capacity = int(nb_blocks)
        self.block_size = int(block_size)
        self.stop_loss_weight = float(stop_loss_weight)
        self.label_smoothing = float(label_smoothing)
        self.debug = bool(debug)
        self.last_debug: dict[str, Any] | None = None
        self.last_components: dict[str, Any] = {}

    def _infer_counts_torch(self, code_targets: Tensor) -> Tensor:
        batch_size = int(code_targets.size(0))
        reshaped = code_targets.view(batch_size, self.nb_blocks, self.block_size)
        block_active = reshaped[:, :, 0] != self.pad_idx
        # Count leading active blocks monotonically
        cum_active = torch.cumprod(block_active.long(), dim=1)
        return cum_active.sum(dim=1)

    def forward(
        self,
        yhat: Tensor,
        target: Tensor,
        gold_num_codes: Tensor | None = None,
        occupational_loss_mask: Tensor | None = None,
        return_components: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Any]]:
        code_region_len = self.nb_blocks * self.block_size
        batch_size = int(yhat.size(0))
        vocab_size = int(yhat.size(-1))
        device = yhat.device

        if int(yhat.size(1)) == code_region_len + 1:
            logits = yhat[:, :code_region_len, :]
        elif int(yhat.size(1)) == code_region_len:
            logits = yhat
        else:
            raise ValueError(
                f"Expected yhat sequence dim {code_region_len + 1} or {code_region_len}, "
                f"got {int(yhat.size(1))}."
            )

        if int(target.size(1)) == code_region_len + 2:
            code_targets = target[:, 1:1 + code_region_len].long()
        elif int(target.size(1)) == code_region_len:
            code_targets = target.long()
        else:
            raise ValueError(
                f"Expected target sequence dim {code_region_len + 2} or {code_region_len}, "
                f"got {int(target.size(1))}."
            )

        if gold_num_codes is not None:
            counts = gold_num_codes.to(device=device, dtype=torch.long).clamp(0, self.nb_blocks)
        else:
            counts = self._infer_counts_torch(code_targets)

        if occupational_loss_mask is not None:
            occ_mask = occupational_loss_mask.to(device=device, dtype=torch.bool) & (counts > 0)
        else:
            occ_mask = counts > 0

        positions = torch.arange(code_region_len, device=device, dtype=torch.long).unsqueeze(0)
        cutoff = (counts * self.block_size).unsqueeze(1)

        component_mask = occ_mask.unsqueeze(1) & (positions < cutoff)
        stop_mask = occ_mask.unsqueeze(1) & (counts < self.nb_blocks).unsqueeze(1) & (positions == cutoff)

        # Construct CE targets: real component tokens on component_mask, PAD_IDX on stop_mask.
        ce_targets = torch.where(
            stop_mask,
            torch.full_like(code_targets, self.pad_idx),
            code_targets,
        )

        ce_per_token = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            ce_targets.reshape(-1),
            reduction="none",
            label_smoothing=self.label_smoothing,
        ).view(batch_size, code_region_len)

        comp_count = int(component_mask.sum().item())
        stop_count = int(stop_mask.sum().item())

        zero_with_grad = logits.sum() * 0.0
        if comp_count > 0:
            component_loss = (ce_per_token * component_mask.to(ce_per_token.dtype)).sum() / float(comp_count)
        else:
            component_loss = zero_with_grad

        if stop_count > 0:
            stop_loss = (ce_per_token * stop_mask.to(ce_per_token.dtype)).sum() / float(stop_count)
        else:
            stop_loss = zero_with_grad

        total_loss = component_loss + self.stop_loss_weight * stop_loss

        components = {
            "seq2seq_total": float(total_loss.detach().item()),
            "seq2seq_component": float(component_loss.detach().item()),
            "seq2seq_stop": float(stop_loss.detach().item()),
            "component_tokens": comp_count,
            "stop_tokens": stop_count,
            "valid_rows": int(occ_mask.sum().item()),
            "total_rows": batch_size,
        }
        self.last_components = components

        if return_components:
            return total_loss, components
        return total_loss


# ---------------------------------------------------------------------------
# Legacy Losses (preserved for archived checkpoints & HISCO / v1 parity)
# ---------------------------------------------------------------------------


class OrderInvariantSeq2SeqCrossEntropy(_ModuleBase):
    '''
    seq2seq-style loss function for sequences consisting of
    `nb_blocks` blocks, all of size `block_size`. Note that
    combining this with teacher forcing may lead to undesirable
    behavior where the model learns to condition on the label
    when predicting it, by placing its prediction in a later
    block than the associated label, see discussion in
    https://github.com/christianvedels/OccCANINE/issues/79
    '''
    def __init__(
            self,
            pad_idx: int,
            nb_blocks: int = 5,
            block_size: int = 5,
            push_to_pad_scale_factor: float = 0.05,
            push_to_pad_label_smoothing: float = 0.0,
    ):
        _require_torch("OrderInvariantSeq2SeqCrossEntropy")
        super().__init__()
        if isinstance(nb_blocks, bool) or int(nb_blocks) < 1 or int(nb_blocks) > HARD_MAX_PREDICTED_CODES:
            raise ValueError(
                f"nb_blocks must be within [1, {HARD_MAX_PREDICTED_CODES}], got {nb_blocks!r}."
            )
        if isinstance(block_size, bool) or int(block_size) < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size!r}.")

        self.pad_idx = pad_idx
        self.nb_blocks = int(nb_blocks)
        self.block_size = int(block_size)
        self.push_to_pad_scale_factor = push_to_pad_scale_factor

        # Loss to push towards occupations, and where loss is
        # invariant towards the order of predicted "blocks"
        self.cross_entropy = nn.CrossEntropyLoss(
            ignore_index=pad_idx,
            reduction='none',
        )

        # Loss to push towards padding
        self.padding_cross_entropy = nn.CrossEntropyLoss(
            label_smoothing=push_to_pad_label_smoothing,
        )

        padding_mask = torch.full(
            size=(1, self.nb_blocks * self.block_size),
            fill_value=self.pad_idx,
        )
        # We need to register the mask as a buffer to ensure it
        # is correctly moved to new device when loss module is
        # moved
        self.register_buffer('padding_mask', padding_mask)

    def _push_to_pad(
            self,
            yhat: Tensor, # [BATCH_SIZE, VOCAB, BLOCK_SIZE * NB_BLOCKS]
    ) -> Tensor:
        return self.padding_cross_entropy(
            yhat,
            self.padding_mask.repeat(yhat.size(0), 1), # expand mask to batch size
        )

    def _order_invariant_loss(
            self,
            yhat: Tensor, # [BATCH_SIZE, BLOCK_SIZE * NB_BLOCKS, VOCAB]
            target: Tensor, # [BATCH_SIZE, BLOCK_SIZE * NB_BLOCKS]
    ) -> Tensor:
        losses = []

        for target_block in range(self.nb_blocks):
            start_idx = target_block * self.block_size
            end_idx = start_idx + self.block_size

            if (target[:, start_idx:end_idx] == self.pad_idx).all():
                break # Only padding remains, which we ignore

            block_losses = []

            for candidate_block in range(self.nb_blocks):
                candidate_start_idx = candidate_block * self.block_size
                candidate_end_idx = candidate_start_idx + self.block_size

                block_loss = self.cross_entropy(
                    yhat[:, :, candidate_start_idx:candidate_end_idx],
                    target[:, start_idx:end_idx],
                ).mean(dim=1, keepdim=True)
                block_losses.append(block_loss)

            block_losses = torch.cat(block_losses, dim=1)
            block_loss, _ = block_losses.min(dim=1)
            losses.append(block_loss.mean())

        if not losses:
            return yhat.sum() * 0.0
        return sum(losses) / len(losses) # scale to ensure invariant to number of target blocks

    def forward(
            self,
            yhat: Tensor, # [BATCH_SIZE, BLOCK_SIZE * NB_BLOCKS + 1, VOCAB]
            target: Tensor, # [BATCH_SIZE, BLOCK_SIZE * NB_BLOCKS + 2]
    ) -> Tensor: # pylint: disable=C0116
        yhat = yhat.permute(0, 2, 1)[:, :, :-1] # -> [BATCH_SIZE, VOCAB, BLOCK_SIZE * NB_BLOCKS]
        target = target[:, 1:-1] # ignore initial BOS and final EOS

        order_invariant_loss = self._order_invariant_loss(yhat, target)
        push_to_pad_loss = self._push_to_pad(yhat)

        loss = order_invariant_loss + self.push_to_pad_scale_factor * push_to_pad_loss

        return loss


class BlockOrderInvariantLoss(_ModuleBase):
    '''
    Legacy block order-invariant seq2seq loss (preserved for compatibility).
    Optionally guards the block-2 gate against zero positive weight on
    all-positive batches via ``guard_all_positive_gate=True`` or
    ``gate_pos_weight_min > 0``.
    '''
    def __init__(
            self,
            pad_idx: int,
            nb_blocks: int = 5,
            block_size: int = 5,
            push_to_pad_scale_factor: float = 1.0,
            push_to_pad_label_smoothing: float = 0.0,
            gate_weight: float = 2.0,
            gate_pos_weight_max: float = 20.0,
            gate_pos_weight_min: float = 0.0,
            guard_all_positive_gate: bool = False,
            coverage_penalty_weight: float = 0.0,
            coverage_penalty_eps: float = 1e-6,
            enforce_double_coverage_weight: float = 0.0,
            enforce_double_coverage_eps: float = 1e-6,
            enforce_no_pad_inside_block_weight: float = 0.0,
            debug: bool = False,
    ):
        _require_torch("BlockOrderInvariantLoss")
        super().__init__()
        if isinstance(nb_blocks, bool) or int(nb_blocks) < 1 or int(nb_blocks) > HARD_MAX_PREDICTED_CODES:
            raise ValueError(
                f"nb_blocks must be within [1, {HARD_MAX_PREDICTED_CODES}], got {nb_blocks!r}."
            )
        if isinstance(block_size, bool) or int(block_size) < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size!r}.")

        self.pad_idx = pad_idx
        self.nb_blocks = int(nb_blocks)
        self.block_size = int(block_size)
        self.push_to_pad_scale_factor = push_to_pad_scale_factor
        self.gate_weight = gate_weight
        self.gate_pos_weight_max = gate_pos_weight_max
        self.guard_all_positive_gate = bool(guard_all_positive_gate)
        self.gate_pos_weight_min = (
            max(1.0, float(gate_pos_weight_min))
            if self.guard_all_positive_gate
            else float(gate_pos_weight_min)
        )
        self.coverage_penalty_weight = coverage_penalty_weight
        self.coverage_penalty_eps = coverage_penalty_eps
        self.enforce_double_coverage_weight = enforce_double_coverage_weight
        self.enforce_double_coverage_eps = enforce_double_coverage_eps
        self.enforce_no_pad_inside_block_weight = enforce_no_pad_inside_block_weight
        self.debug = debug
        self.last_debug: dict | None = None

        self.cross_entropy = nn.CrossEntropyLoss(
            ignore_index=pad_idx,
            reduction='none',
        )

        self.padding_cross_entropy = nn.CrossEntropyLoss(
            label_smoothing=push_to_pad_label_smoothing,
            reduction='none',
        )

        padding_mask = torch.full(
            size=(1, self.nb_blocks * self.block_size),
            fill_value=self.pad_idx,
        )
        self.register_buffer('padding_mask', padding_mask)

    def _push_to_pad(
            self,
            yhat: Tensor, # [BATCH_SIZE, VOCAB, BLOCK_SIZE * NB_BLOCKS]
            target_mask: Tensor,
            gold_num_codes: Tensor | None = None,
            return_per_sample: bool = False,
    ) -> Tensor:
        padding_loss = self.padding_cross_entropy(
            yhat,
            self.padding_mask.repeat(yhat.size(0), 1), # expand mask to batch size
        )

        if gold_num_codes is None:
            padding_loss = padding_loss.view(yhat.size(0), self.nb_blocks, self.block_size).mean(dim=2)
            padding_loss[~target_mask] = 0
            per_sample = padding_loss.mean(dim=1)
            return (per_sample.mean(), per_sample) if return_per_sample else per_sample.mean()

        seq_len = self.nb_blocks * self.block_size
        positions = torch.arange(seq_len, device=padding_loss.device).unsqueeze(0)
        cutoff = gold_num_codes.unsqueeze(1) * self.block_size
        weight_mask = (positions >= cutoff).to(padding_loss.dtype)
        gate_pos = self.block_size
        weight_mask[:, gate_pos] = 0

        denom = weight_mask.sum(dim=1).clamp(min=1)
        weighted_loss = (padding_loss * weight_mask).sum(dim=1) / denom
        return (weighted_loss.mean(), weighted_loss) if return_per_sample else weighted_loss.mean()

    def _coverage_penalty(
            self,
            yhat: Tensor, # [BATCH_SIZE, VOCAB, BLOCK_SIZE * NB_BLOCKS]
            gold_num_codes: Tensor,
    ) -> tuple[Tensor, Tensor]:
        block_ids = torch.arange(self.nb_blocks, device=yhat.device).unsqueeze(0)
        required_mask = (block_ids >= 1) & (block_ids < gold_num_codes.unsqueeze(1))
        if required_mask.sum() == 0:
            zeros = torch.zeros(yhat.size(0), device=yhat.device, dtype=yhat.dtype)
            return zeros.mean(), zeros

        log_probs = torch.log_softmax(yhat, dim=1)
        pad_log_probs = log_probs[:, self.pad_idx, :]
        pad_probs = pad_log_probs.exp()
        start_positions = (block_ids * self.block_size).clamp(max=pad_probs.size(1) - 1)
        pad_probs_starts = pad_probs.gather(1, start_positions.expand(yhat.size(0), -1))
        safe_nonpad = (1.0 - pad_probs_starts).clamp(min=self.coverage_penalty_eps)
        penalty = -torch.log(safe_nonpad) * required_mask.to(yhat.dtype)
        denom = required_mask.sum(dim=1).clamp(min=1)
        per_sample = penalty.sum(dim=1) / denom
        return per_sample.mean(), per_sample

    def _order_invariant_loss_debug(
            self,
            yhat: Tensor,
            target: Tensor,
            target_mask: Tensor,
            gold_num_codes: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        losses = []
        if gold_num_codes is None:
            gold_num_codes = (~target_mask).sum(dim=1)

        batch_size = yhat.size(0)
        per_sample_loss = torch.zeros(batch_size, device=yhat.device, dtype=yhat.dtype)
        per_sample_count = torch.zeros(batch_size, device=yhat.device, dtype=yhat.dtype)
        best_idx = torch.full((batch_size, self.nb_blocks), -1, device=yhat.device, dtype=torch.long)
        best_loss = torch.zeros((batch_size, self.nb_blocks), device=yhat.device, dtype=yhat.dtype)
        valid_blocks = torch.zeros((batch_size, self.nb_blocks), device=yhat.device, dtype=torch.bool)

        for target_block in range(self.nb_blocks):
            start_idx = target_block * self.block_size
            end_idx = start_idx + self.block_size
            valid_mask = gold_num_codes > target_block
            if not valid_mask.any():
                continue

            block_losses = []
            for candidate_block in range(self.nb_blocks):
                candidate_start_idx = candidate_block * self.block_size
                candidate_end_idx = candidate_start_idx + self.block_size

                block_loss = self.cross_entropy(
                    yhat[:, :, candidate_start_idx:candidate_end_idx],
                    target[:, start_idx:end_idx],
                ).mean(dim=1, keepdim=True)
                block_losses.append(block_loss)

            block_losses = torch.cat(block_losses, dim=1)
            block_losses[target_mask] = torch.inf

            block_loss, block_idx = block_losses.min(dim=1)
            best_idx[:, target_block] = block_idx
            best_loss[:, target_block] = block_loss
            valid_blocks[:, target_block] = valid_mask

            per_sample_loss[valid_mask] += block_loss[valid_mask]
            per_sample_count[valid_mask] += 1
            losses.append(block_loss[valid_mask].mean())

        per_sample_loss = per_sample_loss / per_sample_count.clamp(min=1)
        mean_loss = (sum(losses) / len(losses)) if losses else (yhat.sum() * 0.0)
        return mean_loss, per_sample_loss, best_idx, best_loss, valid_blocks

    def _order_invariant_loss(
            self,
            yhat: Tensor,
            target: Tensor,
            target_mask: Tensor,
            gold_num_codes: Tensor | None = None,
    ) -> Tensor:
        losses = []
        if gold_num_codes is None:
            gold_num_codes = (~target_mask).sum(dim=1)

        for target_block in range(self.nb_blocks):
            start_idx = target_block * self.block_size
            end_idx = start_idx + self.block_size
            valid_mask = gold_num_codes > target_block
            if not valid_mask.any():
                continue

            block_losses = []

            for candidate_block in range(self.nb_blocks):
                candidate_start_idx = candidate_block * self.block_size
                candidate_end_idx = candidate_start_idx + self.block_size

                block_loss = self.cross_entropy(
                    yhat[:, :, candidate_start_idx:candidate_end_idx],
                    target[:, start_idx:end_idx],
                ).mean(dim=1, keepdim=True)
                block_losses.append(block_loss)

            block_losses = torch.cat(block_losses, dim=1)
            block_losses[target_mask] = torch.inf

            block_loss, _ = block_losses.min(dim=1)
            losses.append(block_loss[valid_mask].mean())

        if not losses:
            return yhat.sum() * 0.0
        return sum(losses) / len(losses)

    def _get_target_mask(
            self,
            target: Tensor,
    ) -> Tensor:
        num_target_blocks = torch.argmax((target == self.pad_idx).long(), dim=1) // self.block_size
        num_target_blocks[num_target_blocks == 0] = self.nb_blocks
        arrangement = torch.arange(self.nb_blocks).expand(len(target), -1).to(self.padding_mask.device)
        target_mask = arrangement >= num_target_blocks.unsqueeze(1)
        return target_mask

    def _get_target_mask_from_gold(
            self,
            gold_num_codes: Tensor,
    ) -> Tensor:
        gold_num_codes = gold_num_codes.clamp(min=1, max=self.nb_blocks)
        arrangement = torch.arange(self.nb_blocks, device=gold_num_codes.device).expand(len(gold_num_codes), -1)
        target_mask = arrangement >= gold_num_codes.unsqueeze(1)
        return target_mask

    def forward(
            self,
            yhat: Tensor,
            target: Tensor,
            gold_num_codes: Tensor | None = None,
    ) -> Tensor: # pylint: disable=C0116
        yhat = yhat.permute(0, 2, 1)[:, :, :-1]
        target = target[:, 1:-1]

        target_mask = self._get_target_mask(target) if gold_num_codes is None else self._get_target_mask_from_gold(gold_num_codes)

        if self.debug:
            order_invariant_loss, per_sample_order, best_idx, best_loss, valid_blocks = self._order_invariant_loss_debug(
                yhat,
                target,
                target_mask,
                gold_num_codes=gold_num_codes,
            )
            push_to_pad_loss, per_sample_push = self._push_to_pad(
                yhat,
                target_mask,
                gold_num_codes=gold_num_codes,
                return_per_sample=True,
            )
        else:
            order_invariant_loss = self._order_invariant_loss(yhat, target, target_mask, gold_num_codes=gold_num_codes)
            push_to_pad_loss = self._push_to_pad(yhat, target_mask, gold_num_codes=gold_num_codes)

        gate_loss = 0.0
        per_sample_gate = None
        if gold_num_codes is not None:
            gate_pos = self.block_size
            gate_logits = yhat[:, :, gate_pos]
            gate_target = target[:, gate_pos]
            gate_ce = nn.CrossEntropyLoss(reduction='none')(gate_logits, gate_target)
            pos_mask = gold_num_codes >= 2
            neg_mask = gold_num_codes == 1
            n_pos = pos_mask.sum().clamp(min=1)
            n_neg = neg_mask.sum()
            ratio = (n_neg / n_pos)
            if self.gate_pos_weight_min > 0.0:
                pos_weight = ratio.clamp(min=self.gate_pos_weight_min, max=self.gate_pos_weight_max).to(gate_ce.dtype)
            else:
                pos_weight = ratio.clamp(max=self.gate_pos_weight_max).to(gate_ce.dtype)
            weights = torch.ones_like(gate_ce)
            weights[pos_mask] = self.gate_weight * pos_weight
            weights[neg_mask] = self.gate_weight
            per_sample_gate = gate_ce * weights
            if not torch.isfinite(per_sample_gate).all():
                per_sample_gate = torch.nan_to_num(per_sample_gate, nan=0.0, posinf=0.0, neginf=0.0)
            gate_loss = per_sample_gate.mean()

        coverage_loss = 0.0
        per_sample_coverage = None
        if gold_num_codes is not None and self.coverage_penalty_weight > 0:
            coverage_loss, per_sample_coverage = self._coverage_penalty(yhat, gold_num_codes)
            if per_sample_coverage is not None and not torch.isfinite(per_sample_coverage).all():
                per_sample_coverage = torch.nan_to_num(per_sample_coverage, nan=0.0, posinf=0.0, neginf=0.0)
                coverage_loss = per_sample_coverage.mean()

        double_coverage_loss = 0.0
        per_sample_double_coverage = None
        if gold_num_codes is not None and self.enforce_double_coverage_weight > 0:
            block2_start = self.block_size
            log_probs = torch.log_softmax(yhat, dim=1)
            pad_log_prob = log_probs[:, self.pad_idx, block2_start]
            pad_prob = pad_log_prob.exp()
            penalty = -torch.log((1.0 - pad_prob).clamp(min=self.enforce_double_coverage_eps))
            doubles = gold_num_codes >= 2
            per_sample_double_coverage = torch.zeros_like(penalty)
            per_sample_double_coverage[doubles] = penalty[doubles]
            if not torch.isfinite(per_sample_double_coverage).all():
                per_sample_double_coverage = torch.nan_to_num(
                    per_sample_double_coverage,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
            denom = doubles.sum().clamp(min=1)
            double_coverage_loss = per_sample_double_coverage.sum() / denom

        no_pad_inside_block_loss = 0.0
        per_sample_no_pad_inside_block = None
        if gold_num_codes is not None and self.enforce_no_pad_inside_block_weight > 0:
            block2_start = self.block_size
            block2_end = block2_start + self.block_size
            log_probs = torch.log_softmax(yhat, dim=1)
            pad_probs_block2 = log_probs[:, self.pad_idx, block2_start:block2_end].exp()
            penalties = -torch.log((1.0 - pad_probs_block2).clamp(min=self.enforce_double_coverage_eps))
            doubles = gold_num_codes >= 2
            per_sample_no_pad_inside_block = torch.zeros(yhat.size(0), device=yhat.device, dtype=penalties.dtype)
            if doubles.any():
                per_sample_no_pad_inside_block[doubles] = penalties[doubles].mean(dim=1)
            denom = doubles.sum().clamp(min=1)
            no_pad_inside_block_loss = per_sample_no_pad_inside_block.sum() / denom

        loss = (
            order_invariant_loss
            + self.push_to_pad_scale_factor * push_to_pad_loss
            + gate_loss
            + self.coverage_penalty_weight * coverage_loss
            + self.enforce_double_coverage_weight * double_coverage_loss
            + self.enforce_no_pad_inside_block_weight * no_pad_inside_block_loss
        )

        if self.debug:
            self.last_debug = {
                "order_invariant_loss": order_invariant_loss.detach(),
                "order_invariant_per_sample": per_sample_order.detach(),
                "push_to_pad_loss": push_to_pad_loss.detach(),
                "push_to_pad_per_sample": per_sample_push.detach(),
                "gate_loss": torch.tensor(gate_loss).detach() if isinstance(gate_loss, float) else gate_loss.detach(),
                "gate_loss_per_sample": None if per_sample_gate is None else per_sample_gate.detach(),
                "coverage_loss": torch.tensor(coverage_loss).detach() if isinstance(coverage_loss, float) else coverage_loss.detach(),
                "coverage_loss_per_sample": None if per_sample_coverage is None else per_sample_coverage.detach(),
                "double_coverage_loss": torch.tensor(double_coverage_loss).detach() if isinstance(double_coverage_loss, float) else double_coverage_loss.detach(),
                "double_coverage_loss_per_sample": None if per_sample_double_coverage is None else per_sample_double_coverage.detach(),
                "no_pad_inside_block_loss": torch.tensor(no_pad_inside_block_loss).detach() if isinstance(no_pad_inside_block_loss, float) else no_pad_inside_block_loss.detach(),
                "no_pad_inside_block_loss_per_sample": None if per_sample_no_pad_inside_block is None else per_sample_no_pad_inside_block.detach(),
                "matching_best_idx": best_idx.detach(),
                "matching_best_loss": best_loss.detach(),
                "matching_valid_blocks": valid_blocks.detach(),
            }

        return loss
