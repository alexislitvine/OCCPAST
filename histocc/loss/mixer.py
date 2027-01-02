"""Mixed loss modules and encoder gradient contribution diagnostics (Package E + N4 + E2).

Preserves legacy ``LossMixer`` unchanged for archived checkpoints and adds:
- ``PST2MixerLoss``: combines masked flat multi-label BCE, canonical PST2 sequence
  CE + explicit boundary stop loss (``CanonicalPST2SequenceLoss``), optional E2
  distinct-code count loss, and optional N4 masked binary abstention loss.
- ``measure_encoder_grad_contributions``: measures per-loss-component L2 gradient
  norms and relative shares on the shared CANINE encoder without mutating ``.grad``.
- ``normalize_grad_contribution_shares``: pure-Python normalization helper.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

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

from ..input_profiles import HARD_MAX_PREDICTED_CODES
from .order_invariant import CanonicalPST2SequenceLoss

_ModuleBase = nn.Module if _HAS_TORCH else object


def _require_torch(feature: str) -> None:
    if not _HAS_TORCH:
        raise ImportError(f"PyTorch is required for {feature}, but 'torch' is not installed.")


def normalize_grad_contribution_shares(
    grad_norms: Mapping[str, float],
) -> dict[str, float]:
    """Normalize non-negative gradient L2 norms into relative contribution shares summing to 1.0."""
    cleaned: dict[str, float] = {}
    total = 0.0
    for name, val in grad_norms.items():
        v = float(val)
        if not math.isfinite(v) or v < 0.0:
            v = 0.0
        cleaned[str(name)] = v
        total += v

    if total <= 0.0:
        return {name: 0.0 for name in cleaned}
    return {name: val / total for name, val in cleaned.items()}


def _resolve_encoder_parameters(
    model: Any,
    encoder_params: Sequence[Any] | None = None,
) -> list[Any]:
    if encoder_params is not None:
        return [p for p in encoder_params if getattr(p, "requires_grad", False)]
    unwrapped = getattr(model, "module", model)
    encoder = getattr(unwrapped, "encoder", None)
    if encoder is None:
        encoder = getattr(unwrapped, "basemodel", unwrapped)
    return [p for p in encoder.parameters() if p.requires_grad]


def measure_encoder_grad_contributions(
    model: Any,
    component_losses: Mapping[str, Tensor | None],
    *,
    encoder_params: Sequence[Any] | None = None,
    retain_graph: bool = True,
) -> dict[str, Any]:
    """Measure each loss component's L2 gradient norm & share on the shared encoder.

    Uses ``torch.autograd.grad(..., retain_graph=True, allow_unused=True)`` so
    existing ``param.grad`` buffers on ``model`` are NOT mutated.
    """
    _require_torch("measure_encoder_grad_contributions")
    params = _resolve_encoder_parameters(model, encoder_params=encoder_params)
    grad_norms: dict[str, float] = {}
    flat_vecs: dict[str, Tensor] = {}

    if not params:
        return {
            "grad_norms": {str(k): 0.0 for k in component_losses},
            "grad_shares": {str(k): 0.0 for k in component_losses},
            "total_grad_norm_sum": 0.0,
            "seq2seq_flat_cosine": None,
        }

    items = list(component_losses.items())
    for idx, (name, loss_tensor) in enumerate(items):
        key = str(name)
        if loss_tensor is None or not isinstance(loss_tensor, torch.Tensor) or not loss_tensor.requires_grad:
            grad_norms[key] = 0.0
            continue

        keep_graph = retain_graph or (idx < len(items) - 1)
        grads = torch.autograd.grad(
            loss_tensor,
            params,
            retain_graph=keep_graph,
            allow_unused=True,
            create_graph=False,
        )
        sq_norm = 0.0
        parts: list[Tensor] = []
        for p, g in zip(params, grads):
            if g is None:
                parts.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
            else:
                g_f = g.detach().float()
                sq_norm += float(g_f.pow(2).sum().item())
                parts.append(g_f.reshape(-1))
        norm_val = math.sqrt(sq_norm) if math.isfinite(sq_norm) and sq_norm >= 0.0 else 0.0
        grad_norms[key] = norm_val
        if key in {"seq2seq", "flat"} and norm_val > 0.0:
            flat_vecs[key] = torch.cat(parts, dim=0)

    shares = normalize_grad_contribution_shares(grad_norms)
    total_norm_sum = sum(grad_norms.values())

    cosine_val: float | None = None
    if "seq2seq" in flat_vecs and "flat" in flat_vecs:
        v1 = flat_vecs["seq2seq"]
        v2 = flat_vecs["flat"]
        denom = float(v1.norm().item() * v2.norm().item())
        if denom > 0.0:
            cosine_val = float(torch.dot(v1, v2).item() / denom)

    return {
        "grad_norms": grad_norms,
        "grad_shares": shares,
        "total_grad_norm_sum": total_norm_sum,
        "seq2seq_flat_cosine": cosine_val,
    }


class LossMixer(_ModuleBase):
    """Legacy mixer loss preserved unchanged for archived checkpoints & HISCO/v1."""

    def __init__(
            self,
            loss_fn_seq2seq: nn.Module,
            loss_fn_linear: nn.Module,
            seq2seq_weight: float = 0.5,
    ):
        _require_torch("LossMixer")
        super().__init__()

        self.loss_fn_seq2seq = loss_fn_seq2seq
        self.loss_fn_linear = loss_fn_linear

        self.seq2seq_weight = seq2seq_weight

    def forward(
            self,
            out_seq2seq: Tensor, # [BATCH_SIZE, BLOCK_SIZE * NB_BLOCKS + 1, VOCAB]
            out_linear: Tensor, # [BATCH_SIZE, TOTAL_NUM_CODES]
            target_seq2seq: Tensor, # [BATCH_SIZE, BLOCK_SIZE * NB_BLOCKS + 2]
            target_linear: Tensor, # [BATCH_SIZE, TOTAL_NUM_CODES]
            gold_num_codes: Tensor | None = None,
    ) -> Tensor:
        loss_seq2seq = self.loss_fn_seq2seq(out_seq2seq, target_seq2seq, gold_num_codes=gold_num_codes)
        loss_linear = self.loss_fn_linear(out_linear, target_linear)

        loss = self.seq2seq_weight * loss_seq2seq + (1 - self.seq2seq_weight) * loss_linear

        return loss


class PST2MixerLoss(_ModuleBase):
    """Package E + E2 + N4 combined loss for PST2 v2 training.

    Combines:
    1. Masked flat multi-label BCE over distinct valid codes (``occupational_loss_mask``).
    2. Canonical PST2 sequence loss with explicit stop supervision (``CanonicalPST2SequenceLoss``).
    3. Optional E2 distinct-code count CE loss (``count_loss_weight > 0`` & ``count_logits``).
    4. Optional N4 masked binary abstention BCE loss (``abstention_loss_weight > 0`` &
       ``abstention_logits``, supervised ONLY where ``abstention_target >= 0``).

    Guarantees finite scalar losses with valid autograd graphs even when 0 rows in
    a batch have valid occupational or abstention supervision.
    """

    def __init__(
        self,
        loss_fn_seq2seq: CanonicalPST2SequenceLoss | nn.Module | None = None,
        loss_fn_linear: nn.Module | None = None,
        *,
        seq2seq_weight: float = 0.1,
        flat_weight: float | None = None,
        count_loss_weight: float = 0.0,
        abstention_loss_weight: float = 0.0,
        abstention_pos_weight: float | None = None,
        nb_blocks: int = 5,
        block_size: int = 9,
        pad_idx: int = 1,
        stop_loss_weight: float = 1.0,
    ):
        _require_torch("PST2MixerLoss")
        super().__init__()

        if (
            isinstance(nb_blocks, bool)
            or int(nb_blocks) < 1
            or int(nb_blocks) > HARD_MAX_PREDICTED_CODES
        ):
            raise ValueError(
                f"PST2MixerLoss nb_blocks must be within [1, {HARD_MAX_PREDICTED_CODES}], got {nb_blocks!r}."
            )
        if loss_fn_seq2seq is not None and hasattr(loss_fn_seq2seq, "nb_blocks"):
            seq_nb = int(getattr(loss_fn_seq2seq, "nb_blocks"))
            if seq_nb < 1 or seq_nb > HARD_MAX_PREDICTED_CODES:
                raise ValueError(
                    f"PST2MixerLoss loss_fn_seq2seq.nb_blocks must be within "
                    f"[1, {HARD_MAX_PREDICTED_CODES}], got {seq_nb}."
                )

        self.loss_fn_seq2seq = (
            loss_fn_seq2seq
            if loss_fn_seq2seq is not None
            else CanonicalPST2SequenceLoss(
                pad_idx=pad_idx,
                nb_blocks=nb_blocks,
                block_size=block_size,
                stop_loss_weight=stop_loss_weight,
            )
        )
        self.loss_fn_linear = (
            loss_fn_linear
            if loss_fn_linear is not None
            else nn.BCEWithLogitsLoss(reduction="none")
        )
        self.seq2seq_weight = float(seq2seq_weight)
        self.flat_weight = float(1.0 - self.seq2seq_weight) if flat_weight is None else float(flat_weight)
        self.count_loss_weight = float(count_loss_weight)
        self.abstention_loss_weight = float(abstention_loss_weight)
        self.abstention_pos_weight = (
            None if abstention_pos_weight is None else float(abstention_pos_weight)
        )
        self.last_components: dict[str, Any] = {}

    def _compute_masked_flat_loss(
        self,
        out_linear: Tensor,
        target_linear: Tensor,
        occ_mask: Tensor | None,
    ) -> tuple[Tensor, int]:
        per_elem = F.binary_cross_entropy_with_logits(
            out_linear,
            target_linear.to(dtype=out_linear.dtype),
            reduction="none",
        )
        per_row = per_elem.mean(dim=-1)
        if occ_mask is None:
            return per_row.mean(), int(out_linear.size(0))

        mask_bool = occ_mask.to(device=out_linear.device, dtype=torch.bool)
        valid_rows = int(mask_bool.sum().item())
        if valid_rows == 0:
            return out_linear.sum() * 0.0, 0
        masked_loss = (per_row * mask_bool.to(per_row.dtype)).sum() / float(valid_rows)
        return masked_loss, valid_rows

    def _compute_masked_count_loss(
        self,
        count_logits: Tensor | None,
        gold_num_codes: Tensor | None,
        occ_mask: Tensor | None,
    ) -> tuple[Tensor, int]:
        if count_logits is None or gold_num_codes is None or self.count_loss_weight <= 0.0:
            zero = (
                count_logits.sum() * 0.0
                if count_logits is not None
                else torch.tensor(0.0)
            )
            return zero, 0

        num_classes = int(count_logits.size(-1))
        targets = gold_num_codes.to(device=count_logits.device, dtype=torch.long).clamp(0, num_classes - 1)
        per_row = F.cross_entropy(count_logits, targets, reduction="none")
        if occ_mask is None:
            return per_row.mean(), int(count_logits.size(0))

        mask_bool = occ_mask.to(device=count_logits.device, dtype=torch.bool)
        valid_rows = int(mask_bool.sum().item())
        if valid_rows == 0:
            return count_logits.sum() * 0.0, 0
        return (per_row * mask_bool.to(per_row.dtype)).sum() / float(valid_rows), valid_rows

    def _compute_masked_abstention_loss(
        self,
        abstention_logits: Tensor | None,
        abstention_target: Tensor | None,
    ) -> tuple[Tensor, int]:
        if abstention_logits is None or abstention_target is None or self.abstention_loss_weight <= 0.0:
            zero = (
                abstention_logits.sum() * 0.0
                if abstention_logits is not None
                else torch.tensor(0.0)
            )
            return zero, 0

        logits_1d = abstention_logits.reshape(-1)
        targets_1d = abstention_target.to(device=logits_1d.device).reshape(-1)
        valid_mask = targets_1d >= 0
        valid_rows = int(valid_mask.sum().item())
        if valid_rows == 0:
            return logits_1d.sum() * 0.0, 0

        safe_targets = targets_1d.clamp(min=0, max=1).to(dtype=logits_1d.dtype)
        pos_weight_t = (
            torch.tensor(self.abstention_pos_weight, device=logits_1d.device, dtype=logits_1d.dtype)
            if self.abstention_pos_weight is not None
            else None
        )
        per_row = F.binary_cross_entropy_with_logits(
            logits_1d,
            safe_targets,
            reduction="none",
            pos_weight=pos_weight_t,
        )
        return (per_row * valid_mask.to(per_row.dtype)).sum() / float(valid_rows), valid_rows

    def forward(
        self,
        out_seq2seq: Tensor,
        out_linear: Tensor,
        target_seq2seq: Tensor,
        target_linear: Tensor,
        gold_num_codes: Tensor | None = None,
        occupational_loss_mask: Tensor | None = None,
        count_logits: Tensor | None = None,
        abstention_logits: Tensor | None = None,
        abstention_target: Tensor | None = None,
        return_components: bool = False,
        return_weighted_tensors: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Any]]:
        device = out_seq2seq.device
        batch_size = int(out_seq2seq.size(0))

        # Resolve effective occupational mask (rows with gold_num_codes == 0 are never supervised)
        eff_occ_mask: Tensor | None = None
        if occupational_loss_mask is not None:
            eff_occ_mask = occupational_loss_mask.to(device=device, dtype=torch.bool)
            if gold_num_codes is not None:
                eff_occ_mask = eff_occ_mask & (gold_num_codes.to(device=device) > 0)
        elif gold_num_codes is not None:
            eff_occ_mask = gold_num_codes.to(device=device) > 0

        # 1. Canonical sequence loss (active blocks + explicit stop + masked forced pad)
        if isinstance(self.loss_fn_seq2seq, CanonicalPST2SequenceLoss):
            loss_seq2seq, seq_comps = self.loss_fn_seq2seq(
                out_seq2seq,
                target_seq2seq,
                gold_num_codes=gold_num_codes,
                occupational_loss_mask=eff_occ_mask,
                return_components=True,
            )
        else:
            # The historical objective has no occupational mask argument.
            # Exclude routed rows before its padding and gate reductions.
            keep = eff_occ_mask if eff_occ_mask is not None else slice(None)
            if eff_occ_mask is not None and not eff_occ_mask.any():
                loss_seq2seq = out_seq2seq.sum() * 0.0
            else:
                loss_seq2seq = self.loss_fn_seq2seq(
                    out_seq2seq[keep], target_seq2seq[keep],
                    gold_num_codes=gold_num_codes[keep] if gold_num_codes is not None else None,
                )
            seq_comps = {}

        # 2. Masked flat multi-label BCE
        loss_flat, valid_occ_rows = self._compute_masked_flat_loss(
            out_linear,
            target_linear,
            eff_occ_mask,
        )

        # 3. Optional E2 distinct-count loss
        loss_count, valid_count_rows = self._compute_masked_count_loss(
            count_logits,
            gold_num_codes,
            eff_occ_mask,
        )
        if loss_count.device != device:
            loss_count = loss_count.to(device=device, dtype=loss_seq2seq.dtype)

        # 4. Optional N4 masked binary abstention loss
        loss_abstention, valid_abs_rows = self._compute_masked_abstention_loss(
            abstention_logits,
            abstention_target,
        )
        if loss_abstention.device != device:
            loss_abstention = loss_abstention.to(device=device, dtype=loss_seq2seq.dtype)

        weighted_seq2seq = self.seq2seq_weight * loss_seq2seq
        weighted_flat = self.flat_weight * loss_flat
        weighted_count = self.count_loss_weight * loss_count if (count_logits is not None and self.count_loss_weight > 0.0) else (out_linear.sum() * 0.0)
        weighted_abstention = self.abstention_loss_weight * loss_abstention if (abstention_logits is not None and self.abstention_loss_weight > 0.0) else (out_linear.sum() * 0.0)

        total_loss = weighted_seq2seq + weighted_flat + weighted_count + weighted_abstention

        components: dict[str, Any] = {
            "total": float(total_loss.detach().item()),
            "seq2seq": float(loss_seq2seq.detach().item()),
            "seq2seq_component": float(seq_comps.get("seq2seq_component", float(loss_seq2seq.detach().item()))),
            "seq2seq_stop": float(seq_comps.get("seq2seq_stop", 0.0)),
            "flat": float(loss_flat.detach().item()),
            "count": float(loss_count.detach().item()) if (count_logits is not None and self.count_loss_weight > 0.0) else 0.0,
            "abstention": float(loss_abstention.detach().item()) if (abstention_logits is not None and self.abstention_loss_weight > 0.0) else 0.0,
            "weighted_seq2seq": float(weighted_seq2seq.detach().item()),
            "weighted_flat": float(weighted_flat.detach().item()),
            "weighted_count": float(weighted_count.detach().item()),
            "weighted_abstention": float(weighted_abstention.detach().item()),
            "valid_occupational_rows": valid_occ_rows,
            "valid_count_rows": valid_count_rows,
            "valid_abstention_rows": valid_abs_rows,
            "total_rows": batch_size,
            "component_tokens": int(seq_comps.get("component_tokens", 0)),
            "stop_tokens": int(seq_comps.get("stop_tokens", 0)),
        }
        self.last_components = components

        if return_weighted_tensors:
            weighted_tensors: dict[str, Tensor] = {
                "seq2seq": weighted_seq2seq,
                "flat": weighted_flat,
            }
            if count_logits is not None and self.count_loss_weight > 0.0:
                weighted_tensors["count"] = weighted_count
            if abstention_logits is not None and self.abstention_loss_weight > 0.0:
                weighted_tensors["abstention"] = weighted_abstention
            return total_loss, {**components, "weighted_tensors": weighted_tensors}

        if return_components:
            return total_loss, components
        return total_loss
