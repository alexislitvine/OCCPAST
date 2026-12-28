"""Masked multi-label BCE loss for OCCMOD (5 independent heads, 28 sigmoid logits).

Pure-Python + NumPy implementation with optional PyTorch ``nn.Module`` wrapper.
Key guarantees:
- Unannotated rows/cells (``target_mask == 0`` or ``occmod_annotated == False``)
  contribute strictly zero loss and zero gradient regardless of logits or dummy targets.
- Fully annotated empty ("no modifier") rows remain active negative supervision.
- Within-dimension multi-label targets (multiple active leaves inside one dimension)
  are supervised independently via sigmoid BCE (never softmax).
- All-unannotated batches return finite ``0.0`` (with valid autograd graph in PyTorch
  so DDP backward never hangs).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch
    from torch import nn, Tensor
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python environment without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False

from .schema import (
    OCCMOD_DIMENSIONS,
    OCCMOD_DIMENSION_LEAF_COUNTS,
    OCCMOD_TOTAL_LEAVES,
)

_ModuleBase = nn.Module if _HAS_TORCH else object
_VALID_POS_WEIGHT_MODES = frozenset({"none", "sqrt_inv_freq", "inv_freq"})
_VALID_AGGREGATIONS = frozenset({"mean_leaf", "mean_dim"})


def _default_dimension_slices() -> dict[str, tuple[int, int]]:
    slices: dict[str, tuple[int, int]] = {}
    start = 0
    for dim in OCCMOD_DIMENSIONS:
        end = start + OCCMOD_DIMENSION_LEAF_COUNTS[dim]
        slices[dim] = (start, end)
        start = end
    return slices


DEFAULT_DIMENSION_SLICES = _default_dimension_slices()


def _resolve_dimension_weights(
    dimension_weights: Mapping[str, float] | Sequence[float] | None,
) -> dict[str, float]:
    if dimension_weights is None:
        return {dim: 1.0 for dim in OCCMOD_DIMENSIONS}
    if isinstance(dimension_weights, Mapping):
        weights: dict[str, float] = {}
        for dim in OCCMOD_DIMENSIONS:
            raw = dimension_weights.get(dim, dimension_weights.get(dim.lower(), 1.0))
            val = float(raw)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Dimension weight for {dim!r} must be finite and >= 0, got {raw!r}.")
            weights[dim] = val
        return weights
    vals = [float(v) for v in dimension_weights]
    if len(vals) != len(OCCMOD_DIMENSIONS):
        raise ValueError(
            f"dimension_weights sequence must have length {len(OCCMOD_DIMENSIONS)} "
            f"in order {OCCMOD_DIMENSIONS}, got {len(vals)}."
        )
    for dim, val in zip(OCCMOD_DIMENSIONS, vals):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Dimension weight for {dim!r} must be finite and >= 0, got {val!r}.")
    return dict(zip(OCCMOD_DIMENSIONS, vals))


def _resolve_effective_mask_numpy(
    target_mask: np.ndarray,
    occmod_annotated: np.ndarray | None,
    num_rows: int,
    num_leaves: int,
) -> tuple[np.ndarray, int, int]:
    mask = (np.asarray(target_mask, dtype=np.float64) > 0.0)
    if mask.shape != (num_rows, num_leaves):
        raise ValueError(
            f"target_mask must have shape ({num_rows}, {num_leaves}), got {mask.shape}."
        )
    if occmod_annotated is not None:
        ann = np.asarray(occmod_annotated, dtype=bool)
        if ann.shape != (num_rows,):
            raise ValueError(
                f"occmod_annotated must have shape ({num_rows},), got {ann.shape}."
            )
        mask = mask & ann[:, None]
    row_has_any = np.any(mask, axis=1)
    annotated_rows = int(np.sum(row_has_any))
    unannotated_rows = int(num_rows - annotated_rows)
    return mask, annotated_rows, unannotated_rows


def compute_occmod_pos_weights(
    targets: np.ndarray,
    target_mask: np.ndarray,
    *,
    occmod_annotated: np.ndarray | None = None,
    mode: str = "none",
    max_pos_weight: float = 20.0,
) -> np.ndarray:
    """Compute per-leaf positive-class BCE weights strictly from masked-in entries."""
    norm_mode = str(mode).strip().lower()
    if norm_mode not in _VALID_POS_WEIGHT_MODES:
        raise ValueError(
            f"Unsupported pos_weight mode {mode!r}; expected one of {sorted(_VALID_POS_WEIGHT_MODES)}."
        )
    max_pw = float(max_pos_weight)
    if not math.isfinite(max_pw) or max_pw < 1.0:
        raise ValueError(f"max_pos_weight must be finite and >= 1.0, got {max_pos_weight!r}.")

    y = np.asarray(targets, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError(f"targets must be 2D [N, {OCCMOD_TOTAL_LEAVES}], got shape {y.shape}.")
    num_rows, num_leaves = y.shape
    if norm_mode == "none":
        return np.ones(num_leaves, dtype=np.float32)

    eff_mask, _, _ = _resolve_effective_mask_numpy(target_mask, occmod_annotated, num_rows, num_leaves)
    weights = np.ones(num_leaves, dtype=np.float64)
    for j in range(num_leaves):
        col_mask = eff_mask[:, j]
        if not np.any(col_mask):
            continue
        col_y = y[col_mask, j]
        pos = float(np.sum(col_y > 0.5))
        neg = float(np.sum(col_y <= 0.5))
        if pos <= 0.0 or neg <= 0.0:
            weights[j] = 1.0
            continue
        ratio = neg / pos
        raw_w = math.sqrt(ratio) if norm_mode == "sqrt_inv_freq" else ratio
        weights[j] = min(max(raw_w, 1.0), max_pw)
    return weights.astype(np.float32)


def _stable_bce_with_logits_numpy(
    logits: np.ndarray,
    targets: np.ndarray,
    pos_weight: np.ndarray,
) -> np.ndarray:
    abs_x = np.abs(logits)
    log_term = np.log1p(np.exp(-abs_x))
    sp_neg = np.maximum(-logits, 0.0) + log_term  # log(1 + exp(-x))
    sp_pos = np.maximum(logits, 0.0) + log_term   # log(1 + exp(x))
    return pos_weight[None, :] * targets * sp_neg + (1.0 - targets) * sp_pos


def compute_masked_multilabel_bce_numpy(
    logits: np.ndarray,
    targets: np.ndarray,
    target_mask: np.ndarray,
    *,
    occmod_annotated: np.ndarray | None = None,
    pos_weight: np.ndarray | Sequence[float] | None = None,
    dimension_slices: Mapping[str, tuple[int, int]] | None = None,
    dimension_weights: Mapping[str, float] | Sequence[float] | None = None,
    aggregation: str = "mean_leaf",
) -> dict[str, Any]:
    """Compute exact masked multi-label BCE loss and per-dimension diagnostics in NumPy."""
    agg = str(aggregation).strip().lower()
    if agg not in _VALID_AGGREGATIONS:
        raise ValueError(
            f"Unsupported aggregation {aggregation!r}; expected one of {sorted(_VALID_AGGREGATIONS)}."
        )

    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if x.ndim != 2 or y.shape != x.shape:
        raise ValueError(f"logits and targets must share 2D shape [B, C], got {x.shape} and {y.shape}.")
    num_rows, num_leaves = x.shape

    slices = dict(DEFAULT_DIMENSION_SLICES if dimension_slices is None else dimension_slices)
    dim_w = _resolve_dimension_weights(dimension_weights)
    eff_mask, annotated_rows, unannotated_rows = _resolve_effective_mask_numpy(
        target_mask, occmod_annotated, num_rows, num_leaves
    )

    if pos_weight is None:
        pw = np.ones(num_leaves, dtype=np.float64)
    else:
        pw = np.asarray(pos_weight, dtype=np.float64)
        if pw.shape != (num_leaves,):
            raise ValueError(f"pos_weight must have shape ({num_leaves},), got {pw.shape}.")

    # Zero out masked entries BEFORE multiplying so extreme unannotated logits/targets
    # never propagate NaN/Inf into the masked loss.
    safe_x = np.where(eff_mask, x, 0.0)
    safe_y = np.where(eff_mask, y, 0.0)
    bce = _stable_bce_with_logits_numpy(safe_x, safe_y, pw)
    bce_masked = np.where(eff_mask, bce, 0.0)

    per_dim_loss: dict[str, float | None] = {}
    per_dim_sum: dict[str, float] = {}
    per_dim_sup: dict[str, int] = {}
    total_sup = int(np.sum(eff_mask))

    for dim, (start, end) in slices.items():
        dim_mask = eff_mask[:, start:end]
        sup_d = int(np.sum(dim_mask))
        sum_d = float(np.sum(bce_masked[:, start:end]))
        per_dim_sup[dim] = sup_d
        per_dim_sum[dim] = sum_d
        per_dim_loss[dim] = (sum_d / float(sup_d)) if sup_d > 0 else None

    if total_sup == 0:
        return {
            "loss": 0.0,
            "loss_sum": 0.0,
            "loss_denom": 0.0,
            "per_dimension_loss": per_dim_loss,
            "per_dimension_loss_sum": per_dim_sum,
            "per_dimension_supervised_elements": per_dim_sup,
            "supervised_elements": 0,
            "annotated_rows": annotated_rows,
            "unannotated_rows": unannotated_rows,
            "zero_supervised_batch": True,
        }

    if agg == "mean_leaf":
        weighted_sum = 0.0
        weighted_denom = 0.0
        for dim, (start, end) in slices.items():
            w = dim_w.get(dim, 1.0)
            weighted_sum += w * per_dim_sum[dim]
            weighted_denom += w * float(per_dim_sup[dim])
        loss_val = (weighted_sum / weighted_denom) if weighted_denom > 0.0 else 0.0
    else:
        weighted_dim_sum = 0.0
        active_w_sum = 0.0
        for dim in slices:
            if per_dim_sup[dim] > 0 and per_dim_loss[dim] is not None:
                w = dim_w.get(dim, 1.0)
                weighted_dim_sum += w * float(per_dim_loss[dim])
                active_w_sum += w
        loss_val = (weighted_dim_sum / active_w_sum) if active_w_sum > 0.0 else 0.0
        weighted_sum = weighted_dim_sum
        weighted_denom = active_w_sum

    return {
        "loss": float(loss_val),
        "loss_sum": float(weighted_sum),
        "loss_denom": float(weighted_denom),
        "per_dimension_loss": per_dim_loss,
        "per_dimension_loss_sum": per_dim_sum,
        "per_dimension_supervised_elements": per_dim_sup,
        "supervised_elements": total_sup,
        "annotated_rows": annotated_rows,
        "unannotated_rows": unannotated_rows,
        "zero_supervised_batch": False,
    }


class MaskedOccmodBCELoss(_ModuleBase):
    """PyTorch masked multi-label BCE loss over 28 independent OCCMOD sigmoid logits."""

    def __init__(
        self,
        *,
        pos_weight: Sequence[float] | np.ndarray | Tensor | None = None,
        dimension_slices: Mapping[str, tuple[int, int]] | None = None,
        dimension_weights: Mapping[str, float] | Sequence[float] | None = None,
        aggregation: str = "mean_leaf",
    ) -> None:
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required for MaskedOccmodBCELoss, but 'torch' is not installed.")
        super().__init__()
        agg = str(aggregation).strip().lower()
        if agg not in _VALID_AGGREGATIONS:
            raise ValueError(
                f"Unsupported aggregation {aggregation!r}; expected one of {sorted(_VALID_AGGREGATIONS)}."
            )
        self.aggregation = agg
        self.dimension_slices: dict[str, tuple[int, int]] = dict(
            DEFAULT_DIMENSION_SLICES if dimension_slices is None else dimension_slices
        )
        self.dimension_weights: dict[str, float] = _resolve_dimension_weights(dimension_weights)
        if pos_weight is not None:
            pw_tensor = (
                pos_weight.detach().clone().float()
                if isinstance(pos_weight, torch.Tensor)
                else torch.as_tensor(pos_weight, dtype=torch.float32)
            )
            self.register_buffer("pos_weight", pw_tensor)
        else:
            self.register_buffer("pos_weight", None)
        self.last_components: dict[str, Any] = {}

    def forward(
        self,
        logits: Tensor,
        targets: Tensor,
        target_mask: Tensor,
        occmod_annotated: Tensor | None = None,
    ) -> Tensor:
        if logits.ndim != 2 or targets.shape != logits.shape or target_mask.shape != logits.shape:
            raise ValueError(
                f"logits, targets, and target_mask must share 2D shape [B, C], "
                f"got {tuple(logits.shape)}, {tuple(targets.shape)}, {tuple(target_mask.shape)}."
            )
        eff_mask = target_mask > 0.0
        if occmod_annotated is not None:
            ann = occmod_annotated.to(device=logits.device, dtype=torch.bool)
            if ann.shape != (logits.size(0),):
                raise ValueError(
                    f"occmod_annotated must have shape ({logits.size(0)},), got {tuple(ann.shape)}."
                )
            eff_mask = eff_mask & ann.unsqueeze(1)

        row_has_any = eff_mask.any(dim=1)
        annotated_rows = int(row_has_any.sum().item())
        unannotated_rows = int(logits.size(0) - annotated_rows)
        total_sup = int(eff_mask.sum().item())

        logits_f = logits.float()
        targets_f = targets.to(device=logits.device, dtype=torch.float32)
        safe_logits = torch.where(eff_mask, logits_f, torch.zeros_like(logits_f))
        safe_targets = torch.where(eff_mask, targets_f, torch.zeros_like(targets_f))

        pw = self.pos_weight.to(device=logits.device, dtype=torch.float32) if self.pos_weight is not None else None
        raw_bce = F.binary_cross_entropy_with_logits(
            safe_logits,
            safe_targets,
            reduction="none",
            pos_weight=pw,
        )
        eff_mask_f = eff_mask.to(dtype=torch.float32)
        bce_masked = raw_bce * eff_mask_f

        per_dim_loss: dict[str, float | None] = {}
        per_dim_sup: dict[str, int] = {}
        for dim, (start, end) in self.dimension_slices.items():
            sup_d = int(eff_mask[:, start:end].sum().item())
            per_dim_sup[dim] = sup_d
            if sup_d > 0:
                per_dim_loss[dim] = float((bce_masked[:, start:end].sum() / float(sup_d)).item())
            else:
                per_dim_loss[dim] = None

        if total_sup == 0:
            zero_loss = logits_f.sum() * 0.0
            self.last_components = {
                "loss": 0.0,
                "per_dimension_loss": per_dim_loss,
                "per_dimension_supervised_elements": per_dim_sup,
                "supervised_elements": 0,
                "annotated_rows": annotated_rows,
                "unannotated_rows": unannotated_rows,
                "zero_supervised_batch": True,
            }
            return zero_loss

        if self.aggregation == "mean_leaf":
            num = logits_f.new_tensor(0.0)
            denom = 0.0
            for dim, (start, end) in self.dimension_slices.items():
                w = float(self.dimension_weights.get(dim, 1.0))
                if w <= 0.0 or per_dim_sup[dim] == 0:
                    continue
                num = num + w * bce_masked[:, start:end].sum()
                denom += w * float(per_dim_sup[dim])
            loss = (num / denom) if denom > 0.0 else (logits_f.sum() * 0.0)
        else:
            num = logits_f.new_tensor(0.0)
            denom = 0.0
            for dim, (start, end) in self.dimension_slices.items():
                w = float(self.dimension_weights.get(dim, 1.0))
                sup_d = per_dim_sup[dim]
                if w <= 0.0 or sup_d == 0:
                    continue
                num = num + w * (bce_masked[:, start:end].sum() / float(sup_d))
                denom += w
            loss = (num / denom) if denom > 0.0 else (logits_f.sum() * 0.0)

        self.last_components = {
            "loss": float(loss.detach().item()),
            "per_dimension_loss": per_dim_loss,
            "per_dimension_supervised_elements": per_dim_sup,
            "supervised_elements": total_sup,
            "annotated_rows": annotated_rows,
            "unannotated_rows": unannotated_rows,
            "zero_supervised_batch": False,
        }
        return loss


__all__ = [
    "DEFAULT_DIMENSION_SLICES",
    "MaskedOccmodBCELoss",
    "compute_masked_multilabel_bce_numpy",
    "compute_occmod_pos_weights",
]
