"""Shared free-decoding evaluation runner, flat-head scorer, and frozen panel (Packages C1 + C4).

Enforces Package C1 & C4 evaluation discipline:
- Primary evaluation runs **free decoding from BOS** with deployed constraints
  and all available slots; gold labels are stripped before decoding and may
  ONLY enter scoring.
- Teacher-forced diagnostics are strictly opt-in and explicitly prefixed with
  ``teacher_forced_*`` so they can never be confused with primary metrics.
- The actual flat multi-label head is evaluated directly from its logits
  (``evaluate_flat_head_logits`` / ``FlatHeadMetricAccumulator``), rather than
  approximating ``flat_acc`` from the first two seq2seq blocks.
- Integrates pre-encoder source-aware ``histocc.no_signal`` screening before
  calling the decoder so routed rows (``missing``, ``needs_context``,
  ``no_signal``, ``needs_review``) skip the encoder cleanly and are accounted
  for in both end-to-end and eligible denominators.
- Duck-types ``histocc.utils.decoder.ConstrainedSetDecoder`` (both pure-Python
  ``decode_stepwise`` and PyTorch ``decode_torch``) as well as any callable
  decoder.
- Supports frozen small validation panels (``select_frozen_validation_panel``)
  for frequent mid-training checks alongside full validation passes for
  checkpoint selection (``select_best_checkpoint``), plus a safe
  ``preserve_model_training_mode`` context manager restoring train/eval mode
  in a ``finally`` block.

Pure-Python/NumPy importable without ``torch`` or ``pandas``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import heapq
import inspect
import json
import math
import random
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, Sequence, TypeVar

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.distributed as dist
except ImportError:
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]

from .eval_metrics import (
    DISPOSITION_ABSTAINED,
    DISPOSITION_ELIGIBLE,
    DISPOSITION_OVERFLOW,
    DISPOSITION_QUARANTINED,
    DISPOSITION_ROUTED_MISSING,
    DISPOSITION_ROUTED_NEEDS_CONTEXT,
    DISPOSITION_ROUTED_NO_SIGNAL,
    DISPOSITION_ROUTED_REVIEW,
    DistributedMetricAccumulator,
    EvalRecord,
    canonicalize_code_set,
    check_distributed_errors,
    has_unicode_punctuation,
    strict_order_invariant_accuracy,
)
from .input_profiles import normalize_language_tag
from .no_signal import (
    STATUS_MISSING,
    STATUS_NEEDS_CONTEXT,
    STATUS_NEEDS_REVIEW,
    STATUS_NO_SIGNAL,
    NoSignalDecision,
    SourcePolicy,
    screen_batch,
)
from .pst2_lookup import (
    CANONICAL_PST2_SLOT_CAPACITY,
    HARD_MAX_PREDICTED_CODES,
    PST2Lookup,
    validate_slot_capacity,
)

T = TypeVar("T")

_GOLD_FIELD_NAMES = frozenset(
    {
        "true_codes",
        "gold_codes",
        "targets_seq2seq",
        "targets_linear",
        "gold_num_codes",
        "targets",
        "labels",
        "true_is_no_signal",
        "true_is_no_signals",
        "gold_signal_label",
        "gold_signal_labels",
        "y_true",
        "flat_head_targets",
        "teacher_forced_targets",
    }
)


@contextmanager
def preserve_model_training_mode(model: Any) -> Iterator[Any]:
    """Switch ``model`` to eval mode and unconditionally restore its prior mode in ``finally``."""
    if model is None:
        yield None
        return
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval") and callable(model.eval):
        model.eval()
    try:
        yield model
    finally:
        if hasattr(model, "train") and callable(model.train):
            model.train(was_training)


# ---------------------------------------------------------------------------
# Pure-Python / NumPy / PyTorch array conversion helpers
# ---------------------------------------------------------------------------

def _to_2d_float_rows(arr: Any) -> list[list[float]]:
    if torch is not None and isinstance(arr, torch.Tensor):
        t = arr.detach().cpu().float()
        if t.ndim != 2:
            raise ValueError(f"Expected 2D array [N, C], got shape {tuple(t.shape)}.")
        return t.tolist()
    if np is not None and isinstance(arr, np.ndarray):
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array [N, C], got shape {arr.shape}.")
        return arr.astype(float).tolist()
    rows = [list(row) for row in arr]
    return [[float(x) for x in row] for row in rows]


def _to_bool_list(mask: Any, expected_len: int) -> list[bool]:
    if torch is not None and isinstance(mask, torch.Tensor):
        vals = [bool(v) for v in mask.detach().cpu().tolist()]
    elif np is not None and isinstance(mask, np.ndarray):
        vals = [bool(v) for v in mask.tolist()]
    else:
        vals = [bool(v) for v in mask]
    if len(vals) != expected_len:
        raise ValueError(
            f"valid_mask length ({len(vals)}) does not match batch length ({expected_len})."
        )
    return vals


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 80.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -80.0))
    return z / (1.0 + z)


def _bce_with_logits(logit: float, target: float) -> float:
    # Numerically stable max(x, 0) - x * y + log(1 + exp(-|x|))
    abs_x = abs(logit)
    return max(logit, 0.0) - logit * target + math.log1p(math.exp(-min(abs_x, 80.0)))


def _safe_div(num: float, denom: float) -> float:
    return (num / denom) if denom > 0 else 0.0


def _resolve_code_label_map(
    code_labels: Sequence[str] | Mapping[int, str] | None,
    num_classes: int,
) -> dict[int, str]:
    if code_labels is None:
        return {idx: str(idx) for idx in range(num_classes)}
    if isinstance(code_labels, Mapping):
        return {int(k): str(v) for k, v in code_labels.items()}
    return {idx: str(label) for idx, label in enumerate(code_labels)}


def _normalize_flat_targets(
    targets: Any,
    num_rows: int,
    num_classes: int,
    *,
    targets_are_sparse: bool | None = None,
) -> list[list[int]]:
    """Accept dense binary matrix ``[N, C]`` OR sparse list of positive class indices."""
    if torch is not None and isinstance(targets, torch.Tensor):
        t = targets.detach().cpu()
        if t.ndim != 2 or int(t.size(0)) != num_rows or int(t.size(1)) != num_classes:
            raise ValueError(
                f"flat_head_targets shape {tuple(t.shape)} does not match logits {(num_rows, num_classes)}."
            )
        return [[1 if float(v) >= 0.5 else 0 for v in row] for row in t.tolist()]

    if np is not None and isinstance(targets, np.ndarray):
        if targets.ndim == 2 and targets.shape == (num_rows, num_classes) and targets_are_sparse is not True:
            return [[1 if float(v) >= 0.5 else 0 for v in row] for row in targets.tolist()]
        if targets.ndim == 2 and targets.shape[0] != num_rows:
            raise ValueError(
                f"flat_head_targets shape {targets.shape} does not match logits {(num_rows, num_classes)}."
            )

    rows = list(targets)
    if len(rows) != num_rows:
        raise ValueError(
            f"flat_head_targets length ({len(rows)}) does not match logits rows ({num_rows})."
        )
    if num_rows == 0:
        return []

    if targets_are_sparse is True:
        is_dense = False
    elif targets_are_sparse is False:
        is_dense = True
    else:
        # Detect dense [N, C] binary/float rows vs sparse positive-index collections.
        is_dense = all(
            isinstance(r, (list, tuple)) and len(r) == num_classes for r in rows
        ) and all(
            all(isinstance(v, (bool, int, float)) and (v in (0, 1, 0.0, 1.0, False, True)) for v in r)
            for r in rows
        )
    if is_dense:
        if any(len(r) != num_classes for r in rows):
            raise ValueError(f"Dense flat_head_targets rows must all have width {num_classes}.")
        return [[1 if float(v) >= 0.5 else 0 for v in r] for r in rows]

    dense: list[list[int]] = []
    for row_idx, pos_indices in enumerate(rows):
        vec = [0] * num_classes
        for cls_idx in pos_indices:
            ci = int(cls_idx)
            if ci < 0 or ci >= num_classes:
                raise ValueError(
                    f"Sparse target class index {ci} at row {row_idx} out of range [0, {num_classes})."
                )
            vec[ci] = 1
        dense.append(vec)
    return dense


# ---------------------------------------------------------------------------
# Actual Flat-Head Logits Evaluator (C1)
# ---------------------------------------------------------------------------

class FlatHeadMetricAccumulator:
    """Additive distributed accumulator for the actual flat linear head evaluated from logits."""

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        code_labels: Sequence[str] | Mapping[int, str] | None = None,
    ):
        self.threshold = float(threshold)
        self.code_labels = code_labels
        self.total_valid: int = 0
        self.masked_out: int = 0
        self.exact_matches: int = 0
        self.micro_tp: int = 0
        self.micro_fp: int = 0
        self.micro_fn: int = 0
        self.per_class_tp: dict[str, int] = {}
        self.per_class_fp: dict[str, int] = {}
        self.per_class_fn: dict[str, int] = {}
        self.hamming_correct: int = 0
        self.hamming_total: int = 0
        self.pred_count_sum: int = 0
        self.top1_hits = 0
        self.top5_hits = 0
        self.empty_predictions = 0
        self.peak_sum = 0.0
        self.true_count_sum: int = 0
        self.bce_loss_sum: float = 0.0
        self.bce_loss_denom: int = 0
        self.seq_agreement_matches: int = 0
        self.seq_agreement_total: int = 0
        self.seq_jaccard_sum: float = 0.0

    def update(
        self,
        logits: Any,
        targets: Any,
        *,
        valid_mask: Sequence[bool] | Any | None = None,
        code_labels: Sequence[str] | Mapping[int, str] | None = None,
        seq_pred_codes: Sequence[Any] | None = None,
        targets_are_sparse: bool | None = None,
    ) -> int:
        """Ingest one batch of actual flat-head logits ``[B, C]`` and multi-label targets."""
        logit_rows = _to_2d_float_rows(logits)
        num_rows = len(logit_rows)
        if num_rows == 0:
            return 0
        num_classes = len(logit_rows[0])
        if any(len(r) != num_classes for r in logit_rows):
            raise ValueError("All rows in flat_head_logits must have equal class width.")

        dense_targets = _normalize_flat_targets(
            targets, num_rows, num_classes, targets_are_sparse=targets_are_sparse
        )
        mask = _to_bool_list(valid_mask, num_rows) if valid_mask is not None else [True] * num_rows
        label_map = _resolve_code_label_map(
            code_labels if code_labels is not None else self.code_labels,
            num_classes,
        )

        if seq_pred_codes is not None and len(seq_pred_codes) != num_rows:
            raise ValueError(
                f"seq_pred_codes length ({len(seq_pred_codes)}) does not match logits rows ({num_rows})."
            )

        ingested = 0
        for row_idx in range(num_rows):
            if not mask[row_idx]:
                self.masked_out += 1
                continue
            ingested += 1
            self.total_valid += 1

            l_row = logit_rows[row_idx]
            t_row = dense_targets[row_idx]

            row_exact = True
            row_bce = 0.0
            pred_set: set[str] = set()
            pred_cnt = 0
            true_cnt = 0

            for cls_idx in range(num_classes):
                lv = l_row[cls_idx]
                tv = t_row[cls_idx]
                prob = _sigmoid(lv)
                pv = 1 if prob >= self.threshold else 0
                row_bce += _bce_with_logits(lv, float(tv))

                self.hamming_total += 1
                if pv == tv:
                    self.hamming_correct += 1
                else:
                    row_exact = False

                cls_name = label_map.get(cls_idx, str(cls_idx))
                if pv == 1:
                    pred_cnt += 1
                    pred_set.add(cls_name)
                if tv == 1:
                    true_cnt += 1

                if pv == 1 and tv == 1:
                    self.micro_tp += 1
                    self.per_class_tp[cls_name] = self.per_class_tp.get(cls_name, 0) + 1
                elif pv == 1 and tv == 0:
                    self.micro_fp += 1
                    self.per_class_fp[cls_name] = self.per_class_fp.get(cls_name, 0) + 1
                elif pv == 0 and tv == 1:
                    self.micro_fn += 1
                    self.per_class_fn[cls_name] = self.per_class_fn.get(cls_name, 0) + 1

            if row_exact:
                self.exact_matches += 1
            self.pred_count_sum += pred_cnt
            # Ranking remains informative even before logits cross the cutoff.
            top = heapq.nlargest(5, range(num_classes), key=l_row.__getitem__)
            if top:
                self.top1_hits += int(t_row[top[0]])
                self.top5_hits += sum(int(t_row[j]) for j in top)
                self.peak_sum += _sigmoid(l_row[top[0]])
            self.empty_predictions += int(pred_cnt == 0)
            self.true_count_sum += true_cnt
            self.bce_loss_sum += row_bce / max(1, num_classes)
            self.bce_loss_denom += 1

            if seq_pred_codes is not None:
                seq_set = set(canonicalize_code_set(seq_pred_codes[row_idx]).codes)
                self.seq_agreement_total += 1
                if pred_set == seq_set:
                    self.seq_agreement_matches += 1
                union = pred_set | seq_set
                jacc = (len(pred_set & seq_set) / len(union)) if union else 1.0
                self.seq_jaccard_sum += jacc

        return ingested

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "total_valid": self.total_valid,
            "masked_out": self.masked_out,
            "exact_matches": self.exact_matches,
            "micro_tp": self.micro_tp,
            "micro_fp": self.micro_fp,
            "micro_fn": self.micro_fn,
            "per_class_tp": dict(self.per_class_tp),
            "per_class_fp": dict(self.per_class_fp),
            "per_class_fn": dict(self.per_class_fn),
            "hamming_correct": self.hamming_correct,
            "hamming_total": self.hamming_total,
            "pred_count_sum": self.pred_count_sum,
            "top1_hits": self.top1_hits,
            "top5_hits": self.top5_hits,
            "empty_predictions": self.empty_predictions,
            "peak_sum": self.peak_sum,
            "true_count_sum": self.true_count_sum,
            "bce_loss_sum": self.bce_loss_sum,
            "bce_loss_denom": self.bce_loss_denom,
            "seq_agreement_matches": self.seq_agreement_matches,
            "seq_agreement_total": self.seq_agreement_total,
            "seq_jaccard_sum": self.seq_jaccard_sum,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "FlatHeadMetricAccumulator":
        acc = cls(threshold=float(state.get("threshold", 0.5)))
        acc.total_valid = int(state.get("total_valid", 0))
        acc.masked_out = int(state.get("masked_out", 0))
        acc.exact_matches = int(state.get("exact_matches", 0))
        acc.micro_tp = int(state.get("micro_tp", 0))
        acc.micro_fp = int(state.get("micro_fp", 0))
        acc.micro_fn = int(state.get("micro_fn", 0))
        acc.per_class_tp = {str(k): int(v) for k, v in state.get("per_class_tp", {}).items()}
        acc.per_class_fp = {str(k): int(v) for k, v in state.get("per_class_fp", {}).items()}
        acc.per_class_fn = {str(k): int(v) for k, v in state.get("per_class_fn", {}).items()}
        acc.hamming_correct = int(state.get("hamming_correct", 0))
        acc.hamming_total = int(state.get("hamming_total", 0))
        acc.pred_count_sum = int(state.get("pred_count_sum", 0))
        acc.top1_hits = int(state.get("top1_hits", 0))
        acc.top5_hits = int(state.get("top5_hits", 0))
        acc.empty_predictions = int(state.get("empty_predictions", 0))
        acc.peak_sum = float(state.get("peak_sum", 0))
        acc.true_count_sum = int(state.get("true_count_sum", 0))
        acc.bce_loss_sum = float(state.get("bce_loss_sum", 0.0))
        acc.bce_loss_denom = int(state.get("bce_loss_denom", 0))
        acc.seq_agreement_matches = int(state.get("seq_agreement_matches", 0))
        acc.seq_agreement_total = int(state.get("seq_agreement_total", 0))
        acc.seq_jaccard_sum = float(state.get("seq_jaccard_sum", 0.0))
        return acc

    def merge(
        self,
        other: "FlatHeadMetricAccumulator | Mapping[str, Any]",
    ) -> "FlatHeadMetricAccumulator":
        o = other if isinstance(other, FlatHeadMetricAccumulator) else FlatHeadMetricAccumulator.from_state_dict(other)
        self.total_valid += o.total_valid
        self.masked_out += o.masked_out
        self.exact_matches += o.exact_matches
        self.micro_tp += o.micro_tp
        self.micro_fp += o.micro_fp
        self.micro_fn += o.micro_fn
        for k, v in o.per_class_tp.items():
            self.per_class_tp[k] = self.per_class_tp.get(k, 0) + v
        for k, v in o.per_class_fp.items():
            self.per_class_fp[k] = self.per_class_fp.get(k, 0) + v
        for k, v in o.per_class_fn.items():
            self.per_class_fn[k] = self.per_class_fn.get(k, 0) + v
        self.hamming_correct += o.hamming_correct
        self.hamming_total += o.hamming_total
        self.pred_count_sum += o.pred_count_sum
        self.top1_hits += o.top1_hits
        self.top5_hits += o.top5_hits
        self.empty_predictions += o.empty_predictions
        self.peak_sum += o.peak_sum
        self.true_count_sum += o.true_count_sum
        self.bce_loss_sum += o.bce_loss_sum
        self.bce_loss_denom += o.bce_loss_denom
        self.seq_agreement_matches += o.seq_agreement_matches
        self.seq_agreement_total += o.seq_agreement_total
        self.seq_jaccard_sum += o.seq_jaccard_sum
        return self

    @classmethod
    def reduce_many(
        cls,
        accumulators: Sequence["FlatHeadMetricAccumulator | Mapping[str, Any]"],
    ) -> "FlatHeadMetricAccumulator":
        if not accumulators:
            return cls()
        first = accumulators[0]
        threshold = first.threshold if isinstance(first, FlatHeadMetricAccumulator) else float(first.get("threshold", 0.5))
        merged = cls(threshold=threshold)
        for item in accumulators:
            merged.merge(item)
        return merged

    def sync_distributed(self, *, process_group: Any = None) -> "FlatHeadMetricAccumulator":
        if dist is not None and dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size(group=process_group)
            gathered: list[dict[str, Any] | None] = [None] * world_size
            dist.all_gather_object(gathered, self.to_state_dict(), group=process_group)
            return FlatHeadMetricAccumulator.reduce_many([g for g in gathered if g is not None])
        return FlatHeadMetricAccumulator.reduce_many([self])

    def compute(self) -> dict[str, Any]:
        micro_prec = _safe_div(self.micro_tp, self.micro_tp + self.micro_fp)
        micro_rec = _safe_div(self.micro_tp, self.micro_tp + self.micro_fn)
        micro_f1 = _safe_div(
            2.0 * self.micro_tp,
            2 * self.micro_tp + self.micro_fp + self.micro_fn,
        )

        active_classes = sorted(
            set(self.per_class_tp.keys())
            | set(self.per_class_fp.keys())
            | set(self.per_class_fn.keys())
        )
        active_f1_sum = 0.0
        active_cnt = 0
        gold_f1_sum = 0.0
        gold_cnt = 0
        for cls_name in active_classes:
            tp = self.per_class_tp.get(cls_name, 0)
            fp = self.per_class_fp.get(cls_name, 0)
            fn = self.per_class_fn.get(cls_name, 0)
            if tp + fp + fn == 0:
                continue
            cf1 = _safe_div(2.0 * tp, 2 * tp + fp + fn)
            active_f1_sum += cf1
            active_cnt += 1
            if tp + fn > 0:
                gold_f1_sum += cf1
                gold_cnt += 1

        out: dict[str, Any] = {
            "flat_head_threshold": self.threshold,
            "flat_head_total_valid": self.total_valid,
            "flat_head_masked_out": self.masked_out,
            "flat_head_exact_set_acc": _safe_div(self.exact_matches, self.total_valid),
            "flat_head_micro_precision": micro_prec,
            "flat_head_micro_recall": micro_rec,
            "flat_head_micro_f1": micro_f1,
            "flat_head_macro_f1": _safe_div(active_f1_sum, active_cnt),
            "flat_head_macro_f1_gold_support": _safe_div(gold_f1_sum, gold_cnt),
            "flat_head_hamming_accuracy": _safe_div(self.hamming_correct, self.hamming_total),
            "flat_head_bce_loss": _safe_div(self.bce_loss_sum, self.bce_loss_denom),
            "flat_head_mean_predicted_count": _safe_div(self.pred_count_sum, self.total_valid),
            "flat_head_top1_hit_rate": _safe_div(self.top1_hits, self.total_valid),
            "flat_head_recall_at_5": _safe_div(self.top5_hits, self.true_count_sum),
            "flat_head_empty_rate": _safe_div(self.empty_predictions, self.total_valid),
            "flat_head_mean_max_probability": _safe_div(self.peak_sum, self.total_valid),
            "flat_head_mean_true_count": _safe_div(self.true_count_sum, self.total_valid),
            "flat_head_counts": {
                "exact_matches": self.exact_matches,
                "micro_tp": self.micro_tp,
                "micro_fp": self.micro_fp,
                "micro_fn": self.micro_fn,
                "bce_loss_denom": self.bce_loss_denom,
            },
        }
        if self.seq_agreement_total > 0:
            out["flat_head_seq_agreement_rate"] = _safe_div(
                self.seq_agreement_matches, self.seq_agreement_total
            )
            out["flat_head_seq_jaccard_mean"] = _safe_div(
                self.seq_jaccard_sum, self.seq_agreement_total
            )
        return out


def evaluate_flat_head_logits(
    logits: Any,
    targets: Any,
    *,
    threshold: float = 0.5,
    valid_mask: Sequence[bool] | Any | None = None,
    code_labels: Sequence[str] | Mapping[int, str] | None = None,
    seq_pred_codes: Sequence[Any] | None = None,
    targets_are_sparse: bool | None = None,
) -> dict[str, Any]:
    """Evaluate the actual flat multi-label head directly from its logits."""
    acc = FlatHeadMetricAccumulator(threshold=threshold, code_labels=code_labels)
    acc.update(
        logits=logits,
        targets=targets,
        valid_mask=valid_mask,
        code_labels=code_labels,
        seq_pred_codes=seq_pred_codes,
        targets_are_sparse=targets_are_sparse,
    )
    return acc.compute()


# ---------------------------------------------------------------------------
# Explicitly Named Teacher-Forced Diagnostics (C1)
# ---------------------------------------------------------------------------

class TeacherForcedDiagnosticAccumulator:
    """Explicitly named ``teacher_forced_*`` diagnostic accumulator (never primary metric)."""

    def __init__(self):
        self.total_valid: int = 0
        self.exact_matches: int = 0
        self.token_acc_weighted_sum: float = 0.0
        self.duplicate_count: int = 0
        self.malformed_count: int = 0
        self.count_correct_wrong_code_count: int = 0
        self.missed_code_count: int = 0
        self.extra_code_count: int = 0
        self.legacy_first2_matches: int = 0
        self.legacy_first2_total: int = 0

    def update(
        self,
        outputs: Any,
        targets: Any,
        *,
        pad_idx: int = 1,
        nb_blocks: int = 5,
        block_size: int = 9,
        eos_idx: int | None = None,
        bos_idx: int | None = None,
        legal_blocks: Collection[tuple[int, ...]] | None = None,
        valid_mask: Sequence[bool] | Any | None = None,
        has_bos: bool = False,
        include_legacy_first2_diagnostic: bool = True,
    ) -> int:
        details = strict_order_invariant_accuracy(
            output=outputs,
            target=targets,
            pad_idx=pad_idx,
            nb_blocks=nb_blocks,
            block_size=block_size,
            eos_idx=eos_idx,
            bos_idx=bos_idx,
            legal_blocks=legal_blocks,
            valid_mask=valid_mask,
            has_bos=has_bos,
            return_details=True,
        )
        n = details.total_valid
        self.total_valid += n
        self.exact_matches += details.exact_matches
        self.token_acc_weighted_sum += details.token_acc * n
        self.duplicate_count += details.duplicate_count
        self.malformed_count += details.malformed_count
        self.count_correct_wrong_code_count += details.count_correct_wrong_code_count
        self.missed_code_count += details.missed_code_count
        self.extra_code_count += details.extra_code_count

        if include_legacy_first2_diagnostic and nb_blocks >= 2:
            first2_details = strict_order_invariant_accuracy(
                output=outputs,
                target=targets,
                pad_idx=pad_idx,
                nb_blocks=min(2, nb_blocks),
                block_size=block_size,
                eos_idx=eos_idx,
                bos_idx=bos_idx,
                legal_blocks=legal_blocks,
                valid_mask=valid_mask,
                has_bos=has_bos,
                return_details=True,
            )
            self.legacy_first2_matches += first2_details.exact_matches
            self.legacy_first2_total += first2_details.total_valid
        return n

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "total_valid": self.total_valid,
            "exact_matches": self.exact_matches,
            "token_acc_weighted_sum": self.token_acc_weighted_sum,
            "duplicate_count": self.duplicate_count,
            "malformed_count": self.malformed_count,
            "count_correct_wrong_code_count": self.count_correct_wrong_code_count,
            "missed_code_count": self.missed_code_count,
            "extra_code_count": self.extra_code_count,
            "legacy_first2_matches": self.legacy_first2_matches,
            "legacy_first2_total": self.legacy_first2_total,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "TeacherForcedDiagnosticAccumulator":
        acc = cls()
        acc.total_valid = int(state.get("total_valid", 0))
        acc.exact_matches = int(state.get("exact_matches", 0))
        acc.token_acc_weighted_sum = float(state.get("token_acc_weighted_sum", 0.0))
        acc.duplicate_count = int(state.get("duplicate_count", 0))
        acc.malformed_count = int(state.get("malformed_count", 0))
        acc.count_correct_wrong_code_count = int(state.get("count_correct_wrong_code_count", 0))
        acc.missed_code_count = int(state.get("missed_code_count", 0))
        acc.extra_code_count = int(state.get("extra_code_count", 0))
        acc.legacy_first2_matches = int(state.get("legacy_first2_matches", 0))
        acc.legacy_first2_total = int(state.get("legacy_first2_total", 0))
        return acc

    def merge(
        self,
        other: "TeacherForcedDiagnosticAccumulator | Mapping[str, Any]",
    ) -> "TeacherForcedDiagnosticAccumulator":
        o = (
            other
            if isinstance(other, TeacherForcedDiagnosticAccumulator)
            else TeacherForcedDiagnosticAccumulator.from_state_dict(other)
        )
        self.total_valid += o.total_valid
        self.exact_matches += o.exact_matches
        self.token_acc_weighted_sum += o.token_acc_weighted_sum
        self.duplicate_count += o.duplicate_count
        self.malformed_count += o.malformed_count
        self.count_correct_wrong_code_count += o.count_correct_wrong_code_count
        self.missed_code_count += o.missed_code_count
        self.extra_code_count += o.extra_code_count
        self.legacy_first2_matches += o.legacy_first2_matches
        self.legacy_first2_total += o.legacy_first2_total
        return self

    def sync_distributed(
        self,
        *,
        process_group: Any = None,
    ) -> "TeacherForcedDiagnosticAccumulator":
        if dist is not None and dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size(group=process_group)
            gathered: list[dict[str, Any] | None] = [None] * world_size
            dist.all_gather_object(gathered, self.to_state_dict(), group=process_group)
            merged = TeacherForcedDiagnosticAccumulator()
            for item in gathered:
                if item is not None:
                    merged.merge(item)
            return merged
        return TeacherForcedDiagnosticAccumulator.from_state_dict(self.to_state_dict())

    def compute(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "teacher_forced_total_valid": self.total_valid,
            "teacher_forced_exact_set_acc": _safe_div(self.exact_matches, self.total_valid),
            "teacher_forced_seq_acc_pct": 100.0 * _safe_div(self.exact_matches, self.total_valid),
            "teacher_forced_token_acc_pct": _safe_div(self.token_acc_weighted_sum, self.total_valid),
            "teacher_forced_duplicate_rate": _safe_div(self.duplicate_count, self.total_valid),
            "teacher_forced_malformed_rate": _safe_div(self.malformed_count, self.total_valid),
            "teacher_forced_count_correct_wrong_code_count": self.count_correct_wrong_code_count,
            "teacher_forced_missed_code_count": self.missed_code_count,
            "teacher_forced_extra_code_count": self.extra_code_count,
        }
        if self.legacy_first2_total > 0:
            out["teacher_forced_legacy_first2_exact_acc"] = _safe_div(
                self.legacy_first2_matches, self.legacy_first2_total
            )
        return out


# ---------------------------------------------------------------------------
# Frozen Small Validation Panel & Checkpoint Selection (C1 + C4)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrozenValidationPanel:
    """Deterministic frozen validation panel for frequent mid-training checks."""

    indices: tuple[int, ...]
    row_ids: tuple[str, ...]
    panel_size: int
    total_pool_size: int
    seed: int
    stratify_by: tuple[str, ...]
    stratum_counts: dict[str, int]
    fingerprint_sha256: str

    def select_subset(self, items: Sequence[T]) -> list[T]:
        return [items[i] for i in self.indices]

    def to_dict(self) -> dict[str, Any]:
        return {
            "indices": list(self.indices),
            "row_ids": list(self.row_ids),
            "panel_size": self.panel_size,
            "total_pool_size": self.total_pool_size,
            "seed": self.seed,
            "stratify_by": list(self.stratify_by),
            "stratum_counts": dict(self.stratum_counts),
            "fingerprint_sha256": self.fingerprint_sha256,
        }


def _extract_panel_stratum_value(item: Any, field_name: str) -> str:
    if isinstance(item, Mapping):
        getter = item.get
    else:
        getter = lambda k, default=None: getattr(item, k, default)

    if field_name == "lang":
        return normalize_language_tag(getter("lang", "unk"))
    if field_name == "is_multi_code":
        gold = getter("true_codes", None)
        if gold is None:
            gold = getter("gold_codes", ())
        count = len(canonicalize_code_set(gold).codes)
        return "multi" if count >= 2 else ("single" if count == 1 else "empty")
    if field_name == "has_punctuation":
        hp = getter("has_punctuation", None)
        if hp is None:
            hp = has_unicode_punctuation(getter("raw_text", getter("normalized_text", "")))
        return "punct" if hp else "no_punct"
    if field_name in {"true_is_no_signal", "gold_signal_label"}:
        gsl = getter("gold_signal_label", None)
        if gsl is not None and str(gsl).strip():
            return str(gsl).strip().lower()
        val = getter("true_is_no_signal", None)
        return "no_signal" if val is True else ("usable" if val is False else "unlabeled")
    val = getter(field_name, "unknown")
    return str(val).strip().lower() if val is not None and str(val).strip() else "unknown"


def select_frozen_validation_panel(
    records: Sequence[EvalRecord | Mapping[str, Any]],
    *,
    panel_size: int = 256,
    seed: int = 42,
    stratify_by: Sequence[str] = ("lang", "is_multi_code"),
    min_per_stratum: int = 1,
    id_field: str = "record_id",
) -> FrozenValidationPanel:
    """Deterministically select a stratified frozen small validation panel."""
    total_pool = len(records)
    if panel_size < 0:
        raise ValueError(f"panel_size must be >= 0, got {panel_size}.")
    target_size = min(int(panel_size), total_pool)
    strat_fields = tuple(stratify_by)

    def _row_id(idx: int) -> str:
        item = records[idx]
        for candidate_field in (id_field, "record_id", "row_id", "RowID"):
            val = (
                item.get(candidate_field)
                if isinstance(item, Mapping)
                else getattr(item, candidate_field, None)
            )
            if val is not None and str(val).strip():
                return str(val)
        return f"idx:{idx}"

    # Group pool indices by stratum key.
    strata_pools: dict[str, list[int]] = {}
    for idx in range(total_pool):
        if strat_fields:
            key = "|".join(
                f"{f}={_extract_panel_stratum_value(records[idx], f)}" for f in strat_fields
            )
        else:
            key = "all"
        strata_pools.setdefault(key, []).append(idx)

    rng = random.Random(int(seed))
    ordered_strata = sorted(strata_pools.keys())
    shuffled_pools: dict[str, list[int]] = {}
    for key in ordered_strata:
        pool = list(strata_pools[key])
        rng.shuffle(pool)
        shuffled_pools[key] = pool

    selected_by_stratum: dict[str, list[int]] = {key: [] for key in ordered_strata}
    remaining_budget = target_size

    # Phase 1: proportional allocation with min_per_stratum floor where budget allows.
    if target_size > 0 and ordered_strata:
        if min_per_stratum > 0:
            for key in ordered_strata:
                if remaining_budget <= 0:
                    break
                take = min(int(min_per_stratum), len(shuffled_pools[key]), remaining_budget)
                selected_by_stratum[key].extend(shuffled_pools[key][:take])
                shuffled_pools[key] = shuffled_pools[key][take:]
                remaining_budget -= take

        # Phase 2: proportional remainder allocation by remaining stratum capacity.
        while remaining_budget > 0:
            non_empty = [k for k in ordered_strata if shuffled_pools[k]]
            if not non_empty:
                break
            total_avail = sum(len(shuffled_pools[k]) for k in non_empty)
            progress = False
            remainders: list[tuple[float, str]] = []
            for key in non_empty:
                exact_share = remaining_budget * (len(shuffled_pools[key]) / total_avail)
                whole = min(int(math.floor(exact_share)), len(shuffled_pools[key]), remaining_budget)
                if whole > 0:
                    selected_by_stratum[key].extend(shuffled_pools[key][:whole])
                    shuffled_pools[key] = shuffled_pools[key][whole:]
                    remaining_budget -= whole
                    progress = True
                if shuffled_pools[key]:
                    remainders.append((exact_share - math.floor(exact_share), key))
            if remaining_budget <= 0:
                break
            if not progress:
                remainders.sort(key=lambda item: (-item[0], item[1]))
                for _, key in remainders:
                    if remaining_budget <= 0:
                        break
                    if shuffled_pools[key]:
                        selected_by_stratum[key].append(shuffled_pools[key].pop(0))
                        remaining_budget -= 1

    selected_indices = sorted(
        idx for key in ordered_strata for idx in selected_by_stratum[key]
    )
    selected_row_ids = tuple(_row_id(idx) for idx in selected_indices)
    stratum_counts = {
        key: len(selected_by_stratum[key])
        for key in ordered_strata
        if selected_by_stratum[key]
    }

    fp_payload = {
        "seed": int(seed),
        "total_pool_size": total_pool,
        "stratify_by": list(strat_fields),
        "indices": selected_indices,
        "row_ids": list(selected_row_ids),
    }
    fingerprint = hashlib.sha256(
        json.dumps(fp_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    return FrozenValidationPanel(
        indices=tuple(selected_indices),
        row_ids=selected_row_ids,
        panel_size=len(selected_indices),
        total_pool_size=total_pool,
        seed=int(seed),
        stratify_by=strat_fields,
        stratum_counts=stratum_counts,
        fingerprint_sha256=fingerprint,
    )


@dataclass(frozen=True)
class MultiTargetCollapseGateConfig:
    """Required multi-target collapse & measured-baseline promotion gate (Req 3).

    Prevents checkpoint selection/promotion from picking a model that collapses
    toward singletons OR regresses on multi-occupation validation metrics
    (multi-target exact set match / full recovery, recall, F1, detection recall)
    relative to a measured baseline on natural, non-oversampled validation.
    """

    min_multi_target_exact_set_accuracy: float = 0.05
    min_multi_target_recall: float = 0.20
    min_multi_target_f1: float = 0.0
    min_multiple_detection_recall: float = 0.20
    max_false_multiple_rate_on_singles: float = 0.25
    min_single_target_exact_set_accuracy: float = 0.20
    min_predicted_multi_share: float = 0.01
    min_multi_support: int = 1
    min_single_support: int = 1
    # Measured baseline non-regression gating (Req 3).
    baseline_metrics: Mapping[str, Any] | None = None
    max_multi_exact_regression: float = 0.0
    max_multi_recall_regression: float = 0.0
    max_multi_f1_regression: float = 0.0
    max_multi_detect_regression: float = 0.0
    max_single_exact_regression: float | None = None
    max_false_multiple_increase: float | None = None
    require_measured_baseline: bool = False

    def with_baseline(
        self,
        baseline_metrics: Mapping[str, Any],
        *,
        require_measured_baseline: bool | None = None,
    ) -> "MultiTargetCollapseGateConfig":
        """Return a copy of this gate config with ``baseline_metrics`` attached."""
        return MultiTargetCollapseGateConfig(
            min_multi_target_exact_set_accuracy=self.min_multi_target_exact_set_accuracy,
            min_multi_target_recall=self.min_multi_target_recall,
            min_multi_target_f1=self.min_multi_target_f1,
            min_multiple_detection_recall=self.min_multiple_detection_recall,
            max_false_multiple_rate_on_singles=self.max_false_multiple_rate_on_singles,
            min_single_target_exact_set_accuracy=self.min_single_target_exact_set_accuracy,
            min_predicted_multi_share=self.min_predicted_multi_share,
            min_multi_support=self.min_multi_support,
            min_single_support=self.min_single_support,
            baseline_metrics=dict(baseline_metrics),
            max_multi_exact_regression=self.max_multi_exact_regression,
            max_multi_recall_regression=self.max_multi_recall_regression,
            max_multi_f1_regression=self.max_multi_f1_regression,
            max_multi_detect_regression=self.max_multi_detect_regression,
            max_single_exact_regression=self.max_single_exact_regression,
            max_false_multiple_increase=self.max_false_multiple_increase,
            require_measured_baseline=(
                self.require_measured_baseline
                if require_measured_baseline is None
                else bool(require_measured_baseline)
            ),
        )

    def without_baseline(
        self,
        *,
        require_measured_baseline: bool = False,
    ) -> "MultiTargetCollapseGateConfig":
        """Return a copy preserving all static multi-occupation floors without a hard baseline."""
        return MultiTargetCollapseGateConfig(
            min_multi_target_exact_set_accuracy=self.min_multi_target_exact_set_accuracy,
            min_multi_target_recall=self.min_multi_target_recall,
            min_multi_target_f1=self.min_multi_target_f1,
            min_multiple_detection_recall=self.min_multiple_detection_recall,
            max_false_multiple_rate_on_singles=self.max_false_multiple_rate_on_singles,
            min_single_target_exact_set_accuracy=self.min_single_target_exact_set_accuracy,
            min_predicted_multi_share=self.min_predicted_multi_share,
            min_multi_support=self.min_multi_support,
            min_single_support=self.min_single_support,
            baseline_metrics=None,
            max_multi_exact_regression=self.max_multi_exact_regression,
            max_multi_recall_regression=self.max_multi_recall_regression,
            max_multi_f1_regression=self.max_multi_f1_regression,
            max_multi_detect_regression=self.max_multi_detect_regression,
            max_single_exact_regression=self.max_single_exact_regression,
            max_false_multiple_increase=self.max_false_multiple_increase,
            require_measured_baseline=bool(require_measured_baseline),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_multi_target_exact_set_accuracy": self.min_multi_target_exact_set_accuracy,
            "min_multi_target_recall": self.min_multi_target_recall,
            "min_multi_target_f1": self.min_multi_target_f1,
            "min_multiple_detection_recall": self.min_multiple_detection_recall,
            "max_false_multiple_rate_on_singles": self.max_false_multiple_rate_on_singles,
            "min_single_target_exact_set_accuracy": self.min_single_target_exact_set_accuracy,
            "min_predicted_multi_share": self.min_predicted_multi_share,
            "min_multi_support": self.min_multi_support,
            "min_single_support": self.min_single_support,
            "baseline_metrics": dict(self.baseline_metrics) if self.baseline_metrics is not None else None,
            "max_multi_exact_regression": self.max_multi_exact_regression,
            "max_multi_recall_regression": self.max_multi_recall_regression,
            "max_multi_f1_regression": self.max_multi_f1_regression,
            "max_multi_detect_regression": self.max_multi_detect_regression,
            "max_single_exact_regression": self.max_single_exact_regression,
            "max_false_multiple_increase": self.max_false_multiple_increase,
            "require_measured_baseline": self.require_measured_baseline,
        }


def load_baseline_metrics_json(path: str | Any) -> dict[str, Any]:
    """Load a measured baseline validation JSON file (EvaluationReport or flat metrics dict)."""
    with open(path, "r", encoding="utf-8") as handle:
        parsed = json.load(handle)
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Baseline metrics JSON at {path} must be a JSON object.")
    return dict(parsed)


@dataclass(frozen=True)
class CollapseGateResult:
    """Outcome of checking natural-validation metrics against ``MultiTargetCollapseGateConfig``."""

    passed: bool
    reasons: tuple[str, ...]
    observed: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reasons": list(self.reasons),
            "observed": dict(self.observed),
        }


@dataclass(frozen=True)
class CheckpointPromotionDecision:
    """Auditable promotion decision for a candidate checkpoint against baseline & current best."""

    promoted: bool
    primary_metric: str | None
    candidate_score: float | None
    previous_best_score: float | None
    gate_result: CollapseGateResult | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "primary_metric": self.primary_metric,
            "candidate_score": self.candidate_score,
            "previous_best_score": self.previous_best_score,
            "gate_result": None if self.gate_result is None else self.gate_result.to_dict(),
            "reasons": list(self.reasons),
        }


def _lookup_metric(metrics: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key in metrics and metrics[key] is not None:
            val = float(metrics[key])
            if math.isfinite(val):
                return val
    return None


def _flatten_metrics_for_gate(metrics: Mapping[str, Any]) -> dict[str, Any]:
    nested_metrics = metrics.get("metrics") if isinstance(metrics.get("metrics"), Mapping) else {}
    ov_nested = nested_metrics.get("overall") if isinstance(nested_metrics.get("overall"), Mapping) else {}
    ov = metrics.get("overall") if isinstance(metrics.get("overall"), Mapping) else {}
    pm = metrics.get("primary_metrics") if isinstance(metrics.get("primary_metrics"), Mapping) else {}
    return {**ov_nested, **ov, **pm, **metrics}


def _extract_gate_metrics(metrics: Mapping[str, Any]) -> dict[str, float | None]:
    flat = _flatten_metrics_for_gate(metrics)
    pred_multi_share = _lookup_metric(
        flat,
        "free_decoding_predicted_multi_share",
        "predicted_multi_share",
    )
    if pred_multi_share is None and isinstance(flat.get("predicted_code_count_distribution"), Mapping):
        raw_pms = flat["predicted_code_count_distribution"].get("predicted_multi_share")
        if raw_pms is not None:
            pred_multi_share = float(raw_pms)
    return {
        "multi_true_support": _lookup_metric(
            flat, "multi_true_support", "free_decoding_multi_true_support"
        ),
        "single_true_support": _lookup_metric(
            flat, "single_true_support", "free_decoding_single_true_support"
        ),
        "multi_target_exact_set_accuracy": _lookup_metric(
            flat,
            "free_decoding_multi_target_exact_set_accuracy",
            "multi_target_exact_set_accuracy",
            "free_decoding_multi_full_recovery_rate",
            "multi_full_recovery_rate",
        ),
        "multi_target_recall": _lookup_metric(
            flat,
            "free_decoding_multi_target_recall",
            "multi_target_recall",
            "free_decoding_multiple_detection_recall",
            "multiple_detection_recall",
        ),
        "multi_target_f1": _lookup_metric(
            flat,
            "free_decoding_multi_target_f1",
            "multi_target_f1",
        ),
        "multiple_detection_recall": _lookup_metric(
            flat,
            "free_decoding_multiple_detection_recall",
            "multiple_detection_recall",
        ),
        "false_multiple_rate_on_singles": _lookup_metric(
            flat,
            "free_decoding_false_multiple_rate_on_singles",
            "false_multiple_rate_on_singles",
        ),
        "single_target_exact_set_accuracy": _lookup_metric(
            flat,
            "free_decoding_single_target_exact_set_accuracy",
            "single_target_exact_set_accuracy",
        ),
        "predicted_multi_share": pred_multi_share,
    }


def evaluate_multi_target_collapse_gate(
    metrics: Mapping[str, Any],
    gate: MultiTargetCollapseGateConfig,
) -> CollapseGateResult:
    """Evaluate natural validation metrics against static collapse floors AND measured baseline."""
    obs = _extract_gate_metrics(metrics)
    multi_support = obs["multi_true_support"]
    single_support = obs["single_true_support"]
    multi_exact = obs["multi_target_exact_set_accuracy"]
    multi_recall = obs["multi_target_recall"]
    multi_f1 = obs["multi_target_f1"]
    multi_detect = obs["multiple_detection_recall"]
    false_mult = obs["false_multiple_rate_on_singles"]
    single_exact = obs["single_target_exact_set_accuracy"]
    pred_multi_share = obs["predicted_multi_share"]

    reasons: list[str] = []

    check_multi = multi_support is None or int(multi_support) >= gate.min_multi_support
    if check_multi:
        if multi_exact is None:
            reasons.append("missing_multi_target_exact_set_accuracy")
        elif multi_exact < gate.min_multi_target_exact_set_accuracy:
            reasons.append(
                f"multi_target_exact_set_accuracy({multi_exact:.4f})<{gate.min_multi_target_exact_set_accuracy:.4f}"
            )
        if multi_recall is None:
            reasons.append("missing_multi_target_recall")
        elif multi_recall < gate.min_multi_target_recall:
            reasons.append(
                f"multi_target_recall({multi_recall:.4f})<{gate.min_multi_target_recall:.4f}"
            )
        if gate.min_multi_target_f1 > 0.0:
            if multi_f1 is None:
                reasons.append("missing_multi_target_f1")
            elif multi_f1 < gate.min_multi_target_f1:
                reasons.append(
                    f"multi_target_f1({multi_f1:.4f})<{gate.min_multi_target_f1:.4f}"
                )
        if multi_detect is not None and multi_detect < gate.min_multiple_detection_recall:
            reasons.append(
                f"multiple_detection_recall({multi_detect:.4f})<{gate.min_multiple_detection_recall:.4f}"
            )
        if pred_multi_share is not None and pred_multi_share < gate.min_predicted_multi_share:
            reasons.append(
                f"predicted_multi_share({pred_multi_share:.4f})<{gate.min_predicted_multi_share:.4f}"
            )

    check_single = single_support is None or int(single_support) >= gate.min_single_support
    if check_single:
        if false_mult is not None and false_mult > gate.max_false_multiple_rate_on_singles:
            reasons.append(
                f"false_multiple_rate_on_singles({false_mult:.4f})>{gate.max_false_multiple_rate_on_singles:.4f}"
            )
        if single_exact is not None and single_exact < gate.min_single_target_exact_set_accuracy:
            reasons.append(
                f"single_target_exact_set_accuracy({single_exact:.4f})<{gate.min_single_target_exact_set_accuracy:.4f}"
            )

    # Measured baseline non-regression checks (Req 3).
    baseline_checked = False
    baseline_obs: dict[str, float | None] | None = None
    baseline_deltas: dict[str, float] = {}

    if gate.baseline_metrics is None:
        if gate.require_measured_baseline:
            reasons.append("missing_measured_baseline")
    else:
        baseline_checked = True
        baseline_obs = _extract_gate_metrics(gate.baseline_metrics)
        has_any_multi_base = any(
            baseline_obs.get(k) is not None
            for k in (
                "multi_target_exact_set_accuracy",
                "multi_target_recall",
                "multi_target_f1",
                "multiple_detection_recall",
            )
        )
        if gate.require_measured_baseline and not has_any_multi_base:
            reasons.append("baseline_missing_multi_occupation_metrics")

        if check_multi:
            for metric_key, max_reg in (
                ("multi_target_exact_set_accuracy", gate.max_multi_exact_regression),
                ("multi_target_recall", gate.max_multi_recall_regression),
                ("multi_target_f1", gate.max_multi_f1_regression),
                ("multiple_detection_recall", gate.max_multi_detect_regression),
            ):
                base_val = baseline_obs.get(metric_key)
                cand_val = obs.get(metric_key)
                if base_val is None:
                    continue
                if cand_val is None:
                    reasons.append(f"missing_candidate_metric_for_baseline:{metric_key}")
                    continue
                delta = cand_val - base_val
                baseline_deltas[metric_key] = delta
                if cand_val < (base_val - float(max_reg) - 1e-12):
                    reasons.append(
                        f"regression_vs_baseline:{metric_key}({cand_val:.4f}<{base_val:.4f}-{float(max_reg):.4f})"
                    )

        if check_single:
            base_single = baseline_obs.get("single_target_exact_set_accuracy")
            if base_single is not None and single_exact is not None:
                baseline_deltas["single_target_exact_set_accuracy"] = single_exact - base_single
                if (
                    gate.max_single_exact_regression is not None
                    and single_exact < (base_single - float(gate.max_single_exact_regression) - 1e-12)
                ):
                    reasons.append(
                        f"regression_vs_baseline:single_target_exact_set_accuracy"
                        f"({single_exact:.4f}<{base_single:.4f}-{float(gate.max_single_exact_regression):.4f})"
                    )
            base_fm = baseline_obs.get("false_multiple_rate_on_singles")
            if base_fm is not None and false_mult is not None:
                baseline_deltas["false_multiple_rate_on_singles"] = false_mult - base_fm
                if (
                    gate.max_false_multiple_increase is not None
                    and false_mult > (base_fm + float(gate.max_false_multiple_increase) + 1e-12)
                ):
                    reasons.append(
                        f"regression_vs_baseline:false_multiple_rate_on_singles"
                        f"({false_mult:.4f}>{base_fm:.4f}+{float(gate.max_false_multiple_increase):.4f})"
                    )

    return CollapseGateResult(
        passed=(len(reasons) == 0),
        reasons=tuple(reasons),
        observed={
            **obs,
            "baseline_checked": baseline_checked,
            "baseline_observed": baseline_obs,
            "baseline_deltas": baseline_deltas,
        },
    )


def evaluate_checkpoint_promotion(
    candidate_metrics: Mapping[str, Any],
    *,
    primary_metric: str | None = None,
    previous_best_score: float | None = None,
    collapse_gate: MultiTargetCollapseGateConfig | None = None,
    baseline_metrics: Mapping[str, Any] | None = None,
) -> CheckpointPromotionDecision:
    """Decide whether a candidate checkpoint may be promoted to ``best_val.bin``.

    Enforces BOTH:
    1. Multi-occupation collapse & measured-baseline non-regression gate (when configured).
    2. Improvement over ``previous_best_score`` on the primary validation metric.
    """
    eff_gate = collapse_gate
    if baseline_metrics is not None:
        if eff_gate is None:
            eff_gate = MultiTargetCollapseGateConfig(baseline_metrics=dict(baseline_metrics))
        else:
            eff_gate = eff_gate.with_baseline(baseline_metrics)

    gate_res: CollapseGateResult | None = None
    if eff_gate is not None:
        gate_res = evaluate_multi_target_collapse_gate(candidate_metrics, eff_gate)
        if not gate_res.passed:
            return CheckpointPromotionDecision(
                promoted=False,
                primary_metric=primary_metric,
                candidate_score=None,
                previous_best_score=previous_best_score,
                gate_result=gate_res,
                reasons=gate_res.reasons,
            )

    flat = _flatten_metrics_for_gate(candidate_metrics)
    candidates = [primary_metric] if primary_metric else []
    candidates.extend(
        [
            "free_decoding_exact_set_match_end_to_end",
            "free_decoding_exact_set_match_eligible",
            "exact_set_match_end_to_end",
            "seq_acc",
        ]
    )
    chosen_key: str | None = None
    chosen_val: float | None = None
    for key in candidates:
        if key and key in flat:
            val = flat[key]
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                chosen_key = key
                chosen_val = float(val)
                break

    if chosen_key is None or chosen_val is None:
        return CheckpointPromotionDecision(
            promoted=False,
            primary_metric=primary_metric,
            candidate_score=None,
            previous_best_score=previous_best_score,
            gate_result=gate_res,
            reasons=("missing_primary_metric",),
        )

    if previous_best_score is not None and chosen_val <= float(previous_best_score):
        return CheckpointPromotionDecision(
            promoted=False,
            primary_metric=chosen_key,
            candidate_score=chosen_val,
            previous_best_score=float(previous_best_score),
            gate_result=gate_res,
            reasons=(f"did_not_beat_previous_best({chosen_val:.4f}<={float(previous_best_score):.4f})",),
        )

    return CheckpointPromotionDecision(
        promoted=True,
        primary_metric=chosen_key,
        candidate_score=chosen_val,
        previous_best_score=previous_best_score,
        gate_result=gate_res,
        reasons=(),
    )


def select_best_checkpoint(
    candidates: Sequence[Mapping[str, Any]],
    *,
    primary_metric: str = "free_decoding_exact_set_match_end_to_end",
    require_full_validation: bool = True,
    allowed_splits: Collection[str] = ("val", "validation"),
    collapse_gate: MultiTargetCollapseGateConfig | None = None,
    require_natural_non_oversampled: bool = True,
) -> dict[str, Any]:
    """Select the best checkpoint strictly on natural, non-oversampled full validation
    (never train/test/oversampled), enforcing optional multi-target collapse gates (Req 2)."""
    if not candidates:
        raise ValueError("Cannot select best checkpoint from an empty candidate list.")

    allowed = frozenset(s.strip().lower() for s in allowed_splits)
    eligible: list[tuple[float, int, Mapping[str, Any], CollapseGateResult | None]] = []
    rejected: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        split = str(cand.get("split", "val")).strip().lower()
        if split not in allowed:
            rejected.append(
                {"index": idx, "checkpoint": cand.get("checkpoint"), "reason": f"disallowed_split:{split}"}
            )
            continue
        if require_natural_non_oversampled and bool(cand.get("is_oversampled", False)):
            rejected.append(
                {"index": idx, "checkpoint": cand.get("checkpoint"), "reason": "oversampled_validation_disallowed"}
            )
            continue
        is_full = bool(cand.get("is_full_validation", True))
        if require_full_validation and not is_full:
            rejected.append(
                {"index": idx, "checkpoint": cand.get("checkpoint"), "reason": "not_full_validation"}
            )
            continue
        metrics = cand.get("primary_metrics", cand.get("metrics", cand))
        if primary_metric not in metrics:
            rejected.append(
                {"index": idx, "checkpoint": cand.get("checkpoint"), "reason": f"missing_metric:{primary_metric}"}
            )
            continue
        score = float(metrics[primary_metric])
        if not math.isfinite(score):
            rejected.append(
                {"index": idx, "checkpoint": cand.get("checkpoint"), "reason": "non_finite_score"}
            )
            continue
        gate_res: CollapseGateResult | None = None
        if collapse_gate is not None:
            merged_for_gate: dict[str, Any] = {}
            if isinstance(cand.get("metrics"), Mapping):
                merged_for_gate.update(cand["metrics"])
            if isinstance(cand.get("primary_metrics"), Mapping):
                merged_for_gate.update(cand["primary_metrics"])
            if isinstance(metrics, Mapping):
                merged_for_gate.update(metrics)
            gate_res = evaluate_multi_target_collapse_gate(merged_for_gate, collapse_gate)
            if not gate_res.passed:
                rejected.append(
                    {
                        "index": idx,
                        "checkpoint": cand.get("checkpoint"),
                        "reason": "collapse_gate_failed:" + ",".join(gate_res.reasons),
                        "collapse_gate": gate_res.to_dict(),
                    }
                )
                continue
        eligible.append((score, idx, cand, gate_res))

    if not eligible:
        raise ValueError(
            f"No eligible validation checkpoint candidates for metric '{primary_metric}'. "
            f"Rejected: {rejected}"
        )

    # Deterministic tie-break: highest score, then earliest candidate index.
    eligible.sort(key=lambda item: (-item[0], item[1]))
    best_score, best_idx, best_cand, best_gate = eligible[0]
    return {
        "selected_index": best_idx,
        "checkpoint": best_cand.get("checkpoint"),
        "step": best_cand.get("step"),
        "primary_metric": primary_metric,
        "best_score": best_score,
        "eligible_count": len(eligible),
        "rejected": rejected,
        "collapse_gate": None if best_gate is None else best_gate.to_dict(),
    }


# ---------------------------------------------------------------------------
# Structured Evaluation Report & Model-Agnostic evaluate_predictions()
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvaluationReport:
    """Unified report returned by ``evaluate_predictions`` and ``run_free_decoding_evaluation``."""

    mode: str
    is_full_validation: bool
    primary_metrics: dict[str, Any]
    metrics: dict[str, Any]
    flat_head_metrics: dict[str, Any] | None = None
    teacher_forced_diagnostics: dict[str, Any] | None = None
    panel_metadata: dict[str, Any] | None = None
    decoding_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "is_full_validation": self.is_full_validation,
            "primary_metrics": dict(self.primary_metrics),
            "metrics": self.metrics,
            "flat_head_metrics": self.flat_head_metrics,
            "teacher_forced_diagnostics": self.teacher_forced_diagnostics,
            "panel_metadata": self.panel_metadata,
            "decoding_metadata": dict(self.decoding_metadata),
        }

    def flat_summary(self) -> dict[str, float | int]:
        """Flat key-value metrics for CSV/W&B logging with unambiguous metric prefixes."""
        out: dict[str, float | int] = {}
        for k, v in self.primary_metrics.items():
            if isinstance(v, (int, float)):
                out[k] = v
        for loss_name, loss_val in self.metrics.get("losses", {}).items():
            out[f"val_loss_{loss_name}"] = float(loss_val)
        if self.flat_head_metrics:
            for k, v in self.flat_head_metrics.items():
                if isinstance(v, (int, float)):
                    out[k] = v
        if self.teacher_forced_diagnostics:
            for k, v in self.teacher_forced_diagnostics.items():
                if isinstance(v, (int, float)):
                    out[k] = v
        lang_report = self.metrics.get("by_lang", {})
        for lang in self.metrics.get("ordered_languages", []):
            m = lang_report.get(lang, {})
            out[f"exact_set_match_{lang}"] = float(m.get("exact_set_match", 0.0))
            out[f"exact_set_match_end_to_end_{lang}"] = float(
                m.get("exact_set_match_end_to_end", 0.0)
            )
            out[f"micro_f1_{lang}"] = float(m.get("micro_f1", 0.0))
            out[f"count_{lang}"] = int(m.get("support", 0))
        return out


def _build_primary_metrics(
    report: Mapping[str, Any],
    *,
    prefix: str = "free_decoding_",
) -> dict[str, Any]:
    ov = report["overall"]
    dt = report["distinct_title"]
    disps = ov.get("dispositions", {})
    pred_dist = ov.get("predicted_code_count_distribution", {})
    pred_counts = pred_dist.get("counts", {})
    pred_shares = pred_dist.get("shares", {})
    out: dict[str, Any] = {
        f"{prefix}exact_set_match": ov["exact_set_match"],
        f"{prefix}exact_set_match_eligible": ov["exact_set_match"],
        f"{prefix}exact_set_match_end_to_end": ov["exact_set_match_end_to_end"],
        f"{prefix}distinct_title_exact_set_match": dt["exact_set_match"],
        f"{prefix}distinct_title_exact_set_match_end_to_end": dt["exact_set_match_end_to_end"],
        f"{prefix}micro_f1": ov["micro_f1"],
        f"{prefix}macro_f1": ov["macro_f1"],
        f"{prefix}macro_f1_gold_codes": ov["macro_f1_gold_codes"],
        f"{prefix}single_true_support": ov.get("single_true_support", 0),
        f"{prefix}single_target_exact_set_accuracy": ov.get("single_target_exact_set_accuracy", 0.0),
        f"{prefix}false_multiple_rate_on_singles": ov["false_multiple_rate_on_singles"],
        f"{prefix}multi_true_support": ov.get("multi_true_support", 0),
        f"{prefix}multiple_detection_recall": ov["multiple_detection_recall"],
        f"{prefix}multi_full_recovery_rate": ov["multi_full_recovery_rate"],
        f"{prefix}multi_target_exact_set_accuracy": ov.get(
            "multi_target_exact_set_accuracy", ov["multi_full_recovery_rate"]
        ),
        f"{prefix}multi_target_recall": ov.get("multi_target_recall", 0.0),
        f"{prefix}multi_target_precision": ov.get("multi_target_precision", 0.0),
        f"{prefix}multi_target_f1": ov.get("multi_target_f1", 0.0),
        f"{prefix}predicted_multi_share": float(pred_dist.get("predicted_multi_share", 0.0)),
        f"{prefix}predicted_code_count_distribution": pred_dist,
        f"{prefix}duplicate_output_rate": ov["duplicate_output_rate"],
        f"{prefix}malformed_output_rate": ov["malformed_output_rate"],
        f"{prefix}review_rate": ov["review_rate"],
        f"{prefix}lookup_failure_rate": ov["lookup_failure_rate"],
        f"{prefix}eligible_rows": ov["eligible_support"],
        f"{prefix}total_rows": ov["support"],
        f"{prefix}overflow_rows": int(disps.get("overflow", 0)),
        f"{prefix}routed_rows": int(ov.get("routed_rows", 0)),
        f"{prefix}abstained_rows": int(disps.get("abstained", 0)),
        f"{prefix}exceeded_hard_max_codes_rows": int(ov.get("exceeded_hard_max_codes_rows", 0)),
    }
    for k_slot in range(0, HARD_MAX_PREDICTED_CODES + 1):
        out[f"{prefix}pred_count_{k_slot}_rows"] = int(pred_counts.get(str(k_slot), 0))
        out[f"{prefix}pred_count_{k_slot}_share"] = float(pred_shares.get(str(k_slot), 0.0))
    return out


def evaluate_predictions(
    *,
    records: Sequence[EvalRecord | Mapping[str, Any]] | None = None,
    pred_codes: Sequence[Any] | None = None,
    true_codes: Sequence[Any] | None = None,
    valid_mask: Sequence[bool] | None = None,
    lookup: PST2Lookup | None = None,
    legal_codes: Collection[str] | None = None,
    code_width: int | None = None,
    allow_8_to_9_pad: bool = True,
    known_languages: Sequence[str] | None = None,
    rare_codes: Collection[str] | None = None,
    seen_titles: Collection[tuple[str, str] | str] | None = None,
    singleton_no_signal_codes: Collection[str] | None = None,
    short_title_max_chars: int = 6,
    confidence: float = 0.95,
    false_rejection_budget: float | None = 0.005,
    min_usable_support: int = 100,
    max_slots: int | None = None,
    losses: Mapping[str, float] | None = None,
    loss_denominators: Mapping[str, int] | None = None,
    flat_head_logits: Any = None,
    flat_head_targets: Any = None,
    flat_head_threshold: float = 0.5,
    flat_head_code_labels: Sequence[str] | Mapping[int, str] | None = None,
    teacher_forced_outputs: Any = None,
    teacher_forced_targets: Any = None,
    teacher_forced_pad_idx: int = 1,
    teacher_forced_nb_blocks: int = 5,
    teacher_forced_block_size: int = 9,
    teacher_forced_has_bos: bool = False,
    sync_distributed: bool = False,
    process_group: Any = None,
    mode: str = "predictions",
    is_full_validation: bool = True,
    panel: FrozenValidationPanel | None = None,
    **batch_metadata: Any,
) -> EvaluationReport:
    """Model-agnostic evaluation entry point (pure-Python, NumPy, or PyTorch)."""
    if records is None and (pred_codes is None or true_codes is None):
        raise ValueError("Provide either 'records' or both 'pred_codes' and 'true_codes'.")

    eff_slot_cap = validate_slot_capacity(
        int(max_slots) if max_slots is not None else CANONICAL_PST2_SLOT_CAPACITY
    )
    acc = DistributedMetricAccumulator(
        lookup=lookup,
        legal_codes=legal_codes,
        code_width=code_width,
        allow_8_to_9_pad=allow_8_to_9_pad,
        slot_capacity=eff_slot_cap,
        known_languages=known_languages,
        rare_codes=rare_codes,
        seen_titles=seen_titles,
        singleton_no_signal_codes=singleton_no_signal_codes,
        short_title_max_chars=short_title_max_chars,
        n4_confidence=confidence,
        n4_max_false_rejection_rate=(
            0.005 if false_rejection_budget is None else float(false_rejection_budget)
        ),
        n4_min_usable_support=min_usable_support,
    )

    seq_preds_for_flat: list[Any] | None = None
    if records is not None:
        acc.update_records(records, valid_mask=valid_mask)
        if losses:
            valid_n = acc.overall.total_rows
            for k, v in losses.items():
                denom = int(loss_denominators[k]) if loss_denominators and k in loss_denominators else valid_n
                acc.update_loss(k, float(v), denom, is_mean=True)
        seq_preds_for_flat = [
            (r.pred_codes if isinstance(r, EvalRecord) else r.get("pred_codes", ()))
            for r in records
        ]
    else:
        acc.update_batch(
            pred_codes=pred_codes,  # type: ignore[arg-type]
            true_codes=true_codes,  # type: ignore[arg-type]
            valid_mask=valid_mask,
            losses=losses,
            loss_denominators=loss_denominators,
            **batch_metadata,
        )
        seq_preds_for_flat = list(pred_codes)  # type: ignore[arg-type]

    if sync_distributed:
        acc = acc.sync_distributed(process_group=process_group)

    metrics_dict = acc.compute()

    flat_head_out: dict[str, Any] | None = None
    if flat_head_logits is not None and flat_head_targets is not None:
        flat_acc = FlatHeadMetricAccumulator(
            threshold=flat_head_threshold,
            code_labels=flat_head_code_labels,
        )
        flat_acc.update(
            logits=flat_head_logits,
            targets=flat_head_targets,
            valid_mask=valid_mask,
            code_labels=flat_head_code_labels,
            seq_pred_codes=seq_preds_for_flat
            if seq_preds_for_flat is not None and len(seq_preds_for_flat) == len(_to_2d_float_rows(flat_head_logits))
            else None,
        )
        if sync_distributed:
            flat_acc = flat_acc.sync_distributed(process_group=process_group)
        flat_head_out = flat_acc.compute()

    tf_out: dict[str, Any] | None = None
    if teacher_forced_outputs is not None and teacher_forced_targets is not None:
        tf_acc = TeacherForcedDiagnosticAccumulator()
        tf_acc.update(
            outputs=teacher_forced_outputs,
            targets=teacher_forced_targets,
            pad_idx=teacher_forced_pad_idx,
            nb_blocks=teacher_forced_nb_blocks,
            block_size=teacher_forced_block_size,
            valid_mask=valid_mask,
            has_bos=teacher_forced_has_bos,
        )
        if sync_distributed:
            tf_acc = tf_acc.sync_distributed(process_group=process_group)
        tf_out = tf_acc.compute()

    primary_prefix = "free_decoding_" if mode == "free_decoding" else "eval_"
    primary = _build_primary_metrics(metrics_dict, prefix=primary_prefix)

    return EvaluationReport(
        mode=mode,
        is_full_validation=bool(is_full_validation and panel is None),
        primary_metrics=primary,
        metrics=metrics_dict,
        flat_head_metrics=flat_head_out,
        teacher_forced_diagnostics=tf_out,
        panel_metadata=panel.to_dict() if panel is not None else None,
        decoding_metadata={"gold_stripped_before_decode": True},
    )


# ---------------------------------------------------------------------------
# Free-Decoding Shared Evaluation Runner (C1 + C4 + N2/N4)
# ---------------------------------------------------------------------------

def _strip_gold_fields(batch: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``batch`` with ALL gold/target keys removed."""
    return {k: v for k, v in batch.items() if k not in _GOLD_FIELD_NAMES}


def _slice_value(val: Any, indices: Sequence[int]) -> Any:
    if torch is not None and isinstance(val, torch.Tensor):
        idx_t = torch.tensor(indices, dtype=torch.long, device=val.device)
        return val.index_select(0, idx_t)
    if np is not None and isinstance(val, np.ndarray):
        return val[list(indices)]
    if isinstance(val, list):
        return [val[i] for i in indices]
    if isinstance(val, tuple):
        return tuple(val[i] for i in indices)
    return val


def _subset_batch(
    batch: Mapping[str, Any],
    indices: Sequence[int],
    batch_size: int,
) -> dict[str, Any]:
    """Slice all batch-aligned values along axis 0 while preserving scalar/callable metadata."""
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if callable(v):
            out[k] = v
            continue
        if torch is not None and isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.size(0)) == batch_size:
            out[k] = _slice_value(v, indices)
        elif np is not None and isinstance(v, np.ndarray) and v.ndim >= 1 and int(v.shape[0]) == batch_size:
            out[k] = _slice_value(v, indices)
        elif isinstance(v, (list, tuple)) and len(v) == batch_size:
            out[k] = _slice_value(v, indices)
        else:
            out[k] = v
    return out


def _normalize_batch(
    raw_batch: Mapping[str, Any] | Sequence[EvalRecord | Mapping[str, Any]],
) -> tuple[dict[str, Any], int]:
    """Accept either a dict-of-columns batch OR a list of row dicts / ``EvalRecord``s."""
    if isinstance(raw_batch, Mapping):
        batch = dict(raw_batch)
        for key in ("true_codes", "raw_text", "raw_texts", "input_ids", "lang", "langs", "row_id", "row_ids"):
            if key in batch and batch[key] is not None:
                val = batch[key]
                if torch is not None and isinstance(val, torch.Tensor):
                    return batch, int(val.size(0))
                if np is not None and isinstance(val, np.ndarray):
                    return batch, int(val.shape[0])
                if isinstance(val, (list, tuple)):
                    return batch, len(val)
        raise ValueError("Could not determine batch size from mapping batch.")

    rows = [r if isinstance(r, Mapping) else r.__dict__ for r in raw_batch]
    n = len(rows)
    if n == 0:
        return {}, 0
    all_keys: set[str] = set()
    for r in rows:
        all_keys.update(r.keys())
    col_batch: dict[str, Any] = {
        k: [r.get(k) for r in rows] for k in sorted(all_keys)
    }
    return col_batch, n


@dataclass
class _NormalizedDecoderOutput:
    codes: list[Any]
    hit_slot_cap: list[bool]
    needs_review: list[bool]
    is_abstained: list[bool]
    flat_logits: Any = None
    decoder_type: str = "custom"


def _parse_decoder_output(
    raw_out: Any,
    expected_len: int,
    *,
    decoder_type: str,
) -> _NormalizedDecoderOutput:
    # Case 1: ConstrainedSetDecoder DecodedBatchResult (duck-typed via .codes + .scores)
    if hasattr(raw_out, "codes") and not isinstance(raw_out, Mapping):
        raw_codes = list(raw_out.codes)
        raw_blocks = getattr(raw_out, "blocks", None)
        codes: list[Any] = []
        for idx, row_codes in enumerate(raw_codes):
            if (
                not row_codes
                and raw_blocks is not None
                and idx < len(raw_blocks)
                and raw_blocks[idx]
            ):
                # Fallback when CompiledPrefixTable was built from token blocks without code_strings.
                codes.append(
                    tuple(",".join(str(int(tok)) for tok in blk) for blk in raw_blocks[idx])
                )
            else:
                codes.append(row_codes)
        scores = getattr(raw_out, "scores", None)
        hit_cap = (
            [bool(getattr(s, "hit_slot_cap", False)) for s in scores]
            if scores is not None
            else [False] * len(codes)
        )
        needs_rev = [bool(getattr(s, "needs_review", False)) for s in scores] if scores is not None else [False] * len(codes)
        abstained = [bool(getattr(s, "is_abstained", False)) for s in scores] if scores is not None else [False] * len(codes)
        flat_logits = getattr(raw_out, "flat_logits", None)
        if len(codes) != expected_len:
            raise ValueError(f"Decoder returned {len(codes)} rows, expected {expected_len}.")
        return _NormalizedDecoderOutput(
            codes=codes,
            hit_slot_cap=hit_cap,
            needs_review=needs_rev,
            is_abstained=abstained,
            flat_logits=flat_logits,
            decoder_type=decoder_type,
        )

    # Case 2: Mapping output {"codes" / "pred_codes": ..., "hit_slot_cap": ..., "flat_logits": ...}
    if isinstance(raw_out, Mapping):
        codes_raw = raw_out.get("codes", raw_out.get("pred_codes"))
        if codes_raw is None:
            raise ValueError("Decoder mapping output must contain 'codes' or 'pred_codes'.")
        codes = list(codes_raw)
        if len(codes) != expected_len:
            raise ValueError(f"Decoder returned {len(codes)} rows, expected {expected_len}.")
        hit_cap = [bool(x) for x in raw_out.get("hit_slot_cap", [False] * expected_len)]
        needs_rev = [bool(x) for x in raw_out.get("needs_review", [False] * expected_len)]
        abstained = [bool(x) for x in raw_out.get("is_abstained", [False] * expected_len)]
        return _NormalizedDecoderOutput(
            codes=codes,
            hit_slot_cap=hit_cap,
            needs_review=needs_rev,
            is_abstained=abstained,
            flat_logits=raw_out.get("flat_logits"),
            decoder_type=decoder_type,
        )

    # Case 3: Sequence of per-row dicts / objects or per-row code lists
    if isinstance(raw_out, Sequence) and not isinstance(raw_out, (str, bytes)):
        items = list(raw_out)
        if len(items) != expected_len:
            raise ValueError(f"Decoder returned {len(items)} rows, expected {expected_len}.")
        codes = []
        hit_cap = []
        needs_rev = []
        abstained = []
        for item in items:
            if isinstance(item, Mapping):
                codes.append(item.get("codes", item.get("pred_codes", ())))
                hit_cap.append(bool(item.get("hit_slot_cap", False)))
                needs_rev.append(bool(item.get("needs_review", False)))
                abstained.append(bool(item.get("is_abstained", False)))
            elif hasattr(item, "codes"):
                codes.append(item.codes)
                hit_cap.append(bool(getattr(item, "hit_slot_cap", False)))
                needs_rev.append(bool(getattr(item, "needs_review", False)))
                abstained.append(bool(getattr(item, "is_abstained", False)))
            else:
                codes.append(item)
                hit_cap.append(False)
                needs_rev.append(False)
                abstained.append(False)
        return _NormalizedDecoderOutput(
            codes=codes,
            hit_slot_cap=hit_cap,
            needs_review=needs_rev,
            is_abstained=abstained,
            flat_logits=None,
            decoder_type=decoder_type,
        )

    raise TypeError(f"Unsupported decoder output type: {type(raw_out).__name__}")


def _invoke_free_decoder(
    decoder: Any,
    sanitized_batch: Mapping[str, Any],
    subbatch_size: int,
    *,
    model: Any = None,
    device: Any = None,
    max_num_codes: int | None = None,
    max_len: int | None = None,
    flat_index_to_code: Mapping[int, str] | None = None,
    flat_threshold: float = 0.5,
    step_logits_fn_factory: Callable[[Mapping[str, Any]], Callable[[Any, list[int]], Any]] | None = None,
) -> _NormalizedDecoderOutput:
    """Invoke a constrained decoder from BOS on a gold-stripped batch."""
    if subbatch_size == 0:
        return _NormalizedDecoderOutput(
            codes=[],
            hit_slot_cap=[],
            needs_review=[],
            is_abstained=[],
            flat_logits=None,
            decoder_type=type(decoder).__name__,
        )

    # Path A: ConstrainedSetDecoder with PyTorch model + input_ids/attention_mask
    if (
        hasattr(decoder, "decode_torch")
        and model is not None
        and "input_ids" in sanitized_batch
        and "attention_mask" in sanitized_batch
        and torch is not None
        and isinstance(sanitized_batch["input_ids"], torch.Tensor)
    ):
        dev = device if device is not None else sanitized_batch["input_ids"].device
        result = decoder.decode_torch(
            model=model,
            descr=sanitized_batch["input_ids"].to(dev),
            input_attention_mask=sanitized_batch["attention_mask"].to(dev),
            device=dev,
            max_num_codes=max_num_codes,
            max_len=max_len,
            flat_index_to_code=flat_index_to_code,
            flat_threshold=flat_threshold,
        )
        return _parse_decoder_output(
            result,
            subbatch_size,
            decoder_type=f"{type(decoder).__name__}.decode_torch",
        )

    # Path B: ConstrainedSetDecoder pure-Python/NumPy stepwise decoding
    if hasattr(decoder, "decode_stepwise") and (
        step_logits_fn_factory is not None or "step_logits_fn" in sanitized_batch
    ):
        step_fn = (
            step_logits_fn_factory(sanitized_batch)
            if step_logits_fn_factory is not None
            else sanitized_batch["step_logits_fn"]
        )
        result = decoder.decode_stepwise(
            step_logits_fn=step_fn,
            batch_size=subbatch_size,
            max_num_codes=max_num_codes,
            max_len=max_len,
            flat_logits=sanitized_batch.get(
                "flat_logits", sanitized_batch.get("flat_head_logits")
            ),
            flat_index_to_code=flat_index_to_code,
            flat_threshold=flat_threshold,
        )
        return _parse_decoder_output(
            result,
            subbatch_size,
            decoder_type=f"{type(decoder).__name__}.decode_stepwise",
        )

    # Path C: Duck-typed .decode_batch(...) or .decode(...)
    if hasattr(decoder, "decode_batch") and callable(decoder.decode_batch):
        raw_out = decoder.decode_batch(sanitized_batch)
        return _parse_decoder_output(
            raw_out,
            subbatch_size,
            decoder_type=f"{type(decoder).__name__}.decode_batch",
        )
    if hasattr(decoder, "decode") and callable(decoder.decode):
        sig = inspect.signature(decoder.decode)
        params = list(sig.parameters.values())
        if model is not None and len(params) >= 2 and params[0].name == "model":
            raw_out = decoder.decode(model, sanitized_batch)
        else:
            raw_out = decoder.decode(sanitized_batch)
        return _parse_decoder_output(
            raw_out,
            subbatch_size,
            decoder_type=f"{type(decoder).__name__}.decode",
        )

    # Path D: Plain callable decoder(sanitized_batch) or decoder(model, sanitized_batch)
    if callable(decoder):
        sig = inspect.signature(decoder)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if model is not None and len(params) >= 2 and params[0].name == "model":
            raw_out = decoder(model, sanitized_batch)
        else:
            raw_out = decoder(sanitized_batch)
        return _parse_decoder_output(
            raw_out,
            subbatch_size,
            decoder_type=getattr(decoder, "__name__", type(decoder).__name__),
        )

    raise TypeError(
        f"Unsupported decoder object {type(decoder).__name__}: expected ConstrainedSetDecoder, "
        "object with .decode()/.decode_batch(), or callable."
    )


def _disposition_from_no_signal(decision: NoSignalDecision) -> tuple[str, str, bool]:
    """Map ``NoSignalDecision`` to ``(row_disposition, route, needs_review)``."""
    status = decision.input_status
    if status == STATUS_MISSING:
        return DISPOSITION_ROUTED_MISSING, "rule_missing", False
    if status == STATUS_NEEDS_CONTEXT:
        return DISPOSITION_ROUTED_NEEDS_CONTEXT, "rule_needs_context", True
    if status == STATUS_NO_SIGNAL:
        return DISPOSITION_ROUTED_NO_SIGNAL, f"rule_{decision.reason}", False
    if status == STATUS_NEEDS_REVIEW:
        return DISPOSITION_ROUTED_REVIEW, f"rule_review_{decision.reason}", True
    return DISPOSITION_ELIGIBLE, "decode", False


@contextmanager
def synchronized_evaluation_work(enabled, process_group=None):
    """Join local errors before peers enter metric collectives."""
    if not enabled or dist is None or not dist.is_available() or not dist.is_initialized():
        yield
        return
    errors = []
    try:
        yield
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    failures = check_distributed_errors(errors, rank=dist.get_rank(), process_group=process_group)
    if failures:
        raise RuntimeError(f"Evaluation failed before reduction: {failures}")


def run_free_decoding_evaluation(
    batches: Iterable[Mapping[str, Any] | Sequence[EvalRecord | Mapping[str, Any]]],
    decoder: Any,
    *,
    model: Any = None,
    device: Any = None,
    no_signal_policy: SourcePolicy | None = None,
    abstention_scorer: Callable[[Mapping[str, Any]], Sequence[Mapping[str, Any]]] | None = None,
    lookup: PST2Lookup | None = None,
    verify_uri_lookup: bool = False,
    legal_codes: Collection[str] | None = None,
    code_width: int | None = None,
    allow_8_to_9_pad: bool = True,
    max_num_codes: int | None = None,
    max_len: int | None = None,
    slot_capacity: int | None = None,
    known_languages: Sequence[str] | None = None,
    rare_codes: Collection[str] | None = None,
    seen_titles: Collection[tuple[str, str] | str] | None = None,
    singleton_no_signal_codes: Collection[str] | None = None,
    short_title_max_chars: int = 6,
    confidence: float = 0.95,
    false_rejection_budget: float | None = 0.005,
    min_usable_support: int = 100,
    flat_head_threshold: float = 0.5,
    flat_head_code_labels: Sequence[str] | Mapping[int, str] | None = None,
    flat_logits_fn: Callable[[Mapping[str, Any]], Any] | None = None,
    step_logits_fn_factory: Callable[[Mapping[str, Any]], Callable[[Any, list[int]], Any]] | None = None,
    loss_fn: Callable[[Mapping[str, Any], int], Mapping[str, float] | float] | None = None,
    compute_teacher_forced_diagnostics: bool = False,
    teacher_forced_fn: Callable[[Mapping[str, Any]], Any] | None = None,
    teacher_forced_pad_idx: int = 1,
    teacher_forced_nb_blocks: int = 5,
    teacher_forced_block_size: int = 9,
    teacher_forced_has_bos: bool = False,
    sync_distributed: bool = False,
    process_group: Any = None,
    is_full_validation: bool = True,
    panel: FrozenValidationPanel | None = None,
) -> EvaluationReport:
    """Run free-decoding evaluation from BOS with deployed constraints, screening, and flat-head logits.

    - Preserves and restores ``model`` train/eval mode via ``finally``.
    - Strips ALL gold-label keys before invoking ``decoder`` or ``flat_logits_fn``.
    - Screens raw texts with ``histocc.no_signal`` before decoding when
      ``no_signal_policy`` is provided.
    - Evaluates actual flat-head logits separately from teacher-forced diagnostics.
    - Aggregates all counts across distributed ranks when ``sync_distributed=True``.
    """
    eff_slot_cap = validate_slot_capacity(
        int(slot_capacity)
        if slot_capacity is not None
        else (
            int(getattr(decoder, "slot_capacity", 0))
            or (int(max_num_codes) if max_num_codes is not None else CANONICAL_PST2_SLOT_CAPACITY)
        )
    )
    eff_max_codes = validate_slot_capacity(
        int(max_num_codes) if max_num_codes is not None else eff_slot_cap
    )

    acc = DistributedMetricAccumulator(
        lookup=lookup,
        legal_codes=legal_codes,
        code_width=code_width,
        allow_8_to_9_pad=allow_8_to_9_pad,
        slot_capacity=eff_slot_cap,
        known_languages=known_languages,
        rare_codes=rare_codes,
        seen_titles=seen_titles,
        singleton_no_signal_codes=singleton_no_signal_codes,
        short_title_max_chars=short_title_max_chars,
        n4_confidence=confidence,
        n4_max_false_rejection_rate=(
            0.005 if false_rejection_budget is None else float(false_rejection_budget)
        ),
        n4_min_usable_support=min_usable_support,
    )
    flat_acc = FlatHeadMetricAccumulator(
        threshold=flat_head_threshold,
        code_labels=flat_head_code_labels,
    )
    tf_acc = TeacherForcedDiagnosticAccumulator()

    flat_index_to_code: dict[int, str] | None = None
    if flat_head_code_labels is not None:
        if isinstance(flat_head_code_labels, Mapping):
            flat_index_to_code = {int(k): str(v) for k, v in flat_head_code_labels.items()}
        else:
            flat_index_to_code = {i: str(v) for i, v in enumerate(flat_head_code_labels)}

    decoder_types_seen: list[str] = []
    screened_rows_total = 0
    routed_skip_encoder_total = 0
    decoded_rows_total = 0

    def _col(batch: Mapping[str, Any], *names: str, default: Any = None, n: int = 0) -> list[Any]:
        for name in names:
            if name in batch and batch[name] is not None:
                val = batch[name]
                if torch is not None and isinstance(val, torch.Tensor):
                    return val.detach().cpu().tolist()
                if np is not None and isinstance(val, np.ndarray):
                    return val.tolist()
                if isinstance(val, (list, tuple)):
                    return list(val)
                return [val] * n
        return [default] * n

    with synchronized_evaluation_work(sync_distributed, process_group), preserve_model_training_mode(model):
        for raw_batch in batches:
            batch, batch_size = _normalize_batch(raw_batch)
            if batch_size == 0:
                continue

            raw_valid = batch.get("valid_mask", batch.get("is_valid"))
            valid_mask = _to_bool_list(raw_valid, batch_size) if raw_valid is not None else [True] * batch_size

            true_codes = _col(batch, "true_codes", "gold_codes", default=(), n=batch_size)
            raw_texts = _col(batch, "raw_text", "raw_texts", "occ1", default=None, n=batch_size)
            normalized_texts = _col(batch, "normalized_text", "normalized_texts", default=None, n=batch_size)
            langs = _col(batch, "lang", "langs", default="unk", n=batch_size)
            sources = _col(batch, "source", "sources", default="unknown", n=batch_size)
            periods = _col(batch, "period", "periods", default=None, n=batch_size)
            origins = _col(batch, "origin", "origins", default="core", n=batch_size)
            row_ids = _col(batch, "record_id", "record_ids", "row_id", "row_ids", "RowID", default=None, n=batch_size)
            rollups = _col(batch, "is_rollup", "rollup", "rollups", default=None, n=batch_size)
            has_puncts = _col(batch, "has_punctuation", "has_punctuations", default=None, n=batch_size)
            rare_labels = _col(batch, "is_rare_label", "rare_label", "rare_labels", default=None, n=batch_size)
            title_novelties = _col(batch, "title_novelty", "title_novelties", default=None, n=batch_size)
            row_dispositions = _col(batch, "row_status", "row_disposition", "row_dispositions", default=DISPOSITION_ELIGIBLE, n=batch_size)
            if "disposition" in batch and not any(k in batch for k in ("row_status", "row_disposition", "row_dispositions")):
                names = {"valid": DISPOSITION_ELIGIBLE, "empty": DISPOSITION_ROUTED_MISSING}
                row_dispositions = [names.get(d, d) for d in _col(batch, "disposition", n=batch_size)]
            is_overflows = _col(batch, "is_overflow", "is_overflows", default=False, n=batch_size)
            needs_reviews = _col(batch, "routed_for_review", "needs_review", "needs_reviews", default=False, n=batch_size)
            lookup_faileds = _col(batch, "lookup_failed", "lookup_faileds", default=False, n=batch_size)
            is_truncateds = _col(batch, "is_truncated", "is_truncateds", default=False, n=batch_size)
            gold_signal_labels = _col(batch, "gold_signal_label", "gold_signal_labels", default=None, n=batch_size)
            true_no_signals = _col(batch, "true_is_no_signal", "true_is_no_signals", default=None, n=batch_size)
            scripts = _col(batch, "script", "scripts", default=None, n=batch_size)
            short_titles = _col(batch, "is_short_title", "is_short_titles", default=None, n=batch_size)
            is_status_terms = _col(batch, "is_status_term", "is_status_terms", default=None, n=batch_size)
            status_flags = _col(batch, "status_label", "status_flag", "status_flags", default=None, n=batch_size)
            noise_families = _col(batch, "noise_family", "noise_families", default=None, n=batch_size)
            is_stress_tests = _col(batch, "is_stress_test", "is_stress_tests", default=False, n=batch_size)
            row_losses = _col(batch, "loss", default=None, n=batch_size)
            row_losses_linear = _col(batch, "loss_linear", default=None, n=batch_size)
            row_losses_seq2seq = _col(batch, "loss_seq2seq", default=None, n=batch_size)
            row_loss_weights = _col(batch, "loss_weight", default=1.0, n=batch_size)

            # Step 1: Pre-encoder no-signal screening on RAW texts
            decisions: list[NoSignalDecision | None] = [None] * batch_size
            if no_signal_policy is not None:
                screened = screen_batch(raw_texts, policy=no_signal_policy, lookup=lookup)
                decisions = list(screened)
                screened_rows_total += sum(1 for v in valid_mask if v)

            # Determine which valid rows go to the free decoder
            decode_indices: list[int] = []
            for i in range(batch_size):
                if not valid_mask[i]:
                    continue
                if bool(is_overflows[i]) or row_dispositions[i] in {DISPOSITION_OVERFLOW, DISPOSITION_QUARANTINED}:
                    continue
                dec = decisions[i]
                if dec is not None and dec.skip_encoder:
                    routed_skip_encoder_total += 1
                    continue
                decode_indices.append(i)

            # Step 2: Strip ALL gold labels before invoking free decoder!
            sanitized_full = _strip_gold_fields(batch)
            decoded_sub = _subset_batch(sanitized_full, decode_indices, batch_size)
            if no_signal_policy is not None and decode_indices:
                resolved_sub = [
                    decisions[i].resolved_text if decisions[i] is not None else None
                    for i in decode_indices
                ]
                if any(r is not None for r in resolved_sub):
                    decoded_sub["resolved_text"] = resolved_sub
            dec_out = _invoke_free_decoder(
                decoder=decoder,
                sanitized_batch=decoded_sub,
                subbatch_size=len(decode_indices),
                model=model,
                device=device,
                max_num_codes=eff_max_codes,
                max_len=max_len,
                flat_index_to_code=flat_index_to_code,
                flat_threshold=flat_head_threshold,
                step_logits_fn_factory=step_logits_fn_factory,
            )
            if dec_out.decoder_type not in decoder_types_seen:
                decoder_types_seen.append(dec_out.decoder_type)
            decoded_rows_total += len(decode_indices)

            # Optional N4 abstention head scorer on decoded rows
            abstention_decisions: dict[int, Any] = {}
            if abstention_scorer is not None and decode_indices:
                abs_out = abstention_scorer(decoded_sub)
                if len(abs_out) != len(decode_indices):
                    raise ValueError(
                        f"abstention_scorer returned {len(abs_out)} items, expected {len(decode_indices)}."
                    )
                for local_i, orig_i in enumerate(decode_indices):
                    abstention_decisions[orig_i] = abs_out[local_i]

            # Scatter decoded predictions back to original batch positions
            pred_codes_batch: list[Any] = [() for _ in range(batch_size)]
            hit_cap_batch: list[bool] = [False] * batch_size
            review_batch: list[bool] = [bool(x) for x in needs_reviews]
            abstained_batch: list[bool] = [False] * batch_size
            disp_batch: list[str] = [str(d or DISPOSITION_ELIGIBLE) for d in row_dispositions]
            input_status_batch: list[str | None] = [None] * batch_size
            route_batch: list[str | None] = [None] * batch_size
            pred_signal_batch: list[str | None] = [None] * batch_size
            emitted_singleton_batch: list[bool] = [False] * batch_size
            noise_family_batch: list[str | None] = list(noise_families)
            lookup_fail_batch: list[bool] = [bool(x) for x in lookup_faileds]

            for i in range(batch_size):
                if bool(is_overflows[i]) or disp_batch[i] == DISPOSITION_OVERFLOW:
                    disp_batch[i] = DISPOSITION_OVERFLOW
                    route_batch[i] = "overflow"
                    continue
                dec = decisions[i]
                if dec is not None:
                    input_status_batch[i] = dec.input_status
                    if dec.skip_encoder:
                        routed_disp, route_name, routed_rev = _disposition_from_no_signal(dec)
                        disp_batch[i] = routed_disp
                        route_batch[i] = route_name
                        review_batch[i] = review_batch[i] or routed_rev
                        emitted_codes = dec.machine_codes if dec.machine_codes else dec.codes
                        pred_codes_batch[i] = emitted_codes
                        if dec.input_status == STATUS_NO_SIGNAL:
                            pred_signal_batch[i] = "auto_reject"
                            if (
                                no_signal_policy is not None
                                and no_signal_policy.emit_singleton_on_no_signal
                                and bool(emitted_codes)
                            ):
                                emitted_singleton_batch[i] = True
                        elif dec.input_status == STATUS_NEEDS_REVIEW:
                            pred_signal_batch[i] = "review"
                        elif dec.input_status == STATUS_MISSING:
                            pred_signal_batch[i] = "missing"
                        elif dec.input_status == STATUS_NEEDS_CONTEXT:
                            pred_signal_batch[i] = "needs_context"
                        if noise_family_batch[i] is None:
                            noise_family_batch[i] = dec.reason

            for local_i, orig_i in enumerate(decode_indices):
                row_decoded = dec_out.codes[local_i]
                if len(row_decoded) > HARD_MAX_PREDICTED_CODES:
                    raise ValueError(
                        f"Decoder emitted {len(row_decoded)} codes at row {orig_i}, "
                        f"violating hard maximum {HARD_MAX_PREDICTED_CODES} (Req 3): {row_decoded!r}"
                    )
                pred_codes_batch[orig_i] = row_decoded
                hit_cap_batch[orig_i] = dec_out.hit_slot_cap[local_i]
                review_batch[orig_i] = review_batch[orig_i] or dec_out.needs_review[local_i]
                if dec_out.is_abstained[local_i]:
                    abstained_batch[orig_i] = True
                    disp_batch[orig_i] = DISPOSITION_ABSTAINED
                    route_batch[orig_i] = "model_auto_reject"
                    pred_signal_batch[orig_i] = "auto_reject"
                else:
                    route_batch[orig_i] = "decode"
                    pred_signal_batch[orig_i] = "review" if review_batch[orig_i] else "decode"

                if orig_i in abstention_decisions:
                    ab_raw = abstention_decisions[orig_i]
                    if isinstance(ab_raw, Mapping):
                        ab_info: Mapping[str, Any] = ab_raw
                    elif hasattr(ab_raw, "to_dict") and callable(ab_raw.to_dict):
                        ab_info = ab_raw.to_dict()
                    else:
                        ab_info = {
                            "band": getattr(ab_raw, "band", "decode"),
                            "shadow_mode": getattr(ab_raw, "shadow_mode", False),
                            "codes": getattr(ab_raw, "codes", ()),
                            "emitted_no_signal_singleton": getattr(
                                ab_raw, "emitted_no_signal_singleton", False
                            ),
                        }
                    band = str(ab_info.get("band", "decode")).strip().lower()
                    shadow_mode = bool(ab_info.get("shadow_mode", False))
                    if not shadow_mode and band == "auto_reject":
                        abstained_batch[orig_i] = True
                        disp_batch[orig_i] = DISPOSITION_ABSTAINED
                        route_batch[orig_i] = "model_auto_reject"
                        pred_signal_batch[orig_i] = "auto_reject"
                        pred_codes_batch[orig_i] = ab_info.get("codes", ())
                        emitted_singleton_batch[orig_i] = bool(
                            ab_info.get("emitted_no_signal_singleton", False)
                        )
                    elif band == "review" or (shadow_mode and band == "auto_reject"):
                        review_batch[orig_i] = True
                        route_batch[orig_i] = "model_review"
                        pred_signal_batch[orig_i] = "review"

                if verify_uri_lookup and lookup is not None and not abstained_batch[orig_i]:
                    canon = canonicalize_code_set(
                        pred_codes_batch[orig_i],
                        lookup=lookup,
                        allow_8_to_9_pad=allow_8_to_9_pad,
                    )
                    if canon.has_malformed or any(
                        lookup.resolve_code_to_uri(code) is None for code in canon.ordered_codes
                    ):
                        lookup_fail_batch[orig_i] = True

            # Step 3: Score predictions against gold labels (gold ONLY enters here!)
            batch_records: list[EvalRecord] = []
            for i in range(batch_size):
                gsl = gold_signal_labels[i]
                if gsl is None and true_no_signals[i] is not None:
                    gsl = "no_signal" if bool(true_no_signals[i]) else "usable"
                sf = status_flags[i]
                ist = is_status_terms[i]
                slabel: str | None = None
                if ist is None and isinstance(sf, bool):
                    ist = sf
                elif sf is not None and not isinstance(sf, bool):
                    slabel = str(sf)

                batch_records.append(
                    EvalRecord(
                        pred_codes=pred_codes_batch[i],
                        true_codes=true_codes[i],
                        record_id=str(row_ids[i]) if row_ids[i] is not None else None,
                        raw_text=raw_texts[i],
                        normalized_text=normalized_texts[i],
                        lang=langs[i] if langs[i] is not None else "unk",
                        source=sources[i] if sources[i] is not None else "unknown",
                        period=periods[i],
                        origin=origins[i] if origins[i] is not None else "core",
                        is_rollup=rollups[i],
                        has_punctuation=has_puncts[i],
                        is_rare_label=rare_labels[i],
                        title_novelty=title_novelties[i],
                        valid=valid_mask[i],
                        row_status=disp_batch[i],
                        input_status=input_status_batch[i],
                        route=route_batch[i],
                        is_overflow=bool(is_overflows[i]) or disp_batch[i] == DISPOSITION_OVERFLOW,
                        abstained=abstained_batch[i],
                        routed_for_review=review_batch[i],
                        lookup_failed=lookup_fail_batch[i],
                        is_truncated=bool(is_truncateds[i]),
                        hit_slot_cap=hit_cap_batch[i],
                        gold_signal_label=gsl,
                        pred_signal_decision=pred_signal_batch[i],
                        emitted_no_signal_singleton=emitted_singleton_batch[i],
                        script=scripts[i],
                        is_short_title=short_titles[i],
                        is_status_term=ist,
                        status_label=slabel,
                        noise_family=noise_family_batch[i],
                        is_stress_test=bool(is_stress_tests[i]),
                        loss=row_losses[i],
                        loss_linear=row_losses_linear[i],
                        loss_seq2seq=row_losses_seq2seq[i],
                        loss_weight=float(row_loss_weights[i]) if row_loss_weights[i] is not None else 1.0,
                    )
                )
            valid_in_batch = acc.update_records(batch_records)

            # Optional weighted batch losses
            if loss_fn is not None and valid_in_batch > 0:
                loss_res = loss_fn(batch, valid_in_batch)
                if isinstance(loss_res, Mapping):
                    for lname, lval in loss_res.items():
                        if isinstance(lval, tuple) and len(lval) == 2:
                            acc.update_loss(str(lname), float(lval[0]), int(lval[1]), is_mean=True)
                        else:
                            acc.update_loss(str(lname), float(lval), valid_in_batch, is_mean=True)
                else:
                    acc.update_loss("total", float(loss_res), valid_in_batch, is_mean=True)

            # Step 4: Actual flat-head logits evaluation (never seq2seq first-2-blocks!)
            flat_targets_full = batch.get("targets_linear", batch.get("flat_head_targets"))
            if flat_targets_full is not None:
                if dec_out.flat_logits is not None and decode_indices:
                    sub_targets = _slice_value(flat_targets_full, decode_indices)
                    flat_acc.update(
                        logits=dec_out.flat_logits,
                        targets=sub_targets,
                        valid_mask=[True] * len(decode_indices),
                        code_labels=flat_head_code_labels,
                        seq_pred_codes=[pred_codes_batch[i] for i in decode_indices],
                    )
                elif flat_logits_fn is not None and decode_indices:
                    fl = flat_logits_fn(decoded_sub)
                    sub_targets = _slice_value(flat_targets_full, decode_indices)
                    flat_acc.update(
                        logits=fl,
                        targets=sub_targets,
                        valid_mask=[True] * len(decode_indices),
                        code_labels=flat_head_code_labels,
                        seq_pred_codes=[pred_codes_batch[i] for i in decode_indices],
                    )
                elif "flat_head_logits" in batch and batch["flat_head_logits"] is not None:
                    flat_acc.update(
                        logits=batch["flat_head_logits"],
                        targets=flat_targets_full,
                        valid_mask=valid_mask,
                        code_labels=flat_head_code_labels,
                        seq_pred_codes=pred_codes_batch,
                    )

            # Step 5: Optional explicitly named teacher_forced_* diagnostics
            if compute_teacher_forced_diagnostics:
                tf_targets = batch.get("teacher_forced_targets", batch.get("targets_seq2seq"))
                tf_outputs = batch.get("teacher_forced_outputs")
                if tf_outputs is None and teacher_forced_fn is not None:
                    tf_outputs = teacher_forced_fn(batch)
                if tf_outputs is not None and tf_targets is not None:
                    tf_acc.update(
                        outputs=tf_outputs,
                        targets=tf_targets,
                        pad_idx=teacher_forced_pad_idx,
                        nb_blocks=teacher_forced_nb_blocks,
                        block_size=teacher_forced_block_size,
                        valid_mask=valid_mask,
                        has_bos=teacher_forced_has_bos,
                    )

    if sync_distributed:
        acc = acc.sync_distributed(process_group=process_group)
        if flat_acc.total_valid > 0 or (dist is not None and dist.is_available() and dist.is_initialized()):
            flat_acc = flat_acc.sync_distributed(process_group=process_group)
        if compute_teacher_forced_diagnostics:
            tf_acc = tf_acc.sync_distributed(process_group=process_group)

    metrics_dict = acc.compute()
    primary = _build_primary_metrics(metrics_dict, prefix="free_decoding_")
    flat_head_out = flat_acc.compute() if flat_acc.total_valid > 0 else None
    tf_out = (
        tf_acc.compute()
        if (compute_teacher_forced_diagnostics and tf_acc.total_valid > 0)
        else None
    )

    return EvaluationReport(
        mode="free_decoding",
        is_full_validation=bool(is_full_validation and panel is None),
        primary_metrics=primary,
        metrics=metrics_dict,
        flat_head_metrics=flat_head_out,
        teacher_forced_diagnostics=tf_out,
        panel_metadata=panel.to_dict() if panel is not None else None,
        decoding_metadata={
            "decoder_types": decoder_types_seen,
            "slot_capacity": eff_slot_cap,
            "max_num_codes": eff_max_codes,
            "no_signal_policy_name": no_signal_policy.name if no_signal_policy is not None else None,
            "no_signal_policy_version": no_signal_policy.policy_version if no_signal_policy is not None else None,
            "screened_rows": screened_rows_total,
            "routed_skip_encoder_rows": routed_skip_encoder_total,
            "decoded_rows": decoded_rows_total,
            "gold_stripped_before_decode": True,
        },
    )
