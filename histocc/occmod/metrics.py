"""Masked multi-label evaluation metrics, threshold tuning, and checkpoint selection for OCCMOD.

Pure-Python + NumPy implementation with optional ``torch.distributed`` numerator/denominator
all-reduction. Completely independent of PST2 promotion gates and HISCO metrics.

Guarantees:
- Unannotated rows (``target_mask == 0`` / ``occmod_annotated == False``) and padded
  DDP copies (``valid_mask == False``) contribute strictly zero to TP/FP/FN/TN,
  exact match, no-modifier metrics, within-dimension multi-label metrics, and loss.
- Fully annotated empty label sets are evaluated explicitly (no-modifier P/R/F1 vs
  any-modifier P/R/F1).
- Within-dimension multi-label rows (multiple active leaves inside a single dimension)
  are tracked explicitly for both exact match and leaf-set recall.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch
    import torch.distributed as dist
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python environment without torch
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    _HAS_TORCH = False

from .loss import compute_masked_multilabel_bce_numpy
from .schema import (
    OCCMOD_DIMENSIONS,
    OCCMOD_TOTAL_LEAVES,
    OccmodSchema,
)

_SUPPORTED_SELECTION_METRICS = frozenset(
    {"macro_f1", "micro_f1", "dim_macro_f1", "dimension_mean_macro_f1", "exact_match", "val_loss"}
)


def _to_numpy(arr: Any, *, dtype: Any = None) -> np.ndarray:
    if _HAS_TORCH and torch is not None and isinstance(arr, torch.Tensor):
        t = arr.detach().cpu()
        return t.numpy().astype(dtype, copy=False) if dtype is not None else t.numpy()
    return np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)


def _stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    pos = x >= 0.0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return prec, rec, f1


def _empty_group_bucket() -> dict[str, int]:
    return {
        "annotated_rows": 0,
        "fully_annotated_rows": 0,
        "exact_match_hits": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "no_mod_gold": 0,
        "no_mod_pred": 0,
        "no_mod_tp": 0,
    }


def _finalize_group_bucket(bucket: Mapping[str, int]) -> dict[str, Any]:
    prec, rec, f1 = _prf(bucket["tp"], bucket["fp"], bucket["fn"])
    nm_tp = bucket["no_mod_tp"]
    nm_fp = bucket["no_mod_pred"] - nm_tp
    nm_fn = bucket["no_mod_gold"] - nm_tp
    _, _, nm_f1 = _prf(nm_tp, nm_fp, nm_fn)
    return {
        "annotated_rows": int(bucket["annotated_rows"]),
        "fully_annotated_rows": int(bucket["fully_annotated_rows"]),
        "exact_match": (
            float(bucket["exact_match_hits"]) / float(bucket["fully_annotated_rows"])
            if bucket["fully_annotated_rows"] > 0
            else 0.0
        ),
        "micro_precision": prec,
        "micro_recall": rec,
        "micro_f1": f1,
        "no_modifier_gold_count": int(bucket["no_mod_gold"]),
        "no_modifier_f1": nm_f1,
    }


class OccmodMetricAccumulator:
    """Numerator/denominator accumulator for masked multi-label OCCMOD evaluation."""

    def __init__(
        self,
        schema: OccmodSchema,
        *,
        thresholds: float | Sequence[float] | np.ndarray | Mapping[str, float] = 0.5,
    ) -> None:
        self.schema = schema
        self.thresholds = schema.resolve_thresholds(thresholds, is_logits=False)
        self.reset()

    def reset(self) -> None:
        self.total_valid_rows: int = 0
        self.annotated_rows: int = 0
        self.fully_annotated_rows: int = 0
        self.unannotated_rows_skipped: int = 0
        self.positive_rows: int = 0
        self.no_modifier_rows: int = 0
        self.exact_match_hits: int = 0

        self.tp = np.zeros(OCCMOD_TOTAL_LEAVES, dtype=np.int64)
        self.fp = np.zeros(OCCMOD_TOTAL_LEAVES, dtype=np.int64)
        self.fn = np.zeros(OCCMOD_TOTAL_LEAVES, dtype=np.int64)
        self.tn = np.zeros(OCCMOD_TOTAL_LEAVES, dtype=np.int64)

        self.no_mod_tp: int = 0
        self.no_mod_fp: int = 0
        self.no_mod_fn: int = 0
        self.no_mod_tn: int = 0

        self.within_dim_ml_gold_rows: int = 0
        self.within_dim_ml_pred_rows: int = 0
        self.within_dim_ml_exact_hits: int = 0
        self.within_dim_ml_leaf_tp: int = 0
        self.within_dim_ml_leaf_fn: int = 0

        self.dim_annotated_rows: dict[str, int] = {d: 0 for d in OCCMOD_DIMENSIONS}
        self.dim_pos_rows: dict[str, int] = {d: 0 for d in OCCMOD_DIMENSIONS}
        self.dim_empty_rows: dict[str, int] = {d: 0 for d in OCCMOD_DIMENSIONS}
        self.dim_exact_hits: dict[str, int] = {d: 0 for d in OCCMOD_DIMENSIONS}
        self.dim_ml_gold_rows: dict[str, int] = {d: 0 for d in OCCMOD_DIMENSIONS}
        self.dim_ml_pred_rows: dict[str, int] = {d: 0 for d in OCCMOD_DIMENSIONS}
        self.dim_loss_sum: dict[str, float] = {d: 0.0 for d in OCCMOD_DIMENSIONS}
        self.dim_loss_sup: dict[str, int] = {d: 0 for d in OCCMOD_DIMENSIONS}

        self.loss_sum: float = 0.0
        self.loss_denom: float = 0.0

        self.by_lang: dict[str, dict[str, int]] = {}
        self.by_origin: dict[str, dict[str, int]] = {}

    def update(
        self,
        *,
        logits: Any = None,
        probs: Any = None,
        targets: Any,
        target_mask: Any,
        occmod_annotated: Any = None,
        valid_mask: Any = None,
        langs: Sequence[str] | None = None,
        origins: Sequence[str] | None = None,
        loss_sum: float | None = None,
        loss_denom: float | None = None,
    ) -> None:
        if logits is None and probs is None:
            raise ValueError("OccmodMetricAccumulator.update requires either 'logits' or 'probs'.")

        y_all = _to_numpy(targets, dtype=np.float64)
        mask_all = _to_numpy(target_mask, dtype=np.float64) > 0.0
        if y_all.ndim != 2 or y_all.shape[1] != OCCMOD_TOTAL_LEAVES:
            raise ValueError(
                f"targets must have shape [B, {OCCMOD_TOTAL_LEAVES}], got {y_all.shape}."
            )
        if mask_all.shape != y_all.shape:
            raise ValueError(
                f"target_mask must match targets shape {y_all.shape}, got {mask_all.shape}."
            )
        batch_size = int(y_all.shape[0])

        logits_all: np.ndarray | None = None
        if logits is not None:
            logits_all = _to_numpy(logits, dtype=np.float64)
            if logits_all.shape != y_all.shape:
                raise ValueError(
                    f"logits must match targets shape {y_all.shape}, got {logits_all.shape}."
                )
        if probs is not None:
            probs_all = _to_numpy(probs, dtype=np.float64)
            if probs_all.shape != y_all.shape:
                raise ValueError(
                    f"probs must match targets shape {y_all.shape}, got {probs_all.shape}."
                )
        else:
            probs_all = _stable_sigmoid(logits_all)  # type: ignore[arg-type]

        if occmod_annotated is not None:
            ann_all = _to_numpy(occmod_annotated, dtype=bool)
            if ann_all.shape != (batch_size,):
                raise ValueError(
                    f"occmod_annotated must have shape ({batch_size},), got {ann_all.shape}."
                )
            mask_all = mask_all & ann_all[:, None]

        if valid_mask is not None:
            valid_all = _to_numpy(valid_mask, dtype=bool)
            if valid_all.shape != (batch_size,):
                raise ValueError(
                    f"valid_mask must have shape ({batch_size},), got {valid_all.shape}."
                )
        else:
            valid_all = np.ones(batch_size, dtype=bool)

        # Restrict loss computation strictly to valid rows.
        if loss_sum is not None:
            self.loss_sum += float(loss_sum)
            self.loss_denom += float(loss_denom if loss_denom is not None else 1.0)
        elif logits_all is not None and bool(np.any(valid_all)):
            loss_stats = compute_masked_multilabel_bce_numpy(
                logits_all[valid_all],
                y_all[valid_all],
                mask_all[valid_all],
                dimension_slices=self.schema.dimension_slices,
                aggregation="mean_leaf",
            )
            self.loss_sum += float(loss_stats["loss_sum"])
            self.loss_denom += float(loss_stats["loss_denom"])
            for dim in OCCMOD_DIMENSIONS:
                self.dim_loss_sum[dim] += float(loss_stats["per_dimension_loss_sum"][dim])
                self.dim_loss_sup[dim] += int(loss_stats["per_dimension_supervised_elements"][dim])

        preds_all = probs_all >= self.thresholds[None, :]
        gold_all = y_all > 0.5

        for i in range(batch_size):
            if not bool(valid_all[i]):
                continue
            self.total_valid_rows += 1
            row_mask = mask_all[i]
            if not bool(np.any(row_mask)):
                self.unannotated_rows_skipped += 1
                continue

            self.annotated_rows += 1
            gold = gold_all[i]
            pred = preds_all[i]

            tp_i = (gold & pred & row_mask).astype(np.int64)
            fp_i = ((~gold) & pred & row_mask).astype(np.int64)
            fn_i = (gold & (~pred) & row_mask).astype(np.int64)
            tn_i = ((~gold) & (~pred) & row_mask).astype(np.int64)
            self.tp += tp_i
            self.fp += fp_i
            self.fn += fn_i
            self.tn += tn_i

            lang_key = str(langs[i]) if langs is not None else "unk"
            origin_key = (str(origins[i]) if (origins is not None and origins[i]) else "unspecified")
            l_bucket = self.by_lang.setdefault(lang_key, _empty_group_bucket())
            o_bucket = self.by_origin.setdefault(origin_key, _empty_group_bucket())
            for bucket in (l_bucket, o_bucket):
                bucket["annotated_rows"] += 1
                bucket["tp"] += int(np.sum(tp_i))
                bucket["fp"] += int(np.sum(fp_i))
                bucket["fn"] += int(np.sum(fn_i))

            for dim in OCCMOD_DIMENSIONS:
                start, end = self.schema.dimension_slices[dim]
                if bool(np.all(row_mask[start:end])):
                    self.dim_annotated_rows[dim] += 1
                    g_d = gold[start:end]
                    p_d = pred[start:end]
                    g_cnt = int(np.sum(g_d))
                    p_cnt = int(np.sum(p_d))
                    if g_cnt > 0:
                        self.dim_pos_rows[dim] += 1
                    else:
                        self.dim_empty_rows[dim] += 1
                    if bool(np.array_equal(g_d, p_d)):
                        self.dim_exact_hits[dim] += 1
                    if g_cnt > 1:
                        self.dim_ml_gold_rows[dim] += 1
                    if p_cnt > 1:
                        self.dim_ml_pred_rows[dim] += 1

            if bool(np.all(row_mask)):
                self.fully_annotated_rows += 1
                is_exact = bool(np.array_equal(gold, pred))
                if is_exact:
                    self.exact_match_hits += 1

                gold_empty = not bool(np.any(gold))
                pred_empty = not bool(np.any(pred))
                if gold_empty:
                    self.no_modifier_rows += 1
                    if pred_empty:
                        self.no_mod_tp += 1
                    else:
                        self.no_mod_fn += 1
                else:
                    self.positive_rows += 1
                    if pred_empty:
                        self.no_mod_fp += 1
                    else:
                        self.no_mod_tn += 1

                for bucket in (l_bucket, o_bucket):
                    bucket["fully_annotated_rows"] += 1
                    if is_exact:
                        bucket["exact_match_hits"] += 1
                    if gold_empty:
                        bucket["no_mod_gold"] += 1
                    if pred_empty:
                        bucket["no_mod_pred"] += 1
                    if gold_empty and pred_empty:
                        bucket["no_mod_tp"] += 1

                has_ml_gold = any(
                    int(np.sum(gold[s:e])) > 1 for s, e in self.schema.dimension_slices.values()
                )
                has_ml_pred = any(
                    int(np.sum(pred[s:e])) > 1 for s, e in self.schema.dimension_slices.values()
                )
                if has_ml_gold:
                    self.within_dim_ml_gold_rows += 1
                    if is_exact:
                        self.within_dim_ml_exact_hits += 1
                    self.within_dim_ml_leaf_tp += int(np.sum(tp_i))
                    self.within_dim_ml_leaf_fn += int(np.sum(fn_i))
                if has_ml_pred:
                    self.within_dim_ml_pred_rows += 1
            elif bool(np.any(gold & row_mask)):
                self.positive_rows += 1

    def all_reduce_distributed(self, device: Any = None) -> None:
        """Sum all raw numerators/denominators across DDP ranks before computing ratios."""
        if not (_HAS_TORCH and dist is not None and dist.is_available() and dist.is_initialized()):
            return
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        scalar_ints = torch.tensor(
            [
                self.total_valid_rows,
                self.annotated_rows,
                self.fully_annotated_rows,
                self.unannotated_rows_skipped,
                self.positive_rows,
                self.no_modifier_rows,
                self.exact_match_hits,
                self.no_mod_tp,
                self.no_mod_fp,
                self.no_mod_fn,
                self.no_mod_tn,
                self.within_dim_ml_gold_rows,
                self.within_dim_ml_pred_rows,
                self.within_dim_ml_exact_hits,
                self.within_dim_ml_leaf_tp,
                self.within_dim_ml_leaf_fn,
            ],
            dtype=torch.long,
            device=device,
        )
        dist.all_reduce(scalar_ints, op=dist.ReduceOp.SUM)
        (
            self.total_valid_rows,
            self.annotated_rows,
            self.fully_annotated_rows,
            self.unannotated_rows_skipped,
            self.positive_rows,
            self.no_modifier_rows,
            self.exact_match_hits,
            self.no_mod_tp,
            self.no_mod_fp,
            self.no_mod_fn,
            self.no_mod_tn,
            self.within_dim_ml_gold_rows,
            self.within_dim_ml_pred_rows,
            self.within_dim_ml_exact_hits,
            self.within_dim_ml_leaf_tp,
            self.within_dim_ml_leaf_fn,
        ) = [int(v) for v in scalar_ints.cpu().tolist()]

        conf = torch.tensor(
            np.stack([self.tp, self.fp, self.fn, self.tn], axis=0),
            dtype=torch.long,
            device=device,
        )
        dist.all_reduce(conf, op=dist.ReduceOp.SUM)
        conf_np = conf.cpu().numpy()
        self.tp, self.fp, self.fn, self.tn = conf_np[0], conf_np[1], conf_np[2], conf_np[3]

        dim_ints = torch.tensor(
            [
                [
                    self.dim_annotated_rows[d],
                    self.dim_pos_rows[d],
                    self.dim_empty_rows[d],
                    self.dim_exact_hits[d],
                    self.dim_ml_gold_rows[d],
                    self.dim_ml_pred_rows[d],
                    self.dim_loss_sup[d],
                ]
                for d in OCCMOD_DIMENSIONS
            ],
            dtype=torch.long,
            device=device,
        )
        dist.all_reduce(dim_ints, op=dist.ReduceOp.SUM)
        for i, d in enumerate(OCCMOD_DIMENSIONS):
            vals = dim_ints[i].cpu().tolist()
            self.dim_annotated_rows[d] = int(vals[0])
            self.dim_pos_rows[d] = int(vals[1])
            self.dim_empty_rows[d] = int(vals[2])
            self.dim_exact_hits[d] = int(vals[3])
            self.dim_ml_gold_rows[d] = int(vals[4])
            self.dim_ml_pred_rows[d] = int(vals[5])
            self.dim_loss_sup[d] = int(vals[6])

        floats = torch.tensor(
            [self.loss_sum, self.loss_denom, *[self.dim_loss_sum[d] for d in OCCMOD_DIMENSIONS]],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(floats, op=dist.ReduceOp.SUM)
        fvals = floats.cpu().tolist()
        self.loss_sum = float(fvals[0])
        self.loss_denom = float(fvals[1])
        for i, d in enumerate(OCCMOD_DIMENSIONS):
            self.dim_loss_sum[d] = float(fvals[2 + i])

        group_keys = ("annotated_rows", "fully_annotated_rows", "exact_match_hits", "tp", "fp", "fn", "no_mod_gold", "no_mod_pred", "no_mod_tp")
        for attr_name in ("by_lang", "by_origin"):
            local_map: dict[str, dict[str, int]] = getattr(self, attr_name)
            gathered: list[list[str]] = [None] * dist.get_world_size()  # type: ignore[list-item]
            dist.all_gather_object(gathered, sorted(local_map.keys()))
            all_keys = sorted({k for part in gathered for k in part})
            if not all_keys:
                continue
            mat = torch.tensor(
                [[local_map.get(k, _empty_group_bucket())[gk] for gk in group_keys] for k in all_keys],
                dtype=torch.long,
                device=device,
            )
            dist.all_reduce(mat, op=dist.ReduceOp.SUM)
            mat_np = mat.cpu().tolist()
            setattr(
                self,
                attr_name,
                {k: dict(zip(group_keys, (int(v) for v in row))) for k, row in zip(all_keys, mat_np)},
            )

    def compute(self) -> dict[str, Any]:
        total_tp = int(np.sum(self.tp))
        total_fp = int(np.sum(self.fp))
        total_fn = int(np.sum(self.fn))
        total_tn = int(np.sum(self.tn))
        total_cells = total_tp + total_fp + total_fn + total_tn

        micro_p, micro_r, micro_f1 = _prf(total_tp, total_fp, total_fn)
        hamming_acc = float(total_tp + total_tn) / float(total_cells) if total_cells > 0 else 0.0
        exact_match = (
            float(self.exact_match_hits) / float(self.fully_annotated_rows)
            if self.fully_annotated_rows > 0
            else 0.0
        )

        per_leaf: dict[str, dict[str, Any]] = {}
        sup_p: list[float] = []
        sup_r: list[float] = []
        sup_f1: list[float] = []
        all_f1: list[float] = []

        for leaf in self.schema.leaves:
            j = leaf.index
            tp_j = int(self.tp[j])
            fp_j = int(self.fp[j])
            fn_j = int(self.fn[j])
            tn_j = int(self.tn[j])
            support = tp_j + fn_j
            pred_pos = tp_j + fp_j
            p_j, r_j, f1_j = _prf(tp_j, fp_j, fn_j)
            all_f1.append(f1_j)
            if support > 0:
                sup_p.append(p_j)
                sup_r.append(r_j)
                sup_f1.append(f1_j)
            per_leaf[leaf.code] = {
                "dimension": leaf.dimension,
                "index": leaf.index,
                "support": support,
                "predicted_positives": pred_pos,
                "tp": tp_j,
                "fp": fp_j,
                "fn": fn_j,
                "tn": tn_j,
                "precision": p_j,
                "recall": r_j,
                "f1": f1_j,
                "threshold": float(self.thresholds[j]),
            }

        macro_p = float(sum(sup_p) / len(sup_p)) if sup_p else 0.0
        macro_r = float(sum(sup_r) / len(sup_r)) if sup_r else 0.0
        macro_f1 = float(sum(sup_f1) / len(sup_f1)) if sup_f1 else 0.0
        macro_f1_all_28 = float(sum(all_f1) / len(all_f1)) if all_f1 else 0.0

        per_dim: dict[str, dict[str, Any]] = {}
        active_dim_macro_f1s: list[float] = []
        active_dim_exact: list[float] = []
        for dim in OCCMOD_DIMENSIONS:
            start, end = self.schema.dimension_slices[dim]
            d_tp = int(np.sum(self.tp[start:end]))
            d_fp = int(np.sum(self.fp[start:end]))
            d_fn = int(np.sum(self.fn[start:end]))
            dm_p, dm_r, dm_f1 = _prf(d_tp, d_fp, d_fn)
            d_sup_f1s = [
                per_leaf[self.schema.leaves[j].code]["f1"]
                for j in range(start, end)
                if per_leaf[self.schema.leaves[j].code]["support"] > 0
            ]
            d_macro_f1 = float(sum(d_sup_f1s) / len(d_sup_f1s)) if d_sup_f1s else 0.0
            if d_sup_f1s:
                active_dim_macro_f1s.append(d_macro_f1)
            d_ann = self.dim_annotated_rows[dim]
            d_exact = float(self.dim_exact_hits[dim]) / float(d_ann) if d_ann > 0 else 0.0
            if d_ann > 0:
                active_dim_exact.append(d_exact)
            d_loss = (
                float(self.dim_loss_sum[dim]) / float(self.dim_loss_sup[dim])
                if self.dim_loss_sup[dim] > 0
                else None
            )
            per_dim[dim] = {
                "leaf_count": end - start,
                "annotated_rows": d_ann,
                "positive_rows": self.dim_pos_rows[dim],
                "empty_rows": self.dim_empty_rows[dim],
                "multilabel_gold_rows": self.dim_ml_gold_rows[dim],
                "multilabel_pred_rows": self.dim_ml_pred_rows[dim],
                "micro_precision": dm_p,
                "micro_recall": dm_r,
                "micro_f1": dm_f1,
                "macro_f1": d_macro_f1,
                "exact_match": d_exact,
                "loss": d_loss,
            }

        nm_p, nm_r, nm_f1 = _prf(self.no_mod_tp, self.no_mod_fp, self.no_mod_fn)
        am_p, am_r, am_f1 = _prf(self.no_mod_tn, self.no_mod_fn, self.no_mod_fp)

        val_loss = (self.loss_sum / self.loss_denom) if self.loss_denom > 0.0 else None
        ml_exact = (
            float(self.within_dim_ml_exact_hits) / float(self.within_dim_ml_gold_rows)
            if self.within_dim_ml_gold_rows > 0
            else 0.0
        )
        ml_recall = (
            float(self.within_dim_ml_leaf_tp)
            / float(self.within_dim_ml_leaf_tp + self.within_dim_ml_leaf_fn)
            if (self.within_dim_ml_leaf_tp + self.within_dim_ml_leaf_fn) > 0
            else 0.0
        )

        dim_mean_macro_f1 = (
            float(sum(active_dim_macro_f1s) / len(active_dim_macro_f1s))
            if active_dim_macro_f1s
            else 0.0
        )
        dim_mean_exact = (
            float(sum(active_dim_exact) / len(active_dim_exact))
            if active_dim_exact
            else 0.0
        )

        return {
            "total_valid_rows": self.total_valid_rows,
            "annotated_rows": self.annotated_rows,
            "fully_annotated_rows": self.fully_annotated_rows,
            "unannotated_rows_skipped": self.unannotated_rows_skipped,
            "positive_rows": self.positive_rows,
            "no_modifier_rows": self.no_modifier_rows,
            "val_loss": val_loss,
            "micro_precision": micro_p,
            "micro_recall": micro_r,
            "micro_f1": micro_f1,
            "macro_precision": macro_p,
            "macro_recall": macro_r,
            "macro_f1": macro_f1,
            "macro_f1_all_28": macro_f1_all_28,
            "supported_leaf_count": len(sup_f1),
            "exact_match": exact_match,
            "hamming_accuracy": hamming_acc,
            "dimension_mean_macro_f1": dim_mean_macro_f1,
            "dimension_mean_exact_match": dim_mean_exact,
            "no_modifier_gold_count": self.no_mod_tp + self.no_mod_fn,
            "no_modifier_pred_count": self.no_mod_tp + self.no_mod_fp,
            "no_modifier_precision": nm_p,
            "no_modifier_recall": nm_r,
            "no_modifier_f1": nm_f1,
            "any_modifier_precision": am_p,
            "any_modifier_recall": am_r,
            "any_modifier_f1": am_f1,
            "within_dim_multilabel_gold_rows": self.within_dim_ml_gold_rows,
            "within_dim_multilabel_pred_rows": self.within_dim_ml_pred_rows,
            "within_dim_multilabel_exact_match": ml_exact,
            "within_dim_multilabel_recall": ml_recall,
            "per_dimension": per_dim,
            "per_leaf": per_leaf,
            "by_lang": {k: _finalize_group_bucket(v) for k, v in sorted(self.by_lang.items())},
            "by_origin": {k: _finalize_group_bucket(v) for k, v in sorted(self.by_origin.items())},
            "schema_digest": self.schema.schema_digest,
        }


def tune_occmod_thresholds(
    probs: Any,
    targets: Any,
    target_mask: Any,
    schema: OccmodSchema,
    *,
    occmod_annotated: Any = None,
    grid: Sequence[float] | None = None,
    min_support: int = 5,
    default_threshold: float = 0.5,
) -> dict[str, float]:
    """Tune per-leaf F1 probability thresholds strictly on masked-in entries."""
    p_all = _to_numpy(probs, dtype=np.float64)
    y_all = _to_numpy(targets, dtype=np.float64) > 0.5
    m_all = _to_numpy(target_mask, dtype=np.float64) > 0.0
    if occmod_annotated is not None:
        ann = _to_numpy(occmod_annotated, dtype=bool)
        m_all = m_all & ann[:, None]

    candidates = (
        [float(v) for v in grid]
        if grid is not None
        else [round(0.05 * step, 2) for step in range(1, 20)]
    )
    if not candidates or any(not (0.0 < c < 1.0) for c in candidates):
        raise ValueError("All threshold grid candidates must lie strictly in (0, 1).")

    tuned: dict[str, float] = {}
    for leaf in schema.leaves:
        j = leaf.index
        col_mask = m_all[:, j]
        if not np.any(col_mask):
            tuned[leaf.code] = float(default_threshold)
            continue
        col_y = y_all[col_mask, j]
        support = int(np.sum(col_y))
        if support < int(min_support):
            tuned[leaf.code] = float(default_threshold)
            continue
        col_p = p_all[col_mask, j]
        best_thr = float(default_threshold)
        best_f1 = -1.0
        best_dist = math.inf
        for thr in candidates:
            pred = col_p >= thr
            tp = int(np.sum(col_y & pred))
            fp = int(np.sum((~col_y) & pred))
            fn = int(np.sum(col_y & (~pred)))
            _, _, f1 = _prf(tp, fp, fn)
            dist_def = abs(thr - float(default_threshold))
            if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and dist_def < best_dist):
                best_f1 = f1
                best_thr = thr
                best_dist = dist_def
        tuned[leaf.code] = best_thr
    return tuned


def select_occmod_checkpoint(
    current_metrics: Mapping[str, Any],
    best_metrics: Mapping[str, Any] | None,
    *,
    metric_name: str = "macro_f1",
) -> tuple[bool, float]:
    """Compare OCCMOD validation metrics independently of PST2 promotion gates."""
    key = str(metric_name).strip().lower()
    if key not in _SUPPORTED_SELECTION_METRICS:
        raise ValueError(
            f"Unsupported selection metric {metric_name!r}; expected one of {sorted(_SUPPORTED_SELECTION_METRICS)}."
        )
    if key == "dim_macro_f1":
        key = "dimension_mean_macro_f1"

    raw_cur = current_metrics.get(key)
    if raw_cur is None:
        raise ValueError(f"Metric {key!r} is missing or None in current_metrics.")
    cur_val = float(raw_cur)
    if not math.isfinite(cur_val):
        return False, cur_val

    if best_metrics is None or best_metrics.get(key) is None:
        return True, cur_val

    best_val = float(best_metrics[key])
    if key == "val_loss":
        return cur_val < best_val, cur_val

    if cur_val > best_val + 1e-12:
        return True, cur_val
    if abs(cur_val - best_val) <= 1e-12:
        cur_loss = current_metrics.get("val_loss")
        best_loss = best_metrics.get("val_loss")
        if cur_loss is not None and best_loss is not None:
            return float(cur_loss) < float(best_loss), cur_val
    return False, cur_val


__all__ = [
    "OccmodMetricAccumulator",
    "select_occmod_checkpoint",
    "tune_occmod_thresholds",
]
