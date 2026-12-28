"""Calibration, active-decision signal separation, review routing, and N4 shadow abstention.

Implements Packages F2, F3, and N4 in pure Python + NumPy (no sklearn or torch
required):
- ``RawPredictionSignals``: cleanly separates raw log-space decoder signals
  (``log_prob_sum``, ``mean_log_prob``, ``stop_log_prob``, ``min_margin``,
  ``predicted_count``, ``discarded_prob_mass``, ``is_truncated``,
  ``hit_slot_cap``, ``flat_head_agreement``) from calibrated whole-set
  correctness probabilities.
- ``SetCorrectnessCalibrator``: L2-regularized logistic / Platt calibrator
  fitted per language with global fallback for sparse languages, threshold
  selection on a calibration split for an agreed error budget, stratified
  calibration reporting, and versioned JSON save/load bound to
  ``(weights_digest, decoder_version, scheme_digest)``.
- ``route_prediction_for_review``: deterministic review router flagging invalid,
  duplicate, incomplete-URI, unsupported, truncated, cap-hit, high-discarded-mass,
  or low-confidence predictions with explicit reasons. Never reports raw token
  products as calibrated percentages.
- ``AbstentionCalibrator`` (N4): 3-band (``auto_reject``, ``review``, ``decode``)
  learned abstention calibrator with default ``shadow_mode=True`` and Wilson
  upper-confidence-bound gating against a false-rejection budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .provenance import validate_holdout_split_name
from .pst2_lookup import HARD_MAX_PREDICTED_CODES


CALIBRATOR_VERSION = "pst2_set_calibrator_v1"
ABSTENTION_CALIBRATOR_VERSION = "pst2_abstention_calibrator_v1"
WILSON_Z_95 = 1.959963984540054

_SET_FEATURE_NAMES: tuple[str, ...] = (
    "mean_log_prob",
    "log_prob_sum",
    "stop_log_prob",
    "has_stop",
    "min_margin",
    "predicted_count",
    "discarded_prob_mass",
    "is_truncated",
    "hit_slot_cap",
    "flat_head_agreement",
    "has_flat_agreement",
)


def _sigmoid_array(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(z, dtype=np.float64), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _sigmoid_scalar(z: float) -> float:
    clipped = max(-80.0, min(80.0, float(z)))
    return 1.0 / (1.0 + math.exp(-clipped))


def wilson_interval(
    successes: int,
    total: int,
    *,
    z: float = WILSON_Z_95,
) -> tuple[float, float, float]:
    """Compute Wilson score confidence interval ``(point, lower, upper)``."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(f"Invalid binomial counts: successes={successes}, total={total}.")
    if total == 0:
        return 0.0, 0.0, 1.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    lower = max(0.0, center - half)
    upper = min(1.0, center + half)
    return p, lower, upper


def wilson_upper_bound(
    successes: int,
    total: int,
    *,
    z: float = WILSON_Z_95,
) -> float:
    """Return the upper Wilson confidence bound for ``successes / total``."""
    _, _, upper = wilson_interval(successes, total, z=z)
    return upper


def _fit_l2_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2_reg: float = 1.0,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized logistic regression via damped Newton-Raphson (pure NumPy).

    Regularization applies to feature weights only (never the intercept).
    Handles constant-target edge cases cleanly with Laplace smoothing.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    n_samples, n_features = X_arr.shape
    if n_samples == 0:
        raise ValueError("Cannot fit logistic calibrator on empty calibration data.")
    if y_arr.shape[0] != n_samples:
        raise ValueError(f"X rows ({n_samples}) != y length ({y_arr.shape[0]}).")
    if l2_reg < 0.0:
        raise ValueError(f"l2_reg must be >= 0, got {l2_reg}.")

    pos = float(np.sum(y_arr > 0.5))
    neg = float(n_samples - pos)
    if pos == 0.0 or neg == 0.0:
        smoothed_p = (pos + 0.5) / (n_samples + 1.0)
        bias = math.log(smoothed_p / (1.0 - smoothed_p))
        return np.zeros((n_features,), dtype=np.float64), float(bias)

    # Augment X with bias column at index -1.
    X_aug = np.concatenate([X_arr, np.ones((n_samples, 1), dtype=np.float64)], axis=1)
    theta = np.zeros((n_features + 1,), dtype=np.float64)
    p0 = (pos + 0.5) / (n_samples + 1.0)
    theta[-1] = math.log(p0 / (1.0 - p0))

    reg_vec = np.full((n_features + 1,), float(l2_reg), dtype=np.float64)
    reg_vec[-1] = 0.0  # Do not regularize bias term.

    def _loss(params: np.ndarray) -> float:
        logits = X_aug @ params
        # Numerically stable binary cross-entropy: sum(log(1 + exp(z)) - y*z)
        bce = np.sum(np.logaddexp(0.0, logits) - y_arr * logits)
        pen = 0.5 * float(np.sum(reg_vec * (params * params)))
        return float(bce + pen)

    cur_loss = _loss(theta)
    eye = np.eye(n_features + 1, dtype=np.float64)

    for _ in range(max_iter):
        logits = X_aug @ theta
        probs = _sigmoid_array(logits)
        grad = X_aug.T @ (probs - y_arr) + reg_vec * theta
        weights = np.clip(probs * (1.0 - probs), 1e-12, None)
        hess = (X_aug.T * weights) @ X_aug + np.diag(reg_vec) + 1e-8 * eye

        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]

        # Backtracking line search to guarantee monotone descent.
        alpha = 1.0
        accepted = False
        while alpha >= 1e-4:
            candidate = theta - alpha * step
            cand_loss = _loss(candidate)
            if cand_loss <= cur_loss + 1e-12:
                theta = candidate
                cur_loss = cand_loss
                accepted = True
                break
            alpha *= 0.5

        if not accepted or float(np.max(np.abs(alpha * step))) < tol:
            break

    return theta[:-1].copy(), float(theta[-1])


@dataclass(frozen=True)
class CalibrationBinding:
    """Binds a calibrator artifact to exact weights, decoder version, and scheme digest."""

    weights_digest: str
    decoder_version: str
    scheme_digest: str
    calibrator_version: str = CALIBRATOR_VERSION

    def verify(
        self,
        *,
        expected_weights_digest: str | None = None,
        expected_decoder_version: str | None = None,
        expected_scheme_digest: str | None = None,
    ) -> None:
        if expected_weights_digest is not None and self.weights_digest != str(expected_weights_digest):
            raise ValueError(
                f"Calibrator weights_digest mismatch: artifact has {self.weights_digest!r}, "
                f"expected {expected_weights_digest!r}."
            )
        if expected_decoder_version is not None and self.decoder_version != str(expected_decoder_version):
            raise ValueError(
                f"Calibrator decoder_version mismatch: artifact has {self.decoder_version!r}, "
                f"expected {expected_decoder_version!r}."
            )
        if expected_scheme_digest is not None and self.scheme_digest != str(expected_scheme_digest):
            raise ValueError(
                f"Calibrator scheme_digest mismatch: artifact has {self.scheme_digest!r}, "
                f"expected {expected_scheme_digest!r}."
            )

    def to_dict(self) -> dict[str, str]:
        return {
            "weights_digest": self.weights_digest,
            "decoder_version": self.decoder_version,
            "scheme_digest": self.scheme_digest,
            "calibrator_version": self.calibrator_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CalibrationBinding":
        return cls(
            weights_digest=str(data["weights_digest"]),
            decoder_version=str(data["decoder_version"]),
            scheme_digest=str(data["scheme_digest"]),
            calibrator_version=str(data.get("calibrator_version", CALIBRATOR_VERSION)),
        )


@dataclass(frozen=True)
class RawPredictionSignals:
    """Raw log-space prediction signals kept strictly distinct from calibrated probabilities."""

    log_prob_sum: float
    mean_log_prob: float
    stop_log_prob: float | None = None
    min_margin: float = 0.0
    predicted_count: int = 0
    discarded_prob_mass: float = 0.0
    max_discarded_prob_mass: float = 0.0
    step_count: int = 0
    is_truncated: bool = False
    truncated_token_count: int = 0
    hit_slot_cap: bool = False
    flat_head_agreement: float | None = None
    flat_min_support: float | None = None
    flat_exact_agreement: bool | None = None
    lang: str = "unk"
    source: str = "default"

    def __post_init__(self) -> None:
        if (
            isinstance(self.predicted_count, bool)
            or not isinstance(self.predicted_count, int)
            or self.predicted_count < 0
            or self.predicted_count > HARD_MAX_PREDICTED_CODES
        ):
            raise ValueError(
                f"RawPredictionSignals.predicted_count={self.predicted_count!r} violates hard max "
                f"predicted occupation codes [0..{HARD_MAX_PREDICTED_CODES}] (Req 3)."
            )

    @classmethod
    def from_decoded_score(
        cls,
        score: Any,
        *,
        is_truncated: bool = False,
        truncated_token_count: int = 0,
        flat_agreement: Mapping[str, Any] | None = None,
        lang: str = "unk",
        source: str = "default",
    ) -> "RawPredictionSignals":
        flat_jacc = None
        flat_min_sup = None
        flat_exact = None
        if flat_agreement is not None:
            flat_jacc = (
                float(flat_agreement["jaccard"])
                if flat_agreement.get("jaccard") is not None
                else None
            )
            flat_min_sup = (
                float(flat_agreement["flat_min_support"])
                if flat_agreement.get("flat_min_support") is not None
                else None
            )
            if flat_agreement.get("exact_agreement") is not None:
                flat_exact = bool(flat_agreement["exact_agreement"])

        return cls(
            log_prob_sum=float(score.log_prob_sum),
            mean_log_prob=float(score.mean_log_prob),
            stop_log_prob=None if score.stop_log_prob is None else float(score.stop_log_prob),
            min_margin=float(score.min_margin),
            predicted_count=int(score.predicted_count),
            discarded_prob_mass=float(score.discarded_prob_mass),
            max_discarded_prob_mass=float(score.max_discarded_prob_mass),
            step_count=int(score.step_count),
            is_truncated=bool(is_truncated),
            truncated_token_count=int(truncated_token_count),
            hit_slot_cap=bool(score.hit_slot_cap),
            flat_head_agreement=flat_jacc,
            flat_min_support=flat_min_sup,
            flat_exact_agreement=flat_exact,
            lang=str(lang or "unk").strip().lower() or "unk",
            source=str(source or "default").strip() or "default",
        )

    def to_feature_vector(self) -> np.ndarray:
        has_stop = 1.0 if self.stop_log_prob is not None else 0.0
        stop_lp = float(self.stop_log_prob) if self.stop_log_prob is not None else 0.0
        has_flat = 1.0 if self.flat_head_agreement is not None else 0.0
        flat_ag = float(self.flat_head_agreement) if self.flat_head_agreement is not None else 0.0
        return np.array(
            [
                float(self.mean_log_prob),
                float(self.log_prob_sum),
                stop_lp,
                has_stop,
                float(self.min_margin),
                float(self.predicted_count),
                float(self.discarded_prob_mass),
                1.0 if self.is_truncated else 0.0,
                1.0 if self.hit_slot_cap else 0.0,
                flat_ag,
                has_flat,
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_prob_sum": self.log_prob_sum,
            "mean_log_prob": self.mean_log_prob,
            "stop_log_prob": self.stop_log_prob,
            "min_margin": self.min_margin,
            "predicted_count": self.predicted_count,
            "discarded_prob_mass": self.discarded_prob_mass,
            "max_discarded_prob_mass": self.max_discarded_prob_mass,
            "step_count": self.step_count,
            "is_truncated": self.is_truncated,
            "truncated_token_count": self.truncated_token_count,
            "hit_slot_cap": self.hit_slot_cap,
            "flat_head_agreement": self.flat_head_agreement,
            "flat_min_support": self.flat_min_support,
            "flat_exact_agreement": self.flat_exact_agreement,
            "lang": self.lang,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RawPredictionSignals":
        return cls(
            log_prob_sum=float(data["log_prob_sum"]),
            mean_log_prob=float(data["mean_log_prob"]),
            stop_log_prob=None if data.get("stop_log_prob") is None else float(data["stop_log_prob"]),
            min_margin=float(data.get("min_margin", 0.0)),
            predicted_count=int(data.get("predicted_count", 0)),
            discarded_prob_mass=float(data.get("discarded_prob_mass", 0.0)),
            max_discarded_prob_mass=float(data.get("max_discarded_prob_mass", 0.0)),
            step_count=int(data.get("step_count", 0)),
            is_truncated=bool(data.get("is_truncated", False)),
            truncated_token_count=int(data.get("truncated_token_count", 0)),
            hit_slot_cap=bool(data.get("hit_slot_cap", False)),
            flat_head_agreement=(
                None if data.get("flat_head_agreement") is None else float(data["flat_head_agreement"])
            ),
            flat_min_support=(
                None if data.get("flat_min_support") is None else float(data["flat_min_support"])
            ),
            flat_exact_agreement=(
                None if data.get("flat_exact_agreement") is None else bool(data["flat_exact_agreement"])
            ),
            lang=str(data.get("lang", "unk")),
            source=str(data.get("source", "default")),
        )


@dataclass(frozen=True)
class ThresholdSelectionResult:
    """Result of selecting a calibrated acceptance threshold for an error budget."""

    threshold: float
    error_budget: float
    empirical_error_rate: float
    accepted_accuracy: float
    accepted_count: int
    total_count: int
    coverage: float
    wilson_error_ucb: float
    meets_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "error_budget": self.error_budget,
            "empirical_error_rate": self.empirical_error_rate,
            "accepted_accuracy": self.accepted_accuracy,
            "accepted_count": self.accepted_count,
            "total_count": self.total_count,
            "coverage": self.coverage,
            "wilson_error_ucb": self.wilson_error_ucb,
            "meets_budget": self.meets_budget,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ThresholdSelectionResult":
        return cls(
            threshold=float(data["threshold"]),
            error_budget=float(data["error_budget"]),
            empirical_error_rate=float(data["empirical_error_rate"]),
            accepted_accuracy=float(data["accepted_accuracy"]),
            accepted_count=int(data["accepted_count"]),
            total_count=int(data["total_count"]),
            coverage=float(data["coverage"]),
            wilson_error_ucb=float(data["wilson_error_ucb"]),
            meets_budget=bool(data["meets_budget"]),
        )


def select_threshold_for_error_budget(
    probs: Sequence[float] | np.ndarray,
    y_correct: Sequence[int | bool] | np.ndarray,
    *,
    error_budget: float,
    use_wilson_ucb: bool = False,
    z: float = WILSON_Z_95,
    min_accepted: int = 1,
) -> ThresholdSelectionResult:
    """Choose the lowest probability threshold achieving ``error <= error_budget`` on accepted rows."""
    if not (0.0 <= error_budget <= 1.0):
        raise ValueError(f"error_budget must be in [0, 1], got {error_budget}.")
    p_arr = np.asarray(probs, dtype=np.float64).reshape(-1)
    y_arr = (np.asarray(y_correct, dtype=np.float64).reshape(-1) > 0.5).astype(np.int64)
    total = int(len(p_arr))
    if total == 0:
        raise ValueError("Cannot select threshold on empty calibration split.")
    if len(y_arr) != total:
        raise ValueError(f"probs length ({total}) != y_correct length ({len(y_arr)}).")

    unique_thresholds = sorted({float(v) for v in p_arr})
    best: ThresholdSelectionResult | None = None

    for tau in unique_thresholds:
        mask = p_arr >= tau
        accepted = int(np.sum(mask))
        if accepted < min_accepted:
            continue
        correct_acc = int(np.sum(y_arr[mask]))
        errors_acc = accepted - correct_acc
        err_rate = errors_acc / accepted
        err_ucb = wilson_upper_bound(errors_acc, accepted, z=z)
        criterion = err_ucb if use_wilson_ucb else err_rate

        if criterion <= error_budget + 1e-12:
            # Lowest threshold meeting budget maximizes coverage.
            best = ThresholdSelectionResult(
                threshold=float(tau),
                error_budget=float(error_budget),
                empirical_error_rate=float(err_rate),
                accepted_accuracy=float(1.0 - err_rate),
                accepted_count=accepted,
                total_count=total,
                coverage=float(accepted / total),
                wilson_error_ucb=float(err_ucb),
                meets_budget=True,
            )
            break

    if best is not None:
        return best

    # No threshold met the error budget -> safely route all rows to review (tau = 1.0).
    return ThresholdSelectionResult(
        threshold=1.0,
        error_budget=float(error_budget),
        empirical_error_rate=0.0,
        accepted_accuracy=1.0,
        accepted_count=0,
        total_count=total,
        coverage=0.0,
        wilson_error_ucb=1.0,
        meets_budget=False,
    )


def _compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    if len(probs) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(probs))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_conf = float(np.mean(probs[mask]))
        avg_acc = float(np.mean(y_true[mask]))
        ece += (cnt / n) * abs(avg_conf - avg_acc)
    return float(ece)


class SetCorrectnessCalibrator:
    """Whole-set correctness calibrator with per-language fits and global fallback."""

    def __init__(
        self,
        *,
        binding: CalibrationBinding,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        global_weights: np.ndarray,
        global_bias: float,
        min_lang_samples: int = 50,
        l2_reg: float = 1.0,
        language_models: Mapping[str, Mapping[str, Any]] | None = None,
        language_sample_counts: Mapping[str, int] | None = None,
        global_threshold: float | None = None,
        language_thresholds: Mapping[str, float] | None = None,
        error_budget: float | None = None,
        threshold_summary: Mapping[str, Any] | None = None,
    ):
        self.binding = binding
        self.feature_names = _SET_FEATURE_NAMES
        self.feature_mean = np.asarray(feature_mean, dtype=np.float64).reshape(-1)
        self.feature_std = np.asarray(feature_std, dtype=np.float64).reshape(-1)
        self.global_weights = np.asarray(global_weights, dtype=np.float64).reshape(-1)
        self.global_bias = float(global_bias)
        self.min_lang_samples = int(min_lang_samples)
        self.l2_reg = float(l2_reg)
        self.language_models: dict[str, dict[str, Any]] = {
            str(lang): {
                "weights": np.asarray(m["weights"], dtype=np.float64).reshape(-1),
                "bias": float(m["bias"]),
                "sample_count": int(m.get("sample_count", 0)),
            }
            for lang, m in (language_models or {}).items()
        }
        self.language_sample_counts: dict[str, int] = {
            str(k): int(v) for k, v in (language_sample_counts or {}).items()
        }
        self.global_threshold = None if global_threshold is None else float(global_threshold)
        self.language_thresholds: dict[str, float] = {
            str(k): float(v) for k, v in (language_thresholds or {}).items()
        }
        self.error_budget = None if error_budget is None else float(error_budget)
        self.threshold_summary = dict(threshold_summary) if threshold_summary is not None else None

    @classmethod
    def fit(
        cls,
        signals: Sequence[RawPredictionSignals],
        y_correct: Sequence[int | bool],
        *,
        weights_digest: str,
        decoder_version: str,
        scheme_digest: str,
        min_lang_samples: int = 50,
        l2_reg: float = 1.0,
        error_budget: float | None = None,
        per_language_thresholds: bool = False,
        use_wilson_ucb: bool = False,
        split_name: str | None = None,
    ) -> "SetCorrectnessCalibrator":
        """Fit global + per-language regularized logistic calibrator on natural calibration holdout."""
        if split_name is not None:
            validate_holdout_split_name(split_name, purpose="calibration")
        if not signals:
            raise ValueError("Cannot fit SetCorrectnessCalibrator on empty signals.")
        if len(signals) != len(y_correct):
            raise ValueError(
                f"signals length ({len(signals)}) != y_correct length ({len(y_correct)})."
            )

        X_raw = np.vstack([s.to_feature_vector() for s in signals])
        y_arr = (np.asarray(y_correct, dtype=np.float64).reshape(-1) > 0.5).astype(np.float64)

        mean = np.mean(X_raw, axis=0)
        std = np.std(X_raw, axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        X_std = (X_raw - mean) / std

        global_w, global_b = _fit_l2_logistic(X_std, y_arr, l2_reg=l2_reg)

        # Group by normalized language tag; fit per-language model only when support >= min_lang_samples
        # AND both positive and negative outcomes exist (otherwise sparse languages fall back to global).
        lang_indices: dict[str, list[int]] = {}
        for idx, sig in enumerate(signals):
            lang_key = str(sig.lang or "unk").strip().lower() or "unk"
            lang_indices.setdefault(lang_key, []).append(idx)

        language_models: dict[str, dict[str, Any]] = {}
        language_sample_counts: dict[str, int] = {}
        for lang_key, indices in sorted(lang_indices.items()):
            language_sample_counts[lang_key] = len(indices)
            if len(indices) < min_lang_samples:
                continue
            y_lang = y_arr[indices]
            if float(np.sum(y_lang)) == 0.0 or float(np.sum(y_lang)) == float(len(indices)):
                continue
            X_lang = X_std[indices]
            w_lang, b_lang = _fit_l2_logistic(X_lang, y_lang, l2_reg=l2_reg)
            language_models[lang_key] = {
                "weights": w_lang,
                "bias": b_lang,
                "sample_count": len(indices),
            }

        binding = CalibrationBinding(
            weights_digest=str(weights_digest),
            decoder_version=str(decoder_version),
            scheme_digest=str(scheme_digest),
            calibrator_version=CALIBRATOR_VERSION,
        )
        cal = cls(
            binding=binding,
            feature_mean=mean,
            feature_std=std,
            global_weights=global_w,
            global_bias=global_b,
            min_lang_samples=min_lang_samples,
            l2_reg=l2_reg,
            language_models=language_models,
            language_sample_counts=language_sample_counts,
        )
        if error_budget is not None:
            cal.select_threshold(
                signals,
                y_correct,
                error_budget=error_budget,
                per_language=per_language_thresholds,
                use_wilson_ucb=use_wilson_ucb,
            )
        return cal

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.feature_mean) / self.feature_std

    def predict_proba_one(self, signal: RawPredictionSignals) -> tuple[float, str]:
        """Return ``(calibrated_prob, scope)`` for one prediction's raw signals."""
        x_std = self._standardize(signal.to_feature_vector())
        lang_key = str(signal.lang or "unk").strip().lower() or "unk"
        lang_model = self.language_models.get(lang_key)
        if lang_model is not None:
            logit = float(np.dot(x_std, lang_model["weights"]) + lang_model["bias"])
            return _sigmoid_scalar(logit), f"language:{lang_key}"
        logit = float(np.dot(x_std, self.global_weights) + self.global_bias)
        return _sigmoid_scalar(logit), "global_fallback"

    def predict_proba(self, signals: Sequence[RawPredictionSignals]) -> np.ndarray:
        """Return calibrated whole-set correctness probabilities for a sequence of signals."""
        if not signals:
            return np.zeros((0,), dtype=np.float64)
        return np.array([self.predict_proba_one(sig)[0] for sig in signals], dtype=np.float64)

    def threshold_for_language(self, lang: str) -> float | None:
        lang_key = str(lang or "unk").strip().lower() or "unk"
        if lang_key in self.language_thresholds:
            return self.language_thresholds[lang_key]
        return self.global_threshold

    def select_threshold(
        self,
        signals: Sequence[RawPredictionSignals],
        y_correct: Sequence[int | bool],
        *,
        error_budget: float,
        per_language: bool = False,
        use_wilson_ucb: bool = False,
        z: float = WILSON_Z_95,
        min_accepted: int = 1,
    ) -> ThresholdSelectionResult:
        """Select acceptance threshold(s) on a calibration split for ``error_budget``."""
        probs = self.predict_proba(signals)
        global_res = select_threshold_for_error_budget(
            probs,
            y_correct,
            error_budget=error_budget,
            use_wilson_ucb=use_wilson_ucb,
            z=z,
            min_accepted=min_accepted,
        )
        self.global_threshold = global_res.threshold
        self.error_budget = float(error_budget)
        self.language_thresholds = {}
        per_lang_summary: dict[str, Any] = {}

        if per_language:
            y_arr = np.asarray(y_correct, dtype=np.int64)
            by_lang: dict[str, list[int]] = {}
            for idx, sig in enumerate(signals):
                lang_key = str(sig.lang or "unk").strip().lower() or "unk"
                by_lang.setdefault(lang_key, []).append(idx)
            for lang_key, indices in sorted(by_lang.items()):
                if len(indices) < self.min_lang_samples:
                    continue
                res = select_threshold_for_error_budget(
                    probs[indices],
                    y_arr[indices],
                    error_budget=error_budget,
                    use_wilson_ucb=use_wilson_ucb,
                    z=z,
                    min_accepted=min_accepted,
                )
                self.language_thresholds[lang_key] = res.threshold
                per_lang_summary[lang_key] = res.to_dict()

        self.threshold_summary = {
            "global": global_res.to_dict(),
            "per_language": per_lang_summary,
        }
        return global_res

    def evaluate_calibration(
        self,
        signals: Sequence[RawPredictionSignals],
        y_correct: Sequence[int | bool],
        *,
        threshold: float | None = None,
        n_bins: int = 10,
    ) -> dict[str, Any]:
        """Report accepted accuracy, share accepted, ECE, and Brier overall and by strata."""
        probs = self.predict_proba(signals)
        y_arr = (np.asarray(y_correct, dtype=np.float64).reshape(-1) > 0.5).astype(np.float64)

        def _slice_stats(indices: Sequence[int]) -> dict[str, Any]:
            idx_arr = np.asarray(indices, dtype=np.int64)
            p_sub = probs[idx_arr]
            y_sub = y_arr[idx_arr]
            n = int(len(idx_arr))
            brier = float(np.mean((p_sub - y_sub) ** 2)) if n > 0 else 0.0
            ece = _compute_ece(p_sub, y_sub, n_bins=n_bins)

            if threshold is not None:
                taus = np.full((n,), float(threshold), dtype=np.float64)
            else:
                taus = np.array(
                    [
                        self.threshold_for_language(signals[i].lang)
                        if self.threshold_for_language(signals[i].lang) is not None
                        else 0.5
                        for i in indices
                    ],
                    dtype=np.float64,
                )
            acc_mask = p_sub >= taus
            accepted_n = int(np.sum(acc_mask))
            accepted_accuracy = float(np.mean(y_sub[acc_mask])) if accepted_n > 0 else None
            return {
                "total_count": n,
                "accepted_count": accepted_n,
                "share_accepted": float(accepted_n / n) if n > 0 else 0.0,
                "accepted_accuracy": accepted_accuracy,
                "overall_accuracy": float(np.mean(y_sub)) if n > 0 else 0.0,
                "brier_score": brier,
                "ece": ece,
            }

        all_indices = list(range(len(signals)))
        by_lang: dict[str, list[int]] = {}
        by_source: dict[str, list[int]] = {}
        by_count: dict[str, list[int]] = {}
        for idx, sig in enumerate(signals):
            by_lang.setdefault(sig.lang, []).append(idx)
            by_source.setdefault(sig.source, []).append(idx)
            by_count.setdefault(str(sig.predicted_count), []).append(idx)

        return {
            "overall": _slice_stats(all_indices),
            "by_language": {k: _slice_stats(v) for k, v in sorted(by_lang.items())},
            "by_source": {k: _slice_stats(v) for k, v in sorted(by_source.items())},
            "by_predicted_count": {k: _slice_stats(v) for k, v in sorted(by_count.items())},
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "binding": self.binding.to_dict(),
            "feature_names": list(self.feature_names),
            "feature_mean": self.feature_mean.tolist(),
            "feature_std": self.feature_std.tolist(),
            "global_weights": self.global_weights.tolist(),
            "global_bias": self.global_bias,
            "min_lang_samples": self.min_lang_samples,
            "l2_reg": self.l2_reg,
            "language_models": {
                lang: {
                    "weights": m["weights"].tolist(),
                    "bias": m["bias"],
                    "sample_count": m["sample_count"],
                }
                for lang, m in sorted(self.language_models.items())
            },
            "language_sample_counts": dict(sorted(self.language_sample_counts.items())),
            "global_threshold": self.global_threshold,
            "language_thresholds": dict(sorted(self.language_thresholds.items())),
            "error_budget": self.error_budget,
            "threshold_summary": self.threshold_summary,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        expected_weights_digest: str | None = None,
        expected_decoder_version: str | None = None,
        expected_scheme_digest: str | None = None,
    ) -> "SetCorrectnessCalibrator":
        binding = CalibrationBinding.from_dict(data["binding"])
        binding.verify(
            expected_weights_digest=expected_weights_digest,
            expected_decoder_version=expected_decoder_version,
            expected_scheme_digest=expected_scheme_digest,
        )
        saved_features = tuple(data.get("feature_names", _SET_FEATURE_NAMES))
        if saved_features != _SET_FEATURE_NAMES:
            raise ValueError(
                f"Calibrator feature schema mismatch: got {saved_features}, expected {_SET_FEATURE_NAMES}."
            )
        return cls(
            binding=binding,
            feature_mean=np.asarray(data["feature_mean"], dtype=np.float64),
            feature_std=np.asarray(data["feature_std"], dtype=np.float64),
            global_weights=np.asarray(data["global_weights"], dtype=np.float64),
            global_bias=float(data["global_bias"]),
            min_lang_samples=int(data.get("min_lang_samples", 50)),
            l2_reg=float(data.get("l2_reg", 1.0)),
            language_models=data.get("language_models", {}),
            language_sample_counts=data.get("language_sample_counts", {}),
            global_threshold=data.get("global_threshold"),
            language_thresholds=data.get("language_thresholds", {}),
            error_budget=data.get("error_budget"),
            threshold_summary=data.get("threshold_summary"),
        )

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def load_json(
        cls,
        path: str | Path,
        *,
        expected_weights_digest: str | None = None,
        expected_decoder_version: str | None = None,
        expected_scheme_digest: str | None = None,
    ) -> "SetCorrectnessCalibrator":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(
            raw,
            expected_weights_digest=expected_weights_digest,
            expected_decoder_version=expected_decoder_version,
            expected_scheme_digest=expected_scheme_digest,
        )


@dataclass(frozen=True)
class ReviewRoutingDecision:
    """Structured review routing decision separating raw scores from calibrated probabilities."""

    status: str  # "accepted", "review", "invalid", "incomplete_uri_mapping", "missing", "no_signal", "needs_context"
    needs_review: bool
    reasons: tuple[str, ...]
    calibrated_prob: float | None
    threshold: float | None
    calibration_scope: str | None
    confidence_is_calibrated: bool
    raw_score_summary: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "needs_review": self.needs_review,
            "reasons": list(self.reasons),
            "calibrated_prob": self.calibrated_prob,
            "threshold": self.threshold,
            "calibration_scope": self.calibration_scope,
            "confidence_is_calibrated": self.confidence_is_calibrated,
            "raw_score_summary": self.raw_score_summary,
        }


def route_prediction_for_review(
    *,
    signals: RawPredictionSignals | None = None,
    calibrator: SetCorrectnessCalibrator | None = None,
    threshold: float | None = None,
    input_status: str = "usable",
    input_reason: str | None = None,
    is_invalid_prediction: bool = False,
    has_duplicate_codes: bool = False,
    unmapped_codes: Sequence[str] = (),
    unsupported_codes: Sequence[str] = (),
    max_discarded_prob_mass: float = 0.5,
    route_on_truncation: bool = True,
    route_on_cap_hit: bool = True,
    require_calibrated_confidence: bool = False,
) -> ReviewRoutingDecision:
    """Route predictions to review with explicit reasons; never report raw products as calibrated %."""
    status_norm = str(input_status or "usable").strip().lower()

    # Pre-encoder non-usable decisions carry NO fabricated model confidence.
    if status_norm in {"missing", "no_signal"}:
        reason = input_reason or status_norm
        return ReviewRoutingDecision(
            status=status_norm,
            needs_review=False,
            reasons=(reason,),
            calibrated_prob=None,
            threshold=None,
            calibration_scope=None,
            confidence_is_calibrated=False,
            raw_score_summary=None,
        )

    if status_norm == "needs_context":
        reason = input_reason or "needs_context"
        return ReviewRoutingDecision(
            status="needs_context",
            needs_review=True,
            reasons=(reason,),
            calibrated_prob=None,
            threshold=None,
            calibration_scope=None,
            confidence_is_calibrated=False,
            raw_score_summary=None,
        )

    if status_norm == "needs_review":
        reason = input_reason or "input_needs_review"
        return ReviewRoutingDecision(
            status="review",
            needs_review=True,
            reasons=(reason,),
            calibrated_prob=None,
            threshold=None,
            calibration_scope=None,
            confidence_is_calibrated=False,
            raw_score_summary=signals.to_dict() if signals is not None else None,
        )

    reasons: list[str] = []
    if is_invalid_prediction:
        reasons.append("invalid_prediction")
    if has_duplicate_codes:
        reasons.append("duplicate_prediction")
    if unmapped_codes:
        reasons.append("incomplete_uri_mapping")
    if unsupported_codes:
        reasons.append("unsupported_code")
    if signals is not None:
        if route_on_truncation and signals.is_truncated:
            reasons.append("truncated_input")
        if route_on_cap_hit and signals.hit_slot_cap:
            reasons.append("hit_slot_cap")
        if signals.discarded_prob_mass > max_discarded_prob_mass:
            reasons.append("high_discarded_prob_mass")

    calibrated_prob: float | None = None
    calibration_scope: str | None = None
    eff_threshold: float | None = threshold
    confidence_is_calibrated = False

    if calibrator is not None and signals is not None:
        calibrated_prob, calibration_scope = calibrator.predict_proba_one(signals)
        confidence_is_calibrated = True
        if eff_threshold is None:
            eff_threshold = calibrator.threshold_for_language(signals.lang)
        if eff_threshold is not None and calibrated_prob < eff_threshold:
            reasons.append("low_calibrated_confidence")
    elif require_calibrated_confidence:
        reasons.append("uncalibrated_confidence")

    unique_reasons = tuple(dict.fromkeys(reasons))

    if is_invalid_prediction:
        final_status = "invalid"
        needs_review = True
    elif unmapped_codes:
        final_status = "incomplete_uri_mapping"
        needs_review = True
    elif unique_reasons:
        final_status = "review"
        needs_review = True
    else:
        final_status = "accepted"
        needs_review = False

    return ReviewRoutingDecision(
        status=final_status,
        needs_review=needs_review,
        reasons=unique_reasons,
        calibrated_prob=calibrated_prob,
        threshold=eff_threshold,
        calibration_scope=calibration_scope,
        confidence_is_calibrated=confidence_is_calibrated,
        raw_score_summary=signals.to_dict() if signals is not None else None,
    )


@dataclass(frozen=True)
class AbstentionDecision:
    """Three-band N4 abstention routing decision with shadow-mode separation."""

    band: str  # active action: "auto_reject" (only when shadow_mode=False), "review", or "decode"
    shadow_band: str  # counterfactual 3-band output: "auto_reject", "review", or "decode"
    would_auto_reject: bool
    shadow_mode: bool
    p_no_signal: float
    auto_reject_threshold: float
    review_threshold: float
    calibration_scope: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "band": self.band,
            "shadow_band": self.shadow_band,
            "would_auto_reject": self.would_auto_reject,
            "shadow_mode": self.shadow_mode,
            "p_no_signal": self.p_no_signal,
            "auto_reject_threshold": self.auto_reject_threshold,
            "review_threshold": self.review_threshold,
            "calibration_scope": self.calibration_scope,
        }


@dataclass(frozen=True)
class AbstentionActivationCheck:
    """Wilson UCB false-rejection gate determining whether N4 auto-reject may leave shadow mode."""

    eligible_for_activation: bool
    false_rejection_budget: float
    false_rejection_rate: float
    false_rejection_ucb: float
    usable_false_rejections: int
    total_usable: int
    min_usable_samples: int
    no_signal_precision: float | None
    no_signal_recall: float | None
    review_rate: float
    blocking_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible_for_activation": self.eligible_for_activation,
            "false_rejection_budget": self.false_rejection_budget,
            "false_rejection_rate": self.false_rejection_rate,
            "false_rejection_ucb": self.false_rejection_ucb,
            "usable_false_rejections": self.usable_false_rejections,
            "total_usable": self.total_usable,
            "min_usable_samples": self.min_usable_samples,
            "no_signal_precision": self.no_signal_precision,
            "no_signal_recall": self.no_signal_recall,
            "review_rate": self.review_rate,
            "blocking_reasons": list(self.blocking_reasons),
        }


class AbstentionCalibrator:
    """N4 shadow-mode 3-band abstention calibrator with Wilson UCB false-rejection gating."""

    def __init__(
        self,
        *,
        weights_digest: str,
        policy_version: str,
        scheme_digest: str,
        global_slope: float,
        global_bias: float,
        auto_reject_threshold: float = 0.95,
        review_threshold: float = 0.50,
        false_rejection_budget: float = 0.01,
        shadow_mode: bool = True,
        min_lang_samples: int = 50,
        language_models: Mapping[str, Mapping[str, Any]] | None = None,
        abstention_version: str = ABSTENTION_CALIBRATOR_VERSION,
        last_activation_check: Mapping[str, Any] | None = None,
    ):
        if not (0.0 <= review_threshold <= auto_reject_threshold <= 1.0):
            raise ValueError(
                f"Expected 0 <= review_threshold ({review_threshold}) "
                f"<= auto_reject_threshold ({auto_reject_threshold}) <= 1."
            )
        if not (0.0 <= false_rejection_budget <= 1.0):
            raise ValueError(
                f"false_rejection_budget must be in [0, 1], got {false_rejection_budget}."
            )
        self.weights_digest = str(weights_digest)
        self.policy_version = str(policy_version)
        self.scheme_digest = str(scheme_digest)
        self.abstention_version = str(abstention_version)
        self.global_slope = float(global_slope)
        self.global_bias = float(global_bias)
        self.auto_reject_threshold = float(auto_reject_threshold)
        self.review_threshold = float(review_threshold)
        self.false_rejection_budget = float(false_rejection_budget)
        self.shadow_mode = bool(shadow_mode)
        self.min_lang_samples = int(min_lang_samples)
        self.language_models: dict[str, dict[str, Any]] = {
            str(lang): {
                "slope": float(m["slope"]),
                "bias": float(m["bias"]),
                "sample_count": int(m.get("sample_count", 0)),
            }
            for lang, m in (language_models or {}).items()
        }
        self.last_activation_check = dict(last_activation_check) if last_activation_check else None

    @classmethod
    def fit(
        cls,
        raw_scores: Sequence[float],
        y_is_no_signal: Sequence[int | bool],
        *,
        weights_digest: str,
        policy_version: str,
        scheme_digest: str,
        langs: Sequence[str] | None = None,
        auto_reject_threshold: float = 0.95,
        review_threshold: float = 0.50,
        false_rejection_budget: float = 0.01,
        min_lang_samples: int = 50,
        l2_reg: float = 1.0,
        shadow_mode: bool = True,
        split_name: str | None = None,
    ) -> "AbstentionCalibrator":
        """Fit 1D Platt-scaled abstention calibrator (default ``shadow_mode=True``)."""
        if split_name is not None:
            validate_holdout_split_name(split_name, purpose="abstention_calibration")
        scores_arr = np.asarray(raw_scores, dtype=np.float64).reshape(-1, 1)
        y_arr = (np.asarray(y_is_no_signal, dtype=np.float64).reshape(-1) > 0.5).astype(np.float64)
        if scores_arr.shape[0] == 0:
            raise ValueError("Cannot fit AbstentionCalibrator on empty data.")
        if scores_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("raw_scores and y_is_no_signal must have identical lengths.")

        w_global, b_global = _fit_l2_logistic(scores_arr, y_arr, l2_reg=l2_reg)

        language_models: dict[str, dict[str, Any]] = {}
        if langs is not None:
            if len(langs) != len(y_arr):
                raise ValueError("langs must have the same length as raw_scores.")
            by_lang: dict[str, list[int]] = {}
            for idx, lang in enumerate(langs):
                key = str(lang or "unk").strip().lower() or "unk"
                by_lang.setdefault(key, []).append(idx)
            for lang_key, indices in sorted(by_lang.items()):
                if len(indices) < min_lang_samples:
                    continue
                y_sub = y_arr[indices]
                if float(np.sum(y_sub)) == 0.0 or float(np.sum(y_sub)) == float(len(indices)):
                    continue
                w_l, b_l = _fit_l2_logistic(scores_arr[indices], y_sub, l2_reg=l2_reg)
                language_models[lang_key] = {
                    "slope": float(w_l[0]),
                    "bias": float(b_l),
                    "sample_count": len(indices),
                }

        return cls(
            weights_digest=weights_digest,
            policy_version=policy_version,
            scheme_digest=scheme_digest,
            global_slope=float(w_global[0]),
            global_bias=float(b_global),
            auto_reject_threshold=auto_reject_threshold,
            review_threshold=review_threshold,
            false_rejection_budget=false_rejection_budget,
            shadow_mode=shadow_mode,
            min_lang_samples=min_lang_samples,
            language_models=language_models,
        )

    def predict_no_signal_prob(self, raw_score: float, *, lang: str = "unk") -> tuple[float, str]:
        lang_key = str(lang or "unk").strip().lower() or "unk"
        lang_m = self.language_models.get(lang_key)
        if lang_m is not None:
            logit = lang_m["slope"] * float(raw_score) + lang_m["bias"]
            return _sigmoid_scalar(logit), f"language:{lang_key}"
        logit = self.global_slope * float(raw_score) + self.global_bias
        return _sigmoid_scalar(logit), "global_fallback"

    def decide(self, raw_score: float, *, lang: str = "unk") -> AbstentionDecision:
        """Route one example into 3 bands while enforcing shadow mode by default."""
        p_ns, scope = self.predict_no_signal_prob(raw_score, lang=lang)
        if p_ns >= self.auto_reject_threshold:
            shadow_band = "auto_reject"
            would_auto_reject = True
            active_band = "review" if self.shadow_mode else "auto_reject"
        elif p_ns >= self.review_threshold:
            shadow_band = "review"
            would_auto_reject = False
            active_band = "review"
        else:
            shadow_band = "decode"
            would_auto_reject = False
            active_band = "decode"

        return AbstentionDecision(
            band=active_band,
            shadow_band=shadow_band,
            would_auto_reject=would_auto_reject,
            shadow_mode=self.shadow_mode,
            p_no_signal=p_ns,
            auto_reject_threshold=self.auto_reject_threshold,
            review_threshold=self.review_threshold,
            calibration_scope=scope,
        )

    def check_activation_gate(
        self,
        raw_scores: Sequence[float],
        y_is_no_signal: Sequence[int | bool],
        *,
        langs: Sequence[str] | None = None,
        z: float = WILSON_Z_95,
        min_usable_samples: int = 100,
        split_name: str | None = None,
    ) -> AbstentionActivationCheck:
        """Evaluate Wilson UCB false-rejection gate on real held-out labeled records."""
        if split_name is not None:
            validate_holdout_split_name(split_name, purpose="abstention_activation")
        if len(raw_scores) != len(y_is_no_signal):
            raise ValueError("raw_scores and y_is_no_signal must have identical lengths.")
        lang_list = list(langs) if langs is not None else ["unk"] * len(raw_scores)
        if len(lang_list) != len(raw_scores):
            raise ValueError("langs must have the same length as raw_scores.")

        total = len(raw_scores)
        total_usable = 0
        total_no_signal = 0
        usable_false_rejects = 0
        true_auto_rejects = 0
        review_count = 0

        for score, y_ns, lang in zip(raw_scores, y_is_no_signal, lang_list):
            p_ns, _ = self.predict_no_signal_prob(score, lang=lang)
            is_ns = bool(y_ns)
            if is_ns:
                total_no_signal += 1
            else:
                total_usable += 1

            if p_ns >= self.auto_reject_threshold:
                if is_ns:
                    true_auto_rejects += 1
                else:
                    usable_false_rejects += 1
            elif p_ns >= self.review_threshold:
                review_count += 1

        fr_rate = usable_false_rejects / total_usable if total_usable > 0 else 1.0
        fr_ucb = wilson_upper_bound(usable_false_rejects, total_usable, z=z)
        total_auto = true_auto_rejects + usable_false_rejects
        precision = (true_auto_rejects / total_auto) if total_auto > 0 else None
        recall = (true_auto_rejects / total_no_signal) if total_no_signal > 0 else None
        review_rate = review_count / total if total > 0 else 0.0

        reasons: list[str] = []
        if total_usable < min_usable_samples:
            reasons.append(
                f"sparse_usable_evidence:{total_usable}<{min_usable_samples}"
            )
        if fr_ucb > self.false_rejection_budget:
            reasons.append(
                f"false_rejection_ucb_exceeds_budget:{fr_ucb:.4f}>{self.false_rejection_budget:.4f}"
            )

        eligible = len(reasons) == 0
        check = AbstentionActivationCheck(
            eligible_for_activation=eligible,
            false_rejection_budget=self.false_rejection_budget,
            false_rejection_rate=float(fr_rate),
            false_rejection_ucb=float(fr_ucb),
            usable_false_rejections=usable_false_rejects,
            total_usable=total_usable,
            min_usable_samples=int(min_usable_samples),
            no_signal_precision=precision,
            no_signal_recall=recall,
            review_rate=float(review_rate),
            blocking_reasons=tuple(reasons),
        )
        self.last_activation_check = check.to_dict()
        return check

    def activate(
        self,
        raw_scores: Sequence[float],
        y_is_no_signal: Sequence[int | bool],
        *,
        langs: Sequence[str] | None = None,
        z: float = WILSON_Z_95,
        min_usable_samples: int = 100,
        raise_on_fail: bool = False,
        split_name: str | None = None,
    ) -> AbstentionActivationCheck:
        """Attempt to leave shadow mode; stays in review-only shadow mode if UCB gate fails."""
        check = self.check_activation_gate(
            raw_scores,
            y_is_no_signal,
            langs=langs,
            z=z,
            min_usable_samples=min_usable_samples,
            split_name=split_name,
        )
        if check.eligible_for_activation:
            self.shadow_mode = False
        else:
            self.shadow_mode = True
            if raise_on_fail:
                raise ValueError(
                    "Refusing to activate auto-rejection; staying in shadow mode: "
                    + ", ".join(check.blocking_reasons)
                )
        return check

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights_digest": self.weights_digest,
            "policy_version": self.policy_version,
            "scheme_digest": self.scheme_digest,
            "abstention_version": self.abstention_version,
            "global_slope": self.global_slope,
            "global_bias": self.global_bias,
            "auto_reject_threshold": self.auto_reject_threshold,
            "review_threshold": self.review_threshold,
            "false_rejection_budget": self.false_rejection_budget,
            "shadow_mode": self.shadow_mode,
            "min_lang_samples": self.min_lang_samples,
            "language_models": dict(sorted(self.language_models.items())),
            "last_activation_check": self.last_activation_check,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        expected_weights_digest: str | None = None,
        expected_policy_version: str | None = None,
        expected_scheme_digest: str | None = None,
    ) -> "AbstentionCalibrator":
        if expected_weights_digest is not None and str(data["weights_digest"]) != str(expected_weights_digest):
            raise ValueError(
                f"Abstention calibrator weights_digest mismatch: {data['weights_digest']!r} "
                f"!= {expected_weights_digest!r}."
            )
        if expected_policy_version is not None and str(data["policy_version"]) != str(expected_policy_version):
            raise ValueError(
                f"Abstention calibrator policy_version mismatch: {data['policy_version']!r} "
                f"!= {expected_policy_version!r}."
            )
        if expected_scheme_digest is not None and str(data["scheme_digest"]) != str(expected_scheme_digest):
            raise ValueError(
                f"Abstention calibrator scheme_digest mismatch: {data['scheme_digest']!r} "
                f"!= {expected_scheme_digest!r}."
            )
        return cls(
            weights_digest=str(data["weights_digest"]),
            policy_version=str(data["policy_version"]),
            scheme_digest=str(data["scheme_digest"]),
            abstention_version=str(data.get("abstention_version", ABSTENTION_CALIBRATOR_VERSION)),
            global_slope=float(data["global_slope"]),
            global_bias=float(data["global_bias"]),
            auto_reject_threshold=float(data["auto_reject_threshold"]),
            review_threshold=float(data["review_threshold"]),
            false_rejection_budget=float(data["false_rejection_budget"]),
            shadow_mode=bool(data.get("shadow_mode", True)),
            min_lang_samples=int(data.get("min_lang_samples", 50)),
            language_models=data.get("language_models", {}),
            last_activation_check=data.get("last_activation_check"),
        )

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def load_json(
        cls,
        path: str | Path,
        *,
        expected_weights_digest: str | None = None,
        expected_policy_version: str | None = None,
        expected_scheme_digest: str | None = None,
    ) -> "AbstentionCalibrator":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(
            raw,
            expected_weights_digest=expected_weights_digest,
            expected_policy_version=expected_policy_version,
            expected_scheme_digest=expected_scheme_digest,
        )
