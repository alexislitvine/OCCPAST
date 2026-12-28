"""histocc.loss package exports.

Uses PEP 562 lazy attribute loading so pure-Python helpers in
``histocc.loss.order_invariant`` and ``histocc.loss.mixer`` can be imported
without requiring PyTorch at package import time, while preserving every
existing public export of ``histocc.loss``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Legacy exports (preserved for archived runs & compatibility)
    "Seq2SeqCrossEntropy": (".sequence_loss", "Seq2SeqCrossEntropy"),
    "OrderInvariantSeq2SeqCrossEntropy": (".order_invariant", "OrderInvariantSeq2SeqCrossEntropy"),
    "BlockOrderInvariantLoss": (".order_invariant", "BlockOrderInvariantLoss"),
    "LossMixer": (".mixer", "LossMixer"),
    # Package E PST2 v2 canonical sequence & mixer objectives
    "CanonicalPST2TargetBatch": (".order_invariant", "CanonicalPST2TargetBatch"),
    "build_canonical_pst2_targets_and_masks": (
        ".order_invariant",
        "build_canonical_pst2_targets_and_masks",
    ),
    "CanonicalPST2SequenceLoss": (".order_invariant", "CanonicalPST2SequenceLoss"),
    "PST2MixerLoss": (".mixer", "PST2MixerLoss"),
    "measure_encoder_grad_contributions": (".mixer", "measure_encoder_grad_contributions"),
    "normalize_grad_contribution_shares": (".mixer", "normalize_grad_contribution_shares"),
}

__all__ = [*_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
