"""histocc.layers package exports.

Uses PEP 562 lazy attribute loading so pure-Python helpers (such as
``compute_canine_downsampled_padding_mask``) can be imported without requiring
PyTorch at package import time, while preserving all existing exports.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "TransformerDecoder": (".decoder", "TransformerDecoder"),
    "TokenEmbedding": (".decoder", "TokenEmbedding"),
    "PositionalEncoding": (".decoder", "PositionalEncoding"),
    "compute_canine_downsampled_padding_mask": (
        ".decoder",
        "compute_canine_downsampled_padding_mask",
    ),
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
