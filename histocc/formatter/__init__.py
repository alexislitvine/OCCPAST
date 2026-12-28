"""histocc.formatter package exports.

Uses PEP 562 lazy attribute loading so pure-Python submodules (such as
``histocc.formatter.constants`` and ``histocc.formatter.general_purpose``)
can be imported when optional dependencies like ``pandas`` are absent, while
preserving every existing public export of ``histocc.formatter``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .constants import BOS_IDX, EOS_IDX, PAD_IDX, SEP_IDX, UNK_IDX

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MAP_HISCO_IDX": (".hisco", "MAP_HISCO_IDX"),
    "MAP_IDX_HISCO": (".hisco", "MAP_IDX_HISCO"),
    "BlockyHISCOFormatter": (".hisco", "BlockyHISCOFormatter"),
    "blocky5": (".hisco", "blocky5"),
    "hisco_blocky5": (".hisco", "hisco_blocky5"),
    "MAP_OCC1950_IDX": (".occ1950", "MAP_OCC1950_IDX"),
    "MAP_IDX_OCC1950": (".occ1950", "MAP_IDX_OCC1950"),
    "BlockyOCC1950Formatter": (".occ1950", "BlockyOCC1950Formatter"),
    "occ1950_blocky1": (".occ1950", "occ1950_blocky1"),
    "occ1950_blocky2": (".occ1950", "occ1950_blocky2"),
    "BlockyFormatter": (".general_purpose", "BlockyFormatter"),
    "construct_finetune_formatter": (".general_purpose", "construct_finetune_formatter"),
    "construct_general_purpose_formatter": (
        ".general_purpose",
        "construct_general_purpose_formatter",
    ),
    "construct_pst2_v2_formatter": (
        ".general_purpose",
        "construct_pst2_v2_formatter",
    ),
}

__all__ = [
    "UNK_IDX",
    "PAD_IDX",
    "BOS_IDX",
    "EOS_IDX",
    "SEP_IDX",
    *_LAZY_EXPORTS.keys(),
]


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
