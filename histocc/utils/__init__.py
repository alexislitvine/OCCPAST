"""histocc.utils package exports.

Uses PEP 562 lazy attribute loading so pure-Python submodules (such as
``histocc.utils.decoder``, ``histocc.utils.metrics``, ``histocc.utils.io``)
can be imported when optional dependencies like ``torch`` or ``pandas`` are
absent, while preserving every existing public export of ``histocc.utils``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "create_mask": (".masking", "create_mask"),
    "Averager": (".metrics", "Averager"),
    "seq2seq_sequence_accuracy": (".metrics", "seq2seq_sequence_accuracy"),
    "order_invariant_accuracy": (".metrics", "order_invariant_accuracy"),
    "wandb_init": (".log_util", "wandb_init"),
    "update_summary": (".log_util", "update_summary"),
    "greedy_decode": (".decoder", "greedy_decode"),
    "load_states": (".io", "load_states"),
    "prepare_finetuning_data": (".io", "prepare_finetuning_data"),
    "setup_finetuning_datasets": (".io", "setup_finetuning_datasets"),
    "load_hisco_descriptions": (".descriptions", "load_hisco_descriptions"),
    "load_descriptions_from_csv": (".descriptions", "load_descriptions_from_csv"),
    "load_descriptions_from_dataframe": (".descriptions", "load_descriptions_from_dataframe"),
    "load_descriptions_from_dict": (".descriptions", "load_descriptions_from_dict"),
    "get_hisco_description": (".descriptions", "get_hisco_description"),
    "get_description": (".descriptions", "get_description"),
    "create_code_to_description_mapping": (".descriptions", "create_code_to_description_mapping"),
    "add_descriptions_to_dataframe": (".descriptions", "add_descriptions_to_dataframe"),
    "format_input_with_description": (".descriptions", "format_input_with_description"),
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
