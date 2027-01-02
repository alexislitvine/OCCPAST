"""Pre-tokenization training samplers and exposure budget tools (Package D2).

Provides:
- ``DistributedLanguageBalancedSampler`` (and legacy alias
  ``LanguageBalancedBatchSampler``): preserves existing language-balanced
  sampling while fixing deterministic epoch advancement in single-process runs
  and guarding ``torch`` imports lazily.
- ``JointStratifiedBatchSampler``: selects indices BEFORE tokenization jointly
  by ``(lang, source_family, distinct_code_count)`` using a single deterministic
  global batch plan sharded cleanly across ranks (``num_replicas``, ``rank``,
  ``epoch``). Supports:
    * Binding ``>=0.90`` multi-occupation (``>=2`` distinct explicitly annotated
      PST2 codes) training draw quota under ``pst2_v2`` (Req 3), enforced on
      every rank, every micro-batch, and every global optimizer batch, with
      fail-fast pre-training infeasibility validation.
    * Gentle configurable boost for under-represented multi-code counts.
    * Hard repeat cap per source family.
    * Smoothed language weights (power smoothing ``count**alpha``).
    * Hard translation share cap and synthetic share cap.
    * Integrated N3 negative exposure cap (0% default; archived synthetics
      counted inside synthetic negative cap; negatives excluded from multi-job
      quotas and never allowed to dilute the realized ``>=0.90`` quota).
    * Deterministic single-process epoch advancement and checkpoint cursor
      ``state_dict`` / ``load_state_dict`` support.
- ``SamplerAuditReport``: logs actual draws, distinct source families/parents,
  per-language, per-source, and per-family repeat accounting, code-count
  distribution, language distribution, and translation/synthetic/negative shares.
- ``estimate_exposure_budget``: calculates total examples seen and per-family
  exposure across piecewise gradient-accumulation schedules before launch.

Pure-Python core: importable without ``torch`` or ``pandas``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import heapq
import math
import random
from typing import Any, Iterator, Mapping, Sequence

from .input_profiles import is_missing_raw_value, normalize_language_tag
from .negative_pool import (
    NEGATIVE_POOL_OUTCOME_ALIASES,
    PILOT_MAX_SYNTHETIC_NEGATIVE_SHARE,
    NegativeExposureController,
    is_training_eligible_negative_split,
    origin_implies_synthetic,
)
from .pst2_lookup import parse_pst2_curies
from .provenance import ProvenanceError

try:
    import torch
    import torch.distributed as dist
    from torch.utils.data import Sampler as _TorchSampler

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python environments without torch
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    _HAS_TORCH = False

    class _TorchSampler:  # type: ignore[no-redef]
        """Minimal fallback base class when PyTorch is not installed."""

        def __class_getitem__(cls, item: Any) -> type:
            return cls


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _resolve_world_and_rank(
    num_replicas: int | None,
    rank: int | None,
) -> tuple[int, int]:
    if num_replicas is None:
        if _HAS_TORCH and dist is not None and dist.is_available() and dist.is_initialized():
            num_replicas = dist.get_world_size()
        else:
            num_replicas = 1
    if rank is None:
        if _HAS_TORCH and dist is not None and dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
        else:
            rank = 0
    num_replicas = int(num_replicas)
    rank = int(rank)
    if num_replicas < 1:
        raise ValueError(f"num_replicas must be >= 1; got {num_replicas}.")
    if rank < 0 or rank >= num_replicas:
        raise ValueError(f"Invalid rank {rank}, expected in [0, {num_replicas - 1}].")
    return num_replicas, rank


def _make_plan_rng(seed: int, epoch: int, *, salt: str = "global_plan") -> random.Random:
    payload = f"{int(seed)}|{int(epoch)}|{salt}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _parse_bool(value: object, *, default: bool = False) -> bool:
    if is_missing_raw_value(value):
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return int(value) != 0
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n", ""}:
        return False
    return default


def _extract_column_values(dataset: Any, column: str) -> list[Any] | None:
    if hasattr(dataset, "frame") and dataset.frame is not None:
        frame = dataset.frame
        if isinstance(frame, Mapping):
            if column in frame:
                return list(frame[column])
            return None
        cols = getattr(frame, "columns", None)
        if cols is not None and column in cols:
            col = frame[column]
            return col.tolist() if hasattr(col, "tolist") else list(col)
    if hasattr(dataset, "records") and dataset.records is not None:
        records = dataset.records
        if records and isinstance(records[0], Mapping) and column in records[0]:
            return [r.get(column) for r in records]
    return None


# ---------------------------------------------------------------------------
# Legacy Language-Balanced Sampler (preserved + epoch advancement fixed)
# ---------------------------------------------------------------------------


class DistributedLanguageBalancedSampler(_TorchSampler[int]):
    """DDP-aware legacy sampler that balances languages at sample time.

    Preserved for legacy compatibility (also aliased as
    ``LanguageBalancedBatchSampler``). Fixes single-process epoch advancement so
    repeated ``__iter__()`` calls advance ``self.epoch`` deterministically even
    when ``set_epoch()`` is not called by a non-distributed loop, while still
    honoring explicit ``set_epoch(epoch)`` calls for deterministic replay and
    DDP synchronization.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        language_column: str = "lang",
        batch_size: int | None = None,
        num_replicas: int | None = None,
        rank: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        auto_advance_epoch: bool = True,
    ) -> None:
        num_replicas, rank = _resolve_world_and_rank(num_replicas, rank)

        self.dataset = dataset
        self.language_column = language_column
        self.num_replicas = num_replicas
        self.rank = rank
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = int(seed)
        self.drop_last = drop_last
        self.auto_advance_epoch = bool(auto_advance_epoch)
        self.epoch = 0
        self._last_iter_epoch: int | None = None

        langs = _extract_column_values(dataset, language_column)
        if langs is None:
            if not hasattr(dataset, "frame"):
                raise ValueError(
                    "DistributedLanguageBalancedSampler requires dataset.frame or dataset.records"
                )
            raise ValueError(f"Dataset frame must include '{language_column}' column")

        self._global_lang_to_indices: dict[str, list[int]] = defaultdict(list)
        for idx, lang in enumerate(langs):
            self._global_lang_to_indices[str(lang)].append(idx)

        self.languages = sorted(self._global_lang_to_indices.keys())
        self._local_lang_to_indices: dict[str, list[int]] = {}
        for lang in self.languages:
            global_indices = self._global_lang_to_indices[lang]
            self._local_lang_to_indices[lang] = global_indices[self.rank :: self.num_replicas]

        self._local_languages = [
            lang for lang in self.languages if self._local_lang_to_indices[lang]
        ]

        dataset_len = len(langs)
        if self.drop_last:
            self.num_samples = dataset_len // self.num_replicas
        else:
            self.num_samples = (dataset_len + self.num_replicas - 1) // self.num_replicas
        self.total_size = self.num_samples * self.num_replicas

        if self.num_samples > 0 and len(self._local_languages) == 0:
            raise RuntimeError(
                f"Rank {self.rank} has no local samples after language sharding. "
                "Reduce world size or adjust dataset composition."
            )

    def _shuffled_copy(
        self,
        values: Sequence[int],
        *,
        torch_gen: Any,
        py_rng: random.Random,
    ) -> list[int]:
        out = list(values)
        if self.shuffle and len(out) > 1:
            if torch_gen is not None and torch is not None:
                perm = torch.randperm(len(out), generator=torch_gen).tolist()
                out = [out[i] for i in perm]
            else:
                py_rng.shuffle(out)
        return out

    def __iter__(self) -> Iterator[int]:
        current_epoch = self.epoch
        self._last_iter_epoch = current_epoch
        if self.auto_advance_epoch:
            self.epoch = current_epoch + 1

        if self.num_samples == 0:
            return iter([])

        py_rng = random.Random(self.seed + current_epoch)
        torch_gen = None
        if _HAS_TORCH and torch is not None:
            torch_gen = torch.Generator()
            torch_gen.manual_seed(self.seed + current_epoch)

        local_buckets: dict[str, list[int]] = {}
        bucket_pos: dict[str, int] = {}
        for lang in self._local_languages:
            local_buckets[lang] = self._shuffled_copy(
                self._local_lang_to_indices[lang], torch_gen=torch_gen, py_rng=py_rng
            )
            bucket_pos[lang] = 0

        sampled: list[int] = []
        num_langs = len(self._local_languages)

        if self.batch_size is None or self.batch_size <= 0:
            while len(sampled) < self.num_samples:
                if torch_gen is not None and torch is not None:
                    lang_idx = int(torch.randint(0, num_langs, (1,), generator=torch_gen).item())
                else:
                    lang_idx = py_rng.randrange(num_langs)
                lang = self._local_languages[lang_idx]
                bucket = local_buckets[lang]

                pos = bucket_pos[lang]
                if pos >= len(bucket):
                    bucket = self._shuffled_copy(bucket, torch_gen=torch_gen, py_rng=py_rng)
                    local_buckets[lang] = bucket
                    pos = 0
                    bucket_pos[lang] = 0

                sampled.append(bucket[pos])
                bucket_pos[lang] = pos + 1
            return iter(sampled)

        full_batches = self.num_samples // self.batch_size
        remainder = self.num_samples % self.batch_size
        total_batches = full_batches if (self.drop_last or remainder == 0) else (full_batches + 1)

        for batch_idx in range(total_batches):
            current_batch_size = self.batch_size
            if batch_idx == total_batches - 1 and remainder and not self.drop_last:
                current_batch_size = remainder

            base = current_batch_size // num_langs
            extra = current_batch_size % num_langs
            batch_counts = {lang: base for lang in self._local_languages}
            if extra:
                order = self._shuffled_copy(
                    list(range(num_langs)), torch_gen=torch_gen, py_rng=py_rng
                )
                for idx in order[:extra]:
                    batch_counts[self._local_languages[idx]] += 1

            batch_indices: list[int] = []
            for lang in self._local_languages:
                need = batch_counts[lang]
                if need <= 0:
                    continue
                bucket = local_buckets[lang]
                for _ in range(need):
                    pos = bucket_pos[lang]
                    if pos >= len(bucket):
                        bucket = self._shuffled_copy(bucket, torch_gen=torch_gen, py_rng=py_rng)
                        local_buckets[lang] = bucket
                        pos = 0
                        bucket_pos[lang] = 0

                    batch_indices.append(bucket[pos])
                    bucket_pos[lang] = pos + 1

            batch_indices = self._shuffled_copy(
                batch_indices, torch_gen=torch_gen, py_rng=py_rng
            )
            sampled.extend(batch_indices)

        return iter(sampled)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


# Legacy alias matching redesign plan / brief references.
LanguageBalancedBatchSampler = DistributedLanguageBalancedSampler


# ---------------------------------------------------------------------------
# D2 Joint Pre-Tokenization Sampler Data Structures
# ---------------------------------------------------------------------------


PHASE_NATURAL = "natural"
PHASE_GENTLE_BOOST = "gentle_boost"
PHASE_MULTI_TARGET_QUOTA = "multi_target_quota"
PHASE_FINAL_NATURAL = "final_natural"
VALID_SAMPLER_PHASES = frozenset(
    {PHASE_NATURAL, PHASE_GENTLE_BOOST, PHASE_MULTI_TARGET_QUOTA, PHASE_FINAL_NATURAL}
)

# Binding Req 2 minimum training draw quota for examples with >=2 distinct annotated PST2 targets.
MIN_MULTI_TARGET_DRAW_QUOTA = 0.90


class MultiTargetQuotaError(ValueError):
    """Raised when the binding >=0.90 multi-target draw quota cannot be configured or met."""

    def __init__(self, message: str, *, audit: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.audit: dict[str, Any] = dict(audit) if audit is not None else {}


@dataclass(frozen=True)
class SamplerRecordMeta:
    """Lightweight pre-tokenization metadata for one dataset index."""

    index: int
    lang: str
    source_family: str
    distinct_code_count: int
    is_translation: bool = False
    is_synthetic: bool = False
    is_negative: bool = False
    is_synthetic_negative: bool = False
    is_archived_synthetic_negative: bool = False
    generator_family: str = ""
    source: str = ""
    source_dataset: str = ""
    source_origin: str = "core"
    is_training_eligible_split: bool = True


@dataclass(frozen=True)
class JointSamplerConfig:
    """Configuration for ``JointStratifiedBatchSampler`` (Package D2 + Req 2)."""

    batch_size: int = 64
    total_draws: int | None = None
    seed: int = 0
    drop_last: bool = False
    yield_batches: bool = True
    auto_advance_epoch: bool = True

    # Phase control: supports natural prevalence, gentle boost, and binding >=0.90
    # multi-target draw quota enforcement across every global batch/phase/rank.
    phase: str = PHASE_NATURAL
    final_natural_start_epoch: int | None = None
    final_natural_start_step: int | None = None
    final_natural_synthetic_share: float = 0.0

    # Multi-target (>=2 distinct PST2 codes) quota & weighting controls (Req 2).
    min_multi_code_share: float = 0.0
    enforce_min_multi_target_quota: bool = False
    allow_lower_quota_comparison: bool = False
    grad_accum_steps: int = 1
    multi_code_boost: float | Mapping[int, float] = 1.0
    max_multi_code_share: float = 1.0

    # Smoothed language weights: weight(lang) ∝ count(lang)**lang_smoothing_alpha.
    lang_smoothing_alpha: float = 1.0
    lang_weight_overrides: Mapping[str, float] | None = None

    # Strictly enforced per-epoch caps.
    max_repeats_per_family: int | None = None
    max_translation_share: float | None = None
    max_synthetic_share: float | None = None

    # N3 negative exposure cap integration (0% default; archived synthetics counted in cap).
    max_negative_share: float = 0.0
    max_synthetic_negative_share: float = 0.0
    enforce_pilot_negative_cap: bool = True
    heldout_generator_families: frozenset[str] = frozenset()
    coverage_round: bool = False
    scheme_names: bool = False
    rare_titles: bool = False
    frequency_weighting: bool = False

    @classmethod
    def for_pst2_v2(
        cls,
        *,
        batch_size: int = 64,
        grad_accum_steps: int = 1,
        min_multi_code_share: float = MIN_MULTI_TARGET_DRAW_QUOTA,
        **kwargs: Any,
    ) -> "JointSamplerConfig":
        """Build a Req 2-compliant PST2 v2 sampler config enforcing >=0.90 multi-target quota."""
        kwargs.setdefault("phase", PHASE_MULTI_TARGET_QUOTA)
        kwargs.setdefault("max_multi_code_share", 1.0)
        return cls(
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            min_multi_code_share=min_multi_code_share,
            enforce_min_multi_target_quota=True,
            **kwargs,
        )

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1; got {self.batch_size}.")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1; got {self.grad_accum_steps}.")
        if self.total_draws is not None and self.total_draws < 0:
            raise ValueError(f"total_draws must be >= 0; got {self.total_draws}.")
        if self.phase not in VALID_SAMPLER_PHASES:
            raise ValueError(
                f"Unknown phase {self.phase!r}; expected one of {sorted(VALID_SAMPLER_PHASES)}."
            )
        if not (0.0 <= self.min_multi_code_share <= 1.0):
            raise ValueError(
                f"min_multi_code_share ({self.min_multi_code_share}) must lie in [0, 1]."
            )
        if (self.enforce_min_multi_target_quota and
                self.min_multi_code_share < MIN_MULTI_TARGET_DRAW_QUOTA - 1e-12 and
                not self.allow_lower_quota_comparison):
            raise MultiTargetQuotaError(
                f"enforce_min_multi_target_quota=True requires min_multi_code_share >= "
                f"{MIN_MULTI_TARGET_DRAW_QUOTA:.2f} (Req 2); got {self.min_multi_code_share:.4f}.",
                audit={
                    "reason": "configured_quota_below_minimum",
                    "requested_quota": float(self.min_multi_code_share),
                    "required_minimum": MIN_MULTI_TARGET_DRAW_QUOTA,
                },
            )
        if not (0.0 < self.max_multi_code_share <= 1.0):
            raise ValueError(
                f"max_multi_code_share ({self.max_multi_code_share}) must lie in (0, 1]."
            )
        if self.min_multi_code_share > self.max_multi_code_share + 1e-12:
            raise ValueError(
                f"min_multi_code_share ({self.min_multi_code_share}) cannot exceed "
                f"max_multi_code_share ({self.max_multi_code_share})."
            )
        if not (0.0 <= self.lang_smoothing_alpha <= 1.0):
            raise ValueError(
                f"lang_smoothing_alpha must lie in [0, 1]; got {self.lang_smoothing_alpha}."
            )
        if self.max_repeats_per_family is not None and self.max_repeats_per_family < 1:
            raise ValueError(
                f"max_repeats_per_family must be >= 1; got {self.max_repeats_per_family}."
            )
        for name, val in (
            ("max_translation_share", self.max_translation_share),
            ("max_synthetic_share", self.max_synthetic_share),
            ("max_negative_share", self.max_negative_share),
            ("max_synthetic_negative_share", self.max_synthetic_negative_share),
            ("final_natural_synthetic_share", self.final_natural_synthetic_share),
        ):
            if val is not None and not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must lie in [0, 1]; got {val}.")
        if (
            self.enforce_pilot_negative_cap
            and self.max_synthetic_negative_share > PILOT_MAX_SYNTHETIC_NEGATIVE_SHARE + 1e-12
        ):
            raise ValueError(
                f"max_synthetic_negative_share ({self.max_synthetic_negative_share:.4f}) "
                f"exceeds first-pilot N3 cap ({PILOT_MAX_SYNTHETIC_NEGATIVE_SHARE:.4f})."
            )
        if isinstance(self.multi_code_boost, Mapping):
            for k, v in self.multi_code_boost.items():
                if int(k) < 1 or float(v) <= 0.0:
                    raise ValueError(f"Invalid multi_code_boost entry {k!r}: {v!r}.")
        elif float(self.multi_code_boost) <= 0.0:
            raise ValueError(f"multi_code_boost must be > 0; got {self.multi_code_boost}.")


@dataclass(frozen=True)
class SamplerAuditReport:
    """Auditable post-selection summary for one epoch of ``JointStratifiedBatchSampler``."""

    epoch: int
    phase: str
    num_replicas: int
    rank: int | None
    requested_draws: int
    actual_draws: int
    distinct_indices: int
    distinct_source_families: int
    total_available_families: int
    mean_family_repeats: float
    max_family_repeats: int
    family_repeat_rate: float
    code_count_counts: Mapping[int, int]
    code_count_shares: Mapping[int, float]
    multi_code_share: float
    language_counts: Mapping[str, int]
    language_shares: Mapping[str, float]
    translation_draws: int
    translation_share: float
    synthetic_draws: int
    synthetic_share: float
    negative_draws: int
    negative_share: float
    synthetic_negative_draws: int
    synthetic_negative_share: float
    archived_synthetic_negative_draws: int
    cap_exhausted: bool
    # Req 2 quota & coverage telemetry (defaults preserve full backward compatibility).
    min_multi_code_share_target: float = 0.0
    quota_met: bool = True
    per_global_batch_min_multi_share: float = 0.0
    per_global_batch_mean_multi_share: float = 0.0
    per_rank_min_multi_share: float = 0.0
    per_rank_multi_shares: Mapping[int, float] = field(default_factory=dict)
    example_repeat_stats: Mapping[str, float] = field(default_factory=dict)
    multi_target_example_coverage: float = 0.0
    multi_target_family_coverage: float = 0.0
    parent_id_coverage: float = 0.0
    source_dataset_counts: Mapping[str, int] = field(default_factory=dict)
    source_dataset_coverage: Mapping[str, float] = field(default_factory=dict)
    origin_counts: Mapping[str, int] = field(default_factory=dict)
    # Explicit overall multi-occ share (including negatives) & per-language/source/family repeat accounting.
    overall_multi_code_share: float = 0.0
    total_multi_code_draws: int = 0
    language_repeat_stats: Mapping[str, Mapping[str, float | int]] = field(default_factory=dict)
    source_repeat_stats: Mapping[str, Mapping[str, float | int]] = field(default_factory=dict)
    family_repeat_stats: Mapping[str, float] = field(default_factory=dict)
    family_repeat_counts: Mapping[str, int] = field(default_factory=dict)
    top_repeated_families: tuple[tuple[str, int], ...] = ()
    frequency_draws: Mapping[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "phase": self.phase,
            "num_replicas": self.num_replicas,
            "rank": self.rank,
            "requested_draws": self.requested_draws,
            "actual_draws": self.actual_draws,
            "distinct_indices": self.distinct_indices,
            "distinct_source_families": self.distinct_source_families,
            "total_available_families": self.total_available_families,
            "mean_family_repeats": self.mean_family_repeats,
            "max_family_repeats": self.max_family_repeats,
            "family_repeat_rate": self.family_repeat_rate,
            "code_count_counts": dict(self.code_count_counts),
            "code_count_shares": dict(self.code_count_shares),
            "multi_code_share": self.multi_code_share,
            "overall_multi_code_share": self.overall_multi_code_share,
            "total_multi_code_draws": self.total_multi_code_draws,
            "language_counts": dict(self.language_counts),
            "language_shares": dict(self.language_shares),
            "translation_draws": self.translation_draws,
            "translation_share": self.translation_share,
            "synthetic_draws": self.synthetic_draws,
            "synthetic_share": self.synthetic_share,
            "negative_draws": self.negative_draws,
            "negative_share": self.negative_share,
            "synthetic_negative_draws": self.synthetic_negative_draws,
            "synthetic_negative_share": self.synthetic_negative_share,
            "archived_synthetic_negative_draws": self.archived_synthetic_negative_draws,
            "cap_exhausted": self.cap_exhausted,
            "min_multi_code_share_target": self.min_multi_code_share_target,
            "quota_met": self.quota_met,
            "per_global_batch_min_multi_share": self.per_global_batch_min_multi_share,
            "per_global_batch_mean_multi_share": self.per_global_batch_mean_multi_share,
            "per_rank_min_multi_share": self.per_rank_min_multi_share,
            "per_rank_multi_shares": dict(self.per_rank_multi_shares),
            "example_repeat_stats": dict(self.example_repeat_stats),
            "multi_target_example_coverage": self.multi_target_example_coverage,
            "multi_target_family_coverage": self.multi_target_family_coverage,
            "parent_id_coverage": self.parent_id_coverage,
            "source_dataset_counts": dict(self.source_dataset_counts),
            "source_dataset_coverage": dict(self.source_dataset_coverage),
            "origin_counts": dict(self.origin_counts),
            "language_repeat_stats": {k: dict(v) for k, v in self.language_repeat_stats.items()},
            "source_repeat_stats": {k: dict(v) for k, v in self.source_repeat_stats.items()},
            "family_repeat_stats": dict(self.family_repeat_stats),
            "family_repeat_counts": dict(self.family_repeat_counts),
            "top_repeated_families": [list(item) for item in self.top_repeated_families],
            "frequency_draws": dict(self.frequency_draws),
        }


@dataclass(frozen=True)
class GlobalBatchPlan:
    """Deterministic global index selection and per-rank sharded batches for one epoch."""

    epoch: int
    phase: str
    global_indices: tuple[int, ...]
    rank_indices: tuple[int, ...]
    rank_batches: tuple[tuple[int, ...], ...]
    audit_report: SamplerAuditReport


def _extract_sampler_records(
    dataset: Any,
    *,
    language_column: str = "lang",
    family_column: str = "source_family",
    code_count_column: str = "distinct_code_count",
    target_cols: Sequence[str] = ("pst2_1", "pst2_2", "pst2_3", "pst2_4", "pst2_5"),
    curies_column: str = "curies",
    origin_column: str = "origin",
    translation_column: str = "is_translation",
    synthetic_column: str = "synthetic_combination",
    negative_column: str = "is_negative",
    synthetic_negative_column: str = "is_synthetic_negative",
    archived_synthetic_column: str = "is_archived_synthetic",
    generator_family_column: str = "generator_family",
    source_column: str = "source",
) -> list[SamplerRecordMeta]:
    """Build lightweight pre-tokenization metadata records from dataset.frame, dataset.records, or a sequence."""
    if isinstance(dataset, Sequence) and not isinstance(dataset, (str, bytes)):
        if not dataset:
            return []
        if isinstance(dataset[0], SamplerRecordMeta):
            return list(dataset)
        raw_rows: list[Any] = list(dataset)
    elif hasattr(dataset, "records") and dataset.records is not None:
        records_attr = dataset.records
        if records_attr and isinstance(records_attr[0], SamplerRecordMeta):
            return list(records_attr)
        raw_rows = list(records_attr)
    elif hasattr(dataset, "to_sampler_records") and callable(dataset.to_sampler_records):
        records_attr = dataset.to_sampler_records()
        if records_attr and isinstance(records_attr[0], SamplerRecordMeta):
            return list(records_attr)
        raw_rows = list(records_attr)
    elif hasattr(dataset, "frame") and dataset.frame is not None:
        frame = dataset.frame
        if isinstance(frame, Mapping):
            col_names = list(frame.keys())
            n_rows = len(frame[col_names[0]]) if col_names else 0
            raw_rows = [{col: frame[col][i] for col in col_names} for i in range(n_rows)]
        elif hasattr(frame, "to_dict"):
            raw_rows = frame.to_dict(orient="records")
        else:
            raw_rows = list(frame)
    else:
        raise ValueError(
            "JointStratifiedBatchSampler requires a sequence of SamplerRecordMeta/dicts "
            "or a dataset exposing .records or .frame."
        )

    out: list[SamplerRecordMeta] = []
    null_tokens = {"", "nan", "none", "null", "<na>"}

    for idx, raw_item in enumerate(raw_rows):
        if isinstance(raw_item, SamplerRecordMeta):
            out.append(raw_item)
            continue
        if isinstance(raw_item, Mapping):
            row: Mapping[str, Any] = raw_item
        elif hasattr(raw_item, "to_dict"):
            row = raw_item.to_dict()
        elif hasattr(raw_item, "to_log_dict"):
            row = raw_item.to_log_dict()
        else:
            raise ValueError(f"Unsupported metadata item at index {idx}: {type(raw_item)!r}")

        lang = normalize_language_tag(row.get(language_column, "unk"))

        fam_val = (
            row.get(family_column)
            or row.get("family_id")
            or row.get("parent_string_id")
            or row.get("parent_id")
            or row.get("string_id")
            or row.get("RowID")
            or row.get("record_id")
            or f"row_{idx}"
        )
        source_family = str(fam_val).strip() or f"row_{idx}"

        # Determine negative flags before code counts (negatives have 0 occupational codes).
        input_status = str(row.get("input_status", "")).strip().lower()
        outcome_raw = str(row.get("outcome", "")).strip().lower().replace("-", "_").replace(" ", "_")
        outcome_str = NEGATIVE_POOL_OUTCOME_ALIASES.get(outcome_raw, outcome_raw)
        pool_kind_str = str(row.get("pool_kind", "")).strip().lower()
        origin_str = str(row.get(origin_column, "")).strip().lower()
        is_neg = (
            _parse_bool(row.get(negative_column), default=False)
            or input_status == "no_signal"
            or outcome_str == "no_signal"
            or pool_kind_str in {"negative", "archived_synthetic"}
        )
        is_arch_synth_neg = (
            _parse_bool(row.get(archived_synthetic_column), default=False)
            or origin_str in {"archived_synthetic", "archived_adversarial"}
            or pool_kind_str == "archived_synthetic"
        )
        if is_arch_synth_neg:
            is_neg = True
        is_synth_neg = (
            _parse_bool(row.get(synthetic_negative_column), default=False)
            or is_arch_synth_neg
            or (is_neg and origin_implies_synthetic(origin_str))
            or (is_neg and pool_kind_str in {"synthetic", "archived_synthetic"})
            or (is_neg and _parse_bool(row.get("is_synthetic"), default=False))
        )
        explicit_train_eligible = row.get("is_training_eligible_split")
        if explicit_train_eligible is not None:
            train_eligible = bool(explicit_train_eligible)
        else:
            raw_split = row.get("split")
            raw_split_rec = row.get("split_recommendation")
            if raw_split is not None or raw_split_rec is not None:
                train_eligible = is_training_eligible_negative_split(
                    str(raw_split) if raw_split is not None else None,
                    str(raw_split_rec) if raw_split_rec is not None else None,
                )
            else:
                train_eligible = True
        if pool_kind_str == "rule_fixture":
            train_eligible = False

        # Distinct code count.
        if is_neg:
            code_count = 0
        elif code_count_column in row and not is_missing_raw_value(row[code_count_column]):
            code_count = int(row[code_count_column])
        else:
            distinct_codes: set[str] = set()
            if curies_column in row and not is_missing_raw_value(row[curies_column]):
                uuids, _ = parse_pst2_curies(row[curies_column])
                distinct_codes.update(uuids)
            if not distinct_codes and isinstance(row.get("targets"), (list, tuple, set, frozenset)):
                for tgt in row["targets"]:
                    if not is_missing_raw_value(tgt):
                        s = str(tgt).strip()
                        if s.lower() not in null_tokens:
                            distinct_codes.add(s)
            if not distinct_codes:
                for col in target_cols:
                    if col in row and not is_missing_raw_value(row[col]):
                        s = str(row[col]).strip()
                        if s.lower() not in null_tokens:
                            distinct_codes.add(s)
            code_count = len(distinct_codes)

        is_trans = _parse_bool(row.get(translation_column), default=False) or (
            origin_str == "translation"
        )
        is_synth = (
            False
            if is_neg
            else (
                _parse_bool(row.get(synthetic_column), default=False)
                or _parse_bool(row.get("is_synthetic"), default=False)
                or origin_str == "synthetic_combination"
            )
        )
        gen_family = str(row.get(generator_family_column, "") or "").strip()
        src = str(row.get(source_column, "") or "").strip()
        src_ds = str(row.get("source_dataset") or src or "unknown").strip() or "unknown"
        src_origin = str(row.get("source_origin") or origin_str or "core").strip() or "core"

        out.append(
            SamplerRecordMeta(
                index=idx,
                lang=lang,
                source_family=source_family,
                distinct_code_count=code_count,
                is_translation=is_trans,
                is_synthetic=is_synth,
                is_negative=is_neg,
                is_synthetic_negative=is_synth_neg,
                is_archived_synthetic_negative=is_arch_synth_neg,
                generator_family=gen_family,
                source=src,
                source_dataset=src_ds,
                source_origin=src_origin,
                is_training_eligible_split=train_eligible,
            )
        )
    return out


# ---------------------------------------------------------------------------
# JointStratifiedBatchSampler (Package D2)
# ---------------------------------------------------------------------------


def coverage_weight(count: int) -> float:
    """Relative draw priority for a row's least frequent training code."""
    if count < 1:
        raise ValueError("Cannot sample a code with no training examples")
    return 4.0 if count < 10 else 3.0 if count < 50 else 2.0 if count < 100 else 1.5 if count < 500 else 1.0


class JointStratifiedBatchSampler(_TorchSampler):
    """Joint pre-tokenization sampler by ``(lang, source_family, distinct_code_count)``.

    Generates ONE deterministic global batch plan per epoch independent of
    ``num_replicas`` and ``rank``, then shards cleanly across ranks so 1-rank
    and N-rank runs execute over the exact same global draw multiset.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        config: JointSamplerConfig | None = None,
        num_replicas: int | None = None,
        rank: int | None = None,
        negative_controller: NegativeExposureController | None = None,
        language_column: str = "lang",
        family_column: str = "source_family",
        code_count_column: str = "distinct_code_count",
        target_cols: Sequence[str] = ("pst2_1", "pst2_2", "pst2_3", "pst2_4", "pst2_5"),
        curies_column: str = "curies",
        origin_column: str = "origin",
        translation_column: str = "is_translation",
        synthetic_column: str = "synthetic_combination",
        negative_column: str = "is_negative",
        synthetic_negative_column: str = "is_synthetic_negative",
        archived_synthetic_column: str = "is_archived_synthetic",
        generator_family_column: str = "generator_family",
        source_column: str = "source",
    ) -> None:
        self.num_replicas, self.rank = _resolve_world_and_rank(num_replicas, rank)
        self.config = config if config is not None else JointSamplerConfig()
        self.negative_controller = negative_controller

        # Integrate N3 negative controller policy bounds if provided.
        self._effective_max_synth_neg_share = self.config.max_synthetic_negative_share
        self._effective_max_neg_share = self.config.max_negative_share
        self._include_real_negatives = True
        self._heldout_gen_families = frozenset(
            f.strip().lower() for f in self.config.heldout_generator_families
        )
        if negative_controller is not None:
            nc_pol = negative_controller.policy
            self._include_real_negatives = bool(nc_pol.include_real_negatives)
            self._effective_max_synth_neg_share = min(
                self._effective_max_synth_neg_share
                if self._effective_max_synth_neg_share > 0.0
                else nc_pol.max_synthetic_share,
                nc_pol.max_synthetic_share,
            )
            if nc_pol.max_total_negative_share is not None:
                if self._effective_max_neg_share > 0.0:
                    self._effective_max_neg_share = min(
                        self._effective_max_neg_share, nc_pol.max_total_negative_share
                    )
                else:
                    self._effective_max_neg_share = nc_pol.max_total_negative_share
            elif self._effective_max_neg_share == 0.0 and self._effective_max_synth_neg_share > 0.0:
                self._effective_max_neg_share = self._effective_max_synth_neg_share
            self._heldout_gen_families = self._heldout_gen_families | frozenset(
                f.strip().lower() for f in nc_pol.heldout_generator_families
            )

        self.dataset = dataset
        self.records: tuple[SamplerRecordMeta, ...] = tuple(
            _extract_sampler_records(
                dataset,
                language_column=language_column,
                family_column=family_column,
                code_count_column=code_count_column,
                target_cols=target_cols,
                curies_column=curies_column,
                origin_column=origin_column,
                translation_column=translation_column,
                synthetic_column=synthetic_column,
                negative_column=negative_column,
                synthetic_negative_column=synthetic_negative_column,
                archived_synthetic_column=archived_synthetic_column,
                generator_family_column=generator_family_column,
                source_column=source_column,
            )
        )
        self._meta_by_index: dict[int, SamplerRecordMeta] = {r.index: r for r in self.records}

        # Separate ordinary records from negative records BEFORE stratification.
        self._ordinary_records: list[SamplerRecordMeta] = []
        self._name_pool = []
        self._rare_pool = []
        self._real_negative_records: list[SamplerRecordMeta] = []
        self._synthetic_negative_records: list[SamplerRecordMeta] = []

        for rec in self.records:
            if not rec.is_training_eligible_split:
                continue
            if rec.source_dataset == "pst2_rare_c":
                if not self.config.rare_titles or rec.is_negative or rec.distinct_code_count != 1:
                    raise ValueError("Unexpected experiment C record")
                self._rare_pool.append(rec.index)
                continue
            if self.config.scheme_names and rec.source_dataset == "pst2_scheme_name":
                if rec.is_negative or rec.distinct_code_count != 1:
                    raise ValueError("Invalid scheme title")
                self._name_pool.append(rec.index)
                continue
            if rec.is_negative:
                if rec.generator_family.strip().lower() in self._heldout_gen_families:
                    continue
                if rec.is_synthetic_negative or rec.is_archived_synthetic_negative:
                    self._synthetic_negative_records.append(rec)
                else:
                    self._real_negative_records.append(rec)
            else:
                self._ordinary_records.append(rec)

        if self.config.scheme_names:
            if not self._name_pool or not self.config.coverage_round:
                raise ValueError("Missing coverage-round scheme pool")
            random.Random(self.config.seed).shuffle(self._name_pool)
        if self.config.rare_titles:
            if not self._rare_pool or not self.config.scheme_names or not self.config.frequency_weighting:
                raise ValueError("Experiment C requires rare examples, names and weighting")
            random.Random(self.config.seed + 1).shuffle(self._rare_pool)
        self.coverage_weights = {}
        if self.config.coverage_round or self.config.frequency_weighting:
            codes = dataset.store.canonical_code_sets
            counts = Counter(code for r in self._ordinary_records for code in set(codes[r.index]))
            for r in self._ordinary_records:
                row = codes[r.index]
                if not row:
                    raise ValueError(f"Missing training codes at ordinary row {r.index}")
                self.coverage_weights[r.index] = coverage_weight(min(counts[c] for c in row))
        self._all_families: frozenset[str] = frozenset(r.source_family for r in self.records)
        self._multi_ordinary_records: list[SamplerRecordMeta] = [
            r for r in self._ordinary_records if r.distinct_code_count >= 2
        ]
        self._single_ordinary_records: list[SamplerRecordMeta] = [
            r for r in self._ordinary_records if r.distinct_code_count <= 1
        ]
        self._all_multi_families: frozenset[str] = frozenset(
            r.source_family for r in self._multi_ordinary_records
        )
        self._available_by_source_dataset: Counter[str] = Counter(
            (r.source_dataset or r.source or "unknown") for r in self._ordinary_records
        )

        # Mutable training state (supports deterministic replay & Package E checkpoint resume).
        self.seed: int = int(self.config.seed)
        self.epoch: int = 0
        self.step: int = 0
        self.phase: str = self.config.phase
        self._stage: int | None = None
        self._cursor: int = 0
        self.last_plan: GlobalBatchPlan | None = None
        self.last_audit_report: SamplerAuditReport | None = None

        # Fail fast BEFORE training starts if the binding >=0.90 quota is infeasible!
        if self.config.enforce_min_multi_target_quota:
            self.validate_pre_training_feasibility()

    @property
    def active_quota(self) -> float:
        if self._stage is None:
            return float(self.config.min_multi_code_share)
        from .quota_schedule import stage_quotas
        return stage_quotas(self.config.coverage_round)[self._stage]

    def set_quota_stage(self, stage: int | None) -> None:
        """The configured 90% contract stays intact for fixed-mode samplers."""
        from .quota_schedule import QUOTAS
        if stage is not None and (
            stage not in range(len(QUOTAS)) or self.config.min_multi_code_share != QUOTAS[0]
            or not self.config.enforce_min_multi_target_quota
            or self.config.phase != PHASE_MULTI_TARGET_QUOTA
        ):
            raise ValueError("Invalid stage or incompatible sampler for gate_staged")
        self._stage = stage

    def validate_pre_training_feasibility(
        self,
        *,
        epochs: Sequence[int] = (0,),
        training_schedule: Sequence[Mapping[str, Any]] | None = None,
        num_workers: int = 0,
    ) -> SamplerAuditReport:
        """Fail fast BEFORE training starts if the configured multi-occupation quota is infeasible.

        Validates:
        - Quota >= MIN_MULTI_TARGET_DRAW_QUOTA (0.90) when enforced and <= max_multi_code_share.
        - Conflicting negative share caps (effective_max_neg_share > 1 - quota).
        - Non-empty multi-occupation (>=2 distinct explicitly annotated PST2 codes) pool.
        - Realized per-rank, per-micro-batch, and per-global-optimizer-batch multi-occ ratios
          across all checked epochs, all configured grad_accum_steps in training_schedule,
          and final_natural phase (when scheduled).
        """
        quota = self.active_quota
        if (self._stage is None and self.config.enforce_min_multi_target_quota and
                quota < MIN_MULTI_TARGET_DRAW_QUOTA - 1e-12 and
                not self.config.allow_lower_quota_comparison):
            raise MultiTargetQuotaError(
                f"Configured min_multi_code_share ({quota:.4f}) is below binding minimum "
                f"{MIN_MULTI_TARGET_DRAW_QUOTA:.2f}.",
                audit={
                    "reason": "configured_quota_below_minimum",
                    "requested_quota": quota,
                    "required_minimum": MIN_MULTI_TARGET_DRAW_QUOTA,
                },
            )
        if int(num_workers) < 0:
            raise ValueError(f"num_workers must be >= 0; got {num_workers}.")

        if quota > 0.0 and self._effective_max_neg_share > (1.0 - quota) + 1e-12:
            raise MultiTargetQuotaError(
                f"Conflicting sampler caps: max_negative_share ({self._effective_max_neg_share:.4f}) "
                f"+ min_multi_code_share ({quota:.4f}) > 1.0 (negatives have 0 occupations and would "
                "force multi-occupation share below quota).",
                audit={
                    "reason": "conflicting_negative_share_cap",
                    "max_negative_share": float(self._effective_max_neg_share),
                    "requested_quota": quota,
                    "max_allowed_negative_share": max(0.0, 1.0 - quota),
                },
            )

        check_epochs = list(epochs) if epochs else [0]
        if (
            self.config.final_natural_start_epoch is not None
            and int(self.config.final_natural_start_epoch) not in check_epochs
        ):
            check_epochs.append(int(self.config.final_natural_start_epoch))

        saved_step = self.step
        saved_phase = self.phase
        last_audit: SamplerAuditReport | None = None
        try:
            for ep in check_epochs:
                plan = self.build_global_plan(epoch=ep)
                audit = plan.audit_report
                last_audit = audit
                if quota > 0.0:
                    if not plan.rank_batches:
                        raise MultiTargetQuotaError(
                            f"Pre-training check failed: rank {self.rank}/{self.num_replicas} has 0 batches "
                            f"in epoch {ep} (batch_size={self.config.batch_size}, drop_last={self.config.drop_last}).",
                            audit=audit.to_dict(),
                        )
                    if not audit.quota_met or audit.overall_multi_code_share < quota - 1e-12:
                        raise MultiTargetQuotaError(
                            f"Pre-training check failed in epoch {ep}: realized multi-occupation share "
                            f"({audit.overall_multi_code_share:.4f}) < required quota ({quota:.2f}).",
                            audit=audit.to_dict(),
                        )
                    # Check all rank micro-batches across all replicas explicitly.
                    for r_idx in range(self.num_replicas):
                        r_slice = plan.global_indices[r_idx :: self.num_replicas]
                        if not r_slice:
                            raise MultiTargetQuotaError(
                                f"Pre-training check failed: rank {r_idx}/{self.num_replicas} receives 0 draws "
                                f"in epoch {ep} (total_draws={len(plan.global_indices)}).",
                                audit=audit.to_dict(),
                            )
                        for start in range(0, len(r_slice), self.config.batch_size):
                            mb = r_slice[start : start + self.config.batch_size]
                            if self.config.drop_last and len(mb) < self.config.batch_size:
                                continue
                            mb_multi = sum(
                                1
                                for idx_val in mb
                                if (not self._meta_by_index[idx_val].is_negative)
                                and self._meta_by_index[idx_val].distinct_code_count >= 2
                            )
                            mb_share = mb_multi / len(mb) if mb else 0.0
                            if mb_share < quota - 1e-12:
                                raise MultiTargetQuotaError(
                                    f"Pre-training check failed: rank {r_idx} micro-batch at offset {start} "
                                    f"has multi-occ share {mb_share:.4f} < {quota:.2f}.",
                                    audit=audit.to_dict(),
                                )

            # If final_natural_start_step is set, also validate the final_natural phase up front.
            if self.config.final_natural_start_step is not None and quota > 0.0:
                self.step = int(self.config.final_natural_start_step)
                final_plan = self.build_global_plan(epoch=check_epochs[0])
                if not final_plan.audit_report.quota_met:
                    raise MultiTargetQuotaError(
                        "Pre-training check failed for scheduled final_natural phase.",
                        audit=final_plan.audit_report.to_dict(),
                    )

            # Validate every grad_accum_steps phase in training_schedule.
            if training_schedule and quota > 0.0 and last_audit is not None:
                plan0 = self.build_global_plan(epoch=check_epochs[0])
                for phase_spec in training_schedule:
                    ga = int(phase_spec.get("grad_accum_steps", self.config.grad_accum_steps))
                    opt_bs = max(1, self.config.batch_size * self.num_replicas * ga)
                    for start in range(0, len(plan0.global_indices), opt_bs):
                        chunk = plan0.global_indices[start : start + opt_bs]
                        if not chunk:
                            continue
                        c_multi = sum(
                            1
                            for idx_val in chunk
                            if (not self._meta_by_index[idx_val].is_negative)
                            and self._meta_by_index[idx_val].distinct_code_count >= 2
                        )
                        if (c_multi / len(chunk)) < quota - 1e-12:
                            raise MultiTargetQuotaError(
                                f"Pre-training check failed for schedule phase {phase_spec.get('phase_name')!r} "
                                f"(grad_accum_steps={ga}): optimizer batch multi-occ share "
                                f"{c_multi / len(chunk):.4f} < {quota:.2f}.",
                                audit=plan0.audit_report.to_dict(),
                            )
        finally:
            self.step = saved_step
            self.phase = saved_phase

        assert last_audit is not None
        self.last_audit_report = last_audit
        return last_audit

    # ------------------------------------------------------------------
    # State / Schedule Control (single-process & DDP + Package E restarts)
    # ------------------------------------------------------------------

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._cursor = 0

    def set_step(self, step: int) -> None:
        self.step = int(step)

    def set_phase(self, phase: str) -> None:
        if phase not in VALID_SAMPLER_PHASES:
            raise ValueError(
                f"Unknown phase {phase!r}; expected one of {sorted(VALID_SAMPLER_PHASES)}."
            )
        self.phase = phase

    def set_cursor(self, cursor: int) -> None:
        """Resume partway through an epoch (in batches if yield_batches=True else indices)."""
        if cursor < 0:
            raise ValueError(f"cursor must be >= 0; got {cursor}.")
        self._cursor = int(cursor)

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "epoch": self.epoch,
            "step": self.step,
            "phase": self.phase,
            "cursor": self._cursor,
            "num_replicas": self.num_replicas,
            "rank": self.rank,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.seed = int(state.get("seed", self.seed))
        self.epoch = int(state.get("epoch", 0))
        self.step = int(state.get("step", 0))
        phase = str(state.get("phase", self.phase))
        if phase in VALID_SAMPLER_PHASES:
            self.phase = phase
        self._cursor = int(state.get("cursor", 0))

    def _effective_phase(self, epoch: int) -> str:
        if self.phase == PHASE_FINAL_NATURAL:
            return PHASE_FINAL_NATURAL
        if (
            self.config.final_natural_start_epoch is not None
            and epoch >= self.config.final_natural_start_epoch
        ):
            return PHASE_FINAL_NATURAL
        if (
            self.config.final_natural_start_step is not None
            and self.step >= self.config.final_natural_start_step
        ):
            return PHASE_FINAL_NATURAL
        return self.phase

    def _code_count_boost(self, count: int, effective_phase: str) -> float:
        if effective_phase in {PHASE_NATURAL, PHASE_FINAL_NATURAL}:
            return 1.0
        if count <= 1:
            return 1.0
        boost = self.config.multi_code_boost
        if isinstance(boost, Mapping):
            return float(boost.get(count, 1.0))
        return float(boost)

    # ------------------------------------------------------------------
    # Deterministic Global Plan Construction
    # ------------------------------------------------------------------

    def _compute_stratum_weights(
        self,
        stratum_counts: Mapping[tuple[str, int], int],
        effective_phase: str,
    ) -> dict[tuple[str, int], float]:
        if not stratum_counts:
            return {}

        lang_totals: dict[str, int] = defaultdict(int)
        by_lang: dict[str, dict[int, int]] = defaultdict(dict)
        for (lang, count), n in stratum_counts.items():
            lang_totals[lang] += n
            by_lang[lang][count] = n

        alpha = (
            1.0
            if effective_phase in {PHASE_NATURAL, PHASE_FINAL_NATURAL}
            else self.config.lang_smoothing_alpha
        )
        lang_weights: dict[str, float] = {}
        for lang in sorted(lang_totals):
            if (
                effective_phase == PHASE_GENTLE_BOOST
                and self.config.lang_weight_overrides is not None
                and lang in self.config.lang_weight_overrides
            ):
                lang_weights[lang] = float(self.config.lang_weight_overrides[lang])
            else:
                lang_weights[lang] = float(lang_totals[lang]) ** alpha
        lang_w_sum = sum(lang_weights.values())
        for lang in lang_weights:
            lang_weights[lang] /= lang_w_sum

        joint_weights: dict[tuple[str, int], float] = {}
        for lang in sorted(by_lang):
            counts_map = by_lang[lang]
            raw_c_weights = {
                c: float(n) * self._code_count_boost(c, effective_phase)
                for c, n in counts_map.items()
            }
            # Enforce gentle cap: multi-code share within each language (if singles exist)
            # cannot exceed max_multi_code_share unless natural prevalence is already higher.
            single_w = sum(w for c, w in raw_c_weights.items() if c <= 1)
            multi_w = sum(w for c, w in raw_c_weights.items() if c >= 2)
            natural_multi = sum(n for c, n in counts_map.items() if c >= 2) / max(
                1, lang_totals[lang]
            )
            effective_cap = max(self.config.max_multi_code_share, natural_multi)
            if single_w > 0.0 and multi_w > 0.0:
                total_w = single_w + multi_w
                if (multi_w / total_w) > effective_cap:
                    target_multi_w = (effective_cap / (1.0 - effective_cap)) * single_w
                    scale = target_multi_w / multi_w
                    for c in list(raw_c_weights):
                        if c >= 2:
                            raw_c_weights[c] *= scale

            c_sum = sum(raw_c_weights.values())
            for c, w in raw_c_weights.items():
                joint_weights[(lang, c)] = lang_weights[lang] * (w / c_sum)

        return joint_weights

    def _allocate_counts(
        self,
        weights: Mapping[tuple[str, int], float],
        total: int,
    ) -> dict[tuple[str, int], int]:
        """Deterministic largest-remainder allocation of *total* draws across strata."""
        if total <= 0 or not weights:
            return {k: 0 for k in weights}
        w_sum = sum(weights.values())
        if w_sum <= 0.0:
            return {k: 0 for k in weights}
        exact = {k: (w / w_sum) * total for k, w in weights.items()}
        alloc = {k: int(math.floor(v)) for k, v in exact.items()}
        remainder = total - sum(alloc.values())
        if remainder > 0:
            ordered = sorted(
                weights.keys(),
                key=lambda k: (-(exact[k] - alloc[k]), k[0], k[1]),
            )
            for k in ordered[:remainder]:
                alloc[k] += 1
        return alloc

    def _select_negative_indices(
        self,
        total_requested: int,
        rng: random.Random,
        family_draws: Counter[str],
    ) -> list[int]:
        """Select capped negative indices independently of ordinary strata & multi-job quotas."""
        if total_requested <= 0 or self._effective_max_neg_share <= 0.0:
            return []

        max_total_neg = int(math.floor(total_requested * self._effective_max_neg_share + 1e-12))
        max_synth_neg = int(
            math.floor(total_requested * self._effective_max_synth_neg_share + 1e-12)
        )
        max_synth_neg = min(max_synth_neg, max_total_neg)
        if max_total_neg <= 0:
            return []

        max_fam = self.config.max_repeats_per_family

        def _draw_from_pool(pool: Sequence[SamplerRecordMeta], cap: int) -> list[int]:
            if cap <= 0 or not pool:
                return []
            heap: list[tuple[int, int, float, int]] = []
            row_draws: Counter[int] = Counter()
            for rec in pool:
                fam_c = family_draws[rec.source_family]
                if max_fam is not None and fam_c >= max_fam:
                    continue
                heap.append((fam_c, 0, rng.random(), rec.index))
            heapq.heapify(heap)
            chosen: list[int] = []
            while len(chosen) < cap and heap:
                fam_c, r_c, _, idx = heapq.heappop(heap)
                rec = self._meta_by_index[idx]
                actual_fam_c = family_draws[rec.source_family]
                if max_fam is not None and actual_fam_c >= max_fam:
                    continue
                if actual_fam_c != fam_c:
                    heapq.heappush(heap, (actual_fam_c, r_c, rng.random(), idx))
                    continue
                chosen.append(idx)
                family_draws[rec.source_family] += 1
                row_draws[idx] += 1
                next_fam_c = family_draws[rec.source_family]
                if max_fam is None or next_fam_c < max_fam:
                    heapq.heappush(heap, (next_fam_c, row_draws[idx], rng.random(), idx))
            return chosen

        # Prefer reviewed real negatives first (when enabled), then combined synthetic + archived synthetic up to cap.
        real_chosen = (
            _draw_from_pool(self._real_negative_records, max_total_neg)
            if self._include_real_negatives
            else []
        )
        synth_budget = min(max_synth_neg, max(0, max_total_neg - len(real_chosen)))
        synth_chosen = _draw_from_pool(self._synthetic_negative_records, synth_budget)
        return real_chosen + synth_chosen

    def _select_ordinary_indices(
        self,
        ordinary_target: int,
        effective_phase: str,
        rng: random.Random,
        family_draws: Counter[str],
        *,
        record_pool: Sequence[SamplerRecordMeta] | None = None,
    ) -> tuple[list[int], bool]:
        pool = self._ordinary_records if record_pool is None else list(record_pool)
        if ordinary_target <= 0 or not pool:
            return [], (ordinary_target > 0)

        max_fam = self.config.max_repeats_per_family

        # Compute exact upper bound on achievable draws under family repeat cap so
        # translation/synthetic caps are evaluated against achievable draws.
        if max_fam is not None:
            fam_remaining: Counter[str] = Counter()
            for rec in pool:
                fam_remaining[rec.source_family] += 1
            max_achievable = sum(
                max(0, max_fam - family_draws[fam]) for fam in fam_remaining
            )
            effective_target = min(ordinary_target, max_achievable)
            cap_exhausted = effective_target < ordinary_target
        else:
            effective_target = ordinary_target
            cap_exhausted = False

        if effective_target <= 0:
            return [], True

        # Hard translation & synthetic draw ceilings.
        max_trans_draws: int | None = None
        if self.config.max_translation_share is not None:
            max_trans_draws = int(
                math.floor(effective_target * self.config.max_translation_share + 1e-12)
            )

        effective_synth_cap = (
            self.config.final_natural_synthetic_share
            if effective_phase == PHASE_FINAL_NATURAL
            else self.config.max_synthetic_share
        )
        max_synth_draws: int | None = None
        if effective_synth_cap is not None:
            max_synth_draws = int(math.floor(effective_target * effective_synth_cap + 1e-12))

        # Build strata (lang, distinct_code_count) -> sub-pool heaps keyed by (is_trans, is_synth).
        stratum_counts: Counter[tuple[str, int]] = Counter()
        stratum_heaps: dict[
            tuple[str, int], dict[tuple[bool, bool], list[tuple[int, int, float, int]]]
        ] = defaultdict(lambda: defaultdict(list))

        # Interleave by weighted family draw time within each stratum. Store
        # the unscaled count as well so stale sibling entries can be refreshed.
        def priority(fam_c, row_c, idx):
            if not self.config.frequency_weighting:
                return (fam_c, row_c, rng.random(), idx)
            # Multiple occupations already get substantial oversampling via the quota.
            weight = self.coverage_weights[idx]
            if self._meta_by_index[idx].distinct_code_count > 1:
                weight = min(2.0, weight)
            return ((fam_c + rng.random()) / weight, row_c, fam_c, idx)

        for rec in pool:
            fam_c = family_draws[rec.source_family]
            if max_fam is not None and fam_c >= max_fam:
                continue
            key = (rec.lang, rec.distinct_code_count)
            stratum_counts[key] += 1
            flag = (rec.is_translation, rec.is_synthetic)
            stratum_heaps[key][flag].append(priority(fam_c, 0, rec.index))

        for flag_map in stratum_heaps.values():
            for heap in flag_map.values():
                heapq.heapify(heap)

        weights = self._compute_stratum_weights(stratum_counts, effective_phase)
        alloc = self._allocate_counts(weights, effective_target)

        row_draws: Counter[int] = Counter()
        trans_used = 0
        synth_used = 0
        selected: list[int] = []

        def _pop_from_stratum(stratum_key: tuple[str, int]) -> int | None:
            nonlocal trans_used, synth_used
            flag_map = stratum_heaps.get(stratum_key)
            if not flag_map:
                return None

            best_flag: tuple[bool, bool] | None = None
            best_top: tuple[int, int, float, int] | None = None

            for flag in ((False, False), (True, False), (False, True), (True, True)):
                is_t, is_s = flag
                if is_t and max_trans_draws is not None and trans_used >= max_trans_draws:
                    continue
                if is_s and max_synth_draws is not None and synth_used >= max_synth_draws:
                    continue
                heap = flag_map.get(flag)
                if not heap:
                    continue
                # Lazily refresh stale family counts and discard capped families.
                while heap:
                    first, r_c, third, idx = heap[0]
                    fam_c = third if self.config.frequency_weighting else first
                    rec = self._meta_by_index[idx]
                    actual_fam_c = family_draws[rec.source_family]
                    if max_fam is not None and actual_fam_c >= max_fam:
                        heapq.heappop(heap)
                        continue
                    if actual_fam_c != fam_c:
                        heapq.heappop(heap)
                        heapq.heappush(heap, priority(actual_fam_c, r_c, idx))
                        continue
                    break
                if not heap:
                    continue
                top = heap[0]
                if best_top is None or top < best_top:
                    best_top = top
                    best_flag = flag

            if best_flag is None:
                return None

            heap = flag_map[best_flag]
            _, _, _, idx = heapq.heappop(heap)
            rec = self._meta_by_index[idx]
            family_draws[rec.source_family] += 1
            row_draws[idx] += 1
            if rec.is_translation:
                trans_used += 1
            if rec.is_synthetic:
                synth_used += 1
            next_fam_c = family_draws[rec.source_family]
            if max_fam is None or next_fam_c < max_fam:
                heapq.heappush(heap, priority(next_fam_c, row_draws[idx], idx))
            return idx

        # Primary pass: draw allocated counts per stratum in deterministic order.
        shortfall = 0
        exhausted_strata: set[tuple[str, int]] = set()
        for stratum_key in sorted(alloc):
            need = alloc[stratum_key]
            for _ in range(need):
                idx = _pop_from_stratum(stratum_key)
                if idx is None:
                    exhausted_strata.add(stratum_key)
                    shortfall += 1
                else:
                    selected.append(idx)

        # Redistribution pass if any stratum hit caps early.
        while shortfall > 0:
            active_weights = {
                k: w for k, w in weights.items() if k not in exhausted_strata and w > 0.0
            }
            if not active_weights:
                cap_exhausted = True
                break
            sub_alloc = self._allocate_counts(active_weights, shortfall)
            progressed = False
            next_shortfall = 0
            for stratum_key in sorted(sub_alloc):
                need = sub_alloc[stratum_key]
                for _ in range(need):
                    idx = _pop_from_stratum(stratum_key)
                    if idx is None:
                        exhausted_strata.add(stratum_key)
                        next_shortfall += 1
                    else:
                        selected.append(idx)
                        progressed = True
            shortfall = next_shortfall
            if not progressed:
                cap_exhausted = True
                break

        # Final fixed-point safeguard: if cap exhaustion reduced actual ordinary draws
        # below effective_target, iteratively trim excess translation/synthetic draws
        # until realized shares strictly satisfy both caps on the finalized denominator.
        if selected and (
            self.config.max_translation_share is not None or effective_synth_cap is not None
        ):
            t_cur = sum(1 for idx in selected if self._meta_by_index[idx].is_translation)
            s_cur = sum(1 for idx in selected if self._meta_by_index[idx].is_synthetic)
            while selected:
                n_cur = len(selected)
                t_over = (
                    self.config.max_translation_share is not None
                    and t_cur
                    > int(math.floor(n_cur * self.config.max_translation_share + 1e-12))
                )
                s_over = (
                    effective_synth_cap is not None
                    and s_cur > int(math.floor(n_cur * effective_synth_cap + 1e-12))
                )
                if not t_over and not s_over:
                    break
                drop_pos: int | None = None
                if t_over and s_over:
                    for pos in range(n_cur - 1, -1, -1):
                        rec = self._meta_by_index[selected[pos]]
                        if rec.is_translation and rec.is_synthetic:
                            drop_pos = pos
                            break
                if drop_pos is None and t_over:
                    for pos in range(n_cur - 1, -1, -1):
                        if self._meta_by_index[selected[pos]].is_translation:
                            drop_pos = pos
                            break
                if drop_pos is None and s_over:
                    for pos in range(n_cur - 1, -1, -1):
                        if self._meta_by_index[selected[pos]].is_synthetic:
                            drop_pos = pos
                            break
                if drop_pos is None:
                    break
                dropped = self._meta_by_index[selected.pop(drop_pos)]
                if dropped.is_translation:
                    t_cur -= 1
                if dropped.is_synthetic:
                    s_cur -= 1

        return selected, cap_exhausted

    def _compute_audit_report(
        self,
        indices: Sequence[int],
        *,
        epoch: int,
        phase: str,
        requested_draws: int,
        cap_exhausted: bool,
        rank: int | None = None,
        min_multi_code_share_target: float = 0.0,
    ) -> SamplerAuditReport:
        actual = len(indices)
        fam_counts: Counter[str] = Counter()
        row_counts: Counter[int] = Counter()
        code_counts: Counter[int] = Counter()
        lang_counts: Counter[str] = Counter()
        source_ds_counts: Counter[str] = Counter()
        source_ds_unique_rows: dict[str, set[int]] = defaultdict(set)
        origin_counts: Counter[str] = Counter()
        multi_rows_drawn: set[int] = set()
        multi_fams_drawn: set[str] = set()

        trans_draws = 0
        synth_draws = 0
        neg_draws = 0
        synth_neg_draws = 0
        arch_synth_neg_draws = 0
        multi_code_draws = 0

        # Per-language, per-source, and per-family repeat accounting.
        lang_row_counts: dict[str, Counter[int]] = defaultdict(Counter)
        lang_fam_counts: dict[str, Counter[str]] = defaultdict(Counter)
        lang_multi_draws: Counter[str] = Counter()
        source_row_counts: dict[str, Counter[int]] = defaultdict(Counter)
        source_fam_counts: dict[str, Counter[str]] = defaultdict(Counter)
        source_multi_draws: Counter[str] = Counter()

        for idx in indices:
            rec = self._meta_by_index[idx]
            row_counts[idx] += 1
            fam_counts[rec.source_family] += 1
            lang_counts[rec.lang] += 1
            lang_row_counts[rec.lang][idx] += 1
            lang_fam_counts[rec.lang][rec.source_family] += 1
            src_ds = rec.source_dataset or rec.source or "unknown"
            source_ds_counts[src_ds] += 1
            source_ds_unique_rows[src_ds].add(idx)
            source_row_counts[src_ds][idx] += 1
            source_fam_counts[src_ds][rec.source_family] += 1
            origin_counts[rec.source_origin or "core"] += 1
            if rec.is_negative:
                neg_draws += 1
                if rec.is_synthetic_negative:
                    synth_neg_draws += 1
                if rec.is_archived_synthetic_negative:
                    arch_synth_neg_draws += 1
            else:
                code_counts[rec.distinct_code_count] += 1
                if rec.distinct_code_count >= 2:
                    multi_code_draws += 1
                    lang_multi_draws[rec.lang] += 1
                    source_multi_draws[src_ds] += 1
                    multi_rows_drawn.add(idx)
                    multi_fams_drawn.add(rec.source_family)
                if rec.is_translation:
                    trans_draws += 1
                if rec.is_synthetic:
                    synth_draws += 1

        distinct_fams = len(fam_counts)
        mean_fam_rep = (actual / distinct_fams) if distinct_fams else 0.0
        max_fam_rep = max(fam_counts.values(), default=0)
        fam_repeat_rate = ((actual - distinct_fams) / actual) if actual else 0.0

        def _summarize_repeat_dist(counts_map: Mapping[Any, int], total_draws_val: int) -> dict[str, float]:
            if not counts_map:
                return {"min": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
            sorted_vals = sorted(counts_map.values())
            n_items = len(sorted_vals)
            mid = n_items // 2
            med = (
                float(sorted_vals[mid])
                if (n_items % 2 == 1)
                else 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])
            )
            p95_i = min(n_items - 1, int(math.ceil(0.95 * n_items)) - 1)
            return {
                "min": float(sorted_vals[0]),
                "median": float(med),
                "p95": float(sorted_vals[p95_i]),
                "max": float(sorted_vals[-1]),
                "mean": float(total_draws_val / n_items),
            }

        example_repeat_stats = _summarize_repeat_dist(row_counts, actual)
        family_repeat_stats = _summarize_repeat_dist(fam_counts, actual)
        top_repeated_families = tuple(fam_counts.most_common(25))

        language_repeat_stats: dict[str, dict[str, float | int]] = {}
        for lg in sorted(lang_counts):
            lg_draws = lang_counts[lg]
            lg_distinct_rows = len(lang_row_counts[lg])
            lg_distinct_fams = len(lang_fam_counts[lg])
            language_repeat_stats[lg] = {
                "draws": int(lg_draws),
                "distinct_rows": int(lg_distinct_rows),
                "distinct_families": int(lg_distinct_fams),
                "mean_row_repeats": float(lg_draws / lg_distinct_rows) if lg_distinct_rows else 0.0,
                "max_row_repeats": int(max(lang_row_counts[lg].values(), default=0)),
                "mean_family_repeats": float(lg_draws / lg_distinct_fams) if lg_distinct_fams else 0.0,
                "max_family_repeats": int(max(lang_fam_counts[lg].values(), default=0)),
                "repeat_rate": float((lg_draws - lg_distinct_fams) / lg_draws) if lg_draws else 0.0,
                "multi_code_draws": int(lang_multi_draws[lg]),
                "multi_code_share": float(lang_multi_draws[lg] / lg_draws) if lg_draws else 0.0,
            }

        source_repeat_stats: dict[str, dict[str, float | int]] = {}
        for src in sorted(source_ds_counts):
            src_draws = source_ds_counts[src]
            src_distinct_rows = len(source_row_counts[src])
            src_distinct_fams = len(source_fam_counts[src])
            source_repeat_stats[src] = {
                "draws": int(src_draws),
                "distinct_rows": int(src_distinct_rows),
                "distinct_families": int(src_distinct_fams),
                "mean_row_repeats": float(src_draws / src_distinct_rows) if src_distinct_rows else 0.0,
                "max_row_repeats": int(max(source_row_counts[src].values(), default=0)),
                "mean_family_repeats": float(src_draws / src_distinct_fams) if src_distinct_fams else 0.0,
                "max_family_repeats": int(max(source_fam_counts[src].values(), default=0)),
                "repeat_rate": float((src_draws - src_distinct_fams) / src_draws) if src_draws else 0.0,
                "multi_code_draws": int(source_multi_draws[src]),
                "multi_code_share": float(source_multi_draws[src] / src_draws) if src_draws else 0.0,
            }

        # Per-rank and per-global-optimizer-batch multi-target share telemetry.
        def _is_multi(idx_val: int) -> bool:
            r = self._meta_by_index[idx_val]
            return (not r.is_negative) and (r.distinct_code_count >= 2)

        per_rank_shares: dict[int, float] = {}
        for r_idx in range(self.num_replicas):
            r_slice = indices[r_idx :: self.num_replicas]
            if r_slice:
                per_rank_shares[r_idx] = sum(1 for x in r_slice if _is_multi(x)) / len(r_slice)
            else:
                per_rank_shares[r_idx] = 0.0

        opt_batch_size = max(1, self.config.batch_size * self.num_replicas * self.config.grad_accum_steps)
        global_batch_shares: list[float] = []
        for start in range(0, actual, opt_batch_size):
            chunk = indices[start : start + opt_batch_size]
            if chunk:
                global_batch_shares.append(sum(1 for x in chunk if _is_multi(x)) / len(chunk))

        min_global_batch_share = min(global_batch_shares) if global_batch_shares else 0.0
        mean_global_batch_share = (
            sum(global_batch_shares) / len(global_batch_shares) if global_batch_shares else 0.0
        )
        min_rank_share = min(per_rank_shares.values()) if per_rank_shares else 0.0

        total_multi_share = (multi_code_draws / actual) if actual else 0.0
        quota_met = (
            True
            if min_multi_code_share_target <= 0.0
            else (
                actual > 0
                and total_multi_share >= min_multi_code_share_target - 1e-12
                and min_global_batch_share >= min_multi_code_share_target - 1e-12
                and min_rank_share >= min_multi_code_share_target - 1e-12
            )
        )

        ordinary_draws = actual - neg_draws
        code_shares = {
            c: (n / ordinary_draws if ordinary_draws else 0.0)
            for c, n in sorted(code_counts.items())
        }
        lang_shares = {
            lang: (n / actual if actual else 0.0)
            for lang, n in sorted(lang_counts.items())
        }
        source_ds_cov = {
            ds: (len(source_ds_unique_rows[ds]) / avail if avail else 0.0)
            for ds, avail in sorted(self._available_by_source_dataset.items())
        }

        return SamplerAuditReport(
            epoch=epoch,
            phase=phase,
            num_replicas=self.num_replicas,
            rank=rank,
            requested_draws=requested_draws,
            actual_draws=actual,
            distinct_indices=len(row_counts),
            distinct_source_families=distinct_fams,
            total_available_families=len(self._all_families),
            mean_family_repeats=mean_fam_rep,
            max_family_repeats=max_fam_rep,
            family_repeat_rate=fam_repeat_rate,
            code_count_counts=dict(sorted(code_counts.items())),
            code_count_shares=code_shares,
            multi_code_share=(multi_code_draws / ordinary_draws if ordinary_draws else 0.0),
            language_counts=dict(sorted(lang_counts.items())),
            language_shares=lang_shares,
            translation_draws=trans_draws,
            translation_share=(trans_draws / actual if actual else 0.0),
            synthetic_draws=synth_draws,
            synthetic_share=(synth_draws / actual if actual else 0.0),
            negative_draws=neg_draws,
            negative_share=(neg_draws / actual if actual else 0.0),
            synthetic_negative_draws=synth_neg_draws,
            synthetic_negative_share=(synth_neg_draws / actual if actual else 0.0),
            archived_synthetic_negative_draws=arch_synth_neg_draws,
            cap_exhausted=cap_exhausted,
            min_multi_code_share_target=min_multi_code_share_target,
            quota_met=quota_met,
            per_global_batch_min_multi_share=min_global_batch_share,
            per_global_batch_mean_multi_share=mean_global_batch_share,
            per_rank_min_multi_share=min_rank_share,
            per_rank_multi_shares=per_rank_shares,
            example_repeat_stats=example_repeat_stats,
            multi_target_example_coverage=(
                len(multi_rows_drawn) / len(self._multi_ordinary_records)
                if self._multi_ordinary_records
                else 0.0
            ),
            multi_target_family_coverage=(
                len(multi_fams_drawn) / len(self._all_multi_families)
                if self._all_multi_families
                else 0.0
            ),
            parent_id_coverage=(
                distinct_fams / len(self._all_families) if self._all_families else 0.0
            ),
            source_dataset_counts=dict(sorted(source_ds_counts.items())),
            source_dataset_coverage=source_ds_cov,
            origin_counts=dict(sorted(origin_counts.items())),
            overall_multi_code_share=total_multi_share,
            total_multi_code_draws=multi_code_draws,
            language_repeat_stats=language_repeat_stats,
            source_repeat_stats=source_repeat_stats,
            family_repeat_stats=family_repeat_stats,
            family_repeat_counts=dict(sorted(fam_counts.items())),
            top_repeated_families=top_repeated_families,
            frequency_draws=Counter(str(self.coverage_weights[i]) for i in indices
                                    if i in self.coverage_weights) if self.coverage_weights else {},
        )

    def _build_quota_enforced_global_indices(
        self,
        *,
        epoch: int,
        requested_total: int,
        quota: float,
        eff_phase: str,
        rng: random.Random,
        family_draws: Counter[str],
    ) -> tuple[list[int], bool]:
        """Construct deterministic global batch layout guaranteeing >=``quota`` on EVERY
        rank, EVERY rank micro-batch, and EVERY global optimizer batch.

        Raises ``MultiTargetQuotaError`` with a clear structured audit if the pool
        or configured family/negative caps prevent achieving ``quota``.
        """
        bs = self.config.batch_size
        world = self.num_replicas
        global_bs = world * bs

        effective_total = requested_total
        if self.config.drop_last and global_bs > 0:
            effective_total = (effective_total // global_bs) * global_bs

        if effective_total <= 0:
            if requested_total > 0 and self.config.enforce_min_multi_target_quota:
                raise MultiTargetQuotaError(
                    f"Cannot satisfy multi-target quota {quota:.2f}: effective_total=0 "
                    f"(requested_total={requested_total}, global_batch_size={global_bs}, drop_last={self.config.drop_last}).",
                    audit={
                        "reason": "zero_effective_draws",
                        "requested_total": requested_total,
                        "global_batch_size": global_bs,
                        "requested_quota": quota,
                        "phase": eff_phase,
                    },
                )
            return [], False

        if not self._multi_ordinary_records:
            raise MultiTargetQuotaError(
                f"Cannot satisfy multi-target quota {quota:.2f} in phase={eff_phase!r}: "
                f"pool has 0 examples with >=2 distinct annotated PST2 targets "
                f"(total_ordinary={len(self._ordinary_records)}).",
                audit={
                    "reason": "no_multi_target_rows_in_pool",
                    "available_multi_target_rows": 0,
                    "available_multi_target_families": 0,
                    "available_single_target_rows": len(self._single_ordinary_records),
                    "requested_quota": quota,
                    "phase": eff_phase,
                },
            )

        if self.config.enforce_min_multi_target_quota and self._effective_max_neg_share > (1.0 - quota) + 1e-12:
            raise MultiTargetQuotaError(
                f"Conflicting sampler caps in phase={eff_phase!r}: max_negative_share "
                f"({self._effective_max_neg_share:.4f}) + min_multi_code_share ({quota:.4f}) > 1.0.",
                audit={
                    "reason": "conflicting_negative_share_cap",
                    "max_negative_share": float(self._effective_max_neg_share),
                    "requested_quota": quota,
                    "phase": eff_phase,
                },
            )

        # Determine exact per-rank micro-batch sizes matching strided sharding global[r::world].
        per_rank_totals = [
            (effective_total // world) + (1 if r < (effective_total % world) else 0)
            for r in range(world)
        ]
        rank_chunk_sizes: list[list[int]] = []
        total_multi_needed = 0
        for r_total in per_rank_totals:
            chunks: list[int] = []
            rem = r_total
            while rem > 0:
                c = min(bs, rem)
                chunks.append(c)
                total_multi_needed += int(math.ceil(quota * c - 1e-12))
                rem -= c
            rank_chunk_sizes.append(chunks)

        total_other_needed = effective_total - total_multi_needed

        # Select negatives strictly within non-multi slots (negatives have 0 occupational targets).
        neg_indices = self._select_negative_indices(effective_total, rng, family_draws)
        if len(neg_indices) > total_other_needed:
            neg_indices = neg_indices[:total_other_needed]

        # Select multi-target draws strictly from grounded repo multi-target records (>=2 distinct codes).
        multi_indices, multi_cap_exhausted = self._select_ordinary_indices(
            total_multi_needed,
            eff_phase,
            rng,
            family_draws,
            record_pool=self._multi_ordinary_records,
        )
        if len(multi_indices) < total_multi_needed:
            raise MultiTargetQuotaError(
                f"Cannot satisfy multi-target quota {quota:.2f} in phase={eff_phase!r}: "
                f"needed {total_multi_needed} multi-target draws across {effective_total} total draws, "
                f"but only {len(multi_indices)} achievable under pool/caps "
                f"(available_multi_rows={len(self._multi_ordinary_records)}, "
                f"available_multi_families={len(self._all_multi_families)}, "
                f"max_repeats_per_family={self.config.max_repeats_per_family}).",
                audit={
                    "reason": "insufficient_achievable_multi_target_draws",
                    "requested_quota": quota,
                    "effective_total": effective_total,
                    "required_multi_draws": total_multi_needed,
                    "achievable_multi_draws": len(multi_indices),
                    "available_multi_target_rows": len(self._multi_ordinary_records),
                    "available_multi_target_families": len(self._all_multi_families),
                    "max_repeats_per_family": self.config.max_repeats_per_family,
                    "phase": eff_phase,
                },
            )

        # Select remaining non-multi draws from singleton pool (falling back to multi pool if no singletons).
        single_needed = max(0, total_other_needed - len(neg_indices))
        name_count = min(len(self._name_pool), single_needed // 20)
        rare_count = min(len(self._rare_pool), single_needed // 20)
        single_needed -= name_count + rare_count
        single_indices: list[int] = []
        single_cap_exhausted = False
        if single_needed > 0:
            if self._single_ordinary_records:
                single_indices, single_cap_exhausted = self._select_ordinary_indices(
                    single_needed,
                    eff_phase,
                    rng,
                    family_draws,
                    record_pool=self._single_ordinary_records,
                )
            if len(single_indices) < single_needed:
                # Top up remaining non-multi slots with additional multi-target draws (keeps share >= quota!).
                shortfall = single_needed - len(single_indices)
                extra_multi, extra_exhausted = self._select_ordinary_indices(
                    shortfall,
                    eff_phase,
                    rng,
                    family_draws,
                    record_pool=self._multi_ordinary_records,
                )
                single_indices.extend(extra_multi)
                single_cap_exhausted = single_cap_exhausted or extra_exhausted

        other_pool = single_indices + neg_indices
        if name_count:
            start = epoch * name_count
            other_pool.extend(self._name_pool[(start+i) % len(self._name_pool)] for i in range(name_count))
        if rare_count:
            start = epoch * rare_count
            other_pool.extend(self._rare_pool[(start+i) % len(self._rare_pool)] for i in range(rare_count))
        rng.shuffle(multi_indices)
        rng.shuffle(other_pool)

        # Ensure exact total slots can be filled without leaving -1 holes that would shift strided sharding!
        total_available_selected = len(multi_indices) + len(other_pool)
        if total_available_selected < effective_total:
            if self.config.enforce_min_multi_target_quota:
                # Re-plan chunk sizes cleanly to achievable draw count (respecting drop_last & world geometry).
                achievable_total = total_available_selected
                if self.config.drop_last and global_bs > 0:
                    achievable_total = (achievable_total // global_bs) * global_bs
                if achievable_total <= 0:
                    raise MultiTargetQuotaError(
                        f"Cannot fill any complete global batch under caps in phase={eff_phase!r}: "
                        f"achievable_draws={total_available_selected}, global_batch_size={global_bs}.",
                        audit={
                            "reason": "insufficient_achievable_total_draws",
                            "requested_quota": quota,
                            "effective_total": effective_total,
                            "achievable_draws": total_available_selected,
                            "global_batch_size": global_bs,
                            "phase": eff_phase,
                        },
                    )
                effective_total = achievable_total
                per_rank_totals = [
                    (effective_total // world) + (1 if r < (effective_total % world) else 0)
                    for r in range(world)
                ]
                rank_chunk_sizes = []
                recomputed_multi_needed = 0
                for r_total in per_rank_totals:
                    chunks = []
                    rem = r_total
                    while rem > 0:
                        c = min(bs, rem)
                        chunks.append(c)
                        recomputed_multi_needed += int(math.ceil(quota * c - 1e-12))
                        rem -= c
                    rank_chunk_sizes.append(chunks)
                if len(multi_indices) < recomputed_multi_needed:
                    raise MultiTargetQuotaError(
                        f"Cannot satisfy multi-target quota {quota:.2f} after cap adjustment: "
                        f"needed {recomputed_multi_needed}, have {len(multi_indices)}.",
                        audit={
                            "reason": "insufficient_multi_after_cap_adjustment",
                            "requested_quota": quota,
                            "effective_total": effective_total,
                            "required_multi_draws": recomputed_multi_needed,
                            "achievable_multi_draws": len(multi_indices),
                            "phase": eff_phase,
                        },
                    )

        # Interleave into global_indices so strided sharding global[r::world] gives EVERY
        # rank micro-batch >= ceil(quota * chunk_len) multi-target draws!
        global_slots: list[int] = [-1] * effective_total
        m_pos = 0
        o_pos = 0
        max_chunks = max((len(cs) for cs in rank_chunk_sizes), default=0)

        for chunk_idx in range(max_chunks):
            for r in range(world):
                if chunk_idx >= len(rank_chunk_sizes[r]):
                    continue
                c_len = rank_chunk_sizes[r][chunk_idx]
                c_multi = int(math.ceil(quota * c_len - 1e-12))
                c_other = c_len - c_multi
                batch_items: list[int] = []
                batch_items.extend(multi_indices[m_pos : m_pos + c_multi])
                m_pos += c_multi
                avail_other = min(c_other, len(other_pool) - o_pos)
                batch_items.extend(other_pool[o_pos : o_pos + avail_other])
                o_pos += avail_other
                # If other_pool ran short (e.g. family cap on singletons), fill with multi.
                while len(batch_items) < c_len and m_pos < len(multi_indices):
                    batch_items.append(multi_indices[m_pos])
                    m_pos += 1
                if len(batch_items) < c_len:
                    raise MultiTargetQuotaError(
                        f"Failed to fill rank {r} micro-batch {chunk_idx} ({len(batch_items)}/{c_len}) "
                        f"while enforcing quota {quota:.2f}.",
                        audit={
                            "reason": "incomplete_rank_microbatch",
                            "rank": r,
                            "chunk_idx": chunk_idx,
                            "filled": len(batch_items),
                            "expected": c_len,
                            "requested_quota": quota,
                        },
                    )
                rng.shuffle(batch_items)
                rank_offset = chunk_idx * bs
                for j, idx_val in enumerate(batch_items):
                    global_pos = (rank_offset + j) * world + r
                    global_slots[global_pos] = idx_val

        global_indices_list = list(global_slots)
        return global_indices_list, (multi_cap_exhausted or single_cap_exhausted)

    def build_global_plan(self, epoch: int | None = None) -> GlobalBatchPlan:
        """Build ONE deterministic global batch plan and shard it cleanly to ``self.rank``."""
        use_epoch = self.epoch if epoch is None else int(epoch)
        eff_phase = self._effective_phase(use_epoch)
        key = (self.seed, use_epoch, eff_phase, self._stage)
        if self.config.coverage_round and getattr(self, "_plan_key", None) == key:
            return self._cached_plan
        salt = "d2_joint_plan" if not self._stage else f"d2_joint_plan_stage_{self._stage}"
        rng = _make_plan_rng(self.seed, use_epoch, salt=salt)

        if self.config.total_draws is not None:
            requested_total = int(self.config.total_draws)
        else:
            requested_total = len(self._ordinary_records)

        family_draws: Counter[str] = Counter()
        active_quota = self.active_quota

        if active_quota > 0.0:
            global_indices_list, cap_exhausted = self._build_quota_enforced_global_indices(
                epoch=use_epoch,
                requested_total=requested_total,
                quota=active_quota,
                eff_phase=eff_phase,
                rng=rng,
                family_draws=family_draws,
            )
        else:
            # 1. Select N3 negatives first under hard exposure caps (outside multi-job strata).
            neg_indices = self._select_negative_indices(requested_total, rng, family_draws)
            ordinary_target = max(0, requested_total - len(neg_indices))

            # 2. Select ordinary records jointly by (lang, source_family, distinct_code_count).
            ordinary_indices, cap_exhausted = self._select_ordinary_indices(
                ordinary_target, eff_phase, rng, family_draws
            )

            # Fixed-point safeguard: if ordinary selection shrank under family/translation
            # caps, trim excess negative draws so negative & synthetic-negative shares
            # strictly stay within configured caps on the actual finalized draw count.
            if neg_indices:
                while neg_indices:
                    total_cur = len(ordinary_indices) + len(neg_indices)
                    synth_neg_cur = sum(
                        1 for idx in neg_indices if self._meta_by_index[idx].is_synthetic_negative
                    )
                    neg_over = len(neg_indices) > int(
                        math.floor(total_cur * self._effective_max_neg_share + 1e-12)
                    )
                    synth_neg_over = synth_neg_cur > int(
                        math.floor(total_cur * self._effective_max_synth_neg_share + 1e-12)
                    )
                    if not neg_over and not synth_neg_over:
                        break
                    drop_pos = None
                    if synth_neg_over:
                        for pos in range(len(neg_indices) - 1, -1, -1):
                            if self._meta_by_index[neg_indices[pos]].is_synthetic_negative:
                                drop_pos = pos
                                break
                    if drop_pos is None:
                        drop_pos = len(neg_indices) - 1
                    neg_indices.pop(drop_pos)

            # 3. Combine and deterministically shuffle globally (independent of num_replicas/rank!).
            global_indices_list = ordinary_indices + neg_indices
            rng.shuffle(global_indices_list)

            # If drop_last=True, trim to exact multiple of (num_replicas * batch_size).
            global_batch_size = self.num_replicas * self.config.batch_size
            if self.config.drop_last and global_batch_size > 0:
                usable = (len(global_indices_list) // global_batch_size) * global_batch_size
                global_indices_list = global_indices_list[:usable]

        # 4. Shard cleanly across ranks without overlap (strided partition preserves balance).
        rank_indices_list = global_indices_list[self.rank :: self.num_replicas]
        bs = self.config.batch_size
        rank_batches_list: list[tuple[int, ...]] = []
        for start in range(0, len(rank_indices_list), bs):
            chunk = rank_indices_list[start : start + bs]
            if self.config.drop_last and len(chunk) < bs:
                continue
            rank_batches_list.append(tuple(chunk))

        audit = self._compute_audit_report(
            global_indices_list,
            epoch=use_epoch,
            phase=eff_phase,
            requested_draws=requested_total,
            cap_exhausted=cap_exhausted,
            rank=None,
            min_multi_code_share_target=active_quota,
        )

        if active_quota > 0.0 and not audit.quota_met:
            raise MultiTargetQuotaError(
                f"Multi-target quota verification failed in epoch={use_epoch}, phase={eff_phase!r}: "
                f"target>={active_quota:.2f}, per_global_batch_min={audit.per_global_batch_min_multi_share:.4f}, "
                f"per_rank_min={audit.per_rank_min_multi_share:.4f}, overall={audit.multi_code_share:.4f}.",
                audit=audit.to_dict(),
            )

        plan = GlobalBatchPlan(
            epoch=use_epoch,
            phase=eff_phase,
            global_indices=tuple(global_indices_list),
            rank_indices=tuple(rank_indices_list),
            rank_batches=tuple(rank_batches_list),
            audit_report=audit,
        )
        if self.config.coverage_round:
            self._cached_plan, self._plan_key = plan, key
        return plan

    def iter_rank_batches(self, epoch: int | None = None) -> Iterator[list[int]]:
        """Yield batches of indices for ``self.rank`` without mutating ``self.epoch``."""
        plan = self.build_global_plan(epoch=epoch)
        self.last_plan = plan
        self.last_audit_report = plan.audit_report
        for batch in plan.rank_batches:
            yield list(batch)

    def iter_rank_indices(self, epoch: int | None = None) -> Iterator[int]:
        """Yield flat indices for ``self.rank`` without mutating ``self.epoch``."""
        plan = self.build_global_plan(epoch=epoch)
        self.last_plan = plan
        self.last_audit_report = plan.audit_report
        yield from plan.rank_indices

    def __iter__(self) -> Iterator[Any]:
        current_epoch = self.epoch
        start_cursor = self._cursor

        plan = self.build_global_plan(epoch=current_epoch)
        self.last_plan = plan
        self.last_audit_report = plan.audit_report

        if self.config.yield_batches:
            items: Sequence[Any] = plan.rank_batches
            as_list = True
        else:
            items = plan.rank_indices
            as_list = False

        def _gen() -> Iterator[Any]:
            self._cursor = start_cursor
            for pos in range(start_cursor, len(items)):
                item = list(items[pos]) if as_list else items[pos]
                if self.config.coverage_round and as_list:
                    # Absolute global draw positions survive worker prefetch and resume.
                    item = [(i, current_epoch, (pos*self.config.batch_size+j)*self.num_replicas+self.rank)
                            for j, i in enumerate(item)]
                self._cursor = pos + 1
                yield item
            # Epoch finished cleanly: reset cursor and auto-advance epoch if configured.
            self._cursor = 0
            if self.config.auto_advance_epoch:
                self.epoch = current_epoch + 1

        return _gen()

    def __len__(self) -> int:
        plan = self.build_global_plan(epoch=self.epoch)
        if self.config.yield_batches:
            return max(0, len(plan.rank_batches) - self._cursor)
        return max(0, len(plan.rank_indices) - self._cursor)


# ---------------------------------------------------------------------------
# Exposure Budget Estimator (Package D2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExposureBudgetEstimate:
    """Pre-launch exposure calculation in optimizer steps, examples seen, and family repeats."""

    max_steps: int
    per_gpu_batch_size: int
    world_size: int
    global_micro_batch_size: int
    total_examples_seen: int
    num_train_rows: int
    num_distinct_families: int
    num_multi_code_families: int
    effective_epochs: float
    mean_draws_per_family: float
    multi_code_share: float
    expected_multi_code_draws: float
    mean_draws_per_multi_code_family: float
    expected_translation_draws: float
    expected_synthetic_draws: float
    expected_negative_draws: float
    step_phases: tuple[dict[str, int], ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "per_gpu_batch_size": self.per_gpu_batch_size,
            "world_size": self.world_size,
            "global_micro_batch_size": self.global_micro_batch_size,
            "total_examples_seen": self.total_examples_seen,
            "num_train_rows": self.num_train_rows,
            "num_distinct_families": self.num_distinct_families,
            "num_multi_code_families": self.num_multi_code_families,
            "effective_epochs": self.effective_epochs,
            "mean_draws_per_family": self.mean_draws_per_family,
            "multi_code_share": self.multi_code_share,
            "expected_multi_code_draws": self.expected_multi_code_draws,
            "mean_draws_per_multi_code_family": self.mean_draws_per_multi_code_family,
            "expected_translation_draws": self.expected_translation_draws,
            "expected_synthetic_draws": self.expected_synthetic_draws,
            "expected_negative_draws": self.expected_negative_draws,
            "step_phases": [dict(p) for p in self.step_phases],
            "warnings": list(self.warnings),
        }


def estimate_exposure_budget(
    *,
    num_train_rows: int,
    num_distinct_families: int,
    num_multi_code_families: int,
    per_gpu_batch_size: int,
    max_steps: int,
    world_size: int = 1,
    grad_accum_steps: int = 1,
    late_phase_schedule: Sequence[tuple[int, int]] | None = None,
    multi_code_share: float | None = None,
    translation_share: float = 0.0,
    synthetic_share: float = 0.0,
    negative_share: float = 0.0,
    high_family_repeat_threshold: float = 500.0,
) -> ExposureBudgetEstimate:
    """Compute exact examples seen and per-family exposure across a training schedule.

    ``late_phase_schedule`` accepts ``[(start_step, grad_accum_steps), ...]``,
    e.g. ``[(50000, 2), (75000, 4), (100000, 8)]`` for the local Slurm schedule
    (4 ranks * 512 batch * 150,000 steps -> 1,228,800,000 examples seen).
    """
    if num_train_rows < 1 or num_distinct_families < 1:
        raise ValueError("num_train_rows and num_distinct_families must be >= 1.")
    if num_multi_code_families < 0:
        raise ValueError("num_multi_code_families must be >= 0.")
    if per_gpu_batch_size < 1 or world_size < 1 or grad_accum_steps < 1 or max_steps < 0:
        raise ValueError("Batch size, world_size, grad_accum_steps must be >= 1 and max_steps >= 0.")

    global_micro_bs = int(per_gpu_batch_size) * int(world_size)

    # Normalize piecewise schedule sorted by start_step.
    transitions: list[tuple[int, int]] = [(0, int(grad_accum_steps))]
    if late_phase_schedule:
        for start_step, accum in sorted(late_phase_schedule, key=lambda x: int(x[0])):
            s = int(start_step)
            a = int(accum)
            if a < 1:
                raise ValueError(f"grad_accum_steps must be >= 1; got {a}.")
            if 0 < s < max_steps:
                transitions.append((s, a))
            elif s == 0:
                transitions[0] = (0, a)

    step_phases: list[dict[str, int]] = []
    total_examples = 0
    for idx, (start_s, accum) in enumerate(transitions):
        end_s = transitions[idx + 1][0] if (idx + 1) < len(transitions) else int(max_steps)
        if end_s <= start_s:
            continue
        steps_in_phase = end_s - start_s
        effective_batch = global_micro_bs * accum
        phase_examples = steps_in_phase * effective_batch
        total_examples += phase_examples
        step_phases.append(
            {
                "start_step": start_s,
                "end_step": end_s,
                "steps": steps_in_phase,
                "grad_accum_steps": accum,
                "effective_batch_size": effective_batch,
                "examples_seen": phase_examples,
            }
        )

    eff_multi_share = (
        float(multi_code_share)
        if multi_code_share is not None
        else (num_multi_code_families / num_distinct_families)
    )
    expected_multi_draws = total_examples * eff_multi_share
    mean_draws_per_family = total_examples / num_distinct_families
    mean_draws_per_multi_family = (
        expected_multi_draws / num_multi_code_families if num_multi_code_families > 0 else 0.0
    )

    warnings: list[str] = []
    if mean_draws_per_family > high_family_repeat_threshold:
        warnings.append(
            f"high_family_exposure: mean {mean_draws_per_family:.1f} draws/family "
            f"exceeds threshold {high_family_repeat_threshold:.1f}."
        )
    if mean_draws_per_multi_family > high_family_repeat_threshold:
        warnings.append(
            f"high_multi_code_family_exposure: mean {mean_draws_per_multi_family:.1f} "
            f"draws/multi-code family exceeds threshold {high_family_repeat_threshold:.1f}."
        )
    if eff_multi_share < MIN_MULTI_TARGET_DRAW_QUOTA and num_multi_code_families > 0:
        warnings.append(
            f"below_binding_multi_target_quota: {eff_multi_share:.3f} < {MIN_MULTI_TARGET_DRAW_QUOTA:.2f} (Req 2)."
        )

    return ExposureBudgetEstimate(
        max_steps=int(max_steps),
        per_gpu_batch_size=int(per_gpu_batch_size),
        world_size=int(world_size),
        global_micro_batch_size=global_micro_bs,
        total_examples_seen=total_examples,
        num_train_rows=int(num_train_rows),
        num_distinct_families=int(num_distinct_families),
        num_multi_code_families=int(num_multi_code_families),
        effective_epochs=total_examples / num_train_rows,
        mean_draws_per_family=mean_draws_per_family,
        multi_code_share=eff_multi_share,
        expected_multi_code_draws=expected_multi_draws,
        mean_draws_per_multi_code_family=mean_draws_per_multi_family,
        expected_translation_draws=total_examples * float(translation_share),
        expected_synthetic_draws=total_examples * float(synthetic_share),
        expected_negative_draws=total_examples * float(negative_share),
        step_phases=tuple(step_phases),
        warnings=tuple(warnings),
    )
