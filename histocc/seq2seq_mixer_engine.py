from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import statistics
import random
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from collections import Counter
from dataclasses import dataclass, replace

from .quota_schedule import Curriculum, LIMITS
from .training_report import record_validation

try:
    import torch
    import torch.distributed as dist
    from torch.amp import autocast, GradScaler
    from torch import nn
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python environments without torch
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    autocast = None  # type: ignore[assignment]
    GradScaler = Any  # type: ignore[misc,assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency
    class _TqdmFallback:
        def __init__(self, iterable=None, **kwargs):
            self._iterable = iterable if iterable is not None else []

        def __iter__(self):
            return iter(self._iterable)

        @staticmethod
        def write(msg: str) -> None:
            print(msg)

    tqdm = _TqdmFallback  # type: ignore[assignment]

try:
    from sklearn.metrics import accuracy_score
except ImportError:  # pragma: no cover - optional dependency
    accuracy_score = None  # type: ignore[assignment]

from .formatter import BOS_IDX, EOS_IDX, PAD_IDX, SEP_IDX
from .input_profiles import PST2_V2_PROFILE, InputProfile, get_input_profile
from .utils import (
    Averager,
    order_invariant_accuracy,
    update_summary,
)
from .utils.io import (
    atomic_torch_save,
    atomic_write_json,
    extract_inference_state_dict,
    save_inference_artifact,
)
from .eval_metrics import (
    DistributedMetricAccumulator,
    EvalRecord,
    all_reduce_language_metric_tensors,
    check_distributed_errors,
)
from .evaluation_runner import (
    CheckpointPromotionDecision,
    CollapseGateResult,
    EvaluationReport,
    FlatHeadMetricAccumulator,
    FrozenValidationPanel,
    MultiTargetCollapseGateConfig,
    TeacherForcedDiagnosticAccumulator,
    evaluate_checkpoint_promotion,
    evaluate_multi_target_collapse_gate,
    load_baseline_metrics_json,
    preserve_model_training_mode,
    run_free_decoding_evaluation,
    select_best_checkpoint,
    select_frozen_validation_panel,
    synchronized_evaluation_work,
)
from .samplers import (
    JointStratifiedBatchSampler,
    MIN_MULTI_TARGET_DRAW_QUOTA,
    MultiTargetQuotaError,
)
from .model_assets import Seq2SeqMixerOccCANINE
from .utils.decoder import ConstrainedSetDecoder, CompiledPrefixTable, mixer_greedy_decode
from .target_cleaning import clean_target_value

if _HAS_TORCH:
    from .utils.masking import create_mask, generate_square_subsequent_mask
    from .loss import LossMixer
    from .loss.mixer import PST2MixerLoss, measure_encoder_grad_contributions
else:  # pragma: no cover - pure-Python environments without torch
    create_mask = None  # type: ignore[assignment]
    generate_square_subsequent_mask = None  # type: ignore[assignment]
    LossMixer = Any  # type: ignore[misc,assignment]
    PST2MixerLoss = Any  # type: ignore[misc,assignment]
    measure_encoder_grad_contributions = None  # type: ignore[assignment]

_no_grad_decorator = torch.no_grad() if (_HAS_TORCH and torch is not None) else (lambda fn: fn)


_LOSS_DIAGNOSTICS_RAN = False
_REQUESTED_STOP_SIGNAL: str | None = None


def _request_stop(signum, _frame) -> None:
    global _REQUESTED_STOP_SIGNAL
    try:
        _REQUESTED_STOP_SIGNAL = signal.Signals(signum).name
    except ValueError:
        _REQUESTED_STOP_SIGNAL = str(signum)


def _install_signal_handlers() -> None:
    for signame in ("SIGUSR1", "SIGTERM"):
        signum = getattr(signal, signame, None)
        if signum is not None:
            signal.signal(signum, _request_stop)


def _stop_requested() -> bool:
    return _REQUESTED_STOP_SIGNAL is not None


def _is_dist_initialized() -> bool:
    return bool(_HAS_TORCH and dist is not None and dist.is_available() and dist.is_initialized())


def _get_rank_and_world() -> tuple[int, int]:
    if _is_dist_initialized():
        return int(dist.get_rank()), int(dist.get_world_size())
    return 0, 1


def _distributed_stop_requested(device: Any) -> bool:
    global _REQUESTED_STOP_SIGNAL
    requested = 1 if _stop_requested() else 0
    if _is_dist_initialized():
        flag = torch.tensor(requested, device=device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        requested = int(flag.item())
        if requested and _REQUESTED_STOP_SIGNAL is None:
            _REQUESTED_STOP_SIGNAL = "REMOTE_STOP"
    return bool(requested)


def ddp_sync_point(tag: str, step: int, device: Any) -> None:
    if not _is_dist_initialized():
        return
    dist.barrier()


def ddp_broadcast(tensor: Any, tag: str, step: int, device: Any) -> Any:
    if not _is_dist_initialized():
        return tensor
    dist.broadcast(tensor, src=0)
    return tensor


# ---------------------------------------------------------------------------
# Package E: Unified Gradient Accumulation, AMP Step Guard & DDP Sync Helpers
# ---------------------------------------------------------------------------


@dataclass
class GradAccumWindowState:
    """Tracks microbatches and examples inside an active gradient accumulation window."""

    target_grad_accum_steps: int = 1
    microbatches_in_window: int = 0
    examples_in_window: int = 0

    def record_microbatch(self, num_examples: int) -> None:
        self.microbatches_in_window += 1
        self.examples_in_window += int(num_examples)

    def reset(self, *, target_grad_accum_steps: int | None = None) -> None:
        if target_grad_accum_steps is not None:
            self.target_grad_accum_steps = int(target_grad_accum_steps)
        self.microbatches_in_window = 0
        self.examples_in_window = 0

    @property
    def is_ready(self) -> bool:
        return self.microbatches_in_window >= self.target_grad_accum_steps

    @property
    def has_pending(self) -> bool:
        return self.microbatches_in_window > 0


@dataclass(frozen=True)
class GradAccumUpdateResult:
    """Outcome of one unified full or partial gradient-accumulation optimizer update."""

    step_taken: bool
    amp_step_skipped: bool
    microbatches_in_window: int
    examples_in_window: int
    grad_rescale_factor: float
    prev_scaler_scale: float | None
    new_scaler_scale: float | None
    new_step: int
    scheduler_stepped: bool


def compute_partial_window_grad_rescale(
    actual_microbatches: int,
    target_grad_accum_steps: int,
    *,
    loss_divisor: float | None = None,
    actual_examples: int | None = None,
    normalize_by_examples: bool = False,
) -> float:
    """Compute exact gradient rescale factor for full or partial accumulation windows.

    - Standard mode (``normalize_by_examples=False``): each microbatch backward divided
      its mean loss by ``loss_divisor`` (default ``target_grad_accum_steps``). For a
      full window ``actual_microbatches == loss_divisor`` this returns ``1.0``. For a
      partial window (e.g., 2 of 4 microbatches at epoch end) this returns
      ``loss_divisor / actual_microbatches`` (``2.0``) so the accumulated gradient equals
      the exact unweighted mean over the ``actual_microbatches`` in the window.
    - Example-weighted mode (``normalize_by_examples=True``): each microbatch backward
      accumulated sum-of-example gradients scaled by ``1 / loss_divisor``; rescaling by
      ``loss_divisor / actual_examples`` yields the exact per-example mean gradient.
    """
    if actual_microbatches <= 0:
        return 0.0
    divisor = float(target_grad_accum_steps if loss_divisor is None else loss_divisor)
    if divisor <= 0.0:
        raise ValueError(f"loss_divisor must be > 0, got {divisor}.")
    if normalize_by_examples:
        if actual_examples is None or actual_examples <= 0:
            return 0.0
        return divisor / float(actual_examples)
    return divisor / float(actual_microbatches)


def grad_sync_context(model: Any, *, should_sync: bool) -> Any:
    """Skip redundant DDP all-reduce on intermediate microbatches via ``model.no_sync()``."""
    if should_sync:
        return nullcontext()
    no_sync_fn = getattr(model, "no_sync", None)
    if callable(no_sync_fn):
        return no_sync_fn()
    return nullcontext()


def _rescale_model_gradients(model: Any, factor: float) -> None:
    if abs(factor - 1.0) <= 1e-12:
        return
    params_fn = getattr(model, "parameters", None)
    if not callable(params_fn):
        return
    for param in params_fn():
        grad = getattr(param, "grad", None)
        if grad is None:
            continue
        if _HAS_TORCH and torch is not None and isinstance(grad, torch.Tensor):
            grad.mul_(factor)
        elif isinstance(grad, np.ndarray):
            grad *= factor
        else:
            param.grad = grad * factor


def _zero_optimizer_grad(optimizer: Any) -> None:
    try:
        optimizer.zero_grad(set_to_none=True)
    except TypeError:
        optimizer.zero_grad()


def apply_grad_accum_step(
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    current_step: int,
    actual_microbatches: int,
    target_grad_accum_steps: int,
    examples_in_window: int = 0,
    loss_divisor: float | None = None,
    normalize_by_examples: bool = False,
    scaler: Any = None,
    max_grad_norm: float = 1.0,
    late_phase_state: dict | None = None,
    global_micro_step: int = 0,
    save_dir: str | None = None,
    log_wandb: bool = False,
    is_main_process: bool = True,
) -> GradAccumUpdateResult:
    """Unified optimizer update helper for BOTH full and partial accumulation windows.

    Guarantees:
    - Exact normalization of partial accumulation windows by actual microbatches or examples.
    - When AMP ``GradScaler`` skips an update (detected via scale drop ``new_scale < prev_scale``
      or explicit ``scaler.last_step_skipped``), ``current_step``, ``scheduler``, and
      phase counters are NEVER advanced.
    - Gradients are always cleared after the step attempt.
    """
    if actual_microbatches <= 0:
        return GradAccumUpdateResult(
            step_taken=False,
            amp_step_skipped=False,
            microbatches_in_window=0,
            examples_in_window=int(examples_in_window),
            grad_rescale_factor=0.0,
            prev_scaler_scale=None,
            new_scaler_scale=None,
            new_step=int(current_step),
            scheduler_stepped=False,
        )

    rescale_factor = compute_partial_window_grad_rescale(
        actual_microbatches=actual_microbatches,
        target_grad_accum_steps=target_grad_accum_steps,
        loss_divisor=loss_divisor,
        actual_examples=examples_in_window if normalize_by_examples else None,
        normalize_by_examples=normalize_by_examples,
    )

    prev_scale: float | None = None
    new_scale: float | None = None
    amp_step_skipped = False
    step_taken = False

    def _clip_grads() -> None:
        if max_grad_norm is None or max_grad_norm <= 0:
            return
        if _HAS_TORCH and nn is not None and hasattr(model, "parameters"):
            params = list(model.parameters())
            if params and all(isinstance(p, torch.Tensor) for p in params):
                nn.utils.clip_grad_norm_(params, max_norm=max_grad_norm)

    if scaler is not None:
        if hasattr(scaler, "get_scale"):
            prev_scale = float(scaler.get_scale())
        _rescale_model_gradients(model, rescale_factor)
        scaler.unscale_(optimizer)
        _clip_grads()
        scaler.step(optimizer)
        scaler.update()
        if hasattr(scaler, "get_scale"):
            new_scale = float(scaler.get_scale())
        explicit_skipped = bool(getattr(scaler, "last_step_skipped", False))
        scale_dropped = (
            prev_scale is not None
            and new_scale is not None
            and new_scale < prev_scale
        )
        amp_step_skipped = explicit_skipped or scale_dropped
        step_taken = not amp_step_skipped
    else:
        _rescale_model_gradients(model, rescale_factor)
        _clip_grads()
        optimizer.step()
        step_taken = True

    _zero_optimizer_grad(optimizer)

    new_step = int(current_step)
    scheduler_stepped = False
    if step_taken:
        new_step = int(current_step) + 1
        if late_phase_state is not None and late_phase_state.get("late_warmup_remaining", 0) > 0:
            _apply_late_warmup_step(
                late_phase_state=late_phase_state,
                optimizer=optimizer,
                current_step=new_step,
                save_dir=save_dir,
                log_wandb=log_wandb,
            )
            scheduler_stepped = True
        elif scheduler is not None:
            scheduler.step()
            scheduler_stepped = True

        _apply_step_phase_if_needed(
            late_phase_state=late_phase_state,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=new_step,
            global_micro_step=global_micro_step,
            save_dir=save_dir,
            log_wandb=log_wandb,
            is_main_process=is_main_process,
        )

    return GradAccumUpdateResult(
        step_taken=step_taken,
        amp_step_skipped=amp_step_skipped,
        microbatches_in_window=int(actual_microbatches),
        examples_in_window=int(examples_in_window),
        grad_rescale_factor=float(rescale_factor),
        prev_scaler_scale=prev_scale,
        new_scaler_scale=new_scale,
        new_step=new_step,
        scheduler_stepped=scheduler_stepped,
    )


# ---------------------------------------------------------------------------
# Package C3: Distributed Validation Validity Mask Helper
# ---------------------------------------------------------------------------


def compute_distributed_valid_mask(
    batch_size: int,
    *,
    samples_seen_before_batch: int,
    rank: int = 0,
    world_size: int = 1,
    total_dataset_size: int | None = None,
    explicit_valid_mask: Sequence[bool] | Any | None = None,
) -> list[bool]:
    """Compute exact per-row validity mask excluding ``DistributedSampler`` padded duplicates.

    PyTorch ``DistributedSampler(dataset, shuffle=False, drop_last=False)`` assigns
    global index ``g = rank + local_pos * world_size`` to rank ``rank``. Positions with
    ``g >= total_dataset_size`` are wrapped padding duplicates and MUST be masked out.
    """
    base_mask = [True] * int(batch_size)
    if explicit_valid_mask is not None:
        if _HAS_TORCH and torch is not None and isinstance(explicit_valid_mask, torch.Tensor):
            base_mask = [bool(v) for v in explicit_valid_mask.detach().cpu().tolist()]
        elif isinstance(explicit_valid_mask, np.ndarray):
            base_mask = [bool(v) for v in explicit_valid_mask.tolist()]
        else:
            base_mask = [bool(v) for v in explicit_valid_mask]
        if len(base_mask) != int(batch_size):
            raise ValueError(
                f"explicit_valid_mask length ({len(base_mask)}) != batch_size ({batch_size})."
            )

    if total_dataset_size is None or world_size <= 1:
        return base_mask

    out: list[bool] = []
    for offset in range(int(batch_size)):
        local_pos = int(samples_seen_before_batch) + offset
        global_pos = int(rank) + local_pos * int(world_size)
        is_real = global_pos < int(total_dataset_size)
        out.append(bool(base_mask[offset] and is_real))
    return out


# ---------------------------------------------------------------------------
# Package E: Reproducible Atomic Checkpointing & Mid-Epoch Restart Helpers
# ---------------------------------------------------------------------------


def capture_rng_states() -> dict[str, Any]:
    """Capture Python, NumPy, and (when installed) PyTorch CPU/CUDA RNG states."""
    np_state = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": (
            np_state[0],
            np_state[1].copy(),
            int(np_state[2]),
            int(np_state[3]),
            float(np_state[4]),
        ),
    }
    if _HAS_TORCH and torch is not None:
        state["torch_cpu"] = torch.get_rng_state().clone()
        if torch.cuda.is_available():
            try:
                state["torch_cuda"] = torch.cuda.get_rng_state().clone()
            except Exception:
                state["torch_cuda"] = None
    return state


def restore_rng_states(rng_state: Mapping[str, Any] | None) -> None:
    """Restore Python, NumPy, and (when present) PyTorch CPU/CUDA RNG states."""
    if not rng_state:
        return
    if "python" in rng_state and rng_state["python"] is not None:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state and rng_state["numpy"] is not None:
        np_st = rng_state["numpy"]
        np.random.set_state(
            (np_st[0], np.asarray(np_st[1], dtype=np.uint32), int(np_st[2]), int(np_st[3]), float(np_st[4]))
        )
    if _HAS_TORCH and torch is not None:
        cpu_st = rng_state.get("torch_cpu")
        if cpu_st is not None:
            if not isinstance(cpu_st, torch.Tensor):
                cpu_st = torch.tensor(cpu_st, dtype=torch.uint8)
            torch.set_rng_state(cpu_st.to(dtype=torch.uint8, device="cpu"))
        cuda_st = rng_state.get("torch_cuda")
        if cuda_st is not None and torch.cuda.is_available():
            try:
                if not isinstance(cuda_st, torch.Tensor):
                    cuda_st = torch.tensor(cuda_st, dtype=torch.uint8)
                torch.cuda.set_rng_state(cuda_st.to(dtype=torch.uint8, device="cpu"))
            except Exception:
                pass


def _gather_per_rank_rng_states() -> dict[str, Any]:
    local_state = capture_rng_states()
    rank, world_size = _get_rank_and_world()
    if world_size <= 1 or not _is_dist_initialized():
        return {f"rank_{rank}": local_state}
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(gathered, local_state)
    return {f"rank_{r}": gathered[r] for r in range(world_size)}


def _serialize_schedule_state(late_phase_state: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if late_phase_state is None:
        return None
    keys = (
        "enabled",
        "pending_switch",
        "grad_accum_steps",
        "late_grad_accum",
        "late_lr_mult",
        "late_warmup_steps",
        "late_warmup_total",
        "late_warmup_remaining",
        "late_warmup_step",
        "late_warmup_target_lrs",
        "gate_metric_history",
        "active_phase_index",
        "has_step_schedule",
        "batch_size",
        "world_size",
        "training_schedule",
    )
    out: dict[str, Any] = {}
    if late_phase_state.get("curriculum") is not None:
        out["curriculum"] = late_phase_state["curriculum"].state()
    for k in keys:
        if k in late_phase_state:
            val = late_phase_state[k]
            if isinstance(val, list):
                out[k] = list(val)
            else:
                out[k] = val
    return out


def _extract_sampler_state(
    train_sampler: Any,
    *,
    epoch: int = 0,
    sampler_cursor: int | None = None,
) -> dict[str, Any]:
    if train_sampler is not None and hasattr(train_sampler, "state_dict") and callable(train_sampler.state_dict):
        sd = dict(train_sampler.state_dict())
        # Workers can be many batches ahead of the last committed update.
        sd["epoch"] = int(epoch)
        if sampler_cursor is not None:
            sd["cursor"] = int(sampler_cursor)
        return sd
    return {
        "epoch": int(getattr(train_sampler, "epoch", epoch)),
        "cursor": int(sampler_cursor or 0),
    }


def _canonical_baseline_metrics_sha256(metrics: Mapping[str, Any]) -> str:
    clean = {k: v for k, v in metrics.items() if k != "baseline_provenance"}
    payload = json.dumps(clean, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve_baseline_collapse_gate(
    collapse_gate: MultiTargetCollapseGateConfig | None,
    *,
    baseline_metrics: Mapping[str, Any] | None = None,
    baseline_metrics_path: str | os.PathLike | None = None,
    save_dir: str | os.PathLike | None = None,
    current_step: int = 0,
    measure_baseline_before_train: bool = False,
    decoder_is_random_init: bool = False,
    init_kind: str | None = None,
    resume_checkpoint_state: Mapping[str, Any] | None = None,
    measure_baseline_fn: Callable[[], Mapping[str, Any]] | None = None,
    is_main_process: bool = True,
    input_profile: str | InputProfile | None = None,
) -> tuple[MultiTargetCollapseGateConfig | None, dict[str, Any]]:
    """Resolve the multi-occupation collapse & baseline non-regression gate safely across fresh/resume runs.

    Guarantees:
    1. Explicit ``baseline_metrics`` are always enforced and persisted to
       ``save_dir/baseline_val_metrics.json`` with provenance so future resumes reload them.
    2. On resume (``current_step > 0``) without an explicit baseline path, reloads
       persisted ``save_dir/baseline_val_metrics.json`` (verifying its digest against
       checkpoint ``baseline_provenance`` when recorded), or preserves ``static_floor_only``
       when the checkpoint explicitly recorded a scratch/encoder-only run without a hard
       non-regression baseline.
    3. When starting fresh from scratch or an encoder-only warm start
       (``decoder_is_random_init=True``) without an explicit baseline, NEVER runs step-0
       evaluation to set random decoder metrics as a hard non-regression baseline; preserves
       meaningful static minimum multi-occupation collapse floors instead.
    4. When starting fresh from a full pre-trained checkpoint (``decoder_is_random_init=False``)
       with ``measure_baseline_before_train=True`` and ``measure_baseline_fn`` provided,
       measures step-0 natural validation, persists ``baseline_val_metrics.json``, and
       enforces non-regression against it.
    """
    is_pst2_v2 = (
        input_profile is not None and get_input_profile(input_profile).name == PST2_V2_PROFILE
    )
    resolved_gate = (
        collapse_gate
        if collapse_gate is not None
        else (MultiTargetCollapseGateConfig(require_measured_baseline=False) if is_pst2_v2 else None)
    )
    persisted_file = (
        Path(save_dir) / "baseline_val_metrics.json" if save_dir is not None else None
    )
    step_int = int(current_step)
    eff_init_kind = (
        str(init_kind)
        if init_kind
        else ("resume" if step_int > 0 else ("scratch" if decoder_is_random_init else "full_checkpoint"))
    )

    # Case 1: Explicit measured baseline supplied (fresh OR resumed).
    if baseline_metrics is not None:
        clean_metrics = {k: v for k, v in baseline_metrics.items() if k != "baseline_provenance"}
        metrics_sha = _canonical_baseline_metrics_sha256(clean_metrics)
        provenance: dict[str, Any] = {
            "mode": "explicit_json",
            "source_path": str(baseline_metrics_path) if baseline_metrics_path is not None else None,
            "persisted_path": str(persisted_file) if persisted_file is not None else None,
            "metrics_sha256": metrics_sha,
            "init_kind": eff_init_kind,
            "decoder_is_random_init": bool(decoder_is_random_init),
            "step": clean_metrics.get("step"),
            "enforces_non_regression": True,
            "require_measured_baseline": True,
        }
        if persisted_file is not None and is_main_process:
            atomic_write_json(
                {**clean_metrics, "baseline_provenance": provenance},
                persisted_file,
            )
        resolved_gate = (
            resolved_gate.with_baseline(clean_metrics, require_measured_baseline=True)
            if resolved_gate is not None
            else MultiTargetCollapseGateConfig(
                baseline_metrics=clean_metrics,
                require_measured_baseline=True,
            )
        )
        return resolved_gate, provenance

    # Case 2: Resume (current_step > 0) without an explicit baseline path.
    if step_int > 0:
        ckpt_prov = (
            resume_checkpoint_state.get("baseline_provenance")
            if isinstance(resume_checkpoint_state, Mapping)
            and isinstance(resume_checkpoint_state.get("baseline_provenance"), Mapping)
            else None
        )
        if persisted_file is not None and persisted_file.is_file():
            loaded = load_baseline_metrics_json(persisted_file)
            file_prov = (
                loaded.get("baseline_provenance")
                if isinstance(loaded.get("baseline_provenance"), Mapping)
                else {}
            )
            is_non_gating_random = (
                file_prov.get("enforces_non_regression") is False
                or (
                    bool(file_prov.get("decoder_is_random_init", False))
                    and file_prov.get("mode") in {"static_floor_only", "diagnostic_random_step0"}
                )
            )
            if is_non_gating_random:
                if resolved_gate is not None:
                    resolved_gate = resolved_gate.without_baseline(require_measured_baseline=False)
                provenance = {
                    "mode": "static_floor_only",
                    "source_path": None,
                    "persisted_path": str(persisted_file),
                    "metrics_sha256": None,
                    "init_kind": "resume",
                    "decoder_is_random_init": bool(file_prov.get("decoder_is_random_init", True)),
                    "step": None,
                    "enforces_non_regression": False,
                    "require_measured_baseline": False,
                    "ignored_random_baseline_file": True,
                }
                return resolved_gate, provenance

            actual_sha = _canonical_baseline_metrics_sha256(loaded)
            expected_sha = ckpt_prov.get("metrics_sha256") if ckpt_prov is not None else None
            if expected_sha and actual_sha != str(expected_sha).strip().lower():
                raise ValueError(
                    f"Persisted baseline metrics at {persisted_file} do not match checkpoint "
                    f"baseline_provenance metrics_sha256 (expected {str(expected_sha).strip().lower()}, "
                    f"got {actual_sha}). Pass --baseline-metrics-json explicitly or restore the matching file."
                )
            clean_loaded = {k: v for k, v in loaded.items() if k != "baseline_provenance"}
            resolved_gate = (
                resolved_gate.with_baseline(clean_loaded, require_measured_baseline=True)
                if resolved_gate is not None
                else MultiTargetCollapseGateConfig(
                    baseline_metrics=clean_loaded,
                    require_measured_baseline=True,
                )
            )
            provenance = {
                "mode": "reloaded_persisted",
                "original_mode": file_prov.get("mode") or (ckpt_prov.get("mode") if ckpt_prov else None),
                "source_path": str(persisted_file),
                "persisted_path": str(persisted_file),
                "metrics_sha256": actual_sha,
                "init_kind": "resume",
                "decoder_is_random_init": False,
                "step": clean_loaded.get("step"),
                "enforces_non_regression": True,
                "require_measured_baseline": True,
            }
            return resolved_gate, provenance

        # No baseline_val_metrics.json exists on disk on resume.
        if ckpt_prov is not None and (
            ckpt_prov.get("mode") == "static_floor_only"
            or ckpt_prov.get("enforces_non_regression") is False
        ):
            if resolved_gate is not None:
                resolved_gate = resolved_gate.without_baseline(require_measured_baseline=False)
            provenance = {
                "mode": "static_floor_only",
                "source_path": None,
                "persisted_path": None,
                "metrics_sha256": None,
                "init_kind": "resume",
                "decoder_is_random_init": bool(ckpt_prov.get("decoder_is_random_init", False)),
                "step": None,
                "enforces_non_regression": False,
                "require_measured_baseline": False,
            }
            return resolved_gate, provenance

        if ckpt_prov is not None and (
            ckpt_prov.get("enforces_non_regression") is True
            or ckpt_prov.get("require_measured_baseline") is True
        ):
            if resolved_gate is not None:
                resolved_gate = resolved_gate.without_baseline(require_measured_baseline=True)
            else:
                resolved_gate = MultiTargetCollapseGateConfig(require_measured_baseline=True)
            provenance = {
                "mode": "missing_persisted_baseline",
                "source_path": ckpt_prov.get("source_path"),
                "persisted_path": str(persisted_file) if persisted_file is not None else None,
                "metrics_sha256": ckpt_prov.get("metrics_sha256"),
                "init_kind": "resume",
                "decoder_is_random_init": False,
                "step": ckpt_prov.get("step"),
                "enforces_non_regression": True,
                "require_measured_baseline": True,
                "missing_persisted_baseline": True,
            }
            return resolved_gate, provenance

        req_base = bool(resolved_gate.require_measured_baseline) if resolved_gate is not None else False
        provenance = {
            "mode": "missing_persisted_baseline" if req_base else "static_floor_only",
            "source_path": None,
            "persisted_path": str(persisted_file) if persisted_file is not None else None,
            "metrics_sha256": None,
            "init_kind": "resume",
            "decoder_is_random_init": False,
            "step": None,
            "enforces_non_regression": req_base,
            "require_measured_baseline": req_base,
            "missing_persisted_baseline": req_base,
        }
        return resolved_gate, provenance

    # Case 3: Fresh run (current_step == 0) without explicit baseline.
    # NEVER set random step-0 decoder metrics as a hard non-regression baseline!
    if decoder_is_random_init:
        req_base = bool(resolved_gate.require_measured_baseline) if resolved_gate is not None else False
        if resolved_gate is not None and resolved_gate.baseline_metrics is not None:
            resolved_gate = resolved_gate.without_baseline(require_measured_baseline=req_base)
        provenance = {
            "mode": "static_floor_only",
            "source_path": None,
            "persisted_path": None,
            "metrics_sha256": None,
            "init_kind": eff_init_kind,
            "decoder_is_random_init": True,
            "step": None,
            "enforces_non_regression": False,
            "require_measured_baseline": req_base,
            "skipped_random_step0_baseline": bool(measure_baseline_before_train),
        }
        return resolved_gate, provenance

    # Case 4: Fresh full-checkpoint warm start -> step-0 eval measures a genuine trained baseline.
    if measure_baseline_before_train and measure_baseline_fn is not None:
        measured_raw = dict(measure_baseline_fn())
        clean_measured = {k: v for k, v in measured_raw.items() if k != "baseline_provenance"}
        clean_measured.setdefault("step", 0)
        metrics_sha = _canonical_baseline_metrics_sha256(clean_measured)
        provenance = {
            "mode": "measured_full_checkpoint",
            "source_path": str(persisted_file) if persisted_file is not None else None,
            "persisted_path": str(persisted_file) if persisted_file is not None else None,
            "metrics_sha256": metrics_sha,
            "init_kind": eff_init_kind,
            "decoder_is_random_init": False,
            "step": int(clean_measured.get("step", 0)),
            "enforces_non_regression": True,
            "require_measured_baseline": True,
        }
        if persisted_file is not None and is_main_process:
            atomic_write_json(
                {**clean_measured, "baseline_provenance": provenance},
                persisted_file,
            )
        resolved_gate = (
            resolved_gate.with_baseline(clean_measured, require_measured_baseline=True)
            if resolved_gate is not None
            else MultiTargetCollapseGateConfig(
                baseline_metrics=clean_measured,
                require_measured_baseline=True,
            )
        )
        return resolved_gate, provenance

    req_base = bool(resolved_gate.require_measured_baseline) if resolved_gate is not None else False
    provenance = {
        "mode": "static_floor_only",
        "source_path": None,
        "persisted_path": None,
        "metrics_sha256": None,
        "init_kind": eff_init_kind,
        "decoder_is_random_init": False,
        "step": None,
        "enforces_non_regression": False,
        "require_measured_baseline": req_base,
    }
    return resolved_gate, provenance


def build_training_checkpoint_state(
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    current_step: int,
    dataset_map_code_label: Mapping[str, int] | None = None,
    global_micro_step: int | None = None,
    epoch: int = 0,
    scaler: Any = None,
    train_sampler: Any = None,
    sampler_cursor: int | None = None,
    rng_states: Mapping[str, Any] | None = None,
    split_fingerprint: str | None = None,
    late_phase_state: Mapping[str, Any] | None = None,
    artifact_manifest: Any = None,
    best_val_metric: float | None = None,
    best_val_step: int | None = None,
    baseline_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble full resumable training checkpoint payload (Package E)."""
    model_to_save = getattr(model, "module", model)
    manifest_payload = (
        artifact_manifest.to_dict()
        if (artifact_manifest is not None and hasattr(artifact_manifest, "to_dict"))
        else artifact_manifest
    )
    return {
        "model": model_to_save.state_dict() if model_to_save is not None else None,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": int(current_step),
        "global_step": int(current_step),
        "global_micro_step": int(global_micro_step) if global_micro_step is not None else None,
        "epoch": int(epoch),
        "sampler_state": _extract_sampler_state(
            train_sampler,
            epoch=epoch,
            sampler_cursor=sampler_cursor,
        ),
        "rng_states": dict(rng_states) if rng_states is not None else _gather_per_rank_rng_states(),
        "split_fingerprint": split_fingerprint,
        "active_schedule_state": _serialize_schedule_state(late_phase_state),
        "artifact_manifest": manifest_payload,
        "key": dict(dataset_map_code_label) if dataset_map_code_label is not None else None,
        "best_val_metric": best_val_metric,
        "best_val_step": best_val_step,
        "baseline_provenance": dict(baseline_provenance) if baseline_provenance is not None else None,
    }


def restore_training_checkpoint_state(
    checkpoint: Mapping[str, Any],
    *,
    model: Any = None,
    optimizer: Any = None,
    scheduler: Any = None,
    scaler: Any = None,
    train_sampler: Any = None,
    late_phase_state: dict[str, Any] | None = None,
    expected_split_fingerprint: str | None = None,
    rank: int = 0,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Restore full mid-epoch resumable state from a checkpoint dict.

    Validates ``split_fingerprint`` when both expected and checkpoint fingerprints
    are present, restores model/optimizer/scheduler/scaler/sampler/schedule/RNG state,
    and returns restored counters + mid-epoch metadata.
    """
    ckpt_fp = checkpoint.get("split_fingerprint")
    if (
        expected_split_fingerprint is not None
        and ckpt_fp is not None
        and str(ckpt_fp) != str(expected_split_fingerprint)
    ):
        raise ValueError(
            f"Checkpoint split_fingerprint {ckpt_fp!r} does not match expected "
            f"{expected_split_fingerprint!r}. Refusing to resume across mismatched splits."
        )

    if model is not None and checkpoint.get("model") is not None:
        target_model = getattr(model, "module", model)
        raw_sd = checkpoint["model"]
        clean_sd = {
            (k[len("module."):] if isinstance(k, str) and k.startswith("module.") else k): v
            for k, v in raw_sd.items()
        }
        target_model.load_state_dict(clean_sd)

    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])

    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])

    if scaler is not None:
        scaler_sd = checkpoint.get("scaler", checkpoint.get("grad_scaler"))
        if scaler_sd is not None:
            scaler.load_state_dict(scaler_sd)

    sampler_state = checkpoint.get("sampler_state")
    sampler_cursor = 0
    if isinstance(sampler_state, Mapping):
        sampler_cursor = int(sampler_state.get("cursor", 0))
        if train_sampler is not None:
            if hasattr(train_sampler, "load_state_dict") and callable(train_sampler.load_state_dict):
                train_sampler.load_state_dict(sampler_state)
            elif hasattr(train_sampler, "set_epoch") and "epoch" in sampler_state:
                train_sampler.set_epoch(int(sampler_state["epoch"]))

    sched_state = checkpoint.get("active_schedule_state")
    if late_phase_state is not None and isinstance(sched_state, Mapping):
        for k in (
            "enabled",
            "pending_switch",
            "grad_accum_steps",
            "late_warmup_total",
            "late_warmup_remaining",
            "late_warmup_step",
            "late_warmup_target_lrs",
            "gate_metric_history",
            "active_phase_index",
        ):
            if k in sched_state:
                val = sched_state[k]
                late_phase_state[k] = list(val) if isinstance(val, list) else val

    if restore_rng:
        rng_states = checkpoint.get("rng_states")
        if isinstance(rng_states, Mapping):
            rank_key = f"rank_{int(rank)}"
            selected_rng = rng_states.get(rank_key)
            if selected_rng is None:
                selected_rng = rng_states.get("rank_0", rng_states if "python" in rng_states else None)
            restore_rng_states(selected_rng)

    step = int(checkpoint.get("step", checkpoint.get("global_step", 0)))
    micro_step = checkpoint.get("global_micro_step")
    epoch = int(checkpoint.get("epoch", 0))
    if isinstance(sampler_state, Mapping) and "epoch" in sampler_state:
        epoch = int(sampler_state["epoch"])

    bp = checkpoint.get("baseline_provenance")
    return {
        "step": step,
        "global_micro_step": int(micro_step) if micro_step is not None else None,
        "epoch": epoch,
        "sampler_state": dict(sampler_state) if isinstance(sampler_state, Mapping) else None,
        "sampler_cursor": sampler_cursor,
        "resumed_mid_epoch": sampler_cursor > 0,
        "split_fingerprint": ckpt_fp,
        "best_val_metric": checkpoint.get("best_val_metric"),
        "best_val_step": checkpoint.get("best_val_step"),
        "baseline_provenance": dict(bp) if isinstance(bp, Mapping) else None,
    }


def _save_model_checkpoint(
        model: Seq2SeqMixerOccCANINE,
        optimizer: Any,
        scheduler: Any,
        current_step: int,
        save_dir: str,
        dataset_map_code_label: dict,
        global_micro_step: int | None = None,
        *,
        epoch: int = 0,
        scaler: Any = None,
        train_sampler: Any = None,
        sampler_cursor: int | None = None,
        rng_states: Mapping[str, Any] | None = None,
        split_fingerprint: str | None = None,
        late_phase_state: Mapping[str, Any] | None = None,
        artifact_manifest: Any = None,
        best_val_metric: float | None = None,
        best_val_step: int | None = None,
        baseline_provenance: Mapping[str, Any] | None = None,
        write_step_file: bool = True,
        filename: str = "last.bin",
        ) -> None:
    """Atomically save full resumable training checkpoint via ``atomic_torch_save``."""
    states = build_training_checkpoint_state(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        current_step=current_step,
        dataset_map_code_label=dataset_map_code_label,
        global_micro_step=global_micro_step,
        epoch=epoch,
        scaler=scaler,
        train_sampler=train_sampler,
        sampler_cursor=sampler_cursor,
        rng_states=rng_states,
        split_fingerprint=split_fingerprint,
        late_phase_state=late_phase_state,
        artifact_manifest=artifact_manifest,
        best_val_metric=best_val_metric,
        best_val_step=best_val_step,
        baseline_provenance=baseline_provenance,
    )
    latest = os.path.join(save_dir, filename)
    numbered = os.path.join(save_dir, f'{current_step}.bin')
    share = write_step_file and os.environ.get("PST2_LINK_MILESTONES") == "1"
    if write_step_file and not share:
        atomic_torch_save(states, numbered)
    atomic_torch_save(states, latest)
    if share:
        # Subsequent saves replace the inode atomically, preserving this snapshot.
        import tempfile
        with tempfile.TemporaryDirectory(dir=save_dir) as tmp:
            link = os.path.join(tmp, "snapshot")
            os.link(latest, link)
            os.replace(link, numbered)
    if artifact_manifest is not None:
        manifest_dict = (
            artifact_manifest.to_dict()
            if hasattr(artifact_manifest, "to_dict")
            else dict(artifact_manifest)
        )
        atomic_write_json(manifest_dict, os.path.join(save_dir, "artifact_manifest.json"))


def _save_best_val_checkpoint(
        model: Any,
        optimizer: Any,
        scheduler: Any,
        current_step: int,
        save_dir: str,
        dataset_map_code_label: dict,
        global_micro_step: int | None = None,
        *,
        epoch: int = 0,
        scaler: Any = None,
        train_sampler: Any = None,
        sampler_cursor: int | None = None,
        rng_states: Mapping[str, Any] | None = None,
        split_fingerprint: str | None = None,
        late_phase_state: Mapping[str, Any] | None = None,
        artifact_manifest: Any = None,
        best_val_metric: float | None = None,
        best_val_step: int | None = None,
        baseline_provenance: Mapping[str, Any] | None = None,
        ) -> None:
    """Atomically save ``best_val.bin`` separately from ``last.bin`` + lightweight inference artifact."""
    _save_model_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        current_step=current_step,
        save_dir=save_dir,
        dataset_map_code_label=dataset_map_code_label,
        global_micro_step=global_micro_step,
        epoch=epoch,
        scaler=scaler,
        train_sampler=train_sampler,
        sampler_cursor=sampler_cursor,
        rng_states=rng_states,
        split_fingerprint=split_fingerprint,
        late_phase_state=late_phase_state,
        artifact_manifest=artifact_manifest,
        best_val_metric=best_val_metric,
        best_val_step=best_val_step,
        baseline_provenance=baseline_provenance,
        write_step_file=False,
        filename="best_val.bin",
    )
    inf_path = os.path.join(save_dir, "inference_weights.bin")
    if artifact_manifest is not None and hasattr(artifact_manifest, "save"):
        save_inference_artifact(
            model,
            inf_path,
            manifest=artifact_manifest,
            save_manifest_sidecar=True,
        )
        artifact_manifest.save(os.path.join(save_dir, "artifact_manifest.json"))
    else:
        payload = extract_inference_state_dict(
            model,
            manifest=artifact_manifest if hasattr(artifact_manifest, "to_dict") else None,
            include_manifest=artifact_manifest is not None,
            strip_ddp_prefix=True,
        )
        if dataset_map_code_label is not None:
            payload["key"] = dict(dataset_map_code_label)
        atomic_torch_save(payload, inf_path)


def collate_sampled_items(
        sampled_items: list[dict[str, torch.Tensor | str | int | float]],
        *,
        rank: int | None = None,
        ) -> dict[str, torch.Tensor | list]:
    stacked_batch: dict[str, torch.Tensor | list] = {}
    for key in sampled_items[0].keys():
        values = [item[key] for item in sampled_items]
        types_seen = {type(v) for v in values}
        if all(torch.is_tensor(v) for v in values):
            shapes = [v.shape for v in values]
            if len({s for s in shapes}) == 1:
                stacked_batch[key] = torch.stack(values)
            else:
                if all(len(s) == 1 for s in shapes):
                    max_len = max(s[0] for s in shapes)
                    padded = [
                        torch.nn.functional.pad(v, (0, max_len - v.shape[0]))
                        for v in values
                    ]
                    stacked_batch[key] = torch.stack(padded)
                else:
                    raise ValueError(f"Failed to stack key='{key}' with shapes {shapes}")
            continue
        if all(isinstance(v, np.ndarray) for v in values):
            stacked_batch[key] = torch.stack([torch.from_numpy(v) for v in values])
            continue
        if all(isinstance(v, (int, float, bool)) for v in values):
            stacked_batch[key] = torch.tensor(values)
            continue
        if any(isinstance(v, str) for v in values) or len(types_seen) > 1:
            if rank == 0:
                logged = getattr(collate_sampled_items, "_logged_keys", set())
                if key not in logged:
                    logged.add(key)
                    collate_sampled_items._logged_keys = logged
                    example = values[0]
                    print(
                        "Doubles-quota sampling: non-stackable key "
                        f"key={key!r} types={sorted(t.__name__ for t in types_seen)} example={example!r}"
                    )
            stacked_batch[key] = values
            continue
        stacked_batch[key] = values
    return stacked_batch


def _log_loss_debug(
        *,
        debug_info: dict | None,
        gold_num_codes: torch.Tensor,
        step: int,
        prefix: str = "LOSS_DEBUG",
        extra_metrics: dict | None = None,
        ) -> None:
    if debug_info is None:
        return

    def _masked_mean(values: torch.Tensor | None, mask: torch.Tensor) -> float:
        if values is None:
            return float("nan")
        if not mask.any():
            return float("nan")
        masked = values[mask]
        if masked.numel() == 0:
            return 0.0
        return float(masked.mean().item())

    def _masked_pctl(values: torch.Tensor | None, mask: torch.Tensor, q: float) -> float:
        if values is None:
            return float("nan")
        if mask.dtype is not torch.bool:
            mask = mask.bool()
        if not mask.any():
            return float("nan")
        masked = values[mask]
        if masked.numel() == 0:
            return float("nan")
        masked = masked.float()
        masked = masked[torch.isfinite(masked)]
        if masked.numel() == 0:
            return float("nan")
        return float(torch.quantile(masked, q).item())

    gold_num_codes = gold_num_codes.detach().cpu()
    singles = gold_num_codes == 1
    doubles = gold_num_codes >= 2

    order_per_sample = debug_info.get("order_invariant_per_sample")
    push_per_sample = debug_info.get("push_to_pad_per_sample")
    gate_per_sample = debug_info.get("gate_loss_per_sample")
    coverage_per_sample = debug_info.get("coverage_loss_per_sample")
    double_coverage_per_sample = debug_info.get("double_coverage_loss_per_sample")
    if order_per_sample is not None:
        order_per_sample = order_per_sample.detach().cpu()
    if push_per_sample is not None:
        push_per_sample = push_per_sample.detach().cpu()
    if gate_per_sample is not None:
        gate_per_sample = gate_per_sample.detach().cpu()
    if coverage_per_sample is not None:
        coverage_per_sample = coverage_per_sample.detach().cpu()
    if double_coverage_per_sample is not None:
        double_coverage_per_sample = double_coverage_per_sample.detach().cpu()

    if gate_per_sample is not None and gate_per_sample.shape[0] != gold_num_codes.shape[0]:
        tqdm.write(
            f"{prefix} step={step} gate_loss_per_sample_shape_mismatch "
            f"gate_shape={tuple(gate_per_sample.shape)} gold_shape={tuple(gold_num_codes.shape)}"
        )

    msg = (
        f"{prefix} step={step} "
        f"order_mean_s={_masked_mean(order_per_sample, singles):.4f} "
        f"order_mean_d={_masked_mean(order_per_sample, doubles):.4f} "
        f"push_mean_s={_masked_mean(push_per_sample, singles):.4f} "
        f"push_mean_d={_masked_mean(push_per_sample, doubles):.4f} "
        f"gate_mean_s={_masked_mean(gate_per_sample, singles):.4f} "
        f"gate_mean_d={_masked_mean(gate_per_sample, doubles):.4f} "
        f"coverage_mean_s={_masked_mean(coverage_per_sample, singles):.4f} "
        f"coverage_mean_d={_masked_mean(coverage_per_sample, doubles):.4f} "
        f"double_cov_mean_d={_masked_mean(double_coverage_per_sample, doubles):.4f}"
    )
    msg += (
        f" order_p90_s={_masked_pctl(order_per_sample, singles, 0.9):.4f} "
        f"order_p90_d={_masked_pctl(order_per_sample, doubles, 0.9):.4f} "
        f"gate_p90_d={_masked_pctl(gate_per_sample, doubles, 0.9):.4f} "
        f"coverage_p90_d={_masked_pctl(coverage_per_sample, doubles, 0.9):.4f} "
        f"double_cov_p90_d={_masked_pctl(double_coverage_per_sample, doubles, 0.9):.4f}"
    )

    best_idx = debug_info.get("matching_best_idx")
    best_loss = debug_info.get("matching_best_loss")
    valid_blocks = debug_info.get("matching_valid_blocks")
    if best_idx is not None and valid_blocks is not None:
        best_idx = best_idx.detach().cpu()
        valid_blocks = valid_blocks.detach().cpu()
        if best_loss is not None:
            best_loss = best_loss.detach().cpu()

        block2_valid = doubles & valid_blocks[:, 1]
        if block2_valid.any():
            block2_assign = best_idx[block2_valid, 1]
            block2_to_block1 = float((block2_assign == 0).float().mean().item())
            block2_to_block2 = float((block2_assign == 1).float().mean().item())
            block2_best_loss = float(best_loss[block2_valid, 1].mean().item()) if best_loss is not None else float("nan")
            msg += (
                f" block2_assign_to1={block2_to_block1:.3f}"
                f" block2_assign_to2={block2_to_block2:.3f}"
                f" block2_best_loss={block2_best_loss:.4f}"
            )

    if extra_metrics:
        extra_str = " ".join(f"{key}={value}" for key, value in extra_metrics.items())
        msg += f" {extra_str}"

    tqdm.write(msg)


def _run_loss_controlled_experiment(
        *,
        loss_fn_seq2seq: nn.Module,
        out_seq2seq: torch.Tensor,
        targets_seq2seq: torch.Tensor,
        gold_num_codes: torch.Tensor,
        output_path: str,
        ) -> None:
    global _LOSS_DIAGNOSTICS_RAN
    if _LOSS_DIAGNOSTICS_RAN:
        return
    _LOSS_DIAGNOSTICS_RAN = True

    device = out_seq2seq.device
    batch_size = out_seq2seq.size(0)
    vocab_size = out_seq2seq.size(-1)
    seq_len = out_seq2seq.size(1)
    block_size = loss_fn_seq2seq.block_size
    block2_start = block_size
    block2_end = block2_start + block_size

    def _one_hot_logits(tokens: torch.Tensor, high: float = 30.0, low: float = -30.0) -> torch.Tensor:
        logits = torch.full((tokens.size(0), tokens.size(1), vocab_size), low, device=device)
        logits.scatter_(2, tokens.unsqueeze(-1), high)
        pad_logits = torch.full((tokens.size(0), 1, vocab_size), low, device=device)
        pad_logits[:, 0, PAD_IDX] = high
        return torch.cat([logits, pad_logits], dim=1)

    tokens = targets_seq2seq[:, 1:-1]
    tokens_only_block1 = tokens.clone()
    tokens_only_block1[:, block2_start:block2_end] = PAD_IDX

    fixed_logits = out_seq2seq.detach()
    logits_full = _one_hot_logits(tokens)
    logits_block1_only = _one_hot_logits(tokens_only_block1)

    prev_debug = getattr(loss_fn_seq2seq, "debug", False)
    loss_fn_seq2seq.debug = True

    loss_fixed_with_gold = loss_fn_seq2seq(fixed_logits, targets_seq2seq, gold_num_codes=gold_num_codes)
    debug_fixed_with_gold = loss_fn_seq2seq.last_debug
    loss_fixed_without_gold = loss_fn_seq2seq(fixed_logits, targets_seq2seq, gold_num_codes=None)
    debug_fixed_without_gold = loss_fn_seq2seq.last_debug

    loss_full_with_gold = loss_fn_seq2seq(logits_full, targets_seq2seq, gold_num_codes=gold_num_codes)
    debug_full_with_gold = loss_fn_seq2seq.last_debug
    loss_full_without_gold = loss_fn_seq2seq(logits_full, targets_seq2seq, gold_num_codes=None)
    debug_full_without_gold = loss_fn_seq2seq.last_debug

    loss_block1_with_gold = loss_fn_seq2seq(logits_block1_only, targets_seq2seq, gold_num_codes=gold_num_codes)
    debug_block1_with_gold = loss_fn_seq2seq.last_debug
    loss_block1_without_gold = loss_fn_seq2seq(logits_block1_only, targets_seq2seq, gold_num_codes=None)
    debug_block1_without_gold = loss_fn_seq2seq.last_debug

    loss_fn_seq2seq.debug = prev_debug

    def _fmt_loss(value: torch.Tensor) -> str:
        return f"{value.item():.6f}"

    def _debug_summary(debug: dict | None) -> dict:
        if debug is None:
            return {}
        return {
            "order_invariant": float(debug["order_invariant_loss"].item()),
            "push_to_pad": float(debug["push_to_pad_loss"].item()),
            "gate": float(debug["gate_loss"].item()) if debug.get("gate_loss") is not None else 0.0,
            "coverage": float(debug["coverage_loss"].item()) if debug.get("coverage_loss") is not None else 0.0,
            "double_coverage": float(debug["double_coverage_loss"].item()) if debug.get("double_coverage_loss") is not None else 0.0,
        }

    report = [
        "# Loss Controlled Experiment",
        "",
        f"- Batch size: {batch_size}",
        f"- Seq len (no BOS/EOS): {seq_len}",
        f"- Gold num codes distribution: {gold_num_codes.detach().cpu().tolist()}",
        "",
        "## Fixed model outputs (detached logits)",
        "",
        "| Setting | Total loss | Order-invariant | Push-to-pad | Gate | Coverage | Double-coverage |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for label, loss_value, debug in [
        ("gold_num_codes", loss_fixed_with_gold, debug_fixed_with_gold),
        ("no_gold_num_codes", loss_fixed_without_gold, debug_fixed_without_gold),
    ]:
        summary = _debug_summary(debug)
        report.append(
            f"| {label} | {_fmt_loss(loss_value)} | {summary.get('order_invariant', float('nan')):.6f} | "
            f"{summary.get('push_to_pad', float('nan')):.6f} | {summary.get('gate', float('nan')):.6f} | "
            f"{summary.get('coverage', float('nan')):.6f} | {summary.get('double_coverage', float('nan')):.6f} |"
        )

    report.extend(
        [
            "",
            "## Crafted predictions",
            "",
            "| Prediction | gold_num_codes | Total loss | Order-invariant | Push-to-pad | Gate | Coverage | Double-coverage |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    crafted_rows = [
        ("both_blocks_correct", "gold_num_codes", loss_full_with_gold, debug_full_with_gold),
        ("both_blocks_correct", "no_gold_num_codes", loss_full_without_gold, debug_full_without_gold),
        ("block1_only_pad_block2", "gold_num_codes", loss_block1_with_gold, debug_block1_with_gold),
        ("block1_only_pad_block2", "no_gold_num_codes", loss_block1_without_gold, debug_block1_without_gold),
    ]
    for label, setting, loss_value, debug in crafted_rows:
        summary = _debug_summary(debug)
        report.append(
            f"| {label} | {setting} | {_fmt_loss(loss_value)} | {summary.get('order_invariant', float('nan')):.6f} | "
            f"{summary.get('push_to_pad', float('nan')):.6f} | {summary.get('gate', float('nan')):.6f} | "
            f"{summary.get('coverage', float('nan')):.6f} | {summary.get('double_coverage', float('nan')):.6f} |"
        )

    report_text = "\n".join(report) + "\n"
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(report_text)


def _run_loss_nan_audit(
        *,
        debug_info: dict | None,
        gold_num_codes: torch.Tensor,
        step: int,
        prefix: str = "LOSS_NAN_AUDIT",
        ) -> None:
    if debug_info is None:
        return
    gold_num_codes = gold_num_codes.detach().cpu()
    singles = gold_num_codes == 1
    doubles = gold_num_codes >= 2

    def _count(mask: torch.Tensor) -> int:
        return int(mask.sum().item())

    def _finite_stats(values: torch.Tensor | None) -> tuple[int, int]:
        if values is None:
            return 0, 0
        values = values.detach()
        return int(values.numel()), int(torch.isfinite(values).sum().item())

    gate_per_sample = debug_info.get("gate_loss_per_sample")
    coverage_per_sample = debug_info.get("coverage_loss_per_sample")

    gate_numel, gate_finite = _finite_stats(gate_per_sample)
    cov_numel, cov_finite = _finite_stats(coverage_per_sample)
    gate_pos_count = _count(doubles)
    gate_neg_count = _count(singles)
    gate_nonfinite_s = 0
    gate_nonfinite_d = 0
    cov_nonfinite_s = 0
    cov_nonfinite_d = 0
    if gate_per_sample is not None:
        gate_vals = gate_per_sample.detach().cpu()
        gate_nonfinite_s = int((~torch.isfinite(gate_vals[singles])).sum().item()) if singles.any() else 0
        gate_nonfinite_d = int((~torch.isfinite(gate_vals[doubles])).sum().item()) if doubles.any() else 0
    if coverage_per_sample is not None:
        cov_vals = coverage_per_sample.detach().cpu()
        cov_nonfinite_s = int((~torch.isfinite(cov_vals[singles])).sum().item()) if singles.any() else 0
        cov_nonfinite_d = int((~torch.isfinite(cov_vals[doubles])).sum().item()) if doubles.any() else 0

    msg = (
        f"{prefix} step={step} "
        f"gold_counts_s={_count(singles)} gold_counts_d={_count(doubles)} "
        f"gate_pos_count={gate_pos_count} gate_neg_count={gate_neg_count} "
        f"gate_numel={gate_numel} gate_finite={gate_finite} "
        f"gate_nonfinite_s={gate_nonfinite_s} gate_nonfinite_d={gate_nonfinite_d} "
        f"coverage_numel={cov_numel} coverage_finite={cov_finite} "
        f"coverage_nonfinite_s={cov_nonfinite_s} coverage_nonfinite_d={cov_nonfinite_d}"
    )
    tqdm.write(msg)


def _is_gate_stable(late_phase_state: dict) -> bool:
    history = late_phase_state["gate_metric_history"]
    window = late_phase_state["gate_stabilize_window"]
    if window <= 0 or len(history) < window:
        return False
    recent = history[-window:]
    return (
        max(recent) - min(recent) <= late_phase_state["gate_stabilize_delta"]
        and min(recent) >= late_phase_state["gate_stabilize_min"]
    )


def _apply_late_phase_switch(
        late_phase_state: dict,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        current_step: int,
        save_dir: str | None,
        log_wandb: bool,
        ) -> None:
    if late_phase_state["late_switch_once"] and late_phase_state["enabled"]:
        late_phase_state["pending_switch"] = False
        return

    target_lrs = [group["lr"] * late_phase_state["late_lr_mult"] for group in optimizer.param_groups]
    for group, target_lr in zip(optimizer.param_groups, target_lrs):
        group["lr"] = target_lr
    scheduler.base_lrs = list(target_lrs)
    if hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = list(target_lrs)

    late_phase_state["enabled"] = True
    late_phase_state["pending_switch"] = False
    late_phase_state["grad_accum_steps"] = late_phase_state["late_grad_accum"]
    late_phase_state["late_warmup_total"] = late_phase_state["late_warmup_steps"]
    late_phase_state["late_warmup_remaining"] = late_phase_state["late_warmup_steps"]
    late_phase_state["late_warmup_step"] = 0
    late_phase_state["late_warmup_target_lrs"] = target_lrs

    if save_dir is None:
        return

    effective_batch = (
        late_phase_state["batch_size"]
        * late_phase_state["world_size"]
        * late_phase_state["grad_accum_steps"]
    )
    update_summary(
        current_step,
        metrics={
            "late_phase_enabled": int(late_phase_state["enabled"]),
            "grad_accum_steps": late_phase_state["grad_accum_steps"],
            "effective_batch": effective_batch,
            "late_switch_lr": target_lrs[0],
        },
        filename=os.path.join(save_dir, 'logs.csv'),
        log_wandb=log_wandb,
    )


def _apply_late_warmup_step(
        late_phase_state: dict,
        optimizer: torch.optim.Optimizer,
        current_step: int,
        save_dir: str | None,
        log_wandb: bool,
        ) -> None:
    if late_phase_state["late_warmup_remaining"] <= 0:
        return

    late_phase_state["late_warmup_step"] += 1
    warmup_total = max(late_phase_state["late_warmup_total"], 1)
    warmup_factor = late_phase_state["late_warmup_step"] / warmup_total
    target_lrs = late_phase_state["late_warmup_target_lrs"]
    for group, target_lr in zip(optimizer.param_groups, target_lrs):
        group["lr"] = target_lr * warmup_factor

    late_phase_state["late_warmup_remaining"] -= 1
    if late_phase_state["late_warmup_remaining"] != 0 or save_dir is None:
        return

    for group, target_lr in zip(optimizer.param_groups, target_lrs):
        group["lr"] = target_lr

    effective_batch = (
        late_phase_state["batch_size"]
        * late_phase_state["world_size"]
        * late_phase_state["grad_accum_steps"]
    )
    update_summary(
        current_step,
        metrics={
            "late_phase_enabled": int(late_phase_state["enabled"]),
            "grad_accum_steps": late_phase_state["grad_accum_steps"],
            "effective_batch": effective_batch,
            "late_warmup_end_lr": target_lrs[0],
        },
        filename=os.path.join(save_dir, 'logs.csv'),
        log_wandb=log_wandb,
    )


def _normalize_batch_schedule(
        batch_sizes: list[int] | None,
        batch_steps: list[int] | None,
        start_step: int | None,
        lr_mults: list[float] | None,
        current_global_batch: int,
        world_size: int,
        is_main_process: bool,
        ) -> dict | None:
    if batch_sizes is None and batch_steps is None and start_step is None:
        return None
    if batch_sizes is None:
        raise ValueError("late_phase_batch_sizes must be set when enabling batch scaling.")

    batch_sizes = [int(size) for size in batch_sizes]
    prepended_current_batch = False
    if batch_sizes[0] != current_global_batch:
        if is_main_process:
            print(
                "Late-phase batch scaling: prepending current global batch size "
                f"{current_global_batch} to schedule {batch_sizes}."
            )
        batch_sizes = [current_global_batch] + batch_sizes
        prepended_current_batch = True

    # Auto-correct non-divisible batch sizes by rounding down
    corrected_batch_sizes = []
    for size in batch_sizes:
        if size % world_size != 0:
            corrected_size = (size // world_size) * world_size
            if corrected_size <= 0:
                raise ValueError(
                    f"Batch size {size} is too small for world_size {world_size}. "
                    f"After rounding down, batch size would be {corrected_size}. "
                    f"Minimum batch size should be at least {world_size}."
                )
            if is_main_process:
                print(
                    f"Warning: Batch size {size} is not divisible by world_size {world_size}. "
                    f"Rounding down to {corrected_size}."
                )
            corrected_batch_sizes.append(corrected_size)
        else:
            corrected_batch_sizes.append(size)
    batch_sizes = corrected_batch_sizes

    if batch_steps is None:
        if start_step is None:
            raise ValueError("late_phase_start_step is required when batch steps are not provided.")
        if len(batch_sizes) != 2:
            raise ValueError(
                "late_phase_batch_steps must be provided for multi-step batch schedules."
            )
        batch_steps = [int(start_step)]
    else:
        batch_steps = [int(step) for step in batch_steps]
        # If we prepended the current batch size, we need to prepend start_step to batch_steps
        if prepended_current_batch:
            if start_step is None:
                raise ValueError("late_phase_start_step is required when batch schedule is adjusted.")
            batch_steps = [int(start_step)] + batch_steps
        if len(batch_steps) != len(batch_sizes) - 1:
            raise ValueError(
                "late_phase_batch_steps must have length len(late_phase_batch_sizes) - 1."
            )
    if any(step <= 0 for step in batch_steps):
        raise ValueError("late_phase_batch_steps must be positive integers.")
    if any(next_step <= prev_step for prev_step, next_step in zip(batch_steps, batch_steps[1:])):
        raise ValueError("late_phase_batch_steps must be strictly increasing.")

    if lr_mults is None:
        lr_mults = [0.7] * (len(batch_sizes) - 1)
    else:
        lr_mults = [float(mult) for mult in lr_mults]
        # If we prepended the current batch size, we need to prepend a default lr_mult as well
        if prepended_current_batch:
            lr_mults = [0.7] + lr_mults
        if len(lr_mults) != len(batch_sizes) - 1:
            raise ValueError(
                "late_phase_lr_mults must have length len(late_phase_batch_sizes) - 1."
            )

    return {
        "batch_sizes": batch_sizes,
        "batch_steps": batch_steps,
        "lr_mults": lr_mults,
        "next_index": 1,
    }


def _apply_batch_transition(
        late_phase_state: dict,
        data_loader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        current_step: int,
        save_dir: str | None,
        log_wandb: bool,
        is_main_process: bool,
        ) -> None:
    schedule = late_phase_state["batch_schedule"]
    transition_idx = schedule["next_index"]
    if transition_idx >= len(schedule["batch_sizes"]):
        return

    old_global_batch = schedule["batch_sizes"][transition_idx - 1]
    new_global_batch = schedule["batch_sizes"][transition_idx]
    lr_mult = schedule["lr_mults"][transition_idx - 1]

    old_lr = optimizer.param_groups[0]["lr"]
    target_lrs = [group["lr"] * lr_mult for group in optimizer.param_groups]
    for group, target_lr in zip(optimizer.param_groups, target_lrs):
        group["lr"] = target_lr
    scheduler.base_lrs = list(target_lrs)
    if hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = list(target_lrs)

    per_rank_batch = new_global_batch // late_phase_state["world_size"]
    # Note: Cannot set data_loader.batch_size directly after initialization in PyTorch
    # Instead, we modify the batch_sampler's batch_size if available
    if hasattr(data_loader, "batch_sampler") and hasattr(data_loader.batch_sampler, "batch_size"):
        data_loader.batch_sampler.batch_size = per_rank_batch
    if hasattr(data_loader, "sampler") and hasattr(data_loader.sampler, "batch_size"):
        data_loader.sampler.batch_size = per_rank_batch

    late_phase_state["batch_size"] = per_rank_batch
    schedule["next_index"] += 1

    effective_batch = (
        per_rank_batch
        * late_phase_state["world_size"]
        * late_phase_state["grad_accum_steps"]
    )
    if is_main_process:
        tqdm.write(
            "Late-phase batch scaling transition "
            f"step={current_step} "
            f"global_batch={old_global_batch}->{new_global_batch} "
            f"per_rank_batch={per_rank_batch} "
            f"grad_accum={late_phase_state['grad_accum_steps']} "
            f"lr={old_lr:.2e}->{optimizer.param_groups[0]['lr']:.2e} "
            f"effective_batch={effective_batch}"
        )

    if save_dir is None:
        return

    update_summary(
        current_step,
        metrics={
            "batch_scale_old_global": old_global_batch,
            "batch_scale_new_global": new_global_batch,
            "batch_scale_per_rank": per_rank_batch,
            "grad_accum_steps": late_phase_state["grad_accum_steps"],
            "effective_batch": effective_batch,
            "batch_scale_lr": optimizer.param_groups[0]["lr"],
        },
        filename=os.path.join(save_dir, 'logs.csv'),
        log_wandb=log_wandb,
    )


def _active_schedule_index(training_schedule: list[dict], global_step: int) -> int:
    active_idx = 0
    for idx, phase in enumerate(training_schedule):
        if global_step >= int(phase["start_step"]):
            active_idx = idx
        else:
            break
    return active_idx


def _schedule_metrics(late_phase_state: dict, global_micro_step: int) -> dict:
    phase = late_phase_state["training_schedule"][late_phase_state["active_phase_index"]]
    per_gpu_batch_size = int(late_phase_state.get("batch_size", phase["per_gpu_batch_size"]))
    world_size = int(late_phase_state.get("world_size", phase["world_size"]))
    grad_accum_steps = int(late_phase_state.get("grad_accum_steps", phase["grad_accum_steps"]))
    global_micro_batch_size = per_gpu_batch_size * world_size
    effective_batch_size = global_micro_batch_size * grad_accum_steps
    phase_name = phase["phase_name"]
    if late_phase_state.get("enabled") and not late_phase_state.get("has_step_schedule", False):
        phase_name = "late_dynamic"
    return {
        "per_gpu_batch_size": per_gpu_batch_size,
        "world_size": world_size,
        "grad_accum_steps": grad_accum_steps,
        "global_micro_batch_size": global_micro_batch_size,
        "effective_batch_size": effective_batch_size,
        "effective_batch": effective_batch_size,
        "global_micro_step": global_micro_step,
        "phase_name": phase_name,
        "optimizer_steps_per_epoch": phase["optimizer_steps_per_epoch"],
        "lr_multiplier": phase["lr_multiplier"],
        "late_phase_enabled": int(late_phase_state.get("enabled", False)),
    }


def _apply_step_phase_if_needed(
        late_phase_state: dict | None,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        global_step: int,
        global_micro_step: int,
        save_dir: str | None,
        log_wandb: bool,
        is_main_process: bool,
        ) -> None:
    if late_phase_state is None or not late_phase_state.get("training_schedule"):
        return

    schedule = late_phase_state["training_schedule"]
    new_index = _active_schedule_index(schedule, global_step)
    if new_index == late_phase_state["active_phase_index"]:
        return

    new_phase = schedule[new_index]
    new_multiplier = float(new_phase.get("lr_multiplier", 1.0))
    for group in optimizer.param_groups:
        group["lr"] *= new_multiplier
    scheduler.base_lrs = [base_lr * new_multiplier for base_lr in scheduler.base_lrs]
    if hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = [lr * new_multiplier for lr in scheduler._last_lr]

    old_phase = schedule[late_phase_state["active_phase_index"]]
    late_phase_state["active_phase_index"] = new_index
    late_phase_state["grad_accum_steps"] = int(new_phase["grad_accum_steps"])
    late_phase_state["batch_size"] = int(new_phase["per_gpu_batch_size"])
    late_phase_state["enabled"] = new_phase["phase_name"] != "base"

    metrics = _schedule_metrics(late_phase_state, global_micro_step)
    if is_main_process:
        tqdm.write(
            "Training phase transition "
            f"global_step={global_step} "
            f"phase={old_phase['phase_name']}->{new_phase['phase_name']} "
            f"grad_accum={old_phase['grad_accum_steps']}->{new_phase['grad_accum_steps']} "
            f"effective_batch={old_phase['effective_batch_size']}->{new_phase['effective_batch_size']} "
            f"lr_multiplier={old_phase['lr_multiplier']}->{new_phase['lr_multiplier']}"
        )

    if save_dir is not None:
        update_summary(
            global_step,
            metrics=metrics,
            filename=os.path.join(save_dir, 'logs.csv'),
            log_wandb=log_wandb,
        )


def _collect_dataset_known_languages(dataset: Any) -> list[str]:
    """Extract sorted known language tags from dataset for common cross-rank ordering."""
    langs: set[str] = set()
    store = getattr(dataset, "store", None)
    if store is not None and hasattr(store, "langs"):
        langs.update(str(x) for x in store.langs)
    elif hasattr(dataset, "frame") and dataset.frame is not None:
        frame = dataset.frame
        if isinstance(frame, Mapping) and "lang" in frame:
            langs.update(str(x) for x in frame["lang"])
        elif hasattr(frame, "columns") and "lang" in frame.columns:
            col = frame["lang"]
            vals = col.tolist() if hasattr(col, "tolist") else list(col)
            langs.update(str(x) for x in vals)
    elif hasattr(dataset, "records") and dataset.records:
        for rec in dataset.records:
            if isinstance(rec, Mapping) and "lang" in rec:
                langs.add(str(rec["lang"]))
    return sorted(langs)


def _sync_known_languages_across_ranks(local_langs: Sequence[str]) -> list[str]:
    merged = sorted({str(x) for x in local_langs})
    if not _is_dist_initialized():
        return merged
    world_size = int(dist.get_world_size())
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(gathered, merged)
    all_langs: set[str] = set()
    for part in gathered:
        if part:
            all_langs.update(str(x) for x in part)
    return sorted(all_langs)


@dataclass
class GlobalBatchMultiTargetQuotaAuditor:
    """Measures and enforces >=min_quota multi-target draws on EVERY global optimizer batch & rank (Req 2)."""

    min_quota: float = MIN_MULTI_TARGET_DRAW_QUOTA
    enforce: bool = True
    window_local_multi: int = 0
    window_local_total: int = 0
    check_microbatches: bool = False
    window_bad: bool = False
    total_steps_checked: int = 0
    min_observed_global_share: float = 1.0
    min_observed_local_share: float = 1.0
    last_step_audit: dict[str, Any] | None = None

    def record_microbatch(
        self,
        gold_num_codes: Any,
        *,
        occupational_loss_mask: Any = None,
    ) -> tuple[int, int]:
        if _HAS_TORCH and torch is not None and torch.is_tensor(gold_num_codes):
            gnc = gold_num_codes.detach()
            total = int(gnc.numel())
            is_multi = gnc >= 2
            if occupational_loss_mask is not None and torch.is_tensor(occupational_loss_mask):
                is_multi = is_multi & occupational_loss_mask.detach().bool()
            multi = int(is_multi.sum().item())
        else:
            arr = np.asarray(gold_num_codes, dtype=np.int64).reshape(-1)
            total = int(arr.size)
            is_multi_np = arr >= 2
            if occupational_loss_mask is not None:
                is_multi_np = is_multi_np & np.asarray(occupational_loss_mask, dtype=bool).reshape(-1)
            multi = int(np.sum(is_multi_np))
        if self.check_microbatches and multi < total * self.min_quota - 1e-12:
            self.window_bad = True
        self.window_local_multi += multi
        self.window_local_total += total
        return multi, total

    def verify_optimizer_step(
        self,
        *,
        global_step: int,
        phase: str = "base",
        distributed: bool = False,
        device: Any = None,
        rank: int = 0,
    ) -> dict[str, Any]:
        local_multi = self.window_local_multi
        local_total = self.window_local_total
        global_multi = local_multi
        global_total = local_total
        failed = self.window_bad or local_multi < local_total * self.min_quota - 1e-12
        self.window_bad = False

        if distributed and _is_dist_initialized() and _HAS_TORCH and torch is not None:
            dev = device if device is not None else torch.device("cpu")
            counts = torch.tensor([local_multi, local_total, int(failed)], dtype=torch.long, device=dev)
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            global_multi = int(counts[0].item())
            global_total = int(counts[1].item())
            failed = bool(counts[2].item())

        local_share = (local_multi / local_total) if local_total > 0 else 0.0
        global_share = (global_multi / global_total) if global_total > 0 else 0.0

        self.window_local_multi = 0
        self.window_local_total = 0
        self.total_steps_checked += 1
        if global_total > 0:
            self.min_observed_global_share = min(self.min_observed_global_share, global_share)
        if local_total > 0:
            self.min_observed_local_share = min(self.min_observed_local_share, local_share)

        audit = {
            "global_step": int(global_step),
            "phase": str(phase),
            "rank": int(rank),
            "required_quota": float(self.min_quota),
            "local_multi": int(local_multi),
            "local_total": int(local_total),
            "local_share": float(local_share),
            "global_multi": int(global_multi),
            "global_total": int(global_total),
            "global_share": float(global_share),
            "quota_met": bool(
                global_total > 0
                and not failed
                and global_share >= self.min_quota - 1e-12
                and (local_total == 0 or local_share >= self.min_quota - 1e-12)
            ),
        }
        self.last_step_audit = audit

        if self.enforce and self.min_quota > 0.0 and not audit["quota_met"]:
            raise MultiTargetQuotaError(
                f"Global optimizer step {global_step} (phase={phase!r}, rank={rank}) failed "
                f"binding >= {self.min_quota:.2f} multi-target draw quota: "
                f"global_share={global_share:.4f} ({global_multi}/{global_total}), "
                f"local_share={local_share:.4f} ({local_multi}/{local_total}).",
                audit=audit,
            )
        return audit


def _select_eval_score_for_best_ckpt(
    eval_summary: Mapping[str, Any],
    primary_metric: str | None = None,
    *,
    collapse_gate: MultiTargetCollapseGateConfig | None = None,
    return_gate_result: bool = False,
) -> Any:
    gate_res: CollapseGateResult | None = None
    if collapse_gate is not None:
        gate_res = evaluate_multi_target_collapse_gate(eval_summary, collapse_gate)
        if not gate_res.passed:
            return (None, gate_res) if return_gate_result else None

    candidates = [primary_metric] if primary_metric else []
    candidates.extend(
        [
            "free_decoding_exact_set_match_end_to_end",
            "free_decoding_exact_set_match_eligible",
            "exact_set_match_end_to_end",
            "seq_acc",
        ]
    )
    for key in candidates:
        if key and key in eval_summary:
            val = eval_summary[key]
            if isinstance(val, (int, float)) and np.isfinite(val):
                chosen = (key, float(val))
                return (chosen, gate_res) if return_gate_result else chosen
    return (None, gate_res) if return_gate_result else None


def _explicit_fixed_comparison(sampler, quota: float) -> bool:
    return (isinstance(sampler, JointStratifiedBatchSampler)
            and sampler.config.allow_lower_quota_comparison
            and sampler.config.enforce_min_multi_target_quota
            and 0 < quota < MIN_MULTI_TARGET_DRAW_QUOTA
            and sampler.active_quota == sampler.config.min_multi_code_share == quota)


def train_one_epoch(
        model: Seq2SeqMixerOccCANINE,
        data_loader: Any,
        loss_fn: Any,
        optimizer: Any,
        device: Any,
        scheduler: Any,
        current_step: int,
        current_micro_step: int = 0,
        total_steps: int | None = None,
        epoch: int = 0,
        log_interval: int = 100,
        eval_interval: int | None = None,
        save_interval: int | None = None,
        save_each_epoch: bool = False,
        save_dir: str | None = None,
        data_loader_eval: Any | None = None,
        log_wandb: bool = False,
        distributed: bool = False,
        is_main_process: bool = True,
        scaler: GradScaler | None = None,
        disallow_pad_inside_block: bool = False,
        disallow_zero_at_block_start: bool = False,
        constrain_to_valid_pst2: bool = True,
        valid_pst2_decode_mode: str = "trie",
        min_double_steps: int = 0,
        min_double_ratio: float = 0.0,
        debug_double_audit: bool = False,
        debug_double_audit_every: int = 200,
        debug_double_audit_samples: int = 5,
        debug_double_assert_min_ratio: float | None = None,
        debug_double_audit_info: dict | None = None,
        late_phase_state: dict | None = None,
        use_gold_num_codes_loss: bool = False,
        loss_debug_every: int = 0,
        balanced_language_sampling: bool = False,
        balanced_language_debug_batches: int = 0,
        *,
        train_sampler: Any | None = None,
        input_profile: str | InputProfile | None = None,
        bypass_min_double_replacement: bool = False,
        split_fingerprint: str | None = None,
        artifact_manifest: Any = None,
        free_decoder: Any = None,
        eval_free_decoding: bool = False,
        eval_teacher_forced_diagnostics: bool = True,
        frozen_val_panel: FrozenValidationPanel | None = None,
        full_val_interval: int | None = None,
        best_val_state: dict[str, Any] | None = None,
        primary_val_metric: str | None = None,
        lookup: Any = None,
        no_signal_policy: Any = None,
        log_encoder_grad_contributions: bool = False,
        grad_contrib_log_interval: int = 500,
        known_eval_languages: Sequence[str] | None = None,
        eval_code_width: int | None = None,
        eval_slot_capacity: int | None = None,
        min_multi_target_quota: float = 0.0,
        enforce_min_multi_target_quota: bool = False,
        collapse_gate: MultiTargetCollapseGateConfig | None = None,
        baseline_provenance: Mapping[str, Any] | None = None,
        ) -> tuple[int, int]:
    model = model.train()

    resolved_profile_name = (
        get_input_profile(input_profile).name
        if input_profile is not None
        else None
    )
    active_batch_sampler = getattr(data_loader, "batch_sampler", None)
    uses_joint_sampler = isinstance(train_sampler, JointStratifiedBatchSampler) or isinstance(
        active_batch_sampler, JointStratifiedBatchSampler
    )
    skip_post_batch_min_double = bool(
        bypass_min_double_replacement
        or uses_joint_sampler
        or resolved_profile_name == PST2_V2_PROFILE
    )
    curriculum = (late_phase_state or {}).get("curriculum")
    eff_quota_target = curriculum.quota if curriculum else float(min_multi_target_quota)
    if curriculum and (not isinstance(train_sampler, JointStratifiedBatchSampler)
                       or train_sampler.active_quota != eff_quota_target):
        raise RuntimeError("Sampler and quota controller disagree")
    eff_enforce_quota = bool(enforce_min_multi_target_quota)
    sampler = train_sampler if isinstance(train_sampler, JointStratifiedBatchSampler) else active_batch_sampler
    if (curriculum is None and eff_enforce_quota and eff_quota_target < MIN_MULTI_TARGET_DRAW_QUOTA - 1e-12
            and not _explicit_fixed_comparison(sampler, eff_quota_target)):
        raise MultiTargetQuotaError(
            f"enforce_min_multi_target_quota=True requires min_multi_target_quota >= "
            f"{MIN_MULTI_TARGET_DRAW_QUOTA:.2f}; got {eff_quota_target:.4f}.",
            audit={
                "reason": "engine_quota_below_minimum",
                "requested_quota": eff_quota_target,
                "required_minimum": MIN_MULTI_TARGET_DRAW_QUOTA,
            },
        )
    quota_auditor = (
        GlobalBatchMultiTargetQuotaAuditor(
            min_quota=eff_quota_target,
            enforce=eff_enforce_quota,
            check_microbatches=curriculum is not None,
        )
        if eff_quota_target > 0.0 or eff_enforce_quota
        else None
    )
    eff_collapse_gate = (
        collapse_gate
        if collapse_gate is not None
        else (MultiTargetCollapseGateConfig() if resolved_profile_name == PST2_V2_PROFILE else None)
    )
    rank_id, _ = _get_rank_and_world()

    unwrapped_model = getattr(model, "module", model)
    has_aux_heads = bool(
        getattr(unwrapped_model, "abstention_head", None) is not None
        or getattr(unwrapped_model, "count_head", None) is not None
    )
    is_pst2_mixer_loss = bool(_HAS_TORCH and isinstance(loss_fn, PST2MixerLoss))

    last_step = len(data_loader) - 1
    losses = Averager()
    component_averagers: dict[str, Averager] = {}
    batch_time = Averager()
    batch_time_data = Averager()
    samples_per_sec = Averager()
    grad_accum_steps = 1 if late_phase_state is None else late_phase_state["grad_accum_steps"]
    accum_window = GradAccumWindowState(target_grad_accum_steps=grad_accum_steps)
    startup_audit_logged = False
    start_cursor = int(getattr(train_sampler, "_cursor", 0))
    sampler_cursor = start_cursor
    resumed_step = current_step
    epoch_batches = start_cursor + last_step + 1
    
    # Check GPU availability once
    has_cuda = bool(_HAS_TORCH and torch.cuda.is_available())

    # Need to initialize first "end time", as this is
    # calculated at bottom of batch loop
    end = time.time()
    
    # Use tqdm progress bar only on rank 0

    balanced_lang_batch_props: list[float] = []

    def _save_full_checkpoint(*, write_step_file: bool = True, filename: str = "last.bin",
                              next_epoch: bool = False) -> None:
        if save_dir is None:
            return
        gathered_rng = _gather_per_rank_rng_states()
        if distributed and _is_dist_initialized():
            ddp_sync_point("pre_checkpoint", current_step, device)
        with synchronized_evaluation_work(distributed and _is_dist_initialized()):
            if is_main_process:
                _save_model_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    current_step=current_step,
                    save_dir=save_dir,
                    dataset_map_code_label=getattr(data_loader.dataset, "map_code_label", None),
                    global_micro_step=current_micro_step,
                    epoch=epoch + int(next_epoch),
                    scaler=scaler,
                    train_sampler=train_sampler,
                    sampler_cursor=0 if next_epoch else sampler_cursor,
                    rng_states=gathered_rng,
                    split_fingerprint=split_fingerprint,
                    late_phase_state=late_phase_state,
                    artifact_manifest=artifact_manifest,
                    best_val_metric=best_val_state.get("best_metric") if best_val_state else None,
                    best_val_step=best_val_state.get("best_step") if best_val_state else None,
                    baseline_provenance=baseline_provenance,
                    write_step_file=write_step_file,
                    filename=filename,
                )
        if distributed and _is_dist_initialized():
            ddp_sync_point("post_checkpoint", current_step, device)

    def _flush_grad_window(*, is_partial: bool = False) -> GradAccumUpdateResult:
        nonlocal current_step
        if quota_auditor is not None and accum_window.has_pending:
            active_phase_name = "base"
            if late_phase_state is not None and late_phase_state.get("training_schedule"):
                idx_p = int(late_phase_state.get("active_phase_index", 0))
                sched = late_phase_state["training_schedule"]
                if 0 <= idx_p < len(sched):
                    active_phase_name = str(sched[idx_p].get("phase_name", "base"))
            quota_auditor.verify_optimizer_step(
                global_step=current_step + 1,
                phase=active_phase_name,
                distributed=distributed,
                device=device,
                rank=rank_id,
            )
        res = apply_grad_accum_step(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            current_step=current_step,
            actual_microbatches=accum_window.microbatches_in_window,
            target_grad_accum_steps=accum_window.target_grad_accum_steps,
            examples_in_window=accum_window.examples_in_window,
            loss_divisor=float(accum_window.target_grad_accum_steps),
            normalize_by_examples=False,
            scaler=scaler,
            max_grad_norm=1.0,
            late_phase_state=late_phase_state,
            global_micro_step=current_micro_step,
            save_dir=save_dir,
            log_wandb=log_wandb,
            is_main_process=is_main_process,
        )
        current_step = res.new_step
        if curriculum:
            if distributed and _is_dist_initialized():
                applied = torch.tensor(int(res.step_taken), device=device)
                dist.all_reduce(applied)
                if applied.item() not in (0, dist.get_world_size()):
                    raise RuntimeError("Ranks disagreed on optimizer update")
            if res.step_taken and (curriculum.attempts == 0 or
                                   current_step == resumed_step + 1 or current_step % eval_interval == 0):
                # AdamW maintains a counter on each parameter that receives gradients.
                with synchronized_evaluation_work(distributed and _is_dist_initialized()):
                    applied_step = max(int(v.get("step", 0)) for v in optimizer.state.values())
                    if applied_step != current_step:
                        raise RuntimeError(f"AdamW step {applied_step} disagrees with update {current_step}")
            curriculum.attempts += 1
            curriculum.skips = 0 if res.step_taken else curriculum.skips + 1
            audit = quota_auditor.last_step_audit
            curriculum.draws += audit["global_total"]
            curriculum.multi_draws += audit["global_multi"]
            curriculum.stage_draws += audit["global_total"]
            curriculum.stage_multi_draws += audit["global_multi"]
            if curriculum.skips >= LIMITS["max_skips"]:
                curriculum.pause = f"AMP skipped {curriculum.skips} consecutive updates"
                _save_full_checkpoint(write_step_file=False)
                raise RuntimeError(curriculum.pause)
        accum_window.reset(
            target_grad_accum_steps=(
                1 if late_phase_state is None else int(late_phase_state["grad_accum_steps"])
            )
        )
        if res.amp_step_skipped and is_main_process:
            tqdm.write(
                f"[AMP] GradScaler skipped optimizer step at global_step={current_step} "
                f"(scale {res.prev_scaler_scale}->{res.new_scaler_scale}); "
                "step/scheduler/phase counters held unchanged."
            )
        return res

    def _run_validation(*, replay=False):
        started = time.monotonic()
        is_full_val_pass = (
            frozen_val_panel is None
            or full_val_interval is None
            or (full_val_interval > 0 and current_step % full_val_interval == 0)
        )
        if curriculum:
            curriculum.pending_eval = current_step
            if not replay and (current_step == eval_interval or is_full_val_pass):
                _save_full_checkpoint(write_step_file=False)
        if distributed and _is_dist_initialized():
            ddp_sync_point("pre_eval", current_step, device)

        local_errors: list[str] = []
        eval_result: dict[str, Any] | None = None
        try:
            if is_main_process:
                tqdm.write('\n' + '='*80)
                tqdm.write(
                    f'Starting {"FULL" if is_full_val_pass else "FROZEN-PANEL"} evaluation pass...'
                )
            compute_gating_metrics = bool(
                late_phase_state is not None
                and late_phase_state.get("gate_switch_enabled", False)
            )
            eval_result = evaluate(
                model=model,
                data_loader=data_loader_eval,
                loss_fn=loss_fn,
                device=device,
                disallow_pad_inside_block=disallow_pad_inside_block,
                disallow_zero_at_block_start=disallow_zero_at_block_start,
                constrain_to_valid_pst2=constrain_to_valid_pst2,
                valid_pst2_decode_mode=valid_pst2_decode_mode,
                compute_gating_metrics=compute_gating_metrics,
                require_gold_num_codes=compute_gating_metrics,
                run_probe=False,
                log_interval=log_interval if is_main_process else max(log_interval, 1_000_000),
                sync_distributed=distributed,
                free_decoder=free_decoder,
                eval_free_decoding=eval_free_decoding,
                eval_teacher_forced_diagnostics=eval_teacher_forced_diagnostics,
                lookup=lookup,
                no_signal_policy=no_signal_policy,
                known_languages=known_eval_languages,
                code_width=eval_code_width,
                slot_capacity=eval_slot_capacity,
                is_full_validation=is_full_val_pass,
                panel=None if is_full_val_pass else frozen_val_panel,
                return_full_dict=True,
            )
        except Exception as exc:
            local_errors.append(f"eval_error: {type(exc).__name__}: {exc}")

        # Rank-0 legacy probe strictly wrapped in preserve_model_training_mode(model)
        if is_main_process and not eval_free_decoding and not local_errors:
            try:
                with preserve_model_training_mode(model):
                    _run_pst2_eval_probe(
                        model=model,
                        data_loader=data_loader_eval,
                        device=device,
                        sample_size=200,
                        seed=42,
                        disallow_pad_inside_block=disallow_pad_inside_block,
                        disallow_zero_at_block_start=disallow_zero_at_block_start,
                        constrain_to_valid_pst2=constrain_to_valid_pst2,
                        valid_pst2_decode_mode=valid_pst2_decode_mode,
                    )
            except Exception as exc:
                local_errors.append(f"probe_error: {type(exc).__name__}: {exc}")

        # Always restore training mode on EVERY rank
        model.train()

        # Cross-rank error reduction: any rank error aborts all ranks cleanly without hang
        if distributed and _is_dist_initialized():
            all_errors = check_distributed_errors(local_errors)
            ddp_sync_point("post_eval", current_step, device)
        else:
            all_errors = local_errors

        if all_errors:
            raise RuntimeError(f"Distributed evaluation failed at step {current_step}: {all_errors}")

        assert eval_result is not None
        eval_loss = float(eval_result["val_loss"])
        eval_loss_linear = float(eval_result["val_loss_linear"])
        eval_loss_seq2seq = float(eval_result["val_loss_seq2seq"])
        eval_seq_acc = float(eval_result["seq_acc"])
        eval_token_acc = float(eval_result["token_acc"])
        eval_flat_acc = float(eval_result["flat_acc"])
        gating_summary = eval_result.get("gating_metrics") or {}
        lang_metrics = eval_result.get("lang_metrics") or {}
        extra_eval_metrics = eval_result.get("extra_metrics") or {}

        late_phase_metrics: dict[str, Any] = {}
        if late_phase_state is not None:
            late_phase_metrics.update(_schedule_metrics(late_phase_state, current_micro_step))

        if (
            late_phase_state is not None
            and late_phase_state.get("gate_switch_enabled", False)
            and gating_summary
        ):
            gate_metric = late_phase_state["gate_stabilize_metric"]
            if gate_metric in gating_summary:
                history = late_phase_state["gate_metric_history"]
                history.append(gating_summary[gate_metric])
                if (
                    (not late_phase_state["enabled"] or not late_phase_state["late_switch_once"])
                    and _is_gate_stable(late_phase_state)
                ):
                    late_phase_state["pending_switch"] = True

        report = eval_result.get("free_decode_report")
        if curriculum:
            if report is None or report.is_full_validation != is_full_val_pass:
                raise RuntimeError("Staged sampling requires a matching free-decoding report")
            if is_full_val_pass:
                with synchronized_evaluation_work(distributed and _is_dist_initialized()):
                    if is_main_process:
                        curriculum.observe(current_step, report.metrics)
                if distributed and _is_dist_initialized():
                    payload = [curriculum if is_main_process else None]
                    dist.broadcast_object_list(payload, src=0)
                    if not is_main_process:
                        vars(curriculum).update(vars(payload[0]))
            curriculum.pending_eval = None
            curriculum.next_eval = current_step + eval_interval

        # Select best checkpoint on FULL natural, non-oversampled validation ONLY,
        # enforcing required multi-target collapse & measured-baseline promotion gate (Req 3).
        improved_best_val = False
        collapse_gate_result: CollapseGateResult | None = None
        promotion_decision: CheckpointPromotionDecision | None = None
        if is_full_val_pass and best_val_state is not None:
            merged_for_select = {
                "seq_acc": eval_seq_acc,
                **extra_eval_metrics,
            }
            promotion_decision = evaluate_checkpoint_promotion(
                merged_for_select,
                primary_metric=primary_val_metric,
                previous_best_score=best_val_state.get("best_metric"),
                collapse_gate=eff_collapse_gate,
            )
            if curriculum and (curriculum.regressions or curriculum.pause or
                               promotion_decision.primary_metric != "free_decoding_exact_set_match_end_to_end"):
                promotion_decision = replace(
                    promotion_decision, promoted=False,
                    reasons=(*promotion_decision.reasons, "curriculum_hold_or_missing_primary_metric"),
                )
            collapse_gate_result = promotion_decision.gate_result
            if collapse_gate_result is not None and not collapse_gate_result.passed and is_main_process:
                tqdm.write(
                    f"[CollapseGate] Step {current_step} BLOCKED for best_val.bin promotion: "
                    f"reasons={list(collapse_gate_result.reasons)} "
                    f"observed={collapse_gate_result.observed}"
                )
            if promotion_decision.promoted and promotion_decision.primary_metric is not None and promotion_decision.candidate_score is not None:
                best_val_state["best_metric"] = promotion_decision.candidate_score
                best_val_state["best_metric_name"] = promotion_decision.primary_metric
                best_val_state["best_step"] = current_step
                improved_best_val = True

            with synchronized_evaluation_work(distributed and _is_dist_initialized()):
                if save_dir is not None and is_main_process:
                    promo_log_path = os.path.join(save_dir, "checkpoint_promotion_log.jsonl")
                    promo_entry = {
                        "step": int(current_step),
                        "epoch": int(epoch),
                        **promotion_decision.to_dict(),
                    }
                    with open(promo_log_path, "a", encoding="utf-8") as promo_fh:
                        promo_fh.write(json.dumps(promo_entry, ensure_ascii=False) + "\n")

        if curriculum and distributed and _is_dist_initialized():
            selection = [improved_best_val, best_val_state]
            dist.broadcast_object_list(selection, src=0)
            improved_best_val = selection[0]
            if best_val_state is not None:
                best_val_state.update(selection[1])
        if improved_best_val and save_dir is not None:
            gathered_rng = _gather_per_rank_rng_states()
            if distributed and _is_dist_initialized():
                ddp_sync_point("pre_best_val_ckpt", current_step, device)
            with synchronized_evaluation_work(distributed and _is_dist_initialized()):
                if is_main_process:
                    _save_best_val_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        current_step=current_step,
                        save_dir=save_dir,
                        dataset_map_code_label=getattr(data_loader.dataset, "map_code_label", None),
                        global_micro_step=current_micro_step,
                        epoch=epoch,
                        scaler=scaler,
                        train_sampler=train_sampler,
                        sampler_cursor=sampler_cursor,
                        rng_states=gathered_rng,
                        split_fingerprint=split_fingerprint,
                        late_phase_state=late_phase_state,
                        artifact_manifest=artifact_manifest,
                        best_val_metric=best_val_state.get("best_metric"),
                        best_val_step=best_val_state.get("best_step"),
                        baseline_provenance=baseline_provenance,
                    )
                    tqdm.write(
                        f"Saved new best_val.bin at step={current_step} "
                        f"({best_val_state['best_metric_name']}={best_val_state['best_metric']:.4f})"
                    )
            if distributed and _is_dist_initialized():
                ddp_sync_point("post_best_val_ckpt", current_step, device)

        with synchronized_evaluation_work(distributed and _is_dist_initialized()):
            if is_main_process:
                tqdm.write('='*80)
                tqdm.write(f'EVALUATION RESULTS (Step {current_step})')
                tqdm.write('='*80)
                tqdm.write(f'Validation Loss     : {eval_loss:.6f} (Linear: {eval_loss_linear:.6f}, Seq2Seq: {eval_loss_seq2seq:.6f})')
                if losses.count:
                    tqdm.write(f'Training Loss       : {losses.avg:.6f}')
                tqdm.write(f'Sequence Accuracy   : {eval_seq_acc:.2f}%')
                tqdm.write(f'Token Accuracy      : {eval_token_acc:.2f}%')
                tqdm.write(f'Flat Accuracy       : {eval_flat_acc:.2f}%')
                if "free_decoding_exact_set_match_end_to_end" in extra_eval_metrics:
                    tqdm.write(
                        f"Free-Decode Exact   : {extra_eval_metrics['free_decoding_exact_set_match_end_to_end']*100:.2f}% "
                        f"(eligible: {extra_eval_metrics.get('free_decoding_exact_set_match_eligible', 0.0)*100:.2f}%)"
                    )
                if "flat_head_micro_f1" in extra_eval_metrics:
                    tqdm.write(
                        f"Flat-Head Logits F1 : {extra_eval_metrics['flat_head_micro_f1']*100:.2f}% "
                        f"(exact: {extra_eval_metrics.get('flat_head_exact_set_acc', 0.0)*100:.2f}%)"
                    )
                tqdm.write(f'Learning Rate       : {optimizer.param_groups[0]["lr"]:.2e}')

                if lang_metrics:
                    tqdm.write('-'*80)
                    tqdm.write('LANGUAGE-SPECIFIC METRICS:')
                    langs = sorted(set(k.split('_')[-1] for k in lang_metrics.keys() if k.startswith('seq_acc_')))
                    for lang in langs:
                        seq_key = f'seq_acc_{lang}'
                        token_key = f'token_acc_{lang}'
                        count_key = f'count_{lang}'
                        if seq_key in lang_metrics and token_key in lang_metrics:
                            tqdm.write(f'  {lang:>6s}: Seq Acc: {lang_metrics[seq_key]:.2f}% | Token Acc: {lang_metrics[token_key]:.2f}% | Count: {lang_metrics.get(count_key, 0)}')
                tqdm.write('='*80 + '\n')

                if save_dir is not None:
                    train_comp_logs = {
                        f"train_loss_{k}": avg.avg
                        for k, avg in component_averagers.items()
                        if avg.count > 0
                    }
                    quota_logs: dict[str, Any] = {}
                    if quota_auditor is not None and quota_auditor.last_step_audit is not None:
                        quota_logs["train_multi_target_share"] = float(
                            quota_auditor.last_step_audit["global_share"]
                        )
                        quota_logs["train_min_global_multi_target_share"] = float(
                            quota_auditor.min_observed_global_share
                        )
                    if report is not None:
                        record_validation(
                            save_dir, current_step, current_micro_step, report, lang_metrics,
                            split_fingerprint, late_phase_metrics, optimizer.param_groups[0]["lr"],
                            curriculum, time.monotonic() - started, improved_best_val,
                        )
                    update_summary(
                        current_step,
                        metrics={
                            'global_step': current_step,
                            'full_validation': int(is_full_val_pass),
                            'active_quota': eff_quota_target,
                            'global_micro_step': current_micro_step,
                            'batch_time': batch_time.avg if batch_time.count else None,
                            'batch_time_data': batch_time_data.avg if batch_time_data.count else None,
                            'train_loss': losses.avg if losses.count else None,
                            **train_comp_logs,
                            **quota_logs,
                            'val_loss': eval_loss,
                            'val_loss_linear': eval_loss_linear,
                            'val_loss_seq2seq': eval_loss_seq2seq,
                            'seq_acc': eval_seq_acc,
                            'token_acc': eval_token_acc,
                            'flat_acc': eval_flat_acc,
                            'lr': optimizer.param_groups[0]['lr'],
                            **gating_summary,
                            **late_phase_metrics,
                            **extra_eval_metrics,
                            **lang_metrics,
                        },
                        filename=os.path.join(save_dir, 'logs.csv'),
                        log_wandb=log_wandb,
                    )

        if curriculum and is_main_process and is_full_val_pass:
            tqdm.write(f"[Quota] floor={curriculum.quota:.0%} "
                       f"decision={curriculum.pause or curriculum.pending or 'hold'} "
                       f"reasons={curriculum.reasons}")
        if curriculum and (is_full_val_pass or replay or current_step == eval_interval):
            _save_full_checkpoint(write_step_file=False)

    if curriculum and curriculum.pending_eval is not None:
        if curriculum.pending_eval != current_step:
            raise ValueError("Pending validation step does not match checkpoint")
        _run_validation(replay=True)
    iterator = () if (curriculum and curriculum.pause) or current_step == total_steps else tqdm(
        data_loader, total=last_step + 1, disable=not is_main_process, ncols=100, desc=f"Epoch {epoch}"
    )
    for batch_idx, batch in enumerate(iterator):
        if total_steps is not None and current_step >= total_steps:
            break

        sampler_cursor = start_cursor + batch_idx + 1

        _apply_step_phase_if_needed(
            late_phase_state=late_phase_state,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=current_step,
            global_micro_step=current_micro_step,
            save_dir=save_dir,
            log_wandb=log_wandb,
            is_main_process=is_main_process,
        )
        grad_accum_steps = 1 if late_phase_state is None else late_phase_state["grad_accum_steps"]
        if not accum_window.has_pending:
            accum_window.target_grad_accum_steps = grad_accum_steps

        if (
            balanced_language_sampling
            and is_main_process
            and balanced_language_debug_batches > 0
            and batch_idx < balanced_language_debug_batches
            and "lang" in batch
        ):
            lang_values = [str(x) for x in batch['lang']]
            lang_counts = dict(Counter(lang_values))
            batch_size = len(lang_values)
            if lang_counts:
                balanced_lang_batch_props.extend([count / batch_size for count in lang_counts.values()])
            tqdm.write(
                "BALANCED_LANG_DEBUG "
                f"epoch={epoch} batch={batch_idx} "
                f"lang_counts_in_batch={lang_counts}"
            )
            if batch_size == 512 and len(lang_counts) == 6:
                bad = {lang: c for lang, c in lang_counts.items() if c < 70 or c > 100}
                if bad:
                    raise RuntimeError(
                        "BALANCED_LANG_ASSERT failed for batch_size=512/num_langs=6: "
                        f"out_of_range={bad} full_counts={lang_counts}"
                    )
            if batch_idx + 1 == balanced_language_debug_batches and balanced_lang_batch_props:
                tqdm.write(
                    "BALANCED_LANG_DEBUG_SUMMARY "
                    f"epoch={epoch} batches={balanced_language_debug_batches} "
                    f"lang_prop_mean={statistics.fmean(balanced_lang_batch_props):.4f} "
                    f"lang_prop_median={statistics.median(balanced_lang_batch_props):.4f}"
                )

        # Deprecated metric-triggered switch. It is only applied between optimizer
        # updates, never in the middle of an accumulation window.
        if late_phase_state is not None and late_phase_state["pending_switch"] and not accum_window.has_pending:
            _apply_late_phase_switch(
                late_phase_state=late_phase_state,
                optimizer=optimizer,
                scheduler=scheduler,
                current_step=current_step,
                save_dir=save_dir,
                log_wandb=log_wandb,
            )
            grad_accum_steps = late_phase_state["grad_accum_steps"]
            accum_window.target_grad_accum_steps = grad_accum_steps

        current_micro_step += 1

        if debug_double_audit and is_main_process and not startup_audit_logged:
            _print_debug_double_startup(debug_double_audit_info)
            startup_audit_logged = True

        # Legacy post-batch replacement is bypassed on pst2_v2 & JointStratifiedBatchSampler paths (D2).
        if (
            not skip_post_batch_min_double
            and min_double_steps
            and current_step < min_double_steps
            and min_double_ratio > 0
        ):
            dataset = data_loader.dataset
            if not hasattr(dataset, "_double_indices"):
                target_cols = getattr(dataset, "target_cols", [])
                double_indices = []
                single_indices = []
                if hasattr(dataset, "frame") and target_cols:
                    second_col = target_cols[1] if len(target_cols) > 1 else None
                    if second_col is not None:
                        for idx, val in enumerate(dataset.frame[second_col].tolist()):
                            if _pst2_value_present(val):
                                double_indices.append(idx)
                            else:
                                single_indices.append(idx)
                dataset._double_indices = double_indices
                dataset._single_indices = single_indices

            double_indices = getattr(dataset, "_double_indices", [])
            if double_indices:
                gold_num_codes = batch['gold_num_codes']
                batch_size = gold_num_codes.size(0)
                min_doubles = int(min_double_ratio * batch_size + 0.999)
                current_doubles = int((gold_num_codes >= 2).sum().item())
                if current_doubles < min_doubles:
                    singles_idx = (gold_num_codes < 2).nonzero(as_tuple=False).flatten().tolist()
                    replace_count = min(len(singles_idx), min_doubles - current_doubles)
                    if replace_count > 0:
                        replace_idx = singles_idx[:replace_count]
                        sampled_indices = random.choices(double_indices, k=replace_count)
                        sampled_items = [dataset[idx] for idx in sampled_indices]
                        rank = None
                        if _is_dist_initialized():
                            rank = dist.get_rank()
                        stacked_items = collate_sampled_items(sampled_items, rank=rank)
                        for key, stacked in stacked_items.items():
                            if torch.is_tensor(batch[key]):
                                if not torch.is_tensor(stacked):
                                    raise ValueError(f"Expected tensor for key '{key}' but got {type(stacked)}")
                                batch[key][replace_idx] = stacked.to(batch[key].device)
                            else:
                                for idx, row_idx in enumerate(replace_idx):
                                    batch[key][row_idx] = stacked[idx]

        will_step = (accum_window.microbatches_in_window + 1) == accum_window.target_grad_accum_steps
        is_sync_microbatch = will_step or (batch_idx == last_step)
        next_global_step = current_step + 1 if will_step else current_step
        do_debug_audit = (
            debug_double_audit
            and is_main_process
            and will_step
            and debug_double_audit_every > 0
            and (next_global_step % debug_double_audit_every == 0)
        )
        if do_debug_audit:
            _debug_double_audit_batch(
                batch=batch,
                dataset=data_loader.dataset,
                step=current_micro_step,
                optimizer_step=next_global_step,
                min_double_ratio=min_double_ratio,
                min_double_steps=min_double_steps,
                debug_samples=debug_double_audit_samples,
                debug_assert_min_ratio=debug_double_assert_min_ratio,
            )

        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        targets_seq2seq = batch['targets_seq2seq'].to(device, non_blocking=True)
        targets_linear = batch['targets_linear'].to(device, non_blocking=True)
        gold_num_codes = batch['gold_num_codes'].to(device, non_blocking=True)
        occ_loss_mask = batch.get("occupational_loss_mask")
        if occ_loss_mask is not None and torch.is_tensor(occ_loss_mask):
            occ_loss_mask = occ_loss_mask.to(device, non_blocking=True)
        if quota_auditor is not None:
            quota_auditor.record_microbatch(
                gold_num_codes,
                occupational_loss_mask=occ_loss_mask,
            )
        abstention_target = batch.get("abstention_target")
        if abstention_target is not None and torch.is_tensor(abstention_target):
            abstention_target = abstention_target.to(device, non_blocking=True)

        if os.getenv("DEBUG_BLOCK2") == "1" and is_main_process:
            block_size = loss_fn.loss_fn_seq2seq.block_size
            block2_start = 1 + block_size
            block2_end = block2_start + block_size
            block2_targets = targets_seq2seq[:, block2_start:block2_end]
            gold_has2 = gold_num_codes >= 2
            block2_all_pad = (block2_targets == PAD_IDX).all(dim=1)
            doubles_ratio = float(gold_has2.float().mean().item())
            if gold_has2.any():
                block2_all_pad_doubles = float(block2_all_pad[gold_has2].float().mean().item())
            else:
                block2_all_pad_doubles = float("nan")
            block2_all_pad_overall = float(block2_all_pad.float().mean().item())
            if current_step < min_double_steps or (log_interval > 0 and current_step % log_interval == 0):
                tqdm.write(
                    "DEBUG_BLOCK2 "
                    f"step={current_step} "
                    f"doubles_ratio={doubles_ratio:.3f} "
                    f"block2_all_pad_overall={block2_all_pad_overall:.3f} "
                    f"block2_all_pad_doubles={block2_all_pad_doubles:.3f}"
                )

        batch_time_data.update(time.time() - end)

        # Prepare target as input for seq2seq model
        target_seq2seq_input = targets_seq2seq[:, :-1]
        target_mask, target_padding_mask = create_mask(target_seq2seq_input, PAD_IDX, device)

        should_measure_grad_contrib = bool(
            log_encoder_grad_contributions
            and is_main_process
            and is_pst2_mixer_loss
            and measure_encoder_grad_contributions is not None
            and will_step
            and grad_contrib_log_interval > 0
            and (next_global_step % grad_contrib_log_interval == 0)
        )

        if not accum_window.has_pending:
            _zero_optimizer_grad(optimizer)

        grad_contrib_report: dict[str, Any] | None = None
        weighted_tensors: dict[str, Any] | None = None

        def _forward_and_loss() -> tuple[Any, Any, Any]:
            nonlocal weighted_tensors
            if has_aux_heads and is_pst2_mixer_loss:
                out_s2s, out_lin, aux = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    target=target_seq2seq_input,
                    target_mask=target_mask,
                    target_padding_mask=target_padding_mask,
                    return_aux=True,
                )
            else:
                out_s2s, out_lin = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    target=target_seq2seq_input,
                    target_mask=target_mask,
                    target_padding_mask=target_padding_mask,
                )
                aux = {}

            if is_pst2_mixer_loss:
                loss_val, comp_info = loss_fn(
                    out_seq2seq=out_s2s,
                    out_linear=out_lin,
                    target_seq2seq=targets_seq2seq,
                    target_linear=targets_linear,
                    gold_num_codes=gold_num_codes,
                    occupational_loss_mask=occ_loss_mask,
                    count_logits=aux.get("count_logits"),
                    abstention_logits=aux.get("abstention_logits"),
                    abstention_target=abstention_target,
                    return_components=True,
                    return_weighted_tensors=should_measure_grad_contrib,
                )
                if should_measure_grad_contrib:
                    weighted_tensors = comp_info.get("weighted_tensors")
                for ck in ("seq2seq", "seq2seq_component", "seq2seq_stop", "flat", "count", "abstention"):
                    if ck in comp_info:
                        if ck not in component_averagers:
                            component_averagers[ck] = Averager()
                        component_averagers[ck].update(float(comp_info[ck]), int(out_s2s.size(0)))
                return out_s2s, out_lin, loss_val

            loss_val = loss_fn(
                out_seq2seq=out_s2s,
                out_linear=out_lin,
                target_seq2seq=targets_seq2seq,
                target_linear=targets_linear,
                gold_num_codes=gold_num_codes if use_gold_num_codes_loss else None,
            )
            return out_s2s, out_lin, loss_val

        # Skip redundant DDP gradient all-reduce on intermediate microbatches via model.no_sync()
        with grad_sync_context(model, should_sync=(not distributed or is_sync_microbatch)):
            if scaler is not None:
                with autocast('cuda'):
                    out_seq2seq, out_linear, raw_loss = _forward_and_loss()
            else:
                out_seq2seq, out_linear, raw_loss = _forward_and_loss()

            if should_measure_grad_contrib and weighted_tensors:
                grad_contrib_report = measure_encoder_grad_contributions(
                    model,
                    weighted_tensors,
                    retain_graph=True,
                )

            losses.update(float(raw_loss.detach().item()), int(out_seq2seq.size(0)))

            if loss_debug_every > 0 and is_main_process and will_step and next_global_step % loss_debug_every == 0:
                debug_info = getattr(loss_fn.loss_fn_seq2seq, "last_debug", None)
                block2_start = loss_fn.loss_fn_seq2seq.block_size
                doubles_mask = gold_num_codes >= 2
                pred_tokens = out_seq2seq.argmax(dim=-1)
                block2_tokens = pred_tokens[:, block2_start:block2_start + loss_fn.loss_fn_seq2seq.block_size]
                pred_has2 = (block2_tokens != PAD_IDX).any(dim=1)
                pad_inside_block_mask = (block2_tokens[:, 1:] == PAD_IDX).any(dim=1)
                if doubles_mask.any():
                    block2_nonpad_rate = float(pred_has2[doubles_mask].float().mean().item())
                    pad_probs = torch.softmax(out_seq2seq[:, block2_start, :], dim=-1)[:, PAD_IDX]
                    pad_start_prob = float(pad_probs[doubles_mask].mean().item())
                    pad_probs_block2 = torch.softmax(out_seq2seq[:, block2_start:block2_start + loss_fn.loss_fn_seq2seq.block_size, :], dim=-1)[..., PAD_IDX]
                    p_pad_block2_mean_d = float(pad_probs_block2[doubles_mask].mean().item())
                    pad_inside_pred_has2 = float(pad_inside_block_mask[pred_has2].float().mean().item()) if pred_has2.any() else float("nan")
                    pad_inside_gold_has2 = float(pad_inside_block_mask[doubles_mask].float().mean().item())
                else:
                    block2_nonpad_rate = float("nan")
                    pad_start_prob = float("nan")
                    p_pad_block2_mean_d = float("nan")
                    pad_inside_pred_has2 = float("nan")
                    pad_inside_gold_has2 = float("nan")

                gate_target_pos = 1 + block2_start
                gate_target = targets_seq2seq[:, gate_target_pos]
                gate_target_pad_d = int(((gate_target == PAD_IDX) & doubles_mask).sum().item())
                gate_target_nonpad_d = int(((gate_target != PAD_IDX) & doubles_mask).sum().item())

                _log_loss_debug(
                    debug_info=debug_info,
                    gold_num_codes=gold_num_codes,
                    step=next_global_step,
                    extra_metrics={
                        "block2_nonpad_rate_d": f"{block2_nonpad_rate:.3f}",
                        "p_pad_block2_start_d": f"{pad_start_prob:.3f}",
                        "p_pad_block2_mean_d": f"{p_pad_block2_mean_d:.3f}",
                        "pad_inside_block|pred_has2": f"{pad_inside_pred_has2:.3f}",
                        "pad_inside_block|gold_has2": f"{pad_inside_gold_has2:.3f}",
                        "gate_target_pad_d": gate_target_pad_d,
                        "gate_target_nonpad_d": gate_target_nonpad_d,
                    },
                )
                _run_loss_nan_audit(
                    debug_info=debug_info,
                    gold_num_codes=gold_num_codes,
                    step=next_global_step,
                )

            # Backward pass. Divide by target_grad_accum_steps; partial windows are
            # rescaled cleanly by apply_grad_accum_step().
            loss = raw_loss / accum_window.target_grad_accum_steps
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        accum_window.record_microbatch(int(out_seq2seq.size(0)))
        did_optimizer_step = False
        if accum_window.is_ready or batch_idx == last_step:
            update_res = _flush_grad_window(is_partial=not accum_window.is_ready)
            did_optimizer_step = update_res.step_taken

            if did_optimizer_step and grad_contrib_report is not None and is_main_process:
                shares_str = " ".join(
                    f"{k}={v:.3f}(norm={grad_contrib_report['grad_norms'][k]:.4f})"
                    for k, v in grad_contrib_report["grad_shares"].items()
                )
                cos_val = grad_contrib_report.get("seq2seq_flat_cosine")
                cos_str = f" seq2seq_flat_cos={cos_val:.4f}" if cos_val is not None else ""
                tqdm.write(f"ENCODER_GRAD_CONTRIB step={current_step} {shares_str}{cos_str}")
                if save_dir is not None:
                    grad_log_metrics = {
                        **{f"enc_grad_norm_{k}": v for k, v in grad_contrib_report["grad_norms"].items()},
                        **{f"enc_grad_share_{k}": v for k, v in grad_contrib_report["grad_shares"].items()},
                    }
                    if cos_val is not None:
                        grad_log_metrics["enc_grad_seq2seq_flat_cos"] = cos_val
                    update_summary(
                        current_step,
                        metrics=grad_log_metrics,
                        filename=os.path.join(save_dir, "encoder_gradients.csv"),
                        log_wandb=log_wandb,
                    )

            if _distributed_stop_requested(device):
                if is_main_process:
                    tqdm.write(
                        f"Received {_REQUESTED_STOP_SIGNAL}; saving checkpoint at "
                        f"global_step={current_step}, global_micro_step={current_micro_step} and stopping."
                    )
                if curriculum and did_optimizer_step and eval_interval and current_step % eval_interval == 0:
                    curriculum.pending_eval = current_step
                _save_full_checkpoint(write_step_file=False)
                break

        elapsed = time.time() - end
        batch_time.update(elapsed)
        samples_per_sec.update(out_seq2seq.size(0) / max(elapsed, 1e-9))

        if is_main_process and did_optimizer_step and (current_step % log_interval == 0 or batch_idx == last_step):
            batches_remaining = last_step - batch_idx
            eta_seconds = batches_remaining * batch_time.avg
            eta_str = f"{int(eta_seconds // 60)}m{int(eta_seconds % 60):02d}s"
            current_lr = optimizer.param_groups[0]['lr']
            phase_name = _schedule_metrics(late_phase_state, current_micro_step)["phase_name"] if late_phase_state is not None else "base"
            comp_str = ""
            if component_averagers:
                comp_parts = [f"{k}={avg.avg:.4f}" for k, avg in component_averagers.items() if avg.count > 0]
                if comp_parts:
                    comp_str = " | " + " ".join(comp_parts)
            tqdm.write(f'[Epoch {epoch}] Optimizer step {current_step} | Micro step {current_micro_step} | '
                       f'Batch {sampler_cursor}/{epoch_batches} | '
                       f'Phase: {phase_name} | '
                       f'Loss: {losses.avg:.6f}{comp_str} | '
                       f'LR: {current_lr:.2e} | '
                       f'Batch time: {batch_time.avg:.2f}s (data: {batch_time_data.avg:.2f}s) | '
                       f'Samples/sec: {samples_per_sec.avg:.1f} | '
                       f'ETA: {eta_str}')
            if has_cuda:
                tqdm.write(f'  GPU Memory - Allocated: {torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB | '
                           f'Reserved: {torch.cuda.max_memory_reserved() / (1024 ** 3):.2f} GB')

        milestone = bool(did_optimizer_step and save_interval and current_step % save_interval == 0
                         and not save_each_epoch)
        if did_optimizer_step and eval_interval and current_step % eval_interval == 0 and data_loader_eval is not None:
            _run_validation()
            if curriculum and curriculum.pause:
                if milestone:
                    _save_full_checkpoint()
                break
        if milestone and current_step != total_steps:
            _save_full_checkpoint()

        end = time.time()
        if total_steps is not None and current_step >= total_steps:
            break

    if late_phase_state is not None:
        late_phase_state["committed_position"] = (epoch, sampler_cursor)

    if (curriculum and curriculum.pending and sampler_cursor == epoch_batches
            and not _stop_requested() and not curriculum.pause
            and (total_steps is None or current_step < total_steps)):
        # A deliberate fork can hold the old quota or replay the pending change.
        curriculum.snapshot_action = curriculum.pending
        curriculum.snapshot_step = current_step
        _save_full_checkpoint(write_step_file=False, filename="pre_transition.bin", next_epoch=True)
        curriculum.snapshot_action = ""
        curriculum.snapshot_step = 0
        curriculum.advance(current_step)
        if curriculum.accumulated:
            late_phase_state["grad_accum_steps"] = curriculum.config["late_accum"]
        _save_full_checkpoint(write_step_file=False, next_epoch=True)
        if is_main_process:
            tqdm.write(f"Applied curriculum transition: {curriculum.transitions[-1]}")
            if save_dir:
                atomic_write_json(curriculum.transitions, os.path.join(save_dir, "transitions.json"))

    # Persist per-language, per-source, and per-family repeat accounting from JointStratifiedBatchSampler.
    sampler_for_audit = (
        train_sampler
        if isinstance(train_sampler, JointStratifiedBatchSampler)
        else (active_batch_sampler if isinstance(active_batch_sampler, JointStratifiedBatchSampler) else None)
    )
    if (
        sampler_for_audit is not None
        and sampler_for_audit.last_audit_report is not None
        and save_dir is not None
        and is_main_process
    ):
        audit_data = sampler_for_audit.last_audit_report.to_dict()
        if sampler_for_audit.config.coverage_round and epoch % 50:
            audit_data.pop("family_repeat_counts", None)
        atomic_write_json(
            audit_data,
            os.path.join(save_dir, f"sampler_audit_epoch_{epoch}.json"),
        )

    return current_step, current_micro_step


@_no_grad_decorator
def evaluate(
        model: Any,
        data_loader: Any,
        loss_fn: Any,
        device: Any,
        log_interval: int = 100,
        disallow_pad_inside_block: bool = False,
        disallow_zero_at_block_start: bool = False,
        constrain_to_valid_pst2: bool = True,
        valid_pst2_decode_mode: str = 'trie',
        require_gold_num_codes: bool = False,
        compute_gating_metrics: bool = False,
        run_probe: bool = True,
        *,
        sync_distributed: bool = False,
        free_decoder: Any = None,
        eval_free_decoding: bool = False,
        eval_teacher_forced_diagnostics: bool = True,
        lookup: Any = None,
        no_signal_policy: Any = None,
        known_languages: Sequence[str] | None = None,
        code_width: int | None = None,
        slot_capacity: int | None = None,
        is_full_validation: bool = True,
        panel: FrozenValidationPanel | None = None,
        return_full_dict: bool = False,
    ):
    """Evaluate model with true cross-rank aggregation, real flat-head logits,
    explicit ``teacher_forced_*`` diagnostics, and optional free-decoding primary metrics.

    Preserves the 8-tuple legacy return value when ``return_full_dict=False``.
    """
    rank, world_size = _get_rank_and_world()
    use_dist_sync = bool(sync_distributed and _is_dist_initialized() and world_size > 1)

    dataset = data_loader.dataset
    formatter = getattr(dataset, "formatter", None)
    map_code_label = getattr(dataset, "map_code_label", None)
    index_to_code = (
        {int(idx): str(code) for code, idx in map_code_label.items()}
        if isinstance(map_code_label, Mapping)
        else None
    )
    total_dataset_size = len(dataset) if hasattr(dataset, "__len__") else None
    uses_dist_sampler = bool(
        use_dist_sync
        and getattr(data_loader, "sampler", None) is not None
        and getattr(data_loader.sampler, "num_replicas", 1) > 1
    )

    # Build common ordered language keys across all ranks (C3)
    local_langs = list(known_languages) if known_languages is not None else _collect_dataset_known_languages(dataset)
    ordered_languages = _sync_known_languages_across_ranks(local_langs) if use_dist_sync else sorted(set(local_langs))

    nb_blocks = int(slot_capacity or getattr(getattr(loss_fn, "loss_fn_seq2seq", None), "nb_blocks", 5))
    block_size = int(code_width or getattr(getattr(loss_fn, "loss_fn_seq2seq", None), "block_size", 9))

    loss_acc = DistributedMetricAccumulator(
        lookup=lookup,
        code_width=block_size,
        slot_capacity=nb_blocks,
        known_languages=ordered_languages,
    )
    flat_head_acc = FlatHeadMetricAccumulator(
        threshold=0.5,
        code_labels=index_to_code,
    )
    tf_diag_acc = TeacherForcedDiagnosticAccumulator()

    # Exact numerator/denominator counters for cross-rank aggregation
    loss_total_sum = 0.0
    loss_linear_sum = 0.0
    loss_seq2seq_sum = 0.0
    loss_denom = 0

    seq_correct_sum = 0.0
    token_correct_sum = 0.0
    legacy_flat_correct_sum = 0.0
    acc_denom = 0

    gating_tp = 0
    gating_fp = 0
    gating_fn = 0
    gating_tn = 0
    gate_gold1_fp = 0
    gate_gold1_total = 0
    gate_gold2_tp = 0
    gate_gold2_total = 0
    block2_nonpad_sum = 0.0
    block2_nonpad_denom = 0
    block2_pad_start_sum = 0.0
    block2_pad_start_denom = 0

    # Per-language additive numerators/denominators over common ordered keys
    lang_seq_sum: dict[str, float] = {lg: 0.0 for lg in ordered_languages}
    lang_tok_sum: dict[str, float] = {lg: 0.0 for lg in ordered_languages}
    lang_count: dict[str, int] = {lg: 0 for lg in ordered_languages}
    gate_lang_confusion: dict[str, dict[str, int]] = {
        lg: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for lg in ordered_languages
    }

    valid_block_token_ids = (
        _build_valid_block_token_ids_from_dataset(dataset)
        if constrain_to_valid_pst2 and valid_pst2_decode_mode == 'trie'
        else None
    )

    is_pst2_mixer_loss = bool(_HAS_TORCH and isinstance(loss_fn, PST2MixerLoss))
    unwrapped_model = getattr(model, "module", model)
    has_aux_heads = bool(
        getattr(unwrapped_model, "abstention_head", None) is not None
        or getattr(unwrapped_model, "count_head", None) is not None
    )

    free_decode_batches: list[dict[str, Any]] = []
    if panel is not None:
        if panel.total_pool_size != len(dataset) or len(set(panel.indices)) != panel.panel_size:
            raise ValueError("Frozen panel does not match the validation dataset")
        # Keep the parent dataset above for formatting and label metadata.
        subset = torch.utils.data.Subset(dataset, panel.indices)
        shard = (torch.utils.data.DistributedSampler(subset, shuffle=False)
                 if use_dist_sync else None)
        data_loader = torch.utils.data.DataLoader(
            subset, batch_size=data_loader.batch_size or 32, sampler=shard,
            collate_fn=data_loader.collate_fn, generator=torch.Generator().manual_seed(panel.seed),
        )
        total_dataset_size = len(subset)
        uses_dist_sampler = use_dist_sync
    if use_dist_sync and eval_free_decoding and (
        not uses_dist_sampler or data_loader.sampler.num_replicas != world_size
        or data_loader.sampler.rank != rank or getattr(data_loader.sampler, "shuffle", False)
    ):
        raise ValueError("Distributed evaluation needs one unshuffled shard per rank")
    lang_flat = Counter()
    lang_flat_n = Counter()
    samples_seen = 0

    with preserve_model_training_mode(model):
        with synchronized_evaluation_work(use_dist_sync):
            if hasattr(dataset, "frame") and "pst2_2" in dataset.frame.columns and rank == 0:
                first_batch_size = getattr(data_loader, "batch_size", 32) or 32
                raw_vals = dataset.frame["pst2_2"].head(first_batch_size)
                cleaned_vals = raw_vals.map(clean_target_value)
                raw_counts = Counter("none" if v is None else ("float_nan" if isinstance(v, float) else "str") for v in raw_vals.tolist())
                cleaned_counts = Counter("none" if v is None else "str" for v in cleaned_vals.tolist())
                tqdm.write(f"  Eval PST2_2 first-batch dist raw={dict(raw_counts)} cleaned={dict(cleaned_counts)}")
                if any(isinstance(v, str) and v.lower() == "nan" for v in cleaned_vals.tolist()):
                    raise AssertionError("cleaned pst2_2 contains literal 'nan' string")

            for batch_idx, batch in enumerate(data_loader):
                bs = int(batch["input_ids"].size(0))
                valid_mask_list = compute_distributed_valid_mask(
                    bs,
                    samples_seen_before_batch=samples_seen,
                    rank=rank,
                    world_size=world_size if uses_dist_sampler else 1,
                    total_dataset_size=total_dataset_size if uses_dist_sampler else None,
                    explicit_valid_mask=batch.get("valid_mask"),
                )
                samples_seen += bs

                if panel is not None:
                    ids = batch.get("record_id", batch.get("row_id"))
                    if ids is None or len(ids) != bs:
                        raise ValueError("Missing frozen panel row identities")
                    if torch.is_tensor(ids):
                        ids = ids.tolist()
                    for i, valid in enumerate(valid_mask_list):
                        pos = (samples_seen - bs + i) * (world_size if use_dist_sync else 1)
                        pos += rank if use_dist_sync else 0
                        if valid and str(ids[i]) != panel.row_ids[pos]:
                            raise ValueError(f"Frozen panel identity mismatch at position {pos}")

                valid_indices = [i for i, flag in enumerate(valid_mask_list) if flag]
                n_valid = len(valid_indices)
                if n_valid == 0:
                    continue

                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                targets_seq2seq = batch['targets_seq2seq'].to(device, non_blocking=True)
                targets_linear = batch['targets_linear'].to(device, non_blocking=True)
                gold_num_codes = batch.get('gold_num_codes')
                if gold_num_codes is not None:
                    gold_num_codes = gold_num_codes.to(device, non_blocking=True)
                elif require_gold_num_codes:
                    raise ValueError("gold_num_codes is required for evaluate(), but was not found in the batch.")
                occ_loss_mask = batch.get("occupational_loss_mask")
                if occ_loss_mask is not None and torch.is_tensor(occ_loss_mask):
                    occ_loss_mask = occ_loss_mask.to(device, non_blocking=True)
                abstention_target = batch.get("abstention_target")
                if abstention_target is not None and torch.is_tensor(abstention_target):
                    abstention_target = abstention_target.to(device, non_blocking=True)

                target_seq2seq_input = targets_seq2seq[:, :-1]
                target_mask, target_padding_mask = create_mask(target_seq2seq_input, PAD_IDX, device)

                if has_aux_heads and is_pst2_mixer_loss:
                    out_seq2seq, out_linear, aux = unwrapped_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        target=target_seq2seq_input,
                        target_mask=target_mask,
                        target_padding_mask=target_padding_mask,
                        return_aux=True,
                    )
                else:
                    out_seq2seq, out_linear = unwrapped_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        target=target_seq2seq_input,
                        target_mask=target_mask,
                        target_padding_mask=target_padding_mask,
                    )
                    aux = {}

                # Slice to valid (non-padded) rows for exact loss & metric accounting
                valid_idx_t = torch.tensor(valid_indices, device=device, dtype=torch.long)
                v_out_s2s = out_seq2seq.index_select(0, valid_idx_t)
                v_out_lin = out_linear.index_select(0, valid_idx_t)
                v_tgt_s2s = targets_seq2seq.index_select(0, valid_idx_t)
                v_tgt_lin = targets_linear.index_select(0, valid_idx_t)
                v_gold_n = gold_num_codes.index_select(0, valid_idx_t) if gold_num_codes is not None else None
                v_occ_mask = occ_loss_mask.index_select(0, valid_idx_t) if occ_loss_mask is not None else None
                v_abs_tgt = abstention_target.index_select(0, valid_idx_t) if abstention_target is not None else None
                v_count_logits = (
                    aux["count_logits"].index_select(0, valid_idx_t)
                    if aux.get("count_logits") is not None
                    else None
                )
                v_abs_logits = (
                    aux["abstention_logits"].index_select(0, valid_idx_t)
                    if aux.get("abstention_logits") is not None
                    else None
                )

                if is_pst2_mixer_loss:
                    loss_val, comp_info = loss_fn(
                        out_seq2seq=v_out_s2s,
                        out_linear=v_out_lin,
                        target_seq2seq=v_tgt_s2s,
                        target_linear=v_tgt_lin,
                        gold_num_codes=v_gold_n,
                        occupational_loss_mask=v_occ_mask,
                        count_logits=v_count_logits,
                        abstention_logits=v_abs_logits,
                        abstention_target=v_abs_tgt,
                        return_components=True,
                    )
                    l_total = float(loss_val.item())
                    l_lin = float(comp_info["flat"])
                    l_s2s = float(comp_info["seq2seq"])
                else:
                    loss_val = loss_fn(
                        out_seq2seq=v_out_s2s,
                        out_linear=v_out_lin,
                        target_seq2seq=v_tgt_s2s,
                        target_linear=v_tgt_lin,
                        gold_num_codes=v_gold_n,
                    )
                    l_total = float(loss_val.item())
                    l_lin = float(loss_fn.loss_fn_linear(v_out_lin, v_tgt_lin).item())
                    l_s2s = float(loss_fn.loss_fn_seq2seq(v_out_s2s, v_tgt_s2s, gold_num_codes=v_gold_n).item())

                loss_total_sum += l_total * n_valid
                loss_linear_sum += l_lin * n_valid
                loss_seq2seq_sum += l_s2s * n_valid
                loss_denom += n_valid
                loss_acc.update_loss("val_loss", l_total, n_valid, is_mean=True)
                loss_acc.update_loss("val_loss_linear", l_lin, n_valid, is_mean=True)
                loss_acc.update_loss("val_loss_seq2seq", l_s2s, n_valid, is_mean=True)

                # Real flat-head logits evaluation (C1)
                flat_valid_mask = (
                    v_occ_mask.detach().cpu().tolist()
                    if v_occ_mask is not None
                    else [True] * n_valid
                )
                flat_head_acc.update(
                    v_out_lin,
                    v_tgt_lin,
                    valid_mask=flat_valid_mask,
                    code_labels=index_to_code,
                )

                # Match inference: PAD at a block boundary ends the sequence.
                # Never use the gold count to truncate predictions. Internal
                # PAD and duplicate blocks before STOP remain errors.
                metric_output = v_out_s2s
                metric_args = {}
                if is_pst2_mixer_loss:
                    blocks = v_out_s2s[:, :nb_blocks * block_size].argmax(-1).reshape(
                        n_valid, nb_blocks, block_size)
                    stopped = (blocks[:, :, 0] == PAD_IDX).long().cumsum(1) > 0
                    metric_output = blocks.masked_fill(stopped.unsqueeze(-1), PAD_IDX).flatten(1).cpu()
                    metric_args = dict(strict=True, valid_mask=flat_valid_mask)
                metric_target = v_tgt_s2s[:, 1:].cpu()
                # Explicitly named teacher_forced_* diagnostics (C1)
                if eval_teacher_forced_diagnostics:
                    tf_diag_acc.update(
                        metric_output,
                        metric_target,
                        pad_idx=PAD_IDX,
                        nb_blocks=nb_blocks,
                        block_size=block_size,
                        valid_mask=flat_valid_mask,
                        has_bos=False,
                        include_legacy_first2_diagnostic=True,
                    )

                seq_acc, token_acc = order_invariant_accuracy(
                    output=metric_output,
                    target=metric_target,
                    pad_idx=PAD_IDX,
                    nb_blocks=nb_blocks,
                    block_size=block_size,
                    **metric_args,
                )
                n_scored = sum(flat_valid_mask) if is_pst2_mixer_loss else n_valid
                seq_correct_sum += float(seq_acc) * n_scored
                token_correct_sum += float(token_acc) * n_scored
                acc_denom += n_valid

                if v_gold_n is not None:
                    pred_tokens = metric_output.to(v_gold_n.device) if is_pst2_mixer_loss else v_out_s2s.argmax(dim=-1)
                    block2_start = block_size
                    block2_end = block2_start + block_size
                    pred_block2_tokens = pred_tokens[:, block2_start:block2_end]
                    pred_block2_nonpad = (pred_block2_tokens != PAD_IDX).any(dim=1)
                    gold_has2 = v_gold_n >= 2
                    n_gold2 = int(gold_has2.sum().item())
                    if n_gold2 > 0:
                        block2_nonpad_sum += float(pred_block2_nonpad[gold_has2].float().sum().item())
                        block2_nonpad_denom += n_gold2
                        block2_pad_start = pred_tokens[:, block2_start] == PAD_IDX
                        block2_pad_start_sum += float(block2_pad_start[gold_has2].float().sum().item())
                        block2_pad_start_denom += n_gold2

                    gate_gold1_total += int((v_gold_n == 1).sum().item())
                    gate_gold1_fp += int((pred_block2_nonpad & (v_gold_n == 1)).sum().item())
                    gate_gold2_total += n_gold2
                    gate_gold2_tp += int((pred_block2_nonpad & gold_has2).sum().item())

                langs = batch.get('lang', None)
                if langs is not None:
                    valid_langs = [str(langs[i]) for i in valid_indices]
                    flat_correct = ((v_out_lin >= 0) == (v_tgt_lin >= .5)).all(dim=1).tolist()
                    for local_i, lang in enumerate(valid_langs):
                        if is_pst2_mixer_loss and not flat_valid_mask[local_i]:
                            continue
                        if flat_valid_mask[local_i]:
                            lang_flat[lang] += int(flat_correct[local_i])
                            lang_flat_n[lang] += 1
                        if lang not in lang_count:
                            lang_seq_sum[lang] = 0.0
                            lang_tok_sum[lang] = 0.0
                            lang_count[lang] = 0
                            gate_lang_confusion[lang] = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
                        sample_seq_acc, sample_token_acc = order_invariant_accuracy(
                            output=metric_output[local_i:local_i+1],
                            target=metric_target[local_i:local_i+1],
                            pad_idx=PAD_IDX,
                            nb_blocks=nb_blocks,
                            block_size=block_size,
                            strict=is_pst2_mixer_loss,
                        )
                        lang_seq_sum[lang] += float(sample_seq_acc)
                        lang_tok_sum[lang] += float(sample_token_acc)
                        lang_count[lang] += 1

                        if v_gold_n is not None:
                            gold_has2_lang = bool(v_gold_n[local_i].item() >= 2)
                            pred_has2_lang = bool(pred_block2_nonpad[local_i].item())
                            if pred_has2_lang and gold_has2_lang:
                                gate_lang_confusion[lang]["tp"] += 1
                            elif pred_has2_lang and not gold_has2_lang:
                                gate_lang_confusion[lang]["fp"] += 1
                            elif (not pred_has2_lang) and gold_has2_lang:
                                gate_lang_confusion[lang]["fn"] += 1
                            else:
                                gate_lang_confusion[lang]["tn"] += 1

                # Teacher-forced argmax can contain PAD inside an unfinished code.
                # Free-decoding runs already have the actual flat head counts.
                if eval_free_decoding:
                    legacy_flat_correct_sum = 100.0 * flat_head_acc.exact_matches
                elif formatter is not None and map_code_label is not None:
                    use_within_block_sep = bool(getattr(formatter, 'within_block_sep', None))
                    pred_with_bos = torch.cat(
                        [
                            torch.full((v_out_s2s.size(0), 1), BOS_IDX, device=v_out_s2s.device, dtype=torch.long),
                            v_out_s2s.argmax(dim=-1),
                        ],
                        dim=1,
                    )
                    acc_flat = _flat_accuracy_from_seq2seq(
                        pred_with_bos,
                        v_tgt_s2s,
                        formatter,
                        map_code_label,
                        use_within_block_sep,
                    )
                    legacy_flat_correct_sum += float(acc_flat) * n_valid
                elif accuracy_score is not None:
                    preds_linear = (torch.sigmoid(v_out_lin) > 0.5).float().cpu()
                    acc_flat = accuracy_score(preds_linear, v_tgt_lin.cpu()) * 100.0
                    legacy_flat_correct_sum += float(acc_flat) * n_valid

                if compute_gating_metrics:
                    if formatter is None:
                        raise ValueError("compute_gating_metrics=True requires dataset.formatter to be present.")
                    if v_gold_n is None:
                        raise ValueError("compute_gating_metrics=True requires gold_num_codes in the batch.")
                    decode_max_num_codes = min(2, formatter.max_num_codes)
                    zero_idx = formatter.map_char_idx.get('0') if hasattr(formatter, "map_char_idx") else None
                    outputs = mixer_greedy_decode(
                        model=unwrapped_model,
                        descr=input_ids.index_select(0, valid_idx_t),
                        input_attention_mask=attention_mask.index_select(0, valid_idx_t),
                        device=device,
                        max_len=formatter.max_seq_len,
                        start_symbol=BOS_IDX,
                        pad_idx=PAD_IDX,
                        block_size=formatter.block_size,
                        max_num_codes=decode_max_num_codes,
                        disallow_pad_inside_block=disallow_pad_inside_block,
                        disallow_zero_at_block_start=disallow_zero_at_block_start,
                        zero_idx=zero_idx,
                        constrain_to_valid_blocks=bool(valid_block_token_ids),
                        valid_block_token_ids=valid_block_token_ids,
                    )
                    preds_seq = outputs[0].cpu().numpy()
                    block2_start_g = 1 + formatter.block_size
                    block2_tokens_g = preds_seq[:, block2_start_g:block2_start_g + formatter.block_size]
                    pred_has2 = (block2_tokens_g != PAD_IDX).any(axis=1)
                    gold_has2_np = (v_gold_n >= 2).detach().cpu().numpy()
                    gating_tp += int((pred_has2 & gold_has2_np).sum())
                    gating_fn += int((~pred_has2 & gold_has2_np).sum())
                    gating_fp += int((pred_has2 & ~gold_has2_np).sum())
                    gating_tn += int((~pred_has2 & ~gold_has2_np).sum())

                if eval_free_decoding and free_decoder is not None:
                    # Retain lightweight CPU batch reference with exact valid_mask for free decoding
                    fd_batch = dict(batch)
                    fd_batch["valid_mask"] = valid_mask_list
                    if "true_codes" not in fd_batch and formatter is not None:
                        use_sep = bool(getattr(formatter, "within_block_sep", None))
                        fd_batch["true_codes"] = [
                            tuple(
                                formatter.parse_pred_codes(targets_seq2seq[i].detach().cpu().numpy())
                                if hasattr(formatter, "parse_pred_codes")
                                else _extract_normalized_blocks_from_seq(
                                    targets_seq2seq[i].detach().cpu().numpy(),
                                    formatter,
                                    map_code_label or {},
                                    use_sep,
                                )
                            )
                            for i in range(bs)
                        ]
                    free_decode_batches.append(fd_batch)

                if os.getenv("LOSS_DIAGNOSTICS") == "1" and v_gold_n is not None and rank == 0:
                    output_path = os.getenv("LOSS_DIAGNOSTICS_PATH", "loss_debug_report.md")
                    _run_loss_controlled_experiment(
                        loss_fn_seq2seq=loss_fn.loss_fn_seq2seq,
                        out_seq2seq=v_out_s2s,
                        targets_seq2seq=v_tgt_s2s,
                        gold_num_codes=v_gold_n,
                        output_path=output_path,
                    )

                if batch_idx % log_interval == 0 and rank == 0:
                    cur_loss = loss_total_sum / max(1, loss_denom)
                    cur_seq = seq_correct_sum / max(1, acc_denom)
                    cur_tok = token_correct_sum / max(1, acc_denom)
                    flat_denom = flat_head_acc.total_valid if eval_free_decoding else acc_denom
                    cur_flat = legacy_flat_correct_sum / max(1, flat_denom)
                    tqdm.write(f'  Eval Batch {batch_idx + 1}/{len(data_loader)} | '
                               f'Seq Acc: {cur_seq:.2f}% | '
                               f'Token Acc: {cur_tok:.2f}% | '
                               f'Flat Acc: {cur_flat:.2f}% | '
                               f'Val Loss: {cur_loss:.6f}')

        # True cross-rank reduction of ALL numerators & denominators BEFORE ratios (C3)
        if use_dist_sync:
            scalar_vec = torch.tensor(
                [
                    loss_total_sum,
                    loss_linear_sum,
                    loss_seq2seq_sum,
                    float(loss_denom),
                    seq_correct_sum,
                    token_correct_sum,
                    legacy_flat_correct_sum,
                    float(acc_denom),
                    float(gating_tp),
                    float(gating_fp),
                    float(gating_fn),
                    float(gating_tn),
                    float(gate_gold1_fp),
                    float(gate_gold1_total),
                    float(gate_gold2_tp),
                    float(gate_gold2_total),
                    block2_nonpad_sum,
                    float(block2_nonpad_denom),
                    block2_pad_start_sum,
                    float(block2_pad_start_denom),
                ],
                device=device,
                dtype=torch.float64,
            )
            dist.all_reduce(scalar_vec, op=dist.ReduceOp.SUM)
            (
                loss_total_sum,
                loss_linear_sum,
                loss_seq2seq_sum,
                loss_denom_f,
                seq_correct_sum,
                token_correct_sum,
                legacy_flat_correct_sum,
                acc_denom_f,
                gating_tp_f,
                gating_fp_f,
                gating_fn_f,
                gating_tn_f,
                gate_gold1_fp_f,
                gate_gold1_total_f,
                gate_gold2_tp_f,
                gate_gold2_total_f,
                block2_nonpad_sum,
                block2_nonpad_denom_f,
                block2_pad_start_sum,
                block2_pad_start_denom_f,
            ) = scalar_vec.tolist()
            loss_denom = int(round(loss_denom_f))
            acc_denom = int(round(acc_denom_f))
            gating_tp = int(round(gating_tp_f))
            gating_fp = int(round(gating_fp_f))
            gating_fn = int(round(gating_fn_f))
            gating_tn = int(round(gating_tn_f))
            gate_gold1_fp = int(round(gate_gold1_fp_f))
            gate_gold1_total = int(round(gate_gold1_total_f))
            gate_gold2_tp = int(round(gate_gold2_tp_f))
            gate_gold2_total = int(round(gate_gold2_total_f))
            block2_nonpad_denom = int(round(block2_nonpad_denom_f))
            block2_pad_start_denom = int(round(block2_pad_start_denom_f))

            # Common ordered language keys across all ranks (including zeros for absent langs!)
            all_lang_keys = _sync_known_languages_across_ranks(list(lang_count.keys()))
            if all_lang_keys:
                lang_tensor = torch.tensor(
                    [
                        [
                            float(lang_seq_sum.get(lg, 0.0)),
                            float(lang_tok_sum.get(lg, 0.0)),
                            float(lang_count.get(lg, 0)),
                            float(lang_flat[lg]),
                            float(lang_flat_n[lg]),
                            float(gate_lang_confusion.get(lg, {}).get("tp", 0)),
                            float(gate_lang_confusion.get(lg, {}).get("fp", 0)),
                            float(gate_lang_confusion.get(lg, {}).get("fn", 0)),
                            float(gate_lang_confusion.get(lg, {}).get("tn", 0)),
                        ]
                        for lg in all_lang_keys
                    ],
                    device=device,
                    dtype=torch.float64,
                )
                dist.all_reduce(lang_tensor, op=dist.ReduceOp.SUM)
                reduced_rows = lang_tensor.tolist()
                lang_seq_sum = {lg: reduced_rows[i][0] for i, lg in enumerate(all_lang_keys)}
                lang_tok_sum = {lg: reduced_rows[i][1] for i, lg in enumerate(all_lang_keys)}
                lang_count = {lg: int(round(reduced_rows[i][2])) for i, lg in enumerate(all_lang_keys)}
                lang_flat = Counter({lg: int(row[3]) for lg, row in zip(all_lang_keys, reduced_rows)})
                lang_flat_n = Counter({lg: int(row[4]) for lg, row in zip(all_lang_keys, reduced_rows)})
                gate_lang_confusion = {
                    lg: {
                        "tp": int(round(reduced_rows[i][5])),
                        "fp": int(round(reduced_rows[i][6])),
                        "fn": int(round(reduced_rows[i][7])),
                        "tn": int(round(reduced_rows[i][8])),
                    }
                    for i, lg in enumerate(all_lang_keys)
                }

            flat_head_acc = flat_head_acc.sync_distributed()
            if eval_teacher_forced_diagnostics:
                tf_diag_acc = tf_diag_acc.sync_distributed()

        if panel is not None and acc_denom != panel.panel_size:
            raise ValueError(f"Scored {acc_denom} rows for panel of {panel.panel_size}")
        # Optional free-decoding primary validation pass (C1/C4)
        free_decode_report: EvaluationReport | None = None
        if eval_free_decoding and free_decoder is not None:
            free_decode_report = run_free_decoding_evaluation(
                batches=free_decode_batches,
                decoder=free_decoder,
                model=unwrapped_model,
                device=device,
                no_signal_policy=no_signal_policy,
                lookup=lookup,
                code_width=block_size,
                slot_capacity=nb_blocks,
                known_languages=ordered_languages,
                flat_head_code_labels=index_to_code,
                sync_distributed=use_dist_sync,
                is_full_validation=is_full_validation,
                panel=panel,
            )

            if free_decode_report.metrics["overall"]["support"] != acc_denom:
                raise ValueError("Inconsistent free-decoded and teacher-forced row counts")
            if (uses_dist_sampler or (not use_dist_sync and total_dataset_size is not None and is_full_validation)) and acc_denom != total_dataset_size:
                raise ValueError("Validation shard coverage mismatch")
        if run_probe and panel is None and rank == 0:
            _run_pst2_eval_probe(
                model=model,
                data_loader=data_loader,
                device=device,
                sample_size=200,
                seed=42,
                disallow_pad_inside_block=disallow_pad_inside_block,
                disallow_zero_at_block_start=disallow_zero_at_block_start,
                constrain_to_valid_pst2=constrain_to_valid_pst2,
                valid_pst2_decode_mode=valid_pst2_decode_mode,
            )

    eval_loss_avg = loss_total_sum / max(1, loss_denom)
    eval_loss_linear_avg = loss_linear_sum / max(1, loss_denom)
    eval_loss_seq2seq_avg = loss_seq2seq_sum / max(1, loss_denom)
    seq_denom = flat_head_acc.total_valid if is_pst2_mixer_loss else acc_denom
    eval_seq_acc_avg = seq_correct_sum / max(1, seq_denom)
    eval_token_acc_avg = token_correct_sum / max(1, seq_denom)
    eval_flat_acc_avg = (100.0 * flat_head_acc.exact_matches / max(1, flat_head_acc.total_valid)
                         if eval_free_decoding else legacy_flat_correct_sum / max(1, acc_denom))

    precision = gating_tp / (gating_tp + gating_fp) if (gating_tp + gating_fp) else 0.0
    recall = gating_tp / (gating_tp + gating_fn) if (gating_tp + gating_fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    gating_metrics = {
        "gating_precision": precision,
        "gating_recall": recall,
        "gating_f1": f1,
        "gating_tp": gating_tp,
        "gating_fp": gating_fp,
        "gating_fn": gating_fn,
        "gating_tn": gating_tn,
    } if compute_gating_metrics else None

    lang_metrics: dict[str, Any] = {}
    flat_n = sum(lang_flat_n.values())
    lang_metrics["flat_exact_overall"] = sum(lang_flat.values()) / flat_n if flat_n else None
    lang_metrics["teacher_forced_overall"] = eval_seq_acc_avg / 100 if acc_denom else None
    for lang in sorted(lang_count.keys()):
        cnt = lang_count[lang]
        lang_metrics[f'seq_acc_{lang}'] = (lang_seq_sum[lang] / cnt) if cnt > 0 else 0.0
        lang_metrics[f'token_acc_{lang}'] = (lang_tok_sum[lang] / cnt) if cnt > 0 else 0.0
        lang_metrics[f'count_{lang}'] = cnt
        lang_metrics[f'flat_support_{lang}'] = lang_flat_n[lang]
        lang_metrics[f'flat_exact_{lang}'] = lang_flat[lang] / lang_flat_n[lang] if lang_flat_n[lang] else None

    if block2_nonpad_denom > 0:
        lang_metrics["block2_nonpad_rate_gold2"] = block2_nonpad_sum / block2_nonpad_denom
    if block2_pad_start_denom > 0:
        lang_metrics["block2_pad_start_rate_gold2"] = block2_pad_start_sum / block2_pad_start_denom
    if gate_gold1_total > 0:
        lang_metrics["gate_fp_rate_gold1"] = gate_gold1_fp / gate_gold1_total
    if gate_gold2_total > 0:
        lang_metrics["gate_recall_gold2"] = gate_gold2_tp / gate_gold2_total

    for lang, conf in sorted(gate_lang_confusion.items()):
        tp = conf["tp"]
        fp = conf["fp"]
        fn = conf["fn"]
        precision_lang = tp / (tp + fp) if (tp + fp) else 0.0
        recall_lang = tp / (tp + fn) if (tp + fn) else 0.0
        f1_lang = 2 * precision_lang * recall_lang / (precision_lang + recall_lang) if (precision_lang + recall_lang) else 0.0
        lang_metrics[f"gate_precision_{lang}"] = precision_lang
        lang_metrics[f"gate_recall_{lang}"] = recall_lang
        lang_metrics[f"gate_f1_{lang}"] = f1_lang

    if return_full_dict:
        extra_metrics: dict[str, Any] = {}
        flat_summary = flat_head_acc.compute()
        for k, v in flat_summary.items():
            if isinstance(v, (int, float)):
                extra_metrics[k] = v
        if eval_teacher_forced_diagnostics:
            tf_summary = tf_diag_acc.compute()
            for k, v in tf_summary.items():
                if isinstance(v, (int, float)):
                    extra_metrics[k] = v
        if free_decode_report is not None:
            for k, v in free_decode_report.flat_summary().items():
                if isinstance(v, (int, float)):
                    extra_metrics[k] = v
        return {
            "val_loss": eval_loss_avg,
            "val_loss_linear": eval_loss_linear_avg,
            "val_loss_seq2seq": eval_loss_seq2seq_avg,
            "seq_acc": eval_seq_acc_avg,
            "token_acc": eval_token_acc_avg,
            "flat_acc": eval_flat_acc_avg,
            "gating_metrics": gating_metrics,
            "lang_metrics": lang_metrics,
            "extra_metrics": extra_metrics,
            "free_decode_report": free_decode_report,
        }

    return (
        eval_loss_avg,
        eval_loss_linear_avg,
        eval_loss_seq2seq_avg,
        eval_seq_acc_avg,
        eval_token_acc_avg,
        eval_flat_acc_avg,
        gating_metrics,
        lang_metrics,
    )


@dataclass
class _PST2ProbeRow:
    index: int
    occ1: str
    pst2_1: str
    pst2_2: str
    gold2_norm: str
    gold2_in_key: bool
    pred_block1_tokens: list[int]
    pred_block2_tokens: list[int]
    pred_block1_raw: str
    pred_block2_raw: str
    pred_block1_norm: str
    pred_block2_norm: str
    pred_block1_in_key: bool
    pred_block2_in_key: bool
    formatted_pred: str
    split_pred: list[str] | str
    block2_nonpad: bool


def _pst2_value_present(value: str | None) -> bool:
    normalized = clean_target_value(value)
    return normalized not in {None, '?'}


def _truncate_text(value: str | None, limit: int = 120) -> str:
    if value is None:
        return "None"
    text = str(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _print_debug_double_startup(info: dict | None) -> None:
    details = info or {}
    drop_bad_labels = details.get("drop_bad_labels", False)
    use_within_block_sep = details.get("use_within_block_sep", False)
    print(
        "DEBUG_DBL_AUDIT_STARTUP "
        "pst2_2_missing_detection=(_pst2_value_present: None/float->missing; "
        "strings lower() vs {'', ' ', '?', 'nan', 'none', 'null'}). "
        "prepare_target_cols replaces {' ', 'nan', 'NaN', 'NAN', 'none', 'None', 'null', 'NULL'} with None; "
        "first target col fills missing with '?'. "
        "_get_gold_num_codes strips() and treats '', ' ', '?' as missing. "
        f"use_within_block_sep={use_within_block_sep} "
        f"drop_bad_labels={drop_bad_labels} (drops entire rows failing formatter; does not surgically remove block2)."
    )


def _debug_double_audit_batch(
        batch: dict,
        dataset,
        *,
        step: int,
        optimizer_step: int,
        min_double_ratio: float,
        min_double_steps: int,
        debug_samples: int,
        debug_assert_min_ratio: float | None,
        ) -> None:
    raw_pst2_2 = batch.get("raw_pst2_2")
    serialized_targets = batch.get("serialized_target")
    if raw_pst2_2 is None or serialized_targets is None:
        logged = getattr(_debug_double_audit_batch, "_logged_missing", False)
        if not logged:
            print(
                "DEBUG_DBL_AUDIT_MISSING "
                "raw_pst2_2/serialized_target not found in batch; "
                "enable dataset.debug_double_audit to include raw fields."
            )
            _debug_double_audit_batch._logged_missing = True
        return

    raw_pst2_1 = batch.get("raw_pst2_1")
    raw_occ1 = batch.get("raw_occ1", batch.get("occ1"))
    langs = batch.get("lang", batch.get("raw_lang"))

    sep_value = getattr(getattr(dataset, "formatter", None), "sep_value", "&")
    max_num_codes = getattr(getattr(dataset, "formatter", None), "max_num_codes", None)
    if max_num_codes is None:
        max_num_codes = len(getattr(dataset, "target_cols", []) or [])

    gold_num_codes = batch.get("gold_num_codes")
    if gold_num_codes is not None and torch.is_tensor(gold_num_codes):
        gold_num_codes_list = gold_num_codes.cpu().tolist()
    else:
        gold_num_codes_list = None

    batch_size = len(serialized_targets)
    has2_raw = []
    has2_serial = []
    gold_ge2 = []
    gold_num_codes_est = []

    for idx in range(batch_size):
        raw_val = raw_pst2_2[idx]
        has2_raw_val = _pst2_value_present(raw_val)
        has2_raw.append(has2_raw_val)

        serialized = serialized_targets[idx]
        if serialized is None or sep_value == "":
            sep_count = 0
        else:
            sep_count = str(serialized).count(sep_value)
        has2_serial_val = sep_count >= 1
        has2_serial.append(has2_serial_val)
        if serialized is None:
            gold_num_codes_est.append(0)
        else:
            gold_num_codes_est.append(min(1 + sep_count, max_num_codes))

        if gold_num_codes_list is not None:
            gold_ge2.append(gold_num_codes_list[idx] >= 2)

    if gold_num_codes_list is None:
        gold_num_codes_list = gold_num_codes_est
        gold_ge2 = [val >= 2 for val in gold_num_codes_list]

    raw_count = sum(has2_raw)
    serial_count = sum(has2_serial)
    gold_count = sum(gold_ge2)

    observed_raw_ratio = raw_count / max(1, batch_size)
    observed_serial_ratio = serial_count / max(1, batch_size)
    observed_gold_ratio = gold_count / max(1, batch_size)

    lang_counts = Counter(langs) if langs is not None else {}
    print(
        "DEBUG_DBL_AUDIT "
        f"step={step} opt_step={optimizer_step} "
        f"has2_raw={observed_raw_ratio:.3f} "
        f"has2_ser={observed_serial_ratio:.3f} "
        f"gold2={observed_gold_ratio:.3f} "
        f"min_double_ratio={min_double_ratio:.3f} "
        f"lang_counts={dict(lang_counts)} "
        f"counts=raw:{raw_count} ser:{serial_count} gold2:{gold_count} total:{batch_size} "
        f"sep={sep_value!r}"
    )

    if debug_assert_min_ratio is not None and step <= min_double_steps:
        if observed_raw_ratio < debug_assert_min_ratio:
            raise RuntimeError(
                "DEBUG_DBL_ASSERT "
                f"step={step} opt_step={optimizer_step} "
                f"observed_has2_raw={observed_raw_ratio:.3f} "
                f"required_min={debug_assert_min_ratio:.3f} "
                f"min_double_steps={min_double_steps}"
            )

    mismatch_rows = []
    for idx in range(batch_size):
        raw_flag = has2_raw[idx]
        serial_flag = has2_serial[idx]
        gold_flag = gold_ge2[idx]
        if raw_flag and not gold_flag:
            reason = "raw_has2_but_gold_lt2"
        elif serial_flag and not raw_flag:
            reason = "serial_has2_but_raw_no"
        elif gold_flag and not serial_flag:
            reason = "gold_ge2_but_serial_no_sep"
        else:
            continue
        mismatch_rows.append((idx, reason))

    if mismatch_rows:
        for idx, reason in mismatch_rows[:debug_samples]:
            if isinstance(raw_occ1, (list, tuple)):
                occ1_val = raw_occ1[idx]
            else:
                occ1_val = raw_occ1
            if isinstance(langs, (list, tuple)):
                lang_val = langs[idx]
            else:
                lang_val = langs
            pst2_1_val = raw_pst2_1[idx] if raw_pst2_1 is not None else None
            pst2_2_val = raw_pst2_2[idx]
            serialized_val = serialized_targets[idx]
            gold_val = gold_num_codes_list[idx]
            token_len = None
            if "targets_seq2seq" in batch and torch.is_tensor(batch["targets_seq2seq"]):
                token_len = int((batch["targets_seq2seq"][idx] != PAD_IDX).sum().item())
            input_len = None
            if "input_ids" in batch and torch.is_tensor(batch["input_ids"]):
                input_len = int(batch["input_ids"][idx].numel())

            print(
                "DEBUG_DBL_AUDIT_SAMPLE "
                f"reason={reason} "
                f"lang={lang_val!r} "
                f"occ1={_truncate_text(occ1_val)!r} "
                f"pst2_1={pst2_1_val!r} "
                f"pst2_2={pst2_2_val!r} "
                f"serialized={serialized_val!r} "
                f"gold_num_codes={gold_val} "
                f"gold_num_codes_est={gold_num_codes_est[idx]} "
                f"seq2seq_len={token_len} "
                f"input_len={input_len}"
            )


def _split_str_s2s(pred: str, sep_value: str) -> list[str] | str:
    if sep_value and sep_value in pred:
        return pred.split(sep_value)
    return pred


def _normalize_code_for_lookup(code: str | None, inv_key: dict, use_within_block_sep: bool) -> str:
    normalized = clean_target_value(code)
    if normalized is None:
        return ""
    code = normalized.replace(' ', '')
    if not use_within_block_sep:
        return code
    if code in inv_key:
        return code
    parts = code.split(',')
    while len(parts) > 1 and parts[-1] == '0':
        parts = parts[:-1]
        candidate = ','.join(parts)
        if candidate in inv_key:
            return candidate
    return code




def _extract_normalized_blocks_from_seq(
        seq_tokens: np.ndarray,
        formatter,
        inv_key: dict,
        use_within_block_sep: bool,
) -> list[str]:
    formatted = formatter.clean_pred(seq_tokens)
    split_pred = _split_str_s2s(formatted, formatter.sep_value)
    blocks = split_pred if isinstance(split_pred, list) else [split_pred]
    blocks = [
        _normalize_code_for_lookup(block, inv_key, use_within_block_sep)
        for block in blocks[:2]
        if _normalize_code_for_lookup(block, inv_key, use_within_block_sep) != ""
    ]
    return blocks


def _flat_accuracy_from_seq2seq(
        pred_tokens: torch.Tensor,
        gold_tokens_with_bos: torch.Tensor,
        formatter,
        inv_key: dict,
        use_within_block_sep: bool,
) -> float:
    """Flat accuracy over first two blocks, order-invariant after normalization.

    - uses formatter.clean_pred + lookup normalization
    - ignores block order
    - compares only first two blocks
    """
    correct = 0
    total = pred_tokens.size(0)
    for i in range(total):
        pred_blocks = _extract_normalized_blocks_from_seq(
            pred_tokens[i].detach().cpu().numpy(), formatter, inv_key, use_within_block_sep
        )
        gold_blocks = _extract_normalized_blocks_from_seq(
            gold_tokens_with_bos[i].detach().cpu().numpy(), formatter, inv_key, use_within_block_sep
        )
        if Counter(pred_blocks) == Counter(gold_blocks):
            correct += 1
    return 100.0 * correct / max(1, total)

def _decode_block_string(formatter, block_tokens: list[int], block_index: int) -> str:
    seq_len = formatter.max_seq_len
    block_size = formatter.block_size
    if hasattr(formatter, "map_idx_char"):
        rev_mapping = formatter.map_idx_char
        missing = [
            int(tok) for tok in block_tokens
            if int(tok) not in rev_mapping and int(tok) not in {PAD_IDX, BOS_IDX, EOS_IDX, SEP_IDX}
        ]
        if missing and not getattr(_decode_block_string, "_logged_missing", False):
            _decode_block_string._logged_missing = True
            rank = 0
            if dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
            if rank == 0:
                min_tok = int(min(block_tokens))
                max_tok = int(max(block_tokens))
                sample_missing = sorted(set(missing))[:10]
                print(
                    "PST2 probe warning: tokens missing from rev_mapping "
                    f"min_tok={min_tok} max_tok={max_tok} missing_sample={sample_missing}"
                )
    start = 1 + block_index * block_size
    end = start + block_size
    seq = [PAD_IDX] * seq_len
    seq[0] = BOS_IDX
    seq[-1] = EOS_IDX
    seq[start:end] = block_tokens
    return formatter.clean_pred(torch.tensor(seq).numpy())


def _build_valid_block_token_ids_from_dataset(dataset) -> list[list[int]] | None:
    formatter = getattr(dataset, "formatter", None)
    inv_key = getattr(dataset, "map_code_label", None)
    if formatter is None or not inv_key:
        return None

    valid_blocks: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for code in inv_key.keys():
        try:
            encoded = formatter.transform_label(str(code))
        except Exception:
            continue
        if encoded is None:
            continue
        block = tuple(int(tok) for tok in encoded[1:1 + formatter.block_size])
        if len(block) != formatter.block_size:
            continue
        if block in seen:
            continue
        seen.add(block)
        valid_blocks.append(list(block))

    return valid_blocks or None


def _run_pst2_eval_probe(
        model: Any,
        data_loader: Any,
        device: Any,
        sample_size: int = 200,
        seed: int = 42,
        disallow_pad_inside_block: bool = False,
        disallow_zero_at_block_start: bool = False,
        constrain_to_valid_pst2: bool = True,
        valid_pst2_decode_mode: str = 'trie',
) -> None:
    strict_probe = os.getenv("STRICT_PROBE") == "1"
    with preserve_model_training_mode(model):
        try:
            _run_pst2_eval_probe_inner(
                model=model,
                data_loader=data_loader,
                device=device,
                sample_size=sample_size,
                seed=seed,
                disallow_pad_inside_block=disallow_pad_inside_block,
                disallow_zero_at_block_start=disallow_zero_at_block_start,
                constrain_to_valid_pst2=constrain_to_valid_pst2,
                valid_pst2_decode_mode=valid_pst2_decode_mode,
            )
        except Exception as exc:
            rank = 0
            if _is_dist_initialized():
                rank = dist.get_rank()
            if rank == 0:
                print(f'PST2 eval probe failed: {exc}')
            if strict_probe:
                raise
            return


def _run_pst2_eval_probe_inner(
        model: nn.Module,
        data_loader: torch.utils.data.DataLoader,
        device: torch.device,
        sample_size: int = 200,
        seed: int = 42,
        disallow_pad_inside_block: bool = False,
        disallow_zero_at_block_start: bool = False,
        constrain_to_valid_pst2: bool = True,
        valid_pst2_decode_mode: str = 'trie',
) -> None:
    dataset = data_loader.dataset
    formatter = dataset.formatter
    if not hasattr(dataset, 'frame'):
        return
    if 'pst2_2' not in dataset.frame.columns:
        return
    if dataset.map_code_label is None:
        print('PST2 eval probe skipped: dataset has no map_code_label.')
        return

    raw_pst2_2 = dataset.frame['pst2_2'].head(sample_size)
    raw_stats = Counter('none' if v is None else ('float_nan' if isinstance(v, float) else 'str') for v in raw_pst2_2.tolist())
    cleaned_pst2_2 = raw_pst2_2.map(clean_target_value)
    cleaned_stats = Counter('none' if v is None else 'str' for v in cleaned_pst2_2.tolist())
    print(f"  debug_pst2_2_dist raw={dict(raw_stats)} cleaned={dict(cleaned_stats)}")
    if any(isinstance(v, str) and v.lower() == 'nan' for v in cleaned_pst2_2.tolist()):
        raise AssertionError("cleaned pst2_2 contains literal 'nan' string")

    cleaned_pst2_2_full = dataset.frame['pst2_2'].map(clean_target_value)
    has_second = cleaned_pst2_2_full.apply(_pst2_value_present).to_numpy()
    eligible_positions = [idx for idx, flag in enumerate(has_second) if flag]
    if not eligible_positions:
        print('PST2 eval probe: no rows with pst2_2 present in eval dataset.')
        return
    single_positions = [idx for idx, flag in enumerate(has_second) if not flag]

    inv_key = dataset.map_code_label
    use_within_block_sep = bool(getattr(formatter, 'within_block_sep', None))

    model_to_decode = model.module if hasattr(model, 'module') else model
    with preserve_model_training_mode(model_to_decode):
        _run_pst2_eval_probe_body(
            model_to_decode=model_to_decode,
            dataset=dataset,
            formatter=formatter,
            eligible_positions=eligible_positions,
            single_positions=single_positions,
            inv_key=inv_key,
            use_within_block_sep=use_within_block_sep,
            device=device,
            sample_size=sample_size,
            seed=seed,
            disallow_pad_inside_block=disallow_pad_inside_block,
            disallow_zero_at_block_start=disallow_zero_at_block_start,
            constrain_to_valid_pst2=constrain_to_valid_pst2,
            valid_pst2_decode_mode=valid_pst2_decode_mode,
        )


def _run_pst2_eval_probe_body(
        *,
        model_to_decode: Any,
        dataset: Any,
        formatter: Any,
        eligible_positions: list[int],
        single_positions: list[int],
        inv_key: dict,
        use_within_block_sep: bool,
        device: Any,
        sample_size: int,
        seed: int,
        disallow_pad_inside_block: bool,
        disallow_zero_at_block_start: bool,
        constrain_to_valid_pst2: bool,
        valid_pst2_decode_mode: str,
) -> None:
    valid_block_token_ids = _build_valid_block_token_ids_from_dataset(dataset) if constrain_to_valid_pst2 and valid_pst2_decode_mode == 'trie' else None

    examples_a: list[_PST2ProbeRow] = []
    examples_b: list[_PST2ProbeRow] = []
    examples_c: list[_PST2ProbeRow] = []
    examples_d: list[_PST2ProbeRow] = []

    print('\n' + '=' * 80)
    print('PST2 EVAL PROBE (deterministic sample)')
    print(f'  sample_size={sample_size} seed={seed}')
    print(f'  PAD_IDX={PAD_IDX} block_size={formatter.block_size} max_num_codes={formatter.max_num_codes}')

    eval_configs = [
        ("realistic", 0.05),
        ("balanced", 0.50),
    ]

    for label, target_double_rate in eval_configs:
        rng = torch.Generator().manual_seed(seed + int(target_double_rate * 100))
        sample_total = min(sample_size, len(dataset.frame))
        desired_doubles = min(int(sample_total * target_double_rate), len(eligible_positions))
        desired_singles = min(sample_total - desired_doubles, len(single_positions))
        if desired_doubles + desired_singles == 0:
            continue

        double_indices = []
        if desired_doubles:
            double_perm = torch.randperm(len(eligible_positions), generator=rng)[:desired_doubles]
            double_indices = [eligible_positions[i] for i in double_perm.tolist()]

        single_indices = []
        if desired_singles:
            single_perm = torch.randperm(len(single_positions), generator=rng)[:desired_singles]
            single_indices = [single_positions[i] for i in single_perm.tolist()]

        sample_indices = double_indices + single_indices

        block2_nonpad_count = 0
        block2_nonpad_with_pad_count = 0
        pad_inside_block_pred_count = 0
        pad_inside_block_pred_total = 0
        pad_inside_block_gold_count = 0
        pad_inside_block_gold_total = 0
        blocks_emitted_counter = Counter()
        block_start_zero_count = 0
        block_start_total = 0
        norm2_in_key_count = 0
        format_contains_sep_value_count = 0
        split_returns_2_count = 0
        norm2_miss_counter = Counter()
        pred_block2_raw_counter = Counter()
        gold2_in_key_count = 0
        gold2_miss_counter = Counter()
        pred_has2_count = 0
        gold_has2_count = 0
        gold_has2_with_pred_has2 = 0
        gold_single_with_pred_has2 = 0
        gating_tp = 0
        gating_fp = 0
        gating_fn = 0
        gating_tn = 0
        gold_has2_exact_match = 0
        gold_has2_block2_in_key = 0
        pred_has2_block2_in_key = 0
        pred_has2_valid_count = 0
        block1_emitted_count = 0
        block1_emitted_in_key = 0
        block2_emitted_in_key = 0
        block2_token_match = 0
        block2_token_total = 0
        pad_prob_bins = {i: {"count": 0, "gold_has2": 0} for i in range(5)}
        pad_prob_singles = []
        pad_prob_doubles = []

        batch_size = 32
        for offset in range(0, len(sample_indices), batch_size):
            batch_indices = sample_indices[offset:offset + batch_size]
            batch_items = [dataset[idx] for idx in batch_indices]
            input_ids = torch.stack([item['input_ids'] for item in batch_items]).to(device, non_blocking=True)
            attention_mask = torch.stack([item['attention_mask'] for item in batch_items]).to(device, non_blocking=True)

            decode_max_num_codes = min(2, formatter.max_num_codes)
            zero_idx = formatter.map_char_idx.get('0')
            outputs = mixer_greedy_decode(
                model=model_to_decode,
                descr=input_ids,
                input_attention_mask=attention_mask,
                device=device,
                max_len=formatter.max_seq_len,
                start_symbol=BOS_IDX,
                pad_idx=PAD_IDX,
                block_size=formatter.block_size,
                max_num_codes=decode_max_num_codes,
                disallow_pad_inside_block=disallow_pad_inside_block,
                disallow_zero_at_block_start=disallow_zero_at_block_start,
                zero_idx=zero_idx,
                constrain_to_valid_blocks=bool(valid_block_token_ids),
                valid_block_token_ids=valid_block_token_ids,
            )
            preds_seq = outputs[0].cpu().numpy()

            block2_start = 1 + formatter.block_size
            prefix_len = block2_start
            prefix_seq = torch.tensor(
                [preds_seq[i][:prefix_len] for i in range(len(batch_indices))],
                device=device,
                dtype=torch.long,
            )
            target_mask = generate_square_subsequent_mask(prefix_len, device).type(torch.bool)
            memory = model_to_decode.encode(input_ids, attention_mask)
            if isinstance(memory, tuple):
                memory = memory[0]
            block2_logits = model_to_decode.decode(
                memory=memory,
                target=prefix_seq,
                target_mask=target_mask,
                target_padding_mask=None,
            )[:, -1, :]
            block2_pad_probs = torch.softmax(block2_logits, dim=1)[:, PAD_IDX].detach().cpu().numpy()

            for row_pos, dataset_idx in enumerate(batch_indices):
                record = dataset.frame.iloc[dataset_idx]
                raw_seq = preds_seq[row_pos].tolist()
                block1_tokens = raw_seq[1:1 + formatter.block_size]
                block2_tokens = raw_seq[1 + formatter.block_size:1 + 2 * formatter.block_size]
                block2_nonpad = any(tok != PAD_IDX for tok in block2_tokens)
                block2_has_pad = any(tok == PAD_IDX for tok in block2_tokens)
                code_region_tokens = raw_seq[1:1 + decode_max_num_codes * formatter.block_size]
                emitted_blocks = 0
                for block_start in range(1, 1 + decode_max_num_codes * formatter.block_size, formatter.block_size):
                    if raw_seq[block_start] == PAD_IDX:
                        break
                    emitted_blocks += 1
                blocks_emitted_counter[emitted_blocks] += 1
                if zero_idx is not None:
                    for block_start in range(1, 1 + decode_max_num_codes * formatter.block_size, formatter.block_size):
                        block_start_total += 1
                        if raw_seq[block_start] == zero_idx:
                            block_start_zero_count += 1

                pred_block1_raw = _decode_block_string(formatter, block1_tokens, 0)
                pred_block2_raw = _decode_block_string(formatter, block2_tokens, 1)
                pred_block1_norm = _normalize_code_for_lookup(pred_block1_raw, inv_key, use_within_block_sep)
                pred_block2_norm = _normalize_code_for_lookup(pred_block2_raw, inv_key, use_within_block_sep)
                pred_block1_in_key = pred_block1_norm in inv_key
                pred_block2_in_key = pred_block2_norm in inv_key
                if any(tok != PAD_IDX for tok in block1_tokens):
                    block1_emitted_count += 1
                    if pred_block1_in_key:
                        block1_emitted_in_key += 1
                if block2_nonpad and pred_block2_in_key:
                    block2_emitted_in_key += 1
                gold2_raw_clean = clean_target_value(record['pst2_2'])
                gold2_norm = _normalize_code_for_lookup(gold2_raw_clean, inv_key, use_within_block_sep)
                gold2_in_key = gold2_norm in inv_key if gold2_norm else False
                gold_has2 = _pst2_value_present(gold2_raw_clean)

                formatted_pred = formatter.clean_pred(torch.tensor(raw_seq).numpy())
                split_pred = _split_str_s2s(formatted_pred, formatter.sep_value)
                split_pred_list = split_pred if isinstance(split_pred, list) else [split_pred]

                pred_has2 = block2_nonpad
                pred_has2_valid = pred_has2 and pred_block2_in_key and not block2_has_pad
                if pred_has2:
                    pred_has2_count += 1
                if gold_has2:
                    gold_has2_count += 1
                    if pred_has2:
                        gold_has2_with_pred_has2 += 1
                        if pred_block2_norm == gold2_norm:
                            gold_has2_exact_match += 1
                        gating_tp += 1
                    else:
                        gating_fn += 1
                    gold_has2_block2_in_key += int(pred_block2_in_key)
                    gold_block2_tokens = batch_items[row_pos]['targets_seq2seq'][1 + formatter.block_size:1 + 2 * formatter.block_size]
                    block2_token_match += int((torch.tensor(block2_tokens) == gold_block2_tokens).sum())
                    block2_token_total += formatter.block_size
                else:
                    if pred_has2:
                        gold_single_with_pred_has2 += 1
                        gating_fp += 1
                    else:
                        gating_tn += 1

                if pred_has2:
                    pad_inside_block_pred_total += formatter.block_size - 1
                    pad_inside_block_pred_count += sum(
                        tok == PAD_IDX for idx, tok in enumerate(block2_tokens) if idx % formatter.block_size != 0
                    )
                if gold_has2:
                    pad_inside_block_gold_total += formatter.block_size - 1
                    pad_inside_block_gold_count += sum(
                        tok == PAD_IDX for idx, tok in enumerate(gold_block2_tokens.tolist()) if idx % formatter.block_size != 0
                    )

                if pred_has2 and pred_block2_in_key:
                    pred_has2_block2_in_key += 1
                if pred_has2_valid:
                    pred_has2_valid_count += 1

                pad_prob = float(block2_pad_probs[row_pos])
                bin_idx = min(int(pad_prob * 5), 4)
                pad_prob_bins[bin_idx]["count"] += 1
                pad_prob_bins[bin_idx]["gold_has2"] += int(gold_has2)
                if gold_has2:
                    pad_prob_doubles.append(pad_prob)
                else:
                    pad_prob_singles.append(pad_prob)

                if block2_nonpad:
                    block2_nonpad_count += 1
                    if block2_has_pad:
                        block2_nonpad_with_pad_count += 1
                if pred_block2_in_key:
                    norm2_in_key_count += 1
                if gold2_in_key:
                    gold2_in_key_count += 1
                if formatter.sep_value and formatter.sep_value in formatted_pred:
                    format_contains_sep_value_count += 1
                if len(split_pred_list) == 2:
                    split_returns_2_count += 1
                if block2_nonpad and not pred_block2_in_key:
                    norm2_miss_counter[pred_block2_norm] += 1
                if not gold2_in_key:
                    gold2_miss_counter[gold2_norm] += 1
                pred_block2_raw_counter[pred_block2_raw] += 1

                row = _PST2ProbeRow(
                    index=int(dataset_idx),
                    occ1=str(record['occ1']),
                    pst2_1=str(record['pst2_1']),
                    pst2_2=str(clean_target_value(record['pst2_2'])),
                    gold2_norm=gold2_norm,
                    gold2_in_key=gold2_in_key,
                    pred_block1_tokens=block1_tokens,
                    pred_block2_tokens=block2_tokens,
                    pred_block1_raw=pred_block1_raw,
                    pred_block2_raw=pred_block2_raw,
                    pred_block1_norm=pred_block1_norm,
                    pred_block2_norm=pred_block2_norm,
                    pred_block1_in_key=pred_block1_in_key,
                    pred_block2_in_key=pred_block2_in_key,
                    formatted_pred=formatted_pred,
                    split_pred=split_pred,
                    block2_nonpad=block2_nonpad,
                )

                if block2_nonpad and pred_block2_in_key and gold_has2 and gold2_in_key and pred_block2_norm != gold2_norm and len(examples_d) < 10:
                    examples_d.append(
                        _PST2ProbeRow(
                            index=int(dataset_idx),
                            occ1=_truncate_text(record.get('occ1')),
                            pst2_1=str(record.get('pst2_1')),
                            pst2_2=str(record.get('pst2_2')),
                            gold2_norm=gold2_norm,
                            gold2_in_key=gold2_in_key,
                            pred_block1_tokens=block1_tokens,
                            pred_block2_tokens=block2_tokens,
                            pred_block1_raw=pred_block1_raw,
                            pred_block2_raw=pred_block2_raw,
                            pred_block1_norm=pred_block1_norm,
                            pred_block2_norm=pred_block2_norm,
                            pred_block1_in_key=pred_block1_in_key,
                            pred_block2_in_key=pred_block2_in_key,
                            formatted_pred=formatted_pred,
                            split_pred=split_pred,
                            block2_nonpad=block2_nonpad,
                        )
                    )

                if block2_nonpad and not pred_block2_in_key and len(examples_a) < 10:
                    examples_a.append(row)
                if block2_nonpad and pred_block2_in_key and len(split_pred_list) == 1 and len(examples_b) < 10:
                    examples_b.append(row)
                if not block2_nonpad and len(examples_c) < 10:
                    examples_c.append(row)

                if offset == 0 and row_pos == 0:
                    print(f'  first_pred_tokens_head={raw_seq[:5]} tail={raw_seq[-5:]}')

        total = float(len(sample_indices))
        print(f'\n[{label}] Summary counters:')
        print(f'  % pred_block2_nonpad: {block2_nonpad_count / total:.2%}')
        if block2_nonpad_count:
            print(f'  % block2_nonpad_with_pad: {block2_nonpad_with_pad_count / block2_nonpad_count:.2%}')
            if block2_nonpad_with_pad_count:
                print('  WARN: block2_nonpad rows still contain PAD tokens inside the block.')
        if pad_inside_block_pred_total:
            print(f'  % pad_inside_block | pred_has2: {pad_inside_block_pred_count / pad_inside_block_pred_total:.2%}')
        if pad_inside_block_gold_total:
            print(f'  % pad_inside_block | gold_has2: {pad_inside_block_gold_count / pad_inside_block_gold_total:.2%}')
        print(f'  blocks_emitted distribution: {dict(blocks_emitted_counter)}')
        if block_start_total:
            print(f'  % block_starts_predicted_zero: {block_start_zero_count / block_start_total:.2%}')
        print(f'  % norm2_in_key: {norm2_in_key_count / total:.2%}')
        print(f'  % gold2_in_key: {gold2_in_key_count / total:.2%}')
        print(f'  % format_contains_sep_value: {format_contains_sep_value_count / total:.2%}')
        print(f'  % split_returns_2: {split_returns_2_count / total:.2%}')

        precision = gold_has2_with_pred_has2 / pred_has2_count if pred_has2_count else 0.0
        recall = gold_has2_with_pred_has2 / gold_has2_count if gold_has2_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        print(f'  gating precision/recall/F1: {precision:.2%}/{recall:.2%}/{f1:.2%}')
        print(f'  gating confusion: TP={gating_tp} FP={gating_fp} FN={gating_fn} TN={gating_tn}')
        if gold_has2_count:
            print(f'  EM_block2 | gold_has2: {gold_has2_exact_match / gold_has2_count:.2%}')
            print(f'  token_acc_block2 | gold_has2: {block2_token_match / block2_token_total:.2%}')
            print(f'  % block2_in_key | gold_has2: {gold_has2_block2_in_key / gold_has2_count:.2%}')
        if block1_emitted_count:
            print(f'  % block1_in_key | block1_emitted: {block1_emitted_in_key / block1_emitted_count:.2%}')
        if pred_has2_count:
            print(f'  % block2_in_key | pred_has2: {pred_has2_block2_in_key / pred_has2_count:.2%}')
            print(f'  % block2_in_key | block2_emitted: {block2_emitted_in_key / pred_has2_count:.2%}')
            print(f'  % block2_valid_post_sanitize | pred_has2: {pred_has2_valid_count / pred_has2_count:.2%}')
        single_total = total - gold_has2_count
        if single_total:
            print(f'  FPR(pred_has2 | gold_has2=False): {gold_single_with_pred_has2 / single_total:.2%}')

        if pad_prob_singles:
            print(f'  p(PAD@pos8) singles mean/median: {statistics.fmean(pad_prob_singles):.4f}/{statistics.median(pad_prob_singles):.4f}')
        if pad_prob_doubles:
            print(f'  p(PAD@pos8) doubles mean/median: {statistics.fmean(pad_prob_doubles):.4f}/{statistics.median(pad_prob_doubles):.4f}')

        print('  Calibration (PAD prob at block2 start):')
        for bin_idx in range(5):
            bucket = pad_prob_bins[bin_idx]
            if bucket["count"] == 0:
                continue
            rate = bucket["gold_has2"] / bucket["count"]
            print(f'    bin[{bin_idx}] count={bucket["count"]} gold_has2_rate={rate:.2%}')

        print('\nTop-20 normalized block-2 strings missing from key:')
        for code, count in norm2_miss_counter.most_common(20):
            print(f'  {code!r}: {count}')
        if gold2_miss_counter:
            print('\nTop-20 gold pst2_2 strings missing from key:')
            for code, count in gold2_miss_counter.most_common(20):
                print(f'  {code!r}: {count}')
        print('\nTop-10 block-2 raw strings:')
        for code, count in pred_block2_raw_counter.most_common(10):
            print(f'  {code!r}: {count}')

    def _print_examples(label: str, rows: list[_PST2ProbeRow]) -> None:
        print(f'\nExamples ({label}):')
        if not rows:
            print('  (none)')
            return
        for row in rows:
            print(f'  row_index={row.index}')
            print(f'    occ1={row.occ1!r}')
            print(f'    gold pst2_1={row.pst2_1!r} pst2_2={row.pst2_2!r}')
            print(f'    pred_block1_tokens={row.pred_block1_tokens}')
            print(f'    pred_block2_tokens={row.pred_block2_tokens}')
            print(f'    pred_block1_raw={row.pred_block1_raw!r}')
            print(f'    pred_block2_raw={row.pred_block2_raw!r}')
            print(f'    pred_block1_norm={row.pred_block1_norm!r} in_key={row.pred_block1_in_key}')
            print(f'    pred_block2_norm={row.pred_block2_norm!r} in_key={row.pred_block2_in_key}')
            print(f'    gold2_norm={row.gold2_norm!r} in_key={row.gold2_in_key}')
            print(f'    formatted_pred={row.formatted_pred!r}')
            print(f'    split_pred={row.split_pred}')

    _print_examples('A) block2_nonpad=True but norm2_in_key=False', examples_a)
    _print_examples('B) block2_nonpad=True, norm2_in_key=True but split_returns_1', examples_b)
    _print_examples('C) block2_nonpad=False', examples_c)
    _print_examples('D) block2 mismatch where pred/gold are both in_key', examples_d)
    print('=' * 80 + '\n')


def train(
        model: Seq2SeqMixerOccCANINE,
        data_loaders: dict[str, Any], # TODO split or use dataclass
        train_sampler: Any | None = None,
        loss_fn: LossMixer = None,
        optimizer: Any = None,
        device: Any = None,
        scheduler: Any = None,
        save_dir: str = None,
        total_steps: int = None,
        current_step: int = 0,
        current_micro_step: int = 0,
        log_interval: int = 100,
        eval_interval: int = 1000,
        save_interval: int = 1000,
        save_each_epoch: bool = False,
        log_wandb: bool = False,
        distributed: bool = False,
        is_main_process: bool = True,
        use_amp: bool = False,
        disallow_pad_inside_block: bool = False,
        disallow_zero_at_block_start: bool = False,
        constrain_to_valid_pst2: bool = True,
        valid_pst2_decode_mode: str = "trie",
        min_double_steps: int = 0,
        min_double_ratio: float = 0.0,
        debug_double_audit: bool = False,
        debug_double_audit_every: int = 200,
        debug_double_audit_samples: int = 5,
        debug_double_assert_min_ratio: float | None = None,
        debug_double_audit_info: dict | None = None,
        gate_stabilize_metric: str = "gating_f1",
        gate_stabilize_window: int = 5,
        gate_stabilize_delta: float = 0.02,
        gate_stabilize_min: float = 0.90,
        late_grad_accum: int = 1,
        late_lr_mult: float = 1.0,
        late_warmup_steps: int = 0,
        late_switch_once: bool = True,
        grad_accum_steps: int = 1,
        per_gpu_batch_size: int | None = None,
        training_schedule: list[dict] | None = None,
        batch_size: int | None = None,
        late_phase_start_step: int | None = None,
        late_phase_batch_sizes: list[int] | None = None,
        late_phase_batch_steps: list[int] | None = None,
        late_phase_lr_mults: list[float] | None = None,
        use_gold_num_codes_loss: bool = False,
        balanced_language_sampling: bool = False,
        balanced_language_debug_batches: int = 0,
        *,
        input_profile: str | InputProfile | None = None,
        bypass_min_double_replacement: bool = False,
        resume_checkpoint_state: Mapping[str, Any] | None = None,
        split_fingerprint: str | None = None,
        artifact_manifest: Any = None,
        free_decoder: Any = None,
        eval_free_decoding: bool = False,
        eval_teacher_forced_diagnostics: bool = True,
        frozen_val_panel: FrozenValidationPanel | None = None,
        full_val_interval: int | None = None,
        primary_val_metric: str | None = None,
        lookup: Any = None,
        no_signal_policy: Any = None,
        log_encoder_grad_contributions: bool = False,
        grad_contrib_log_interval: int = 500,
        known_eval_languages: Sequence[str] | None = None,
        eval_code_width: int | None = None,
        eval_slot_capacity: int | None = None,
        min_multi_target_quota: float = 0.0,
        enforce_min_multi_target_quota: bool = False,
        collapse_gate: MultiTargetCollapseGateConfig | None = None,
        baseline_metrics: Mapping[str, Any] | None = None,
        baseline_metrics_path: str | os.PathLike | None = None,
        measure_baseline_before_train: bool = False,
        decoder_is_random_init: bool = False,
        baseline_init_kind: str | None = None,
        curriculum: Curriculum | None = None,
        ):
    global _REQUESTED_STOP_SIGNAL
    _REQUESTED_STOP_SIGNAL = None
    _install_signal_handlers()
    # Initialize GradScaler for AMP if enabled
    scaler = GradScaler('cuda') if use_amp else None
    loss_debug_every = int(os.getenv("LOSS_DEBUG_EVERY", "0"))
    if loss_debug_every > 0 and loss_fn is not None and hasattr(loss_fn.loss_fn_seq2seq, "debug"):
        loss_fn.loss_fn_seq2seq.debug = True

    rank, world_size = _get_rank_and_world()
    if not (distributed and _is_dist_initialized()) and data_loaders.get("data_loader_train") is not None:
        dl_sampler = getattr(data_loaders["data_loader_train"], "sampler", None)
        dl_batch_sampler = getattr(data_loaders["data_loader_train"], "batch_sampler", None)
        world_size = int(
            getattr(dl_batch_sampler, "num_replicas", getattr(dl_sampler, "num_replicas", 1))
        )
    if per_gpu_batch_size is None:
        dl_train = data_loaders["data_loader_train"]
        per_gpu_batch_size = (
            batch_size
            if batch_size is not None
            else (
                dl_train.batch_size
                if getattr(dl_train, "batch_size", None) is not None
                else getattr(getattr(dl_train, "batch_sampler", None), "batch_size", 1)
            )
        )
    if grad_accum_steps <= 0:
        raise ValueError("grad_accum_steps must be positive")
    global_micro_batch_size = per_gpu_batch_size * world_size

    if training_schedule is None:
        training_schedule = [
            {
                "phase_name": "base",
                "start_step": 0,
                "end_step": total_steps,
                "per_gpu_batch_size": per_gpu_batch_size,
                "world_size": world_size,
                "grad_accum_steps": grad_accum_steps,
                "global_micro_batch_size": global_micro_batch_size,
                "effective_batch_size": global_micro_batch_size * grad_accum_steps,
                "lr_multiplier": 1.0,
                "optimizer_steps_per_epoch": int(np.ceil(len(data_loaders["data_loader_train"]) / grad_accum_steps)),
            }
        ]
        if late_phase_batch_sizes is not None:
            if late_phase_batch_steps is None and late_phase_start_step is None:
                raise ValueError("late_phase_start_step or late_phase_batch_steps is required for deprecated late_phase_batch_sizes")
            converted_grad_accum = []
            for effective_batch_size in late_phase_batch_sizes:
                if effective_batch_size % global_micro_batch_size != 0:
                    raise ValueError(
                        f"Deprecated late_phase_batch_sizes value {effective_batch_size} is not divisible "
                        f"by global_micro_batch_size={global_micro_batch_size}."
                    )
                converted_grad_accum.append(effective_batch_size // global_micro_batch_size)
            if converted_grad_accum and converted_grad_accum[0] == grad_accum_steps:
                converted_grad_accum = converted_grad_accum[1:]
            steps = list(late_phase_batch_steps) if late_phase_batch_steps is not None else [late_phase_start_step]
            if late_phase_start_step is not None and steps[0] != late_phase_start_step:
                steps = [late_phase_start_step] + steps
            if len(steps) != len(converted_grad_accum):
                raise ValueError("Deprecated late phase batch schedule has incompatible batch/step lengths")
            lr_mults = late_phase_lr_mults or [1.0] * len(converted_grad_accum)
            if len(lr_mults) != len(converted_grad_accum):
                raise ValueError("late_phase_lr_mults must have one value per late phase")
            training_schedule[0]["end_step"] = steps[0]
            for idx, (step, accum, lr_mult) in enumerate(zip(steps, converted_grad_accum, lr_mults), start=1):
                training_schedule.append(
                    {
                        "phase_name": f"late_{idx}",
                        "start_step": step,
                        "end_step": steps[idx] if idx < len(steps) else total_steps,
                        "per_gpu_batch_size": per_gpu_batch_size,
                        "world_size": world_size,
                        "grad_accum_steps": accum,
                        "global_micro_batch_size": global_micro_batch_size,
                        "effective_batch_size": global_micro_batch_size * accum,
                        "lr_multiplier": lr_mult,
                        "optimizer_steps_per_epoch": int(np.ceil(len(data_loaders["data_loader_train"]) / accum)),
                    }
                )

    has_step_schedule = len(training_schedule) > 1
    gate_switch_enabled = (
        not has_step_schedule
        and (
            late_grad_accum > 1
            or late_lr_mult != 1.0
            or late_warmup_steps > 0
        )
    )
    active_phase_index = _active_schedule_index(training_schedule, current_step)
    active_phase = training_schedule[active_phase_index]
    late_phase_state = {
        "enabled": active_phase["phase_name"] != "base",
        "pending_switch": False,
        "grad_accum_steps": int(active_phase["grad_accum_steps"]),
        "late_grad_accum": late_grad_accum,
        "late_lr_mult": late_lr_mult,
        "late_warmup_steps": late_warmup_steps,
        "late_warmup_total": 0,
        "late_warmup_remaining": 0,
        "late_warmup_step": 0,
        "late_warmup_target_lrs": [],
        "gate_metric_history": [],
        "gate_stabilize_metric": gate_stabilize_metric,
        "gate_stabilize_window": gate_stabilize_window,
        "gate_stabilize_delta": gate_stabilize_delta,
        "gate_stabilize_min": gate_stabilize_min,
        "late_switch_once": late_switch_once,
        "gate_switch_enabled": gate_switch_enabled,
        "curriculum": curriculum,
        "batch_size": per_gpu_batch_size,
        "world_size": world_size,
        "training_schedule": training_schedule,
        "active_phase_index": active_phase_index,
        "has_step_schedule": has_step_schedule,
    }
    
    epoch = 0
    resumed_mid_epoch = False
    best_val_state: dict[str, Any] = {
        "best_metric": None,
        "best_metric_name": primary_val_metric,
        "best_step": None,
    }
    if resume_checkpoint_state is not None:
        restored = restore_training_checkpoint_state(
            resume_checkpoint_state,
            model=None,  # already loaded via load_states()
            optimizer=None,
            scheduler=None,
            scaler=scaler,
            train_sampler=train_sampler,
            late_phase_state=late_phase_state,
            expected_split_fingerprint=split_fingerprint,
            rank=rank,
            restore_rng=True,
        )
        epoch = int(restored["epoch"])
        resumed_mid_epoch = bool(restored["resumed_mid_epoch"])
        if restored.get("global_micro_step") is not None:
            current_micro_step = int(restored["global_micro_step"])
        if restored.get("best_val_metric") is not None:
            best_val_state["best_metric"] = float(restored["best_val_metric"])
            best_val_state["best_step"] = restored.get("best_val_step")

    # Pre-training Req 3 feasibility check BEFORE any optimizer step runs!
    dl_train_obj = data_loaders.get("data_loader_train")
    joint_sampler = (
        train_sampler
        if isinstance(train_sampler, JointStratifiedBatchSampler)
        else (
            getattr(dl_train_obj, "batch_sampler", None)
            if isinstance(getattr(dl_train_obj, "batch_sampler", None), JointStratifiedBatchSampler)
            else None
        )
    )
    if enforce_min_multi_target_quota:
        if (float(min_multi_target_quota) < MIN_MULTI_TARGET_DRAW_QUOTA - 1e-12
                and not _explicit_fixed_comparison(joint_sampler, float(min_multi_target_quota))):
            raise MultiTargetQuotaError(
                f"enforce_min_multi_target_quota=True requires min_multi_target_quota >= "
                f"{MIN_MULTI_TARGET_DRAW_QUOTA:.2f}; got {float(min_multi_target_quota):.4f}.",
                audit={
                    "reason": "train_quota_below_minimum",
                    "requested_quota": float(min_multi_target_quota),
                    "required_minimum": MIN_MULTI_TARGET_DRAW_QUOTA,
                },
            )
        if joint_sampler is not None:
            preflight_audit = joint_sampler.validate_pre_training_feasibility(
                training_schedule=training_schedule,
            )
            if save_dir is not None and is_main_process:
                atomic_write_json(
                    preflight_audit.to_dict(),
                    os.path.join(save_dir, "sampler_audit_preflight.json"),
                )
        elif bypass_min_double_replacement or (
            input_profile is not None and get_input_profile(input_profile).name == PST2_V2_PROFILE
        ):
            raise MultiTargetQuotaError(
                "enforce_min_multi_target_quota=True on pst2_v2 requires JointStratifiedBatchSampler "
                "(got non-quota sampler while legacy post-batch replacement is bypassed).",
                audit={"reason": "missing_quota_capable_sampler"},
            )

    # Resolve measured baseline & provenance for multi-occupation checkpoint promotion gating (Req 3).
    def _run_step0_baseline_eval() -> dict[str, Any]:
        baseline_eval = evaluate(
            model=model,
            data_loader=data_loaders["data_loader_val"],
            loss_fn=loss_fn,
            device=device,
            disallow_pad_inside_block=disallow_pad_inside_block,
            disallow_zero_at_block_start=disallow_zero_at_block_start,
            constrain_to_valid_pst2=constrain_to_valid_pst2,
            valid_pst2_decode_mode=valid_pst2_decode_mode,
            run_probe=False,
            log_interval=max(log_interval, 1_000_000),
            sync_distributed=distributed,
            free_decoder=free_decoder,
            eval_free_decoding=eval_free_decoding,
            eval_teacher_forced_diagnostics=eval_teacher_forced_diagnostics,
            lookup=lookup,
            no_signal_policy=no_signal_policy,
            known_languages=known_eval_languages,
            code_width=eval_code_width,
            slot_capacity=eval_slot_capacity,
            is_full_validation=True,
            panel=None,
            return_full_dict=True,
        )
        return {
            "step": 0,
            "seq_acc": float(baseline_eval["seq_acc"]),
            **(baseline_eval.get("extra_metrics") or {}),
        }

    resolved_collapse_gate, resolved_baseline_provenance = resolve_baseline_collapse_gate(
        collapse_gate,
        baseline_metrics=baseline_metrics,
        baseline_metrics_path=baseline_metrics_path,
        save_dir=save_dir,
        current_step=current_step,
        measure_baseline_before_train=measure_baseline_before_train,
        decoder_is_random_init=decoder_is_random_init,
        init_kind=baseline_init_kind,
        resume_checkpoint_state=resume_checkpoint_state,
        measure_baseline_fn=(
            _run_step0_baseline_eval if data_loaders.get("data_loader_val") is not None else None
        ),
        is_main_process=is_main_process,
        input_profile=input_profile,
    )
    if distributed and _is_dist_initialized():
        ddp_sync_point("post_baseline_resolve", current_step, device)
    if is_main_process and resolved_baseline_provenance.get("skipped_random_step0_baseline"):
        print(
            "[CollapseGate] Skipping step-0 non-regression baseline measurement because decoder "
            "weights are randomly initialized (scratch or encoder-only warm start); "
            "enforcing static minimum multi-occupation collapse gate floors instead."
        )
    elif is_main_process and resolved_baseline_provenance.get("mode") == "reloaded_persisted":
        print(
            f"[CollapseGate] Reloaded persisted baseline metrics on resume (step={current_step}) "
            f"from {resolved_baseline_provenance.get('persisted_path')}."
        )
    elif is_main_process and resolved_baseline_provenance.get("missing_persisted_baseline"):
        print(
            f"[CollapseGate] WARNING: Resuming at step={current_step} with required measured baseline "
            f"but {resolved_baseline_provenance.get('persisted_path')} was not found; "
            "checkpoint promotion will stay blocked until baseline metrics are provided."
        )

    train_dataset = data_loaders['data_loader_train'].dataset
    while current_step < total_steps or (curriculum and curriculum.pending_eval is not None):
        if curriculum:
            joint_sampler.set_quota_stage(curriculum.stage)
        if curriculum and not has_step_schedule:
            late_phase_state["grad_accum_steps"] = (
                curriculum.config["late_accum"] if curriculum.accumulated else curriculum.config["grad_accum_steps"]
            )
        if is_main_process:
            print('\n' + '='*80)
            print(f'Starting Epoch {epoch} (Step {current_step}/{total_steps} - {100*current_step/total_steps:.1f}% complete)')
            print('='*80)

        # Always advance epoch on sampler even in single-process runs (D2),
        # while preserving mid-epoch cursor on the very first resumed epoch (E).
        if train_sampler is not None:
            if not resumed_mid_epoch and hasattr(train_sampler, "set_epoch"):
                train_sampler.set_epoch(epoch)
            if not resumed_mid_epoch and hasattr(train_sampler, "set_step"):
                train_sampler.set_step(current_step)
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)
        resumed_mid_epoch = False

        current_step, current_micro_step = train_one_epoch(
            model,
            data_loaders['data_loader_train'],
            loss_fn,
            optimizer,
            device,
            scheduler,
            current_step=current_step,
            current_micro_step=current_micro_step,
            total_steps=total_steps,
            epoch=epoch,
            log_interval=log_interval,
            eval_interval=eval_interval,
            save_interval=save_interval,
            save_each_epoch=save_each_epoch,
            save_dir=save_dir,
            data_loader_eval=data_loaders['data_loader_val'],
            log_wandb=log_wandb,
            distributed=distributed,
            is_main_process=is_main_process,
            scaler=scaler,
            disallow_pad_inside_block=disallow_pad_inside_block,
            disallow_zero_at_block_start=disallow_zero_at_block_start,
            constrain_to_valid_pst2=constrain_to_valid_pst2,
            valid_pst2_decode_mode=valid_pst2_decode_mode,
            min_double_steps=min_double_steps,
            min_double_ratio=min_double_ratio,
            debug_double_audit=debug_double_audit,
            debug_double_audit_every=debug_double_audit_every,
            debug_double_audit_samples=debug_double_audit_samples,
            debug_double_assert_min_ratio=debug_double_assert_min_ratio,
            debug_double_audit_info=debug_double_audit_info,
            late_phase_state=late_phase_state,
            use_gold_num_codes_loss=use_gold_num_codes_loss,
            loss_debug_every=loss_debug_every,
            balanced_language_sampling=balanced_language_sampling,
            balanced_language_debug_batches=balanced_language_debug_batches,
            train_sampler=train_sampler,
            input_profile=input_profile,
            bypass_min_double_replacement=bypass_min_double_replacement,
            split_fingerprint=split_fingerprint,
            artifact_manifest=artifact_manifest,
            free_decoder=free_decoder,
            eval_free_decoding=eval_free_decoding,
            eval_teacher_forced_diagnostics=eval_teacher_forced_diagnostics,
            frozen_val_panel=frozen_val_panel,
            full_val_interval=full_val_interval,
            best_val_state=best_val_state,
            primary_val_metric=primary_val_metric,
            lookup=lookup,
            no_signal_policy=no_signal_policy,
            log_encoder_grad_contributions=log_encoder_grad_contributions,
            grad_contrib_log_interval=grad_contrib_log_interval,
            known_eval_languages=known_eval_languages,
            eval_code_width=eval_code_width,
            eval_slot_capacity=eval_slot_capacity,
            min_multi_target_quota=min_multi_target_quota,
            enforce_min_multi_target_quota=enforce_min_multi_target_quota,
            collapse_gate=resolved_collapse_gate,
            baseline_provenance=resolved_baseline_provenance,
        )

        if _stop_requested() or (curriculum and curriculum.pause):
            if is_main_process:
                reason = curriculum.pause if curriculum and curriculum.pause else _REQUESTED_STOP_SIGNAL
                print(f"Training stopped at {current_step}: {reason}. Check last.bin.")
            return
        
        # Save at the end of each epoch if the flag is set
        if save_each_epoch:
            gathered_rng = _gather_per_rank_rng_states()
            if distributed and _is_dist_initialized():
                ddp_sync_point("pre_epoch_ckpt", current_step, device)
            if save_each_epoch and is_main_process:
                _save_model_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    current_step=current_step,
                    save_dir=save_dir,
                    dataset_map_code_label=getattr(train_dataset, "map_code_label", None),
                    global_micro_step=current_micro_step,
                    epoch=epoch + 1,
                    scaler=scaler,
                    train_sampler=train_sampler,
                    sampler_cursor=0,
                    rng_states=gathered_rng,
                    split_fingerprint=split_fingerprint,
                    late_phase_state=late_phase_state,
                    artifact_manifest=artifact_manifest,
                    best_val_metric=best_val_state.get("best_metric"),
                    best_val_step=best_val_state.get("best_step"),
                    baseline_provenance=resolved_baseline_provenance,
                )
                print(f'Model saved at end of epoch {epoch} (step {current_step})')
            if distributed and _is_dist_initialized():
                ddp_sync_point("post_epoch_ckpt", current_step, device)
        
        epoch += 1
    
    if "committed_position" not in late_phase_state:
        return
    # Save model at the end of training to ensure latest version is always saved
    gathered_rng = _gather_per_rank_rng_states()
    if distributed and _is_dist_initialized():
        ddp_sync_point("pre_final_ckpt", current_step, device)
    if is_main_process:
        _save_model_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            current_step=current_step,
            save_dir=save_dir,
            dataset_map_code_label=getattr(train_dataset, "map_code_label", None),
            global_micro_step=current_micro_step,
            epoch=late_phase_state.get("committed_position", (epoch, 0))[0],
            write_step_file=bool(save_interval and current_step % save_interval == 0),
            scaler=scaler,
            train_sampler=train_sampler,
            sampler_cursor=late_phase_state.get("committed_position", (epoch, 0))[1],
            rng_states=gathered_rng,
            split_fingerprint=split_fingerprint,
            late_phase_state=late_phase_state,
            artifact_manifest=artifact_manifest,
            best_val_metric=best_val_state.get("best_metric"),
            best_val_step=best_val_state.get("best_step"),
            baseline_provenance=resolved_baseline_provenance,
        )
        if save_dir is not None and artifact_manifest is not None and not os.path.isfile(os.path.join(save_dir, "inference_weights.bin")):
            save_inference_artifact(
                model,
                os.path.join(save_dir, "inference_weights.bin"),
                manifest=artifact_manifest,
                save_manifest_sidecar=True,
            )
            if hasattr(artifact_manifest, "save"):
                artifact_manifest.save(os.path.join(save_dir, "artifact_manifest.json"))
        print('\n' + '='*80)
        if _stop_requested():
            print(f'TRAINING INTERRUPTED - Resume checkpoint saved at step {current_step}')
        else:
            print(f'TRAINING COMPLETE - Final model saved at step {current_step}')
        print('='*80)
    if distributed and _is_dist_initialized():
        ddp_sync_point("post_final_ckpt", current_step, device)
