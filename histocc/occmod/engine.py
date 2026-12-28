"""Independent OCCMOD training & evaluation engine (reusing OCCPAST gradient-accum/IO helpers).

Pure-Python importable without PyTorch for save-path guarding and training-schedule
planning. Completely decoupled from PST2 samplers, PST2 losses, decoders, and
PST2 promotion gates.
"""

from __future__ import annotations

from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import signal
from typing import Any, Mapping, Sequence

try:
    import torch
    import torch.distributed as dist
    from torch.amp import GradScaler, autocast
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python environment without torch
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    GradScaler = Any  # type: ignore[misc,assignment]
    autocast = None  # type: ignore[assignment]
    _HAS_TORCH = False

from ..evaluation_runner import preserve_model_training_mode
from ..provenance import OCCPAST_REPO_ROOT, ProvenanceError, _is_within_root
from ..seq2seq_mixer_engine import (
    GradAccumWindowState,
    apply_grad_accum_step,
    capture_rng_states,
    grad_sync_context,
    restore_rng_states,
)
from ..utils.io import (
    _strip_ddp_prefix_dict,
    atomic_torch_save,
    atomic_write_json,
    load_checkpoint_cpu,
)
from .metrics import OccmodMetricAccumulator, select_occmod_checkpoint
from .model import (
    DEFAULT_OCCMOD_MANIFEST_FILENAME,
    OCCMOD_MODEL_TYPE,
    OCCMOD_TASK_NAME,
    OccmodArtifactManifest,
    save_occmod_inference_artifact,
)
from .schema import OccmodSchema

_OCCMOD_STOP_SIGNAL: str | None = None


def _request_stop(signum: int, _frame: Any) -> None:
    global _OCCMOD_STOP_SIGNAL
    try:
        _OCCMOD_STOP_SIGNAL = signal.Signals(signum).name
    except ValueError:
        _OCCMOD_STOP_SIGNAL = str(signum)


def _install_signal_handlers() -> None:
    for name in ("SIGUSR1", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, _request_stop)


def _is_dist_initialized() -> bool:
    return bool(_HAS_TORCH and dist is not None and dist.is_available() and dist.is_initialized())


def _distributed_stop_requested(device: Any) -> bool:
    global _OCCMOD_STOP_SIGNAL
    flag_val = 1 if _OCCMOD_STOP_SIGNAL is not None else 0
    if _is_dist_initialized():
        t = torch.tensor(flag_val, device=device, dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        flag_val = int(t.item())
        if flag_val and _OCCMOD_STOP_SIGNAL is None:
            _OCCMOD_STOP_SIGNAL = "REMOTE_STOP"
    return bool(flag_val)


def validate_occmod_save_path(
    save_path: str | os.PathLike,
    *,
    resume_mode: str = "auto",
    expected_manifest: OccmodArtifactManifest | None = None,
) -> Path:
    """Validate OCCMOD checkpoint output directory against repo clobber and PST2 mixing."""
    if save_path is None or not str(save_path).strip():
        raise ProvenanceError("save_path must be a non-empty directory path.")

    resolved = Path(os.path.realpath(os.fspath(save_path)))
    occpast_root = Path(os.path.realpath(OCCPAST_REPO_ROOT))
    if _is_within_root(resolved, occpast_root):
        rel = resolved.relative_to(occpast_root)
        raise ProvenanceError(
            f"Disallowed OCCMOD output path inside OCCPAST repository: {save_path} "
            f"(resolves to '{rel}'). Use an external directory so OCCMOD checkpoints "
            "never clobber legacy PST/HISCO files or pollute the repo."
        )

    mode = str(resume_mode).strip().lower()
    if resolved.is_dir():
        existing_bins = sorted(p.name for p in resolved.glob("*.bin"))
        if existing_bins:
            if mode in {"fresh", "init", "init_weights", "init_encoder"}:
                raise ProvenanceError(
                    f"Refusing to clobber existing checkpoints {existing_bins[:5]} in {resolved} "
                    f"under resume_mode={mode!r}. Use a new --save-path directory."
                )
            manifest_path = resolved / DEFAULT_OCCMOD_MANIFEST_FILENAME
            if not manifest_path.is_file():
                raise ProvenanceError(
                    f"Refusing to reuse/clobber checkpoint directory {resolved} without "
                    f"{DEFAULT_OCCMOD_MANIFEST_FILENAME} (found {existing_bins[:5]}). "
                    "Use a dedicated OCCMOD --save-path directory."
                )
            try:
                existing_manifest = OccmodArtifactManifest.load(manifest_path)
            except Exception as exc:
                raise ProvenanceError(
                    f"Existing {manifest_path} is invalid or incompatible: {exc}"
                ) from exc
            if existing_manifest.task != OCCMOD_TASK_NAME or existing_manifest.model_type != OCCMOD_MODEL_TYPE:
                raise ProvenanceError(
                    f"Existing manifest at {manifest_path} does not belong to OCCMOD."
                )
            if expected_manifest is not None and (
                existing_manifest.schema.schema_digest != expected_manifest.schema.schema_digest
            ):
                raise ProvenanceError(
                    f"Output directory {resolved} contains OCCMOD checkpoints with schema_digest "
                    f"{existing_manifest.schema.schema_digest!r}, incompatible with expected "
                    f"{expected_manifest.schema.schema_digest!r}."
                )
    return resolved


def compute_occmod_training_schedule(
    *,
    num_train_examples: int,
    per_gpu_batch_size: int,
    grad_accum_steps: int = 1,
    world_size: int = 1,
    epochs: int = 5,
    max_steps: int | None = None,
    warmup_pct: float = 0.05,
    drop_last: bool = False,
) -> dict[str, Any]:
    """Compute exact step-centric training schedule without requiring PyTorch."""
    n = int(num_train_examples)
    bs = int(per_gpu_batch_size)
    ga = int(grad_accum_steps)
    ws = int(world_size)
    if n <= 0:
        raise ValueError(f"num_train_examples must be > 0, got {n}.")
    if bs <= 0 or ga <= 0 or ws <= 0:
        raise ValueError(
            f"per_gpu_batch_size, grad_accum_steps, and world_size must be > 0, got {(bs, ga, ws)}."
        )
    if not (0.0 <= float(warmup_pct) < 1.0):
        raise ValueError(f"warmup_pct must lie in [0, 1), got {warmup_pct!r}.")

    global_micro_batch_size = bs * ws
    effective_batch_size = bs * ws * ga
    if drop_last:
        micro_steps_per_epoch = max(1, n // global_micro_batch_size)
    else:
        micro_steps_per_epoch = max(1, math.ceil(n / global_micro_batch_size))
    optimizer_steps_per_epoch = max(1, math.ceil(micro_steps_per_epoch / ga))

    if max_steps is not None:
        total_optimizer_steps = int(max_steps)
        if total_optimizer_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {total_optimizer_steps}.")
        effective_epochs = float(total_optimizer_steps) / float(optimizer_steps_per_epoch)
    else:
        ep = int(epochs)
        if ep <= 0:
            raise ValueError(f"epochs must be > 0, got {ep}.")
        total_optimizer_steps = ep * optimizer_steps_per_epoch
        effective_epochs = float(ep)

    warmup_steps = int(round(total_optimizer_steps * float(warmup_pct)))
    return {
        "num_train_examples": n,
        "per_gpu_batch_size": bs,
        "world_size": ws,
        "grad_accum_steps": ga,
        "global_micro_batch_size": global_micro_batch_size,
        "effective_batch_size": effective_batch_size,
        "micro_steps_per_epoch": micro_steps_per_epoch,
        "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
        "total_optimizer_steps": total_optimizer_steps,
        "warmup_pct": float(warmup_pct),
        "warmup_steps": warmup_steps,
        "effective_epochs": effective_epochs,
        "drop_last": bool(drop_last),
    }


def _autocast_context(device: Any, mixed_precision: str) -> Any:
    mp = str(mixed_precision).strip().lower()
    if mp in {"none", "", "fp32"} or device.type != "cuda":
        return nullcontext()
    if mp == "fp16":
        return autocast(device_type="cuda", dtype=torch.float16)
    if mp == "bf16":
        return autocast(device_type="cuda", dtype=torch.bfloat16)
    raise ValueError(f"Unsupported mixed_precision {mixed_precision!r}; expected none, fp16, or bf16.")


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def evaluate_occmod(
    model: Any,
    dataloader: Any,
    loss_fn: Any,
    schema: OccmodSchema,
    device: Any,
    *,
    thresholds: float | Sequence[float] | Mapping[str, float] = 0.5,
    mixed_precision: str = "none",
    distributed: bool = False,
    predictions_output: str | os.PathLike | None = None,
    is_main_process: bool = True,
) -> dict[str, Any]:
    """Evaluate an OCCMOD 5-head model with strict annotation & DDP validity masking."""
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for evaluate_occmod, but 'torch' is not installed.")

    accumulator = OccmodMetricAccumulator(schema, thresholds=thresholds)
    resolved_thresholds = schema.resolve_thresholds(thresholds, is_logits=False)
    pred_records: list[dict[str, Any]] = []

    with preserve_model_training_mode(model), torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["targets"].to(device, dtype=torch.float32)
            target_mask = batch["target_mask"].to(device, dtype=torch.float32)
            occ_ann = batch["occmod_annotated"].to(device, dtype=torch.bool)
            valid_mask = batch["valid_mask"].to(device, dtype=torch.bool)

            with _autocast_context(device, mixed_precision):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                _ = loss_fn(logits, targets, target_mask, occmod_annotated=occ_ann)

            accumulator.update(
                logits=logits,
                targets=targets,
                target_mask=target_mask,
                occmod_annotated=occ_ann,
                valid_mask=valid_mask,
                langs=batch.get("lang"),
                origins=batch.get("origin"),
            )

            if predictions_output is not None and is_main_process:
                probs_np = torch.sigmoid(logits.float()).detach().cpu().numpy()
                valid_np = valid_mask.detach().cpu().numpy()
                ann_np = occ_ann.detach().cpu().numpy()
                row_ids = batch.get("row_id") or [str(i) for i in range(len(probs_np))]
                langs = batch.get("lang") or ["unk"] * len(probs_np)
                raw_texts = batch.get("raw_text") or [""] * len(probs_np)
                true_codes = batch.get("true_codes") or [()] * len(probs_np)
                for i in range(len(probs_np)):
                    if not bool(valid_np[i]):
                        continue
                    decoded = schema.decode_vector_to_codes(probs_np[i], thresholds=resolved_thresholds)
                    pred_records.append(
                        {
                            "row_id": row_ids[i],
                            "lang": langs[i],
                            "raw_text": raw_texts[i],
                            "occmod_annotated": bool(ann_np[i]),
                            "true_codes": list(true_codes[i]),
                            "predicted_codes": list(decoded["codes"]),
                            "predicted_by_dimension": {
                                d: list(v) for d, v in decoded["by_dimension"].items()
                            },
                            "is_no_modifier_pred": bool(decoded["is_no_modifier"]),
                            "within_dim_multilabel_dims": list(decoded["within_dim_multilabel_dims"]),
                            "probabilities": {
                                schema.leaves[j].code: float(probs_np[i, j])
                                for j in range(schema.num_leaves)
                            },
                        }
                    )

    if distributed or _is_dist_initialized():
        accumulator.all_reduce_distributed(device=device)

    metrics = accumulator.compute()

    if predictions_output is not None and is_main_process:
        out_path = Path(predictions_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            for rec in pred_records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return metrics


def _save_occmod_training_checkpoint(
    save_dir: Path,
    filename: str,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    manifest: OccmodArtifactManifest,
    global_step: int,
    epoch: int,
    best_metrics: Mapping[str, Any] | None,
    selection_metric: str,
) -> Path:
    unwrapped = getattr(model, "module", model)
    payload: dict[str, Any] = {
        "model": _strip_ddp_prefix_dict(unwrapped.state_dict()),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng_states": capture_rng_states(),
        "global_step": int(global_step),
        "epoch": int(epoch),
        "best_metrics": dict(best_metrics) if best_metrics is not None else None,
        "selection_metric": selection_metric,
        "occmod_manifest": manifest.to_dict(),
    }
    return atomic_torch_save(payload, save_dir / filename)


def train_occmod(
    *,
    model: Any,
    train_dataloader: Any,
    val_dataloader: Any,
    loss_fn: Any,
    optimizer: Any,
    scheduler: Any,
    schema: OccmodSchema,
    manifest: OccmodArtifactManifest,
    save_path: str | os.PathLike,
    device: Any,
    grad_accum_steps: int = 1,
    total_steps: int = 1,
    eval_interval: int = 100,
    save_interval: int = 100,
    max_grad_norm: float = 1.0,
    selection_metric: str = "macro_f1",
    thresholds: float | Sequence[float] | Mapping[str, float] = 0.5,
    mixed_precision: str = "none",
    resume_mode: str = "auto",
    distributed: bool = False,
    is_main_process: bool = True,
    train_sampler: Any = None,
) -> dict[str, Any]:
    """Independent OCCMOD training loop reusing OCCPAST's grad-accum & atomic checkpointing."""
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for train_occmod, but 'torch' is not installed.")

    global _OCCMOD_STOP_SIGNAL
    _OCCMOD_STOP_SIGNAL = None
    _install_signal_handlers()

    save_dir = validate_occmod_save_path(
        save_path,
        resume_mode=resume_mode,
        expected_manifest=manifest,
    )
    if is_main_process:
        save_dir.mkdir(parents=True, exist_ok=True)
        manifest.save(save_dir / DEFAULT_OCCMOD_MANIFEST_FILENAME)

    mp = str(mixed_precision).strip().lower()
    use_scaler = mp == "fp16" and device.type == "cuda"
    scaler = GradScaler("cuda") if use_scaler else None

    global_step = 0
    start_epoch = 0
    best_metrics: dict[str, Any] | None = None

    last_ckpt = save_dir / "last.bin"
    mode = str(resume_mode).strip().lower()
    if mode in {"auto", "resume"} and last_ckpt.is_file():
        states = load_checkpoint_cpu(last_ckpt, weights_only=False)
        existing_manifest = OccmodArtifactManifest.from_dict(states["occmod_manifest"])
        if existing_manifest.schema.schema_digest != manifest.schema.schema_digest:
            raise ProvenanceError(
                f"Cannot resume OCCMOD checkpoint {last_ckpt}: schema_digest mismatch."
            )
        unwrapped = getattr(model, "module", model)
        unwrapped.load_state_dict(_strip_ddp_prefix_dict(states["model"]), strict=True)
        if optimizer is not None and states.get("optimizer") is not None:
            optimizer.load_state_dict(states["optimizer"])
        if scheduler is not None and states.get("scheduler") is not None:
            scheduler.load_state_dict(states["scheduler"])
        if scaler is not None and states.get("scaler") is not None:
            scaler.load_state_dict(states["scaler"])
        restore_rng_states(states.get("rng_states"))
        global_step = int(states.get("global_step", 0))
        start_epoch = int(states.get("epoch", 0))
        best_metrics = states.get("best_metrics")
    elif mode == "resume":
        raise FileNotFoundError(f"resume_mode='resume' requested, but {last_ckpt} does not exist.")

    window = GradAccumWindowState(target_grad_accum_steps=int(grad_accum_steps))
    history_path = save_dir / "metrics_history.jsonl"
    epoch = start_epoch
    running_loss_sum = 0.0
    running_loss_count = 0
    stopped_early = False

    def _run_eval_and_checkpoint() -> None:
        nonlocal best_metrics
        if val_dataloader is None:
            return
        val_metrics = evaluate_occmod(
            model,
            val_dataloader,
            loss_fn,
            schema,
            device,
            thresholds=thresholds,
            mixed_precision=mp,
            distributed=distributed,
            is_main_process=is_main_process,
        )
        improved, score = select_occmod_checkpoint(
            val_metrics, best_metrics, metric_name=selection_metric
        )
        if is_main_process:
            avg_train_loss = (
                running_loss_sum / running_loss_count if running_loss_count > 0 else None
            )
            _append_jsonl(
                history_path,
                {
                    "global_step": global_step,
                    "epoch": epoch,
                    "train_loss": avg_train_loss,
                    "selection_metric": selection_metric,
                    "selection_score": score,
                    "improved": improved,
                    "val_metrics": val_metrics,
                },
            )
            if improved:
                best_metrics = dict(val_metrics)
                _save_occmod_training_checkpoint(
                    save_dir,
                    "best_val.bin",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    manifest=manifest,
                    global_step=global_step,
                    epoch=epoch,
                    best_metrics=best_metrics,
                    selection_metric=selection_metric,
                )
                save_occmod_inference_artifact(
                    model,
                    save_dir / "inference_weights.bin",
                    manifest=manifest,
                    save_manifest_sidecar=True,
                )

    model.train()
    while global_step < int(total_steps) and not stopped_early:
        if train_sampler is not None and hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)

        for batch in train_dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["targets"].to(device, dtype=torch.float32)
            target_mask = batch["target_mask"].to(device, dtype=torch.float32)
            occ_ann = batch["occmod_annotated"].to(device, dtype=torch.bool)

            will_step = (window.microbatches_in_window + 1) >= window.target_grad_accum_steps
            sync_ctx = grad_sync_context(model, should_sync=will_step)
            with sync_ctx:
                with _autocast_context(device, mp):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask)
                    raw_loss = loss_fn(logits, targets, target_mask, occmod_annotated=occ_ann)
                    scaled_loss = raw_loss / float(window.target_grad_accum_steps)
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            window.record_microbatch(int(input_ids.size(0)))
            running_loss_sum += float(raw_loss.detach().item())
            running_loss_count += 1

            if window.is_ready:
                res = apply_grad_accum_step(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    current_step=global_step,
                    actual_microbatches=window.microbatches_in_window,
                    target_grad_accum_steps=window.target_grad_accum_steps,
                    examples_in_window=window.examples_in_window,
                    scaler=scaler,
                    max_grad_norm=max_grad_norm,
                    is_main_process=is_main_process,
                )
                global_step = res.new_step
                window.reset()

                if res.step_taken:
                    if eval_interval > 0 and global_step % int(eval_interval) == 0:
                        _run_eval_and_checkpoint()
                        running_loss_sum = 0.0
                        running_loss_count = 0
                    if is_main_process and save_interval > 0 and global_step % int(save_interval) == 0:
                        _save_occmod_training_checkpoint(
                            save_dir,
                            "last.bin",
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            scaler=scaler,
                            manifest=manifest,
                            global_step=global_step,
                            epoch=epoch,
                            best_metrics=best_metrics,
                            selection_metric=selection_metric,
                        )
                    if _distributed_stop_requested(device):
                        stopped_early = True
                        break
                    if global_step >= int(total_steps):
                        break

        # Flush partial accumulation window at epoch end using exact rescaling.
        if window.has_pending and not stopped_early and global_step < int(total_steps):
            res = apply_grad_accum_step(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                current_step=global_step,
                actual_microbatches=window.microbatches_in_window,
                target_grad_accum_steps=window.target_grad_accum_steps,
                examples_in_window=window.examples_in_window,
                scaler=scaler,
                max_grad_norm=max_grad_norm,
                is_main_process=is_main_process,
            )
            global_step = res.new_step
            window.reset()
        epoch += 1

    if not stopped_early and val_dataloader is not None:
        _run_eval_and_checkpoint()

    if is_main_process:
        _save_occmod_training_checkpoint(
            save_dir,
            "last.bin",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            manifest=manifest,
            global_step=global_step,
            epoch=epoch,
            best_metrics=best_metrics,
            selection_metric=selection_metric,
        )
        atomic_write_json(
            {
                "global_step": global_step,
                "epochs_completed": epoch,
                "stopped_early": stopped_early,
                "stop_signal": _OCCMOD_STOP_SIGNAL,
                "selection_metric": selection_metric,
                "best_metrics": best_metrics,
                "schema_digest": schema.schema_digest,
            },
            save_dir / "training_summary.json",
        )

    return {
        "global_step": global_step,
        "epochs_completed": epoch,
        "stopped_early": stopped_early,
        "best_metrics": best_metrics,
        "save_dir": str(save_dir),
    }


__all__ = [
    "compute_occmod_training_schedule",
    "evaluate_occmod",
    "train_occmod",
    "validate_occmod_save_path",
]
