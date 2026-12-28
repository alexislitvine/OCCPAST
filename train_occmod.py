#!/usr/bin/env python3
"""Independent CLI entrypoint for OCCMOD 5-dimension, 28-leaf multi-label training.

Supports:
- ``--mode validate_data`` (or ``--validate-data-only``): pure-Python contract,
  masking, distribution, and split-overlap validation (requires NO PyTorch).
- ``--print-schedule-only``: validate data/save-path and print exact step-centric
  schedule JSON without launching training (requires NO PyTorch).
- ``--mode train``: train ``CANINEOccmodClassifier`` (5 independent sigmoid heads,
  28 logits) with masked multi-label BCE loss and atomic manifest-pinned checkpoints.
- ``--mode eval`` (or ``--eval-only``): evaluate an OCCMOD checkpoint with masked
  multi-label metrics and optional JSONL prediction export.

Completely independent of PST2 targets, lookup tables, sampler quotas, losses,
and promotion gates.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np

from histocc.input_profiles import DEFAULT_MAX_INPUT_LEN, DEFAULT_UNK_LANG, PST2_V2_PROFILE
from histocc.occmod.data import (
    DEFAULT_ANNOTATED_COL,
    DEFAULT_FAMILY_ID_COL,
    DEFAULT_INPUT_COL,
    DEFAULT_LABEL_COL,
    DEFAULT_LANG_COL,
    DEFAULT_ORIGIN_COL,
    DEFAULT_ROW_ID_COL,
    DEFAULT_SOURCE_COL,
    DEFAULT_SPLIT_COL,
    _AUTO_ANNOTATED_SENTINEL,
    OccmodBatchCollator,
    OccmodContractError,
    OccmodDataset,
    OccmodDatasetSummary,
    OccmodRecord,
    load_occmod_records,
    split_occmod_records_by_column,
    validate_occmod_split_integrity,
)
from histocc.occmod.engine import (
    compute_occmod_training_schedule,
    evaluate_occmod,
    train_occmod,
    validate_occmod_save_path,
)
from histocc.occmod.loss import (
    MaskedOccmodBCELoss,
    compute_occmod_pos_weights,
)
from histocc.occmod.model import (
    CANINEOccmodClassifier,
    OccmodArtifactManifest,
    load_occmod_checkpoint,
    load_occmod_encoder_weights,
)
from histocc.occmod.schema import (
    OCCMOD_DIMENSIONS,
    OCCMOD_TOTAL_LEAVES,
    OccmodSchema,
    OccmodSchemaError,
)
from histocc.utils.distributed import configure_slurm_env
from histocc.utils.io import atomic_write_json


def _parse_dimension_weights(raw: str | None) -> dict[str, float] | list[float] | None:
    if raw is None or not raw.strip():
        return None
    text = raw.strip()
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, Mapping):
            raise ValueError("--dimension-weights JSON must be an object mapping E/L/P/Q/R -> float.")
        return {str(k).upper(): float(v) for k, v in parsed.items()}
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != len(OCCMOD_DIMENSIONS):
        raise ValueError(
            f"--dimension-weights expects JSON object or {len(OCCMOD_DIMENSIONS)} comma-separated floats "
            f"for {OCCMOD_DIMENSIONS}, got {len(parts)}."
        )
    return [float(p) for p in parts]


def _parse_dim_mask_cols(raw: str | None) -> dict[str, str] | list[str] | None:
    if raw is None or not raw.strip():
        return None
    text = raw.strip()
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, Mapping):
            raise ValueError("--dim-mask-cols JSON must be an object mapping E/L/P/Q/R -> column name.")
        return {str(k).upper(): str(v) for k, v in parsed.items()}
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != len(OCCMOD_DIMENSIONS):
        raise ValueError(
            f"--dim-mask-cols expects JSON object or {len(OCCMOD_DIMENSIONS)} comma-separated column names "
            f"for {OCCMOD_DIMENSIONS}, got {len(parts)}."
        )
    return parts


def _normalize_annotated_col_arg(raw: str | None) -> str | None:
    if raw is None:
        return _AUTO_ANNOTATED_SENTINEL
    text = raw.strip()
    if text == _AUTO_ANNOTATED_SENTINEL:
        return _AUTO_ANNOTATED_SENTINEL
    if text.lower() in {"none", "null", "off", "false", ""}:
        return None
    return text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independent OCCMOD 5-dimension (E/L/P/Q/R), 28-leaf multi-label training/eval CLI."
    )

    # Mode selection
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "eval", "validate_data"],
        default="train",
        help="Execution mode: train, eval, or validate_data (pure Python, no torch required).",
    )
    parser.add_argument("--eval-only", action="store_true", default=False, help="Alias for --mode eval.")
    parser.add_argument(
        "--validate-data-only",
        action="store_true",
        default=False,
        help="Alias for --mode validate_data.",
    )
    parser.add_argument(
        "--print-schedule-only",
        action="store_true",
        default=False,
        help="Validate data and print resolved training schedule JSON without launching training.",
    )

    # Data & schema contract
    parser.add_argument("--dataset", type=str, default=None, help="Single dataset file containing a split column.")
    parser.add_argument("--train-data", type=str, default=None, help="Training dataset (.csv/.tsv/.parquet).")
    parser.add_argument("--val-data", type=str, default=None, help="Validation dataset (.csv/.tsv/.parquet).")
    parser.add_argument("--eval-data", type=str, default=None, help="Evaluation dataset (.csv/.tsv/.parquet).")
    parser.add_argument("--split-col", type=str, default=DEFAULT_SPLIT_COL)
    parser.add_argument(
        "--occmod-schema",
        type=str,
        default=None,
        help="External OCCMOD 28-leaf taxonomy schema JSON/CSV/TSV (never bundled in OCCPAST).",
    )
    parser.add_argument(
        "--expected-schema-sha256",
        type=str,
        default=None,
        help="Optional SHA-256 hex digest pinning --occmod-schema.",
    )
    parser.add_argument(
        "--target-format",
        type=str,
        choices=["auto", "binary_columns", "label_field"],
        default="auto",
    )
    parser.add_argument(
        "--target-cols",
        nargs="+",
        default=None,
        help="Optional explicit list of 28 binary target column names (used for schema inference when --occmod-schema is omitted).",
    )
    parser.add_argument("--label-col", type=str, default=DEFAULT_LABEL_COL)
    parser.add_argument(
        "--annotated-col",
        type=str,
        default=_AUTO_ANNOTATED_SENTINEL,
        help=(
            f"Row-level annotation mask column (default auto-detects {DEFAULT_ANNOTATED_COL} / "
            "occmod_loss_mask; pass 'none' only for binary_columns format)."
        ),
    )
    parser.add_argument(
        "--dim-mask-cols",
        type=str,
        default=None,
        help="Optional JSON mapping or 5 comma-separated per-dimension mask columns (E,L,P,Q,R).",
    )
    parser.add_argument("--allow-partial-label-mask", action="store_true", default=False)
    parser.add_argument(
        "--include-unannotated",
        action="store_true",
        default=False,
        help="Retain unannotated rows in DataLoader with target_mask=0.0 (still strictly excluded from loss/metrics).",
    )
    parser.add_argument("--input-col", type=str, default=DEFAULT_INPUT_COL)
    parser.add_argument("--language-col", type=str, default=DEFAULT_LANG_COL)
    parser.add_argument("--default-language", type=str, default=DEFAULT_UNK_LANG)
    parser.add_argument("--row-id-col", type=str, default=DEFAULT_ROW_ID_COL)
    parser.add_argument("--family-id-col", type=str, default=DEFAULT_FAMILY_ID_COL)
    parser.add_argument("--origin-col", type=str, default=DEFAULT_ORIGIN_COL)
    parser.add_argument("--source-col", type=str, default=DEFAULT_SOURCE_COL)
    parser.add_argument(
        "--input-profile",
        type=str,
        default=PST2_V2_PROFILE,
        help="Input normalization profile (default: pst2_v2, NFC + whitespace, punctuation-preserving).",
    )
    parser.add_argument("--allowed-data-root", type=str, default=None)
    parser.add_argument("--allowlist-manifest", type=str, default=None)
    parser.add_argument("--skip-split-overlap-check", action="store_true", default=False)

    # Model & initialization
    parser.add_argument("--model-domain", type=str, default="Multilingual_CANINE")
    parser.add_argument("--max-input-len", type=int, default=DEFAULT_MAX_INPUT_LEN)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pooling", type=str, choices=["pooler", "mean"], default="pooler")
    parser.add_argument(
        "--init-encoder-checkpoint",
        type=str,
        default=None,
        help="Optional encoder-only warm-start ('occ-canine-v1' or local .bin checkpoint).",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="OCCMOD checkpoint for --mode eval.")
    parser.add_argument(
        "--resume-mode",
        type=str,
        choices=["auto", "resume", "fresh", "init_encoder"],
        default="auto",
    )

    # Loss & optimization
    parser.add_argument("--loss-aggregation", type=str, choices=["mean_leaf", "mean_dim"], default="mean_leaf")
    parser.add_argument("--pos-weight-mode", type=str, choices=["none", "sqrt_inv_freq", "inv_freq"], default="none")
    parser.add_argument("--max-pos-weight", type=float, default=20.0)
    parser.add_argument("--dimension-weights", type=str, default=None)
    parser.add_argument("--per-gpu-batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--world-size", type=int, default=1, help="Used for --print-schedule-only outside torchrun.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-pct", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--save-interval", type=int, default=200)
    parser.add_argument(
        "--selection-metric",
        type=str,
        choices=["macro_f1", "micro_f1", "dim_macro_f1", "exact_match", "val_loss"],
        default="macro_f1",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--thresholds-json", type=str, default=None)
    parser.add_argument("--mixed-precision", type=str, choices=["none", "fp16", "bf16"], default="none")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distributed", action="store_true", default=False)
    parser.add_argument("--drop-last", action="store_true", default=False)

    # Outputs
    parser.add_argument("--save-path", type=str, default=None, help="External OCCMOD output directory.")
    parser.add_argument("--eval-output", type=str, default=None, help="Optional JSON metrics/validation report path.")
    parser.add_argument("--predictions-output", type=str, default=None, help="Optional JSONL predictions path in eval mode.")

    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.eval_only:
        args.mode = "eval"
    if args.validate_data_only:
        args.mode = "validate_data"
    return args


def resolve_schema_for_cli(args: argparse.Namespace) -> OccmodSchema:
    if args.occmod_schema:
        return OccmodSchema.from_file(
            args.occmod_schema,
            expected_sha256=args.expected_schema_sha256,
        )
    if args.target_cols:
        return OccmodSchema.from_binary_columns(args.target_cols)
    if args.mode == "eval" and args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        manifest_path = ckpt_path.parent / "occmod_artifact_manifest.json"
        if manifest_path.is_file():
            return OccmodArtifactManifest.load(manifest_path).schema
    raise OccmodSchemaError(
        "Missing OCCMOD taxonomy schema. Provide --occmod-schema <path.json|csv> "
        "(recommended, pinned with --expected-schema-sha256) or 28 unambiguous --target-cols."
    )


def _load_records_for_path(
    path: str,
    schema: OccmodSchema,
    args: argparse.Namespace,
    *,
    tokenizer: Any = None,
) -> tuple[list[OccmodRecord], OccmodDatasetSummary]:
    return load_occmod_records(
        path,
        schema,
        input_col=args.input_col,
        language_col=args.language_col,
        default_language=args.default_language,
        target_format=args.target_format,
        label_col=args.label_col,
        annotated_col=_normalize_annotated_col_arg(args.annotated_col),
        dim_mask_cols=_parse_dim_mask_cols(args.dim_mask_cols),
        allow_partial_label_mask=bool(args.allow_partial_label_mask),
        split_col=args.split_col,
        row_id_col=args.row_id_col,
        family_id_col=args.family_id_col,
        source_col=args.source_col,
        origin_col=args.origin_col,
        input_profile=args.input_profile,
        tokenizer=tokenizer,
        max_input_len=int(args.max_input_len),
        allowed_data_root=args.allowed_data_root,
        allowlist_manifest=args.allowlist_manifest,
    )


def _load_splits_from_args(
    args: argparse.Namespace,
    schema: OccmodSchema,
    *,
    tokenizer: Any = None,
) -> tuple[dict[str, list[OccmodRecord]], dict[str, dict[str, Any]]]:
    splits: dict[str, list[OccmodRecord]] = {}
    summaries: dict[str, dict[str, Any]] = {}

    if args.mode == "eval":
        eval_path = args.eval_data or args.val_data or args.dataset
        if not eval_path:
            raise OccmodContractError("eval mode requires --eval-data, --val-data, or --dataset.")
        recs, summary = _load_records_for_path(eval_path, schema, args, tokenizer=tokenizer)
        if args.dataset and not (args.eval_data or args.val_data) and any(r.split for r in recs):
            grouped = split_occmod_records_by_column(recs)
            target_split = "test" if "test" in grouped else ("val" if "val" in grouped else sorted(grouped)[0])
            splits[target_split] = grouped[target_split]
            summaries[target_split] = {
                "total_rows": len(grouped[target_split]),
                "annotated_rows": sum(1 for r in grouped[target_split] if r.occmod_annotated),
                "source_dataset_summary": summary.to_dict(),
            }
        else:
            splits["eval"] = recs
            summaries["eval"] = summary.to_dict()
        return splits, summaries

    if args.train_data:
        tr_recs, tr_sum = _load_records_for_path(args.train_data, schema, args, tokenizer=tokenizer)
        splits["train"] = tr_recs
        summaries["train"] = tr_sum.to_dict()
        if args.val_data:
            va_recs, va_sum = _load_records_for_path(args.val_data, schema, args, tokenizer=tokenizer)
            splits["val"] = va_recs
            summaries["val"] = va_sum.to_dict()
        return splits, summaries

    if args.dataset:
        recs, summary = _load_records_for_path(args.dataset, schema, args, tokenizer=tokenizer)
        has_any_split = any(r.split is not None and r.split.strip() for r in recs)
        if has_any_split:
            grouped = split_occmod_records_by_column(recs)
            for name, group_recs in sorted(grouped.items()):
                splits[name] = group_recs
                summaries[name] = {
                    "total_rows": len(group_recs),
                    "annotated_rows": sum(1 for r in group_recs if r.occmod_annotated),
                    "unannotated_rows": sum(1 for r in group_recs if not r.occmod_annotated),
                    "positive_rows": sum(
                        1 for r in group_recs if r.occmod_annotated and len(r.codes) > 0
                    ),
                    "no_modifier_rows": sum(
                        1 for r in group_recs if r.is_fully_annotated and len(r.codes) == 0
                    ),
                    "within_dim_multilabel_rows": sum(
                        1
                        for r in group_recs
                        if r.occmod_annotated
                        and any(
                            int(np.sum((r.targets[s:e] > 0.5) & (r.target_mask[s:e] > 0.0))) > 1
                            for s, e in schema.dimension_slices.values()
                        )
                    ),
                }
        else:
            splits["dataset"] = recs
            summaries["dataset"] = summary.to_dict()
        return splits, summaries

    raise OccmodContractError("Provide --train-data (with optional --val-data) or --dataset.")


def _resolve_thresholds_arg(
    args: argparse.Namespace,
    schema: OccmodSchema,
    manifest: OccmodArtifactManifest | None = None,
) -> dict[str, float]:
    if args.thresholds_json:
        with Path(args.thresholds_json).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        vec = schema.resolve_thresholds(raw, is_logits=False)
        return {schema.leaves[j].code: float(vec[j]) for j in range(OCCMOD_TOTAL_LEAVES)}
    if manifest is not None and manifest.thresholds:
        vec = schema.resolve_thresholds(manifest.thresholds, is_logits=False)
        return {schema.leaves[j].code: float(vec[j]) for j in range(OCCMOD_TOTAL_LEAVES)}
    vec = schema.resolve_thresholds(float(args.threshold), is_logits=False)
    return {schema.leaves[j].code: float(vec[j]) for j in range(OCCMOD_TOTAL_LEAVES)}


def run_validate_data(args: argparse.Namespace) -> dict[str, Any]:
    schema = resolve_schema_for_cli(args)
    splits, summaries = _load_splits_from_args(args, schema, tokenizer=None)

    overlap_report: dict[str, Any] | None = None
    if len(splits) >= 2 and not args.skip_split_overlap_check:
        overlap_report = validate_occmod_split_integrity(
            splits,
            require_designated_holdouts=True,
            check_cross_lang_text_overlap=True,
        )

    report = {
        "status": "ok",
        "mode": "validate_data",
        "schema_digest": schema.schema_digest,
        "schema_is_placeholder": schema.is_placeholder,
        "total_leaves": OCCMOD_TOTAL_LEAVES,
        "dimension_slices": {d: list(s) for d, s in schema.dimension_slices.items()},
        "splits": summaries,
        "split_overlap_check": overlap_report,
    }
    if args.eval_output:
        atomic_write_json(report, args.eval_output)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def run_print_schedule(args: argparse.Namespace) -> dict[str, Any]:
    schema = resolve_schema_for_cli(args)
    splits, summaries = _load_splits_from_args(args, schema, tokenizer=None)

    if len(splits) >= 2 and not args.skip_split_overlap_check:
        validate_occmod_split_integrity(
            splits,
            require_designated_holdouts=True,
            check_cross_lang_text_overlap=True,
        )

    train_recs = splits.get("train")
    if train_recs is None:
        raise OccmodContractError("--print-schedule-only requires a 'train' split (--train-data or split=train).")
    train_ds = OccmodDataset(
        train_recs,
        drop_unannotated=not bool(args.include_unannotated),
        require_non_empty_annotated=True,
    )
    if args.save_path:
        validate_occmod_save_path(args.save_path, resume_mode=args.resume_mode)

    schedule = compute_occmod_training_schedule(
        num_train_examples=train_ds.annotated_count if not args.include_unannotated else len(train_ds),
        per_gpu_batch_size=int(args.per_gpu_batch_size),
        grad_accum_steps=int(args.grad_accum_steps),
        world_size=int(args.world_size),
        epochs=int(args.epochs),
        max_steps=args.max_steps,
        warmup_pct=float(args.warmup_pct),
        drop_last=bool(args.drop_last),
    )
    payload = {
        "status": "ok",
        "mode": "print_schedule_only",
        "schema_digest": schema.schema_digest,
        "train_annotated_rows": train_ds.annotated_count,
        "train_dropped_unannotated_rows": train_ds.dropped_unannotated_count,
        "splits": summaries,
        "schedule": schedule,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def _seed_everything(seed: int, torch_mod: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(seed)


def _init_distributed(args: argparse.Namespace, torch_mod: Any, dist_mod: Any) -> tuple[bool, int, int, int]:
    if not args.distributed and int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return False, 0, 0, 1
    configure_slurm_env()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 0, 1
    backend = "nccl" if torch_mod.cuda.is_available() else "gloo"
    if not dist_mod.is_initialized():
        dist_mod.init_process_group(backend=backend, init_method="env://")
    if torch_mod.cuda.is_available():
        torch_mod.cuda.set_device(local_rank)
    return True, rank, local_rank, world_size


def _run_eval_mode(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
        import torch.distributed as dist
        from torch.utils.data import DataLoader
        from torch.utils.data.distributed import DistributedSampler
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for --mode eval. Use --mode validate_data for pure-Python checks."
        ) from exc

    from histocc.model_assets import load_tokenizer

    if not args.checkpoint:
        raise ValueError("--mode eval requires --checkpoint <path.bin>.")

    schema = resolve_schema_for_cli(args)
    distributed, rank, local_rank, world_size = _init_distributed(args, torch, dist)
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    tokenizer = load_tokenizer(args.model_domain)
    splits, _ = _load_splits_from_args(args, schema, tokenizer=tokenizer)
    eval_key = next(iter(splits))
    eval_ds = OccmodDataset(
        splits[eval_key],
        drop_unannotated=not bool(args.include_unannotated),
        require_non_empty_annotated=True,
    )
    collator = OccmodBatchCollator(tokenizer, max_input_len=int(args.max_input_len), return_tensors="pt")
    sampler = DistributedSampler(eval_ds, num_replicas=world_size, rank=rank, shuffle=False) if distributed else None
    eval_loader = DataLoader(
        eval_ds,
        batch_size=int(args.eval_batch_size),
        shuffle=False,
        sampler=sampler,
        num_workers=int(args.num_workers),
        collate_fn=collator,
    )

    model = CANINEOccmodClassifier(
        schema,
        model_domain=args.model_domain,
        dropout_rate=float(args.dropout),
        pooling=args.pooling,
    )
    _, loaded_manifest = load_occmod_checkpoint(args.checkpoint, expected_schema=schema, model=model)
    model.to(device)
    thresholds = _resolve_thresholds_arg(args, schema, manifest=loaded_manifest)
    loss_fn = MaskedOccmodBCELoss(
        dimension_slices=schema.dimension_slices,
        dimension_weights=_parse_dimension_weights(args.dimension_weights),
        aggregation=args.loss_aggregation,
    ).to(device)

    metrics = evaluate_occmod(
        model,
        eval_loader,
        loss_fn,
        schema,
        device,
        thresholds=thresholds,
        mixed_precision=args.mixed_precision,
        distributed=distributed,
        predictions_output=args.predictions_output,
        is_main_process=is_main,
    )
    if is_main:
        if args.eval_output:
            atomic_write_json(metrics, args.eval_output)
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if distributed and dist.is_initialized():
        dist.destroy_process_group()
    return metrics


def _run_train_mode(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
        from torch.optim import AdamW
        from torch.utils.data import DataLoader
        from torch.utils.data.distributed import DistributedSampler
        from transformers import get_linear_schedule_with_warmup
    except ImportError as exc:
        raise ImportError(
            "PyTorch and transformers are required for --mode train. "
            "Use --mode validate_data or --print-schedule-only for pure-Python checks."
        ) from exc

    from histocc.model_assets import load_tokenizer, modelPath

    if not args.save_path:
        raise ValueError("--mode train requires an external --save-path directory.")

    schema = resolve_schema_for_cli(args)
    thresholds = _resolve_thresholds_arg(args, schema)
    encoder_rev = modelPath(args.model_domain)
    manifest = OccmodArtifactManifest(
        schema=schema,
        model_domain=args.model_domain,
        encoder_revision=encoder_rev,
        tokenizer_revision=encoder_rev,
        input_profile=args.input_profile,
        max_input_len=int(args.max_input_len),
        dropout_rate=float(args.dropout),
        pooling=args.pooling,
        thresholds=thresholds,
    )
    validate_occmod_save_path(args.save_path, resume_mode=args.resume_mode, expected_manifest=manifest)

    distributed, rank, local_rank, world_size = _init_distributed(args, torch, dist)
    is_main = rank == 0
    _seed_everything(int(args.seed) + rank, torch)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    tokenizer = load_tokenizer(args.model_domain)
    splits, _ = _load_splits_from_args(args, schema, tokenizer=tokenizer)
    if len(splits) >= 2 and not args.skip_split_overlap_check:
        validate_occmod_split_integrity(
            splits,
            require_designated_holdouts=True,
            check_cross_lang_text_overlap=True,
        )

    if "train" not in splits:
        raise OccmodContractError("Training mode requires a 'train' split (--train-data or split=train).")

    train_ds = OccmodDataset(
        splits["train"],
        drop_unannotated=not bool(args.include_unannotated),
        require_non_empty_annotated=True,
    )
    val_key = "val" if "val" in splits else ("validation" if "validation" in splits else None)
    val_ds = (
        OccmodDataset(
            splits[val_key],
            drop_unannotated=not bool(args.include_unannotated),
            require_non_empty_annotated=True,
        )
        if val_key is not None
        else None
    )

    collator = OccmodBatchCollator(tokenizer, max_input_len=int(args.max_input_len), return_tensors="pt")
    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=bool(args.drop_last))
        if distributed
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.per_gpu_batch_size),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=bool(args.drop_last),
        num_workers=int(args.num_workers),
        collate_fn=collator,
    )
    val_loader = None
    if val_ds is not None:
        val_sampler = (
            DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)
            if distributed
            else None
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=int(args.eval_batch_size),
            shuffle=False,
            sampler=val_sampler,
            num_workers=int(args.num_workers),
            collate_fn=collator,
        )

    # Compute pos_weight strictly from annotated training rows.
    y_train = np.asarray([r.targets for r in train_ds.records], dtype=np.float32)
    m_train = np.asarray([r.target_mask for r in train_ds.records], dtype=np.float32)
    pos_weights = compute_occmod_pos_weights(
        y_train,
        m_train,
        mode=args.pos_weight_mode,
        max_pos_weight=float(args.max_pos_weight),
    )
    loss_fn = MaskedOccmodBCELoss(
        pos_weight=pos_weights,
        dimension_slices=schema.dimension_slices,
        dimension_weights=_parse_dimension_weights(args.dimension_weights),
        aggregation=args.loss_aggregation,
    ).to(device)

    model = CANINEOccmodClassifier(
        schema,
        model_domain=args.model_domain,
        dropout_rate=float(args.dropout),
        pooling=args.pooling,
    )
    if args.init_encoder_checkpoint:
        load_occmod_encoder_weights(model, args.init_encoder_checkpoint)
    model.to(device)
    if distributed:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    schedule = compute_occmod_training_schedule(
        num_train_examples=len(train_ds),
        per_gpu_batch_size=int(args.per_gpu_batch_size),
        grad_accum_steps=int(args.grad_accum_steps),
        world_size=world_size,
        epochs=int(args.epochs),
        max_steps=args.max_steps,
        warmup_pct=float(args.warmup_pct),
        drop_last=bool(args.drop_last),
    )
    optimizer = AdamW(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=schedule["warmup_steps"],
        num_training_steps=schedule["total_optimizer_steps"],
    )

    result = train_occmod(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        schema=schema,
        manifest=manifest,
        save_path=args.save_path,
        device=device,
        grad_accum_steps=int(args.grad_accum_steps),
        total_steps=int(schedule["total_optimizer_steps"]),
        eval_interval=int(args.eval_interval),
        save_interval=int(args.save_interval),
        max_grad_norm=float(args.max_grad_norm),
        selection_metric=args.selection_metric,
        thresholds=thresholds,
        mixed_precision=args.mixed_precision,
        resume_mode=args.resume_mode,
        distributed=distributed,
        is_main_process=is_main,
        train_sampler=train_sampler,
    )
    if distributed and dist.is_initialized():
        dist.destroy_process_group()
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "validate_data":
        run_validate_data(args)
        return 0
    if args.print_schedule_only:
        run_print_schedule(args)
        return 0
    if args.mode == "eval":
        _run_eval_mode(args)
        return 0
    _run_train_mode(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
