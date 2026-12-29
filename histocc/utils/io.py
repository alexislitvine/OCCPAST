"""Checkpoint I/O, atomic persistence, inference weight packaging, and cache helpers (Packages A3 & E).

Pure-Python importable when ``torch``, ``pandas``, or ``transformers`` are absent.
Provides:
- CPU-first checkpoint loading (``load_checkpoint_cpu``) used by ``load_states``.
- Fixed ``occ-canine-v1`` initialization branch (resolving the undefined
  ``encoder_state_dict`` bug and guarding incompatible classification heads).
- Atomic file persistence (``atomic_write_bytes``, ``atomic_write_text``,
  ``atomic_write_json``, ``atomic_torch_save``).
- Lightweight inference-only state extraction and saving
  (``extract_inference_state_dict``, ``save_inference_artifact``).
- Manifest-aware prepared-cache validation (``check_prepared_data_cache``).
- Backward-compatible ``load_states``, ``_check_if_data_prepared``,
  ``_prepare_target_cols`` / ``setup_target_cols``, ``prepare_finetuning_data``,
  and ``setup_finetuning_datasets`` entry points.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from ..artifact_manifest import (
    ArtifactManifest,
    ArtifactManifestError,
    CacheManifest,
    CacheManifestMismatchError,
    CacheValidationResult,
    compute_label_map_digest,
    extract_inference_weights,
    load_artifact_manifest,
    normalize_label_map,
    validate_or_require_rebuild,
)
from ..input_profiles import (
    HARD_MAX_PREDICTED_CODES,
    PST2_V2_PROFILE,
    InputProfile,
    get_input_profile,
)

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd
    import torch
    from transformers import CanineTokenizer
    from histocc.dataloader import OccDatasetMixerInMemMultipleFiles
    from histocc.formatter import BlockyFormatter
    from histocc.model_assets import Seq2SeqMixerOccCANINE


VALID_RESUME_MODES = frozenset({"auto", "resume", "fresh", "init_weights", "init_encoder"})


def _get_torch(torch_module: Any = None) -> Any:
    if torch_module is not None:
        return torch_module
    import torch  # type: ignore

    return torch


def _fsync_file(path: Path) -> None:
    try:
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
    except OSError:
        pass


def atomic_write_bytes(data: bytes, path: str | Path) -> Path:
    """Atomically write bytes via a same-directory temp file + fsync + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def atomic_write_text(
    text: str,
    path: str | Path,
    *,
    encoding: str = "utf-8",
) -> Path:
    """Atomically write text via a same-directory temp file + fsync + ``os.replace``."""
    return atomic_write_bytes(text.encode(encoding), path)


def atomic_write_json(
    payload: Any,
    path: str | Path,
    *,
    indent: int = 2,
    sort_keys: bool = False,
) -> Path:
    """Atomically write a JSON payload to disk."""
    serialized = json.dumps(payload, indent=indent, sort_keys=sort_keys, ensure_ascii=False) + "\n"
    return atomic_write_text(serialized, path, encoding="utf-8")


def atomic_torch_save(
    obj: Any,
    path: str | Path,
    *,
    torch_module: Any = None,
) -> Path:
    """Atomically serialize a PyTorch object/checkpoint via temp file + fsync + ``os.replace``.

    If ``torch.save`` fails mid-write, the temporary file is removed and any
    previously existing target file remains intact.
    """
    torch_mod = _get_torch(torch_module)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch_mod.save(obj, str(tmp_path))
        _fsync_file(tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def load_checkpoint_cpu(
    path: str | Path,
    *,
    weights_only: bool = False,
    torch_module: Any = None,
) -> Any:
    """Load a checkpoint strictly onto CPU first (``map_location='cpu'``)."""
    torch_mod = _get_torch(torch_module)
    try:
        return torch_mod.load(str(path), map_location="cpu", weights_only=weights_only)
    except TypeError:
        return torch_mod.load(str(path), map_location="cpu")


def _strip_ddp_prefix_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    return {
        (k[len("module.") :] if isinstance(k, str) and k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def _verify_checkpoint_manifest_compatibility(
    checkpoint_path: str | Path,
    states: Any,
    expected_manifest: ArtifactManifest,
) -> None:
    """Reject incompatible checkpoints when an expected ``ArtifactManifest`` is provided."""
    found = load_artifact_manifest(states) if isinstance(states, Mapping) else None
    if found is None:
        found = load_artifact_manifest(checkpoint_path, inspect_checkpoint=False)

    if found is not None:
        if found.input_profile != expected_manifest.input_profile:
            raise ArtifactManifestError(
                f"Checkpoint input_profile {found.input_profile!r} does not match "
                f"expected {expected_manifest.input_profile!r}."
            )
        if found.component_width != expected_manifest.component_width:
            raise ArtifactManifestError(
                f"Checkpoint component_width {found.component_width} does not match "
                f"expected {expected_manifest.component_width}."
            )
        if found.slot_capacity != expected_manifest.slot_capacity:
            raise ArtifactManifestError(
                f"Checkpoint slot_capacity {found.slot_capacity} does not match "
                f"expected {expected_manifest.slot_capacity}."
            )
        if expected_manifest.scheme_digest is not None:
            if (found.scheme_digest or "").lower() != expected_manifest.scheme_digest.lower():
                raise ArtifactManifestError(
                    f"Checkpoint scheme_digest {found.scheme_digest!r} does not match "
                    f"expected {expected_manifest.scheme_digest!r}."
                )
        if expected_manifest.label_map and found.label_map:
            if found.label_map_digest() != expected_manifest.label_map_digest():
                raise ArtifactManifestError(
                    "Checkpoint label_map ordering/contents do not match expected ArtifactManifest."
                )
        return

    # If no full manifest exists in checkpoint:
    # Under pst2_v2, resuming/loading an unmanifested legacy checkpoint is strictly forbidden!
    if expected_manifest.input_profile == PST2_V2_PROFILE:
        raise ArtifactManifestError(
            f"Checkpoint {checkpoint_path} has no ArtifactManifest; refusing to resume/load "
            "an unmanifested legacy checkpoint under pst2_v2. Use only_encoder=True in a new "
            "output directory to warm-start encoder weights."
        )

    # Legacy compatibility: still check embedded 'key' when available.
    if isinstance(states, Mapping) and isinstance(states.get("key"), Mapping) and expected_manifest.label_map:
        ckpt_lm = normalize_label_map(states["key"])
        if compute_label_map_digest(ckpt_lm) != expected_manifest.label_map_digest():
            raise ArtifactManifestError(
                "Checkpoint embedded 'key' does not match expected ArtifactManifest label_map. "
                "Use only_encoder=True to warm-start encoder weights for a new label inventory."
            )


def _tensor_shapes_match(a: Any, b: Any) -> bool:
    shape_a = getattr(a, "shape", None)
    shape_b = getattr(b, "shape", None)
    if shape_a is None or shape_b is None:
        return True
    return tuple(shape_a) == tuple(shape_b)


def load_states(
    save_dir: str,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    initial_checkpoint: str | None = None,
    only_encoder: bool = False,
    *,
    scaler: Any = None,
    expected_manifest: ArtifactManifest | None = None,
    resume_mode: str = "auto",
    resume_payload: Mapping[str, Any] | None = None,
    torch_module: Any = None,
    hub_loader: Callable[[str], Any] | None = None,
) -> int:
    """Load resumable training state or initialize model weights on CPU first.

    Fixes:
    - Always loads checkpoints via ``map_location="cpu"`` first.
    - Fixes the broken ``occ-canine-v1`` branch (previously referenced undefined
      ``encoder_state_dict`` and unconditionally loaded incompatible HISCO head
      weights into non-HISCO models).
    - Supports explicit ``resume_mode`` (``"auto"``, ``"resume"``, ``"fresh"``,
      ``"init_weights"``, ``"init_encoder"``), optional AMP ``scaler`` restoration,
      and ``expected_manifest`` compatibility rejection.
    """
    mode = str(resume_mode).strip().lower()
    if mode not in VALID_RESUME_MODES:
        raise ValueError(
            f"Invalid resume_mode {resume_mode!r}; expected one of {sorted(VALID_RESUME_MODES)}."
        )

    if mode == "fresh":
        return 0

    if mode == "init_encoder":
        only_encoder = True

    last_ckpt_path = os.path.join(save_dir, "last.bin")
    has_last = os.path.isdir(save_dir) and os.path.isfile(last_ckpt_path)

    if mode == "resume" and not has_last:
        raise FileNotFoundError(
            f"resume_mode='resume' requested, but no last.bin found in {save_dir}."
        )

    if mode in {"auto", "resume"} and has_last:
        print(f"Model states exist at {save_dir}. Resuming from last.bin")
        states = resume_payload if resume_payload is not None else load_checkpoint_cpu(
            last_ckpt_path,
            weights_only=False,
            torch_module=torch_module,
        )
        if expected_manifest is not None:
            _verify_checkpoint_manifest_compatibility(last_ckpt_path, states, expected_manifest)

        model_state = _strip_ddp_prefix_dict(states["model"])
        model.load_state_dict(model_state)
        if optimizer is not None and "optimizer" in states and states["optimizer"] is not None:
            optimizer.load_state_dict(states["optimizer"])
        if scheduler is not None and "scheduler" in states and states["scheduler"] is not None:
            scheduler.load_state_dict(states["scheduler"])
        if scaler is not None:
            scaler_state = states.get("scaler", states.get("grad_scaler"))
            if scaler_state is not None:
                scaler.load_state_dict(scaler_state)

        current_step = int(states.get("step", states.get("global_step", 0)))
        return current_step

    if mode in {"init_weights", "init_encoder"} and initial_checkpoint is None:
        raise ValueError(
            f"resume_mode={mode!r} requires a non-None initial_checkpoint."
        )

    if initial_checkpoint is None:
        return 0

    if initial_checkpoint.lower() == "occ-canine-v1":
        print("Initializing encoder from HF (christianvedel/OccCANINE)")
        if hub_loader is None:
            from histocc.model_assets import CANINEOccupationClassifier_hub

            hub_loader = CANINEOccupationClassifier_hub.from_pretrained

        encoder = hub_loader("christianvedel/OccCANINE")
        try:
            if hasattr(encoder, "basemodel") and hasattr(encoder.basemodel, "state_dict"):
                encoder_state_dict = encoder.basemodel.state_dict()
            elif hasattr(encoder, "encoder") and hasattr(encoder.encoder, "state_dict"):
                encoder_state_dict = encoder.encoder.state_dict()
            else:
                raw_sd = encoder.state_dict()
                encoder_state_dict = {
                    (k[len("basemodel.") :] if k.startswith("basemodel.") else k): v
                    for k, v in raw_sd.items()
                    if not k.startswith("out.")
                }

            model.encoder.load_state_dict(encoder_state_dict, strict=False)

            # Copy linear head ONLY when not encoder-only AND head shapes match.
            if (
                not only_encoder
                and hasattr(model, "linear_decoder")
                and hasattr(encoder, "out")
            ):
                out_sd = encoder.out.state_dict()
                lin_sd = model.linear_decoder.state_dict()
                if (
                    "weight" in out_sd
                    and "weight" in lin_sd
                    and _tensor_shapes_match(out_sd["weight"], lin_sd["weight"])
                    and (
                        "bias" not in out_sd
                        or "bias" not in lin_sd
                        or _tensor_shapes_match(out_sd["bias"], lin_sd["bias"])
                    )
                ):
                    model.linear_decoder.load_state_dict(out_sd)
                else:
                    print(
                        "Skipping occ-canine-v1 linear_decoder head initialization due to "
                        "incompatible output class count; keeping freshly initialized head."
                    )
        finally:
            del encoder

        return 0

    print(f"Initializing model from {initial_checkpoint}")
    states = load_checkpoint_cpu(
        initial_checkpoint,
        weights_only=False,
        torch_module=torch_module,
    )

    if expected_manifest is not None and not only_encoder:
        _verify_checkpoint_manifest_compatibility(initial_checkpoint, states, expected_manifest)

    raw_model_state = (
        states["model"]
        if isinstance(states, Mapping) and isinstance(states.get("model"), Mapping)
        else states
    )
    model_state = _strip_ddp_prefix_dict(raw_model_state)

    if only_encoder:
        print("Only loading encoder from --initial-checkpoint")
        encoder_state_dict = {
            k[len("encoder.") :]: v
            for k, v in model_state.items()
            if isinstance(k, str) and k.startswith("encoder.")
        }
        if not encoder_state_dict:
            encoder_state_dict = {
                k[len("basemodel.") :]: v
                for k, v in model_state.items()
                if isinstance(k, str) and k.startswith("basemodel.")
            }
        if not encoder_state_dict:
            raise KeyError(
                f"No 'encoder.*' or 'basemodel.*' keys found in checkpoint {initial_checkpoint}."
            )
        model.encoder.load_state_dict(encoder_state_dict)
    else:
        model.load_state_dict(model_state)

    return 0


def extract_inference_state_dict(
    model_or_checkpoint: Any,
    *,
    manifest: ArtifactManifest | None = None,
    include_manifest: bool = True,
    strip_ddp_prefix: bool = True,
) -> dict[str, Any]:
    """Extract lightweight inference-only weights (stripping optimizer/scheduler/scaler/RNG).

    Accepts either a model instance (optionally DDP-wrapped) or a checkpoint dict.
    """
    if isinstance(model_or_checkpoint, Mapping):
        return extract_inference_weights(
            model_or_checkpoint,
            manifest=manifest,
            include_manifest=include_manifest,
            strip_ddp_prefix=strip_ddp_prefix,
        )

    unwrapped = getattr(model_or_checkpoint, "module", model_or_checkpoint)
    if hasattr(unwrapped, "state_dict"):
        return extract_inference_weights(
            {"model": unwrapped.state_dict()},
            manifest=manifest,
            include_manifest=include_manifest,
            strip_ddp_prefix=strip_ddp_prefix,
        )

    raise TypeError(
        f"extract_inference_state_dict expects a checkpoint mapping or model with state_dict(), "
        f"got {type(model_or_checkpoint).__name__}."
    )


def save_inference_artifact(
    model_or_checkpoint: Any,
    output_path: str | Path,
    *,
    manifest: ArtifactManifest,
    save_manifest_sidecar: bool = True,
    torch_module: Any = None,
) -> tuple[Path, Path | None]:
    """Atomically save lightweight inference-only weights and optional JSON manifest sidecar."""
    payload = extract_inference_state_dict(
        model_or_checkpoint,
        manifest=manifest,
        include_manifest=True,
        strip_ddp_prefix=True,
    )
    weights_path = atomic_torch_save(payload, output_path, torch_module=torch_module)
    sidecar_path: Path | None = None
    if save_manifest_sidecar:
        sidecar_path = manifest.save(Path(f"{weights_path}.manifest.json"))
    return weights_path, sidecar_path


def _read_key_csv_mapping(key_csv_path: str | Path) -> dict[str, int]:
    with Path(key_csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "system_code" not in reader.fieldnames or "code" not in reader.fieldnames:
            raise ValueError(
                f"Invalid key.csv at {key_csv_path}: expected 'system_code' and 'code' columns."
            )
        return {str(row["system_code"]): int(row["code"]) for row in reader}


def check_prepared_data_cache(
    save_path: str | Path,
    *,
    expected_manifest: CacheManifest | None = None,
    required_files: Sequence[str] = ("data_train.csv", "data_val.csv", "key.csv"),
    rebuild: bool = False,
    allow_legacy_unmanifested: bool = False,
) -> tuple[dict[str, int] | None, CacheValidationResult | None]:
    """Manifest-aware cache lookup replacing unsafe file-existence reuse.

    When ``expected_manifest`` is provided:
    - Validates the directory via ``validate_or_require_rebuild`` (raising
      ``CacheManifestMismatchError`` on mismatch unless ``rebuild=True``).
    - Returns ``(mapping, validation)`` when valid, or ``(None, validation)``
      when missing or when ``rebuild=True``.

    When ``expected_manifest`` is ``None`` (legacy call sites):
    - Checks existence of ``required_files`` and returns ``(mapping, None)`` or
      ``(None, None)``.
    """
    cache_dir = Path(save_path)
    if expected_manifest is not None:
        validation = validate_or_require_rebuild(
            cache_dir,
            expected_manifest,
            required_files=required_files,
            rebuild=rebuild,
            allow_legacy_unmanifested=allow_legacy_unmanifested,
        )
        if not validation.is_valid or validation.needs_rebuild:
            return None, validation
        mapping = _read_key_csv_mapping(cache_dir / "key.csv")
        if (
            expected_manifest.label_map_digest is not None
            and compute_label_map_digest(mapping) != expected_manifest.label_map_digest
        ):
            raise CacheManifestMismatchError(
                f"Cached key.csv at {cache_dir / 'key.csv'} does not match expected "
                "label_map ordering/digest. Pass rebuild=True or use a separate directory."
            )
        return mapping, validation

    if rebuild:
        return None, None

    if not all((cache_dir / fname).is_file() for fname in required_files):
        return None, None

    return _read_key_csv_mapping(cache_dir / "key.csv"), None


def _check_if_data_prepared(save_path: str) -> dict[str, int] | None:
    mapping, _ = check_prepared_data_cache(save_path)
    return mapping


def _prepare_target_cols(
    data: Any,
    formatter: Any,
    drop_bad_rows: bool = False,
    allow_codes_shorter_than_block_size: bool = False,
) -> Any:
    """Legacy target column validator preserved for existing HISCO/v1 callers."""
    from histocc.formatter.constants import EOS_IDX

    # All cases of space (' ') are cast to NaN
    for target_col in formatter.target_cols:
        data[target_col] = data[target_col].replace(" ", None)

    # First column should not contain any NaN -> use the '?' token instead (legacy mode only)
    data[formatter.target_cols[0]] = data[formatter.target_cols[0]].fillna("?")

    passes_formatter: list[bool] = []
    len_less_than_block_size: list[int] = []

    for i in range(len(data)):
        try:
            formatted = formatter.transform_label(data.iloc[i])
            passes_formatter.append(True)

            if EOS_IDX in formatted[:-1]:
                if (
                    data.iloc[i][formatter.target_cols[0]] == "?"
                    and EOS_IDX not in formatted[(formatter.block_size + 1) : -1]
                ):
                    pass
                else:
                    len_less_than_block_size.append(i)
        except Exception:  # pylint: disable=W0703
            passes_formatter.append(False)

        if (i + 1) % 10_000 == 0:
            print(f"Scanned {i + 1:,} of {len(data):,} observations.")

    bad_cases = len(passes_formatter) - sum(passes_formatter)

    if bad_cases > 0:
        if drop_bad_rows:
            print(f"Dropping {bad_cases} cases of labels not fit for formatter.")
            data = data[passes_formatter]
        else:
            raise ValueError(
                f"{bad_cases} bad cases of labels (of {len(data)}). "
                "If you to omit these rows, specify --drop-bad-labels"
            )

    if len(len_less_than_block_size) > 0:
        if allow_codes_shorter_than_block_size:
            print(
                f"{len(len_less_than_block_size):,} cases of labels shorter than block size. "
                "Assuming such codes are allowed since --allow-codes-shorter-than-block-size was specified."
            )
        else:
            raise ValueError(
                f"{len(len_less_than_block_size):,} cases of labels shorter than block size, "
                "which may indicate that leading zeroes have been dropped by accident. "
                "If these cases are exptected, specify --allow-codes-shorter-than-block-size "
                f"\nExample rows: {data.iloc[len_less_than_block_size].head(10)}"
            )

    return data


# Compatibility alias for callers referring to setup_target_cols.
setup_target_cols = _prepare_target_cols


def _validate_occupational_data_path(
    path: str | os.PathLike,
    *,
    role: str = "dataset",
) -> Path:
    """Reject obsolete OCCPAST occupational datasets during target/scheme loading."""
    try:
        from ..provenance import validate_no_occpast_occupational_path

        return validate_no_occpast_occupational_path(path, role=role)
    except ImportError:
        resolved = Path(os.path.realpath(os.fspath(path)))
        occpast_root = Path(os.path.realpath(Path(__file__).resolve().parents[2]))
        resolved_str = str(resolved).lower()
        forbidden_markers = ("old_pst_data", "training_data_other", "updatedpst2codedict")
        if any(marker in resolved_str for marker in forbidden_markers):
            raise ValueError(
                f"Disallowed obsolete occupational {role} path: {resolved}. "
                "Occupational supervision and schemes must come from /home/alexis/pst2-training-pipeline."
            )
        try:
            rel = resolved.relative_to(occpast_root)
        except ValueError:
            return resolved
        rel_parts = [part.lower() for part in rel.parts]
        if rel_parts and (
            rel_parts[0] in {"data", "predictions"}
            or (len(rel_parts) >= 2 and rel_parts[0] == "histocc" and rel_parts[1] == "data")
        ):
            raise ValueError(
                f"Refusing to load OCCPAST occupational {role} path '{resolved}'. "
                "Occupational supervision and schemes must come from /home/alexis/pst2-training-pipeline."
            )
        return resolved


def prepare_finetuning_data(
    dataset: Any,
    input_col: str,
    formatter: Any,
    save_path: str,
    share_val: float,
    language: str = "unk",
    language_col: str | None = None,
    drop_bad_rows: bool = False,
    allow_codes_shorter_than_block_size: bool = False,
    *,
    profile: str | InputProfile | None = None,
    lookup: Any = None,
    expected_lookup_sha256: str | None = None,
    scheme_csv_path: str | os.PathLike | None = None,
    scheme_code_col: str | None = None,
    split_seed: int = 42,
    split_col: str | None = "split",
    source_version: str = "",
    rebuild_cache: bool = False,
    strict_csv_contract: bool = False,
    allow_legacy_unmanifested: bool = False,
    allowed_data_root: str | os.PathLike | None = None,
    allowlist_manifest: str | os.PathLike | Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Prepare training/validation CSVs & key mapping for fine-tuning.

    Routes through the consolidated A2/A3 service (``histocc.target_prep``) when
    ``profile='pst2_v2'`` (or when a pinned ``lookup`` / ``scheme_csv_path`` /
    explicit ``profile`` is supplied). Preserves exact legacy behavior when
    called with the legacy signature.
    """
    if len(getattr(formatter, "target_cols", ())) > HARD_MAX_PREDICTED_CODES:
        raise ValueError(
            f"formatter.target_cols has {len(formatter.target_cols)} slots, "
            f"exceeding hard maximum {HARD_MAX_PREDICTED_CODES}."
        )
    if getattr(formatter, "max_num_codes", 1) > HARD_MAX_PREDICTED_CODES:
        raise ValueError(
            f"formatter.max_num_codes={formatter.max_num_codes} exceeds hard maximum {HARD_MAX_PREDICTED_CODES}."
        )
    if isinstance(dataset, (str, os.PathLike)):
        _validate_occupational_data_path(dataset, role="dataset")
        if allowed_data_root is not None:
            from ..provenance import validate_repo_data_path

            validate_repo_data_path(
                dataset,
                allowed_data_root=allowed_data_root,
                role="dataset",
                allowlist_manifest=allowlist_manifest,
            )
    if scheme_csv_path is not None:
        _validate_occupational_data_path(scheme_csv_path, role="scheme_csv")
        if allowed_data_root is not None:
            from ..provenance import validate_repo_data_path

            validate_repo_data_path(
                scheme_csv_path,
                allowed_data_root=allowed_data_root,
                role="scheme_csv",
                allowlist_manifest=allowlist_manifest,
            )
        if scheme_code_col is None:
            raise ValueError(
                "scheme_code_col must be specified explicitly when scheme_csv_path is provided "
                "(never infer scheme column 0 silently)."
            )
    if isinstance(lookup, (str, os.PathLike)):
        _validate_occupational_data_path(lookup, role="pst2_lookup")
        if allowed_data_root is not None:
            from ..provenance import validate_repo_data_path

            validate_repo_data_path(
                lookup,
                allowed_data_root=allowed_data_root,
                role="pst2_lookup",
                allowlist_manifest=allowlist_manifest,
            )

    if (
        profile is not None
        or lookup is not None
        or scheme_csv_path is not None
        or getattr(formatter, "fixed_width_zero_pad", False)
    ):
        from ..target_prep import prepare_and_write_finetuning_data

        resolved_profile = (
            get_input_profile(profile)
            if profile is not None
            else get_input_profile(PST2_V2_PROFILE)
        )
        artifacts = prepare_and_write_finetuning_data(
            dataset=dataset,
            save_path=save_path,
            profile=resolved_profile,
            input_col=input_col,
            target_cols=list(formatter.target_cols),
            share_val=share_val,
            split_seed=split_seed,
            split_col=split_col,
            language=language,
            language_col=language_col,
            lookup=lookup,
            expected_lookup_sha256=expected_lookup_sha256,
            scheme_csv_path=scheme_csv_path,
            scheme_code_col=scheme_code_col,
            slot_capacity=getattr(formatter, "slot_capacity", formatter.max_num_codes),
            component_width=formatter.block_size,
            formatter=formatter,
            strict_csv_contract=strict_csv_contract,
            drop_bad_rows=drop_bad_rows,
            allow_codes_shorter_than_block_size=allow_codes_shorter_than_block_size,
            source_version=source_version,
            rebuild_cache=rebuild_cache,
            allow_legacy_unmanifested=allow_legacy_unmanifested,
            allowed_data_root=allowed_data_root,
            allowlist_manifest=allowlist_manifest,
        )
        return artifacts.label_map

    # Legacy compatibility path.
    import pandas as pd

    if not os.path.isdir(save_path):
        print(f"Creating fine-tuning directory {save_path}")
        os.makedirs(save_path, exist_ok=False)
    else:
        mapping = _check_if_data_prepared(save_path)
        if mapping is not None and not rebuild_cache:
            print(f"Prepared data exists at {save_path}, using that")
            return mapping

    if isinstance(dataset, (str, os.PathLike)):
        data: pd.DataFrame = pd.read_csv(dataset, dtype=str)
    elif isinstance(dataset, pd.DataFrame):
        data = dataset.copy()
    else:
        raise ValueError(f"Expected dataset to be a str or pd.DataFrame, got {type(dataset)}")

    if language_col is None:
        data["lang"] = language
    else:
        data["lang"] = data[language_col]

    data = data[[input_col, *formatter.target_cols, "lang"]]
    data = data.rename(columns={input_col: "occ1"})

    data = _prepare_target_cols(
        data=data,
        formatter=formatter,
        drop_bad_rows=drop_bad_rows,
        allow_codes_shorter_than_block_size=allow_codes_shorter_than_block_size,
    )

    unique_values = pd.unique(data[formatter.target_cols].values.ravel())
    unique_values = [val for val in unique_values if val is not None]

    mapping = {code: i for i, code in enumerate(unique_values)}
    mapping_df = pd.DataFrame(mapping.items(), columns=["system_code", "code"])

    data_val = data.sample(int(len(data) * share_val), random_state=split_seed)
    data_train = data.drop(data_val.index)
    data_train = data_train.sample(frac=1, random_state=split_seed).reset_index(drop=True)

    data_train.to_csv(os.path.join(save_path, "data_train.csv"), index=False)
    data_val.to_csv(os.path.join(save_path, "data_val.csv"), index=False)
    mapping_df.to_csv(os.path.join(save_path, "key.csv"), index=False)

    return mapping


def setup_finetuning_datasets(
    target_cols: list[str],
    save_path: str,
    formatter: Any,
    tokenizer: Any,
    num_classes_flat: int,
    map_code_label: dict[str, int],
    *,
    input_profile: str | InputProfile | None = None,
    max_input_len: int = 128,
) -> tuple[Any, Any]:
    from histocc.dataloader import OccDatasetMixerInMemMultipleFiles

    extra_kwargs: dict[str, Any] = {}
    if input_profile is not None:
        extra_kwargs["input_profile"] = input_profile

    dataset_train = OccDatasetMixerInMemMultipleFiles(
        fnames_data=[os.path.join(save_path, "data_train.csv")],
        formatter=formatter,
        tokenizer=tokenizer,
        max_input_len=max_input_len,
        num_classes_flat=num_classes_flat,
        training=True,
        target_cols=target_cols,
        map_code_label=map_code_label,
        **extra_kwargs,
    )

    dataset_val = OccDatasetMixerInMemMultipleFiles(
        fnames_data=[os.path.join(save_path, "data_val.csv")],
        formatter=formatter,
        tokenizer=tokenizer,
        max_input_len=max_input_len,
        num_classes_flat=num_classes_flat,
        training=False,
        target_cols=target_cols,
        map_code_label=map_code_label,
        **extra_kwargs,
    )

    return dataset_train, dataset_val


__all__ = [
    "VALID_RESUME_MODES",
    "_check_if_data_prepared",
    "_prepare_target_cols",
    "atomic_torch_save",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_text",
    "check_prepared_data_cache",
    "extract_inference_state_dict",
    "load_checkpoint_cpu",
    "load_states",
    "prepare_finetuning_data",
    "save_inference_artifact",
    "setup_finetuning_datasets",
    "setup_target_cols",
]
