"""Independent CANINE + 5-head multi-label OCCMOD model and artifact manifest.

Pure-Python importable without PyTorch/transformers.
Architecture:
- Shared CANINE encoder (reusing ``histocc.model_assets.getModel`` conventions).
- Dropout layer on pooled encoder representation (``pooler`` or attention-masked ``mean``).
- Five independent linear heads in ``nn.ModuleDict``:
  - ``E``: 5 sigmoid logits (employer relationship)
  - ``L``: 8 sigmoid logits (location)
  - ``P``: 3 sigmoid logits (payment)
  - ``Q``: 8 sigmoid logits (qualification)
  - ``R``: 4 sigmoid logits (periodicity)
  Total: 28 independent sigmoid logits preserving within-dimension multi-label cases.

Completely decoupled from PST2 seq2seq decoders, PST2 flat heads, and HISCO heads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Mapping

try:
    import torch
    from torch import nn, Tensor
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python environment without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]
    _HAS_TORCH = False

from ..input_profiles import DEFAULT_MAX_INPUT_LEN, PST2_V2_PROFILE
from ..layers.decoder import compute_canine_downsampled_padding_mask
from ..model_assets import (
    _resolve_encoder_downsampling_rate,
    _resolve_encoder_hidden_size,
    getModel,
)
from ..utils.io import (
    _strip_ddp_prefix_dict,
    atomic_torch_save,
    atomic_write_json,
    load_checkpoint_cpu,
)
from .schema import (
    OCCMOD_DIMENSIONS,
    OCCMOD_TOTAL_LEAVES,
    OccmodSchema,
    OccmodSchemaError,
)

OCCMOD_TASK_NAME = "occmod_multilabel"
OCCMOD_MODEL_TYPE = "canine_occmod_5head"
OCCMOD_MANIFEST_VERSION = "occmod_artifact_manifest_v1"
DEFAULT_OCCMOD_MANIFEST_FILENAME = "occmod_artifact_manifest.json"
_VALID_POOLING_MODES = frozenset({"pooler", "mean"})

_ModuleBase = nn.Module if _HAS_TORCH else object


def _require_torch(feature: str) -> None:
    if not _HAS_TORCH:
        raise ImportError(f"PyTorch is required for {feature}, but 'torch' is not installed.")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class OccmodArtifactManifest:
    """Versioned model artifact manifest for independent OCCMOD checkpoints."""

    schema: OccmodSchema
    model_domain: str = "Multilingual_CANINE"
    encoder_revision: str = "google/canine-s"
    tokenizer_revision: str = "google/canine-s"
    input_profile: str = PST2_V2_PROFILE
    max_input_len: int = DEFAULT_MAX_INPUT_LEN
    dropout_rate: float = 0.1
    pooling: str = "pooler"
    thresholds: dict[str, float] = field(default_factory=dict)
    task: str = OCCMOD_TASK_NAME
    model_type: str = OCCMOD_MODEL_TYPE
    manifest_version: str = OCCMOD_MANIFEST_VERSION
    created_at_utc: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        if self.pooling not in _VALID_POOLING_MODES:
            raise ValueError(
                f"Unsupported pooling mode {self.pooling!r}; expected one of {sorted(_VALID_POOLING_MODES)}."
            )
        if not (0.0 <= float(self.dropout_rate) < 1.0):
            raise ValueError(f"dropout_rate must lie in [0, 1), got {self.dropout_rate!r}.")
        if self.task != OCCMOD_TASK_NAME:
            raise ValueError(f"OccmodArtifactManifest.task must be {OCCMOD_TASK_NAME!r}, got {self.task!r}.")
        if self.model_type != OCCMOD_MODEL_TYPE:
            raise ValueError(
                f"OccmodArtifactManifest.model_type must be {OCCMOD_MODEL_TYPE!r}, got {self.model_type!r}."
            )
        if not self.thresholds:
            resolved = {code: 0.5 for code in self.schema.codes}
            object.__setattr__(self, "thresholds", resolved)
        else:
            vec = self.schema.resolve_thresholds(self.thresholds, is_logits=False)
            resolved = {
                self.schema.leaves[idx].code: float(vec[idx])
                for idx in range(OCCMOD_TOTAL_LEAVES)
            }
            object.__setattr__(self, "thresholds", resolved)

    def with_thresholds(self, thresholds: Mapping[str, float] | float) -> "OccmodArtifactManifest":
        vec = self.schema.resolve_thresholds(thresholds, is_logits=False)
        resolved = {
            self.schema.leaves[idx].code: float(vec[idx])
            for idx in range(OCCMOD_TOTAL_LEAVES)
        }
        return OccmodArtifactManifest(
            schema=self.schema,
            model_domain=self.model_domain,
            encoder_revision=self.encoder_revision,
            tokenizer_revision=self.tokenizer_revision,
            input_profile=self.input_profile,
            max_input_len=self.max_input_len,
            dropout_rate=self.dropout_rate,
            pooling=self.pooling,
            thresholds=resolved,
            task=self.task,
            model_type=self.model_type,
            manifest_version=self.manifest_version,
            created_at_utc=self.created_at_utc,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "task": self.task,
            "model_type": self.model_type,
            "model_domain": self.model_domain,
            "encoder_revision": self.encoder_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "input_profile": self.input_profile,
            "max_input_len": int(self.max_input_len),
            "dropout_rate": float(self.dropout_rate),
            "pooling": self.pooling,
            "schema_digest": self.schema.schema_digest,
            "schema": self.schema.to_dict(),
            "thresholds": dict(self.thresholds),
            "created_at_utc": self.created_at_utc,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OccmodArtifactManifest":
        if not isinstance(payload, Mapping):
            raise OccmodSchemaError(
                f"OccmodArtifactManifest payload must be a mapping, got {type(payload).__name__}."
            )
        raw_schema = payload.get("schema")
        if raw_schema is None:
            raise OccmodSchemaError("OccmodArtifactManifest is missing required 'schema' field.")
        schema = OccmodSchema.from_dict(raw_schema)
        declared_digest = payload.get("schema_digest")
        if declared_digest is not None and str(declared_digest).strip().lower() != schema.schema_digest.lower():
            raise OccmodSchemaError(
                f"OccmodArtifactManifest schema_digest mismatch: declared {declared_digest!r}, "
                f"schema computed {schema.schema_digest!r}."
            )
        return cls(
            schema=schema,
            model_domain=str(payload.get("model_domain", "Multilingual_CANINE")),
            encoder_revision=str(payload.get("encoder_revision", "google/canine-s")),
            tokenizer_revision=str(payload.get("tokenizer_revision", "google/canine-s")),
            input_profile=str(payload.get("input_profile", PST2_V2_PROFILE)),
            max_input_len=int(payload.get("max_input_len", DEFAULT_MAX_INPUT_LEN)),
            dropout_rate=float(payload.get("dropout_rate", 0.1)),
            pooling=str(payload.get("pooling", "pooler")),
            thresholds=dict(payload.get("thresholds") or {}),
            task=str(payload.get("task", OCCMOD_TASK_NAME)),
            model_type=str(payload.get("model_type", OCCMOD_MODEL_TYPE)),
            manifest_version=str(payload.get("manifest_version", OCCMOD_MANIFEST_VERSION)),
            created_at_utc=str(payload.get("created_at_utc") or _utc_now_iso()),
        )

    def save(self, path: str | Path) -> Path:
        return atomic_write_json(self.to_dict(), path)

    @classmethod
    def load(cls, path: str | Path) -> "OccmodArtifactManifest":
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"OCCMOD artifact manifest not found: {file_path}")
        with file_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)


class CANINEOccmodClassifier(_ModuleBase):
    """CANINE encoder with five independent multi-label modifier heads (28 sigmoid logits)."""

    def __init__(
        self,
        schema: OccmodSchema,
        *,
        model_domain: str = "Multilingual_CANINE",
        dropout_rate: float = 0.1,
        pooling: str = "pooler",
        encoder: Any | None = None,
    ) -> None:
        _require_torch("CANINEOccmodClassifier")
        if pooling not in _VALID_POOLING_MODES:
            raise ValueError(
                f"Unsupported pooling mode {pooling!r}; expected one of {sorted(_VALID_POOLING_MODES)}."
            )
        if not (0.0 <= float(dropout_rate) < 1.0):
            raise ValueError(f"dropout_rate must lie in [0, 1), got {dropout_rate!r}.")

        super().__init__()
        self.schema: OccmodSchema = schema
        self.model_domain: str = str(model_domain)
        self.dropout_rate: float = float(dropout_rate)
        self.pooling: str = str(pooling)
        self.num_labels: int = OCCMOD_TOTAL_LEAVES

        self.encoder = encoder if encoder is not None else getModel(self.model_domain)
        hidden_size = _resolve_encoder_hidden_size(self.encoder)
        self.hidden_size: int = hidden_size
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.heads = nn.ModuleDict(
            {
                dim: nn.Linear(hidden_size, len(schema.leaves_for_dimension(dim)))
                for dim in OCCMOD_DIMENSIONS
            }
        )

    def resize_token_embeddings(self, n: int) -> None:
        """No-op: CANINE uses hash embeddings and must never be resized."""
        del n

    def _pool(self, outputs: Any, attention_mask: Tensor | None) -> Tensor:
        pooler_output = getattr(outputs, "pooler_output", None)
        if self.pooling == "pooler" and pooler_output is not None:
            return pooler_output

        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None:
            if pooler_output is not None:
                return pooler_output
            raise ValueError("Encoder output is missing both 'pooler_output' and 'last_hidden_state'.")

        if attention_mask is None:
            return hidden.mean(dim=1)

        if int(hidden.size(1)) == int(attention_mask.size(1)):
            valid = (attention_mask > 0).to(device=hidden.device, dtype=hidden.dtype)
        else:
            rate = _resolve_encoder_downsampling_rate(self.encoder)
            pad_mask = compute_canine_downsampled_padding_mask(
                attention_mask,
                memory_len=int(hidden.size(1)),
                downsampling_rate=rate,
            )
            valid = (~pad_mask).to(device=hidden.device, dtype=hidden.dtype)

        denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (hidden * valid.unsqueeze(-1)).sum(dim=1) / denom

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        return_dict: bool = False,
    ) -> Tensor | dict[str, Any]:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        pooled = self._pool(outputs, attention_mask)
        pooled_drop = self.dropout(pooled)
        dim_logits = {
            dim: self.heads[dim](pooled_drop)
            for dim in OCCMOD_DIMENSIONS
        }
        logits = torch.cat([dim_logits[dim] for dim in OCCMOD_DIMENSIONS], dim=-1)
        if return_dict:
            return {
                "logits": logits,
                "dimension_logits": dim_logits,
                "pooled_output": pooled,
            }
        return logits

    def predict_proba(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Return independent per-leaf sigmoid probabilities ``[B, 28]`` (never softmax)."""
        logits = self.forward(input_ids=input_ids, attention_mask=attention_mask, return_dict=False)
        return torch.sigmoid(logits)


def load_occmod_encoder_weights(
    model: Any,
    checkpoint_path: str,
    *,
    torch_module: Any = None,
    hub_loader: Callable[[str], Any] | None = None,
) -> None:
    """Warm-start ONLY ``model.encoder`` from ``occ-canine-v1`` or a local ``.bin`` checkpoint.

    Never copies PST2 or HISCO classification/decoder heads into OCCMOD's 5 heads.
    """
    if str(checkpoint_path).strip().lower() == "occ-canine-v1":
        if hub_loader is None:
            from ..model_assets import CANINEOccupationClassifier_hub

            hub_loader = CANINEOccupationClassifier_hub.from_pretrained
        hub_model = hub_loader("christianvedel/OccCANINE")
        try:
            if hasattr(hub_model, "basemodel") and hasattr(hub_model.basemodel, "state_dict"):
                encoder_sd = hub_model.basemodel.state_dict()
            elif hasattr(hub_model, "encoder") and hasattr(hub_model.encoder, "state_dict"):
                encoder_sd = hub_model.encoder.state_dict()
            else:
                raw_sd = hub_model.state_dict()
                encoder_sd = {
                    (k[len("basemodel.") :] if k.startswith("basemodel.") else k): v
                    for k, v in raw_sd.items()
                    if not k.startswith("out.")
                }
            model.encoder.load_state_dict(encoder_sd, strict=False)
        finally:
            del hub_model
        return

    states = load_checkpoint_cpu(checkpoint_path, weights_only=False, torch_module=torch_module)
    raw_model_sd = (
        states["model"]
        if isinstance(states, Mapping) and isinstance(states.get("model"), Mapping)
        else states
    )
    model_sd = _strip_ddp_prefix_dict(raw_model_sd)

    encoder_sd = {
        k[len("encoder.") :]: v
        for k, v in model_sd.items()
        if isinstance(k, str) and k.startswith("encoder.")
    }
    if not encoder_sd:
        encoder_sd = {
            k[len("basemodel.") :]: v
            for k, v in model_sd.items()
            if isinstance(k, str) and k.startswith("basemodel.")
        }
    if not encoder_sd:
        raise KeyError(
            f"No 'encoder.*' or 'basemodel.*' weights found in checkpoint {checkpoint_path}."
        )
    model.encoder.load_state_dict(encoder_sd, strict=True)


def extract_occmod_inference_weights(
    model_or_checkpoint: Any,
    manifest: OccmodArtifactManifest,
) -> dict[str, Any]:
    """Extract lightweight OCCMOD inference payload (stripping optimizer/scheduler/scaler/RNG)."""
    if isinstance(model_or_checkpoint, Mapping):
        raw_sd = (
            model_or_checkpoint["model"]
            if isinstance(model_or_checkpoint.get("model"), Mapping)
            else model_or_checkpoint
        )
    else:
        unwrapped = getattr(model_or_checkpoint, "module", model_or_checkpoint)
        if not hasattr(unwrapped, "state_dict"):
            raise TypeError(
                f"Expected model with state_dict() or checkpoint mapping, got {type(model_or_checkpoint).__name__}."
            )
        raw_sd = unwrapped.state_dict()
    return {
        "model": _strip_ddp_prefix_dict(raw_sd),
        "occmod_manifest": manifest.to_dict(),
    }


def save_occmod_inference_artifact(
    model_or_checkpoint: Any,
    output_path: str | Path,
    manifest: OccmodArtifactManifest,
    *,
    save_manifest_sidecar: bool = True,
    torch_module: Any = None,
) -> tuple[Path, Path | None]:
    """Atomically save lightweight OCCMOD inference weights and JSON manifest sidecar."""
    payload = extract_occmod_inference_weights(model_or_checkpoint, manifest)
    weights_path = atomic_torch_save(payload, output_path, torch_module=torch_module)
    sidecar_path: Path | None = None
    if save_manifest_sidecar:
        sidecar_path = manifest.save(Path(weights_path).parent / DEFAULT_OCCMOD_MANIFEST_FILENAME)
    return weights_path, sidecar_path


def load_occmod_checkpoint(
    checkpoint_path: str | Path,
    *,
    expected_schema: OccmodSchema | None = None,
    model: Any | None = None,
    torch_module: Any = None,
) -> tuple[dict[str, Any], OccmodArtifactManifest | None]:
    """Load an OCCMOD checkpoint CPU-first and verify its manifest/schema digest."""
    path = Path(checkpoint_path)
    states = load_checkpoint_cpu(path, weights_only=False, torch_module=torch_module)
    if not isinstance(states, Mapping):
        raise ValueError(f"Expected checkpoint dict at {path}, got {type(states).__name__}.")

    manifest: OccmodArtifactManifest | None = None
    raw_manifest = states.get("occmod_manifest")
    if isinstance(raw_manifest, Mapping):
        manifest = OccmodArtifactManifest.from_dict(raw_manifest)
    else:
        sidecar = path.parent / DEFAULT_OCCMOD_MANIFEST_FILENAME
        if sidecar.is_file():
            manifest = OccmodArtifactManifest.load(sidecar)

    if expected_schema is not None:
        if manifest is None:
            raise OccmodSchemaError(
                f"Checkpoint {path} has no occmod_artifact_manifest; refusing to load without schema verification."
            )
        if manifest.schema.schema_digest != expected_schema.schema_digest:
            raise OccmodSchemaError(
                f"Checkpoint schema_digest {manifest.schema.schema_digest!r} does not match "
                f"expected schema_digest {expected_schema.schema_digest!r}."
            )

    if model is not None:
        raw_sd = states["model"] if isinstance(states.get("model"), Mapping) else states
        model.load_state_dict(_strip_ddp_prefix_dict(raw_sd), strict=True)

    return dict(states), manifest


__all__ = [
    "CANINEOccmodClassifier",
    "DEFAULT_OCCMOD_MANIFEST_FILENAME",
    "OCCMOD_MANIFEST_VERSION",
    "OCCMOD_MODEL_TYPE",
    "OCCMOD_TASK_NAME",
    "OccmodArtifactManifest",
    "extract_occmod_inference_weights",
    "load_occmod_checkpoint",
    "load_occmod_encoder_weights",
    "save_occmod_inference_artifact",
]
