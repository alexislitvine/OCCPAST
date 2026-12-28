"""Independent OCCMOD 5-dimension, 28-leaf multi-label training package.

All public modules are pure-Python + NumPy importable without PyTorch,
transformers, or pandas so schemas, data contracts, annotation masks,
losses, metrics, schedules, and manifests can be validated anywhere.
"""

from __future__ import annotations

from .data import (
    ALT_ANNOTATED_COL,
    DEFAULT_ANNOTATED_COL,
    DEFAULT_FAMILY_ID_COL,
    DEFAULT_INPUT_COL,
    DEFAULT_LABEL_COL,
    DEFAULT_LANG_COL,
    DEFAULT_ORIGIN_COL,
    DEFAULT_ROW_ID_COL,
    DEFAULT_SOURCE_COL,
    DEFAULT_SPLIT_COL,
    OccmodBatchCollator,
    OccmodContractError,
    OccmodDataset,
    OccmodDatasetSummary,
    OccmodRecord,
    load_occmod_records,
    split_occmod_records_by_column,
    validate_occmod_split_integrity,
)
from .engine import (
    compute_occmod_training_schedule,
    evaluate_occmod,
    train_occmod,
    validate_occmod_save_path,
)
from .loss import (
    DEFAULT_DIMENSION_SLICES,
    MaskedOccmodBCELoss,
    compute_masked_multilabel_bce_numpy,
    compute_occmod_pos_weights,
)
from .metrics import (
    OccmodMetricAccumulator,
    select_occmod_checkpoint,
    tune_occmod_thresholds,
)
from .model import (
    CANINEOccmodClassifier,
    DEFAULT_OCCMOD_MANIFEST_FILENAME,
    OCCMOD_MANIFEST_VERSION,
    OCCMOD_MODEL_TYPE,
    OCCMOD_TASK_NAME,
    OccmodArtifactManifest,
    extract_occmod_inference_weights,
    load_occmod_checkpoint,
    load_occmod_encoder_weights,
    save_occmod_inference_artifact,
)
from .schema import (
    OCCMOD_CONTRACT_VERSION,
    OCCMOD_DIMENSIONS,
    OCCMOD_DIMENSION_LEAF_COUNTS,
    OCCMOD_DIMENSION_NAMES,
    OCCMOD_TOTAL_LEAVES,
    OccmodLeaf,
    OccmodSchema,
    OccmodSchemaError,
    build_synthetic_occmod_schema,
)

__all__ = [
    # Schema
    "OCCMOD_CONTRACT_VERSION",
    "OCCMOD_DIMENSIONS",
    "OCCMOD_DIMENSION_LEAF_COUNTS",
    "OCCMOD_DIMENSION_NAMES",
    "OCCMOD_TOTAL_LEAVES",
    "OccmodLeaf",
    "OccmodSchema",
    "OccmodSchemaError",
    "build_synthetic_occmod_schema",
    # Data & masking
    "ALT_ANNOTATED_COL",
    "DEFAULT_ANNOTATED_COL",
    "DEFAULT_FAMILY_ID_COL",
    "DEFAULT_INPUT_COL",
    "DEFAULT_LABEL_COL",
    "DEFAULT_LANG_COL",
    "DEFAULT_ORIGIN_COL",
    "DEFAULT_ROW_ID_COL",
    "DEFAULT_SOURCE_COL",
    "DEFAULT_SPLIT_COL",
    "OccmodBatchCollator",
    "OccmodContractError",
    "OccmodDataset",
    "OccmodDatasetSummary",
    "OccmodRecord",
    "load_occmod_records",
    "split_occmod_records_by_column",
    "validate_occmod_split_integrity",
    # Loss
    "DEFAULT_DIMENSION_SLICES",
    "MaskedOccmodBCELoss",
    "compute_masked_multilabel_bce_numpy",
    "compute_occmod_pos_weights",
    # Metrics
    "OccmodMetricAccumulator",
    "select_occmod_checkpoint",
    "tune_occmod_thresholds",
    # Model & manifest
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
    # Engine
    "compute_occmod_training_schedule",
    "evaluate_occmod",
    "train_occmod",
    "validate_occmod_save_path",
]
