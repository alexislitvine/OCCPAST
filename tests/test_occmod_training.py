"""Targeted unit and contract tests for independent OCCMOD training support.

Uses ONLY synthetic placeholder schemas (E1..E5, L1..L8, P1..P3, Q1..Q8, R1..R4)
and temporary CSV/JSON files created inside ``tempfile.TemporaryDirectory()``.
No real external taxonomy labels or private training rows are stored here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
    from torch import nn
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False

from histocc.occmod import (
    CANINEOccmodClassifier,
    DEFAULT_OCCMOD_MANIFEST_FILENAME,
    OCCMOD_DIMENSIONS,
    OCCMOD_DIMENSION_LEAF_COUNTS,
    OCCMOD_TOTAL_LEAVES,
    MaskedOccmodBCELoss,
    OccmodArtifactManifest,
    OccmodBatchCollator,
    OccmodContractError,
    OccmodDataset,
    OccmodMetricAccumulator,
    OccmodSchema,
    OccmodSchemaError,
    build_synthetic_occmod_schema,
    compute_masked_multilabel_bce_numpy,
    compute_occmod_pos_weights,
    compute_occmod_training_schedule,
    load_occmod_checkpoint,
    load_occmod_encoder_weights,
    load_occmod_records,
    save_occmod_inference_artifact,
    select_occmod_checkpoint,
    split_occmod_records_by_column,
    tune_occmod_thresholds,
    validate_occmod_save_path,
    validate_occmod_split_integrity,
)
from histocc.provenance import ProvenanceError
import train_occmod


def _write_csv(path: Path, headers: list[str], rows: list[dict[str, object]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def _make_binary_row(
    schema: OccmodSchema,
    *,
    row_id: str,
    family_id: str,
    split: str,
    lang: str,
    occ1: str,
    annotated: object,
    active_codes: list[str] | tuple[str, ...] = (),
    blank_cols: set[str] | None = None,
    origin: str = "synthetic",
) -> dict[str, object]:
    row: dict[str, object] = {
        "row_id": row_id,
        "family_id": family_id,
        "split": split,
        "lang": lang,
        "origin": origin,
        "occ1": occ1,
    }
    if annotated is not None:
        row["occmod_annotated"] = annotated
    active = set(active_codes)
    blanks = blank_cols or set()
    for leaf in schema.leaves:
        if leaf.column in blanks:
            row[leaf.column] = ""
        elif annotated in (0, "0", False, "false") and not active:
            row[leaf.column] = ""
        else:
            row[leaf.column] = "1" if leaf.code in active else "0"
    return row


class TestOccmodSchema(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = build_synthetic_occmod_schema()

    def test_synthetic_schema_invariants(self) -> None:
        self.assertTrue(self.schema.is_placeholder)
        self.assertEqual(self.schema.num_leaves, 28)
        self.assertEqual(
            self.schema.dimension_slices,
            {
                "E": (0, 5),
                "L": (5, 13),
                "P": (13, 16),
                "Q": (16, 24),
                "R": (24, 28),
            },
        )
        for dim, exp_count in OCCMOD_DIMENSION_LEAF_COUNTS.items():
            self.assertEqual(len(self.schema.leaves_for_dimension(dim)), exp_count)

    def test_round_trip_dict_and_digest_sensitivity(self) -> None:
        payload = self.schema.to_dict()
        restored = OccmodSchema.from_dict(payload)
        self.assertEqual(restored.schema_digest, self.schema.schema_digest)
        self.assertEqual(restored.codes, self.schema.codes)

        # Reordering two leaves within Q must change the order-sensitive digest.
        entries = [leaf.to_dict() for leaf in self.schema.leaves]
        for entry in entries:
            entry.pop("dim_index", None)
        q_start, _ = self.schema.dimension_slices["Q"]
        entries[q_start], entries[q_start + 1] = entries[q_start + 1], entries[q_start]
        reordered = OccmodSchema.from_entries(entries)
        self.assertNotEqual(reordered.schema_digest, self.schema.schema_digest)

    def test_load_json_three_shapes_and_csv_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Shape 1: {"leaves": [...]}
            leaves_path = tmp / "schema_leaves.json"
            leaves_payload = {"leaves": [leaf.to_dict() for leaf in self.schema.leaves]}
            leaves_path.write_text(json.dumps(leaves_payload), encoding="utf-8")
            sha = hashlib.sha256(leaves_path.read_bytes()).hexdigest()
            s1 = OccmodSchema.from_file(leaves_path, expected_sha256=sha)
            self.assertEqual(s1.schema_digest, self.schema.schema_digest)
            with self.assertRaises(OccmodSchemaError):
                OccmodSchema.from_file(leaves_path, expected_sha256="0" * 64)

            # Shape 2: {"dimensions": {...}}
            dims_payload = {
                "dimensions": {
                    dim: [
                        {"code": l.code, "column": l.column, "aliases": [f"alias_{l.code}"]}
                        for l in self.schema.leaves_for_dimension(dim)
                    ]
                    for dim in OCCMOD_DIMENSIONS
                }
            }
            dims_path = tmp / "schema_dims.json"
            dims_path.write_text(json.dumps(dims_payload), encoding="utf-8")
            s2 = OccmodSchema.from_json_file(dims_path)
            self.assertEqual(s2.schema_digest, self.schema.schema_digest)
            self.assertEqual(s2.resolve_code("alias_Q2"), "Q2")
            self.assertEqual(s2.resolve_code("occmod:alias_Q2"), "Q2")

            # Shape 3: top-level list
            list_path = tmp / "schema_list.json"
            list_path.write_text(
                json.dumps([leaf.to_dict() for leaf in self.schema.leaves]), encoding="utf-8"
            )
            s3 = OccmodSchema.from_json_file(list_path)
            self.assertEqual(s3.schema_digest, self.schema.schema_digest)

            # CSV shape
            csv_path = tmp / "schema.csv"
            _write_csv(
                csv_path,
                ["code", "dimension", "column", "name", "aliases"],
                [
                    {
                        "code": l.code,
                        "dimension": l.dimension,
                        "column": l.column,
                        "name": l.name,
                        "aliases": f"alt_{l.code}|ALT2_{l.code}",
                    }
                    for l in self.schema.leaves
                ],
            )
            s4 = OccmodSchema.from_file(csv_path)
            self.assertEqual(s4.schema_digest, self.schema.schema_digest)
            self.assertEqual(s4.resolve_code("alt2_q3"), "Q3")

    def test_from_binary_columns_and_ambiguity_rejection(self) -> None:
        inferred = OccmodSchema.from_binary_columns(self.schema.columns)
        self.assertEqual(inferred.schema_digest, self.schema.schema_digest)
        with self.assertRaises(OccmodSchemaError):
            OccmodSchema.from_binary_columns(["foo_1", *self.schema.columns[1:]])
        with self.assertRaises(OccmodSchemaError):
            OccmodSchema.from_binary_columns(self.schema.columns[:-1])

    def test_parse_multilabel_and_reject_bad_inputs(self) -> None:
        self.assertEqual(self.schema.parse_label_field(""), ())
        self.assertEqual(self.schema.parse_label_field("   "), ())
        self.assertEqual(self.schema.parse_label_field("[]"), ())
        self.assertEqual(self.schema.parse_label_field("{}"), ())
        # Preserves within-dimension multi-label in Q and sorts deterministically.
        self.assertEqual(
            self.schema.parse_label_field("Q4;occmod:Q1;E2;Q4"),
            ("E2", "Q1", "Q4"),
        )
        self.assertEqual(
            self.schema.parse_label_field('["R2", "Q8", "Q1"]'),
            ("Q1", "Q8", "R2"),
        )
        with self.assertRaises(OccmodSchemaError):
            self.schema.parse_label_field("Q1;UNKNOWN_LEAF")

        vec = self.schema.encode_codes_to_vector(("E2", "Q1", "Q4"))
        self.assertEqual(vec.shape, (OCCMOD_TOTAL_LEAVES,))
        self.assertEqual(int(vec.sum()), 3)
        decoded = self.schema.decode_vector_to_codes(vec, thresholds=0.5)
        self.assertEqual(decoded["codes"], ("E2", "Q1", "Q4"))
        self.assertEqual(decoded["by_dimension"]["Q"], ("Q1", "Q4"))
        self.assertEqual(decoded["within_dim_multilabel_dims"], ("Q",))
        self.assertFalse(decoded["is_no_modifier"])

        # Bad leaf count rejected
        bad_entries = [leaf.to_dict() for leaf in self.schema.leaves[:-1]]
        with self.assertRaises(OccmodSchemaError):
            OccmodSchema.from_entries(bad_entries)

        # Duplicate code rejected
        dup_entries = [leaf.to_dict() for leaf in self.schema.leaves]
        dup_entries[1]["code"] = dup_entries[0]["code"]
        with self.assertRaises(OccmodSchemaError):
            OccmodSchema.from_entries(dup_entries)


class TestOccmodDataContract(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = build_synthetic_occmod_schema()

    def test_binary_columns_with_mask_and_literal_na_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "occmod_bin.csv"
            headers = ["row_id", "family_id", "split", "lang", "origin", "occ1", "occmod_annotated", *self.schema.columns]
            rows = [
                _make_binary_row(
                    self.schema, row_id="r1", family_id="f1", split="train", lang="en",
                    occ1="Alpha, beta.", annotated=1, active_codes=["E2", "Q1", "Q4"], origin="english_core",
                ),
                _make_binary_row(
                    self.schema, row_id="r2", family_id="f2", split="train", lang="en",
                    occ1="NA", annotated=1, active_codes=[], origin="english_core",
                ),
                _make_binary_row(
                    self.schema, row_id="r3", family_id="f3", split="train", lang="fr",
                    occ1="Gamma role", annotated=0, active_codes=[], origin="translation_inherited",
                ),
            ]
            _write_csv(csv_path, headers, rows)
            recs, summary = load_occmod_records(csv_path, self.schema)
            self.assertEqual(summary.total_rows, 3)
            self.assertEqual(summary.annotated_rows, 2)
            self.assertEqual(summary.unannotated_rows, 1)
            self.assertEqual(summary.positive_rows, 1)
            self.assertEqual(summary.no_modifier_rows, 1)
            self.assertEqual(summary.within_dim_multilabel_rows, 1)
            self.assertEqual(summary.within_dim_multilabel_by_dim["Q"], 1)
            # Literal "NA" preserved and punctuation preserved under PST2_V2_PROFILE.
            self.assertEqual(recs[0].normalized_text, "Alpha, beta.")
            self.assertEqual(recs[1].normalized_text, "NA")
            self.assertTrue(recs[1].is_fully_annotated)
            self.assertEqual(recs[1].codes, ())
            self.assertFalse(recs[2].occmod_annotated)
            self.assertEqual(float(recs[2].target_mask.sum()), 0.0)

    def test_binary_columns_contradictions_and_partial_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            headers = ["row_id", "family_id", "split", "lang", "origin", "occ1", "occmod_annotated", *self.schema.columns]

            # Contradictory unannotated row carrying binary 1 must fail.
            bad_unann = _make_binary_row(
                self.schema, row_id="r1", family_id="f1", split="train", lang="en",
                occ1="role A", annotated=0, active_codes=["E1"],
            )
            p_bad = _write_csv(tmp / "bad_unann.csv", headers, [bad_unann])
            with self.assertRaises(OccmodContractError):
                load_occmod_records(p_bad, self.schema)

            # Annotated row with blank binary cell fails strictly, succeeds with allow_partial_label_mask=True.
            partial_row = _make_binary_row(
                self.schema, row_id="r2", family_id="f2", split="train", lang="en",
                occ1="role B", annotated=1, active_codes=["Q2"], blank_cols={"occmod_E1"},
            )
            p_part = _write_csv(tmp / "partial.csv", headers, [partial_row])
            with self.assertRaises(OccmodContractError):
                load_occmod_records(p_part, self.schema)
            recs, summary = load_occmod_records(p_part, self.schema, allow_partial_label_mask=True)
            self.assertEqual(summary.partially_annotated_rows, 1)
            self.assertEqual(float(recs[0].target_mask[0]), 0.0)
            self.assertEqual(float(recs[0].target_mask[1]), 1.0)

            # Without occmod_annotated: all-blank -> unannotated (mask=0), all-zero -> no-modifier (mask=1).
            no_mask_headers = ["row_id", "family_id", "split", "lang", "origin", "occ1", *self.schema.columns]
            r_blank = _make_binary_row(
                self.schema, row_id="b1", family_id="fb1", split="train", lang="en",
                occ1="blank row", annotated=None, blank_cols=set(self.schema.columns),
            )
            r_zero = _make_binary_row(
                self.schema, row_id="b2", family_id="fb2", split="train", lang="en",
                occ1="zero row", annotated=None, active_codes=[],
            )
            p_nomask = _write_csv(tmp / "nomask.csv", no_mask_headers, [r_blank, r_zero])
            recs_nm, sum_nm = load_occmod_records(p_nomask, self.schema)
            self.assertFalse(recs_nm[0].occmod_annotated)
            self.assertTrue(recs_nm[1].is_fully_annotated)
            self.assertEqual(sum_nm.unannotated_rows, 1)
            self.assertEqual(sum_nm.no_modifier_rows, 1)

    def test_label_field_requires_mask_and_rejects_contradictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # Missing mask column MUST be rejected.
            p_no_mask = _write_csv(
                tmp / "lbl_no_mask.csv",
                ["row_id", "lang", "occ1", "occmod_codes"],
                [{"row_id": "1", "lang": "en", "occ1": "role", "occmod_codes": ""}],
            )
            with self.assertRaises(OccmodContractError):
                load_occmod_records(p_no_mask, self.schema, target_format="label_field")

            # Valid mixed rows with occmod_loss_mask alias.
            p_ok = _write_csv(
                tmp / "lbl_ok.csv",
                ["row_id", "lang", "occ1", "occmod_codes", "occmod_loss_mask"],
                [
                    {"row_id": "1", "lang": "en", "occ1": "role 1", "occmod_codes": "Q1;Q5;E2", "occmod_loss_mask": "1"},
                    {"row_id": "2", "lang": "en", "occ1": "role 2", "occmod_codes": "[]", "occmod_loss_mask": "1"},
                    {"row_id": "3", "lang": "en", "occ1": "role 3", "occmod_codes": "", "occmod_loss_mask": "1"},
                    {"row_id": "4", "lang": "en", "occ1": "role 4", "occmod_codes": "NA", "occmod_loss_mask": "0"},
                ],
            )
            recs, summary = load_occmod_records(p_ok, self.schema, target_format="label_field")
            self.assertEqual(summary.annotated_rows, 3)
            self.assertEqual(summary.no_modifier_rows, 2)
            self.assertEqual(summary.unannotated_rows, 1)
            self.assertEqual(recs[0].codes, ("E2", "Q1", "Q5"))
            self.assertFalse(recs[3].occmod_annotated)

            # Unannotated row with non-empty code rejected.
            p_bad1 = _write_csv(
                tmp / "lbl_bad1.csv",
                ["row_id", "lang", "occ1", "occmod_codes", "occmod_annotated"],
                [{"row_id": "1", "lang": "en", "occ1": "role", "occmod_codes": "E1", "occmod_annotated": "0"}],
            )
            with self.assertRaises(OccmodContractError):
                load_occmod_records(p_bad1, self.schema)

            # Annotated row with suspicious "NA" rejected.
            p_bad2 = _write_csv(
                tmp / "lbl_bad2.csv",
                ["row_id", "lang", "occ1", "occmod_codes", "occmod_annotated"],
                [{"row_id": "1", "lang": "en", "occ1": "role", "occmod_codes": "NA", "occmod_annotated": "1"}],
            )
            with self.assertRaises(OccmodContractError):
                load_occmod_records(p_bad2, self.schema)

    def test_dual_format_consistency_and_per_dimension_masks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            headers = ["row_id", "family_id", "split", "lang", "origin", "occ1", "occmod_annotated", "occmod_codes", *self.schema.columns]
            row_ok = _make_binary_row(
                self.schema, row_id="1", family_id="f1", split="train", lang="en",
                occ1="role 1", annotated=1, active_codes=["E1", "Q2", "Q7"],
            )
            row_ok["occmod_codes"] = "Q7;E1;Q2"
            p_ok = _write_csv(tmp / "dual_ok.csv", headers, [row_ok])
            recs, _ = load_occmod_records(p_ok, self.schema, target_format="auto")
            self.assertEqual(recs[0].codes, ("E1", "Q2", "Q7"))

            row_bad = dict(row_ok)
            row_bad["occmod_codes"] = "E2"
            p_bad = _write_csv(tmp / "dual_bad.csv", headers, [row_bad])
            with self.assertRaises(OccmodContractError):
                load_occmod_records(p_bad, self.schema, target_format="auto")

            # Per-dimension mask columns in label_field format.
            dim_headers = [
                "row_id", "lang", "occ1", "occmod_codes",
                "occmod_annotated_E", "occmod_annotated_L", "occmod_annotated_P",
                "occmod_annotated_Q", "occmod_annotated_R",
            ]
            p_dim = _write_csv(
                tmp / "dim_masks.csv",
                dim_headers,
                [{
                    "row_id": "1", "lang": "en", "occ1": "role d", "occmod_codes": "Q1;Q3",
                    "occmod_annotated_E": "0", "occmod_annotated_L": "1", "occmod_annotated_P": "0",
                    "occmod_annotated_Q": "1", "occmod_annotated_R": "0",
                }],
            )
            dim_recs, dim_sum = load_occmod_records(p_dim, self.schema, target_format="label_field")
            self.assertEqual(dim_sum.partially_annotated_rows, 1)
            self.assertEqual(float(dim_recs[0].target_mask[0:5].sum()), 0.0)
            self.assertEqual(float(dim_recs[0].target_mask[5:13].sum()), 8.0)
            self.assertEqual(float(dim_recs[0].target_mask[16:24].sum()), 8.0)

    def test_provenance_split_overlap_and_occmod_label_source_isolation(self) -> None:
        # Path inside OCCPAST must be rejected.
        with self.assertRaises(ProvenanceError):
            load_occmod_records(REPO_ROOT / "Data" / "Key.csv", self.schema)

        rows = [
            {"row_id": "t1", "family_id": "f1", "split": "train", "lang": "en", "occ1": "role one",
             "occmod_codes": "E1", "occmod_annotated": "1", "label_source": "occmod"},
            {"row_id": "v1", "family_id": "f2", "split": "val", "lang": "en", "occ1": "role two",
             "occmod_codes": "", "occmod_annotated": "1", "label_source": "occmod"},
        ]
        recs, _ = load_occmod_records(rows, self.schema, target_format="label_field")
        splits = split_occmod_records_by_column(recs)
        report = validate_occmod_split_integrity(splits)
        self.assertEqual(report["family_overlap_count"], 0)

        # Shared family_id across train and val MUST fail.
        bad_rows = [dict(rows[0]), {**rows[1], "family_id": "f1"}]
        bad_recs, _ = load_occmod_records(bad_rows, self.schema, target_format="label_field")
        with self.assertRaises(ProvenanceError):
            validate_occmod_split_integrity(split_occmod_records_by_column(bad_recs))

        # Dataset with 0 annotated rows raises when require_non_empty_annotated=True.
        unann_only, _ = load_occmod_records(
            [{"row_id": "u1", "lang": "en", "occ1": "unann", "occmod_codes": "", "occmod_annotated": "0"}],
            self.schema,
            target_format="label_field",
        )
        with self.assertRaises(OccmodContractError):
            OccmodDataset(unann_only, drop_unannotated=True, require_non_empty_annotated=True)


class TestOccmodLossMetricsAndIO(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = build_synthetic_occmod_schema()

    def test_masked_bce_loss_exact_and_ignores_unannotated(self) -> None:
        logits_a = np.array([[0.0] * 28, [100.0] * 28], dtype=np.float64)
        logits_b = np.array([[0.0] * 28, [-100.0] * 28], dtype=np.float64)
        targets = np.zeros((2, 28), dtype=np.float64)
        targets[0, 0] = 1.0
        targets[1, :] = 1.0  # dummy targets on unannotated row
        mask = np.zeros((2, 28), dtype=np.float64)
        mask[0, :] = 1.0

        res_a = compute_masked_multilabel_bce_numpy(logits_a, targets, mask, dimension_slices=self.schema.dimension_slices)
        res_b = compute_masked_multilabel_bce_numpy(logits_b, targets, mask, dimension_slices=self.schema.dimension_slices)
        # At logit=0, BCE is exactly ln(2) for every supervised cell.
        self.assertAlmostEqual(res_a["loss"], math.log(2.0), places=10)
        self.assertEqual(res_a["loss"], res_b["loss"])
        self.assertEqual(res_a["annotated_rows"], 1)
        self.assertEqual(res_a["unannotated_rows"], 1)

        # All-unannotated batch returns finite 0.0.
        zero_res = compute_masked_multilabel_bce_numpy(
            np.full((2, 28), 50.0), targets, np.zeros((2, 28)), dimension_slices=self.schema.dimension_slices
        )
        self.assertEqual(zero_res["loss"], 0.0)
        self.assertTrue(zero_res["zero_supervised_batch"])

        # mean_leaf vs mean_dim with dimension_weights
        logits_d = np.zeros((1, 28), dtype=np.float64)
        logits_d[0, 13:16] = 2.0  # P dimension (3 leaves)
        t_d = np.zeros((1, 28), dtype=np.float64)
        m_d = np.ones((1, 28), dtype=np.float64)
        res_leaf = compute_masked_multilabel_bce_numpy(
            logits_d, t_d, m_d, dimension_slices=self.schema.dimension_slices, aggregation="mean_leaf"
        )
        res_dim = compute_masked_multilabel_bce_numpy(
            logits_d, t_d, m_d, dimension_slices=self.schema.dimension_slices, aggregation="mean_dim"
        )
        self.assertNotAlmostEqual(res_leaf["loss"], res_dim["loss"], places=6)
        p_bce = math.log(1.0 + math.exp(2.0))
        expected_dim = (4.0 * math.log(2.0) + p_bce) / 5.0
        self.assertAlmostEqual(res_dim["loss"], expected_dim, places=10)

        # pos_weights ignores unannotated rows and handles zero-positive leaves safely.
        pw = compute_occmod_pos_weights(targets, mask, mode="sqrt_inv_freq", max_pos_weight=10.0)
        self.assertEqual(pw.shape, (28,))
        self.assertEqual(float(pw[0]), 1.0)  # pos=1, neg=0 -> 1.0
        self.assertEqual(float(pw[1]), 1.0)  # pos=0, neg=1 -> 1.0
        self.assertTrue(np.all(np.isfinite(pw)))

        targets_pw = np.zeros((5, 28), dtype=np.float32)
        targets_pw[0, 0] = 1.0
        mask_pw = np.ones((5, 28), dtype=np.float32)
        pw2 = compute_occmod_pos_weights(targets_pw, mask_pw, mode="inv_freq", max_pos_weight=10.0)
        self.assertAlmostEqual(float(pw2[0]), 4.0, places=5)

    def test_metrics_ignore_unannotated_and_invalid_rows(self) -> None:
        targets = np.zeros((3, 28), dtype=np.float32)
        targets[0, [16, 19]] = 1.0  # within-dim multi-label in Q (Q1, Q4)
        targets[1, 0] = 1.0         # E1
        # Row 2: fully annotated empty (no modifier)
        mask = np.ones((3, 28), dtype=np.float32)

        probs = np.full((3, 28), 0.1, dtype=np.float32)
        probs[0, [16, 19]] = 0.9  # exact multi-label hit
        probs[1, 0] = 0.9         # exact hit
        # Row 2 predicted empty -> exact hit

        acc_clean = OccmodMetricAccumulator(self.schema, thresholds=0.5)
        acc_clean.update(
            probs=probs, targets=targets, target_mask=mask,
            langs=["en", "fr", "en"], origins=["english_core", "translation_inherited", "english_core"],
        )
        m_clean = acc_clean.compute()

        # Append 50 noisy unannotated rows + 5 DDP-padded valid_mask=False rows.
        noise_targets = np.ones((55, 28), dtype=np.float32)
        noise_probs = np.zeros((55, 28), dtype=np.float32)
        noise_mask = np.zeros((55, 28), dtype=np.float32)
        noise_mask[50:, :] = 1.0  # last 5 look annotated, but valid_mask=False
        noise_valid = np.array([True] * 50 + [False] * 5, dtype=bool)

        acc_noisy = OccmodMetricAccumulator(self.schema, thresholds=0.5)
        acc_noisy.update(
            probs=np.concatenate([probs, noise_probs], axis=0),
            targets=np.concatenate([targets, noise_targets], axis=0),
            target_mask=np.concatenate([mask, noise_mask], axis=0),
            valid_mask=np.concatenate([np.ones(3, dtype=bool), noise_valid], axis=0),
            langs=["en", "fr", "en"] + ["de"] * 55,
            origins=["english_core", "translation_inherited", "english_core"] + ["noise"] * 55,
        )
        m_noisy = acc_noisy.compute()

        self.assertEqual(m_clean["annotated_rows"], 3)
        self.assertEqual(m_clean["exact_match"], 1.0)
        self.assertEqual(m_clean["macro_f1"], 1.0)
        self.assertEqual(m_clean["no_modifier_f1"], 1.0)
        self.assertEqual(m_clean["within_dim_multilabel_gold_rows"], 1)
        self.assertEqual(m_clean["within_dim_multilabel_exact_match"], 1.0)
        self.assertEqual(m_noisy["unannotated_rows_skipped"], 50)
        self.assertEqual(m_noisy["total_valid_rows"], 53)
        for key in ("annotated_rows", "micro_f1", "macro_f1", "exact_match", "no_modifier_f1", "within_dim_multilabel_exact_match"):
            self.assertEqual(m_clean[key], m_noisy[key])
        self.assertEqual(set(m_noisy["by_lang"].keys()), {"en", "fr"})

        # Threshold tuning and checkpoint selection
        tuned = tune_occmod_thresholds(probs, targets, mask, self.schema, min_support=1, default_threshold=0.5)
        self.assertEqual(len(tuned), 28)
        improved, _ = select_occmod_checkpoint({"macro_f1": 0.7, "val_loss": 0.4}, {"macro_f1": 0.6, "val_loss": 0.3})
        self.assertTrue(improved)
        tied_better, _ = select_occmod_checkpoint({"macro_f1": 0.7, "val_loss": 0.2}, {"macro_f1": 0.7, "val_loss": 0.3})
        self.assertTrue(tied_better)
        loss_better, _ = select_occmod_checkpoint({"val_loss": 0.2}, {"val_loss": 0.3}, metric_name="val_loss")
        self.assertTrue(loss_better)

    def test_collator_manifest_save_path_and_schedule(self) -> None:
        rows = [
            {"row_id": "1", "lang": "en", "occ1": "alpha role", "occmod_codes": "E1;Q2", "occmod_annotated": "1"},
            {"row_id": "2", "lang": "en", "occ1": "beta role", "occmod_codes": "", "occmod_annotated": "0"},
        ]
        recs, _ = load_occmod_records(rows, self.schema, target_format="label_field")
        ds = OccmodDataset(recs, drop_unannotated=False)
        collator = OccmodBatchCollator(tokenizer=None, max_input_len=32, return_tensors="np")
        batch = collator([ds[0], ds[1]])
        self.assertEqual(batch["input_ids"].shape, (2, 32))
        self.assertEqual(batch["targets"].shape, (2, 28))
        self.assertEqual(batch["target_mask"].shape, (2, 28))
        self.assertEqual(batch["targets"].dtype, np.float32)
        self.assertEqual(list(batch["occmod_annotated"]), [True, False])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest = OccmodArtifactManifest(schema=self.schema, max_input_len=64, pooling="mean")
            mpath = manifest.save(tmp / DEFAULT_OCCMOD_MANIFEST_FILENAME)
            loaded = OccmodArtifactManifest.load(mpath)
            self.assertEqual(loaded.schema.schema_digest, self.schema.schema_digest)
            self.assertEqual(loaded.pooling, "mean")

            # Reject save_path inside OCCPAST
            with self.assertRaises(ProvenanceError):
                validate_occmod_save_path(REPO_ROOT / "tmp_occmod_out")

            # Reject unmanifested existing checkpoint dir
            (tmp / "last.bin").write_bytes(b"placeholder")
            mpath.unlink()
            with self.assertRaises(ProvenanceError):
                validate_occmod_save_path(tmp, resume_mode="auto", expected_manifest=manifest)

        sched = compute_occmod_training_schedule(
            num_train_examples=100, per_gpu_batch_size=16, grad_accum_steps=2, world_size=2, epochs=3
        )
        self.assertEqual(sched["global_micro_batch_size"], 32)
        self.assertEqual(sched["effective_batch_size"], 64)
        self.assertEqual(sched["micro_steps_per_epoch"], 4)
        self.assertEqual(sched["optimizer_steps_per_epoch"], 2)
        self.assertEqual(sched["total_optimizer_steps"], 6)


class TestOccmodCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = build_synthetic_occmod_schema()

    def test_help_validate_data_and_print_schedule_cli(self) -> None:
        help_res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "train_occmod.py"), "--help"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(help_res.returncode, 0, msg=help_res.stderr)
        self.assertIn("--occmod-schema", help_res.stdout)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            schema_path = tmp / "occmod_schema.json"
            schema_path.write_text(json.dumps(self.schema.to_dict()), encoding="utf-8")
            schema_sha = hashlib.sha256(schema_path.read_bytes()).hexdigest()

            data_path = _write_csv(
                tmp / "occmod_data.csv",
                ["row_id", "family_id", "split", "lang", "origin", "occ1", "occmod_codes", "occmod_annotated"],
                [
                    {"row_id": "1", "family_id": "f1", "split": "train", "lang": "en", "origin": "english_core",
                     "occ1": "alpha role", "occmod_codes": "Q1;Q4", "occmod_annotated": "1"},
                    {"row_id": "2", "family_id": "f2", "split": "train", "lang": "en", "origin": "english_core",
                     "occ1": "beta role", "occmod_codes": "", "occmod_annotated": "1"},
                    {"row_id": "3", "family_id": "f3", "split": "train", "lang": "fr", "origin": "translation_inherited",
                     "occ1": "gamma role", "occmod_codes": "", "occmod_annotated": "0"},
                    {"row_id": "4", "family_id": "f4", "split": "val", "lang": "en", "origin": "english_core",
                     "occ1": "delta role", "occmod_codes": "E2", "occmod_annotated": "1"},
                ],
            )
            out_report = tmp / "val_report.json"
            val_res = subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "train_occmod.py"),
                    "--mode", "validate_data",
                    "--dataset", str(data_path),
                    "--occmod-schema", str(schema_path),
                    "--expected-schema-sha256", schema_sha,
                    "--eval-output", str(out_report),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(val_res.returncode, 0, msg=val_res.stderr)
            report = json.loads(out_report.read_text(encoding="utf-8"))
            self.assertEqual(report["splits"]["train"]["within_dim_multilabel_rows"], 1)
            self.assertEqual(report["splits"]["train"]["unannotated_rows"], 1)
            self.assertEqual(report["split_overlap_check"]["family_overlap_count"], 0)

            sched_res = subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "train_occmod.py"),
                    "--print-schedule-only",
                    "--dataset", str(data_path),
                    "--occmod-schema", str(schema_path),
                    "--per-gpu-batch-size", "2",
                    "--epochs", "2",
                    "--save-path", str(tmp / "external_run"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(sched_res.returncode, 0, msg=sched_res.stderr)
            sched_payload = json.loads(sched_res.stdout)
            self.assertEqual(sched_payload["train_annotated_rows"], 2)
            self.assertEqual(sched_payload["train_dropped_unannotated_rows"], 1)
            self.assertEqual(sched_payload["schedule"]["total_optimizer_steps"], 2)

            # Directly verify CLI helper catches overlapping families.
            bad_path = _write_csv(
                tmp / "bad_overlap.csv",
                ["row_id", "family_id", "split", "lang", "occ1", "occmod_codes", "occmod_annotated"],
                [
                    {"row_id": "1", "family_id": "shared", "split": "train", "lang": "en",
                     "occ1": "alpha", "occmod_codes": "E1", "occmod_annotated": "1"},
                    {"row_id": "2", "family_id": "shared", "split": "val", "lang": "fr",
                     "occ1": "beta", "occmod_codes": "", "occmod_annotated": "1"},
                ],
            )
            args = train_occmod.parse_args(
                ["--mode", "validate_data", "--dataset", str(bad_path), "--occmod-schema", str(schema_path)]
            )
            with self.assertRaises(ProvenanceError):
                train_occmod.run_validate_data(args)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestOccmodPyTorch(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = build_synthetic_occmod_schema()

    def _make_mock_encoder(self, hidden_size: int = 16):
        class _Out:
            def __init__(self, last_hidden_state, pooler_output):
                self.last_hidden_state = last_hidden_state
                self.pooler_output = pooler_output

        class _Config:
            def __init__(self, hs):
                self.hidden_size = hs
                self.downsampling_rate = 1

        class _MockEnc(nn.Module):
            def __init__(self, hs):
                super().__init__()
                self.config = _Config(hs)
                self.emb = nn.Embedding(256, hs)
                self.pool = nn.Linear(hs, hs)

            def forward(self, input_ids, attention_mask=None):
                h = self.emb(input_ids % 256)
                return _Out(h, torch.tanh(self.pool(h[:, 0, :])))

        return _MockEnc(hidden_size)

    def test_five_independent_heads_masked_loss_and_warm_start(self) -> None:
        enc = self._make_mock_encoder(16)
        model = CANINEOccmodClassifier(self.schema, dropout_rate=0.0, pooling="pooler", encoder=enc)
        self.assertEqual(tuple(model.heads.keys()), OCCMOD_DIMENSIONS)
        self.assertEqual([model.heads[d].out_features for d in OCCMOD_DIMENSIONS], [5, 8, 3, 8, 4])

        input_ids = torch.randint(0, 100, (3, 12))
        attn_mask = torch.ones((3, 12), dtype=torch.long)
        out = model(input_ids, attn_mask, return_dict=True)
        self.assertEqual(tuple(out["logits"].shape), (3, 28))
        probs = model.predict_proba(input_ids, attn_mask)
        self.assertTrue(torch.all((probs > 0.0) & (probs < 1.0)))

        targets = torch.zeros((3, 28))
        targets[0, [16, 19]] = 1.0
        target_mask = torch.tensor([[1.0] * 28, [1.0] * 28, [0.0] * 28])
        loss_fn = MaskedOccmodBCELoss(dimension_slices=self.schema.dimension_slices, aggregation="mean_dim")
        loss_pt = loss_fn(out["logits"], targets, target_mask)
        loss_np = compute_masked_multilabel_bce_numpy(
            out["logits"].detach().numpy(), targets.numpy(), target_mask.numpy(),
            dimension_slices=self.schema.dimension_slices, aggregation="mean_dim",
        )
        self.assertAlmostEqual(float(loss_pt.item()), loss_np["loss"], places=5)
        loss_pt.backward()

        # Zero-supervised batch keeps finite 0.0 with valid backward.
        model.zero_grad()
        z_loss = loss_fn(model(input_ids, attn_mask), targets, torch.zeros((3, 28)))
        self.assertEqual(float(z_loss.item()), 0.0)
        z_loss.backward()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest = OccmodArtifactManifest(schema=self.schema)
            wpath, _ = save_occmod_inference_artifact(model, tmp / "inference_weights.bin", manifest)
            m2 = CANINEOccmodClassifier(self.schema, dropout_rate=0.0, encoder=self._make_mock_encoder(16))
            load_occmod_checkpoint(wpath, expected_schema=self.schema, model=m2)

            # Warm-start encoder ONLY from a checkpoint containing unrelated head keys.
            fake_pst_ckpt = tmp / "fake_pst.bin"
            torch.save({"model": {f"encoder.{k}": v for k, v in enc.state_dict().items()} | {"linear_decoder.weight": torch.zeros(7, 16)}}, fake_pst_ckpt)
            m3 = CANINEOccmodClassifier(self.schema, dropout_rate=0.0, encoder=self._make_mock_encoder(16))
            load_occmod_encoder_weights(m3, str(fake_pst_ckpt))


if __name__ == "__main__":
    unittest.main()
