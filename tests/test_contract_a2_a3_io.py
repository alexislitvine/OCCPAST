"""Focused unit tests for OCCPAST Packages A2, A3, B1 formatter, and E IO fixes.

Runnable in pure Python without ``torch`` or ``pandas``:
    /usr/bin/python3 -m unittest tests/test_contract_a2_a3_io.py

Any tests that exercise real ``torch`` or ``pandas`` APIs are explicitly guarded
with ``@unittest.skipUnless``.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np

from histocc.artifact_manifest import (
    ARTIFACT_MANIFEST_SCHEMA_VERSION,
    CACHE_MANIFEST_SCHEMA_VERSION,
    DEFAULT_SPECIAL_IDS,
    ArtifactManifest,
    ArtifactManifestError,
    CacheManifest,
    CacheManifestMismatchError,
    LegacyCheckpointMetadataError,
    build_artifact_manifest,
    build_cache_manifest,
    compute_cache_fingerprint,
    compute_label_map_digest,
    extract_inference_weights,
    infer_model_type_from_state,
    load_artifact_manifest,
    resolve_legacy_checkpoint_metadata,
    validate_or_require_rebuild,
)
from histocc.formatter.constants import BOS_IDX, EOS_IDX, PAD_IDX, SEP_IDX, UNK_IDX
from histocc.formatter.general_purpose import (
    BlockyFormatter,
    clean_code,
    construct_general_purpose_formatter,
    construct_pst2_v2_formatter,
    format_code,
)
from histocc.input_profiles import (
    LEGACY_HISCO_PROFILE,
    LEGACY_PST2_V1_PROFILE,
    PST2_V2_PROFILE,
)
from histocc.pst2_lookup import (
    CANONICAL_PST2_CODE_WIDTH,
    LEGACY_PST2_V1_LOOKUP_SHA256,
    PST2_NO_SIGNAL_SINGLETON_UUID,
    PST2_V2_LOOKUP_SHA256,
    LookupDigestMismatchError,
    PST2Lookup,
    load_legacy_pst2_lookup,
    load_pst2_v2_lookup,
)
from histocc.target_cleaning import (
    clean_target_value,
    count_distinct_valid_codes,
    extract_non_empty_slot_values,
    get_gold_num_codes_from_values,
    prepare_target_columns,
)
from histocc.target_prep import (
    CSVContractError,
    DISPOSITION_EMPTY,
    DISPOSITION_OVERFLOW,
    DISPOSITION_QUARANTINED,
    DISPOSITION_VALID,
    SchemeValidationError,
    collate_prepared_target_batch,
    compute_masked_batch_loss_weight,
    encode_canonical_sequence,
    load_scheme_csv,
    prepare_and_write_finetuning_data,
    prepare_targets,
    scatter_sparse_flat_targets,
)
from histocc.utils.io import (
    _check_if_data_prepared,
    atomic_torch_save,
    atomic_write_json,
    check_prepared_data_cache,
    extract_inference_state_dict,
    load_checkpoint_cpu,
    load_states,
    prepare_finetuning_data,
    save_inference_artifact,
    setup_target_cols,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
LEGACY_LOOKUP_PATH = REPO_ROOT / "predictions" / "occpast" / "updatedPST2CodeDict.json"
SIBLING_V2_LOOKUP_PATH = REPO_ROOT.parent / "pst2-training-pipeline" / "PST2_Code_Lookup.json"
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_PANDAS = importlib.util.find_spec("pandas") is not None


def _rich_v2_lookup_dict() -> dict[str, dict[str, str]]:
    """Fixture with 10 assigned UUIDs (8-comp, 9-comp, multi-digit, trailing zero, singleton) + 1 TBD."""
    return {
        "11111111-1111-4111-8111-111111111111": {
            "code": "1,1,1,0,0,0,0,0",
            "name": "farmer",
        },
        "22222222-2222-4222-8222-222222222222": {
            "code": "2,35,4,1,2,0,0,0",
            "name": "blacksmith",
        },
        # JOHN_1K_CENSUS_SAMPLE_964 ("WINE & SPIRIT AGENT") depth-9 fixture
        "33333333-3333-4333-8333-333333333333": {
            "code": "3,5,13,1,4,1,2,7,1",
            "name": "wine agent (depth-9)",
        },
        "44444444-4444-4444-8444-444444444444": {
            "code": "4,2,1,0,0,0,0,0",
            "name": "baker",
        },
        "55555555-5555-4555-8555-555555555555": {
            "code": "4,3,1,0,0,0,0,0",
            "name": "clerk",
        },
        "66666666-6666-4666-8666-666666666666": {
            "code": "4,4,1,0,0,0,0,0",
            "name": "tailor",
        },
        "77777777-7777-4777-8777-777777777777": {
            "code": "4,5,1,0,0,0,0,0",
            "name": "carpenter",
        },
        "88888888-8888-4888-8888-888888888888": {
            "code": "4,6,1,0,0,0,0,0",
            "name": "mason",
        },
        "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa": {
            "code": "4,7,1,0,0,0,0,0",
            "name": "weaver",
        },
        "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb": {
            "code": "4,8,1,0,0,0,0,0",
            "name": "miller",
        },
        PST2_NO_SIGNAL_SINGLETON_UUID: {
            "code": "5,6,0,0,0,0,0,0",
            "name": "no stated occupation or condition",
        },
        "99999999-9999-4999-8999-999999999999": {
            "code": "TBD",
            "name": "unassigned node",
        },
    }


def _write_scheme_csv(path: Path, lookup: PST2Lookup, *, col_name: str = "label") -> Path:
    rows = lookup.to_scheme_rows()
    fieldnames = ["uuid", "curie", "name", "exact_code", "machine_code", col_name, "index"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            if col_name != "label":
                out[col_name] = out.pop("label")
            writer.writerow(out)
    return path


class _MockTensor:
    def __init__(self, shape: tuple[int, ...], value: float = 1.0):
        self.shape = tuple(shape)
        self.value = value
        self.moved_to_cpu = False

    def detach(self) -> "_MockTensor":
        return self

    def cpu(self) -> "_MockTensor":
        self.moved_to_cpu = True
        return self


class _MockModule:
    def __init__(self, state: dict[str, Any]):
        self._state = dict(state)
        self.loaded_states: list[tuple[dict[str, Any], bool]] = []

    def state_dict(self) -> dict[str, Any]:
        return dict(self._state)

    def load_state_dict(self, state_dict: dict[str, Any], strict: bool = True) -> None:
        self.loaded_states.append((dict(state_dict), strict))
        self._state = dict(state_dict)


class _MockSeq2SeqMixerModel:
    def __init__(self, num_flat_classes: int = 10):
        self.encoder = _MockModule({"layer.weight": _MockTensor((8, 8))})
        self.linear_decoder = _MockModule(
            {
                "weight": _MockTensor((num_flat_classes, 8)),
                "bias": _MockTensor((num_flat_classes,)),
            }
        )
        self.loaded_full: list[dict[str, Any]] = []

    def state_dict(self) -> dict[str, Any]:
        out = {f"encoder.{k}": v for k, v in self.encoder.state_dict().items()}
        out.update({f"linear_decoder.{k}": v for k, v in self.linear_decoder.state_dict().items()})
        return out

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.loaded_full.append(dict(state_dict))


class _MockTorch:
    """Minimal pickle-backed mock torch module to verify map_location='cpu' and atomic saves."""

    def __init__(self, *, fail_on_save: bool = False):
        self.load_calls: list[dict[str, Any]] = []
        self.save_calls: list[str] = []
        self.fail_on_save = fail_on_save

    def save(self, obj: Any, path: str) -> None:
        self.save_calls.append(str(path))
        if self.fail_on_save:
            Path(path).write_bytes(b"corrupted-partial-write")
            raise RuntimeError("Simulated disk failure during torch.save")
        with Path(path).open("wb") as handle:
            pickle.dump(obj, handle)

    def load(self, path: str, map_location: Any = None, weights_only: bool = False) -> Any:
        self.load_calls.append(
            {
                "path": str(path),
                "map_location": map_location,
                "weights_only": weights_only,
            }
        )
        with Path(path).open("rb") as handle:
            return pickle.load(handle)


class TestArtifactAndCacheManifestsA3(unittest.TestCase):
    def test_cache_manifest_roundtrip_and_invalidation(self):
        lookup = PST2Lookup.from_mapping(_rich_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_csv = tmp_path / "train.csv"
            data_csv.write_text("occ1,pst2_1\nfarmer,1,1,1,0,0,0,0,0\n", encoding="utf-8")

            label_map_a = {"1,1,1,0,0,0,0,0,0": 0, "2,35,4,1,2,0,0,0,0": 1}
            label_map_reordered = {"2,35,4,1,2,0,0,0,0": 0, "1,1,1,0,0,0,0,0,0": 1}
            label_map_key_order_only = {"2,35,4,1,2,0,0,0,0": 1, "1,1,1,0,0,0,0,0,0": 0}

            # Order-sensitive digest changes whenever keys or indices are reordered.
            self.assertNotEqual(
                compute_label_map_digest(label_map_a),
                compute_label_map_digest(label_map_reordered),
            )
            self.assertNotEqual(
                compute_label_map_digest(label_map_a),
                compute_label_map_digest(label_map_key_order_only),
            )
            self.assertNotEqual(
                compute_label_map_digest(["a", "b"]),
                compute_label_map_digest(["b", "a"]),
            )

            m1 = build_cache_manifest(
                input_files={"dataset": data_csv},
                scheme_digest=lookup.sha256,
                input_profile=PST2_V2_PROFILE,
                target_rules={"slot_capacity": 5, "component_width": 9},
                split_seed=42,
                source_version="v2.0.0",
                label_map=label_map_a,
            )
            manifest_file = tmp_path / "cache_manifest.json"
            m1.save(manifest_file)
            loaded = CacheManifest.load(manifest_file)
            self.assertEqual(loaded, m1)
            self.assertEqual(loaded.schema_version, CACHE_MANIFEST_SCHEMA_VERSION)
            self.assertEqual(CacheManifest.from_json(m1.to_json()), m1)

            # Tampered fingerprint is rejected on load.
            tampered = m1.to_dict()
            tampered["split_seed"] = 999
            with self.assertRaises(CacheManifestMismatchError):
                CacheManifest.from_dict(tampered)

            # Profile change invalidates fingerprint.
            fp_profile = compute_cache_fingerprint(
                input_files={"dataset": data_csv},
                scheme_digest=lookup.sha256,
                input_profile=LEGACY_PST2_V1_PROFILE,
                target_rules={"slot_capacity": 5, "component_width": 9},
                split_seed=42,
                source_version="v2.0.0",
                label_map=label_map_a,
            )
            self.assertNotEqual(fp_profile, m1.fingerprint)

            # Key reordering invalidates fingerprint.
            fp_reordered = compute_cache_fingerprint(
                input_files={"dataset": data_csv},
                scheme_digest=lookup.sha256,
                input_profile=PST2_V2_PROFILE,
                target_rules={"slot_capacity": 5, "component_width": 9},
                split_seed=42,
                source_version="v2.0.0",
                label_map=label_map_reordered,
            )
            self.assertNotEqual(fp_reordered, m1.fingerprint)

            # Mutating input file invalidates fingerprint.
            data_csv.write_text("occ1,pst2_1\nbaker,4,2,1,0,0,0,0,0\n", encoding="utf-8")
            fp_mutated = compute_cache_fingerprint(
                input_files={"dataset": data_csv},
                scheme_digest=lookup.sha256,
                input_profile=PST2_V2_PROFILE,
                target_rules={"slot_capacity": 5, "component_width": 9},
                split_seed=42,
                source_version="v2.0.0",
                label_map=label_map_a,
            )
            self.assertNotEqual(fp_mutated, m1.fingerprint)

    def test_validate_or_require_rebuild_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            m_expected = build_cache_manifest(
                input_file_hashes={"dataset": "a" * 64},
                scheme_digest="b" * 64,
                input_profile=PST2_V2_PROFILE,
                target_rules={"slot_capacity": 5, "component_width": 9},
                split_seed=42,
                source_version="1.0",
            )

            # Missing cache -> needs_rebuild=True.
            res_missing = validate_or_require_rebuild(cache_dir, m_expected)
            self.assertEqual(res_missing.status, "missing")
            self.assertTrue(res_missing.needs_rebuild)
            self.assertFalse(res_missing.is_valid)

            # Legacy unmanifested files -> rejected unless explicitly allowed or rebuild=True.
            cache_dir.mkdir()
            for fname in ("data_train.csv", "data_val.csv", "key.csv"):
                (cache_dir / fname).write_text("col\n1\n", encoding="utf-8")
            with self.assertRaises(CacheManifestMismatchError):
                validate_or_require_rebuild(cache_dir, m_expected)

            res_legacy = validate_or_require_rebuild(
                cache_dir, m_expected, allow_legacy_unmanifested=True
            )
            self.assertEqual(res_legacy.status, "legacy_unmanifested")
            self.assertTrue(res_legacy.is_valid)

            # Matching manifest -> valid.
            m_expected.save(cache_dir / "cache_manifest.json")
            res_valid = validate_or_require_rebuild(cache_dir, m_expected)
            self.assertEqual(res_valid.status, "valid")
            self.assertTrue(res_valid.is_valid)
            self.assertFalse(res_valid.needs_rebuild)

            # Different profile -> raises CacheManifestMismatchError naming 'input_profile'.
            m_other = build_cache_manifest(
                input_file_hashes={"dataset": "a" * 64},
                scheme_digest="b" * 64,
                input_profile=LEGACY_PST2_V1_PROFILE,
                target_rules={"slot_capacity": 5, "component_width": 9},
                split_seed=42,
                source_version="1.0",
            )
            with self.assertRaises(CacheManifestMismatchError) as ctx:
                validate_or_require_rebuild(cache_dir, m_other)
            self.assertIn("input_profile", str(ctx.exception))

            # Explicit rebuild=True succeeds cleanly.
            res_rebuild = validate_or_require_rebuild(cache_dir, m_other, rebuild=True)
            self.assertEqual(res_rebuild.status, "rebuild_requested")
            self.assertTrue(res_rebuild.needs_rebuild)

    def test_artifact_manifest_roundtrip_validation_and_sidecar_loading(self):
        lookup = PST2Lookup.from_mapping(_rich_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        formatter = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)

        manifest = build_artifact_manifest(
            model_type="mix",
            input_profile=PST2_V2_PROFILE,
            formatter=formatter,
            lookup=lookup,
            calibration_version="platt_v1",
            architecture_profile={
                "cross_attn_padding_mask": True,
                "has_abstention_head": True,
                "has_count_head": True,
            },
            source_metadata={"git_sha": "24ab1a9"},
        )
        self.assertEqual(manifest.schema_version, ARTIFACT_MANIFEST_SCHEMA_VERSION)
        self.assertEqual(manifest.slot_capacity, 5)
        self.assertEqual(manifest.component_width, 9)
        self.assertEqual(manifest.max_seq_len, 47)
        self.assertEqual(manifest.num_classes_flat, lookup.size)
        self.assertEqual(manifest.scheme_digest, lookup.sha256)
        self.assertTrue(manifest.architecture_profile["cross_attn_padding_mask"])
        self.assertTrue(manifest.architecture_profile["has_abstention_head"])
        self.assertTrue(manifest.architecture_profile["has_count_head"])

        # Pure JSON / dict round-trip preserves exact fields & label_map order.
        round_tripped = ArtifactManifest.from_json(manifest.to_json())
        self.assertEqual(round_tripped, manifest)
        self.assertEqual(list(round_tripped.label_map.items()), list(manifest.label_map.items()))

        # Reconstruct BlockyFormatter directly from manifest.
        rebuilt_fmt = BlockyFormatter.from_manifest(round_tripped)
        self.assertEqual(rebuilt_fmt.slot_capacity, 5)
        self.assertEqual(rebuilt_fmt.component_width, 9)
        self.assertTrue(rebuilt_fmt.fixed_width_zero_pad)
        self.assertEqual(rebuilt_fmt.map_char_idx, formatter.map_char_idx)

        # Lookup compatibility checks reject mismatched digest.
        other_lookup_dict = dict(_rich_v2_lookup_dict())
        other_lookup_dict["11111111-1111-4111-8111-111111111111"] = {
            "code": "1,1,2,0,0,0,0,0",
            "name": "farmer (modified)",
        }
        other_lookup = PST2Lookup.from_mapping(other_lookup_dict, profile=PST2_V2_PROFILE)
        with self.assertRaises(LookupDigestMismatchError):
            manifest.verify_against_lookup(other_lookup)

        # Reject invalid pst2_v2 component width (8 instead of 9).
        with self.assertRaises(ArtifactManifestError):
            build_artifact_manifest(
                model_type="mix",
                input_profile=PST2_V2_PROFILE,
                component_width=8,
                slot_capacity=5,
                label_map=lookup.to_machine_code_to_index(),
                scheme_digest=lookup.sha256,
            )

        # Reject colliding special IDs.
        bad_special = dict(DEFAULT_SPECIAL_IDS)
        bad_special["eos"] = bad_special["pad"]
        with self.assertRaises(ArtifactManifestError):
            build_artifact_manifest(
                model_type="mix",
                input_profile=PST2_V2_PROFILE,
                formatter=formatter,
                lookup=lookup,
                special_ids=bad_special,
            )

        # Sidecar loading works in pure Python without loading the binary checkpoint.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_path = tmp_path / "model.bin"
            ckpt_path.write_bytes(b"not-a-torch-file")
            self.assertIsNone(load_artifact_manifest(ckpt_path, inspect_checkpoint=False))
            manifest.save(tmp_path / "model.bin.manifest.json")
            loaded_sidecar = load_artifact_manifest(ckpt_path, inspect_checkpoint=False)
            self.assertEqual(loaded_sidecar, manifest)

    def test_extract_inference_weights_strips_training_state_and_ddp_prefix(self):
        lookup = PST2Lookup.from_mapping(_rich_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        formatter = construct_pst2_v2_formatter()
        manifest = build_artifact_manifest(
            model_type="mix",
            input_profile=PST2_V2_PROFILE,
            formatter=formatter,
            lookup=lookup,
        )
        w = _MockTensor((4, 4))
        train_ckpt = {
            "model": {"module.encoder.weight": w, "module.linear_decoder.bias": _MockTensor((lookup.size,))},
            "optimizer": {"state": {0: "big_adam_buffers"}},
            "scheduler": {"last_epoch": 123},
            "scaler": {"scale": 65536.0},
            "rng_state": {"python": (1, 2, 3)},
            "sampler_state": {"epoch": 2, "cursor": 500},
            "step": 1000,
            "global_micro_step": 4000,
            "key": lookup.to_machine_code_to_index(),
        }
        inf_payload = extract_inference_weights(train_ckpt, manifest=manifest)
        self.assertEqual(inf_payload["format"], "inference_weights_v1")
        self.assertIn("encoder.weight", inf_payload["model"])
        self.assertNotIn("module.encoder.weight", inf_payload["model"])
        self.assertTrue(w.moved_to_cpu)
        for forbidden in ("optimizer", "scheduler", "scaler", "rng_state", "sampler_state", "step"):
            self.assertNotIn(forbidden, inf_payload)
        self.assertEqual(
            load_artifact_manifest(inf_payload),
            manifest,
        )

    def test_resolve_legacy_checkpoint_metadata_no_len_guessing_and_requires_verified_settings(self):
        legacy_label_map = {
            "2,35,4,1,2,0,0,0": 0,
            "1,1,1,0,0,0,0,0": 1,
        }

        # Case 1: Flat checkpoint with ONLY 2 parameter keys (old `len > 100` heuristic failed!).
        small_flat_state = {
            "basemodel.pooler.dense.bias": _MockTensor((768,)),
            "out.weight": _MockTensor((2, 768)),
        }
        # Missing verified settings MUST raise LegacyCheckpointMetadataError.
        with self.assertRaises(LegacyCheckpointMetadataError):
            resolve_legacy_checkpoint_metadata(small_flat_state)

        flat_manifest = resolve_legacy_checkpoint_metadata(
            small_flat_state,
            verified_input_profile=LEGACY_PST2_V1_PROFILE,
            verified_slot_capacity=4,
            verified_component_width=8,
            verified_use_within_block_sep=True,
            verified_label_map=legacy_label_map,
        )
        self.assertEqual(flat_manifest.model_type, "flat")
        self.assertEqual(flat_manifest.component_width, 8)
        self.assertEqual(flat_manifest.slot_capacity, 4)
        self.assertEqual(flat_manifest.label_map, legacy_label_map)

        # Case 2: Mix checkpoint with >10 top-level metadata keys (old `len < 10` heuristic failed!).
        noisy_mix_ckpt = {
            "model": {
                "linear_decoder.weight": _MockTensor((2, 768)),
                "linear_decoder.bias": _MockTensor((2,)),
                "decoder.head.weight": _MockTensor((8, 768)),
            },
            "key": legacy_label_map,
            "chars": ["0", "1", "2"],
            "step": 100,
            "epoch": 1,
            "extra_1": 1,
            "extra_2": 2,
            "extra_3": 3,
            "extra_4": 4,
            "extra_5": 5,
            "extra_6": 6,
            "extra_7": 7,
        }
        self.assertGreater(len(noisy_mix_ckpt), 10)
        mix_manifest = resolve_legacy_checkpoint_metadata(
            noisy_mix_ckpt,
            verified_input_profile=LEGACY_PST2_V1_PROFILE,
            verified_slot_capacity=4,
            verified_component_width=8,
            verified_use_within_block_sep=True,
        )
        self.assertEqual(mix_manifest.model_type, "mix")
        self.assertEqual(mix_manifest.token_order, ("0", "1", "2"))
        self.assertEqual(list(mix_manifest.label_map.items()), list(legacy_label_map.items()))

        # Contradictory verified_model_type or wrong linear head class count rejected!
        with self.assertRaises(LegacyCheckpointMetadataError):
            resolve_legacy_checkpoint_metadata(
                noisy_mix_ckpt,
                verified_model_type="seq2seq",
                verified_input_profile=LEGACY_PST2_V1_PROFILE,
                verified_slot_capacity=4,
                verified_component_width=8,
                verified_use_within_block_sep=True,
            )

        bad_shape_ckpt = dict(noisy_mix_ckpt)
        bad_shape_ckpt["model"] = {
            "linear_decoder.weight": _MockTensor((99, 768)),
            "linear_decoder.bias": _MockTensor((99,)),
            "decoder.head.weight": _MockTensor((8, 768)),
        }
        with self.assertRaises(LegacyCheckpointMetadataError):
            resolve_legacy_checkpoint_metadata(
                bad_shape_ckpt,
                verified_input_profile=LEGACY_PST2_V1_PROFILE,
                verified_slot_capacity=4,
                verified_component_width=8,
                verified_use_within_block_sep=True,
            )

        # Case 3: Pure seq2seq checkpoint (decoder.* without linear_decoder.*).
        seq2seq_ckpt = {
            "model": {
                "encoder.layer.weight": _MockTensor((8, 8)),
                "decoder.head.weight": _MockTensor((9, 8)),
            },
            "chars": ["0", "1", "2"],
        }
        self.assertEqual(infer_model_type_from_state(small_flat_state), "flat")
        self.assertEqual(infer_model_type_from_state(noisy_mix_ckpt), "mix")
        self.assertEqual(infer_model_type_from_state(seq2seq_ckpt), "seq2seq")
        s2s_manifest = resolve_legacy_checkpoint_metadata(
            seq2seq_ckpt,
            verified_input_profile=LEGACY_PST2_V1_PROFILE,
            verified_slot_capacity=4,
            verified_component_width=8,
            verified_use_within_block_sep=True,
        )
        self.assertEqual(s2s_manifest.model_type, "seq2seq")
        self.assertEqual(s2s_manifest.token_order, ("0", "1", "2"))

        # Embedded manifest cross-check catches contradictory verified_label_map or target_cols.
        lookup = PST2Lookup.from_mapping(_rich_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        v2_manifest = build_artifact_manifest(
            model_type="mix",
            input_profile=PST2_V2_PROFILE,
            formatter=construct_pst2_v2_formatter(),
            lookup=lookup,
        )
        ckpt_with_manifest = {"artifact_manifest": v2_manifest.to_dict(), "model": {}}
        self.assertEqual(infer_model_type_from_state(ckpt_with_manifest), "mix")
        self.assertEqual(resolve_legacy_checkpoint_metadata(ckpt_with_manifest), v2_manifest)
        with self.assertRaises(LegacyCheckpointMetadataError):
            resolve_legacy_checkpoint_metadata(
                ckpt_with_manifest,
                verified_target_cols=("pst2_1", "pst2_2", "pst2_3", "pst2_4"),
            )

    def test_artifact_manifest_separator_and_type_guards_and_target_rules_key_order(self):
        lookup = PST2Lookup.from_mapping(_rich_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        formatter = construct_pst2_v2_formatter()

        # Separator colliding with token_order rejected.
        with self.assertRaises(ArtifactManifestError):
            build_artifact_manifest(
                model_type="mix",
                input_profile=PST2_V2_PROFILE,
                slot_capacity=5,
                component_width=9,
                sep_value="&",
                within_block_sep=",",
                use_within_block_sep=True,
                token_order=("0", "1", "&"),
                label_map=lookup.to_machine_code_to_index(),
                scheme_digest=lookup.sha256,
            )

        with self.assertRaises(ArtifactManifestError):
            build_artifact_manifest(
                model_type="mix",
                input_profile=PST2_V2_PROFILE,
                slot_capacity=5,
                component_width=9,
                sep_value="&",
                within_block_sep=",",
                use_within_block_sep=True,
                token_order=("0", "1", ","),
                label_map=lookup.to_machine_code_to_index(),
                scheme_digest=lookup.sha256,
            )

        # Boolean passed for integer fields in from_dict rejected.
        valid_dict = build_artifact_manifest(
            model_type="mix",
            input_profile=PST2_V2_PROFILE,
            formatter=formatter,
            lookup=lookup,
        ).to_dict()
        bad_bool_dict = dict(valid_dict)
        bad_bool_dict["slot_capacity"] = True
        with self.assertRaises(ArtifactManifestError):
            ArtifactManifest.from_dict(bad_bool_dict)

        # BlockyFormatter.from_manifest rejects custom non-matching special_ids.
        shifted_special = {"unk": 10, "pad": 11, "bos": 12, "eos": 13, "sep": 14}
        shifted_manifest = build_artifact_manifest(
            model_type="mix",
            input_profile=PST2_V2_PROFILE,
            formatter=formatter,
            lookup=lookup,
            special_ids=shifted_special,
        )
        with self.assertRaises(ValueError):
            BlockyFormatter.from_manifest(shifted_manifest)

        # Reordering keys inside target_rules['label_map'] invalidates cache fingerprint.
        fp1 = compute_cache_fingerprint(
            input_file_hashes={"dataset": "a" * 64},
            input_profile=PST2_V2_PROFILE,
            target_rules={"label_map": {"1,1,1,0,0,0,0,0,0": 0, "2,35,4,1,2,0,0,0,0": 1}},
            split_seed=42,
            source_version="v1",
        )
        fp2 = compute_cache_fingerprint(
            input_file_hashes={"dataset": "a" * 64},
            input_profile=PST2_V2_PROFILE,
            target_rules={"label_map": {"2,35,4,1,2,0,0,0,0": 1, "1,1,1,0,0,0,0,0,0": 0}},
            split_seed=42,
            source_version="v1",
        )
        self.assertNotEqual(fp1, fp2)


class TestFormatterA2B1(unittest.TestCase):
    def test_pst2_v2_formatter_numeric_zero_vs_eos_vs_pad_and_multidigit_35(self):
        formatter = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
        self.assertEqual(formatter.slot_capacity, 5)
        self.assertEqual(formatter.max_num_codes, 5)
        self.assertEqual(formatter.component_width, 9)
        self.assertEqual(formatter.block_size, 9)
        self.assertEqual(formatter.max_seq_len, 5 * 9 + 2)

        # Numeric '0' is a real token distinct from UNK, PAD, BOS, EOS, SEP.
        zero_id = formatter.map_char_idx["0"]
        self.assertNotIn(zero_id, {UNK_IDX, PAD_IDX, BOS_IDX, EOS_IDX, SEP_IDX})
        # Multi-digit component '35' is a single token.
        tok_35_id = formatter.map_char_idx["35"]
        self.assertIsInstance(tok_35_id, int)
        self.assertEqual(formatter.map_idx_char[tok_35_id], "35")

        # 8-component code right-zero-pads with numeric '0' (NOT EOS_IDX).
        block_8 = format_code(
            "2,35,4,1,2,0,0,0",
            formatter.map_char_idx,
            block_size=9,
            within_block_sep=",",
            fixed_width_zero_pad=True,
            min_unpadded_width=8,
        )
        self.assertEqual(len(block_8), 9)
        self.assertEqual(block_8[1], tok_35_id)
        self.assertEqual(block_8[-1], zero_id)
        self.assertNotIn(EOS_IDX, block_8)
        self.assertNotIn(PAD_IDX, block_8)

        # Pair covering both 8-component and 9-component codes.
        pair = "2,35,4,1,2,0,0,0&3,5,13,1,4,1,2,7,1"
        encoded = formatter.transform_label(pair)
        self.assertIsNotNone(encoded)
        self.assertEqual(len(encoded), 47)
        self.assertEqual(int(encoded[0]), BOS_IDX)
        self.assertEqual(int(encoded[-1]), EOS_IDX)
        # NO EOS anywhere inside code/padding region!
        self.assertNotIn(EOS_IDX, encoded[:-1].astype(int).tolist())
        # Remaining 3 slots (27 tokens) are PAD_IDX.
        self.assertTrue(np.all(encoded[1 + 18 : -1] == PAD_IDX))
        # Decoded string preserves canonical 9-component right-zero-padded code & 9-comp code.
        self.assertEqual(
            formatter.clean_pred(encoded),
            "2,35,4,1,2,0,0,0,0&3,5,13,1,4,1,2,7,1",
        )
        self.assertEqual(
            formatter.parse_pred_codes(encoded),
            ["2,35,4,1,2,0,0,0,0", "3,5,13,1,4,1,2,7,1"],
        )

        # Runtime max_num_codes cleanly bounds parsing and formatting.
        self.assertEqual(
            formatter.parse_pred_codes(encoded, max_num_codes=1),
            ["2,35,4,1,2,0,0,0,0"],
        )
        with self.assertRaises(ValueError):
            formatter.transform_label(pair, max_num_codes=1)
        with self.assertRaises(ValueError):
            formatter.parse_pred_codes(encoded, max_num_codes=0)
        with self.assertRaises(ValueError):
            formatter.parse_pred_codes(encoded, max_num_codes=6)

        # Empty target encodes cleanly to all-PAD blocks without '?'.
        empty_encoded = formatter.transform_label("")
        self.assertEqual(int(empty_encoded[0]), BOS_IDX)
        self.assertEqual(int(empty_encoded[-1]), EOS_IDX)
        self.assertTrue(np.all(empty_encoded[1:-1] == PAD_IDX))
        self.assertEqual(formatter.parse_pred_codes(empty_encoded), [])

        # Permanent PAD-block stop ignores any trailing tokens after a PAD block.
        corrupted_after_pad = empty_encoded.copy()
        corrupted_after_pad[1 + 9 : 1 + 18] = block_8
        self.assertEqual(formatter.parse_pred_codes(corrupted_after_pad), [])

        # Strict fixed-width clean_code rejects partial blocks containing EOS_IDX or PAD_IDX.
        partial_block = list(block_8[:8]) + [EOS_IDX]
        with self.assertRaises(ValueError):
            clean_code(
                partial_block,
                formatter.map_idx_char,
                within_block_sep=",",
                strict_fixed_width=True,
                expected_block_size=9,
            )

    def test_legacy_blocky_formatter_preserved(self):
        legacy_fmt = construct_general_purpose_formatter(
            block_size=8,
            target_cols=["pst2_1", "pst2_2"],
            use_within_block_sep=True,
        )
        self.assertFalse(legacy_fmt.fixed_width_zero_pad)
        encoded = legacy_fmt.transform_label("1,2,3")
        # Legacy mode still EOS-pads short codes inside the block for archived checkpoint parity.
        self.assertEqual(int(encoded[4]), EOS_IDX)
        self.assertEqual(legacy_fmt.clean_pred(encoded), "1,2,3")


class TestTargetPrepAndCleaningA2(unittest.TestCase):
    def test_target_cleaning_helpers(self):
        self.assertIsNone(clean_target_value(None))
        self.assertIsNone(clean_target_value(float("nan")))
        self.assertIsNone(clean_target_value(" NaN "))
        self.assertIsNone(clean_target_value(" "))
        self.assertEqual(clean_target_value("NA"), "NA")
        self.assertIsNone(clean_target_value("?", allow_question_mark=False))
        self.assertEqual(clean_target_value("?", allow_question_mark=True), "?")

        # Legacy stop_at_blank=True vs canonical stop_at_blank=False.
        self.assertEqual(get_gold_num_codes_from_values(["1,1,1,0,0,0,0,0", None, "4,2,1,0,0,0,0,0"]), 1)
        self.assertEqual(
            extract_non_empty_slot_values(["1,1,1,0,0,0,0,0", None, "4,2,1,0,0,0,0,0"]),
            ["1,1,1,0,0,0,0,0", "4,2,1,0,0,0,0,0"],
        )
        # [A, A, B] -> 2 distinct codes; 8-comp & 9-comp equivalents deduplicate to 1.
        self.assertEqual(
            count_distinct_valid_codes(
                ["2,35,4,1,2,0,0,0", "2,35,4,1,2,0,0,0,0", "3,5,13,1,4,1,2,7,1"],
                canonicalize_width=9,
            ),
            2,
        )
        rows_cleaned = prepare_target_columns(
            [{"pst2_1": " 1,1,1,0,0,0,0,0 ", "pst2_2": "nan"}],
            ["pst2_1", "pst2_2"],
        )
        self.assertEqual(rows_cleaned[0]["pst2_1"], "1,1,1,0,0,0,0,0")
        self.assertIsNone(rows_cleaned[0]["pst2_2"])

    def test_load_scheme_csv_requires_explicit_label_column_and_verifies_lookup(self):
        lookup = PST2Lookup.from_mapping(_rich_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            good_csv = _write_scheme_csv(tmp_path / "scheme.csv", lookup, col_name="label")
            scheme = load_scheme_csv(
                good_csv,
                profile=PST2_V2_PROFILE,
                lookup=lookup,
                expected_lookup_sha256=lookup.sha256,
            )
            self.assertEqual(scheme.code_col, "label")
            self.assertEqual(scheme.num_classes_flat, lookup.size)
            self.assertEqual(scheme.label_map, lookup.to_machine_code_to_index())

            # Missing 'label' column MUST fail under pst2_v2 (never silently infer column 0!).
            no_label_csv = _write_scheme_csv(tmp_path / "scheme_no_label.csv", lookup, col_name="col0")
            with self.assertRaises(SchemeValidationError):
                load_scheme_csv(no_label_csv, profile=PST2_V2_PROFILE, lookup=lookup)

            # Stale / mismatched lookup SHA-256 rejected.
            with self.assertRaises(SchemeValidationError):
                load_scheme_csv(
                    good_csv,
                    profile=PST2_V2_PROFILE,
                    lookup=lookup,
                    expected_lookup_sha256="0" * 64,
                )

            # Conflicting UUID mapping inside scheme CSV rejected.
            conflict_csv = tmp_path / "scheme_conflict.csv"
            rows = lookup.to_scheme_rows()
            rows[0]["uuid"], rows[1]["uuid"] = rows[1]["uuid"], rows[0]["uuid"]
            with conflict_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(SchemeValidationError):
                load_scheme_csv(conflict_csv, profile=PST2_V2_PROFILE, lookup=lookup)

    def test_prepare_targets_canonicalization_dedup_dispositions_overflow_and_empty_batch(self):
        lookup = PST2Lookup.from_mapping(_rich_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        formatter = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)

        # 9-assignment overflow fixture matching pst2_v1_20093.
        nine_uuids = [
            "11111111-1111-4111-8111-111111111111",
            "22222222-2222-4222-8222-222222222222",
            "33333333-3333-4333-8333-333333333333",
            "44444444-4444-4444-8444-444444444444",
            "55555555-5555-4555-8555-555555555555",
            "66666666-6666-4666-8666-666666666666",
            "77777777-7777-4777-8777-777777777777",
            "88888888-8888-4888-8888-888888888888",
            "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        ]
        nine_codes = [lookup.require_uuid(u).exact_code for u in nine_uuids]
        nine_curies = ";".join(f"pst2:{u}" for u in nine_uuids)

        rows = [
            # 0: 9-component code JOHN_1K_CENSUS_SAMPLE_964 ("WINE & SPIRIT AGENT")
            {
                "RowID": "JOHN_1K_CENSUS_SAMPLE_964",
                "lang": "en",
                "occ1": "WINE & SPIRIT AGENT",
                "Year": "NA",
                "synthetic_combination": "0",
                "pst2_1": "3,5,13,1,4,1,2,7,1",
                "pst2_2": "",
                "pst2_3": "",
                "pst2_4": "",
                "pst2_5": "",
                "curies": "pst2:33333333-3333-4333-8333-333333333333",
            },
            # 1: [A, A, B] with 8-comp & 9-comp mix -> 2 positives, 2 blocks, sorted canonically by UUID!
            {
                "RowID": "dup_pair_1",
                "lang": "en",
                "occ1": "smith/wine agent",
                "Year": "NA",
                "synthetic_combination": "0",
                "pst2_1": "3,5,13,1,4,1,2,7,1",
                "pst2_2": "2,35,4,1,2,0,0,0",
                "pst2_3": "2,35,4,1,2,0,0,0,0",
                "pst2_4": "",
                "pst2_5": "",
                "curies": "pst2:33333333-3333-4333-8333-333333333333;pst2:22222222-2222-4222-8222-222222222222",
            },
            # 2: TBD -> quarantined
            {
                "RowID": "tbd_row",
                "lang": "en",
                "occ1": "unassigned trade",
                "Year": "NA",
                "synthetic_combination": "0",
                "pst2_1": "TBD",
                "pst2_2": "",
                "pst2_3": "",
                "pst2_4": "",
                "pst2_5": "",
                "curies": "pst2:99999999-9999-4999-8999-999999999999",
            },
            # 3: Stale / unknown code + retired UUID -> quarantined
            {
                "RowID": "pst2_v1_27177",
                "lang": "en",
                "occ1": "statesman",
                "Year": "NA",
                "synthetic_combination": "0",
                "pst2_1": "9,9,9,9,9,9,9,9",
                "pst2_2": "",
                "pst2_3": "",
                "pst2_4": "",
                "pst2_5": "",
                "curies": "pst2:a370251d-d537-4907-ac90-3b4d0e69507e",
            },
            # 4: Conflicting slot vs CURIE -> quarantined
            {
                "RowID": "conflict_row",
                "lang": "en",
                "occ1": "baker",
                "Year": "NA",
                "synthetic_combination": "0",
                "pst2_1": "4,2,1,0,0,0,0,0",
                "pst2_2": "",
                "pst2_3": "",
                "pst2_4": "",
                "pst2_5": "",
                "curies": "pst2:55555555-5555-4555-8555-555555555555",
            },
            # 5: Missing middle blank -> quarantined (never stops silently at blank!)
            {
                "RowID": "missing_middle_row",
                "lang": "en",
                "occ1": "farmer, baker",
                "Year": "NA",
                "synthetic_combination": "0",
                "pst2_1": "1,1,1,0,0,0,0,0",
                "pst2_2": "",
                "pst2_3": "4,2,1,0,0,0,0,0",
                "pst2_4": "",
                "pst2_5": "",
                "curies": "pst2:11111111-1111-4111-8111-111111111111;pst2:44444444-4444-4444-8444-444444444444",
            },
            # 6: Overflow (>5 slots) pst2_v1_20093 with 9 assignments in curies (slots empty so clean overflow)
            {
                "RowID": "pst2_v1_20093",
                "lang": "en",
                "occ1": "many trades",
                "Year": "NA",
                "synthetic_combination": "0",
                "pst2_1": "",
                "pst2_2": "",
                "pst2_3": "",
                "pst2_4": "",
                "pst2_5": "",
                "curies": nine_curies,
            },
            # 7: Legacy-truncated 5 slots + 9 curies -> ALSO caught in overflow_ledger & quarantined!
            {
                "RowID": "pst2_v1_20093_truncated_slots",
                "lang": "en",
                "occ1": "many trades truncated",
                "Year": "NA",
                "synthetic_combination": "0",
                "pst2_1": nine_codes[0],
                "pst2_2": nine_codes[1],
                "pst2_3": nine_codes[2],
                "pst2_4": nine_codes[3],
                "pst2_5": nine_codes[4],
                "curies": nine_curies,
            },
            # 8: Empty / unmapped row -> disposition='empty', occupational_loss_mask=False, NO '?'
            {
                "RowID": "empty_row",
                "lang": "en",
                "occ1": "***",
                "Year": "NA",
                "synthetic_combination": "0",
                "pst2_1": "",
                "pst2_2": "",
                "pst2_3": "",
                "pst2_4": "",
                "pst2_5": "",
                "curies": "",
            },
        ]

        result = prepare_targets(
            rows,
            profile=PST2_V2_PROFILE,
            lookup=lookup,
            formatter=formatter,
            strict_csv_contract=True,
        )

        # Total counts reconcile exactly!
        self.assertEqual(result.summary.total_rows, 9)
        self.assertEqual(result.summary.valid_rows, 2)
        self.assertEqual(result.summary.empty_rows, 1)
        self.assertEqual(result.summary.overflow_rows, 1)
        self.assertEqual(result.summary.quarantined_rows, 5)
        self.assertEqual(result.summary.to_dict()["reconciled_total"], 9)

        # Row 0: JOHN_1K_CENSUS_SAMPLE_964 depth-9 exact round-trip & literal Year='NA' preserved.
        r0 = result.records[0]
        self.assertEqual(r0.disposition, DISPOSITION_VALID)
        self.assertTrue(r0.occupational_loss_mask)
        self.assertEqual(r0.distinct_machine_codes, ("3,5,13,1,4,1,2,7,1",))
        self.assertEqual(r0.distinct_exact_codes, ("3,5,13,1,4,1,2,7,1",))
        self.assertEqual(r0.provenance["Year"], "NA")
        self.assertEqual(
            formatter.parse_pred_codes(r0.sequence_target),
            ["3,5,13,1,4,1,2,7,1"],
        )

        # Row 1: [A, A, B] -> 2 positives, 2 blocks, sorted canonically by UUID (2222... before 3333...).
        r1 = result.records[1]
        self.assertEqual(r1.disposition, DISPOSITION_VALID)
        self.assertTrue(r1.had_duplicates)
        self.assertEqual(r1.distinct_count, 2)
        self.assertEqual(len(r1.sparse_flat_ids), 2)
        self.assertEqual(
            r1.distinct_uuids,
            (
                "22222222-2222-4222-8222-222222222222",
                "33333333-3333-4333-8333-333333333333",
            ),
        )
        self.assertEqual(
            r1.distinct_machine_codes,
            ("2,35,4,1,2,0,0,0,0", "3,5,13,1,4,1,2,7,1"),
        )
        self.assertEqual(
            formatter.parse_pred_codes(r1.sequence_target),
            ["2,35,4,1,2,0,0,0,0", "3,5,13,1,4,1,2,7,1"],
        )
        self.assertNotIn(EOS_IDX, r1.sequence_target[:-1])

        # Dispositions for TBD, stale/retired, conflicting, missing-middle.
        self.assertEqual(result.records[2].disposition, DISPOSITION_QUARANTINED)
        self.assertIn("tbd", result.records[2].issues)
        self.assertEqual(result.records[3].disposition, DISPOSITION_QUARANTINED)
        self.assertIn("unknown_code", result.records[3].issues)
        self.assertIn("unknown_uuid", result.records[3].issues)
        self.assertEqual(result.records[4].disposition, DISPOSITION_QUARANTINED)
        self.assertIn("curie_slot_mismatch", result.records[4].issues)
        self.assertEqual(result.records[5].disposition, DISPOSITION_QUARANTINED)
        self.assertIn("missing_middle", result.records[5].issues)

        # Overflow pst2_v1_20093: full 9-UUID set preserved, NEVER truncated, excluded from 5-slot loss.
        r6 = result.records[6]
        self.assertEqual(r6.disposition, DISPOSITION_OVERFLOW)
        self.assertTrue(r6.is_overflow)
        self.assertFalse(r6.occupational_loss_mask)
        self.assertEqual(r6.distinct_count, 9)
        self.assertEqual(len(r6.distinct_uuids), 9)
        self.assertEqual(r6.padded_slots, (None, None, None, None, None))
        overflow_ids = {e.row_id for e in result.overflow_ledger}
        self.assertEqual(overflow_ids, {"pst2_v1_20093", "pst2_v1_20093_truncated_slots"})

        # Row 8: Empty row has NO '?' filled, mask=False, all-PAD sequence.
        r8 = result.records[8]
        self.assertEqual(r8.disposition, DISPOSITION_EMPTY)
        self.assertFalse(r8.occupational_loss_mask)
        self.assertEqual(r8.sparse_flat_ids, ())
        self.assertEqual(formatter.parse_pred_codes(r8.sequence_target), [])

        # Empty / no-valid-target batch handling (safe zero mask & finite normalization weight).
        empty_batch = collate_prepared_target_batch([r6, r8], lookup.size)
        self.assertFalse(empty_batch["has_valid_targets"])
        self.assertEqual(empty_batch["valid_target_count"], 0)
        self.assertEqual(empty_batch["loss_norm_weight"], 0.0)
        self.assertTrue(np.all(empty_batch["flat_targets"] == 0.0))
        self.assertEqual(empty_batch["flat_targets"].dtype, np.float32)
        self.assertFalse(np.any(empty_batch["occupational_loss_mask"]))
        self.assertEqual(compute_masked_batch_loss_weight([False, False]), (0, 0.0))

        # Mixed batch with valid + empty rows.
        mixed_batch = collate_prepared_target_batch([r1, r8], lookup.size)
        self.assertTrue(mixed_batch["has_valid_targets"])
        self.assertEqual(mixed_batch["valid_target_count"], 1)
        self.assertAlmostEqual(mixed_batch["loss_norm_weight"], 1.0)
        self.assertEqual(int(mixed_batch["flat_targets"][0].sum()), 2)
        self.assertEqual(int(mixed_batch["flat_targets"][1].sum()), 0)

        # Zero-collision round-trip across ALL assigned UUIDs in the lookup.
        seen_seqs: set[tuple[int, ...]] = set()
        for rec in lookup.records:
            seq = encode_canonical_sequence(
                [rec.machine_code],
                slot_capacity=5,
                component_width=9,
                map_char_idx=formatter.map_char_idx,
            )
            self.assertNotIn(seq, seen_seqs)
            seen_seqs.add(seq)
            decoded = formatter.parse_pred_codes(seq)
            self.assertEqual(decoded, [rec.machine_code])
            resolved = lookup.resolve_machine_code(decoded[0])
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.uuid, rec.uuid)
            self.assertEqual(resolved.exact_code, rec.exact_code)

        # Strict CSV contract rejects missing required column.
        with self.assertRaises(CSVContractError):
            prepare_targets(
                [{"occ1": "baker", "pst2_1": "4,2,1,0,0,0,0,0"}],
                profile=PST2_V2_PROFILE,
                lookup=lookup,
                strict_csv_contract=True,
            )

    def test_prepare_and_write_finetuning_data_manifest_cache_and_rebuild(self):
        lookup = PST2Lookup.from_mapping(_rich_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        formatter = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            scheme_csv = _write_scheme_csv(tmp_path / "scheme.csv", lookup)
            dataset_csv = tmp_path / "dataset.csv"
            with dataset_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "RowID",
                        "lang",
                        "occ1",
                        "Year",
                        "synthetic_combination",
                        "split",
                        "pst2_1",
                        "pst2_2",
                        "pst2_3",
                        "pst2_4",
                        "pst2_5",
                        "curies",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "RowID": "r1",
                        "lang": "en",
                        "occ1": "WINE & SPIRIT AGENT",
                        "Year": "NA",
                        "synthetic_combination": "0",
                        "split": "train",
                        "pst2_1": "3,5,13,1,4,1,2,7,1",
                        "pst2_2": "",
                        "pst2_3": "",
                        "pst2_4": "",
                        "pst2_5": "",
                        "curies": "pst2:33333333-3333-4333-8333-333333333333",
                    }
                )
                writer.writerow(
                    {
                        "RowID": "r2",
                        "lang": "en",
                        "occ1": "smith",
                        "Year": "NA",
                        "synthetic_combination": "0",
                        "split": "val",
                        "pst2_1": "2,35,4,1,2,0,0,0",
                        "pst2_2": "",
                        "pst2_3": "",
                        "pst2_4": "",
                        "pst2_5": "",
                        "curies": "pst2:22222222-2222-4222-8222-222222222222",
                    }
                )
                writer.writerow(
                    {
                        "RowID": "r3_tbd",
                        "lang": "en",
                        "occ1": "mystery",
                        "Year": "NA",
                        "synthetic_combination": "0",
                        "split": "train",
                        "pst2_1": "TBD",
                        "pst2_2": "",
                        "pst2_3": "",
                        "pst2_4": "",
                        "pst2_5": "",
                        "curies": "",
                    }
                )

            save_dir = tmp_path / "prepared"
            art1 = prepare_and_write_finetuning_data(
                dataset_csv,
                save_path=save_dir,
                profile=PST2_V2_PROFILE,
                lookup=lookup,
                scheme_csv_path=scheme_csv,
                scheme_code_col="label",
                formatter=formatter,
                strict_csv_contract=True,
                split_seed=42,
                source_version="test_v1",
            )
            self.assertFalse(art1.reused_cache)
            self.assertTrue(art1.train_csv_path.is_file())
            self.assertTrue(art1.val_csv_path.is_file())
            self.assertTrue(art1.key_csv_path.is_file())
            self.assertTrue(art1.cache_manifest_path.is_file())
            self.assertTrue(art1.quarantine_ledger_path.is_file())

            # Verify literal Year='NA' and canonical 9-component code in written val CSV.
            with art1.val_csv_path.open("r", encoding="utf-8", newline="") as handle:
                val_rows = list(csv.DictReader(handle))
            self.assertEqual(len(val_rows), 1)
            self.assertEqual(val_rows[0]["pst2_1"], "2,35,4,1,2,0,0,0,0")
            self.assertEqual(val_rows[0]["Year"], "NA")

            # Identical call reuses validated cache cleanly.
            art2 = prepare_and_write_finetuning_data(
                dataset_csv,
                save_path=save_dir,
                profile=PST2_V2_PROFILE,
                lookup=lookup,
                scheme_csv_path=scheme_csv,
                scheme_code_col="label",
                formatter=formatter,
                strict_csv_contract=True,
                split_seed=42,
                source_version="test_v1",
            )
            self.assertTrue(art2.reused_cache)
            self.assertEqual(art2.label_map, art1.label_map)

            # Calling via io.prepare_finetuning_data with pst2_v2 reuses the SAME service & cache!
            mapping_via_io = prepare_finetuning_data(
                dataset=dataset_csv,
                input_col="occ1",
                formatter=formatter,
                save_path=str(save_dir),
                share_val=0.1,
                language_col="lang",
                profile=PST2_V2_PROFILE,
                lookup=lookup,
                scheme_csv_path=scheme_csv,
                scheme_code_col="label",
                split_seed=42,
                source_version="test_v1",
                strict_csv_contract=True,
            )
            self.assertEqual(mapping_via_io, art1.label_map)

            # Changing source_version rejects cache unless rebuild_cache=True.
            with self.assertRaises(CacheManifestMismatchError):
                prepare_and_write_finetuning_data(
                    dataset_csv,
                    save_path=save_dir,
                    profile=PST2_V2_PROFILE,
                    lookup=lookup,
                    scheme_csv_path=scheme_csv,
                    scheme_code_col="label",
                    formatter=formatter,
                    strict_csv_contract=True,
                    split_seed=42,
                    source_version="test_v2",
                )

            art3 = prepare_and_write_finetuning_data(
                dataset_csv,
                save_path=save_dir,
                profile=PST2_V2_PROFILE,
                lookup=lookup,
                scheme_csv_path=scheme_csv,
                scheme_code_col="label",
                formatter=formatter,
                strict_csv_contract=True,
                split_seed=42,
                source_version="test_v2",
                rebuild_cache=True,
            )
            self.assertFalse(art3.reused_cache)

            # Reordering cached key.csv on disk triggers CacheManifestMismatchError.
            with art3.key_csv_path.open("r", encoding="utf-8", newline="") as handle:
                key_rows = list(csv.DictReader(handle))
            with art3.key_csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["system_code", "code"])
                writer.writeheader()
                writer.writerows(reversed(key_rows))
            with self.assertRaises(CacheManifestMismatchError):
                prepare_and_write_finetuning_data(
                    dataset_csv,
                    save_path=save_dir,
                    profile=PST2_V2_PROFILE,
                    lookup=lookup,
                    scheme_csv_path=scheme_csv,
                    scheme_code_col="label",
                    formatter=formatter,
                    strict_csv_contract=True,
                    split_seed=42,
                    source_version="test_v2",
                )

    def test_in_memory_cache_invalidation_split_isolation_sixth_slot_and_malformed(self):
        lookup = PST2Lookup.from_mapping(_rich_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        formatter = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)

        # 6th slot column (pst2_6) without curies -> overflow; malformed codes -> quarantined.
        edge_rows = [
            {
                "RowID": "00123",
                "lang": "en",
                "occ1": "six slot trade",
                "pst2_1": "1,1,1,0,0,0,0,0",
                "pst2_2": "2,35,4,1,2,0,0,0",
                "pst2_3": "3,5,13,1,4,1,2,7,1",
                "pst2_4": "4,2,1,0,0,0,0,0",
                "pst2_5": "4,3,1,0,0,0,0,0",
                "pst2_6": "4,4,1,0,0,0,0,0",
            },
            {
                "RowID": "00124",
                "lang": "en",
                "occ1": "bad short code",
                "pst2_1": "1,2,3",
                "pst2_2": "",
                "pst2_3": "",
                "pst2_4": "",
                "pst2_5": "",
            },
            {
                "RowID": "00125",
                "lang": "en",
                "occ1": "NA",
                "pst2_1": "1,bad,0,0,0,0,0,0",
                "pst2_2": "",
                "pst2_3": "",
                "pst2_4": "",
                "pst2_5": "",
            },
        ]
        res = prepare_targets(
            edge_rows,
            profile=PST2_V2_PROFILE,
            lookup=lookup,
            formatter=formatter,
        )
        self.assertEqual(res.records[0].row_id, "00123")
        self.assertEqual(res.records[0].disposition, DISPOSITION_OVERFLOW)
        self.assertEqual(res.records[0].distinct_count, 6)
        self.assertEqual(res.records[1].disposition, DISPOSITION_QUARANTINED)
        self.assertIn("malformed_code", res.records[1].issues)
        self.assertEqual(res.records[2].raw_text, "NA")
        self.assertEqual(res.records[2].disposition, DISPOSITION_QUARANTINED)
        self.assertIn("malformed_code", res.records[2].issues)

        # In-memory dataset caching + cal/test split isolation.
        rows_v1 = [
            {"RowID": "0001", "lang": "en", "occ1": "farmer", "split": "train", "pst2_1": "1,1,1,0,0,0,0,0"},
            {"RowID": "0002", "lang": "en", "occ1": "baker", "split": "val", "pst2_1": "4,2,1,0,0,0,0,0"},
            {"RowID": "0003", "lang": "en", "occ1": "clerk", "split": "cal", "pst2_1": "4,3,1,0,0,0,0,0"},
            {"RowID": "0004", "lang": "en", "occ1": "tailor", "split": "test", "pst2_1": "4,4,1,0,0,0,0,0"},
        ]
        rows_v2 = [
            {"RowID": "0001", "lang": "en", "occ1": "farmer_changed", "split": "train", "pst2_1": "1,1,1,0,0,0,0,0"},
            {"RowID": "0002", "lang": "en", "occ1": "baker", "split": "val", "pst2_1": "4,2,1,0,0,0,0,0"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            save_dir = Path(tmp) / "inmem_cache"
            a1 = prepare_and_write_finetuning_data(
                rows_v1,
                save_path=save_dir,
                profile=PST2_V2_PROFILE,
                lookup=lookup,
                formatter=formatter,
            )
            self.assertFalse(a1.reused_cache)
            # Held-out 'cal' and 'test' rows must NOT appear in data_train.csv or data_val.csv.
            with a1.train_csv_path.open("r", encoding="utf-8", newline="") as handle:
                train_ids = [r["RowID"] for r in csv.DictReader(handle)]
            with a1.val_csv_path.open("r", encoding="utf-8", newline="") as handle:
                val_ids = [r["RowID"] for r in csv.DictReader(handle)]
            self.assertEqual(train_ids, ["0001"])
            self.assertEqual(val_ids, ["0002"])

            # Same in-memory rows reuse cache.
            a2 = prepare_and_write_finetuning_data(
                rows_v1,
                save_path=save_dir,
                profile=PST2_V2_PROFILE,
                lookup=lookup,
                formatter=formatter,
            )
            self.assertTrue(a2.reused_cache)

            # Mutated in-memory rows invalidate cache!
            with self.assertRaises(CacheManifestMismatchError):
                prepare_and_write_finetuning_data(
                    rows_v2,
                    save_path=save_dir,
                    profile=PST2_V2_PROFILE,
                    lookup=lookup,
                    formatter=formatter,
                )

    def test_legacy_hisco_target_prep_compatibility(self):
        rows = [
            {"RowID": "h1", "lang": "en", "occ1": "Smith", "hisco_1": "83110", "hisco_2": ""},
            {"RowID": "h2", "lang": "en", "occ1": "Blank", "hisco_1": "", "hisco_2": ""},
        ]
        res = prepare_targets(
            rows,
            profile=LEGACY_HISCO_PROFILE,
            target_cols=["hisco_1", "hisco_2"],
            slot_capacity=2,
            component_width=5,
        )
        self.assertEqual(res.summary.valid_rows, 1)
        self.assertEqual(res.summary.empty_rows, 1)
        self.assertEqual(res.records[0].distinct_machine_codes, ("83110",))
        self.assertEqual(res.records[0].normalized_text, "smith")

    @unittest.skipUnless(
        SIBLING_V2_LOOKUP_PATH.is_file(),
        "Real PST2_Code_Lookup.json not accessible in sandbox",
    )
    def test_full_4733_real_v2_lookup_zero_collision_roundtrip(self):
        lookup = load_pst2_v2_lookup(SIBLING_V2_LOOKUP_PATH, expected_sha256=PST2_V2_LOOKUP_SHA256)
        self.assertEqual(lookup.size, 4733)
        formatter = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
        seen: set[tuple[int, ...]] = set()
        for rec in lookup.records:
            seq = encode_canonical_sequence(
                [rec.machine_code],
                slot_capacity=5,
                component_width=9,
                map_char_idx=formatter.map_char_idx,
            )
            self.assertNotIn(seq, seen)
            seen.add(seq)
            decoded = formatter.parse_pred_codes(seq)
            self.assertEqual(decoded, [rec.machine_code])
            self.assertEqual(lookup.resolve_machine_code(decoded[0]).uuid, rec.uuid)

    @unittest.skipUnless(
        LEGACY_LOOKUP_PATH.is_file(),
        "Archived updatedPST2CodeDict.json not present",
    )
    def test_archived_legacy_lookup_loads_with_pinned_sha(self):
        legacy_lookup = load_legacy_pst2_lookup(
            LEGACY_LOOKUP_PATH,
            expected_sha256=LEGACY_PST2_V1_LOOKUP_SHA256,
        )
        self.assertEqual(legacy_lookup.code_width, 8)
        self.assertGreater(legacy_lookup.size, 4000)


class TestIOFixesEA3(unittest.TestCase):
    def test_atomic_write_json_and_atomic_torch_save_preserve_target_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            json_path = tmp_path / "manifest.json"
            atomic_write_json({"a": 1, "b": "ok"}, json_path)
            self.assertEqual(json.loads(json_path.read_text(encoding="utf-8")), {"a": 1, "b": "ok"})
            # No leftover temp files.
            self.assertEqual([p.name for p in tmp_path.iterdir()], ["manifest.json"])

            ckpt_path = tmp_path / "weights.bin"
            good_torch = _MockTorch(fail_on_save=False)
            atomic_torch_save({"step": 10}, ckpt_path, torch_module=good_torch)
            loaded = load_checkpoint_cpu(ckpt_path, torch_module=good_torch)
            self.assertEqual(loaded, {"step": 10})
            self.assertEqual(good_torch.load_calls[-1]["map_location"], "cpu")

            # Simulated crash mid-save leaves original target intact and cleans up temp file!
            bad_torch = _MockTorch(fail_on_save=True)
            with self.assertRaises(RuntimeError):
                atomic_torch_save({"step": 999}, ckpt_path, torch_module=bad_torch)
            self.assertEqual(load_checkpoint_cpu(ckpt_path, torch_module=good_torch), {"step": 10})
            self.assertEqual(sorted(p.name for p in tmp_path.iterdir()), ["manifest.json", "weights.bin"])

    def test_load_states_cpu_first_resume_scaler_and_manifest_check(self):
        lookup = PST2Lookup.from_mapping(_rich_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        formatter = construct_pst2_v2_formatter()
        manifest = build_artifact_manifest(
            model_type="mix",
            input_profile=PST2_V2_PROFILE,
            formatter=formatter,
            lookup=lookup,
        )
        mock_torch = _MockTorch()

        with tempfile.TemporaryDirectory() as tmp:
            save_dir = Path(tmp)
            last_bin = save_dir / "last.bin"
            ckpt_payload = {
                "model": {
                    "module.encoder.layer.weight": _MockTensor((8, 8)),
                    "module.linear_decoder.weight": _MockTensor((lookup.size, 8)),
                },
                "optimizer": {"lr": 2e-5},
                "scheduler": {"last_epoch": 50},
                "scaler": {"scale": 1024.0},
                "step": 50,
                "artifact_manifest": manifest.to_dict(),
            }
            atomic_torch_save(ckpt_payload, last_bin, torch_module=mock_torch)

            model = _MockSeq2SeqMixerModel(num_flat_classes=lookup.size)
            optimizer = _MockModule({})
            scheduler = _MockModule({})
            scaler = _MockModule({})

            step = load_states(
                save_dir=str(save_dir),
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                expected_manifest=manifest,
                torch_module=mock_torch,
            )
            self.assertEqual(step, 50)
            self.assertEqual(mock_torch.load_calls[-1]["map_location"], "cpu")
            # DDP 'module.' prefix stripped before load_state_dict.
            self.assertIn("encoder.layer.weight", model.loaded_full[-1])
            self.assertEqual(optimizer.state_dict(), {"lr": 2e-5})
            self.assertEqual(scheduler.state_dict(), {"last_epoch": 50})
            self.assertEqual(scaler.state_dict(), {"scale": 1024.0})

            # Incompatible expected_manifest is rejected!
            bad_manifest = build_artifact_manifest(
                model_type="mix",
                input_profile=LEGACY_PST2_V1_PROFILE,
                component_width=8,
                slot_capacity=4,
                label_map={"1,1,1,0,0,0,0,0": 0},
            )
            with self.assertRaises(ArtifactManifestError):
                load_states(
                    save_dir=str(save_dir),
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    expected_manifest=bad_manifest,
                    torch_module=mock_torch,
                )

            # resume_mode='fresh' ignores last.bin and returns 0.
            self.assertEqual(
                load_states(
                    save_dir=str(save_dir),
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    resume_mode="fresh",
                    torch_module=mock_torch,
                ),
                0,
            )

    def test_load_states_occ_canine_v1_bug_fixed(self):
        class _FakeHFEncoder:
            def __init__(self, out_classes: int):
                self.basemodel = _MockModule({"layer.weight": _MockTensor((8, 8), value=42.0)})
                self.out = _MockModule(
                    {
                        "weight": _MockTensor((out_classes, 8), value=7.0),
                        "bias": _MockTensor((out_classes,), value=3.0),
                    }
                )

        with tempfile.TemporaryDirectory() as tmp:
            # Case A: Compatible head shape (1919 == 1919), only_encoder=False -> loads both encoder & head.
            model_same = _MockSeq2SeqMixerModel(num_flat_classes=1919)
            step_a = load_states(
                save_dir=tmp,
                model=model_same,
                optimizer=None,
                scheduler=None,
                initial_checkpoint="occ-canine-v1",
                only_encoder=False,
                hub_loader=lambda repo: _FakeHFEncoder(1919),
            )
            self.assertEqual(step_a, 0)
            self.assertEqual(len(model_same.encoder.loaded_states), 1)
            self.assertEqual(model_same.encoder.state_dict()["layer.weight"].value, 42.0)
            self.assertEqual(len(model_same.linear_decoder.loaded_states), 1)

            # Case B: Incompatible head shape (PST2 4733 != HISCO 1919) -> loads encoder, skips mismatched head!
            model_pst2 = _MockSeq2SeqMixerModel(num_flat_classes=4733)
            step_b = load_states(
                save_dir=tmp,
                model=model_pst2,
                optimizer=None,
                scheduler=None,
                initial_checkpoint="occ-canine-v1",
                only_encoder=False,
                hub_loader=lambda repo: _FakeHFEncoder(1919),
            )
            self.assertEqual(step_b, 0)
            self.assertEqual(len(model_pst2.encoder.loaded_states), 1)
            self.assertEqual(len(model_pst2.linear_decoder.loaded_states), 0)

            # Case C: only_encoder=True -> never touches linear_decoder even when shapes match.
            model_enc_only = _MockSeq2SeqMixerModel(num_flat_classes=1919)
            step_c = load_states(
                save_dir=tmp,
                model=model_enc_only,
                optimizer=None,
                scheduler=None,
                initial_checkpoint="occ-canine-v1",
                only_encoder=True,
                hub_loader=lambda repo: _FakeHFEncoder(1919),
            )
            self.assertEqual(step_c, 0)
            self.assertEqual(len(model_enc_only.encoder.loaded_states), 1)
            self.assertEqual(len(model_enc_only.linear_decoder.loaded_states), 0)

    def test_save_inference_artifact_and_manifest_cache_helpers(self):
        lookup = PST2Lookup.from_mapping(_rich_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        formatter = construct_pst2_v2_formatter()
        manifest = build_artifact_manifest(
            model_type="mix",
            input_profile=PST2_V2_PROFILE,
            formatter=formatter,
            lookup=lookup,
        )
        mock_torch = _MockTorch()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model = _MockSeq2SeqMixerModel(num_flat_classes=lookup.size)
            weights_path, sidecar_path = save_inference_artifact(
                model,
                tmp_path / "inference_model.bin",
                manifest=manifest,
                torch_module=mock_torch,
            )
            self.assertTrue(weights_path.is_file())
            self.assertIsNotNone(sidecar_path)
            self.assertTrue(sidecar_path.is_file())
            self.assertEqual(load_artifact_manifest(weights_path, inspect_checkpoint=False), manifest)

            loaded_inf = load_checkpoint_cpu(weights_path, torch_module=mock_torch)
            self.assertEqual(loaded_inf["format"], "inference_weights_v1")
            self.assertNotIn("optimizer", loaded_inf)
            self.assertEqual(
                extract_inference_state_dict(loaded_inf)["key"],
                lookup.to_machine_code_to_index(),
            )

            # Manifest-aware cache helper.
            cache_dir = tmp_path / "cache"
            cache_dir.mkdir()
            (cache_dir / "data_train.csv").write_text("occ1\na\n", encoding="utf-8")
            (cache_dir / "data_val.csv").write_text("occ1\nb\n", encoding="utf-8")
            (cache_dir / "key.csv").write_text("system_code,code\n1,1,1,0,0,0,0,0,0,0\n", encoding="utf-8")
            # Note: quote comma-containing system_code properly in key.csv!
            with (cache_dir / "key.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["system_code", "code"])
                writer.writeheader()
                writer.writerow({"system_code": "1,1,1,0,0,0,0,0,0", "code": "0"})

            self.assertEqual(_check_if_data_prepared(str(cache_dir)), {"1,1,1,0,0,0,0,0,0": 0})
            self.assertIs(callable(setup_target_cols), True)

            cm = build_cache_manifest(
                input_file_hashes={"dataset": "c" * 64},
                scheme_digest=lookup.sha256,
                input_profile=PST2_V2_PROFILE,
                target_rules={"slot_capacity": 5},
                split_seed=42,
                source_version="v1",
                label_map={"1,1,1,0,0,0,0,0,0": 0, "2,35,4,1,2,0,0,0,0": 1},
            )
            with (cache_dir / "key.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["system_code", "code"])
                writer.writeheader()
                writer.writerow({"system_code": "1,1,1,0,0,0,0,0,0", "code": "0"})
                writer.writerow({"system_code": "2,35,4,1,2,0,0,0,0", "code": "1"})

            with self.assertRaises(CacheManifestMismatchError):
                check_prepared_data_cache(cache_dir, expected_manifest=cm)
            cm.save(cache_dir / "cache_manifest.json")
            mapping, val_res = check_prepared_data_cache(cache_dir, expected_manifest=cm)
            self.assertEqual(mapping, {"1,1,1,0,0,0,0,0,0": 0, "2,35,4,1,2,0,0,0,0": 1})
            self.assertTrue(val_res.is_valid)

            # Reordering key.csv on disk is caught by check_prepared_data_cache!
            with (cache_dir / "key.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["system_code", "code"])
                writer.writeheader()
                writer.writerow({"system_code": "2,35,4,1,2,0,0,0,0", "code": "1"})
                writer.writerow({"system_code": "1,1,1,0,0,0,0,0,0", "code": "0"})
            with self.assertRaises(CacheManifestMismatchError):
                check_prepared_data_cache(cache_dir, expected_manifest=cm)

    def test_load_states_initial_checkpoint_only_encoder_vs_manifest_rejection(self):
        lookup = PST2Lookup.from_mapping(_rich_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        v2_manifest = build_artifact_manifest(
            model_type="mix",
            input_profile=PST2_V2_PROFILE,
            formatter=construct_pst2_v2_formatter(),
            lookup=lookup,
        )
        v1_manifest = build_artifact_manifest(
            model_type="mix",
            input_profile=LEGACY_PST2_V1_PROFILE,
            component_width=8,
            slot_capacity=4,
            label_map={"1,1,1,0,0,0,0,0": 0},
        )
        mock_torch = _MockTorch()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            init_ckpt = tmp_path / "old_v1.bin"
            atomic_torch_save(
                {
                    "model": {
                        "module.encoder.layer.weight": _MockTensor((8, 8), value=99.0),
                        "module.linear_decoder.weight": _MockTensor((1, 8), value=5.0),
                    },
                    "artifact_manifest": v1_manifest.to_dict(),
                },
                init_ckpt,
                torch_module=mock_torch,
            )
            save_dir = tmp_path / "new_run"
            save_dir.mkdir()

            # Full load of incompatible v1 checkpoint under v2 expected_manifest MUST fail.
            model_full = _MockSeq2SeqMixerModel(num_flat_classes=lookup.size)
            with self.assertRaises(ArtifactManifestError):
                load_states(
                    save_dir=str(save_dir),
                    model=model_full,
                    optimizer=None,
                    scheduler=None,
                    initial_checkpoint=str(init_ckpt),
                    only_encoder=False,
                    expected_manifest=v2_manifest,
                    torch_module=mock_torch,
                )

            # Encoder-only warm-start for new scheme inventory succeeds on CPU!
            model_enc = _MockSeq2SeqMixerModel(num_flat_classes=lookup.size)
            step = load_states(
                save_dir=str(save_dir),
                model=model_enc,
                optimizer=None,
                scheduler=None,
                initial_checkpoint=str(init_ckpt),
                only_encoder=True,
                expected_manifest=v2_manifest,
                torch_module=mock_torch,
            )
            self.assertEqual(step, 0)
            self.assertEqual(mock_torch.load_calls[-1]["map_location"], "cpu")
            self.assertEqual(model_enc.encoder.state_dict()["layer.weight"].value, 99.0)
            self.assertEqual(len(model_enc.linear_decoder.loaded_states), 0)

    @unittest.skipUnless(HAS_TORCH, "torch is required for real torch.save/torch.load test")
    def test_real_torch_atomic_save_and_cpu_load(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "real.bin"
            payload = {"model": {"w": torch.tensor([1.0, 2.0])}, "step": 7}
            atomic_torch_save(payload, path)
            loaded = load_checkpoint_cpu(path, weights_only=False)
            self.assertEqual(loaded["step"], 7)
            self.assertEqual(loaded["model"]["w"].device.type, "cpu")
            self.assertEqual(loaded["model"]["w"].tolist(), [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
