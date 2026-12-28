"""Comprehensive pure-Python test suite for Packages B1, B2, F1-F5, and N4.

Runnable directly inside the standard sandbox with:
    /usr/bin/python3 -m unittest tests/test_inference_and_export_b_f.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from format_preds import (
    MAPPING_STATUS_COMPLETE,
    MAPPING_STATUS_INCOMPLETE,
    OUTPUT_MODE_DICTIONARY,
    OUTPUT_MODE_RECORD,
    RunMetadata,
    deserialize_formatted_entries,
    format_predictions,
    format_predictions_from_metadata,
    load_run_metadata,
    serialize_formatted_entries,
    stream_format_record_mode_to_json,
    write_run_metadata,
)
from histocc.artifact_manifest import build_artifact_manifest
from histocc.benchmark_inference import (
    BenchmarkRow,
    check_output_parity,
    run_decoder_smoke_benchmark,
    run_inference_benchmark,
)
from histocc.calibration import (
    CALIBRATOR_VERSION,
    AbstentionCalibrator,
    RawPredictionSignals,
    SetCorrectnessCalibrator,
    route_prediction_for_review,
)
from histocc.formatter.constants import BOS_IDX, EOS_IDX, PAD_IDX
from histocc.formatter.general_purpose import (
    BlockyFormatter,
    construct_general_purpose_formatter,
    construct_pst2_v2_formatter,
)
from histocc.input_profiles import (
    LEGACY_PST2_V1_PROFILE,
    PST2_V2_PROFILE,
    get_input_profile,
)
from histocc.no_signal import (
    DEFAULT_FREE_TEXT_POLICY,
    STATUS_MISSING,
    STATUS_NO_SIGNAL,
    make_free_text_policy,
    make_numeric_id_policy,
)
from histocc.prediction_assets import (
    BoundedInferenceCache,
    OccCANINE,
    build_inference_cache_key,
    build_prediction_metadata_record,
    build_prefix_table_for_predictor,
    resolve_checkpoint_artifact_metadata,
    validate_decode_mode,
)
from histocc.pst2_lookup import PST2Lookup, compute_file_sha256
from histocc.utils.decoder import (
    DECODER_VERSION,
    CompiledPrefixTable,
    ConstrainedSetDecoder,
    compute_flat_head_agreement,
    rescore_paths_diagnostic,
    validate_max_num_codes,
)
from predict_OCCPAST import (
    FormatOnlyDataset,
    _explicit_format_only_dataset,
    _format_prediction_dataset,
    derive_slot_capacity,
    stream_predict_csv,
    validate_cli_max_num_codes,
)


def _v2_lookup_dict() -> dict[str, dict[str, str]]:
    """Canonical test lookup including 8-component, 9-component, shared-prefix, and meaningful trailing-zero codes."""
    return {
        "11111111-1111-4111-8111-111111111111": {
            "code": "1,1,1,0,0,0,0,0",
            "name": "farmer",
        },
        "22222222-2222-4222-8222-222222222222": {
            "code": "2,35,4,1,2,0,0,1",
            "name": "blacksmith",
        },
        "22222222-2222-4222-8222-222222222223": {
            # Shares the exact first 7 components (2,35,4,1,2,0,0) with blacksmith!
            "code": "2,35,4,1,2,0,0,2",
            "name": "farrier",
        },
        "33333333-3333-4333-8333-333333333333": {
            # Native 9-component code
            "code": "3,5,13,1,4,1,2,7,1",
            "name": "wine agent",
        },
        "44444444-4444-4444-8444-444444444444": {
            # Meaningful trailing zero at component 8/9 vs non-zero sibling below
            "code": "2,1,0,0,0,0,0,0",
            "name": "miller",
        },
        "44444444-4444-4444-8444-444444444445": {
            # Differs ONLY in 9th component (0 vs 1)!
            "code": "2,1,0,0,0,0,0,0,1",
            "name": "windmiller",
        },
        "55555555-5555-4555-8555-555555555555": {
            "code": "4,2,1,0,0,0,0,0",
            "name": "carrier",
        },
        "ea390331-c0b0-438a-bb7d-8633eb790e2c": {
            "code": "5,6,0,0,0,0,0,0",
            "name": "no stated occupation or condition",
        },
    }


def _make_step_logits_for_targets(
    table: CompiledPrefixTable,
    targets_per_row: list[list[tuple[int, ...]]],
    *,
    high: float = 8.0,
    low: float = -2.0,
    extra_noise_token: int | None = None,
    extra_noise_logit: float | None = None,
    force_midblock_pad_logit: float | None = None,
):
    """Build deterministic step_logits_fn for pure-Python ConstrainedSetDecoder testing."""

    def _fn(active_seq: np.ndarray, active_rows: list[int]) -> np.ndarray:
        pos = active_seq.shape[1] - 1
        block_idx = pos // table.block_size
        pos_in_block = pos % table.block_size
        logits = np.full((len(active_rows), table.vocab_size), low, dtype=np.float64)
        for li, r in enumerate(active_rows):
            plan = targets_per_row[r]
            if block_idx < len(plan):
                logits[li, plan[block_idx][pos_in_block]] = high
                if force_midblock_pad_logit is not None and pos_in_block > 0:
                    logits[li, table.pad_idx] = force_midblock_pad_logit
            else:
                logits[li, table.pad_idx] = high
            if extra_noise_token is not None and extra_noise_logit is not None:
                logits[li, extra_noise_token] = extra_noise_logit
        return logits

    return _fn


class TestConstrainedSetDecoderB1F1F2(unittest.TestCase):
    def setUp(self):
        self.lookup = PST2Lookup.from_mapping(_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        self.formatter = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
        self.table = CompiledPrefixTable.from_lookup(self.lookup, self.formatter, strict=True)
        self.decoder = ConstrainedSetDecoder(self.table, slot_capacity=5)

    def test_five_distinct_code_round_trip_through_decoder_and_uri_export(self):
        five_machine_codes = [
            "1,1,1,0,0,0,0,0,0",
            "2,35,4,1,2,0,0,1,0",
            "2,35,4,1,2,0,0,2,0",
            "3,5,13,1,4,1,2,7,1",
            "2,1,0,0,0,0,0,0,1",
        ]
        blocks = [self.table.code_to_block[c] for c in five_machine_codes]
        step_fn = _make_step_logits_for_targets(self.table, [blocks])

        # Flat head agrees on all 5 codes
        flat_idx_to_code = {i: rec.machine_code for i, rec in enumerate(self.lookup.records)}
        flat_logits = np.full((1, len(flat_idx_to_code)), -5.0, dtype=np.float64)
        for idx, c in flat_idx_to_code.items():
            if c in five_machine_codes:
                flat_logits[0, idx] = 5.0

        res = self.decoder.decode_stepwise(
            step_fn,
            batch_size=1,
            max_num_codes=5,
            flat_logits=flat_logits,
            flat_index_to_code=flat_idx_to_code,
        )

        self.assertEqual(list(res.codes[0]), five_machine_codes)
        self.assertEqual(res.scores[0].predicted_count, 5)
        self.assertTrue(res.scores[0].hit_slot_cap)
        self.assertFalse(res.scores[0].stopped_cleanly)
        self.assertEqual(res.scores[0].step_count, 45)  # 5 blocks * 9 components
        self.assertLess(res.scores[0].log_prob_sum, 0.0)
        self.assertTrue(res.flat_agreement[0]["exact_agreement"])
        self.assertAlmostEqual(res.flat_agreement[0]["jaccard"], 1.0)

        # Formatter clean_pred round-trips all 5 blocks identically.
        cleaned = self.formatter.clean_pred(res.sequences[0], max_num_codes=5)
        self.assertEqual(cleaned.split("&"), five_machine_codes)

        # Export through format_preds -> URIs & exact external codes round-trip cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_path = tmp_path / "lookup.json"
            lookup_path.write_text(json.dumps(_v2_lookup_dict()), encoding="utf-8")
            pst_csv = tmp_path / "preds.csv"
            with pst_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["row_ordinal", "id", "occ1_raw", "lang", "pst_1", "pst_2", "pst_3", "pst_4", "pst_5", "hit_slot_cap"])
                w.writerow([0, "0001", "five-job artisan", "en", *five_machine_codes, "True"])

            entries, stats = format_predictions(
                pst2_csv_path=pst_csv,
                pst2_lookup_json_path=lookup_path,
                profile=PST2_V2_PROFILE,
                output_mode=OUTPUT_MODE_RECORD,
            )
            self.assertEqual(stats.failures, 0)
            self.assertEqual(stats.incomplete_uri_mappings, 0)
            pred = entries[0].predictions[0]
            self.assertEqual(len(pred.uris), 5)
            self.assertEqual(
                pred.codes,
                [
                    "1,1,1,0,0,0,0,0",
                    "2,35,4,1,2,0,0,1",
                    "2,35,4,1,2,0,0,2",
                    "3,5,13,1,4,1,2,7,1",
                    "2,1,0,0,0,0,0,0,1",
                ],
            )
            self.assertTrue(pred.hit_slot_cap)
            self.assertTrue(pred.uri_mapping_complete)
            self.assertEqual(pred.mapping_status, MAPPING_STATUS_COMPLETE)

            ser = serialize_formatted_entries(entries)
            self.assertEqual(serialize_formatted_entries(deserialize_formatted_entries(ser)), ser)

    def test_caps_one_and_two_with_cap_hit_and_invalid_cap_rejection(self):
        five_codes = [
            "1,1,1,0,0,0,0,0,0",
            "2,35,4,1,2,0,0,1,0",
            "3,5,13,1,4,1,2,7,1",
            "4,2,1,0,0,0,0,0,0",
            "2,1,0,0,0,0,0,0,0",
        ]
        blocks = [self.table.code_to_block[c] for c in five_codes]
        step_fn = _make_step_logits_for_targets(self.table, [blocks])

        for cap in (1, 2):
            with self.subTest(max_num_codes=cap):
                res = self.decoder.decode_stepwise(step_fn, batch_size=1, max_num_codes=cap)
                self.assertEqual(list(res.codes[0]), five_codes[:cap])
                self.assertEqual(res.scores[0].predicted_count, cap)
                self.assertTrue(res.scores[0].hit_slot_cap)
                self.assertFalse(res.scores[0].stopped_cleanly)
                self.assertEqual(res.scores[0].step_count, cap * 9)
                self.assertEqual(
                    self.formatter.clean_pred(res.sequences[0], max_num_codes=cap).split("&"),
                    five_codes[:cap],
                )

        # Invalid max_num_codes rejected strictly across decoder & CLI validators.
        for bad_cap in (0, -1, 6, 99, True):
            with self.subTest(bad_cap=bad_cap):
                with self.assertRaises(ValueError):
                    validate_max_num_codes(bad_cap, 5)
                with self.assertRaises(ValueError):
                    validate_cli_max_num_codes(bad_cap, 5)
                with self.assertRaises(ValueError):
                    self.decoder.decode_stepwise(step_fn, batch_size=1, max_num_codes=bad_cap)

    def test_broken_prefix_and_bad_keys_rejected_explicitly(self):
        # Empty legal code list rejected.
        with self.assertRaises(ValueError):
            CompiledPrefixTable.from_token_blocks([], block_size=9)
        with self.assertRaises(ValueError):
            CompiledPrefixTable.from_code_strings([], self.formatter, strict=True)

        # Bad prefix keys under pst2_v2 fail loudly (never silently skipped).
        for bad_key in ("TBD", "", "1,2,3", "1,1,1,0,0,0,0,0&2,35,4,1,2,0,0,1", None):
            with self.subTest(bad_key=bad_key):
                with self.assertRaises(ValueError):
                    build_prefix_table_for_predictor(
                        [bad_key],  # type: ignore[list-item]
                        self.formatter,
                        input_profile=PST2_V2_PROFILE,
                    )

        # EOS-padded block inside a strict prefix table is rejected.
        legacy_fmt = construct_general_purpose_formatter(
            block_size=9,
            target_cols=[f"pst2_{i}" for i in range(1, 6)],
            use_within_block_sep=True,
        )
        with self.assertRaises(ValueError):
            CompiledPrefixTable.from_code_strings(
                ["1,1,1,0,0,0,0,0"],  # Legacy EOS-pads slot 9 with EOS_IDX!
                legacy_fmt,
                strict=True,
            )

        # Missing prefix & impossible transition raise ValueError explicitly.
        with self.assertRaises(ValueError):
            self.table.state_for_prefix((999999,))
        with self.assertRaises(ValueError):
            self.table.allowed_next_tokens((999999,))
        with self.assertRaises(ValueError):
            self.table.transition(0, EOS_IDX)

    def test_score_all_explicitly_rejected(self):
        with self.assertRaises(NotImplementedError):
            validate_decode_mode("score_all")
        with self.assertRaises(ValueError):
            validate_decode_mode("beam_magic")
        self.assertEqual(validate_decode_mode("trie"), "trie")

        # OccCANINE.predict also rejects score_all immediately.
        stub = object.__new__(OccCANINE)
        stub.system = "pst"
        stub.model_type = "mix"
        stub.slot_capacity = 5
        stub.input_profile = get_input_profile(PST2_V2_PROFILE)
        stub.valid_pst2_decode_mode = "trie"
        with self.assertRaises(NotImplementedError):
            stub.predict(["blacksmith"], valid_pst2_decode_mode="score_all")

    def test_duplicate_prevention_allows_shared_prefix_distinct_code(self):
        # blacksmith = 2,35,4,1,2,0,0,1,0 and farrier = 2,35,4,1,2,0,0,2,0 share 7 components!
        blacksmith_blk = self.table.code_to_block["2,35,4,1,2,0,0,1,0"]
        farrier_blk = self.table.code_to_block["2,35,4,1,2,0,0,2,0"]
        self.assertEqual(blacksmith_blk[:7], farrier_blk[:7])
        self.assertNotEqual(blacksmith_blk[7], farrier_blk[7])

        # Model tries to emit blacksmith TWICE, with farrier as 2nd choice at pos 7, and carrier in slot 3.
        def _dup_trying_logits(active_seq: np.ndarray, active_rows: list[int]) -> np.ndarray:
            pos = active_seq.shape[1] - 1
            block_idx = pos // 9
            pos_in_block = pos % 9
            logits = np.full((len(active_rows), self.table.vocab_size), -5.0, dtype=np.float64)
            if block_idx in (0, 1):
                # Always strongly prefers blacksmith!
                logits[:, blacksmith_blk[pos_in_block]] = 10.0
                # Slightly prefers farrier over everything else at pos 7
                logits[:, farrier_blk[pos_in_block]] = max(logits[0, farrier_blk[pos_in_block]], 5.0)
            elif block_idx == 2:
                # Tries blacksmith again -> token "2" still leads to miller/windmiller, so at pos 1
                # the exhausted subtree "35" is pruned and decoder moves to "1" (miller)!
                logits[:, blacksmith_blk[pos_in_block]] = 10.0
                logits[:, self.table.pad_idx] = 4.0
            elif block_idx == 3:
                logits[:, self.table.pad_idx] = 10.0
            return logits

        res = self.decoder.decode_stepwise(_dup_trying_logits, batch_size=1, max_num_codes=5)
        # Slot 1 gets blacksmith; Slot 2 is blocked from repeating blacksmith but ALLOWED along
        # the shared 7-token prefix to emit farrier; Slot 3 sees (2,35) exhausted and enters miller;
        # Slot 4 stops cleanly!
        self.assertEqual(
            list(res.codes[0]),
            ["2,35,4,1,2,0,0,1,0", "2,35,4,1,2,0,0,2,0", "2,1,0,0,0,0,0,0,0"],
        )
        self.assertTrue(res.scores[0].stopped_cleanly)
        self.assertFalse(res.scores[0].hit_slot_cap)

        # Direct prefix table check: after both blacksmith & farrier are completed,
        # token "35" at prefix ("2",) has 0 remaining leaves and is pruned, while "1" (miller) stays!
        tok_2 = self.formatter.map_char_idx["2"]
        tok_35 = self.formatter.map_char_idx["35"]
        tok_1 = self.formatter.map_char_idx["1"]
        allowed_after_one = self.table.allowed_next_tokens((tok_2,), completed_blocks=[blacksmith_blk])
        self.assertIn(tok_35, allowed_after_one)  # farrier still lives under (2, 35)!
        allowed_after_both = self.table.allowed_next_tokens(
            (tok_2,), completed_blocks=[blacksmith_blk, farrier_blk]
        )
        self.assertNotIn(tok_35, allowed_after_both)  # exhausted subtree pruned!
        self.assertIn(tok_1, allowed_after_both)  # miller/windmiller branch still open!

    def test_permanent_whole_code_stop_and_log_space_scoring_excludes_padding(self):
        farmer_blk = self.table.code_to_block["1,1,1,0,0,0,0,0,0"]
        carrier_blk = self.table.code_to_block["4,2,1,0,0,0,0,0,0"]

        # Row 0 stops after 1 code (even though mid-block PAD has huge logit=50, PAD is forbidden mid-block!).
        # Row 1 emits 2 codes then stops.
        step_fn = _make_step_logits_for_targets(
            self.table,
            [[farmer_blk], [farmer_blk, carrier_blk]],
            high=6.0,
            low=-2.0,
            force_midblock_pad_logit=50.0,
        )
        res = self.decoder.decode_stepwise(step_fn, batch_size=2, max_num_codes=5)

        self.assertEqual(list(res.codes[0]), ["1,1,1,0,0,0,0,0,0"])
        self.assertEqual(list(res.codes[1]), ["1,1,1,0,0,0,0,0,0", "4,2,1,0,0,0,0,0,0"])
        self.assertTrue(res.scores[0].stopped_cleanly)
        self.assertTrue(res.scores[1].stopped_cleanly)
        self.assertFalse(res.scores[0].hit_slot_cap)
        self.assertFalse(res.scores[1].hit_slot_cap)

        # Row 0 took 9 code tokens + 1 STOP decision = 10 active steps (forced padding excluded!).
        self.assertEqual(res.scores[0].step_count, 10)
        self.assertIsNotNone(res.scores[0].stop_log_prob)
        # Row 1 took 18 code tokens + 1 STOP decision = 19 active steps.
        self.assertEqual(res.scores[1].step_count, 19)
        self.assertIsNotNone(res.scores[1].stop_log_prob)
        # Batch early-stopped right after Row 1 stopped (step 19 < 45)!
        self.assertEqual(res.early_stopped_step, 19)
        # Mid-block huge PAD logit produced measurable discarded_prob_mass BEFORE constraints!
        self.assertGreater(res.scores[0].discarded_prob_mass, 0.5)
        # Forced padding positions in sequence remain PAD_IDX permanently after stop.
        self.assertTrue(np.all(res.sequences[0, 1 + 9 : 1 + 45] == PAD_IDX))

    def test_diagnostic_permutation_rescoring_deduplicates_and_initializes_all(self):
        # Identical duplicate paths in input should be deduplicated and all scores initialized/valid.
        paths = [[5, 6], [6, 5], [5, 6]]

        def _logits_fn(seq: np.ndarray) -> np.ndarray:
            logits = np.zeros((seq.shape[0], 10), dtype=np.float64)
            logits[:, 5] = 2.0
            logits[:, 6] = 1.0
            return logits

        dedup_scores = rescore_paths_diagnostic(_logits_fn, paths, batch_size=2, deduplicate=True)
        self.assertEqual(dedup_scores.shape, (2, 2))
        self.assertTrue(np.all(np.isfinite(dedup_scores)))
        self.assertTrue(np.all(dedup_scores > 0.0))

        full_scores = rescore_paths_diagnostic(_logits_fn, paths, batch_size=2, deduplicate=False)
        self.assertEqual(full_scores.shape, (2, 3))
        np.testing.assert_allclose(full_scores[:, 0], full_scores[:, 2])

        # Verify OccCANINE.predict disables permutation rescoring by default (opt-in diagnostic only).
        import inspect
        sig = inspect.signature(OccCANINE.predict)
        self.assertIs(sig.parameters["diagnostic_rescore_permutations"].default, False)
        self.assertIs(sig.parameters["order_invariant_conf"].default, None)

    def test_flat_head_agreement_and_meaningful_trailing_zero_in_predictor(self):
        idx_to_code = {0: "2,1,0,0,0,0,0,0,0", 1: "2,1,0,0,0,0,0,0,1", 2: "4,2,1,0,0,0,0,0,0"}
        ag = compute_flat_head_agreement(
            ["2,1,0,0,0,0,0,0,0", "2,1,0,0,0,0,0,0,1"],
            np.array([0.92, 0.88, 0.10]),
            idx_to_code,
        )
        self.assertTrue(ag["exact_agreement"])
        self.assertAlmostEqual(ag["jaccard"], 1.0)
        self.assertAlmostEqual(ag["flat_min_support"], 0.88)

        # Meaningful trailing zero is never stripped under pst2_v2.
        stub = object.__new__(OccCANINE)
        stub.system = "pst"
        stub.use_within_block_sep = True
        stub.input_profile = get_input_profile(PST2_V2_PROFILE)
        stub.key = {0: "2,1", 1: "2,1,0,0,0,0,0,0,0", 2: "2,1,0,0,0,0,0,0,1"}
        inv_key = {v: k for k, v in stub.key.items()}
        self.assertEqual(stub._normalize_code_for_lookup("2,1,0,0,0,0,0,0", inv_key), "2,1,0,0,0,0,0,0,0")
        self.assertEqual(stub._normalize_code_for_lookup("2,1,0,0,0,0,0,0,1", inv_key), "2,1,0,0,0,0,0,0,1")
        # Unmapped code with trailing zeros is NOT silently stripped to "2,1" under pst2_v2!
        self.assertEqual(stub._normalize_code_for_lookup("2,1,7,0,0,0,0,0,0", inv_key), "2,1,7,0,0,0,0,0,0")


class TestManifestCacheAndExportB2(unittest.TestCase):
    def test_manifest_first_resolution_replaces_dict_length_heuristic(self):
        lookup = PST2Lookup.from_mapping(_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        manifest = build_artifact_manifest(
            model_type="mix",
            input_profile=PST2_V2_PROFILE,
            slot_capacity=5,
            component_width=9,
            lookup=lookup,
            weights_digest="a" * 64,
        )

        # Case 1: embedded manifest resolves immediately regardless of checkpoint dict length.
        ckpt_with_manifest = {
            "artifact_manifest": manifest.to_dict(),
            "model": {"linear_decoder.bias": [0.0], "decoder.head.weight": [[0.0]]},
            **{f"extra_{i}": i for i in range(15)},  # Length = 17 (previously failed len > 100 / < 10!)
        }
        resolved = resolve_checkpoint_artifact_metadata(ckpt_with_manifest, lookup=lookup)
        self.assertEqual(resolved.model_type, "mix")
        self.assertEqual(resolved.slot_capacity, 5)
        self.assertEqual(resolved.component_width, 9)

        # Case 2: OccCANINE._derive_model_type handles arbitrary-length legacy dicts by structural keys.
        stub = object.__new__(OccCANINE)
        stub.artifact_manifest = None
        legacy_15_key_mix = {
            "model": {"linear_decoder.bias": [0.0], "decoder.head.weight": [[0.0]]},
            **{f"meta_{i}": i for i in range(14)},  # len == 15!
        }
        self.assertEqual(stub._derive_model_type(legacy_15_key_mix), "mix")
        legacy_seq2seq = {"model": {"decoder.head.weight": [[0.0]]}, **{f"m{i}": i for i in range(12)}}
        self.assertEqual(stub._derive_model_type(legacy_seq2seq), "seq2seq")
        legacy_flat = {"basemodel.pooler.dense.bias": [0.0], "out.weight": [[0.0]]}
        self.assertEqual(stub._derive_model_type(legacy_flat), "flat")

        # Case 3: derive_slot_capacity reads manifest sidecar JSON without torch.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_bin = tmp_path / "model.bin"
            fake_bin.write_bytes(b"placeholder")
            manifest.save(tmp_path / "artifact_manifest.json")
            self.assertEqual(derive_slot_capacity(model_bin=fake_bin, profile=LEGACY_PST2_V1_PROFILE), 5)

    def test_inference_cache_key_sensitive_to_all_seven_dimensions(self):
        base = dict(
            weights_id="w_v1",
            input_profile=PST2_V2_PROFILE,
            source_policy_cache_key=DEFAULT_FREE_TEXT_POLICY.cache_key(),
            lookup_sha256="1" * 64,
            decoding_options={"max_num_codes": 5, "constrain": True},
            lang="en",
            model_text="smith/baker",
            calibration_version="pst2_set_calibrator_v1",
        )
        base_key = build_inference_cache_key(**base)

        mutations = [
            ("weights_id", "w_v2"),
            ("input_profile", LEGACY_PST2_V1_PROFILE),
            ("source_policy_cache_key", make_numeric_id_policy().cache_key()),
            ("lookup_sha256", "2" * 64),
            ("decoding_options", {"max_num_codes": 2, "constrain": True}),
            ("lang", "fr"),
            ("model_text", "baker/smith"),
            ("calibration_version", "pst2_set_calibrator_v2"),
        ]
        for field_name, new_val in mutations:
            with self.subTest(mutated=field_name):
                mutated = dict(base)
                mutated[field_name] = new_val
                self.assertNotEqual(build_inference_cache_key(**mutated), base_key)

    def test_bounded_inference_cache_lru_and_sqlite_eviction(self):
        # In-memory LRU
        mem_cache = BoundedInferenceCache(max_entries=2)
        mem_cache.put("k1", {"v": 1})
        mem_cache.put("k2", {"v": 2})
        self.assertEqual(mem_cache.get("k1"), {"v": 1})  # k1 now MRU
        mem_cache.put("k3", {"v": 3})  # evicts k2
        self.assertIsNone(mem_cache.get("k2"))
        self.assertEqual(mem_cache.get("k1"), {"v": 1})
        self.assertEqual(mem_cache.evictions, 1)

        # SQLite-backed bounded cache
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cache.sqlite"
            with BoundedInferenceCache(max_entries=2, sqlite_path=db_path) as sql_cache:
                sql_cache.put("k1", {"v": 1})
                sql_cache.put("k2", {"v": 2})
                self.assertEqual(sql_cache.get("k1"), {"v": 1})
                sql_cache.put("k3", {"v": 3})
                self.assertIsNone(sql_cache.get("k2"))
                self.assertEqual(sql_cache.get("k3"), {"v": 3})
                self.assertEqual(len(sql_cache), 2)
                self.assertEqual(sql_cache.evictions, 1)

    def test_record_vs_dictionary_modes_variants_langs_dups_blanks_incomplete_uri_trailing_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_path = tmp_path / "PST2_Code_Lookup.json"
            lookup_path.write_text(json.dumps(_v2_lookup_dict()), encoding="utf-8")
            lookup_sha = compute_file_sha256(lookup_path)

            # Input CSV covering ALL B2 acceptance edge cases:
            # 0: repeated leading-zero ID "001", variant 1 "Smith,  Baker" (en)
            # 1: repeated leading-zero ID "001", variant 2 "  Smith, Baker  " (en) -> normalizes together!
            # 2: identical title "baker" in en
            # 3: identical title "baker" in fr -> kept distinct in dictionary mode!
            # 4: blank "" -> preserved losslessly (missing, conf=None)
            # 5: missing 2nd URI -> marked incomplete_uri_mapping, retains BOTH original codes!
            # 6: meaningful trailing zero ("2,1,0,0,0,0,0,0" vs "2,1,0,0,0,0,0,0,1")
            # 7: meaningful non-zero 9th component ("2,1,0,0,0,0,0,0,1")
            input_csv = tmp_path / "input.csv"
            with input_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "occ1_original", "lang_col"])
                w.writerow(["001", "Smith,  Baker", "en"])
                w.writerow(["001", "  Smith, Baker  ", "en"])
                w.writerow(["002", "baker", "en"])
                w.writerow(["003", "baker", "fr"])
                w.writerow(["004", "", "en"])
                w.writerow(["005", "mystery/blacksmith", "en"])
                w.writerow(["006", "miller", "en"])
                w.writerow(["007", "windmiller", "en"])

            seen_calls: list[tuple[str, str]] = []

            def _mock_pst(texts, lang, k_pred, debug, max_num_codes):
                out = []
                for t, l in zip(texts, lang):
                    seen_calls.append((l, t))
                    if t == "Smith, Baker":
                        out.append({"pst_1": "2,35,4,1,2,0,0,1,0", "desc_1": "blacksmith", "conf": 0.91})
                    elif t == "baker" and l == "en":
                        out.append({"pst_1": "1,1,1,0,0,0,0,0,0", "desc_1": "farmer", "conf": 0.85})
                    elif t == "baker" and l == "fr":
                        out.append({"pst_1": "4,2,1,0,0,0,0,0,0", "desc_1": "carrier", "conf": 0.87})
                    elif t == "mystery/blacksmith":
                        # 1st code valid, 2nd code NOT in lookup!
                        out.append({
                            "pst_1": "2,35,4,1,2,0,0,1,0",
                            "desc_1": "blacksmith",
                            "pst_2": "9,9,9,9,9,9,9,9,9",
                            "desc_2": "Unknown code",
                            "conf": 0.61,
                        })
                    elif t == "miller":
                        out.append({"pst_1": "2,1,0,0,0,0,0,0,0", "desc_1": "miller", "conf": 0.94})
                    elif t == "windmiller":
                        out.append({"pst_1": "2,1,0,0,0,0,0,0,1", "desc_1": "windmiller", "conf": 0.95})
                    else:
                        out.append({"pst_1": "1,1,1,0,0,0,0,0,0", "desc_1": "farmer", "conf": 0.80})
                return out

            out_rec_dir = tmp_path / "out_record"
            rec_res = stream_predict_csv(
                input_csv,
                output_dir=out_rec_dir,
                pst_model=_mock_pst,
                pst_model_slug="pst2-v2-test",
                lookup_path=lookup_path,
                expected_lookup_sha256=lookup_sha,
                profile=PST2_V2_PROFILE,
                output_mode=OUTPUT_MODE_RECORD,
                language_column="lang_col",
                chunksize=3,  # multiple chunks!
                max_num_codes=5,
                slot_capacity=5,
            )

            # 8 source rows -> 7 usable -> 6 unique model inputs (variants merged; blank skipped!).
            self.assertEqual(rec_res.total_source_rows, 8)
            self.assertEqual(rec_res.unique_model_inputs, 6)
            self.assertEqual(len(seen_calls), 6)
            self.assertEqual(rec_res.cache_hits, 1)  # "  Smith, Baker  " hit "Smith, Baker"!
            self.assertEqual(rec_res.duplicate_id_rows, 2)
            self.assertEqual(rec_res.uri_failures, 1)
            self.assertEqual(rec_res.incomplete_uri_mappings, 1)

            # Record JSON has exact 1:1 count and order with leading-zero IDs & duplicate flags.
            rec_json = json.loads(rec_res.output_json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(rec_json), 8)
            self.assertEqual([e["row_ordinal"] for e in rec_json], list(range(8)))
            self.assertEqual([e["id"] for e in rec_json], ["001", "001", "002", "003", "004", "005", "006", "007"])
            self.assertEqual([e["is_duplicate_id"] for e in rec_json], [True, True, False, False, False, False, False, False])
            self.assertEqual(rec_json[0]["string"], "Smith,  Baker")
            self.assertEqual(rec_json[1]["string"], "  Smith, Baker  ")
            self.assertEqual(rec_json[0]["model_text"], "Smith, Baker")
            self.assertEqual(rec_json[1]["model_text"], "Smith, Baker")

            # Blank row preserved losslessly with conf=None.
            blank_pred = rec_json[4]["predictions"][0]
            self.assertEqual(blank_pred["input_status"], STATUS_MISSING)
            self.assertIsNone(blank_pred["conf"])
            self.assertEqual(blank_pred["uris"], [])

            # Missing 2nd URI marked incomplete while retaining original prediction!
            incomp = rec_json[5]["predictions"][0]
            self.assertEqual(incomp["mapping_status"], MAPPING_STATUS_INCOMPLETE)
            self.assertFalse(incomp["uri_mapping_complete"])
            self.assertEqual(incomp["uris"], ["pst2:22222222-2222-4222-8222-222222222222"])
            self.assertEqual(incomp["unmapped_codes"], ["9,9,9,9,9,9,9,9,9"])
            self.assertEqual(
                incomp["original_predicted_codes"],
                ["2,35,4,1,2,0,0,1,0", "9,9,9,9,9,9,9,9,9"],
            )

            # Meaningful trailing zero distinguished cleanly from 9th-component=1!
            self.assertEqual(rec_json[6]["predictions"][0]["uris"], ["pst2:44444444-4444-4444-8444-444444444444"])
            self.assertEqual(rec_json[6]["predictions"][0]["codes"], ["2,1,0,0,0,0,0,0"])
            self.assertEqual(rec_json[7]["predictions"][0]["uris"], ["pst2:44444444-4444-4444-8444-444444444445"])
            self.assertEqual(rec_json[7]["predictions"][0]["codes"], ["2,1,0,0,0,0,0,0,1"])

            # Dictionary mode via RunMetadata sidecar (--format-only pairing) accounts for ALL 8 source rows!
            dict_entries, dict_stats, loaded_meta = format_predictions_from_metadata(
                rec_res.metadata_path,
                output_mode=OUTPUT_MODE_DICTIONARY,
            )
            self.assertEqual(loaded_meta.input_row_count, 8)
            self.assertEqual(dict_stats.total_source_rows, 8)
            self.assertEqual(sum(e.row_count for e in dict_entries), 8)
            # 7 distinct (lang, model_text) pairs: ("en","Smith, Baker"), ("en","baker"),
            # ("fr","baker"), ("en",""), ("en","mystery/blacksmith"), ("en","miller"), ("en","windmiller").
            self.assertEqual(len(dict_entries), 7)

            by_key = {(e.lang, e.model_text): e for e in dict_entries}
            sb_entry = by_key[("en", "Smith, Baker")]
            self.assertEqual(sb_entry.row_count, 2)
            self.assertEqual(sb_entry.original_variants, ["Smith,  Baker", "  Smith, Baker  "])
            self.assertEqual([rl["row_ordinal"] for rl in sb_entry.row_links], [0, 1])
            self.assertTrue(all(rl["is_duplicate_id"] for rl in sb_entry.row_links))

            # Identical titles in 2 languages stayed separate with distinct predictions!
            self.assertIn(("en", "baker"), by_key)
            self.assertIn(("fr", "baker"), by_key)
            self.assertNotEqual(
                by_key[("en", "baker")].predictions[0].uris,
                by_key[("fr", "baker")].predictions[0].uris,
            )

            # Metadata-paired --format-only rejects mismatched profile or lookup digest!
            with self.assertRaises(ValueError):
                format_predictions(
                    metadata_path=rec_res.metadata_path,
                    profile=LEGACY_PST2_V1_PROFILE,
                )
            with self.assertRaises(ValueError):
                format_predictions(
                    metadata_path=rec_res.metadata_path,
                    profile=PST2_V2_PROFILE,
                    expected_lookup_sha256="0" * 64,
                )

    def test_streaming_bounded_lru_and_sqlite_parity_with_unbounded_single_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_path = tmp_path / "lookup.json"
            lookup_path.write_text(json.dumps(_v2_lookup_dict()), encoding="utf-8")

            input_csv = tmp_path / "stream_parity.csv"
            titles = [
                ("001", "farmer", "en"),
                ("002", "blacksmith", "en"),
                ("003", "miller", "en"),
                ("004", "carrier", "en"),
                ("001", "farmer", "en"),      # duplicate ID + repeat title across chunks
                ("005", "  blacksmith ", "en"),  # variant normalizing to blacksmith
                ("006", "***", "en"),
                ("007", "", "en"),
                ("008", "miller", "fr"),      # same title, different lang
                ("009", "farmer", "en"),
            ]
            with input_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "occ1_original", "lang_col"])
                w.writerows(titles)

            def _deterministic_model(texts, lang, k_pred, debug, max_num_codes):
                code_by_title = {
                    "farmer": "1,1,1,0,0,0,0,0,0",
                    "blacksmith": "2,35,4,1,2,0,0,1,0",
                    "miller": "2,1,0,0,0,0,0,0,0",
                    "carrier": "4,2,1,0,0,0,0,0,0",
                }
                return [
                    {
                        "pst_1": code_by_title.get(t, "1,1,1,0,0,0,0,0,0"),
                        "desc_1": t,
                        "conf": 0.90 if l == "en" else 0.80,
                    }
                    for t, l in zip(texts, lang)
                ]

            base_res = stream_predict_csv(
                input_csv,
                output_dir=tmp_path / "base",
                pst_model=_deterministic_model,
                lookup_path=lookup_path,
                profile=PST2_V2_PROFILE,
                output_mode=OUTPUT_MODE_RECORD,
                language_column="lang_col",
                chunksize=100,
                cache_max_entries=1000,
            )
            lru_res = stream_predict_csv(
                input_csv,
                output_dir=tmp_path / "lru_small",
                pst_model=_deterministic_model,
                lookup_path=lookup_path,
                profile=PST2_V2_PROFILE,
                output_mode=OUTPUT_MODE_RECORD,
                language_column="lang_col",
                chunksize=2,
                cache_max_entries=2,  # forces LRU evictions!
            )
            sqlite_res = stream_predict_csv(
                input_csv,
                output_dir=tmp_path / "sqlite_small",
                pst_model=_deterministic_model,
                lookup_path=lookup_path,
                profile=PST2_V2_PROFILE,
                output_mode=OUTPUT_MODE_RECORD,
                language_column="lang_col",
                chunksize=2,
                cache_max_entries=2,  # forces SQLite evictions!
                cache_sqlite_path=tmp_path / "cache.sqlite",
            )

            self.assertGreater(lru_res.cache_evictions, 0)
            self.assertGreater(sqlite_res.cache_evictions, 0)

            base_json = json.loads(base_res.output_json_path.read_text(encoding="utf-8"))
            lru_json = json.loads(lru_res.output_json_path.read_text(encoding="utf-8"))
            sqlite_json = json.loads(sqlite_res.output_json_path.read_text(encoding="utf-8"))

            self.assertEqual(lru_json, base_json)
            self.assertEqual(sqlite_json, base_json)


class TestCalibrationAndN4AbstentionF3N4(unittest.TestCase):
    def _synthetic_calibration_data(self):
        rng = np.random.default_rng(123)
        signals: list[RawPredictionSignals] = []
        labels: list[int] = []

        # 80 English examples (abundant -> gets per-language model) + 10 Danish examples (sparse -> global fallback).
        for lang, count in (("en", 80), ("da", 10)):
            for i in range(count):
                is_correct = 1 if i < int(count * 0.7) else 0
                if is_correct:
                    mean_lp = float(rng.normal(-0.08, 0.05))
                    min_m = float(rng.normal(3.5, 0.5))
                    disc = float(np.clip(rng.normal(0.02, 0.01), 0.0, 1.0))
                    flat_ag = float(np.clip(rng.normal(0.95, 0.05), 0.0, 1.0))
                else:
                    mean_lp = float(rng.normal(-1.4, 0.3))
                    min_m = float(rng.normal(0.15, 0.1))
                    disc = float(np.clip(rng.normal(0.45, 0.1), 0.0, 1.0))
                    flat_ag = float(np.clip(rng.normal(0.2, 0.1), 0.0, 1.0))
                signals.append(
                    RawPredictionSignals(
                        log_prob_sum=mean_lp * 10.0,
                        mean_log_prob=mean_lp,
                        stop_log_prob=-0.05 if is_correct else -1.2,
                        min_margin=min_m,
                        predicted_count=1 if i % 3 else 2,
                        discarded_prob_mass=disc,
                        is_truncated=False,
                        hit_slot_cap=False,
                        flat_head_agreement=flat_ag,
                        lang=lang,
                        source="census_a" if i % 2 == 0 else "probate_b",
                    )
                )
                labels.append(is_correct)
        return signals, labels

    def test_set_correctness_calibrator_fit_fallback_threshold_version_round_trip(self):
        signals, labels = self._synthetic_calibration_data()
        cal = SetCorrectnessCalibrator.fit(
            signals,
            labels,
            weights_digest="w_digest_123",
            decoder_version=DECODER_VERSION,
            scheme_digest="s_digest_456",
            min_lang_samples=50,
            error_budget=0.05,
        )

        # Abundant 'en' has its own language model; sparse 'da' falls back to global.
        self.assertIn("en", cal.language_models)
        self.assertNotIn("da", cal.language_models)

        p_en_high, scope_en = cal.predict_proba_one(signals[0])
        p_da_sample, scope_da = cal.predict_proba_one(signals[-1])
        self.assertEqual(scope_en, "language:en")
        self.assertEqual(scope_da, "global_fallback")
        self.assertGreater(p_en_high, 0.8)
        self.assertGreaterEqual(p_da_sample, 0.0)
        self.assertLessEqual(p_da_sample, 1.0)

        # Threshold meets error budget on calibration split.
        self.assertIsNotNone(cal.global_threshold)
        eval_report = cal.evaluate_calibration(signals, labels)
        self.assertGreaterEqual(eval_report["overall"]["accepted_accuracy"], 0.95)
        self.assertIn("en", eval_report["by_language"])
        self.assertIn("census_a", eval_report["by_source"])
        self.assertIn("1", eval_report["by_predicted_count"])

        # JSON save/load round-trip and strict binding verification.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibrator.json"
            cal.save_json(path)
            reloaded = SetCorrectnessCalibrator.load_json(
                path,
                expected_weights_digest="w_digest_123",
                expected_decoder_version=DECODER_VERSION,
                expected_scheme_digest="s_digest_456",
            )
            np.testing.assert_allclose(reloaded.predict_proba(signals), cal.predict_proba(signals))

            with self.assertRaises(ValueError):
                SetCorrectnessCalibrator.load_json(path, expected_weights_digest="wrong_weights")
            with self.assertRaises(ValueError):
                SetCorrectnessCalibrator.load_json(path, expected_decoder_version="wrong_decoder")
            with self.assertRaises(ValueError):
                SetCorrectnessCalibrator.load_json(path, expected_scheme_digest="wrong_scheme")

        # Review routing: uncalibrated never pretends to be calibrated; flags bad cases explicitly.
        uncal_route = route_prediction_for_review(
            signals=signals[0],
            calibrator=None,
            unmapped_codes=["9,9,9,9,9,9,9,9,9"],
        )
        self.assertEqual(uncal_route.status, "incomplete_uri_mapping")
        self.assertIsNone(uncal_route.calibrated_prob)
        self.assertFalse(uncal_route.confidence_is_calibrated)
        self.assertIn("incomplete_uri_mapping", uncal_route.reasons)

        # Metadata helper attaches log-space scoring + calibration cleanly.
        lookup = PST2Lookup.from_mapping(_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        fmt = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
        table = CompiledPrefixTable.from_lookup(lookup, fmt, strict=True)
        dec = ConstrainedSetDecoder(table, slot_capacity=5)
        blk = table.code_to_block["1,1,1,0,0,0,0,0,0"]
        batch_res = dec.decode_stepwise(_make_step_logits_for_targets(table, [[blk]]), batch_size=1)
        meta_rec = build_prediction_metadata_record(
            score=batch_res.scores[0],
            lang="en",
            calibrator=cal,
        )
        self.assertTrue(meta_rec["confidence_is_calibrated"])
        self.assertIsNotNone(meta_rec["calibrated_prob"])
        self.assertIsNotNone(meta_rec["log_prob_sum"])
        self.assertEqual(meta_rec["calibration_scope"], "language:en")

    def test_n4_shadow_abstention_calibrator_and_wilson_ucb_gate(self):
        # Train cleanly separable abstention scores (high raw score -> no_signal).
        train_scores = [-4.0] * 100 + [4.0] * 100
        train_y = [0] * 100 + [1] * 100

        ab = AbstentionCalibrator.fit(
            train_scores,
            train_y,
            weights_digest="w_digest_123",
            policy_version="pst2_no_signal_v1",
            scheme_digest="s_digest_456",
            auto_reject_threshold=0.90,
            review_threshold=0.40,
            false_rejection_budget=0.02,
        )
        # Shadow mode is ON by default!
        self.assertTrue(ab.shadow_mode)

        # High-risk input routes to REVIEW while shadow_mode=True, logging counterfactual auto_reject.
        d_high = ab.decide(5.0, lang="en")
        self.assertEqual(d_high.shadow_band, "auto_reject")
        self.assertTrue(d_high.would_auto_reject)
        self.assertEqual(d_high.band, "review")

        # Low-risk input decodes normally.
        d_low = ab.decide(-5.0, lang="en")
        self.assertEqual(d_low.band, "decode")
        self.assertFalse(d_low.would_auto_reject)

        # Sparse evidence (< min_usable_samples) refuses activation and stays in shadow mode!
        sparse_check = ab.activate([-5.0] * 20 + [5.0] * 10, [0] * 20 + [1] * 10, min_usable_samples=100)
        self.assertFalse(sparse_check.eligible_for_activation)
        self.assertTrue(ab.shadow_mode)

        # Excessive false rejections refuse activation and stay in shadow mode!
        bad_check = ab.activate(
            [-5.0] * 290 + [5.0] * 10 + [5.0] * 50,
            [0] * 300 + [1] * 50,
            min_usable_samples=100,
        )
        self.assertFalse(bad_check.eligible_for_activation)
        self.assertTrue(ab.shadow_mode)

        # Large clean holdout (0/300 false rejections -> Wilson UCB ~ 0.0126 <= 0.02) passes activation!
        good_check = ab.activate(
            [-5.0] * 300 + [5.0] * 50,
            [0] * 300 + [1] * 50,
            min_usable_samples=100,
        )
        self.assertTrue(good_check.eligible_for_activation)
        self.assertFalse(ab.shadow_mode)
        self.assertEqual(ab.decide(5.0, lang="en").band, "auto_reject")

        # Version/policy/digest round-trip & mismatch checks.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "abstention.json"
            ab.save_json(p)
            reloaded = AbstentionCalibrator.load_json(
                p,
                expected_weights_digest="w_digest_123",
                expected_policy_version="pst2_no_signal_v1",
                expected_scheme_digest="s_digest_456",
            )
            self.assertEqual(reloaded.shadow_mode, ab.shadow_mode)
            with self.assertRaises(ValueError):
                AbstentionCalibrator.load_json(p, expected_policy_version="other_policy")


class TestBenchmarkHarnessF5(unittest.TestCase):
    def test_decoder_smoke_benchmark_and_parity_check(self):
        report = run_decoder_smoke_benchmark(batch_size=8, n_repeats=2, max_num_codes=5)
        self.assertGreaterEqual(report.cold_load_seconds, 0.0)
        self.assertGreater(report.warm_throughput_unique_per_sec, 0.0)
        self.assertGreater(report.warm_throughput_source_rows_per_sec, report.warm_throughput_unique_per_sec)
        self.assertGreaterEqual(report.batch_latency_p95_ms, report.batch_latency_p50_ms)
        self.assertGreater(report.peak_host_memory_bytes, 0)
        self.assertGreater(report.truncations, 0)
        self.assertGreater(report.cache_hits, 0)
        self.assertEqual(report.uri_failures, 0)
        self.assertGreater(report.review_volume, 0)
        self.assertEqual(report.device, "cpu")
        self.assertEqual(report.batch_size, 8)
        self.assertEqual(report.input_mix.total_source_rows, 40)
        self.assertIsNotNone(report.parity)
        self.assertTrue(report.parity.passed)

        with tempfile.TemporaryDirectory() as tmp:
            out_json = report.save_json(Path(tmp) / "bench.json")
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["batch_size"], 8)
            self.assertTrue(parsed["parity"]["passed"])

    def test_benchmark_detects_uri_failures_and_parity_mismatch(self):
        lookup = PST2Lookup.from_mapping(_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        workload = [
            BenchmarkRow("farmer", "en", "single", 1),
            BenchmarkRow("mystery", "en", "single", 1),
        ]

        def _base_pred(_art, texts, _langs, _cap):
            return [{"codes": ["1,1,1,0,0,0,0,0,0"]} for _ in texts]

        def _cand_pred(_art, texts, _langs, _cap):
            out = []
            for t in texts:
                if t == "mystery":
                    out.append({"codes": ["9,9,9,9,9,9,9,9,9"]})
                else:
                    out.append({"codes": ["1,1,1,0,0,0,0,0,0"]})
            return out

        report = run_inference_benchmark(
            loader_fn=lambda: None,
            batch_predict_fn=_cand_pred,
            baseline_batch_predict_fn=_base_pred,
            workload=workload,
            batch_size=2,
            pst2_lookup=lookup,
            warmup_batches=0,
        )
        self.assertEqual(report.uri_failures, 1)
        self.assertEqual(report.incomplete_uri_mappings, 1)
        self.assertIsNotNone(report.parity)
        self.assertFalse(report.parity.passed)
        self.assertGreater(report.parity.mismatch_count, 0)


class TestHardMaxFiveCodesAndProvenanceReq3(unittest.TestCase):
    """Hard max 5 predicted occupation codes (Req 3) and inference/finetune provenance hygiene."""

    def test_input_profile_and_manifest_enforce_hard_max_five_codes(self):
        from histocc.artifact_manifest import ArtifactManifestError, default_decoding_policy
        from histocc.input_profiles import HARD_MAX_PREDICTED_CODES, InputProfile

        self.assertEqual(HARD_MAX_PREDICTED_CODES, 5)
        v2 = get_input_profile(PST2_V2_PROFILE)
        self.assertEqual(v2.default_slot_capacity, 5)
        self.assertEqual(v2.canonical_code_width, 9)

        with self.assertRaises(ValueError):
            InputProfile(name="bad_6", version="1", system="pst", default_slot_capacity=6)
        with self.assertRaises(ValueError):
            InputProfile(name="bad_0", version="1", system="pst", default_slot_capacity=0)

        lookup = PST2Lookup.from_mapping(_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        with self.assertRaises(ArtifactManifestError):
            build_artifact_manifest(
                model_type="mix",
                input_profile=PST2_V2_PROFILE,
                slot_capacity=6,
                component_width=9,
                lookup=lookup,
            )
        with self.assertRaises(ArtifactManifestError):
            build_artifact_manifest(
                model_type="mix",
                input_profile=PST2_V2_PROFILE,
                slot_capacity=4,
                component_width=9,
                lookup=lookup,
            )
        with self.assertRaises(ArtifactManifestError):
            default_decoding_policy(input_profile=PST2_V2_PROFILE, slot_capacity=6)
        with self.assertRaises(ArtifactManifestError):
            build_artifact_manifest(
                model_type="mix",
                input_profile=PST2_V2_PROFILE,
                slot_capacity=5,
                component_width=9,
                decoding_policy={"mode": "trie", "max_num_codes_default": 6},
                lookup=lookup,
            )

    def test_formatter_loss_and_decoder_enforce_hard_max_five_codes(self):
        from histocc.formatter.general_purpose import (
            clean_code_seq_blocky,
            format_code_seq_blocky,
        )
        from histocc.loss.order_invariant import build_canonical_pst2_targets_and_masks

        fmt = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
        self.assertEqual(fmt.max_num_codes, 5)
        self.assertEqual(fmt.block_size, 9)

        with self.assertRaises(ValueError):
            construct_pst2_v2_formatter(slot_capacity=6, block_size=9)
        with self.assertRaises(ValueError):
            construct_pst2_v2_formatter(slot_capacity=4, block_size=9)
        with self.assertRaises(ValueError):
            construct_general_purpose_formatter(
                block_size=9,
                target_cols=[f"pst2_{i}" for i in range(1, 7)],
                use_within_block_sep=True,
            )
        with self.assertRaises(ValueError):
            format_code_seq_blocky(
                ["1,1,1,0,0,0,0,0,0"],
                max_num_codes=6,
                block_size=9,
                mapping=fmt.map_char_idx,
                within_block_sep=",",
                fixed_width_zero_pad=True,
            )
        with self.assertRaises(ValueError):
            clean_code_seq_blocky(
                [BOS_IDX] + [PAD_IDX] * 54 + [EOS_IDX],
                num_blocks=6,
                block_size=9,
                rev_mapping=fmt.map_idx_char,
                within_block_sep=",",
            )

        # Loss target builder enforces slot_capacity <= 5 with 9-component width intact.
        lookup = PST2Lookup.from_mapping(_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        ok_batch = build_canonical_pst2_targets_and_masks(
            code_sets=[["1,1,1,0,0,0,0,0"]],
            lookup=lookup,
            slot_capacity=5,
            block_size=9,
        )
        self.assertEqual(ok_batch.target_seq.shape, (1, 5 * 9 + 2))
        with self.assertRaises(ValueError):
            build_canonical_pst2_targets_and_masks(
                code_sets=[["1,1,1,0,0,0,0,0"]],
                lookup=lookup,
                slot_capacity=6,
                block_size=9,
            )

        # Decoder rejects slot_capacity=6, max_num_codes=6, and 6 decoded blocks.
        table = CompiledPrefixTable.from_lookup(lookup, fmt, strict=True)
        with self.assertRaises(ValueError):
            validate_max_num_codes(None, 6)
        with self.assertRaises(ValueError):
            ConstrainedSetDecoder(table, slot_capacity=6)
        six_blocks = list(table.code_to_block.values())[:6]
        self.assertEqual(len(six_blocks), 6)
        with self.assertRaises(ValueError):
            table.validate_decoded_blocks(six_blocks)
        with self.assertRaises(ValueError):
            table.validate_decoded_blocks(six_blocks[:5], max_num_codes=6)

    def test_occcanine_predict_format_and_finetune_enforce_five_code_cap_and_provenance(self):
        import inspect
        from histocc.utils.io import prepare_finetuning_data

        stub = object.__new__(OccCANINE)
        stub.system = "pst"
        stub.model_type = "mix"
        stub.slot_capacity = 5
        stub.input_profile = get_input_profile(PST2_V2_PROFILE)
        stub.valid_pst2_decode_mode = "trie"
        stub.key = {i: f"{i},0,0,0,0,0,0,0,0" for i in range(6)}
        stub.key_desc = {i: f"occ_{i}" for i in range(6)}

        # predict() rejects k_pred=6, max_num_codes=6, and slot_capacity=6.
        with self.assertRaises(ValueError):
            stub.predict(["blacksmith"], k_pred=6)
        with self.assertRaises(ValueError):
            stub.predict(["blacksmith"], max_num_codes=6)
        stub.slot_capacity = 6
        with self.assertRaises(ValueError):
            stub.predict(["blacksmith"])
        stub.slot_capacity = 5

        # _format(out_type="probs") rejects k_pred=6 (flat/full/probs cannot emit a 6th code!).
        probs_out = [np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], dtype=np.float64)]
        with self.assertRaises(ValueError):
            stub._format(probs_out, "probs", "pred", ["blacksmith"], "en", 0.3, k_pred=6)
        with self.assertRaises(ValueError):
            stub._format(probs_out, "probs", "bin", ["blacksmith"], "en", 0.3, k_pred=6)

        # _format(out_type="greedy") rejects malformed 6-code greedy output.
        stub.formatter = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
        fake_greedy_out = SimpleNamespace(pred_s2s=["a&b&c&d&e&f"])
        with self.assertRaises(ValueError):
            stub._format(fake_greedy_out, "greedy", "pred", ["blacksmith"], "en", 0.3, k_pred=5)

        # OccCANINE.finetune defaults drop_bad_labels=False, rejects 6 target_cols and OCCPAST paths.
        sig = inspect.signature(OccCANINE.finetune)
        self.assertIs(sig.parameters["drop_bad_labels"].default, False)

        with self.assertRaises(ValueError):
            stub.finetune(
                dataset=Path("Data/Training_data_other/pst2.csv"),
                save_path="/tmp/unused_finetune_out",
                input_col="occ1",
                language="en",
                language_col="lang",
                target_cols=[f"pst2_{i}" for i in range(1, 6)],
            )
        with self.assertRaises(ValueError):
            stub.finetune(
                dataset="/tmp/nonexistent_outside_repo.csv",
                save_path="/tmp/unused_finetune_out",
                input_col="occ1",
                language="en",
                language_col="lang",
                target_cols=[f"pst2_{i}" for i in range(1, 7)],
            )

        # prepare_finetuning_data rejects OCCPAST occupational datasets and unlabelled scheme_csv_path.
        with self.assertRaises(ValueError):
            prepare_finetuning_data(
                dataset=Path("predictions/OLD_PST_data/adversarial_data/merged_results.csv"),
                input_col="occ1",
                formatter=stub.formatter,
                save_path="/tmp/unused_prep_out",
                share_val=0.1,
            )
        with self.assertRaises(ValueError):
            prepare_finetuning_data(
                dataset="/tmp/ok_path.csv",
                input_col="occ1",
                formatter=stub.formatter,
                save_path="/tmp/unused_prep_out",
                share_val=0.1,
                scheme_csv_path="/tmp/scheme.csv",
                scheme_code_col=None,
            )

        # OccCANINE.finetune rejects drop_bad_labels=True under pst2_v2.
        with self.assertRaises(ValueError):
            stub.finetune(
                dataset="/tmp/nonexistent_outside_repo.csv",
                save_path="/tmp/unused_finetune_out",
                input_col="occ1",
                language="en",
                language_col="lang",
                target_cols=[f"pst2_{i}" for i in range(1, 6)],
                drop_bad_labels=True,
            )

        # OccCANINE.predict rejects attaching a legacy_pst2_v1 lookup under pst2_v2,
        # and rejects attaching any pst2_lookup to HISCO.
        legacy_lookup = PST2Lookup.from_mapping(
            {"11111111-1111-4111-8111-111111111111": {"code": "1,1,1,0,0,0,0,0", "name": "farmer"}},
            profile=LEGACY_PST2_V1_PROFILE,
        )
        stub.verbose = False
        with self.assertRaises(ValueError):
            stub.predict(["blacksmith"], pst2_lookup=legacy_lookup)

        hisco_stub = object.__new__(OccCANINE)
        hisco_stub.system = "hisco"
        hisco_stub.model_type = "mix"
        hisco_stub.slot_capacity = 5
        hisco_stub.verbose = False
        hisco_stub.input_profile = get_input_profile("legacy_hisco")
        hisco_stub.valid_pst2_decode_mode = "trie"
        with self.assertRaises(ValueError):
            hisco_stub.predict(["blacksmith"], pst2_lookup=legacy_lookup)

        # OccCANINE.make_cache_key invalidates on calibrator, max_num_codes, lookup, and policy.
        v2_lookup = PST2Lookup.from_mapping(_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        stub.weights_id = "w_test"
        stub.pst2_lookup = v2_lookup
        stub.no_signal_policy = DEFAULT_FREE_TEXT_POLICY
        stub.calibrator = None
        stub.artifact_manifest = None
        ck_base = stub.make_cache_key("en", "smith/baker", max_num_codes=5)
        ck_cap2 = stub.make_cache_key("en", "smith/baker", max_num_codes=2)
        ck_pol = stub.make_cache_key("en", "smith/baker", max_num_codes=5, source_policy=make_numeric_id_policy())
        fake_cal = SimpleNamespace(binding=SimpleNamespace(calibrator_version="cal_v99"))
        ck_cal = stub.make_cache_key("en", "smith/baker", max_num_codes=5, calibrator=fake_cal)
        self.assertEqual(len({ck_base, ck_cap2, ck_pol, ck_cal}), 4)

        # Manifest & CacheManifest reject legacy v1 lookup digest under pst2_v2.
        from histocc.artifact_manifest import (
            ArtifactManifestError,
            CacheManifestMismatchError,
            build_cache_manifest,
        )
        from histocc.pst2_lookup import LEGACY_PST2_V1_LOOKUP_SHA256

        with self.assertRaises(ArtifactManifestError):
            build_artifact_manifest(
                model_type="mix",
                input_profile=PST2_V2_PROFILE,
                slot_capacity=5,
                component_width=9,
                label_map=v2_lookup.to_machine_code_to_index(),
                scheme_digest=LEGACY_PST2_V1_LOOKUP_SHA256,
            )
        with self.assertRaises(CacheManifestMismatchError):
            build_cache_manifest(
                input_file_hashes={"ds": "a" * 64},
                scheme_digest=LEGACY_PST2_V1_LOOKUP_SHA256,
                input_profile=PST2_V2_PROFILE,
            )

        # Calibration rejects bool/overflow predicted_count & train split in AbstentionCalibrator.
        from histocc.provenance import ProvenanceError

        with self.assertRaises(ValueError):
            RawPredictionSignals(log_prob_sum=-1.0, mean_log_prob=-0.1, predicted_count=6)
        with self.assertRaises(ValueError):
            RawPredictionSignals(log_prob_sum=-1.0, mean_log_prob=-0.1, predicted_count=True)  # type: ignore[arg-type]
        with self.assertRaises(ProvenanceError):
            AbstentionCalibrator.fit(
                [-1.0, 1.0],
                [0, 1],
                weights_digest="w",
                policy_version="p",
                scheme_digest="s",
                split_name="train",
            )

        # Benchmark harness rejects predictor returning >5 codes.
        with self.assertRaises(ValueError):
            run_inference_benchmark(
                loader_fn=lambda: None,
                batch_predict_fn=lambda _a, texts, _l, _c: [
                    {"codes": [f"{i},1,0,0,0,0,0,0,0" for i in range(1, 7)]} for _ in texts
                ],
                workload=[BenchmarkRow("farmer", "en", "single", 1)],
                batch_size=1,
                warmup_batches=0,
            )

        # histocc.formatter lazily exports construct_pst2_v2_formatter.
        from histocc.formatter import construct_pst2_v2_formatter as lazy_pst2_v2_fmt
        self.assertIs(lazy_pst2_v2_fmt, construct_pst2_v2_formatter)

    def test_torch_loss_and_model_assets_enforce_hard_max_five_codes(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in this Python interpreter")

        from histocc.loss.order_invariant import (
            BlockOrderInvariantLoss,
            CanonicalPST2SequenceLoss,
            OrderInvariantSeq2SeqCrossEntropy,
        )
        from histocc.model_assets import Seq2SeqMixerOccCANINE

        # Loss classes accept nb_blocks=5 (block_size=9) and reject nb_blocks=6.
        loss_ok = CanonicalPST2SequenceLoss(pad_idx=PAD_IDX, nb_blocks=5, block_size=9)
        self.assertEqual(loss_ok.nb_blocks, 5)
        self.assertEqual(loss_ok.block_size, 9)
        with self.assertRaises(ValueError):
            CanonicalPST2SequenceLoss(pad_idx=PAD_IDX, nb_blocks=6, block_size=9)
        with self.assertRaises(ValueError):
            OrderInvariantSeq2SeqCrossEntropy(pad_idx=PAD_IDX, nb_blocks=6, block_size=9)
        with self.assertRaises(ValueError):
            BlockOrderInvariantLoss(pad_idx=PAD_IDX, nb_blocks=6, block_size=9)

        # Seq2SeqMixerOccCANINE rejects slot_capacity=6 and count_num_classes=7 (> 5 + 1)
        # while keeping encoder completely unchanged.
        class _DummyEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16)

        with self.assertRaises(ValueError):
            Seq2SeqMixerOccCANINE(
                model_domain=SimpleNamespace(name="pst2"),
                num_classes=[10],
                num_classes_flat=4,
                slot_capacity=6,
                encoder=_DummyEncoder(),
            )
        with self.assertRaises(ValueError):
            Seq2SeqMixerOccCANINE(
                model_domain=SimpleNamespace(name="pst2"),
                num_classes=[10],
                num_classes_flat=4,
                enable_count_head=True,
                count_num_classes=7,
                encoder=_DummyEncoder(),
            )
        ok_model = Seq2SeqMixerOccCANINE(
            model_domain=SimpleNamespace(name="pst2"),
            num_classes=[10],
            num_classes_flat=4,
            slot_capacity=5,
            enable_count_head=True,
            count_num_classes=6,
            encoder=_DummyEncoder(),
        )
        self.assertEqual(ok_model.slot_capacity, 5)
        self.assertEqual(ok_model.count_num_classes, 6)


if __name__ == "__main__":
    unittest.main()
