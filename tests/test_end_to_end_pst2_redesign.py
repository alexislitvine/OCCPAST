"""Cross-package end-to-end integration tests for the OCCPAST PST2 redesign (Packages A, N, B, C, D, E, F).

Verifies the Plan's primary cross-package deliverable in pure Python (zero ``torch`` or ``pandas``
dependencies required):
    raw core row -> pinned lookup & scheme -> canonical 9-component target ->
    TypedOccupationStore -> ControlledAugmenter -> JointStratifiedBatchSampler ->
    canonical sequence loss masks -> no_signal screening -> ConstrainedSetDecoder ->
    SetCorrectnessCalibrator & review routing -> strict distributed evaluation ->
    record (1:1) & dictionary URI export + cross-repo TypeScript parity fixture.

Run in standard sandbox:
    /usr/bin/python3 -m unittest tests/test_end_to_end_pst2_redesign.py -v
"""

from __future__ import annotations

import csv
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import format_preds
from format_preds import (
    MAPPING_STATUS_COMPLETE,
    MAPPING_STATUS_INCOMPLETE,
    MAPPING_STATUS_RULE_ROUTED,
    OUTPUT_MODE_DICTIONARY,
    OUTPUT_MODE_RECORD,
    RunMetadata,
    format_predictions,
    format_predictions_from_metadata,
    serialize_formatted_entries,
    write_run_metadata,
)
from histocc.artifact_manifest import (
    ArtifactManifest,
    build_artifact_manifest,
    extract_inference_weights,
    load_artifact_manifest,
)
from histocc.attacker import AttackerClass, StackedAugmentationError
from histocc.augmentation import (
    HISTORICAL_REPLAY_SEED,
    LANG_CONNECTORS_V1,
    AugmentationPolicy,
    AugmentationRecord,
    ControlledAugmenter,
    DoubleCombinationError,
    format_combined_title,
    is_composition_supported_language,
)
from histocc.calibration import (
    RawPredictionSignals,
    SetCorrectnessCalibrator,
    route_prediction_for_review,
)
from histocc.dataloader import (
    BatchTokenizingCollator,
    PreparedOccupationDataset,
    TypedOccupationStore,
)
from histocc.eval_metrics import (
    DISPOSITION_ELIGIBLE,
    DISPOSITION_OVERFLOW,
    DISPOSITION_ROUTED_NO_SIGNAL,
    DistributedMetricAccumulator,
    EvalRecord,
)
from histocc.evaluation_runner import (
    evaluate_predictions,
    run_free_decoding_evaluation,
)
from histocc.formatter.constants import BOS_IDX, EOS_IDX, PAD_IDX
from histocc.formatter.general_purpose import (
    BlockyFormatter,
    construct_pst2_v2_formatter,
)
from histocc.input_profiles import (
    LEGACY_PST2_V1_PROFILE,
    PST2_V2_PROFILE,
    build_model_input,
    make_grouping_key,
)
from histocc.no_signal import (
    DEFAULT_FREE_TEXT_POLICY,
    STATUS_NO_SIGNAL,
    STATUS_USABLE,
    make_free_text_policy,
    screen_batch,
    screen_input,
)
from histocc.prediction_assets import (
    BoundedInferenceCache,
    build_inference_cache_key,
    validate_decode_mode,
)
from histocc.pst2_lookup import (
    LEGACY_PST2_V1_LOOKUP_SHA256,
    PST2_NO_SIGNAL_SINGLETON_CURIE,
    PST2_NO_SIGNAL_SINGLETON_UUID,
    PST2_V2_LOOKUP_SHA256,
    LookupDigestMismatchError,
    PST2Lookup,
    canonicalize_pst2_code,
    compute_file_sha256,
    load_legacy_pst2_lookup,
)
from histocc.samplers import (
    JointSamplerConfig,
    JointStratifiedBatchSampler,
)
from histocc.target_prep import (
    DISPOSITION_EMPTY,
    DISPOSITION_OVERFLOW as TARGET_DISPOSITION_OVERFLOW,
    DISPOSITION_VALID,
    prepare_targets,
)
from histocc.utils.decoder import (
    DECODER_VERSION,
    CompiledPrefixTable,
    ConstrainedSetDecoder,
)


LEGACY_LOOKUP_PATH = REPO_ROOT / "predictions" / "occpast" / "updatedPST2CodeDict.json"
PARITY_FIXTURE_PATH = (
    REPO_ROOT.parent
    / "pst2-training-pipeline"
    / "tests"
    / "fixtures"
    / "synthetic_combinations_parity.json"
)


def _load_build_canonical_targets_fn():
    """Import ``build_canonical_pst2_targets_and_masks`` cleanly with or without torch."""
    try:
        from histocc.loss.order_invariant import build_canonical_pst2_targets_and_masks

        return build_canonical_pst2_targets_and_masks
    except ModuleNotFoundError:
        if "histocc.loss" not in sys.modules:
            pkg = types.ModuleType("histocc.loss")
            pkg.__path__ = [str(REPO_ROOT / "histocc" / "loss")]
            sys.modules["histocc.loss"] = pkg
        mod_name = "histocc.loss.order_invariant"
        if mod_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                mod_name,
                str(REPO_ROOT / "histocc" / "loss" / "order_invariant.py"),
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
        return sys.modules[mod_name].build_canonical_pst2_targets_and_masks


build_canonical_pst2_targets_and_masks = _load_build_canonical_targets_fn()


def _e2e_v2_lookup_dict() -> dict[str, dict[str, str]]:
    """Rich PST2 v2 lookup fixture covering 8-comp, 9-comp, shared prefix, overflow, singleton & TBD."""
    return {
        "11111111-1111-4111-8111-111111111111": {
            "code": "1,1,1,0,0,0,0,0",
            "name": "farmer",
        },
        "22222222-2222-4222-8222-222222222222": {
            "code": "2,35,4,1,2,0,0,0",
            "name": "blacksmith",
        },
        # Shares exact 5-component prefix with blacksmith (2,35,4,1,2,...)
        "22222222-2222-4222-8222-222222222223": {
            "code": "2,35,4,1,2,1,0,0",
            "name": "whitesmith (shared prefix)",
        },
        # JOHN_1K_CENSUS_SAMPLE_964 ("WINE & SPIRIT AGENT") depth-9 assignment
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
            "name": "furnace man",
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
        PST2_NO_SIGNAL_SINGLETON_UUID: {
            "code": "5,6,0,0,0,0,0,0",
            "name": "no stated occupation or condition",
        },
        "99999999-9999-4999-8999-999999999999": {
            "code": "TBD",
            "name": "unassigned node",
        },
    }


def _write_scheme_csv(path: Path, lookup: PST2Lookup) -> Path:
    rows = lookup.to_scheme_rows()
    fieldnames = ["uuid", "curie", "name", "exact_code", "machine_code", "label", "index"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


class _CharTokenizer:
    """Minimal deterministic pure-Python tokenizer matching CANINE's codepoint-level interface."""

    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False) -> list[int]:
        ids = [ord(ch) for ch in text]
        if add_special_tokens:
            ids = [1] + ids + [2]
        return ids

    def __call__(
        self,
        texts: list[str],
        *,
        padding: str | bool = "max_length",
        truncation: bool = True,
        max_length: int = 128,
        add_special_tokens: bool = True,
        return_tensors: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, np.ndarray]:
        batch_ids: list[list[int]] = []
        batch_mask: list[list[int]] = []
        for text in texts:
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            if truncation:
                ids = ids[:max_length]
            mask = [1] * len(ids)
            if padding == "max_length" or padding is True:
                pad_n = max(0, max_length - len(ids))
                ids = ids + [0] * pad_n
                mask = mask + [0] * pad_n
            batch_ids.append(ids)
            batch_mask.append(mask)
        return {
            "input_ids": np.asarray(batch_ids, dtype=np.int64),
            "attention_mask": np.asarray(batch_mask, dtype=np.int64),
        }


def _make_scripted_step_logits_fn(
    target_code_lists: list[list[str]],
    formatter: BlockyFormatter,
    vocab_size: int,
    *,
    high_logit: float = 12.0,
    runner_up_logit: float = 2.0,
    attempt_duplicate_on_slot2: dict[int, str] | None = None,
):
    """Build a deterministic stepwise logits callback for ``ConstrainedSetDecoder.decode_stepwise``."""
    attempt_duplicate_on_slot2 = attempt_duplicate_on_slot2 or {}
    block_size = formatter.block_size
    encoded_rows: list[list[list[int]]] = []
    for codes in target_code_lists:
        blocks = []
        for code in codes:
            seq = formatter.transform_label(code)
            assert seq is not None
            blocks.append([int(x) for x in seq[1 : 1 + block_size]])
        encoded_rows.append(blocks)

    dup_blocks: dict[int, list[int]] = {}
    for row_idx, dup_code in attempt_duplicate_on_slot2.items():
        seq = formatter.transform_label(dup_code)
        assert seq is not None
        dup_blocks[row_idx] = [int(x) for x in seq[1 : 1 + block_size]]

    def _step_logits_fn(generated: np.ndarray, active_rows: list[int]) -> np.ndarray:
        step = generated.shape[1] - 1  # number of code-region tokens already emitted
        block_idx = step // block_size
        pos_in_block = step % block_size
        logits = np.full((len(active_rows), vocab_size), -4.0, dtype=np.float32)

        for local_i, row_idx in enumerate(active_rows):
            blocks = encoded_rows[row_idx]
            if block_idx < len(blocks):
                tok = blocks[block_idx][pos_in_block]
                logits[local_i, tok] = high_logit
                # Give runner-up logit to a neighbor token for realistic non-trivial margins.
                logits[local_i, (tok + 1) % vocab_size] = runner_up_logit
                # Optionally force an attempted duplicate on block 1 to test duplicate prevention!
                if block_idx == 1 and row_idx in dup_blocks:
                    dup_tok = dup_blocks[row_idx][pos_in_block]
                    logits[local_i, dup_tok] = high_logit + 5.0
            else:
                logits[local_i, PAD_IDX] = high_logit
                logits[local_i, formatter.map_char_idx["1"]] = runner_up_logit
        return logits

    return _step_logits_fn


class TestEndToEndPST2Redesign(unittest.TestCase):
    def setUp(self) -> None:
        self.lookup_dict = _e2e_v2_lookup_dict()
        self.lookup = PST2Lookup.from_mapping(self.lookup_dict, profile=PST2_V2_PROFILE)
        self.formatter = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
        self.vocab_size = max(self.formatter.map_idx_char) + 1
        self.manifest = build_artifact_manifest(
            model_type="mix",
            input_profile=PST2_V2_PROFILE,
            formatter=self.formatter,
            lookup=self.lookup,
            calibration_version="platt_v1",
            architecture_profile={
                "cross_attn_padding_mask": True,
                "has_abstention_head": True,
                "has_count_head": True,
            },
        )

    def test_end_to_end_primary_deliverable_pipeline(self):
        """Full A -> N -> D -> E -> B -> F -> C -> Export round-trip on all Plan anchor examples."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_json_path = tmp_path / "PST2_Code_Lookup.json"
            lookup_json_path.write_text(json.dumps(self.lookup_dict), encoding="utf-8")
            lookup_sha = compute_file_sha256(lookup_json_path)
            lookup = PST2Lookup.from_json_file(
                lookup_json_path,
                profile=PST2_V2_PROFILE,
                expected_sha256=lookup_sha,
            )
            scheme_csv_path = _write_scheme_csv(tmp_path / "pst2_scheme.csv", lookup)

            # Build raw core/translation rows covering every Plan anchor fixture:
            # 1) JOHN_1K_CENSUS_SAMPLE_964 ("WINE & SPIRIT AGENT", 9-component code)
            # 2) smith/baker (multi-label, punctuation preserved, 2 distinct UUIDs)
            # 3) *** (punctuation-only -> no_signal empty by default, learned_score=None)
            # 4) 122 (unusable Danish translation for pst2_v1_11186 "furnace man")
            # 5) furnace man (valid English parent preserved)
            # 6) xqz smith 17 (hard positive with embedded noise preserved)
            # 7) pst2_v1_20093 (9-assignment overflow -> overflow disposition, masked loss)
            nine_uuids = [
                "11111111-1111-4111-8111-111111111111",
                "22222222-2222-4222-8222-222222222222",
                "22222222-2222-4222-8222-222222222223",
                "33333333-3333-4333-8333-333333333333",
                "44444444-4444-4444-8444-444444444444",
                "55555555-5555-4555-8555-555555555555",
                "66666666-6666-4666-8666-666666666666",
                "77777777-7777-4777-8777-777777777777",
                "88888888-8888-4888-8888-888888888888",
            ]
            raw_rows = [
                {
                    "RowID": "JOHN_1K_CENSUS_SAMPLE_964",
                    "lang": "en",
                    "occ1": "WINE & SPIRIT AGENT",
                    "Year": "NA",
                    "synthetic_combination": "0",
                    "source": "census_1k",
                    "origin": "core",
                    "pst2_1": "3,5,13,1,4,1,2,7,1",
                    "pst2_2": "",
                    "pst2_3": "",
                    "pst2_4": "",
                    "pst2_5": "",
                    "curies": "pst2:33333333-3333-4333-8333-333333333333",
                },
                {
                    "RowID": "00042",
                    "lang": "en",
                    "occ1": "smith/baker",
                    "Year": "NA",
                    "synthetic_combination": "0",
                    "source": "census_1k",
                    "origin": "core",
                    "pst2_1": "4,2,1,0,0,0,0,0",
                    "pst2_2": "2,35,4,1,2,0,0,0",
                    "pst2_3": "",
                    "pst2_4": "",
                    "pst2_5": "",
                    "curies": (
                        "pst2:44444444-4444-4444-8444-444444444444;"
                        "pst2:22222222-2222-4222-8222-222222222222"
                    ),
                },
                {
                    "RowID": "00043",
                    "lang": "en",
                    "occ1": "***",
                    "Year": "NA",
                    "synthetic_combination": "0",
                    "source": "medieval_titles",
                    "origin": "core",
                    "pst2_1": "",
                    "pst2_2": "",
                    "pst2_3": "",
                    "pst2_4": "",
                    "pst2_5": "",
                    "curies": "",
                },
                {
                    "RowID": "pst2_v1_11186_da",
                    "lang": "da",
                    "occ1": "122",
                    "Year": "NA",
                    "synthetic_combination": "0",
                    "source": "pst2_v1",
                    "origin": "translation",
                    "pst2_1": "",
                    "pst2_2": "",
                    "pst2_3": "",
                    "pst2_4": "",
                    "pst2_5": "",
                    "curies": "",
                },
                {
                    "RowID": "pst2_v1_11186",
                    "lang": "en",
                    "occ1": "furnace man",
                    "Year": "NA",
                    "synthetic_combination": "0",
                    "source": "pst2_v1",
                    "origin": "core",
                    "pst2_1": "4,3,1,0,0,0,0,0",
                    "pst2_2": "",
                    "pst2_3": "",
                    "pst2_4": "",
                    "pst2_5": "",
                    "curies": "pst2:55555555-5555-4555-8555-555555555555",
                },
                {
                    "RowID": "hard_pos_1",
                    "lang": "en",
                    "occ1": "xqz smith 17",
                    "Year": "NA",
                    "synthetic_combination": "0",
                    "source": "audit_panel",
                    "origin": "core",
                    "pst2_1": "2,35,4,1,2,0,0,0",
                    "pst2_2": "",
                    "pst2_3": "",
                    "pst2_4": "",
                    "pst2_5": "",
                    "curies": "pst2:22222222-2222-4222-8222-222222222222",
                },
                {
                    "RowID": "pst2_v1_20093",
                    "lang": "en",
                    "occ1": "merchant, farmer, smith, baker, tailor, carpenter, mason, weaver, agent",
                    "Year": "NA",
                    "synthetic_combination": "0",
                    "source": "pst2_v1",
                    "origin": "core",
                    "pst2_1": "",
                    "pst2_2": "",
                    "pst2_3": "",
                    "pst2_4": "",
                    "pst2_5": "",
                    "curies": ";".join(f"pst2:{u}" for u in nine_uuids),
                },
            ]

            raw_csv_path = tmp_path / "core_rows.csv"
            with raw_csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(raw_rows[0].keys()))
                writer.writeheader()
                writer.writerows(raw_rows)

            # --- Stage A2: Canonical target preparation ---
            prepared = prepare_targets(
                raw_csv_path,
                profile=PST2_V2_PROFILE,
                lookup=lookup,
                expected_lookup_sha256=lookup_sha,
                scheme_csv_path=scheme_csv_path,
                formatter=self.formatter,
                strict_csv_contract=True,
            )
            self.assertEqual(prepared.summary.total_rows, 7)
            self.assertEqual(prepared.summary.valid_rows, 4)
            self.assertEqual(prepared.summary.empty_rows, 2)
            self.assertEqual(prepared.summary.overflow_rows, 1)
            self.assertEqual(prepared.summary.quarantined_rows, 0)

            rec_by_id = {r.row_id: r for r in prepared.records}
            # 9-component wine agent preserved verbatim & literal Year='NA' kept.
            self.assertEqual(
                rec_by_id["JOHN_1K_CENSUS_SAMPLE_964"].distinct_machine_codes,
                ("3,5,13,1,4,1,2,7,1",),
            )
            self.assertEqual(rec_by_id["JOHN_1K_CENSUS_SAMPLE_964"].provenance["Year"], "NA")
            # smith/baker preserves punctuation & canonical UUID sort order (2222... before 4444...).
            self.assertEqual(rec_by_id["00042"].normalized_text, "smith/baker")
            self.assertEqual(
                rec_by_id["00042"].distinct_machine_codes,
                ("2,35,4,1,2,0,0,0,0", "4,2,1,0,0,0,0,0,0"),
            )
            # Overflow pst2_v1_20093 keeps all 9 UUIDs without truncation & masks occupational loss.
            self.assertEqual(rec_by_id["pst2_v1_20093"].disposition, TARGET_DISPOSITION_OVERFLOW)
            self.assertEqual(rec_by_id["pst2_v1_20093"].distinct_count, 9)
            self.assertFalse(rec_by_id["pst2_v1_20093"].occupational_loss_mask)
            self.assertEqual(len(prepared.overflow_ledger), 1)
            self.assertEqual(prepared.overflow_ledger[0].row_id, "pst2_v1_20093")

            # --- Stage E/D: TypedOccupationStore -> PreparedOccupationDataset -> Collator -> Loss Masks ---
            store = TypedOccupationStore.from_prepared_result(
                prepared,
                formatter=self.formatter,
                keep_debug_metadata=True,
            )
            self.assertEqual(len(store), 7)
            self.assertEqual(store.row_ids[1], "00042")  # leading zeros preserved

            val_aug = ControlledAugmenter(AugmentationPolicy(enabled=True, split="val", run_seed=7))
            ds = PreparedOccupationDataset(
                store,
                self.formatter,
                training=False,
                controlled_augmenter=val_aug,
            )
            collator = BatchTokenizingCollator(
                _CharTokenizer(),
                num_classes_flat=lookup.size,
                max_input_len=128,
                return_tensors="np",
            )
            batch = collator([ds[i] for i in range(len(ds))])
            self.assertEqual(batch["targets_linear"].shape, (7, lookup.size))
            self.assertEqual(int(batch["targets_linear"][1].sum()), 2)  # smith/baker has 2 positives
            self.assertEqual(int(batch["targets_linear"][6].sum()), 0)  # overflow masked out
            self.assertFalse(bool(batch["occupational_loss_mask"][2]))  # ***
            self.assertFalse(bool(batch["occupational_loss_mask"][3]))  # 122
            self.assertFalse(bool(batch["occupational_loss_mask"][6]))  # pst2_v1_20093

            loss_targets = build_canonical_pst2_targets_and_masks(
                target_seq=batch["targets_seq2seq"],
                distinct_counts=batch["gold_num_codes"],
                occupational_loss_mask=batch["occupational_loss_mask"],
                slot_capacity=5,
                block_size=9,
            )
            self.assertEqual(loss_targets.valid_row_count, 4)
            # Row 0 (1 code): 9 component tokens + 1 stop token at pos 9
            self.assertEqual(int(loss_targets.component_mask[0].sum()), 9)
            self.assertTrue(bool(loss_targets.stop_mask[0, 9]))
            self.assertEqual(int(loss_targets.stop_mask[0].sum()), 1)
            # Row 1 (2 codes): 18 component tokens + 1 stop token at pos 18
            self.assertEqual(int(loss_targets.component_mask[1].sum()), 18)
            self.assertTrue(bool(loss_targets.stop_mask[1, 18]))
            # Masked rows (***, 122, pst2_v1_20093): zero supervised positions!
            for masked_idx in (2, 3, 6):
                self.assertEqual(int(loss_targets.component_mask[masked_idx].sum()), 0)
                self.assertEqual(int(loss_targets.stop_mask[masked_idx].sum()), 0)
                self.assertTrue(np.all(loss_targets.supervised_targets[masked_idx] == -100))

            # --- Stage N1/N2: Pre-encoder screening ---
            decisions = screen_batch(
                [r["occ1"] for r in raw_rows],
                policy=DEFAULT_FREE_TEXT_POLICY,
                lookup=lookup,
            )
            self.assertEqual(decisions[0].input_status, STATUS_USABLE)  # WINE & SPIRIT AGENT
            self.assertEqual(decisions[1].input_status, STATUS_USABLE)  # smith/baker
            self.assertEqual(decisions[2].input_status, STATUS_NO_SIGNAL)  # ***
            self.assertEqual(decisions[2].reason, "punctuation_only")
            self.assertEqual(decisions[2].codes, ())
            self.assertIsNone(decisions[2].learned_score)
            self.assertEqual(decisions[3].input_status, STATUS_NO_SIGNAL)  # 122 (Danish translation)
            self.assertEqual(decisions[3].reason, "digits_only")
            self.assertIsNone(decisions[3].learned_score)
            self.assertEqual(decisions[4].input_status, STATUS_USABLE)  # furnace man retained
            self.assertEqual(decisions[5].input_status, STATUS_USABLE)  # xqz smith 17 protected

            # Verify explicit opt-in singleton UUID resolution dynamically resolves 5,6,0,0,0,0,0,0.
            opt_in_decision = screen_input(
                "***",
                policy=make_free_text_policy(emit_singleton_on_no_signal=True),
                lookup=lookup,
            )
            self.assertEqual(opt_in_decision.input_status, STATUS_NO_SIGNAL)
            self.assertEqual(opt_in_decision.codes, ("5,6,0,0,0,0,0,0",))
            self.assertEqual(opt_in_decision.machine_codes, ("5,6,0,0,0,0,0,0,0",))
            self.assertEqual(opt_in_decision.uris, (PST2_NO_SIGNAL_SINGLETON_CURIE,))
            self.assertIsNone(opt_in_decision.learned_score)

            # --- Stage B1/F: ConstrainedSetDecoder on usable rows ---
            prefix_table = CompiledPrefixTable.from_lookup(
                lookup, self.formatter, strict=True, vocab_size=self.vocab_size
            )
            decoder = ConstrainedSetDecoder(prefix_table, slot_capacity=5)
            usable_indices = [i for i, d in enumerate(decisions) if not d.skip_encoder]
            # Script exact gold predictions for the 4 non-overflow usable rows and 5 codes for overflow row.
            scripted_targets = [
                ["3,5,13,1,4,1,2,7,1"],                              # WINE & SPIRIT AGENT
                ["2,35,4,1,2,0,0,0,0", "4,2,1,0,0,0,0,0,0"],         # smith/baker
                ["4,3,1,0,0,0,0,0,0"],                               # furnace man
                ["2,35,4,1,2,0,0,0,0"],                              # xqz smith 17
                [lookup.require_uuid(u).machine_code for u in nine_uuids[:5]],  # pst2_v1_20093 (hits cap!)
            ]
            flat_logits = np.full((len(usable_indices), lookup.size), -5.0, dtype=np.float32)
            for local_i, codes in enumerate(scripted_targets):
                for c in codes:
                    flat_logits[local_i, lookup.by_machine_code[c].index] = 6.0

            decoded = decoder.decode_stepwise(
                _make_scripted_step_logits_fn(scripted_targets, self.formatter, self.vocab_size),
                batch_size=len(usable_indices),
                max_num_codes=5,
                flat_logits=flat_logits,
                flat_index_to_code={r.index: r.machine_code for r in lookup.records},
            )
            self.assertEqual(decoded.codes[0], ("3,5,13,1,4,1,2,7,1",))
            self.assertEqual(decoded.codes[1], ("2,35,4,1,2,0,0,0,0", "4,2,1,0,0,0,0,0,0"))
            self.assertEqual(decoded.codes[2], ("4,3,1,0,0,0,0,0,0",))
            self.assertEqual(decoded.codes[3], ("2,35,4,1,2,0,0,0,0",))
            self.assertTrue(decoded.scores[4].hit_slot_cap)
            self.assertFalse(decoded.scores[0].hit_slot_cap)

            # --- Stage F3: Calibration & Review Routing ---
            cal_signals: list[RawPredictionSignals] = []
            cal_labels: list[int] = []
            for idx_k in range(12):
                cal_signals.append(
                    RawPredictionSignals(
                        log_prob_sum=-0.05 - 0.01 * (idx_k % 3),
                        mean_log_prob=-0.005,
                        stop_log_prob=-0.02,
                        min_margin=6.0,
                        predicted_count=1 + (idx_k % 2),
                        discarded_prob_mass=0.01,
                        max_discarded_prob_mass=0.02,
                        step_count=10,
                        flat_head_agreement=1.0,
                        lang="en",
                    )
                )
                cal_labels.append(1)
                cal_signals.append(
                    RawPredictionSignals(
                        log_prob_sum=-4.5 - 0.2 * (idx_k % 3),
                        mean_log_prob=-0.45,
                        stop_log_prob=-1.2,
                        min_margin=0.2,
                        predicted_count=2,
                        discarded_prob_mass=0.45,
                        max_discarded_prob_mass=0.60,
                        step_count=18,
                        flat_head_agreement=0.0,
                        lang="en",
                    )
                )
                cal_labels.append(0)

            calibrator = SetCorrectnessCalibrator.fit(
                cal_signals,
                cal_labels,
                weights_digest="e2e_weights_sha256",
                decoder_version=DECODER_VERSION,
                scheme_digest=lookup_sha,
                error_budget=0.10,
            )
            wine_sig = RawPredictionSignals.from_decoded_score(
                decoded.scores[0],
                flat_agreement=decoded.flat_agreement[0],
                lang="en",
                source="census_1k",
            )
            wine_route = route_prediction_for_review(signals=wine_sig, calibrator=calibrator)
            self.assertFalse(wine_route.needs_review)
            self.assertIsNotNone(wine_route.calibrated_prob)
            self.assertGreater(wine_route.calibrated_prob, 0.7)

            overflow_sig = RawPredictionSignals.from_decoded_score(
                decoded.scores[4],
                flat_agreement=decoded.flat_agreement[4],
                lang="en",
                source="pst2_v1",
            )
            overflow_route = route_prediction_for_review(
                signals=overflow_sig, calibrator=calibrator, route_on_cap_hit=True
            )
            self.assertTrue(overflow_route.needs_review)
            self.assertIn("hit_slot_cap", overflow_route.reasons)

            # --- Stage C: Strict Evaluation ---
            usable_pos = {orig_i: loc_i for loc_i, orig_i in enumerate(usable_indices)}
            eval_records: list[EvalRecord] = []
            pst_csv_rows: list[dict[str, Any]] = []

            for i, raw_row in enumerate(raw_rows):
                dec = decisions[i]
                prep_rec = prepared.records[i]
                if dec.skip_encoder:
                    pred_codes: tuple[str, ...] = dec.machine_codes
                    row_status = DISPOSITION_ROUTED_NO_SIGNAL
                    conf_val = ""
                    routed_review = False
                else:
                    loc = usable_pos[i]
                    pred_codes = decoded.codes[loc]
                    row_status = (
                        DISPOSITION_OVERFLOW
                        if prep_rec.is_overflow
                        else DISPOSITION_ELIGIBLE
                    )
                    sig = RawPredictionSignals.from_decoded_score(
                        decoded.scores[loc],
                        flat_agreement=decoded.flat_agreement[loc],
                        lang=raw_row["lang"],
                        source=raw_row["source"],
                    )
                    route_dec = route_prediction_for_review(signals=sig, calibrator=calibrator)
                    conf_val = f"{route_dec.calibrated_prob:.4f}"
                    routed_review = route_dec.needs_review

                eval_records.append(
                    EvalRecord(
                        record_id=raw_row["RowID"],
                        raw_text=raw_row["occ1"],
                        pred_codes=pred_codes,
                        true_codes=prep_rec.distinct_machine_codes,
                        row_status=row_status,
                        is_overflow=prep_rec.is_overflow,
                        input_status=dec.input_status,
                        routed_for_review=routed_review,
                        lang=raw_row["lang"],
                        source=raw_row["source"],
                        origin=raw_row["origin"],
                    )
                )

                csv_row: dict[str, Any] = {
                    "row_ordinal": str(i),
                    "RowID": raw_row["RowID"],
                    "occ1": f"{raw_row['lang']}[SEP]{raw_row['occ1']}",
                    "occ1_raw": raw_row["occ1"],
                    "lang": raw_row["lang"],
                    "conf": conf_val,
                    "input_status": dec.input_status,
                    "reason": dec.reason,
                    "decision_method": "rule" if dec.skip_encoder else "model",
                    "policy_version": dec.policy_version,
                    "uris": json.dumps(list(dec.uris)) if dec.skip_encoder else "",
                    "is_duplicate_id": "False",
                }
                for slot_k in range(1, 6):
                    csv_row[f"pst_{slot_k}"] = (
                        pred_codes[slot_k - 1] if slot_k <= len(pred_codes) else ""
                    )
                pst_csv_rows.append(csv_row)

            eval_report = evaluate_predictions(
                records=eval_records,
                lookup=lookup,
                known_languages=("en", "da"),
            )
            # All 4 eligible rows (WINE & SPIRIT AGENT, smith/baker, furnace man, xqz smith 17) are exact matches!
            self.assertEqual(eval_report.metrics["overall"]["eligible_support"], 4)
            self.assertAlmostEqual(eval_report.metrics["overall"]["exact_set_match"], 1.0)
            self.assertEqual(eval_report.metrics["overall"]["support"], 7)
            self.assertEqual(eval_report.metrics["overall"]["dispositions"]["overflow"], 1)
            self.assertEqual(eval_report.metrics["overall"]["dispositions"]["routed_no_signal"], 2)
            # Core vs translation origin reported separately.
            self.assertIn("core", eval_report.metrics["by_origin"])
            self.assertIn("inherited_translation", eval_report.metrics["by_origin"])

            # --- Stage B2: Record (1:1) and Dictionary URI export + RunMetadata pairing ---
            pst_csv_path = tmp_path / "preds_pst2_v2.csv"
            with pst_csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(pst_csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(pst_csv_rows)

            meta_path = tmp_path / "run_metadata.json"
            write_run_metadata(
                meta_path,
                RunMetadata(
                    run_id="e2e_run_001",
                    timestamp="2026-12-21T00:00:00Z",
                    source_file=str(raw_csv_path),
                    input_row_count=len(raw_rows),
                    input_profile=PST2_V2_PROFILE,
                    output_mode=OUTPUT_MODE_RECORD,
                    pst_csv=str(pst_csv_path),
                    lookup_path=str(lookup_json_path),
                    lookup_sha256=lookup_sha,
                    slot_capacity=5,
                    max_num_codes=5,
                    decoder_version=DECODER_VERSION,
                ),
            )

            rec_entries, rec_stats, loaded_meta = format_predictions_from_metadata(meta_path)
            self.assertEqual(loaded_meta.run_id, "e2e_run_001")
            self.assertEqual(rec_stats.output_mode, OUTPUT_MODE_RECORD)
            self.assertEqual(rec_stats.failures, 0)
            self.assertEqual(len(rec_entries), len(raw_rows))  # exact 1:1 count & order

            ser_rec = serialize_formatted_entries(rec_entries)
            # Row 0: JOHN_1K_CENSUS_SAMPLE_964 exact 9-component external code & URI
            self.assertEqual(ser_rec[0]["string"], "WINE & SPIRIT AGENT")
            self.assertEqual(ser_rec[0]["id"], "JOHN_1K_CENSUS_SAMPLE_964")
            self.assertEqual(
                ser_rec[0]["predictions"][0]["codes"],
                ["3,5,13,1,4,1,2,7,1"],
            )
            self.assertEqual(
                ser_rec[0]["predictions"][0]["uris"],
                ["pst2:33333333-3333-4333-8333-333333333333"],
            )
            self.assertEqual(ser_rec[0]["predictions"][0]["mapping_status"], MAPPING_STATUS_COMPLETE)

            # Row 1: smith/baker keeps slash, leading-zero ID "00042", and exact 8-component external codes
            self.assertEqual(ser_rec[1]["string"], "smith/baker")
            self.assertEqual(ser_rec[1]["id"], "00042")
            self.assertEqual(
                ser_rec[1]["predictions"][0]["codes"],
                ["2,35,4,1,2,0,0,0", "4,2,1,0,0,0,0,0"],
            )
            self.assertEqual(
                ser_rec[1]["predictions"][0]["uris"],
                [
                    "pst2:22222222-2222-4222-8222-222222222222",
                    "pst2:44444444-4444-4444-8444-444444444444",
                ],
            )

            # Row 2 (***) & Row 3 (122): rule-routed no_signal, empty URIs, conf=None, learned_score=None
            for idx_ns, expected_reason in ((2, "punctuation_only"), (3, "digits_only")):
                p_ns = ser_rec[idx_ns]["predictions"][0]
                self.assertEqual(p_ns["input_status"], "no_signal")
                self.assertEqual(p_ns["reason"], expected_reason)
                self.assertEqual(p_ns["mapping_status"], MAPPING_STATUS_RULE_ROUTED)
                self.assertEqual(p_ns["uris"], [])
                self.assertEqual(p_ns["codes"], [])
                self.assertIsNone(p_ns["conf"])
                self.assertIsNone(p_ns["learned_score"])

            # Dictionary mode accounts for every source row with row links.
            dict_entries, dict_stats = format_predictions(
                pst2_csv_path=pst_csv_path,
                pst2_lookup_json_path=lookup_json_path,
                profile=PST2_V2_PROFILE,
                expected_lookup_sha256=lookup_sha,
                output_mode=OUTPUT_MODE_DICTIONARY,
            )
            self.assertEqual(dict_stats.output_mode, OUTPUT_MODE_DICTIONARY)
            accounted_ordinals = sorted(
                int(link["row_ordinal"])
                for entry in dict_entries
                for link in (entry.row_links or [])
            )
            self.assertEqual(accounted_ordinals, list(range(len(raw_rows))))

    def test_legacy_parity_digest_mismatch_incomplete_uri_and_hisco_isolation(self):
        """Verify legacy v1 parity, digest mismatch refusal, partial URI marking, and HISCO isolation."""
        # 1) Legacy archived lookup parity (8-component, singleton -> 5,3,0,0,0,0,0,0).
        if LEGACY_LOOKUP_PATH.is_file():
            legacy_lookup = load_legacy_pst2_lookup(
                LEGACY_LOOKUP_PATH,
                expected_sha256=LEGACY_PST2_V1_LOOKUP_SHA256,
            )
            self.assertEqual(legacy_lookup.code_width, 8)
            self.assertEqual(legacy_lookup.size, 4133)
            self.assertEqual(
                legacy_lookup.resolve_singleton_no_signal().exact_code,
                "5,3,0,0,0,0,0,0",
            )
            # Manifest built for pst2_v2 refuses legacy lookup digest!
            with self.assertRaises(LookupDigestMismatchError):
                self.manifest.verify_against_lookup(legacy_lookup)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_path = tmp_path / "lookup_v2.json"
            lookup_path.write_text(json.dumps(self.lookup_dict), encoding="utf-8")
            lookup_sha = compute_file_sha256(lookup_path)

            # Row with 1 valid code + 1 unmapped code (unavailable mapping) + HISCO companion row.
            pst_csv = tmp_path / "pst_partial.csv"
            pst_csv.write_text(
                "row_ordinal,RowID,occ1,occ1_raw,lang,conf,pst_1,pst_2,input_status,reason,decision_method,policy_version\n"
                '0,00007,"en[SEP]smith/unknown","smith/unknown",en,0.75,"2,35,4,1,2,0,0,0,0","9,9,9,9,9,9,9,9,9",usable,usable_text,model,pst2_no_signal_v1\n',
                encoding="utf-8",
            )
            hisco_csv = tmp_path / "hisco_same.csv"
            hisco_csv.write_text(
                "row_ordinal,RowID,occ1,occ1_raw,conf,hisco_1\n"
                '0,00007,"en[SEP]smith/unknown","smith/unknown",0.88,83110\n',
                encoding="utf-8",
            )

            # Wrong expected_lookup_sha256 MUST fail loudly!
            with self.assertRaises(LookupDigestMismatchError):
                format_predictions(
                    pst2_csv_path=pst_csv,
                    pst2_lookup_json_path=lookup_path,
                    profile=PST2_V2_PROFILE,
                    expected_lookup_sha256="0" * 64,
                    output_mode=OUTPUT_MODE_RECORD,
                )

            entries, stats = format_predictions(
                hisco_csv_path=hisco_csv,
                pst2_csv_path=pst_csv,
                pst2_lookup_json_path=lookup_path,
                profile=PST2_V2_PROFILE,
                expected_lookup_sha256=lookup_sha,
                output_mode=OUTPUT_MODE_RECORD,
            )
            self.assertEqual(stats.failures, 1)
            self.assertEqual(stats.incomplete_uri_mappings, 1)
            serialized = serialize_formatted_entries(entries)
            self.assertEqual(len(serialized), 1)
            self.assertEqual(serialized[0]["string"], "smith/unknown")  # slash preserved
            self.assertEqual(serialized[0]["id"], "00007")

            pst_pred = [p for p in serialized[0]["predictions"] if p["system"] == "pst"][0]
            hisco_pred = [p for p in serialized[0]["predictions"] if p["system"] == "hisco"][0]

            # Partially mapped set is explicitly marked incomplete while retaining original prediction!
            self.assertEqual(pst_pred["mapping_status"], MAPPING_STATUS_INCOMPLETE)
            self.assertFalse(pst_pred["uri_mapping_complete"])
            self.assertEqual(pst_pred["unmapped_codes"], ["9,9,9,9,9,9,9,9,9"])
            self.assertEqual(pst_pred["uris"], ["pst2:22222222-2222-4222-8222-222222222222"])
            self.assertEqual(pst_pred["codes"], ["2,35,4,1,2,0,0,0"])
            self.assertEqual(
                pst_pred["original_predicted_codes"],
                ["2,35,4,1,2,0,0,0,0", "9,9,9,9,9,9,9,9,9"],
            )

            # Review router flags unmapped codes for review.
            review_dec = route_prediction_for_review(unmapped_codes=pst_pred["unmapped_codes"])
            self.assertTrue(review_dec.needs_review)
            self.assertIn("incomplete_uri_mapping", review_dec.reasons)

            # HISCO prediction stays isolated from PST2 policy/digest metadata.
            self.assertEqual(hisco_pred["uris"], ["hisco:83110"])
            self.assertNotIn("scheme_digest", hisco_pred)
            self.assertNotIn("input_status", hisco_pred)

    def test_controlled_augmentation_and_joint_sampler_handoffs(self):
        """Verify D1 ControlledAugmenter (train vs val, Russian 'и', double-combo guard) & D2 sampler."""
        # 1) Russian 'и' composition + CJK + unsupported-language refusal + DoubleCombinationError.
        self.assertEqual(format_combined_title("кузнец", "пекарь", "ru"), "кузнец и пекарь")
        self.assertEqual(format_combined_title("铁匠", "木匠", "zh"), "铁匠和木匠")
        self.assertEqual(format_combined_title("鍛冶屋", "大工", "ja"), "鍛冶屋と大工")
        self.assertFalse(is_composition_supported_language("unk"))
        with self.assertRaises(ValueError):
            format_combined_title("a", "b", "unk")

        train_aug = ControlledAugmenter(
            AugmentationPolicy(
                enabled=True,
                split="train",
                run_seed=123,
                enable_composition=True,
                original_share=0.0,
                ocr_share=0.0,
                punctuation_spacing_share=0.0,
                abbreviation_case_share=0.0,
                combination_share=1.0,
                max_combination_share=1.0,
            )
        )
        ru_a = AugmentationRecord(
            record_id="ru_1",
            text="кузнец",
            lang="ru",
            targets=("2,35,4,1,2,0,0,0,0",),
            source="ru_census",
            parent_id="fam_ru_1",
        )
        ru_b = AugmentationRecord(
            record_id="ru_2",
            text="пекарь",
            lang="ru",
            targets=("4,2,1,0,0,0,0,0,0",),
            source="ru_census",
            parent_id="fam_ru_2",
        )
        combo_res = train_aug.compose_pair(ru_a, ru_b, epoch=0, draw_idx=0)
        self.assertTrue(combo_res.modified)
        self.assertIn(combo_res.text, {"кузнец и пекарь", "пекарь и кузнец"})
        self.assertIn(" и ", combo_res.text)
        self.assertEqual(
            set(combo_res.targets),
            {"2,35,4,1,2,0,0,0,0", "4,2,1,0,0,0,0,0,0"},
        )

        # Refusal to double-combine an already synthetic_combination=1 row.
        already_combo = AugmentationRecord(
            record_id="ru_combo",
            text="кузнец и пекарь",
            lang="ru",
            targets=("2,35,4,1,2,0,0,0,0", "4,2,1,0,0,0,0,0,0"),
            source="ru_census",
            parent_id="fam_ru_combo",
            synthetic_combination=1,
        )
        with self.assertRaises(DoubleCombinationError):
            train_aug.compose_pair(already_combo, ru_a, epoch=0, draw_idx=1)

        # Validation split augmenter performs ZERO stochastic edits.
        val_aug = ControlledAugmenter(AugmentationPolicy(enabled=True, split="val", run_seed=123))
        val_res = val_aug.augment(ru_a, epoch=0, draw_idx=0)
        self.assertFalse(val_res.modified)
        self.assertEqual(val_res.text, ru_a.text)

        # 2) TypedOccupationStore -> PreparedOccupationDataset stacked-attacker guard + JointStratifiedBatchSampler.
        rows = []
        langs = ["en", "ru", "fr", "da"]
        for i in range(24):
            lang = langs[i % len(langs)]
            is_multi = i % 3 == 0
            rows.append(
                {
                    "RowID": f"r_{i:03d}",
                    "lang": lang,
                    "occ1": f"smith/baker {i}" if is_multi else f"farmer {i}",
                    "source": f"src_{i % 2}",
                    "source_family": f"fam_{i % 8}",
                    "pst2_1": "2,35,4,1,2,0,0,0" if is_multi else "1,1,1,0,0,0,0,0",
                    "pst2_2": "4,2,1,0,0,0,0,0" if is_multi else "",
                    "pst2_3": "",
                    "pst2_4": "",
                    "pst2_5": "",
                }
            )
        prepared = prepare_targets(rows, profile=PST2_V2_PROFILE, lookup=self.lookup, formatter=self.formatter)
        store = TypedOccupationStore.from_prepared_result(prepared, formatter=self.formatter)

        # Guard against stacking legacy AttackerClass with an active ControlledAugmenter.
        legacy_attacker = AttackerClass(df=None, alt_prob=0.3, n_trans=1)
        with self.assertRaises(StackedAugmentationError):
            PreparedOccupationDataset(
                store,
                self.formatter,
                training=True,
                controlled_augmenter=ControlledAugmenter(AugmentationPolicy.default_pilot()),
                legacy_attacker=legacy_attacker,
            )

        # JointStratifiedBatchSampler: 1-rank vs 4-rank global plan parity & mid-epoch resume.
        cfg = JointSamplerConfig(batch_size=3, total_draws=24, seed=42, auto_advance_epoch=False)
        sampler_1r = JointStratifiedBatchSampler(store, config=cfg, num_replicas=1, rank=0)
        plan_1r = sampler_1r.build_global_plan(epoch=0)
        all_1r = [idx for batch in plan_1r.rank_batches for idx in batch]

        rank_batches = []
        for rank in range(4):
            s_r = JointStratifiedBatchSampler(store, config=cfg, num_replicas=4, rank=rank)
            batches_r = list(s_r.iter_rank_batches(epoch=0))
            rank_batches.append(batches_r)
        # Interleaved sharding across 4 ranks covers the EXACT global plan without drops or duplicates!
        reconstructed = []
        for rank in range(4):
            flat_r = [idx for b in rank_batches[rank] for idx in b]
            self.assertEqual(flat_r, all_1r[rank::4])
            reconstructed.extend(flat_r)
        self.assertEqual(sorted(reconstructed), sorted(all_1r))

        # Mid-epoch state_dict resume reproduces the remaining suffix cleanly with zero overlap/drops!
        s_resume = JointStratifiedBatchSampler(store, config=cfg, num_replicas=1, rank=0)
        it = iter(s_resume)
        first_two = [next(it), next(it)]
        saved_state = s_resume.state_dict()
        self.assertEqual(saved_state["cursor"], 2)

        s_restored = JointStratifiedBatchSampler(store, config=cfg, num_replicas=1, rank=0)
        s_restored.load_state_dict(saved_state)
        remaining = list(s_restored)
        self.assertEqual(first_two + remaining, [list(b) for b in plan_1r.rank_batches])

    def test_canonical_loss_decoder_constraints_and_distributed_eval_parity(self):
        """Verify E loss masks (0..5 codes), B1/F1 decoder constraints, and C3 1-vs-4 rank eval parity."""
        # 1) Canonical loss masks across 1..5 codes + all-masked batch.
        code_pool = [
            "1,1,1,0,0,0,0,0,0",
            "2,35,4,1,2,0,0,0,0",
            "3,5,13,1,4,1,2,7,1",
            "4,2,1,0,0,0,0,0,0",
            "4,3,1,0,0,0,0,0,0",
        ]
        seqs = [self.formatter.transform_label(code_pool[:k]) for k in range(1, 6)]
        t_batch = build_canonical_pst2_targets_and_masks(
            target_seq=np.asarray(seqs, dtype=np.int64),
            distinct_counts=[1, 2, 3, 4, 5],
            occupational_loss_mask=[True, True, True, True, True],
            slot_capacity=5,
            block_size=9,
        )
        for k in range(1, 6):
            row_i = k - 1
            self.assertEqual(int(t_batch.component_mask[row_i].sum()), k * 9)
            if k < 5:
                self.assertEqual(int(t_batch.stop_mask[row_i].sum()), 1)
                self.assertTrue(bool(t_batch.stop_mask[row_i, k * 9]))
                self.assertEqual(int(t_batch.code_region_targets[row_i, k * 9]), PAD_IDX)
            else:
                # At slot capacity (5 codes), termination is deterministic -> zero stop tokens!
                self.assertEqual(int(t_batch.stop_mask[row_i].sum()), 0)

        # All-masked batch (no valid targets) -> zero supervised tokens, finite safe handling.
        empty_seq = self.formatter.transform_label("")
        masked_batch = build_canonical_pst2_targets_and_masks(
            target_seq=np.asarray([empty_seq, empty_seq], dtype=np.int64),
            distinct_counts=[0, 0],
            occupational_loss_mask=[False, False],
            slot_capacity=5,
            block_size=9,
        )
        self.assertEqual(masked_batch.valid_row_count, 0)
        self.assertEqual(masked_batch.component_token_count, 0)
        self.assertEqual(masked_batch.stop_token_count, 0)
        self.assertTrue(np.all(masked_batch.supervised_targets == -100))

        # 2) ConstrainedSetDecoder: duplicate prevention + shared-prefix sibling allowed + cap hit + permanent stop.
        prefix_table = CompiledPrefixTable.from_lookup(
            self.lookup, self.formatter, strict=True, vocab_size=self.vocab_size
        )
        decoder = ConstrainedSetDecoder(prefix_table, slot_capacity=5)
        # Row 0 tries to re-emit blacksmith (2,35,4,1,2,0,0,0,0) on slot 2, while runner-up target is
        # shared-prefix sibling whitesmith (2,35,4,1,2,1,0,0,0). Duplicate prevention MUST block
        # blacksmith on slot 2 while still permitting whitesmith!
        step_fn = _make_scripted_step_logits_fn(
            [
                ["2,35,4,1,2,0,0,0,0", "2,35,4,1,2,1,0,0,0"],
                ["1,1,1,0,0,0,0,0,0", "4,2,1,0,0,0,0,0,0", "4,3,1,0,0,0,0,0,0"],
            ],
            self.formatter,
            self.vocab_size,
            attempt_duplicate_on_slot2={0: "2,35,4,1,2,0,0,0,0"},
        )
        dec_full = decoder.decode_stepwise(step_fn, batch_size=2, max_num_codes=5)
        self.assertEqual(
            dec_full.codes[0],
            ("2,35,4,1,2,0,0,0,0", "2,35,4,1,2,1,0,0,0"),
        )
        self.assertTrue(dec_full.scores[0].stopped_cleanly)
        self.assertFalse(dec_full.scores[0].hit_slot_cap)
        self.assertEqual(len(dec_full.codes[1]), 3)

        # Runtime cap of 2 bounds row 1 cleanly and sets hit_slot_cap=True!
        dec_cap2 = decoder.decode_stepwise(step_fn, batch_size=2, max_num_codes=2)
        self.assertEqual(len(dec_cap2.codes[1]), 2)
        self.assertTrue(dec_cap2.scores[1].hit_slot_cap)

        # Unimplemented score_all explicitly rejected & 7-field inference cache key sensitive to all fields.
        with self.assertRaises(NotImplementedError):
            validate_decode_mode("score_all")
        k1 = build_inference_cache_key(
            weights_id="w1",
            input_profile=PST2_V2_PROFILE,
            source_policy_cache_key="pol_a",
            lookup_sha256=self.lookup.sha256,
            decoding_options={"max_num_codes": 5},
            lang="en",
            model_text="en[SEP]smith/baker",
        )
        k2 = build_inference_cache_key(
            weights_id="w1",
            input_profile=PST2_V2_PROFILE,
            source_policy_cache_key="pol_b",
            lookup_sha256=self.lookup.sha256,
            decoding_options={"max_num_codes": 5},
            lang="en",
            model_text="en[SEP]smith/baker",
        )
        self.assertNotEqual(k1, k2)
        cache = BoundedInferenceCache(max_entries=2)
        cache.put(k1, {"codes": ["2,35,4,1,2,0,0,0,0"]})
        self.assertEqual(cache.get(k1), {"codes": ["2,35,4,1,2,0,0,0,0"]})

        # 3) C1 free decoding evaluation + C3 1-rank vs 4-rank uneven-shard DDP parity with rare lang 'ja'.
        eval_fixture = [
            EvalRecord(
                record_id="e0",
                raw_text="WINE & SPIRIT AGENT",
                pred_codes=("3,5,13,1,4,1,2,7,1",),
                true_codes=("3,5,13,1,4,1,2,7,1",),
                lang="en",
                source="census",
                origin="core",
                loss=0.10,
            ),
            EvalRecord(
                record_id="e1",
                raw_text="smith/baker",
                pred_codes=("4,2,1,0,0,0,0,0,0", "2,35,4,1,2,0,0,0,0"),  # B+A == A+B
                true_codes=("2,35,4,1,2,0,0,0,0", "4,2,1,0,0,0,0,0,0"),
                lang="en",
                source="census",
                origin="core",
                loss=0.20,
            ),
            EvalRecord(
                record_id="e2",
                raw_text="smith",
                pred_codes=("2,35,4,1,2,0,0,0,0", "4,2,1,0,0,0,0,0,0"),  # extra 2nd code fails!
                true_codes=("2,35,4,1,2,0,0,0,0",),
                lang="fr",
                source="census",
                origin="core",
                loss=0.40,
            ),
            EvalRecord(
                record_id="e3",
                raw_text="大工",
                pred_codes=("4,5,1,0,0,0,0,0,0",),
                true_codes=("4,5,1,0,0,0,0,0,0",),
                lang="ja",  # rare language present on only 1 rank!
                source="jp_reg",
                origin="core",
                loss=0.15,
            ),
            EvalRecord(
                record_id="e4",
                raw_text="***",
                pred_codes=(),
                true_codes=(),
                row_status=DISPOSITION_ROUTED_NO_SIGNAL,
                input_status=STATUS_NO_SIGNAL,
                lang="da",
                source="census",
                origin="translation",
                loss=0.0,
            ),
        ]
        known_langs = ("en", "fr", "ja", "da", "ru")  # 'ru' has 0 support everywhere

        acc_1r = DistributedMetricAccumulator(lookup=self.lookup, known_languages=known_langs)
        acc_1r.update_records(eval_fixture)
        res_1r = acc_1r.compute()

        # Shard unevenly across 4 ranks, appending padded duplicate copies with valid_mask=False!
        shards = [
            ([eval_fixture[0], eval_fixture[1], eval_fixture[0]], [True, True, False]),
            ([eval_fixture[2], eval_fixture[2]], [True, False]),
            ([eval_fixture[3]], [True]),  # rare 'ja' only on rank 2
            ([eval_fixture[4], eval_fixture[1]], [True, False]),
        ]
        rank_accs = []
        for shard_recs, vmask in shards:
            acc_r = DistributedMetricAccumulator(lookup=self.lookup, known_languages=known_langs)
            acc_r.update_records(shard_recs, valid_mask=vmask)
            rank_accs.append(acc_r)
        merged = DistributedMetricAccumulator.merge(rank_accs, known_languages=known_langs)
        res_4r = merged.compute()

        self.assertEqual(res_1r["overall"]["support"], res_4r["overall"]["support"])
        self.assertEqual(res_1r["overall"]["eligible_support"], res_4r["overall"]["eligible_support"])
        self.assertAlmostEqual(
            res_1r["overall"]["exact_set_match"],
            res_4r["overall"]["exact_set_match"],
            places=12,
        )
        self.assertAlmostEqual(
            res_1r["overall"]["micro_f1"],
            res_4r["overall"]["micro_f1"],
            places=12,
        )
        self.assertAlmostEqual(
            res_1r["loss_details"]["loss"]["mean"],
            res_4r["loss_details"]["loss"]["mean"],
            places=12,
        )
        self.assertEqual(list(res_1r["by_lang"].keys()), list(res_4r["by_lang"].keys()))
        self.assertEqual(res_4r["by_lang"]["ja"]["eligible_support"], 1)
        self.assertEqual(res_4r["by_lang"]["ru"]["support"], 0)

        # Free-decoding evaluation runner integration with real ConstrainedSetDecoder + no_signal.
        free_batch = {
            "raw_texts": ["WINE & SPIRIT AGENT", "***", "smith/baker"],
            "langs": ["en", "en", "en"],
            "true_codes": [
                ("3,5,13,1,4,1,2,7,1",),
                (),
                ("2,35,4,1,2,0,0,0,0", "4,2,1,0,0,0,0,0,0"),
            ],
            "sources": ["census", "census", "census"],
            "origins": ["core", "core", "core"],
        }
        free_report = run_free_decoding_evaluation(
            [free_batch],
            decoder=decoder,
            no_signal_policy=DEFAULT_FREE_TEXT_POLICY,
            lookup=self.lookup,
            verify_uri_lookup=True,
            max_num_codes=5,
            step_logits_fn_factory=lambda b: _make_scripted_step_logits_fn(
                [
                    ["3,5,13,1,4,1,2,7,1"],
                    ["2,35,4,1,2,0,0,0,0", "4,2,1,0,0,0,0,0,0"],
                ],
                self.formatter,
                self.vocab_size,
            ),
        )
        self.assertEqual(free_report.metrics["overall"]["support"], 3)
        self.assertEqual(free_report.metrics["overall"]["eligible_support"], 2)
        self.assertEqual(free_report.metrics["overall"]["dispositions"]["routed_no_signal"], 1)
        self.assertAlmostEqual(free_report.metrics["overall"]["exact_set_match"], 1.0)
        self.assertEqual(free_report.metrics["overall"]["counts"]["lookup_failure_rows"], 0)

    def _assert_parity_fixture_payload(self, fixture: dict[str, Any]) -> None:
        self.assertEqual(fixture["pinned_lookup"]["sha256"], PST2_V2_LOOKUP_SHA256)
        self.assertEqual(
            fixture["pinned_lookup"]["no_stated_occ_uuid"],
            PST2_NO_SIGNAL_SINGLETON_UUID,
        )
        self.assertEqual(fixture["mulberry32"]["seed"], HISTORICAL_REPLAY_SEED)
        self.assertEqual(
            tuple(fixture["supported_languages"]),
            tuple(LANG_CONNECTORS_V1.keys()),
        )
        for bad_lang in fixture["unsupported_languages"]:
            self.assertFalse(is_composition_supported_language(bad_lang))

        for case in fixture["combination_cases"]:
            lang = case["lang"]
            self.assertEqual(LANG_CONNECTORS_V1[lang].conjunctions[0], case["primary_conjunction"])
            self.assertEqual(
                format_combined_title(case["left"], case["right"], lang),
                case["v1_default"],
            )

        for case in fixture["input_profile_v2_cases"]:
            prep = build_model_input(
                case["raw_text"],
                lang=case["raw_lang"],
                profile=PST2_V2_PROFILE,
            )
            self.assertEqual(prep.normalized_lang, case["normalized_lang"])
            self.assertEqual(prep.normalized_text, case["normalized_text"])
            self.assertEqual(prep.model_input, case["model_input"])
            self.assertEqual(prep.estimated_token_length, case["estimated_token_length"])
            self.assertEqual(prep.is_overlength, case["is_overlength"])
            self.assertEqual(prep.truncated_token_count, case["truncated_token_count"])
            self.assertEqual(
                list(make_grouping_key(case["raw_text"], case["raw_lang"])),
                case["grouping_key"],
            )

        for case in fixture["canonical_code_cases"]:
            self.assertEqual(
                canonicalize_pst2_code(case["exact_code"], width=9),
                case["machine_code"],
            )

    def test_cross_repo_parity_fixture_pinned_snapshot(self):
        """Always-run parity check matching pst2-training-pipeline synthetic_combinations_parity.json."""
        pinned_fixture = {
            "pinned_lookup": {
                "sha256": "7710e99b923cc9e612b5a7f2a835b22a7eb7678eb51c1e795950ee7c62ca953d",
                "no_stated_occ_uuid": "ea390331-c0b0-438a-bb7d-8633eb790e2c",
            },
            "mulberry32": {"seed": 20260514},
            "supported_languages": ["en", "es", "fr", "de", "it", "zh", "ja", "sv", "da", "pl", "ru"],
            "unsupported_languages": ["unk", "xx", "pt", ""],
            "combination_cases": [
                {"lang": "en", "left": "blacksmith", "right": "coal dealer", "primary_conjunction": "and", "v1_default": "blacksmith and coal dealer"},
                {"lang": "es", "left": "herrero", "right": "panadero", "primary_conjunction": "y", "v1_default": "herrero y panadero"},
                {"lang": "fr", "left": "forgeron", "right": "boulanger", "primary_conjunction": "et", "v1_default": "forgeron et boulanger"},
                {"lang": "de", "left": "Schmied", "right": "Bäcker", "primary_conjunction": "und", "v1_default": "Schmied und Bäcker"},
                {"lang": "it", "left": "fabbro", "right": "fornaio", "primary_conjunction": "e", "v1_default": "fabbro e fornaio"},
                {"lang": "zh", "left": "铁匠", "right": "木匠", "primary_conjunction": "和", "v1_default": "铁匠和木匠"},
                {"lang": "ja", "left": "鍛冶屋", "right": "大工", "primary_conjunction": "と", "v1_default": "鍛冶屋と大工"},
                {"lang": "sv", "left": "smed", "right": "bagare", "primary_conjunction": "och", "v1_default": "smed och bagare"},
                {"lang": "da", "left": "smed", "right": "bager", "primary_conjunction": "og", "v1_default": "smed og bager"},
                {"lang": "pl", "left": "kowal", "right": "piekarz", "primary_conjunction": "i", "v1_default": "kowal i piekarz"},
                {"lang": "ru", "left": "кузнец", "right": "пекарь", "primary_conjunction": "и", "v1_default": "кузнец и пекарь"},
            ],
            "input_profile_v2_cases": [
                {"raw_lang": "en", "raw_text": "smith/baker", "normalized_lang": "en", "normalized_text": "smith/baker", "model_input": "en[SEP]smith/baker", "estimated_token_length": 16, "is_overlength": False, "truncated_token_count": 0, "grouping_key": ["en", "smith/baker"]},
                {"raw_lang": "en", "raw_text": "Smith,Clerk", "normalized_lang": "en", "normalized_text": "Smith,Clerk", "model_input": "en[SEP]Smith,Clerk", "estimated_token_length": 16, "is_overlength": False, "truncated_token_count": 0, "grouping_key": ["en", "smith,clerk"]},
                {"raw_lang": "en", "raw_text": "O’Neill", "normalized_lang": "en", "normalized_text": "O’Neill", "model_input": "en[SEP]O’Neill", "estimated_token_length": 12, "is_overlength": False, "truncated_token_count": 0, "grouping_key": ["en", "o’neill"]},
                {"raw_lang": "en", "raw_text": "[weaver]", "normalized_lang": "en", "normalized_text": "[weaver]", "model_input": "en[SEP][weaver]", "estimated_token_length": 13, "is_overlength": False, "truncated_token_count": 0, "grouping_key": ["en", "[weaver]"]},
                {"raw_lang": "fr", "raw_text": "cultivateur-proprie\u0301taire", "normalized_lang": "fr", "normalized_text": "cultivateur-propriétaire", "model_input": "fr[SEP]cultivateur-propriétaire", "estimated_token_length": 29, "is_overlength": False, "truncated_token_count": 0, "grouping_key": ["fr", "cultivateur-propriétaire"]},
                {"raw_lang": "zh", "raw_text": "铁匠、木匠", "normalized_lang": "zh", "normalized_text": "铁匠、木匠", "model_input": "zh[SEP]铁匠、木匠", "estimated_token_length": 10, "is_overlength": False, "truncated_token_count": 0, "grouping_key": ["zh", "铁匠、木匠"]},
                {"raw_lang": "en", "raw_text": "a [SEP] b", "normalized_lang": "en", "normalized_text": "a [SEP] b", "model_input": "en[SEP]a [SEP] b", "estimated_token_length": 14, "is_overlength": False, "truncated_token_count": 0, "grouping_key": ["en", "a [sep] b"]},
                {"raw_lang": "en", "raw_text": "NA", "normalized_lang": "en", "normalized_text": "NA", "model_input": "en[SEP]NA", "estimated_token_length": 7, "is_overlength": False, "truncated_token_count": 0, "grouping_key": ["en", "na"]},
                {"raw_lang": "en", "raw_text": "   ", "normalized_lang": "en", "normalized_text": "", "model_input": "en[SEP]", "estimated_token_length": 5, "is_overlength": False, "truncated_token_count": 0, "grouping_key": ["en", ""]},
                {"raw_lang": None, "raw_text": "carpenter", "normalized_lang": "unk", "normalized_text": "carpenter", "model_input": "unk[SEP]carpenter", "estimated_token_length": 15, "is_overlength": False, "truncated_token_count": 0, "grouping_key": ["unk", "carpenter"]},
                {"raw_lang": "en", "raw_text": "merchant " + "x" * 130, "normalized_lang": "en", "normalized_text": "merchant " + "x" * 130, "model_input": "en[SEP]merchant " + "x" * 130, "estimated_token_length": 144, "is_overlength": True, "truncated_token_count": 16, "grouping_key": ["en", "merchant " + "x" * 130]},
            ],
            "canonical_code_cases": [
                {"exact_code": "1,0,0,0,0,0,0,0", "machine_code": "1,0,0,0,0,0,0,0,0"},
                {"exact_code": "3,5,35,2,0,0,0,0", "machine_code": "3,5,35,2,0,0,0,0,0"},
                {"exact_code": "5,6,0,0,0,0,0,0", "machine_code": "5,6,0,0,0,0,0,0,0"},
                {"exact_code": "3,1,1,1,1,1,1,1,1", "machine_code": "3,1,1,1,1,1,1,1,1"},
            ],
        }
        self._assert_parity_fixture_payload(pinned_fixture)

    @unittest.skipUnless(
        PARITY_FIXTURE_PATH.is_file(),
        "Sibling pst2-training-pipeline parity fixture not accessible inside standard sandbox",
    )
    def test_cross_repo_parity_fixture_live_file(self):
        """Live cross-repo parity check directly loading synthetic_combinations_parity.json."""
        fixture = json.loads(PARITY_FIXTURE_PATH.read_text(encoding="utf-8"))
        self._assert_parity_fixture_payload(fixture)

    def test_end_to_end_max_five_9comp_boundary_cache_and_output_safety(self):
        """End-to-end check of 5x9 round-trip (with trailing zeros & depth-9), >5 rejection, stale path block, cache & overwrite safety."""
        from histocc.provenance import ProvenanceError
        from predict_OCCPAST import stream_predict_csv

        lookup_dict = {
            **self.lookup_dict,
            "cccccccc-cccc-4ccc-8ccc-cccccccccccc": {
                "code": "2,1,0,0,0,0,0,0",
                "name": "miller (8-comp trailing zero)",
            },
            "dddddddd-dddd-4ddd-8ddd-dddddddddddd": {
                "code": "2,1,0,0,0,0,0,0,1",
                "name": "windmiller (9th non-zero)",
            },
        }
        five_machine_codes = [
            "1,1,1,0,0,0,0,0,0",
            "2,1,0,0,0,0,0,0,0",  # meaningful trailing zero
            "2,1,0,0,0,0,0,0,1",  # 9th non-zero sibling
            "3,5,13,1,4,1,2,7,1",  # native 9-component code
            "4,2,1,0,0,0,0,0,0",
        ]
        expected_exact_codes = [
            "1,1,1,0,0,0,0,0",
            "2,1,0,0,0,0,0,0",
            "2,1,0,0,0,0,0,0,1",
            "3,5,13,1,4,1,2,7,1",
            "4,2,1,0,0,0,0,0",
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_path = tmp_path / "PST2_Code_Lookup.json"
            lookup_path.write_text(json.dumps(lookup_dict), encoding="utf-8")
            lookup_sha = compute_file_sha256(lookup_path)
            lookup = PST2Lookup.from_json_file(
                lookup_path,
                profile=PST2_V2_PROFILE,
                expected_sha256=lookup_sha,
            )
            prefix_table = CompiledPrefixTable.from_lookup(
                lookup, self.formatter, strict=True, vocab_size=self.vocab_size
            )
            decoder = ConstrainedSetDecoder(prefix_table, slot_capacity=5)

            # Decode 5 distinct 9-component codes (including trailing zero & 9th non-zero).
            dec = decoder.decode_stepwise(
                _make_scripted_step_logits_fn([five_machine_codes], self.formatter, self.vocab_size),
                batch_size=1,
                max_num_codes=5,
            )
            self.assertEqual(list(dec.codes[0]), five_machine_codes)
            self.assertTrue(dec.scores[0].hit_slot_cap)

            # Stream through predict_OCCPAST -> format_preds -> record JSON.
            in_csv = tmp_path / "five_codes.csv"
            in_csv.write_text("id,occ1_original,lang_col\n00099,farmer/miller/windmiller/wine agent/baker,en\n", encoding="utf-8")

            def _mock_model(texts, lang, k_pred, debug, max_num_codes):
                return [
                    {
                        **{f"pst_{i}": dec.codes[0][i - 1] for i in range(1, 6)},
                        "conf": 0.93,
                    }
                    for _ in texts
                ]

            out_dir = tmp_path / "out_e2e"
            res = stream_predict_csv(
                in_csv,
                output_dir=out_dir,
                pst_model=_mock_model,
                lookup_path=lookup_path,
                expected_lookup_sha256=lookup_sha,
                profile=PST2_V2_PROFILE,
                output_mode=OUTPUT_MODE_RECORD,
                language_column="lang_col",
                ts="2026-12-21_130000",
            )
            self.assertEqual(res.uri_failures, 0)
            self.assertEqual(res.incomplete_uri_mappings, 0)
            payload = json.loads(res.output_json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload), 1)
            self.assertEqual(payload[0]["id"], "00099")
            self.assertEqual(payload[0]["predictions"][0]["codes"], expected_exact_codes)
            self.assertEqual(len(payload[0]["predictions"][0]["uris"]), 5)

            # Second run to same output path blocked without overwrite=True.
            with self.assertRaises(FileExistsError):
                stream_predict_csv(
                    in_csv,
                    output_dir=out_dir,
                    pst_model=_mock_model,
                    lookup_path=lookup_path,
                    expected_lookup_sha256=lookup_sha,
                    profile=PST2_V2_PROFILE,
                    output_mode=OUTPUT_MODE_RECORD,
                    language_column="lang_col",
                    ts="2026-12-21_130000",
                    overwrite=False,
                )

            # Stale OCCPAST lookup rejected in pst2_v2.
            if LEGACY_LOOKUP_PATH.is_file():
                with self.assertRaises(ProvenanceError):
                    stream_predict_csv(
                        in_csv,
                        output_dir=tmp_path / "stale_rejected",
                        pst_model=_mock_model,
                        lookup_path=LEGACY_LOOKUP_PATH,
                        profile=PST2_V2_PROFILE,
                        language_column="lang_col",
                    )

            # >5 codes rejected cleanly across formatter, decoder, CLI stream, and format_preds.
            with self.assertRaises(ValueError):
                self.formatter.transform_label(five_machine_codes + ["4,3,1,0,0,0,0,0,0"])
            with self.assertRaises(ValueError):
                decoder.decode_stepwise(
                    _make_scripted_step_logits_fn([five_machine_codes], self.formatter, self.vocab_size),
                    batch_size=1,
                    max_num_codes=6,
                )
            with self.assertRaises(ValueError):
                stream_predict_csv(
                    in_csv,
                    output_dir=tmp_path / "cap6",
                    pst_model=_mock_model,
                    lookup_path=lookup_path,
                    profile=PST2_V2_PROFILE,
                    language_column="lang_col",
                    max_num_codes=6,
                )
            with self.assertRaises(ValueError):
                format_predictions(
                    pst2_csv_path=res.pst_csv_path,
                    pst2_lookup_json_path=lookup_path,
                    profile=PST2_V2_PROFILE,
                    max_num_codes=6,
                )


if __name__ == "__main__":
    unittest.main()
