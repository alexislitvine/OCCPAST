"""Comprehensive pure-Python unit tests for Packages C1-C4 and N4 evaluation.

Run with:
    /usr/bin/python3 -m unittest tests/test_eval_metrics_c.py
"""

from __future__ import annotations

import json
import math
import unittest
from unittest import mock

import numpy as np

from histocc.calibration import AbstentionDecision
from histocc.eval_metrics import (
    ALL_DISPOSITIONS,
    DISPOSITION_ABSTAINED,
    DISPOSITION_ELIGIBLE,
    DISPOSITION_OVERFLOW,
    DISPOSITION_QUARANTINED,
    DISPOSITION_ROUTED_MISSING,
    DISPOSITION_ROUTED_NEEDS_CONTEXT,
    DISPOSITION_ROUTED_NO_SIGNAL,
    DISPOSITION_ROUTED_REVIEW,
    DistributedMetricAccumulator,
    EvalRecord,
    all_reduce_language_metric_tensors,
    check_distributed_errors,
    check_n4_false_rejection_budget,
    detect_script_family,
    wilson_confidence_interval,
)
from histocc.evaluation_runner import (
    EvaluationReport,
    FlatHeadMetricAccumulator,
    FrozenValidationPanel,
    TeacherForcedDiagnosticAccumulator,
    evaluate_flat_head_logits,
    evaluate_predictions,
    preserve_model_training_mode,
    run_free_decoding_evaluation,
    select_best_checkpoint,
    select_frozen_validation_panel,
)
from histocc.input_profiles import PST2_V2_PROFILE
from histocc.no_signal import (
    DEFAULT_FREE_TEXT_POLICY,
    SourceDictionaryEntry,
    make_free_text_policy,
)
from histocc.pst2_lookup import (
    PST2_NO_SIGNAL_SINGLETON_UUID,
    PST2Lookup,
)
from histocc.utils.decoder import CompiledPrefixTable, ConstrainedSetDecoder
from histocc.utils.metrics import (
    CanonicalCodeSet,
    canonicalize_code_set,
    canonicalize_token_block_sequence,
    evaluate_code_set_prediction,
    order_invariant_accuracy,
    strict_exact_set_match,
    strict_order_invariant_accuracy,
)


def _make_sample_lookup() -> PST2Lookup:
    """Small realistic PST2 v2 lookup with 8-comp, 9-comp, shared-prefix, and singleton."""
    return PST2Lookup.from_mapping(
        {
            "11111111-1111-4111-8111-111111111111": {
                "code": "1,1,1,0,0,0,0,0",
                "name": "farmer",
            },
            "22222222-2222-4222-8222-222222222222": {
                "code": "1,1,2,0,0,0,0,0",
                "name": "dairy farmer (shared prefix)",
            },
            "33333333-3333-4333-8333-333333333333": {
                "code": "2,35,4,1,2,0,0,0",
                "name": "blacksmith",
            },
            "44444444-4444-4444-8444-444444444444": {
                "code": "3,5,13,1,4,1,2,7,1",
                "name": "wine agent (depth-9)",
            },
            "55555555-5555-4555-8555-555555555555": {
                "code": "4,2,1,0,0,0,0,0",
                "name": "baker",
            },
            "66666666-6666-4666-8666-666666666666": {
                "code": "4,3,1,0,0,0,0,0",
                "name": "clerk",
            },
            "77777777-7777-4777-8777-777777777777": {
                "code": "4,4,1,0,0,0,0,0",
                "name": "tailor",
            },
            PST2_NO_SIGNAL_SINGLETON_UUID: {
                "code": "5,6,0,0,0,0,0,0",
                "name": "no stated occupation or condition",
            },
        },
        profile=PST2_V2_PROFILE,
    )


def _pack_blocks(
    blocks: list[tuple[int, ...]],
    *,
    nb_blocks: int = 5,
    block_size: int = 3,
    pad_idx: int = 1,
    has_bos: bool = False,
    bos_idx: int = 2,
    eos_idx: int | None = None,
) -> list[int]:
    seq: list[int] = [bos_idx] if has_bos else []
    for i in range(nb_blocks):
        if i < len(blocks):
            seq.extend(blocks[i])
        else:
            seq.extend([pad_idx] * block_size)
    if eos_idx is not None:
        seq.append(eos_idx)
    return seq


def _tokens_to_onehot_logits(
    rows: list[list[int]],
    vocab_size: int = 20,
) -> list[list[list[float]]]:
    out: list[list[list[float]]] = []
    for row in rows:
        row_logits: list[list[float]] = []
        for tok in row:
            vec = [-5.0] * vocab_size
            vec[tok] = 5.0
            row_logits.append(vec)
        out.append(row_logits)
    return out


class TestStrictExactSetMetricsC2(unittest.TestCase):
    """Verify Package C2 strict canonical set evaluation & token-block accuracy."""

    def test_strict_set_match_core_cases(self):
        # B+A == A+B passes
        ev_reordered = evaluate_code_set_prediction(["B", "A"], ["A", "B"])
        self.assertTrue(ev_reordered.exact_set_match)
        self.assertTrue(ev_reordered.auto_accepted)
        self.assertEqual(ev_reordered.error_type, "exact_match")
        self.assertEqual((ev_reordered.tp, ev_reordered.fp, ev_reordered.fn), (2, 0, 0))
        self.assertTrue(strict_exact_set_match(["B", "A"], ["A", "B"]))

        # A incomplete vs A+B fails as missed_code
        ev_incomplete = evaluate_code_set_prediction(["A"], ["A", "B"])
        self.assertFalse(ev_incomplete.exact_set_match)
        self.assertEqual(ev_incomplete.error_type, "missed_code")
        self.assertTrue(ev_incomplete.is_missed_code)
        self.assertFalse(ev_incomplete.is_count_correct_wrong_code)
        self.assertFalse(ev_incomplete.is_extra_code)
        self.assertEqual(ev_incomplete.missed_codes, ("B",))
        self.assertEqual((ev_incomplete.tp, ev_incomplete.fp, ev_incomplete.fn), (1, 0, 1))

        # A+B+C excessive vs A+B fails as extra_code
        ev_excessive = evaluate_code_set_prediction(["A", "B", "C"], ["A", "B"])
        self.assertFalse(ev_excessive.exact_set_match)
        self.assertEqual(ev_excessive.error_type, "extra_code")
        self.assertTrue(ev_excessive.is_extra_code)
        self.assertFalse(ev_excessive.is_count_correct_wrong_code)
        self.assertEqual(ev_excessive.extra_codes, ("C",))

        # A+A duplicate vs A+B fails, tracks duplicate, disallows auto-acceptance, misses B
        ev_dup_ab = evaluate_code_set_prediction(["A", "A"], ["A", "B"])
        self.assertFalse(ev_dup_ab.exact_set_match)
        self.assertFalse(ev_dup_ab.auto_accepted)
        self.assertTrue(ev_dup_ab.has_duplicates)
        self.assertEqual(ev_dup_ab.duplicate_codes, ("A",))
        self.assertEqual(ev_dup_ab.missed_codes, ("B",))
        self.assertEqual(ev_dup_ab.pred_count, 1)
        self.assertEqual(ev_dup_ab.raw_pred_count, 2)
        self.assertEqual(ev_dup_ab.error_type, "missed_code")
        self.assertTrue(ev_dup_ab.is_missed_code)

        # A+A duplicate vs A fails automatic acceptance and strict exact match
        ev_dup_a = evaluate_code_set_prediction(["A", "A"], ["A"])
        self.assertTrue(ev_dup_a.canonical_set_equal)
        self.assertTrue(ev_dup_a.has_duplicates)
        self.assertFalse(ev_dup_a.auto_accepted)
        self.assertFalse(ev_dup_a.exact_set_match)
        self.assertEqual(ev_dup_a.error_type, "duplicate_output")

    def test_wrong_fifth_code_extra_second_code_and_error_distinction(self):
        # Wrong 5th code fails and is count_correct_wrong_code
        ev_fifth = evaluate_code_set_prediction(
            ["A", "B", "C", "D", "X"],
            ["A", "B", "C", "D", "E"],
        )
        self.assertFalse(ev_fifth.exact_set_match)
        self.assertTrue(ev_fifth.is_count_correct)
        self.assertTrue(ev_fifth.is_count_correct_wrong_code)
        self.assertFalse(ev_fifth.is_missed_code)
        self.assertFalse(ev_fifth.is_extra_code)
        self.assertEqual(ev_fifth.error_type, "count_correct_wrong_code")
        self.assertEqual(ev_fifth.missed_codes, ("E",))
        self.assertEqual(ev_fifth.extra_codes, ("X",))

        # Extra 2nd code on single fails as extra_code & false_multiple_on_single
        ev_extra2 = evaluate_code_set_prediction(["A", "B"], ["A"])
        self.assertFalse(ev_extra2.exact_set_match)
        self.assertTrue(ev_extra2.is_extra_code)
        self.assertTrue(ev_extra2.is_false_multiple_on_single)
        self.assertFalse(ev_extra2.is_count_correct_wrong_code)
        self.assertEqual(ev_extra2.error_type, "extra_code")

        # Count-correct wrong 2nd code vs missed 2nd job
        ev_wrong2 = evaluate_code_set_prediction(["A", "C"], ["A", "B"])
        ev_missed2 = evaluate_code_set_prediction(["A"], ["A", "B"])
        self.assertEqual(ev_wrong2.error_type, "count_correct_wrong_code")
        self.assertTrue(ev_wrong2.is_count_correct_wrong_code)
        self.assertFalse(ev_wrong2.is_missed_code)
        self.assertEqual(ev_missed2.error_type, "missed_code")
        self.assertTrue(ev_missed2.is_missed_code)
        self.assertFalse(ev_missed2.is_count_correct_wrong_code)

    def test_canonicalization_padding_lookup_malformed_and_revalidation(self):
        lookup = _make_sample_lookup()

        # 8-component code right-pads to 9-component machine code; structural pads discarded
        cset = canonicalize_code_set(
            ["1,1,1,0,0,0,0,0", None, "", float("nan"), "nan", "<pad>", "3,5,13,1,4,1,2,7,1"],
            lookup=lookup,
        )
        self.assertTrue(cset.is_clean)
        self.assertEqual(
            cset.ordered_codes,
            ("1,1,1,0,0,0,0,0,0", "3,5,13,1,4,1,2,7,1"),
        )

        # Malformed and unknown entries rejected from automatic acceptance
        bad = canonicalize_code_set(["1,1,1,0,0,0,0,0", "TBD", "9,9,9,0,0,0,0,0"], lookup=lookup)
        self.assertTrue(bad.has_malformed)
        self.assertFalse(bad.is_auto_acceptable)
        self.assertEqual(bad.malformed_entries, ("TBD",))
        self.assertEqual(bad.unknown_codes, ("9,9,9,0,0,0,0,0",))

        # Re-validating an existing CanonicalCodeSet with slot_capacity preserves prior diagnostics
        tok_set = canonicalize_token_block_sequence(
            [5, 1, 5, 1, 1, 1],
            pad_idx=1,
            nb_blocks=2,
            block_size=3,
        )
        self.assertTrue(tok_set.has_malformed)
        self.assertIn("pad_inside_block", tok_set.structural_issues)
        rechecked = canonicalize_code_set(tok_set, slot_capacity=5)
        self.assertTrue(rechecked.has_malformed)
        self.assertEqual(rechecked.malformed_entries, tok_set.malformed_entries)
        self.assertIn("pad_inside_block", rechecked.structural_issues)

    def test_strict_order_invariant_accuracy_token_blocks(self):
        A = (5, 6, 7)
        B = (8, 9, 10)
        C = (11, 12, 13)
        D = (14, 15, 16)
        E = (17, 18, 19)
        X = (17, 18, 5)
        legal = [A, B, C, D, E, X]

        # Row 0: B+A == A+B (exact)
        # Row 1: A+A vs A+B (duplicate, must NOT reuse A; fails exact, 50% token acc)
        # Row 2: A+B vs A (extra 2nd code, fails exact)
        # Row 3: A+B+C+D+X vs A+B+C+D+E (wrong 5th code, fails exact, count_correct_wrong_code)
        # Row 4: pad_inside_block (malformed)
        # Row 5: non-pad after all-pad stop block (malformed)
        # Row 6: padded DDP row (valid_mask=False, must be completely ignored)
        preds = [
            _pack_blocks([B, A]),
            _pack_blocks([A, A]),
            _pack_blocks([A, B]),
            _pack_blocks([A, B, C, D, X]),
            [5, 1, 7] + [1] * 12,
            [5, 6, 7, 1, 1, 1, 8, 9, 10] + [1] * 6,
            _pack_blocks([X]),  # Masked out
        ]
        golds = [
            _pack_blocks([A, B]),
            _pack_blocks([A, B]),
            _pack_blocks([A]),
            _pack_blocks([A, B, C, D, E]),
            _pack_blocks([A]),
            _pack_blocks([A, B]),
            _pack_blocks([A]),  # Masked out
        ]
        valid_mask = [True, True, True, True, True, True, False]

        logits = _tokens_to_onehot_logits(preds, vocab_size=20)
        details = strict_order_invariant_accuracy(
            logits,
            golds,
            pad_idx=1,
            nb_blocks=5,
            block_size=3,
            legal_blocks=legal,
            valid_mask=valid_mask,
            return_details=True,
        )
        self.assertEqual(details.total_valid, 6)
        self.assertEqual(details.exact_matches, 1)  # Only Row 0 passes!
        self.assertAlmostEqual(details.seq_acc, 100.0 / 6.0, places=9)
        self.assertEqual(details.duplicate_count, 1)  # Row 1
        self.assertEqual(details.malformed_count, 2)  # Rows 4 and 5
        self.assertEqual(details.count_correct_wrong_code_count, 1)  # Row 3
        self.assertEqual(details.missed_code_count, 1)  # Row 1 (A+A misses B)
        self.assertEqual(details.extra_code_count, 1)  # Row 2 (extra 2nd code)

        # Verify Row 1 token accuracy is strictly 50% (no candidate block reuse!)
        dup_only = strict_order_invariant_accuracy(
            [preds[1]], [golds[1]], pad_idx=1, nb_blocks=5, block_size=3, return_details=True
        )
        self.assertEqual(dup_only.seq_acc, 0.0)
        self.assertAlmostEqual(dup_only.token_acc, 50.0, places=9)

        # Verify order_invariant_accuracy(..., strict=True) delegates identically
        seq_acc, tok_acc = order_invariant_accuracy(
            logits,
            golds,
            pad_idx=1,
            nb_blocks=5,
            block_size=3,
            strict=True,
            legal_blocks=legal,
            valid_mask=valid_mask,
        )
        self.assertAlmostEqual(seq_acc, details.seq_acc, places=9)
        self.assertAlmostEqual(tok_acc, details.token_acc, places=9)


class TestDistributedMetricAggregationC3(unittest.TestCase):
    """Verify 1-rank vs 4-rank uneven-shard parity, DDP mask, rare lang, and error reduction."""

    def _build_uneven_fixture(self) -> list[EvalRecord]:
        # 23 valid records (prime, uneven across 4 ranks!) covering every metric & stratum.
        return [
            # Core English singles & multis, repeated distinct title "blacksmith" across ranks
            EvalRecord(
                pred_codes=["2,35,4,1,2,0,0,0,0"],
                true_codes=["2,35,4,1,2,0,0,0,0"],
                record_id="r01",
                raw_text="blacksmith",
                lang="en",
                source="census_uk",
                origin="core",
                is_rollup=False,
                title_novelty="seen",
                period="1851",
                gold_signal_label="usable",
                is_status_term=False,
                loss=0.20,
                loss_linear=0.10,
                loss_seq2seq=0.30,
                loss_weight=1.0,
            ),
            EvalRecord(
                pred_codes=["2,35,4,1,2,0,0,0,0"],
                true_codes=["2,35,4,1,2,0,0,0,0"],
                record_id="r02",
                raw_text="blacksmith",
                lang="en",
                source="census_uk",
                origin="core",
                is_rollup=False,
                title_novelty="seen",
                period="1851",
                gold_signal_label="usable",
                is_status_term=False,
                loss=0.40,
                loss_linear=0.20,
                loss_seq2seq=0.60,
                loss_weight=2.0,
            ),
            # Multi-code reordered match (B+A == A+B), with punctuation
            EvalRecord(
                pred_codes=["4,2,1,0,0,0,0,0,0", "1,1,1,0,0,0,0,0,0"],
                true_codes=["1,1,1,0,0,0,0,0,0", "4,2,1,0,0,0,0,0,0"],
                record_id="r03",
                raw_text="farmer, baker",
                lang="en",
                source="census_uk",
                origin="core",
                is_rollup=False,
                title_novelty="unseen",
                period="1881",
                gold_signal_label="usable",
                is_status_term=False,
                loss=0.35,
                loss_linear=0.15,
                loss_seq2seq=0.55,
                loss_weight=1.0,
            ),
            # False multiple on single
            EvalRecord(
                pred_codes=["1,1,1,0,0,0,0,0,0", "4,3,1,0,0,0,0,0,0"],
                true_codes=["1,1,1,0,0,0,0,0,0"],
                record_id="r04",
                raw_text="farmer & gentleman",
                lang="en",
                source="census_uk",
                origin="core",
                is_rollup=True,
                title_novelty="unseen",
                period="1881",
                gold_signal_label="usable",
                is_status_term=True,
                loss=0.80,
                loss_linear=0.50,
                loss_seq2seq=1.10,
                loss_weight=1.0,
            ),
            # Count-correct wrong 2nd code on multi
            EvalRecord(
                pred_codes=["1,1,1,0,0,0,0,0,0", "4,4,1,0,0,0,0,0,0"],
                true_codes=["1,1,1,0,0,0,0,0,0", "4,2,1,0,0,0,0,0,0"],
                record_id="r05",
                raw_text="farmer/baker",
                lang="en",
                source="probate_uk",
                origin="core",
                is_rollup=False,
                title_novelty="unseen",
                period="NA",  # Placeholder period must be excluded from by_source_period!
                gold_signal_label="usable",
                is_status_term=False,
                loss=0.60,
                loss_linear=0.40,
                loss_seq2seq=0.80,
                loss_weight=1.0,
            ),
            # Missed 2nd code on multi
            EvalRecord(
                pred_codes=["1,1,1,0,0,0,0,0,0"],
                true_codes=["1,1,1,0,0,0,0,0,0", "4,2,1,0,0,0,0,0,0"],
                record_id="r06",
                raw_text="farmer and baker",
                lang="en",
                source="probate_uk",
                origin="core",
                is_rollup=False,
                title_novelty="seen",
                period="1851",
                gold_signal_label="usable",
                is_status_term=False,
                loss=0.90,
                loss_linear=0.45,
                loss_seq2seq=1.35,
                loss_weight=1.5,
            ),
            # Duplicate raw output
            EvalRecord(
                pred_codes=["4,2,1,0,0,0,0,0,0", "4,2,1,0,0,0,0,0,0"],
                true_codes=["4,2,1,0,0,0,0,0,0", "4,3,1,0,0,0,0,0,0"],
                record_id="r07",
                raw_text="baker clerk",
                lang="en",
                source="probate_uk",
                origin="core",
                is_rollup=False,
                title_novelty="unseen",
                period="1851",
                gold_signal_label="usable",
                is_status_term=False,
                loss=1.20,
                loss_weight=1.0,
            ),
            # Malformed output
            EvalRecord(
                pred_codes=["TBD"],
                true_codes=["4,3,1,0,0,0,0,0,0"],
                record_id="r08",
                raw_text="clerk",
                lang="en",
                source="census_uk",
                origin="core",
                is_rollup=False,
                title_novelty="seen",
                period="1851",
                gold_signal_label="usable",
                is_status_term=False,
                loss=1.50,
                loss_weight=1.0,
            ),
            # Lookup failure on eligible row
            EvalRecord(
                pred_codes=["4,3,1,0,0,0,0,0,0"],
                true_codes=["4,3,1,0,0,0,0,0,0"],
                record_id="r09",
                raw_text="head clerk",
                lang="en",
                source="census_uk",
                origin="core",
                lookup_failed=True,
                routed_for_review=True,
                period="1851",
                gold_signal_label="usable",
                is_status_term=False,
                loss=0.30,
                loss_weight=1.0,
            ),
            # Inherited French translations
            EvalRecord(
                pred_codes=["2,35,4,1,2,0,0,0,0"],
                true_codes=["2,35,4,1,2,0,0,0,0"],
                record_id="r10",
                raw_text="forgeron",
                lang="fr",
                source="translations_fr",
                origin="inherited_translation",
                is_rollup=False,
                title_novelty="seen",
                gold_signal_label="usable",
                is_status_term=False,
                loss=0.25,
                loss_weight=1.0,
            ),
            EvalRecord(
                pred_codes=["4,4,1,0,0,0,0,0,0"],
                true_codes=["4,2,1,0,0,0,0,0,0"],
                record_id="r11",
                raw_text="boulanger",
                lang="fr",
                source="translations_fr",
                origin="inherited_translation",
                is_rollup=True,
                title_novelty="unseen",
                gold_signal_label="usable",
                is_status_term=False,
                loss=0.75,
                loss_weight=1.0,
            ),
            # Rare language "ja" ONLY placed on Rank 2 in 4-rank split!
            EvalRecord(
                pred_codes=["3,5,13,1,4,1,2,7,1"],
                true_codes=["3,5,13,1,4,1,2,7,1"],
                record_id="r12",
                raw_text="酒商",
                lang="ja",
                source="jp_guild",
                origin="core",
                is_rare_label=True,
                is_rollup=False,
                title_novelty="unseen",
                period="1890",
                gold_signal_label="usable",
                is_status_term=False,
                loss=0.18,
                loss_weight=1.0,
            ),
            EvalRecord(
                pred_codes=["1,1,1,0,0,0,0,0,0"],
                true_codes=["1,1,1,0,0,0,0,0,0"],
                record_id="r13",
                raw_text="農",
                lang="ja",
                source="jp_guild",
                origin="core",
                is_rare_label=False,
                is_rollup=False,
                title_novelty="seen",
                period="1890",
                gold_signal_label="usable",
                is_status_term=False,
                loss=0.12,
                loss_weight=1.0,
            ),
            # Repeated title "blacksmith" placed on a DIFFERENT rank than r01/r02!
            EvalRecord(
                pred_codes=["4,4,1,0,0,0,0,0,0"],
                true_codes=["2,35,4,1,2,0,0,0,0"],
                record_id="r14",
                raw_text="blacksmith",
                lang="en",
                source="census_uk",
                origin="core",
                is_rollup=False,
                title_novelty="seen",
                period="1881",
                gold_signal_label="usable",
                is_status_term=False,
                loss=0.95,
                loss_weight=1.0,
            ),
            # Overflow row (>5 true codes)
            EvalRecord(
                pred_codes=["1,1,1,0,0,0,0,0,0", "1,1,2,0,0,0,0,0,0"],
                true_codes=[
                    "1,1,1,0,0,0,0,0,0",
                    "1,1,2,0,0,0,0,0,0",
                    "2,35,4,1,2,0,0,0,0",
                    "3,5,13,1,4,1,2,7,1",
                    "4,2,1,0,0,0,0,0,0",
                    "4,3,1,0,0,0,0,0,0",
                ],
                record_id="r15",
                raw_text="many trades",
                lang="en",
                source="census_uk",
                origin="core",
                row_status=DISPOSITION_OVERFLOW,
                is_overflow=True,
                gold_signal_label="usable",
                loss=1.00,
                loss_weight=1.0,
            ),
            # Routed missing
            EvalRecord(
                pred_codes=[],
                true_codes=[],
                record_id="r16",
                raw_text="   ",
                lang="en",
                source="census_uk",
                origin="core",
                row_status=DISPOSITION_ROUTED_MISSING,
                input_status="missing",
                route="rule_missing",
                gold_signal_label="missing",
            ),
            # Routed needs_context
            EvalRecord(
                pred_codes=[],
                true_codes=[],
                record_id="r17",
                raw_text="do.",
                lang="en",
                source="census_uk",
                origin="core",
                row_status=DISPOSITION_ROUTED_NEEDS_CONTEXT,
                input_status="needs_context",
                route="rule_needs_context",
                routed_for_review=True,
                gold_signal_label="needs_context",
            ),
            # Routed no_signal (correctly caught, empty codes)
            EvalRecord(
                pred_codes=[],
                true_codes=[],
                record_id="r18",
                raw_text="12345",
                lang="en",
                source="census_uk",
                origin="core",
                row_status=DISPOSITION_ROUTED_NO_SIGNAL,
                input_status="no_signal",
                route="rule_digits_only",
                gold_signal_label="no_signal",
                noise_family="digits_only",
            ),
            # Routed no_signal with singleton emitted (correctly caught)
            EvalRecord(
                pred_codes=["5,6,0,0,0,0,0,0,0"],
                true_codes=[],
                record_id="r19",
                raw_text="***",
                lang="en",
                source="census_uk",
                origin="core",
                row_status=DISPOSITION_ROUTED_NO_SIGNAL,
                input_status="no_signal",
                route="rule_punctuation_only",
                emitted_no_signal_singleton=True,
                gold_signal_label="no_signal",
                noise_family="punctuation_only",
            ),
            # Junk erroneously assigned a job on decode route
            EvalRecord(
                pred_codes=["4,2,1,0,0,0,0,0,0"],
                true_codes=[],
                record_id="r20",
                raw_text="xqzvbl",
                lang="de",
                source="ocr_de",
                origin="core",
                route="decode",
                gold_signal_label="no_signal",
                pred_signal_decision="decode",
                noise_family="gibberish_latin",
            ),
            # Learned abstention (false rejection of a usable short title)
            EvalRecord(
                pred_codes=[],
                true_codes=["4,4,1,0,0,0,0,0,0"],
                record_id="r21",
                raw_text="M.D.",
                lang="en",
                source="census_uk",
                origin="core",
                row_status=DISPOSITION_ABSTAINED,
                abstained=True,
                route="model_auto_reject",
                gold_signal_label="usable",
                pred_signal_decision="auto_reject",
                is_short_title=True,
            ),
            # Routed needs_review (mixed symbol)
            EvalRecord(
                pred_codes=[],
                true_codes=[],
                record_id="r22",
                raw_text="£5",
                lang="en",
                source="census_uk",
                origin="core",
                row_status=DISPOSITION_ROUTED_REVIEW,
                input_status="needs_review",
                route="rule_review_mixed_non_letter_symbols",
                routed_for_review=True,
                gold_signal_label="no_signal",
                noise_family="mixed_symbols",
            ),
            # Stress-test synthetic negative (must stay separate from real N4 stats!)
            EvalRecord(
                pred_codes=[],
                true_codes=[],
                record_id="r23",
                raw_text="zzzqwx",
                lang="de",
                source="synthetic_stress",
                origin="core",
                row_status=DISPOSITION_ABSTAINED,
                abstained=True,
                route="model_auto_reject",
                gold_signal_label="no_signal",
                pred_signal_decision="auto_reject",
                noise_family="heldout_gen_v1",
                is_stress_test=True,
            ),
        ]

    def test_1_rank_vs_4_rank_uneven_shard_with_ddp_padding_and_rare_lang(self):
        records = self._build_uneven_fixture()
        known_langs = ["de", "en", "fr", "ja", "ru"]  # "ru" has zero support everywhere
        rare_codes = ["3,5,13,1,4,1,2,7,1"]

        # 1-rank reference (no padding)
        single = DistributedMetricAccumulator(
            known_languages=known_langs,
            rare_codes=rare_codes,
            slot_capacity=5,
        )
        single.update_records(records)
        single.record_error("simulated_warning_rank2", rank=2, context={"batch": 1})
        ref = single.compute()

        # 4-rank uneven shards:
        # Rank 0: 7 valid + 1 DDP padded copy (valid=False)
        # Rank 1: 4 valid + 2 DDP padded copies (valid=False)
        # Rank 2: 5 valid (includes ALL "ja" records r12, r13!) + 1 DDP padded copy
        # Rank 3: 7 valid + 1 DDP padded copy (includes r14 "blacksmith" split from Rank 0!)
        shards = [
            records[0:7],    # 7
            records[7:11],   # 4
            records[11:16],  # 5 (contains r12, r13 -> ONLY rank with "ja"!)
            records[16:23],  # 7 (contains r14? Wait: r14 is index 13 -> on Rank 2; r01/r02 on Rank 0)
        ]
        # Verify "ja" only appears on Rank 2!
        for r_idx, shard in enumerate(shards):
            langs_on_rank = {rec.lang for rec in shard}
            if r_idx == 2:
                self.assertIn("ja", langs_on_rank)
            else:
                self.assertNotIn("ja", langs_on_rank)

        serialized_rank_states: list[dict] = []
        for r_idx, shard in enumerate(shards):
            # Rank 2 does not even need "ru" passed if another rank has it, but pass common keys.
            acc = DistributedMetricAccumulator(
                known_languages=known_langs,
                rare_codes=rare_codes,
                slot_capacity=5,
            )
            padded_copies = [records[0], records[2]] if r_idx == 1 else [records[0]]
            batch = list(shard) + padded_copies
            mask = [True] * len(shard) + [False] * len(padded_copies)
            ingested = acc.update_records(batch, valid_mask=mask)
            self.assertEqual(ingested, len(shard))
            if r_idx == 2:
                acc.record_error("simulated_warning_rank2", rank=2, context={"batch": 1})
            # JSON round-trip to guarantee pure-Python rank serialization fidelity
            state_json = json.dumps(acc.to_state_dict(), sort_keys=True)
            serialized_rank_states.append(json.loads(state_json))

        merged = DistributedMetricAccumulator.merge_states(serialized_rank_states)
        dist_report = merged.compute()

        self.assertEqual(ref["ignored_padded_rows"], 0)
        self.assertEqual(dist_report["ignored_padded_rows"], 5)

        # Common ordered language keys including absent "ru" (0 support) and 1-rank "ja" (2 support)
        self.assertEqual(ref["ordered_languages"], ["de", "en", "fr", "ja", "ru"])
        self.assertEqual(dist_report["ordered_languages"], ["de", "en", "fr", "ja", "ru"])
        self.assertEqual(dist_report["by_lang"]["ru"]["support"], 0)
        self.assertEqual(dist_report["by_lang"]["ja"]["support"], 2)

        # Exact integer count parity
        self.assertEqual(dist_report["overall"]["counts"], ref["overall"]["counts"])
        self.assertEqual(dist_report["overall"]["dispositions"], ref["overall"]["dispositions"])
        self.assertEqual(dist_report["overall"]["count_confusion"], ref["overall"]["count_confusion"])
        self.assertEqual(dist_report["overall"]["error_breakdown"], ref["overall"]["error_breakdown"])
        self.assertEqual(dist_report["errors"], ref["errors"])
        self.assertEqual(dist_report["failure_count"], 1)

        # Exact numeric parity across every float metric
        for key in (
            "exact_set_match",
            "exact_set_match_end_to_end",
            "micro_precision",
            "micro_recall",
            "micro_f1",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "macro_f1_gold_codes",
            "false_multiple_rate_on_singles",
            "multiple_detection_recall",
            "multi_full_recovery_rate",
            "duplicate_output_rate",
            "malformed_output_rate",
            "review_rate",
            "lookup_failure_rate",
        ):
            self.assertAlmostEqual(
                dist_report["overall"][key],
                ref["overall"][key],
                places=12,
                msg=f"Overall mismatch for {key}",
            )

        # Weighted loss parity
        self.assertEqual(set(dist_report["losses"].keys()), set(ref["losses"].keys()))
        for loss_name in ref["losses"]:
            self.assertAlmostEqual(
                dist_report["losses"][loss_name],
                ref["losses"][loss_name],
                places=12,
                msg=f"Loss mismatch for {loss_name}",
            )

        # Per-language parity (including rare 1-rank "ja" and zero-support "ru")
        for lang in ref["ordered_languages"]:
            self.assertEqual(dist_report["by_lang"][lang]["counts"], ref["by_lang"][lang]["counts"])
            self.assertAlmostEqual(
                dist_report["by_lang"][lang]["exact_set_match"],
                ref["by_lang"][lang]["exact_set_match"],
                places=12,
            )
            self.assertAlmostEqual(
                dist_report["by_lang"][lang]["micro_f1"],
                ref["by_lang"][lang]["micro_f1"],
                places=12,
            )
            self.assertAlmostEqual(
                dist_report["by_lang"][lang]["macro_f1"],
                ref["by_lang"][lang]["macro_f1"],
                places=12,
            )

        # Distinct-title parity even though "blacksmith" was split across Rank 0 and Rank 2!
        self.assertEqual(
            dist_report["distinct_title"]["num_distinct_titles"],
            ref["distinct_title"]["num_distinct_titles"],
        )
        self.assertAlmostEqual(
            dist_report["distinct_title"]["exact_set_match"],
            ref["distinct_title"]["exact_set_match"],
            places=12,
        )
        self.assertAlmostEqual(
            dist_report["distinct_title"]["micro_f1"],
            ref["distinct_title"]["micro_f1"],
            places=12,
        )

        # Aggregate occupation share error parity (overall, by_source, by_source_period)
        self.assertEqual(
            set(dist_report["aggregate_share_error"]["by_source_period"].keys()),
            set(ref["aggregate_share_error"]["by_source_period"].keys()),
        )
        # Ensure placeholder "NA" period was excluded
        for sp_key in dist_report["aggregate_share_error"]["by_source_period"]:
            self.assertFalse(sp_key.endswith("|NA"))
        for scope in ("overall",):
            for metric_k in ("l1_error", "tvd", "max_abs_error"):
                self.assertAlmostEqual(
                    dist_report["aggregate_share_error"][scope][metric_k],
                    ref["aggregate_share_error"][scope][metric_k],
                    places=12,
                )
        for src in ref["aggregate_share_error"]["by_source"]:
            for metric_k in ("l1_error", "tvd", "max_abs_error"):
                self.assertAlmostEqual(
                    dist_report["aggregate_share_error"]["by_source"][src][metric_k],
                    ref["aggregate_share_error"]["by_source"][src][metric_k],
                    places=12,
                )

        # N4 real vs stress parity
        self.assertEqual(
            dist_report["n4_no_signal"]["real_data"]["overall"]["counts"],
            ref["n4_no_signal"]["real_data"]["overall"]["counts"],
        )
        self.assertEqual(
            dist_report["n4_no_signal"]["stress_test"]["overall"]["counts"],
            ref["n4_no_signal"]["stress_test"]["overall"]["counts"],
        )

    def test_simulated_torch_distributed_gather_and_error_reduction(self):
        # Verify reduce_distributed & check_distributed_errors gather non-zero rank state/errors
        r0 = DistributedMetricAccumulator(known_languages=["en", "ja"])
        r0.update(EvalRecord(pred_codes=["A"], true_codes=["A"], lang="en", raw_text="smith"))

        r1 = DistributedMetricAccumulator(known_languages=["en", "ja"])
        r1.update(EvalRecord(pred_codes=["B"], true_codes=["B"], lang="ja", raw_text="農"))
        r1.record_error("rank1_decode_timeout", rank=1)

        rank_states = [r0.to_state_dict(), r1.to_state_dict()]

        class _FakeDist:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def is_initialized():
                return True

            @staticmethod
            def get_world_size(group=None):
                return 2

            @staticmethod
            def all_gather_object(out_list, obj, group=None):
                for idx, st in enumerate(rank_states):
                    out_list[idx] = st

        with mock.patch("histocc.eval_metrics.dist", _FakeDist):
            reduced = r0.reduce_distributed()
            rep = reduced.compute()
            self.assertEqual(rep["overall"]["support"], 2)
            self.assertEqual(rep["by_lang"]["en"]["support"], 1)
            self.assertEqual(rep["by_lang"]["ja"]["support"], 1)
            self.assertEqual(rep["failure_count"], 1)
            self.assertEqual(rep["errors"][0]["rank"], 1)

        # check_distributed_errors gathers rank 1 errors even when rank 0 had none
        err_chunks = [[], [{"rank": 1, "message": "rank1_oom"}]]

        class _FakeDistErr(_FakeDist):
            @staticmethod
            def all_gather_object(out_list, obj, group=None):
                for idx, chunk in enumerate(err_chunks):
                    out_list[idx] = chunk

        with mock.patch("histocc.eval_metrics.dist", _FakeDistErr):
            all_errs = check_distributed_errors([], rank=0)
            self.assertEqual(len(all_errs), 1)
            self.assertEqual(all_errs[0]["rank"], 1)
            self.assertEqual(all_errs[0]["message"], "rank1_oom")

        # Pure-Python single-rank all_reduce_language_metric_tensors fills zeros for absent langs
        lang_out = all_reduce_language_metric_tensors(
            {"en": {"count": 5, "exact_matches": 4}},
            ordered_languages=["de", "en", "ja"],
            metric_fields=("count", "exact_matches"),
        )
        self.assertEqual(list(lang_out.keys()), ["de", "en", "ja"])
        self.assertEqual(lang_out["de"], {"count": 0.0, "exact_matches": 0.0})
        self.assertEqual(lang_out["en"], {"count": 5.0, "exact_matches": 4.0})
        self.assertEqual(lang_out["ja"], {"count": 0.0, "exact_matches": 0.0})


class TestDisaggregatedAndDenominatorsC4(unittest.TestCase):
    """Verify origin separation, row-weighted vs distinct-title, denominators, and share error."""

    def test_core_vs_inherited_translation_separation(self):
        acc = DistributedMetricAccumulator()
        # 2 core rows (100% accurate), 2 inherited translations (0% accurate)
        acc.update(EvalRecord(pred_codes=["A"], true_codes=["A"], lang="en", origin="core", raw_text="smith"))
        acc.update(EvalRecord(pred_codes=["B"], true_codes=["B"], lang="en", origin="human_core", raw_text="baker"))
        acc.update(EvalRecord(pred_codes=["X"], true_codes=["A"], lang="fr", origin="translation", raw_text="forgeron"))
        acc.update(EvalRecord(pred_codes=["Y"], true_codes=["B"], lang="de", origin="inherited_translation", raw_text="bäcker"))

        rep = acc.compute()
        self.assertTrue(rep["origin_separation"]["has_mixed_origins"])
        self.assertEqual(rep["origin_separation"]["core_human"]["support"], 2)
        self.assertAlmostEqual(rep["origin_separation"]["core_human"]["exact_set_match"], 1.0)
        self.assertEqual(rep["origin_separation"]["inherited_translation"]["support"], 2)
        self.assertAlmostEqual(rep["origin_separation"]["inherited_translation"]["exact_set_match"], 0.0)
        self.assertIn("core", rep["by_origin"])
        self.assertIn("inherited_translation", rep["by_origin"])

    def test_row_weighted_vs_distinct_title_metrics(self):
        acc = DistributedMetricAccumulator(seen_titles=[("en", "farmer")])
        # 10 repeated rows of easy "farmer" (100% exact) + 2 distinct hard titles (0% exact)
        for i in range(10):
            acc.update(
                EvalRecord(
                    pred_codes=["A"],
                    true_codes=["A"],
                    record_id=f"f{i}",
                    raw_text="farmer",
                    lang="en",
                    source="census",
                    origin="core",
                )
            )
        acc.update(
            EvalRecord(
                pred_codes=["X"],
                true_codes=["B"],
                record_id="h1",
                raw_text="wheelwright & cooper",
                lang="en",
                source="census",
                origin="core",
            )
        )
        acc.update(
            EvalRecord(
                pred_codes=["Y"],
                true_codes=["C"],
                record_id="h2",
                raw_text="cordwainer",
                lang="en",
                source="census",
                origin="core",
            )
        )

        rep = acc.compute()
        # Row-weighted: 10 / 12
        self.assertAlmostEqual(rep["row_weighted"]["exact_set_match"], 10.0 / 12.0, places=9)
        # Distinct titles: 3 unique titles, 1/3 exact
        self.assertEqual(rep["distinct_title"]["num_distinct_titles"], 3)
        self.assertAlmostEqual(rep["distinct_title"]["exact_set_match"], 1.0 / 3.0, places=9)
        # Auto title novelty via seen_titles
        self.assertEqual(rep["by_title_novelty"]["seen"]["support"], 10)
        self.assertEqual(rep["by_title_novelty"]["unseen"]["support"], 2)
        # Auto punctuation disaggregation
        self.assertEqual(rep["by_has_punctuation"]["with_punctuation"]["support"], 1)
        self.assertEqual(rep["by_has_punctuation"]["without_punctuation"]["support"], 11)

    def test_gate_distinguishes_detection_recovery_and_routing(self):
        acc = DistributedMetricAccumulator(slot_capacity=5, known_languages=["cy", "en"])
        for pred, gold, status in [(["A", "B"], ["A"], "eligible"),
                                   (["A", "B"], ["A", "B"], "eligible"),
                                   (["A", "C"], ["A", "B"], "eligible"),
                                   (["A"], ["A", "B"], "eligible"),
                                   ([], ["A", "B"], DISPOSITION_ROUTED_NO_SIGNAL)]:
            acc.update(EvalRecord(pred_codes=pred, true_codes=gold, lang="en", row_status=status))
        metrics = acc.compute()
        gate = metrics["overall"]["gate"]
        self.assertEqual(gate["double"], 4)
        self.assertEqual(gate["double_recall"], .5)
        self.assertEqual(gate["pair_exact"], .25)
        self.assertEqual(gate["pair_to_single"], .25)
        self.assertEqual(gate["code_recall"], .5)
        self.assertEqual(gate["false_multiple"], 1.)
        self.assertIsNone(metrics["by_lang"]["cy"]["gate"]["recall"])

    def test_end_to_end_vs_eligible_denominators_and_aggregate_share_error(self):
        acc = DistributedMetricAccumulator(slot_capacity=5)
        # 2 eligible rows (both exact -> eligible accuracy = 1.0)
        acc.update(EvalRecord(pred_codes=["A"], true_codes=["A"], source="s1", period="1851", raw_text="a1"))
        acc.update(EvalRecord(pred_codes=["A"], true_codes=["A"], source="s1", period="1851", raw_text="a2"))
        # 1 unresolved overflow row (6 true codes, predicted 2 -> NOT exact, NOT eligible)
        acc.update(
            EvalRecord(
                pred_codes=["A", "B"],
                true_codes=["A", "B", "C", "D", "E", "F"],
                source="s1",
                period="1851",
                raw_text="overflow",
            )
        )
        # 1 routed no_signal matching gold_signal_label="no_signal" -> counts in E2E match, not eligible
        acc.update(
            EvalRecord(
                pred_codes=[],
                true_codes=[],
                source="s1",
                period="1851",
                raw_text="1234",
                row_status=DISPOSITION_ROUTED_NO_SIGNAL,
                input_status="no_signal",
                gold_signal_label="no_signal",
            )
        )
        # 1 abstained false rejection on usable text -> fails E2E, not eligible
        acc.update(
            EvalRecord(
                pred_codes=[],
                true_codes=["B"],
                source="s1",
                period="1851",
                raw_text="M.D.",
                row_status=DISPOSITION_ABSTAINED,
                abstained=True,
                gold_signal_label="usable",
            )
        )
        # 1 quarantined row
        acc.update(
            EvalRecord(
                pred_codes=[],
                true_codes=["B"],
                source="s1",
                period="NA",
                raw_text="bad_gold",
                row_status=DISPOSITION_QUARANTINED,
            )
        )

        rep = acc.compute()
        ov = rep["overall"]
        self.assertEqual(ov["support"], 6)
        self.assertEqual(ov["eligible_support"], 2)
        self.assertEqual(sum(ov["dispositions"].values()), ov["support"])
        self.assertEqual(ov["dispositions"]["eligible"], 2)
        self.assertEqual(ov["dispositions"]["overflow"], 1)
        self.assertEqual(ov["dispositions"]["routed_no_signal"], 1)
        self.assertEqual(ov["dispositions"]["abstained"], 1)
        self.assertEqual(ov["dispositions"]["quarantined"], 1)
        # Eligible accuracy: 2 / 2 = 1.0; E2E accuracy: 3 / 6 = 0.5 (2 eligible + 1 correct no_signal)
        self.assertAlmostEqual(ov["exact_set_match"], 1.0, places=9)
        self.assertAlmostEqual(ov["exact_set_match_end_to_end"], 0.5, places=9)

        # Aggregate share error check on clean second source
        acc2 = DistributedMetricAccumulator()
        # True shares: A=2/4=0.5, B=2/4=0.5. Pred shares: A=3/4=0.75, B=1/4=0.25.
        # L1 = |0.75-0.5| + |0.25-0.5| = 0.5, TVD = 0.25, max_abs = 0.25.
        acc2.update(EvalRecord(pred_codes=["A"], true_codes=["A"], source="s2", period="1861", raw_text="x1"))
        acc2.update(EvalRecord(pred_codes=["A"], true_codes=["A"], source="s2", period="1861", raw_text="x2"))
        acc2.update(EvalRecord(pred_codes=["A"], true_codes=["B"], source="s2", period="1861", raw_text="x3"))
        acc2.update(EvalRecord(pred_codes=["B"], true_codes=["B"], source="s2", period="1861", raw_text="x4"))
        s_err = acc2.compute()["aggregate_share_error"]["by_source_period"]["s2|1861"]
        self.assertAlmostEqual(s_err["l1_error"], 0.5, places=9)
        self.assertAlmostEqual(s_err["tvd"], 0.25, places=9)
        self.assertAlmostEqual(s_err["max_abs_error"], 0.25, places=9)


class TestN4MetricsWilsonCIsAndBudgetGate(unittest.TestCase):
    """Verify N4 Wilson confidence intervals, budget gating, and all 7 strata."""

    def test_wilson_confidence_interval_and_budget_gate(self):
        # Zero evidence -> upper bound 1.0 (never passes risk gate by accident)
        ci0 = wilson_confidence_interval(0, 0, confidence=0.95)
        self.assertEqual(ci0.rate, 0.0)
        self.assertEqual(ci0.lower, 0.0)
        self.assertEqual(ci0.upper, 1.0)

        # 0 / 100 at 95%: upper = z^2 / (100 + z^2) ~= 0.03699 > 0.005 -> review_only
        ci100 = wilson_confidence_interval(0, 100, confidence=0.95)
        z = ci100.z
        expected_upper_100 = (z * z) / (100.0 + z * z)
        self.assertAlmostEqual(ci100.upper, expected_upper_100, places=9)
        self.assertEqual(ci100.lower, 0.0)

        gate_100 = check_n4_false_rejection_budget(
            0, 100, max_false_rejection_rate=0.005, min_usable_support=100
        )
        self.assertFalse(gate_100.passed)
        self.assertEqual(gate_100.recommended_mode, "review_only")
        self.assertEqual(gate_100.reasons, ("upper_ci_exceeds_budget",))

        # Sparse evidence (0 / 50 < min_usable_support=100) -> both reasons
        gate_sparse = check_n4_false_rejection_budget(
            0, 50, max_false_rejection_rate=0.005, min_usable_support=100
        )
        self.assertFalse(gate_sparse.passed)
        self.assertIn("sparse_evidence", gate_sparse.reasons)
        self.assertIn("upper_ci_exceeds_budget", gate_sparse.reasons)

        # 0 / 1000 at 95%: upper ~= 0.003827 <= 0.005 and 1000 >= 100 -> active_auto_reject!
        gate_pass = check_n4_false_rejection_budget(
            0, 1000, max_false_rejection_rate=0.005, min_usable_support=100
        )
        self.assertTrue(gate_pass.passed)
        self.assertEqual(gate_pass.recommended_mode, "active_auto_reject")
        self.assertEqual(gate_pass.reasons, ())
        self.assertLess(gate_pass.false_rejection_ci.upper, 0.005)

        # 10 / 1000 (1% observed rate) -> fails 0.5% budget
        gate_fail = check_n4_false_rejection_budget(
            10, 1000, max_false_rejection_rate=0.005, min_usable_support=100
        )
        self.assertFalse(gate_fail.passed)
        self.assertEqual(gate_fail.recommended_mode, "review_only")

    def test_n4_all_seven_strata_and_real_vs_stress_separation(self):
        acc = DistributedMetricAccumulator(
            n4_confidence=0.95,
            n4_max_false_rejection_rate=0.01,
            n4_min_usable_support=5,
        )
        # 5 usable real rows across Latin, Cyrillic, Han, Japanese scripts (0 false rejects)
        usable_specs = [
            ("en", "uk", "smith", False, "non_status"),
            ("ru", "ru_src", "кузнец", False, "non_status"),
            ("zh", "zh_src", "農", True, "non_status"),
            ("ja", "jp_src", "大工さん", True, "non_status"),
            ("en", "uk", "retired", False, "status_term"),
        ]
        for idx, (lang, src, txt, is_short, st) in enumerate(usable_specs):
            acc.update(
                EvalRecord(
                    pred_codes=["A"],
                    true_codes=["A"],
                    record_id=f"u{idx}",
                    raw_text=txt,
                    lang=lang,
                    source=src,
                    route="decode",
                    gold_signal_label="usable",
                    pred_signal_decision="decode",
                    is_short_title=is_short,
                    status_label=st,
                )
            )
        # 2 real no-signal rows: 1 caught by rule, 1 erroneously assigned a job
        acc.update(
            EvalRecord(
                pred_codes=[],
                true_codes=[],
                record_id="n1",
                raw_text="9999",
                lang="en",
                source="uk",
                row_status=DISPOSITION_ROUTED_NO_SIGNAL,
                input_status="no_signal",
                route="rule_digits_only",
                gold_signal_label="no_signal",
                noise_family="digits_only",
            )
        )
        acc.update(
            EvalRecord(
                pred_codes=["A"],
                true_codes=[],
                record_id="n2",
                raw_text="qxzbl",
                lang="en",
                source="uk",
                route="decode",
                gold_signal_label="no_signal",
                pred_signal_decision="decode",
                noise_family="gibberish_latin",
            )
        )
        # 1 synthetic stress-test row (must NOT pollute real_data!)
        acc.update(
            EvalRecord(
                pred_codes=[],
                true_codes=[],
                record_id="s1",
                raw_text="zzqqxx",
                lang="en",
                source="stress",
                row_status=DISPOSITION_ABSTAINED,
                abstained=True,
                route="model_auto_reject",
                gold_signal_label="no_signal",
                pred_signal_decision="auto_reject",
                noise_family="heldout_gen",
                is_stress_test=True,
            )
        )

        rep = acc.compute()["n4_no_signal"]
        real = rep["real_data"]
        stress = rep["stress_test"]

        self.assertEqual(real["overall"]["counts"]["total_rows"], 7)
        self.assertEqual(stress["overall"]["counts"]["total_rows"], 1)
        self.assertAlmostEqual(real["overall"]["junk_assigned_job_rate"]["rate"], 0.5, places=9)
        self.assertAlmostEqual(real["overall"]["no_signal_precision"]["rate"], 1.0, places=9)
        self.assertAlmostEqual(real["overall"]["no_signal_recall"]["rate"], 0.5, places=9)
        self.assertAlmostEqual(real["overall"]["false_rejection_rate"]["rate"], 0.0, places=9)
        # Upper CI of 0/5 is high (>0.01), so gate must stay review_only!
        self.assertFalse(real["overall"]["false_rejection_budget_gate"]["passed"])
        self.assertEqual(
            real["overall"]["false_rejection_budget_gate"]["recommended_mode"],
            "review_only",
        )

        # Verify all 7 required strata exist and are populated
        for stratum_key in (
            "by_route",
            "by_lang",
            "by_source",
            "by_script",
            "by_short_title",
            "by_status",
            "by_noise_family",
        ):
            self.assertIn(stratum_key, real)
            self.assertGreater(len(real[stratum_key]), 0, msg=f"Empty stratum {stratum_key}")

        self.assertIn("Cyrillic", real["by_script"])
        self.assertIn("Han", real["by_script"])
        self.assertIn("Japanese", real["by_script"])
        self.assertIn("Latin", real["by_script"])
        self.assertIn("status_term", real["by_status"])
        self.assertEqual(detect_script_family("кузнец"), "Cyrillic")


class TestEvaluationRunnerFreeDecodingAndFlatHeadC1(unittest.TestCase):
    """Verify C1 free-decoding integration with ConstrainedSetDecoder, no_signal, flat head, & panel."""

    def test_free_decoding_with_real_constrained_set_decoder_and_no_signal(self):
        lookup = _make_sample_lookup()
        # 5 canonical 9-component codes (including 2 sharing prefix (5,5,...) and 1 depth-9 code!)
        code_a = "1,1,1,0,0,0,0,0,0"      # farmer
        code_b = "1,1,2,0,0,0,0,0,0"      # dairy farmer (shares prefix with code_a!)
        code_c = "2,35,4,1,2,0,0,0,0"     # blacksmith
        code_d = "3,5,13,1,4,1,2,7,1"     # wine agent (depth-9)
        code_e = "4,2,1,0,0,0,0,0,0"      # baker
        singleton_code = "5,6,0,0,0,0,0,0,0"

        # Token blocks (block_size=3, vocab_size=16, pad_idx=1, bos_idx=2, eos_idx=3)
        block_map = {
            code_a: (5, 5, 6),
            code_b: (5, 5, 7),  # Shares prefix (5, 5) with code_a!
            code_c: (6, 8, 9),
            code_d: (7, 10, 11),
            code_e: (8, 12, 13),
        }
        table = CompiledPrefixTable.from_token_blocks(
            list(block_map.values()),
            block_size=3,
            vocab_size=16,
            pad_idx=1,
            bos_idx=2,
            eos_idx=3,
            code_strings=list(block_map.keys()),
        )
        decoder = ConstrainedSetDecoder(table, slot_capacity=5)

        # Free-text policy with singleton emission enabled + ditto mark routing
        policy = make_free_text_policy(
            name="test_free_text",
            emit_singleton_on_no_signal=True,
            ditto_marks=("do.",),
        )

        # Batch contains:
        # 0: usable multi-code with shared prefix ("farmer, dairy farmer") -> pred [code_a, code_b]
        # 1: usable hard positive ("PRIVATE 1/16 REGIMENT") -> pred [code_d] (depth-9)
        # 2: missing ("   ") -> skips encoder!
        # 3: ditto ("do.") -> needs_context, skips encoder!
        # 4: digits-only ("12345") -> no_signal with singleton, skips encoder!
        # 5: mixed symbols ("£5") -> needs_review, skips encoder!
        # 6: padded DDP row (valid_mask=False) -> skipped completely!
        desired_plans_by_text = {
            "farmer, dairy farmer": [block_map[code_b], block_map[code_a]],  # Reordered B+A!
            "PRIVATE 1/16 REGIMENT": [block_map[code_d]],
        }

        gold_keys_seen_by_decoder: list[str] = []
        texts_seen_by_decoder: list[str] = []

        def step_logits_fn_factory(sanitized_batch):
            # CRITICAL C1 invariant: gold labels MUST be stripped before decoding!
            for forbidden in (
                "true_codes",
                "gold_codes",
                "targets_seq2seq",
                "targets_linear",
                "true_is_no_signal",
                "gold_signal_label",
            ):
                if forbidden in sanitized_batch:
                    gold_keys_seen_by_decoder.append(forbidden)
            sub_texts = list(sanitized_batch["raw_text"])
            texts_seen_by_decoder.extend(sub_texts)

            def _step(active_prefix_seq, active_row_indices):
                cur_len = active_prefix_seq.shape[1]
                pos = cur_len - 1
                blk_idx = pos // 3
                pos_in_blk = pos % 3
                logits = np.full((len(active_row_indices), 16), -10.0, dtype=np.float64)
                for local_i, r_i in enumerate(active_row_indices):
                    plan = desired_plans_by_text[sub_texts[r_i]]
                    if blk_idx < len(plan):
                        logits[local_i, plan[blk_idx][pos_in_blk]] = 10.0
                    else:
                        # Stop cleanly at whole-code boundary
                        logits[local_i, 1] = 10.0
                return logits

            return _step

        # Flat head logits over 5 classes [code_a, code_b, code_c, code_d, code_e]
        code_labels = [code_a, code_b, code_c, code_d, code_e]
        batch = {
            "record_id": ["b0", "b1", "b2", "b3", "b4", "b5", "b6_pad"],
            "raw_text": [
                "farmer, dairy farmer",
                "PRIVATE 1/16 REGIMENT",
                "   ",
                "do.",
                "12345",
                "£5",
                "blacksmith",
            ],
            "lang": ["en", "en", "en", "en", "en", "en", "en"],
            "source": ["uk", "uk", "uk", "uk", "uk", "uk", "uk"],
            "origin": ["core"] * 7,
            "true_codes": [
                [code_a, code_b],
                [code_d],
                [],
                [],
                [],
                [],
                [code_c],
            ],
            "gold_signal_label": [
                "usable",
                "usable",
                "missing",
                "needs_context",
                "no_signal",
                "no_signal",
                "usable",
            ],
            "valid_mask": [True, True, True, True, True, True, False],
            "flat_logits": np.array(
                [
                    [4.0, 4.0, -4.0, -4.0, -4.0],   # Row 0: exact match with [code_a, code_b]
                    [-4.0, -4.0, -4.0, 4.0, -4.0],  # Row 1: exact match with [code_d]
                    [-4.0, -4.0, -4.0, -4.0, -4.0],
                    [-4.0, -4.0, -4.0, -4.0, -4.0],
                    [-4.0, -4.0, -4.0, -4.0, -4.0],
                    [-4.0, -4.0, -4.0, -4.0, -4.0],
                    [4.0, 4.0, 4.0, 4.0, 4.0],      # Padded row (ignored)
                ],
                dtype=np.float64,
            ),
            "targets_linear": [
                [1, 1, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0],
            ],
        }

        class _DummyModel:
            def __init__(self):
                self.training = True

            def eval(self):
                self.training = False

            def train(self, mode=True):
                self.training = mode

        dummy_model = _DummyModel()
        report = run_free_decoding_evaluation(
            batches=[batch],
            decoder=decoder,
            model=dummy_model,
            no_signal_policy=policy,
            lookup=lookup,
            verify_uri_lookup=True,
            singleton_no_signal_codes=[singleton_code],
            flat_head_code_labels=code_labels,
            step_logits_fn_factory=step_logits_fn_factory,
        )

        # Model training mode restored!
        self.assertTrue(dummy_model.training)
        # Gold fields NEVER leaked to decoder!
        self.assertEqual(gold_keys_seen_by_decoder, [])
        # Only the 2 usable valid rows reached the decoder (routed & padded rows skipped!)
        self.assertEqual(texts_seen_by_decoder, ["farmer, dairy farmer", "PRIVATE 1/16 REGIMENT"])
        self.assertEqual(report.decoding_metadata["decoded_rows"], 2)
        self.assertEqual(report.decoding_metadata["routed_skip_encoder_rows"], 4)
        self.assertEqual(report.decoding_metadata["decoder_types"], ["ConstrainedSetDecoder.decode_stepwise"])

        # Both eligible decoded rows matched (including reordered shared-prefix pair & depth-9)
        self.assertEqual(report.primary_metrics["free_decoding_eligible_rows"], 2)
        self.assertEqual(report.primary_metrics["free_decoding_total_rows"], 6)
        self.assertAlmostEqual(report.primary_metrics["free_decoding_exact_set_match"], 1.0, places=9)
        self.assertEqual(report.primary_metrics["free_decoding_lookup_failure_rate"], 0.0)
        # End-to-end exact matches: 2 decoded + missing + needs_context + no_signal singleton = 5/6
        self.assertAlmostEqual(
            report.primary_metrics["free_decoding_exact_set_match_end_to_end"],
            5.0 / 6.0,
            places=9,
        )
        # Actual flat head evaluated on the 2 decoded rows (exact match + 100% seq agreement)
        self.assertIsNotNone(report.flat_head_metrics)
        self.assertEqual(report.flat_head_metrics["flat_head_total_valid"], 2)
        self.assertAlmostEqual(report.flat_head_metrics["flat_head_exact_set_acc"], 1.0, places=9)
        self.assertAlmostEqual(report.flat_head_metrics["flat_head_seq_agreement_rate"], 1.0, places=9)
        # Teacher-forced diagnostics off by default
        self.assertIsNone(report.teacher_forced_diagnostics)

    def test_abstention_scorer_shadow_vs_active_mode(self):
        def _const_decoder(sanitized_batch):
            return [["A"] for _ in sanitized_batch["raw_text"]]

        batch = {
            "raw_text": ["smith", "xqzbl"],
            "lang": ["en", "en"],
            "true_codes": [["A"], []],
            "gold_signal_label": ["usable", "no_signal"],
        }

        # Shadow mode: AbstentionDecision(band="review", shadow_band="auto_reject", shadow_mode=True)
        # MUST NOT auto-reject (keeps decoded output, routes to review)
        def _shadow_scorer(decoded_sub):
            return [
                AbstentionDecision(
                    band="decode",
                    shadow_band="decode",
                    would_auto_reject=False,
                    shadow_mode=True,
                    p_no_signal=0.05,
                    auto_reject_threshold=0.95,
                    review_threshold=0.50,
                    calibration_scope="global_fallback",
                ),
                AbstentionDecision(
                    band="review",
                    shadow_band="auto_reject",
                    would_auto_reject=True,
                    shadow_mode=True,
                    p_no_signal=0.98,
                    auto_reject_threshold=0.95,
                    review_threshold=0.50,
                    calibration_scope="global_fallback",
                ),
            ]

        rep_shadow = run_free_decoding_evaluation(
            [batch], _const_decoder, abstention_scorer=_shadow_scorer
        )
        self.assertEqual(rep_shadow.primary_metrics["free_decoding_abstained_rows"], 0)
        self.assertAlmostEqual(rep_shadow.primary_metrics["free_decoding_review_rate"], 0.5)

        # Active mode: band="auto_reject", shadow_mode=False -> abstains on row 1 (no_signal)!
        def _active_scorer(decoded_sub):
            return [
                {"band": "decode", "shadow_mode": False},
                {"band": "auto_reject", "shadow_mode": False, "codes": ()},
            ]

        rep_active = run_free_decoding_evaluation(
            [batch], _const_decoder, abstention_scorer=_active_scorer
        )
        self.assertEqual(rep_active.primary_metrics["free_decoding_abstained_rows"], 1)
        self.assertAlmostEqual(
            rep_active.primary_metrics["free_decoding_exact_set_match_end_to_end"],
            1.0,
            places=9,
        )

    def test_flat_head_logits_vs_explicit_teacher_forced_diagnostics(self):
        # Actual flat head logits (3 classes: A, B, C) with dense & sparse targets + valid_mask
        logits = [
            [3.0, -3.0, -3.0],   # pred {A}, gold {A} -> exact
            [3.0, 3.0, -3.0],    # pred {A, B}, gold {A, C} -> partial (TP=1, FP=1, FN=1)
            [-3.0, -3.0, 3.0],   # padded row (masked out)
        ]
        dense_targets = [
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, 1],
        ]
        sparse_targets = [[0], [0, 2], [0, 1, 2]]
        mask = [True, True, False]

        res_dense = evaluate_flat_head_logits(
            logits,
            dense_targets,
            valid_mask=mask,
            code_labels=["A", "B", "C"],
            seq_pred_codes=[["A"], ["A", "C"], ["C"]],
        )
        res_sparse = evaluate_flat_head_logits(
            logits,
            sparse_targets,
            valid_mask=mask,
            code_labels=["A", "B", "C"],
            seq_pred_codes=[["A"], ["A", "C"], ["C"]],
            targets_are_sparse=True,
        )
        self.assertEqual(res_dense["flat_head_total_valid"], 2)
        self.assertEqual(res_dense["flat_head_masked_out"], 1)
        self.assertAlmostEqual(res_dense["flat_head_exact_set_acc"], 0.5, places=9)
        self.assertAlmostEqual(res_dense["flat_head_micro_f1"], 2.0 * 2 / (2 * 2 + 1 + 1), places=9)
        self.assertAlmostEqual(res_dense["flat_head_seq_agreement_rate"], 0.5, places=9)
        self.assertAlmostEqual(res_dense["flat_head_bce_loss"], res_sparse["flat_head_bce_loss"], places=9)

        # Distributed 2-rank merge parity for FlatHeadMetricAccumulator
        a0 = FlatHeadMetricAccumulator(code_labels=["A", "B", "C"])
        a0.update([logits[0]], [dense_targets[0]], seq_pred_codes=[["A"]])
        a1 = FlatHeadMetricAccumulator(code_labels=["A", "B", "C"])
        a1.update([logits[1], logits[2]], [dense_targets[1], dense_targets[2]], valid_mask=[True, False], seq_pred_codes=[["A", "C"], ["C"]])
        merged = FlatHeadMetricAccumulator.reduce_many([a0.to_state_dict(), a1.to_state_dict()]).compute()
        self.assertAlmostEqual(merged["flat_head_micro_f1"], res_dense["flat_head_micro_f1"], places=12)
        self.assertAlmostEqual(merged["flat_head_macro_f1"], res_dense["flat_head_macro_f1"], places=12)
        self.assertAlmostEqual(merged["flat_head_bce_loss"], res_dense["flat_head_bce_loss"], places=12)

        # Explicitly named teacher_forced_* diagnostics via evaluate_predictions
        A = (5, 6, 7)
        B = (8, 9, 10)
        tf_preds = _tokens_to_onehot_logits([_pack_blocks([A]), _pack_blocks([A, B])], vocab_size=15)
        tf_golds = [_pack_blocks([A]), _pack_blocks([A])]
        eval_rep = evaluate_predictions(
            pred_codes=[["A"], ["A", "C"], ["C"]],
            true_codes=[["A"], ["A", "C"], ["C"]],
            valid_mask=mask,
            lang=["en", "fr", "de"],
            flat_head_logits=logits,
            flat_head_targets=dense_targets,
            flat_head_code_labels=["A", "B", "C"],
            teacher_forced_outputs=tf_preds + [tf_preds[0]],
            teacher_forced_targets=tf_golds + [tf_golds[0]],
            teacher_forced_pad_idx=1,
            teacher_forced_nb_blocks=5,
            teacher_forced_block_size=3,
        )
        self.assertIsNotNone(eval_rep.teacher_forced_diagnostics)
        for key in eval_rep.teacher_forced_diagnostics:
            self.assertTrue(
                key.startswith("teacher_forced_"),
                msg=f"Teacher-forced diagnostic key missing prefix: {key}",
            )
        self.assertAlmostEqual(
            eval_rep.teacher_forced_diagnostics["teacher_forced_exact_set_acc"],
            0.5,
            places=9,
        )
        # flat_summary keeps primary, flat_head, teacher_forced, and per-lang keys unambiguous
        flat_log = eval_rep.flat_summary()
        self.assertIn("eval_exact_set_match", flat_log)
        self.assertIn("flat_head_exact_set_acc", flat_log)
        self.assertIn("teacher_forced_exact_set_acc", flat_log)
        self.assertIn("exact_set_match_en", flat_log)
        self.assertIn("count_en", flat_log)

    def test_preserve_model_training_mode_restores_on_exception(self):
        class _StatefulModel:
            def __init__(self, training: bool):
                self.training = training

            def eval(self):
                self.training = False

            def train(self, mode: bool = True):
                self.training = mode

        m_train = _StatefulModel(True)
        with self.assertRaises(RuntimeError):
            with preserve_model_training_mode(m_train):
                self.assertFalse(m_train.training)
                raise RuntimeError("probe boom")
        self.assertTrue(m_train.training)

        m_eval = _StatefulModel(False)
        with preserve_model_training_mode(m_eval):
            self.assertFalse(m_eval.training)
        self.assertFalse(m_eval.training)

    def test_frozen_validation_panel_and_checkpoint_selection(self):
        pool = [
            EvalRecord(
                record_id=f"id_{i}",
                lang="en" if i < 20 else ("fr" if i < 30 else "ja"),
                true_codes=["A", "B"] if i % 4 == 0 else ["A"],
                pred_codes=["A"],
                raw_text=f"title_{i}",
            )
            for i in range(40)
        ]

        p1 = select_frozen_validation_panel(pool, panel_size=12, seed=42)
        p2 = select_frozen_validation_panel(pool, panel_size=12, seed=42)
        p3 = select_frozen_validation_panel(pool, panel_size=12, seed=99)

        self.assertEqual(p1.panel_size, 12)
        self.assertEqual(p1.indices, p2.indices)
        self.assertEqual(p1.row_ids, p2.row_ids)
        self.assertEqual(p1.fingerprint_sha256, p2.fingerprint_sha256)
        self.assertNotEqual(p1.indices, p3.indices)
        # All 3 languages represented via stratification
        subset = p1.select_subset(pool)
        self.assertEqual({r.lang for r in subset}, {"en", "fr", "ja"})

        # Checkpoint selection must refuse test/holdout splits and non-full panel runs
        candidates = [
            {
                "checkpoint": "ckpt_panel_high.bin",
                "step": 500,
                "split": "val",
                "is_full_validation": False,
                "primary_metrics": {"free_decoding_exact_set_match_end_to_end": 0.99},
            },
            {
                "checkpoint": "ckpt_test_leak.bin",
                "step": 600,
                "split": "test",
                "is_full_validation": True,
                "primary_metrics": {"free_decoding_exact_set_match_end_to_end": 0.98},
            },
            {
                "checkpoint": "ckpt_val_1000.bin",
                "step": 1000,
                "split": "val",
                "is_full_validation": True,
                "primary_metrics": {"free_decoding_exact_set_match_end_to_end": 0.84},
            },
            {
                "checkpoint": "ckpt_val_2000.bin",
                "step": 2000,
                "split": "validation",
                "is_full_validation": True,
                "primary_metrics": {"free_decoding_exact_set_match_end_to_end": 0.89},
            },
        ]
        chosen = select_best_checkpoint(candidates)
        self.assertEqual(chosen["checkpoint"], "ckpt_val_2000.bin")
        self.assertEqual(chosen["step"], 2000)
        self.assertEqual(chosen["eligible_count"], 2)
        self.assertEqual(len(chosen["rejected"]), 2)
        reasons = {r["reason"] for r in chosen["rejected"]}
        self.assertIn("not_full_validation", reasons)
        self.assertIn("disallowed_split:test", reasons)

    def test_cap_hit_uri_lookup_failure_empty_masked_batch_and_legacy_signatures(self):
        import inspect
        from histocc.eval_metrics import EvalEngine
        from histocc.utils.metrics import Averager, seq2seq_sequence_accuracy

        # Legacy API signatures preserved
        self.assertIn("pred_col", inspect.signature(EvalEngine.__init__).parameters)
        self.assertIn("strict", inspect.signature(order_invariant_accuracy).parameters)
        self.assertEqual(
            inspect.signature(order_invariant_accuracy).parameters["strict"].default,
            False,
        )
        avg = Averager()
        avg.update(10.0, 2)
        avg.update(20.0, 2)
        self.assertAlmostEqual(avg.avg, 15.0)
        self.assertTrue(callable(seq2seq_sequence_accuracy))

        # ConstrainedSetDecoder cap-hit at max_num_codes=2 + all-masked batch skipped cleanly
        code_a = "1,1,1,0,0,0,0,0,0"
        code_b = "1,1,2,0,0,0,0,0,0"
        code_c = "2,35,4,1,2,0,0,0,0"
        block_map = {code_a: (5, 5, 6), code_b: (5, 5, 7), code_c: (6, 8, 9)}
        table = CompiledPrefixTable.from_token_blocks(
            list(block_map.values()),
            block_size=3,
            vocab_size=12,
            pad_idx=1,
            bos_idx=2,
            eos_idx=3,
            code_strings=list(block_map.keys()),
        )
        decoder = ConstrainedSetDecoder(table, slot_capacity=5)
        call_count = [0]

        def _cap_factory(sanitized_batch):
            call_count[0] += 1

            def _step(active_prefix_seq, active_row_indices):
                pos = active_prefix_seq.shape[1] - 1
                blk_idx = pos // 3
                pos_in_blk = pos % 3
                # Always prefer emitting another code instead of STOP -> hits cap=2!
                plan = [block_map[code_a], block_map[code_b], block_map[code_c]]
                logits = np.full((len(active_row_indices), 12), -10.0, dtype=np.float64)
                for li in range(len(active_row_indices)):
                    logits[li, plan[blk_idx][pos_in_blk]] = 10.0
                return logits

            return _step

        masked_batch = {
            "raw_text": ["pad1", "pad2"],
            "lang": ["en", "en"],
            "true_codes": [[code_a], [code_b]],
            "valid_mask": [False, False],
        }
        cap_batch = {
            "raw_text": ["farmer dairy blacksmith"],
            "lang": ["en"],
            "true_codes": [[code_a, code_b, code_c]],
            "valid_mask": [True],
        }
        rep_cap = run_free_decoding_evaluation(
            batches=[masked_batch, cap_batch],
            decoder=decoder,
            max_num_codes=2,
            step_logits_fn_factory=_cap_factory,
            loss_fn=lambda b, n: {"total": 0.42, "seq2seq": (0.30, n)},
        )
        # Masked batch never invoked decoder!
        self.assertEqual(call_count[0], 1)
        self.assertEqual(rep_cap.metrics["ignored_padded_rows"], 2)
        self.assertEqual(rep_cap.metrics["overall"]["counts"]["hit_slot_cap_rows"], 1)
        self.assertAlmostEqual(rep_cap.metrics["overall"]["hit_slot_cap_rate"], 1.0)
        self.assertAlmostEqual(rep_cap.metrics["losses"]["total"], 0.42, places=9)
        self.assertAlmostEqual(rep_cap.metrics["losses"]["seq2seq"], 0.30, places=9)

        # verify_uri_lookup=True flags unmapped code as lookup failure and rejects exact match
        lookup = _make_sample_lookup()
        rep_uri_fail = run_free_decoding_evaluation(
            batches=[{"raw_text": ["ghost"], "lang": ["en"], "true_codes": [["9,9,9,0,0,0,0,0,0"]]}],
            decoder=lambda sb: [["9,9,9,0,0,0,0,0,0"] for _ in sb["raw_text"]],
            lookup=lookup,
            verify_uri_lookup=True,
        )
        self.assertAlmostEqual(rep_uri_fail.primary_metrics["free_decoding_lookup_failure_rate"], 1.0)
        self.assertAlmostEqual(rep_uri_fail.primary_metrics["free_decoding_exact_set_match"], 0.0)

        # Req 4: max_num_codes > 5 is rejected immediately!
        with self.assertRaises(ValueError):
            run_free_decoding_evaluation(
                batches=[{"raw_text": ["farmer"], "lang": ["en"], "true_codes": [[code_a]]}],
                decoder=lambda sb: [[code_a] for _ in sb["raw_text"]],
                max_num_codes=6,
            )

    def test_select_best_checkpoint_and_collapse_gate_measured_baseline(self):
        from histocc.evaluation_runner import (
            MultiTargetCollapseGateConfig,
            evaluate_checkpoint_promotion,
            evaluate_multi_target_collapse_gate,
        )

        measured_baseline = {
            "free_decoding_exact_set_match_end_to_end": 0.72,
            "free_decoding_multi_target_exact_set_accuracy": 0.42,
            "free_decoding_multi_target_recall": 0.58,
            "free_decoding_multi_target_f1": 0.56,
            "free_decoding_multiple_detection_recall": 0.64,
            "free_decoding_single_target_exact_set_accuracy": 0.78,
            "free_decoding_false_multiple_rate_on_singles": 0.06,
            "free_decoding_predicted_multi_share": 0.15,
        }
        gate = MultiTargetCollapseGateConfig(
            baseline_metrics=measured_baseline,
            require_measured_baseline=True,
        )

        # Candidate 0 has highest overall exact match (0.85) but regressed on multi-occ vs baseline -> REJECTED!
        # Candidate 1 meets/beats measured baseline on ALL multi-occ metrics -> SELECTED!
        candidates = [
            {
                "checkpoint": "ckpt_collapsed_higher_overall.bin",
                "step": 1000,
                "split": "val",
                "is_full_validation": True,
                "primary_metrics": {
                    "free_decoding_exact_set_match_end_to_end": 0.85,
                    "free_decoding_multi_target_exact_set_accuracy": 0.25,
                    "free_decoding_multi_target_recall": 0.40,
                    "free_decoding_multi_target_f1": 0.38,
                    "free_decoding_multiple_detection_recall": 0.45,
                    "free_decoding_single_target_exact_set_accuracy": 0.90,
                    "free_decoding_false_multiple_rate_on_singles": 0.02,
                    "free_decoding_predicted_multi_share": 0.08,
                },
            },
            {
                "checkpoint": "ckpt_balanced_beats_baseline.bin",
                "step": 2000,
                "split": "val",
                "is_full_validation": True,
                "primary_metrics": {
                    "free_decoding_exact_set_match_end_to_end": 0.79,
                    "free_decoding_multi_target_exact_set_accuracy": 0.48,
                    "free_decoding_multi_target_recall": 0.64,
                    "free_decoding_multi_target_f1": 0.62,
                    "free_decoding_multiple_detection_recall": 0.70,
                    "free_decoding_single_target_exact_set_accuracy": 0.82,
                    "free_decoding_false_multiple_rate_on_singles": 0.05,
                    "free_decoding_predicted_multi_share": 0.16,
                },
            },
        ]
        chosen = select_best_checkpoint(candidates, collapse_gate=gate)
        self.assertEqual(chosen["checkpoint"], "ckpt_balanced_beats_baseline.bin")
        self.assertEqual(len(chosen["rejected"]), 1)
        self.assertIn("regression_vs_baseline", chosen["rejected"][0]["reason"])

        # Direct gate & promotion checks (block vs pass)
        res_bad = evaluate_multi_target_collapse_gate(candidates[0]["primary_metrics"], gate)
        self.assertFalse(res_bad.passed)
        res_good = evaluate_multi_target_collapse_gate(candidates[1]["primary_metrics"], gate)
        self.assertTrue(res_good.passed)
        promo_good = evaluate_checkpoint_promotion(
            candidates[1]["primary_metrics"],
            previous_best_score=0.72,
            collapse_gate=gate,
        )
        self.assertTrue(promo_good.promoted)


if __name__ == "__main__":
    unittest.main()
