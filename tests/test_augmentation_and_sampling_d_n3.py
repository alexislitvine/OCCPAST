"""Focused tests for Packages D1 (augmentation), N3 (negative pool), and D2 (joint sampler).

Pure-Python ``unittest`` suite runnable via:
    /usr/bin/python3 -m unittest tests/test_augmentation_and_sampling_d_n3.py
without requiring ``torch`` or ``pandas``.
"""

from __future__ import annotations

from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import random
import tempfile
import unittest

from histocc.attacker import (
    Attacker,
    AttackerClass,
    StackedAugmentationError,
    assert_no_stacked_augmentation,
    is_controlled_augmenter_active,
    is_legacy_attacker,
    is_legacy_attacker_active,
)
from histocc.augmentation import (
    ADJUDICATION_PANEL_EXAMPLES,
    ADJUDICATION_PANEL_FIXTURES,
    HISTORICAL_REPLAY_SEED,
    LANG_CONNECTORS_V1,
    OP_ABBREVIATION,
    OP_HISTORICAL_SPELLING_CASE,
    OP_OCR_HANDWRITING,
    OP_ORIGINAL,
    OP_PUNCTUATION_SPACING,
    OP_VERIFIED_COMBINATION,
    SUPPORTED_LANGUAGES,
    AbbreviationRule,
    AugmentationPolicy,
    AugmentationRecord,
    AugmentationResult,
    ControlledAugmenter,
    DoubleCombinationError,
    format_combined_title,
    get_language_connectors,
    is_composition_supported_language,
    make_record_rng,
)
from histocc.input_profiles import PST2_V2_PROFILE, build_model_input, make_grouping_key
from histocc.negative_pool import (
    HARD_POSITIVE_EMBEDDED_NOISE_EXAMPLE,
    LEGACY_ASCII_GIBBERISH_PROVENANCE,
    PILOT_MAX_SYNTHETIC_NEGATIVE_SHARE,
    NegativeExposureController,
    NegativeExposurePolicy,
    NegativePoolBundle,
    NegativePoolRecord,
    NegativePoolValidationError,
    generate_legacy_ascii_gibberish,
    generate_legacy_ascii_gibberish_records,
    load_archived_adversarial_csv,
    load_negative_pool,
)
from histocc.no_signal import STATUS_NO_SIGNAL, STATUS_USABLE
from histocc.provenance import ProvenanceError
from histocc.pst2_lookup import compute_file_sha256
from histocc.samplers import (
    MIN_MULTI_TARGET_DRAW_QUOTA,
    MultiTargetQuotaError,
    PHASE_FINAL_NATURAL,
    PHASE_GENTLE_BOOST,
    PHASE_MULTI_TARGET_QUOTA,
    PHASE_NATURAL,
    DistributedLanguageBalancedSampler,
    JointSamplerConfig,
    JointStratifiedBatchSampler,
    LanguageBalancedBatchSampler,
    SamplerRecordMeta,
    estimate_exposure_budget,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_ADVERSARIAL_CSV = (
    REPO_ROOT / "predictions" / "OLD_PST_data" / "adversarial_data" / "merged_results.csv"
)
HAS_TORCH = importlib.util.find_spec("torch") is not None


class _SimpleRecordsDataset:
    """Minimal pure-Python dataset exposing .records for sampler tests."""

    def __init__(self, records: list[dict[str, object]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)


# ===========================================================================
# 1. Legacy Attacker Guard Tests
# ===========================================================================


class TestLegacyAttackerGuard(unittest.TestCase):
    def test_legacy_attacker_metadata_and_opt_out(self) -> None:
        self.assertIs(Attacker, AttackerClass)
        legacy = AttackerClass(alt_prob=0.3, n_trans=3)
        self.assertTrue(legacy.is_legacy_attacker)
        self.assertTrue(is_legacy_attacker(legacy))
        self.assertTrue(is_legacy_attacker_active(legacy))

        augmenter = ControlledAugmenter(AugmentationPolicy.default_pilot())
        self.assertFalse(augmenter.is_legacy_attacker)

        with self.assertRaises(StackedAugmentationError):
            assert_no_stacked_augmentation(legacy, augmenter)
        with self.assertRaises(StackedAugmentationError):
            ControlledAugmenter(AugmentationPolicy.default_pilot(), legacy_attacker=legacy)

        # Explicit opt-out via disable() or enabled=False allows coexistence safely.
        disabled = AttackerClass(alt_prob=0.3, n_trans=3, enabled=False)
        self.assertTrue(is_legacy_attacker(disabled))
        self.assertFalse(is_legacy_attacker_active(disabled))
        self.assertEqual(disabled.attack("farmer & carrier"), "farmer & carrier")
        self.assertEqual(disabled.attack_multiple(["farmer", "baker"]), ["farmer", "baker"])
        assert_no_stacked_augmentation(disabled, augmenter)

        legacy.disable()
        self.assertFalse(legacy.is_active)
        self.assertEqual(legacy.attack("draper, grocer"), "draper, grocer")
        assert_no_stacked_augmentation(legacy, augmenter)

        # Disabled or non-train ControlledAugmenter does not trigger stacking error.
        active_legacy = AttackerClass(alt_prob=0.3, n_trans=3)
        disabled_ctrl = ControlledAugmenter(AugmentationPolicy(enabled=False))
        val_ctrl = ControlledAugmenter(AugmentationPolicy(split="val"))
        self.assertFalse(is_controlled_augmenter_active(disabled_ctrl))
        self.assertFalse(is_controlled_augmenter_active(val_ctrl))
        assert_no_stacked_augmentation(active_legacy, disabled_ctrl)
        assert_no_stacked_augmentation(active_legacy, val_ctrl)
        ControlledAugmenter(AugmentationPolicy(enabled=False), legacy_attacker=active_legacy)
        ControlledAugmenter(AugmentationPolicy(split="val"), legacy_attacker=active_legacy)

        # Clean baseline on train IS active -> must reject active legacy attacker.
        baseline_ctrl = ControlledAugmenter(AugmentationPolicy.clean_baseline())
        self.assertTrue(is_controlled_augmenter_active(baseline_ctrl))
        with self.assertRaises(StackedAugmentationError):
            assert_no_stacked_augmentation(active_legacy, baseline_ctrl)

    def test_legacy_attacker_preserves_behavior_when_enabled(self) -> None:
        random.seed(12345)
        legacy = AttackerClass(alt_prob=1.0, n_trans=2)
        out = legacy.attack("agricultural labourer")
        self.assertIsInstance(out, str)
        self.assertNotEqual(out, "agricultural labourer")


# ===========================================================================
# 2. D1 Connector Table, Adjudication Panel, Budgets & Determinism
# ===========================================================================


class TestD1ConnectorsAndPolicy(unittest.TestCase):
    def test_11_language_connector_table_and_unsupported_disabled(self) -> None:
        expected_langs = {"en", "es", "fr", "de", "it", "zh", "ja", "sv", "da", "pl", "ru"}
        self.assertEqual(set(LANG_CONNECTORS_V1.keys()), expected_langs)
        self.assertEqual(set(SUPPORTED_LANGUAGES), expected_langs)

        # Russian explicitly uses Cyrillic 'и' (never English 'and').
        ru = get_language_connectors("ru")
        self.assertIsNotNone(ru)
        assert ru is not None
        self.assertEqual(ru.primary_conjunction, "и")
        self.assertEqual(ru.script, "cyrillic")
        ru_joined = format_combined_title("кузнец", "плотник", "ru")
        self.assertEqual(ru_joined, "кузнец и плотник")
        self.assertNotIn("and", ru_joined)

        # Chinese and Japanese connectors have NO erroneous ASCII spaces.
        zh_joined = format_combined_title("农夫", "木匠", "zh")
        self.assertEqual(zh_joined, "农夫和木匠")
        self.assertNotIn(" ", zh_joined)
        zh_enum = format_combined_title("农夫", "木匠", "zh", connector="、")
        self.assertEqual(zh_enum, "农夫、木匠")
        self.assertNotIn(" ", zh_enum)

        ja_joined = format_combined_title("鍛冶屋", "大工", "ja")
        self.assertEqual(ja_joined, "鍛冶屋と大工")
        self.assertNotIn(" ", ja_joined)
        ja_dot = format_combined_title("鍛冶屋", "大工", "ja", connector="・")
        self.assertEqual(ja_dot, "鍛冶屋・大工")
        self.assertNotIn(" ", ja_dot)
        ja_oyobi = format_combined_title("鍛冶屋", "大工", "ja", connector="及び")
        self.assertEqual(ja_oyobi, "鍛冶屋及び大工")
        self.assertNotIn(" ", ja_oyobi)

        # Unsupported languages are disabled for composition.
        for unsupported in ("nl", "el", "la", "unk", "pt"):
            self.assertFalse(is_composition_supported_language(unsupported))
            self.assertIsNone(get_language_connectors(unsupported))
            with self.assertRaises(ValueError):
                format_combined_title("a", "b", unsupported)

    def test_adjudication_panel_constants_present(self) -> None:
        required = (
            "farmer & carrier.,",
            "china & glass warehouseman",
            "draper, grocer",
            "Hosier, Bachelor",
            "Wine/spirit Merchant",
            "Farmer/Spinster",
            "PRIVATE 1/16 REGIMENT",
            "Stadtrat,Kirchenpfleger, Rittmeister",
        )
        for text in required:
            self.assertIn(text, ADJUDICATION_PANEL_EXAMPLES)
        self.assertEqual(len(ADJUDICATION_PANEL_FIXTURES), len(ADJUDICATION_PANEL_EXAMPLES))

    def test_provisional_pilot_budgets_and_unused_return_to_original(self) -> None:
        policy = AugmentationPolicy.default_pilot()
        # Composition OFF by default -> its 0.02 returns to original (0.82).
        b_no_comp = policy.effective_budgets(has_source_provenance=True)
        self.assertAlmostEqual(b_no_comp[OP_ORIGINAL], 0.82)
        self.assertAlmostEqual(b_no_comp[OP_OCR_HANDWRITING], 0.08)
        self.assertAlmostEqual(b_no_comp[OP_PUNCTUATION_SPACING], 0.06)
        self.assertAlmostEqual(
            b_no_comp[OP_ABBREVIATION] + b_no_comp[OP_HISTORICAL_SPELLING_CASE], 0.04
        )
        self.assertAlmostEqual(b_no_comp[OP_VERIFIED_COMBINATION], 0.0)

        # Composition enabled but NO source provenance -> still returns 0.02 to original.
        policy_comp = AugmentationPolicy.default_pilot(enable_composition=True)
        b_no_src = policy_comp.effective_budgets(has_source_provenance=False)
        self.assertAlmostEqual(b_no_src[OP_VERIFIED_COMBINATION], 0.0)
        self.assertAlmostEqual(b_no_src[OP_ORIGINAL], 0.82)

        # Composition enabled WITH source provenance -> 80/8/6/4/2.
        b_with_src = policy_comp.effective_budgets(has_source_provenance=True)
        self.assertAlmostEqual(b_with_src[OP_ORIGINAL], 0.80)
        self.assertAlmostEqual(b_with_src[OP_VERIFIED_COMBINATION], 0.02)

        # Disabling OCR returns its 0.08 to original (not to other operators).
        policy_no_ocr = AugmentationPolicy(enable_ocr=False, enable_composition=False)
        b_no_ocr = policy_no_ocr.effective_budgets(has_source_provenance=True)
        self.assertAlmostEqual(b_no_ocr[OP_OCR_HANDWRITING], 0.0)
        self.assertAlmostEqual(b_no_ocr[OP_ORIGINAL], 0.90)
        self.assertAlmostEqual(b_no_ocr[OP_PUNCTUATION_SPACING], 0.06)

        # Non-training splits disable ALL stochastic transforms.
        val_policy = AugmentationPolicy(split="val", unk_lang_prob=0.5)
        b_val = val_policy.effective_budgets(has_source_provenance=True)
        self.assertAlmostEqual(b_val[OP_ORIGINAL], 1.0)
        val_aug = ControlledAugmenter(val_policy)
        rec = AugmentationRecord("r1", "smith,baker", "en", ("u1", "u2"), source="uk_1881")
        res = val_aug.augment(rec, force_operator=OP_PUNCTUATION_SPACING)
        self.assertFalse(res.modified)
        self.assertEqual(res.text, "smith,baker")
        self.assertEqual(res.lang, "en")
        self.assertFalse(res.lang_masked_to_unk)

    def test_determinism_across_simulated_worker_counts_and_multi_draw_variation(self) -> None:
        records = [
            AugmentationRecord(
                record_id=f"rec_{i}",
                text=txt,
                lang="en",
                targets=(f"u_{i}",),
                source="uk_census",
                parent_id=f"p_{i}",
            )
            for i, txt in enumerate(
                [
                    "agricultural labourer",
                    "farmer & carrier",
                    "smith,baker",
                    "blacksmith and wheelwright",
                    "carpenter",
                    "draper, grocer",
                    "ploughman",
                    "shoe maker",
                ]
                * 4
            )
        ]

        policy = AugmentationPolicy.default_pilot(run_seed=98765, unk_lang_prob=0.25)

        def _simulate_workers(num_workers: int, epoch: int = 0) -> dict[str, AugmentationResult]:
            aug = ControlledAugmenter(policy)
            results: dict[str, AugmentationResult] = {}
            # Partition records across workers in different orders.
            for worker_id in range(num_workers):
                worker_slice = records[worker_id::num_workers]
                # Reverse order inside odd workers to prove full order independence.
                if worker_id % 2 == 1:
                    worker_slice = list(reversed(worker_slice))
                for rec in worker_slice:
                    results[rec.record_id] = aug.augment(rec, epoch=epoch, draw_idx=0)
            return results

        out_1w = _simulate_workers(1, epoch=3)
        out_4w = _simulate_workers(4, epoch=3)
        out_7w = _simulate_workers(7, epoch=3)

        self.assertEqual(out_1w, out_4w)
        self.assertEqual(out_1w, out_7w)

        # Repeated draws on the same record vary reproducibly across draw_idx.
        aug_a = ControlledAugmenter(policy)
        aug_b = ControlledAugmenter(policy)
        rec = AugmentationRecord("rep_1", "agricultural labourer", "en", ("u_ag",), source="uk")
        draws_a = [aug_a.augment(rec, epoch=0, draw_idx=d) for d in range(60)]
        draws_b = [aug_b.augment(rec, epoch=0, draw_idx=d) for d in range(60)]
        self.assertEqual(draws_a, draws_b)
        distinct_texts = {r.text for r in draws_a}
        self.assertGreater(len(distinct_texts), 1)
        # Independent unk masking should be logged separately.
        self.assertGreater(aug_a.audit.unk_lang_masked_count, 0)
        self.assertLess(aug_a.audit.unk_lang_masked_count, 60)


# ===========================================================================
# 3. D1 Individual Operators & Guardrails
# ===========================================================================


class TestD1OperatorsAndGuardrails(unittest.TestCase):
    def test_punctuation_spacing_pairs_and_guardrails(self) -> None:
        aug = ControlledAugmenter(AugmentationPolicy.default_pilot(run_seed=1))

        # smith,baker <-> smith, baker
        r1 = aug.augment(
            AugmentationRecord("p1", "smith,baker", "en", ("u1", "u2")),
            force_operator=OP_PUNCTUATION_SPACING,
        )
        self.assertTrue(r1.modified)
        self.assertEqual(r1.text, "smith, baker")

        r2 = aug.augment(
            AugmentationRecord("p2", "smith, baker", "en", ("u1", "u2")),
            force_operator=OP_PUNCTUATION_SPACING,
        )
        self.assertTrue(r2.modified)
        self.assertEqual(r2.text, "smith,baker")

        # farmer&carrier <-> farmer & carrier (preserving punctuation)
        r3 = aug.augment(
            AugmentationRecord("p3", "farmer&carrier", "en", ("u1", "u2")),
            force_operator=OP_PUNCTUATION_SPACING,
        )
        self.assertTrue(r3.modified)
        self.assertEqual(r3.text, "farmer & carrier")

        # farmer & carrier., preserves trailing '.,'
        r4 = aug.augment(
            AugmentationRecord("p4", "farmer & carrier.,", "en", ("u1", "u2")),
            force_operator=OP_PUNCTUATION_SPACING,
        )
        self.assertTrue(r4.modified)
        self.assertEqual(r4.text, "farmer&carrier.,")
        self.assertTrue(r4.text.endswith(".,"))

        # PRIVATE 1/16 REGIMENT protects numeric unit fraction '1/16'
        r_mil = aug.augment(
            AugmentationRecord("p5", "PRIVATE 1/16 REGIMENT", "en", ("u_mil",)),
            force_operator=OP_PUNCTUATION_SPACING,
        )
        self.assertFalse(r_mil.modified)
        self.assertEqual(r_mil.text, "PRIVATE 1/16 REGIMENT")

        # CJK never receives erroneous ASCII spaces
        r_zh = aug.augment(
            AugmentationRecord("p6", "农夫、木匠", "zh", ("u1", "u2")),
            force_operator=OP_PUNCTUATION_SPACING,
        )
        self.assertNotIn(" ", r_zh.text)

    def test_abbreviation_pairs_and_protection_guardrails(self) -> None:
        scoped_rules = (
            AbbreviationRule("en", "ag. lab.", "agricultural labourer", sources=frozenset({"uk_1881"})),
            AbbreviationRule("en", "lab.", "labourer"),  # ambiguous -> must be skipped!
        )
        aug = ControlledAugmenter(
            AugmentationPolicy.default_pilot(run_seed=2),
            abbreviation_rules=scoped_rules,
        )

        # Verified source-scoped expansion preserves case.
        r_exp = aug.augment(
            AugmentationRecord("a1", "Ag. lab.", "en", ("u_ag",), source="uk_1881"),
            force_operator=OP_ABBREVIATION,
        )
        self.assertTrue(r_exp.modified)
        self.assertEqual(r_exp.text, "Agricultural labourer")

        # Wrong source does not apply source-scoped rule.
        r_wrong_src = aug.augment(
            AugmentationRecord("a2", "Ag. lab.", "en", ("u_ag",), source="us_1900"),
            force_operator=OP_ABBREVIATION,
        )
        self.assertFalse(r_wrong_src.modified)

        # Ambiguous abbreviation is skipped.
        r_ambig = aug.augment(
            AugmentationRecord("a3", "lab.", "en", ("u_lab",), source="uk_1881"),
            force_operator=OP_ABBREVIATION,
        )
        self.assertFalse(r_ambig.modified)
        self.assertEqual(r_ambig.skipped_reason, "ambiguous_abbreviation")

        # Initials, ranks, units, names, numbers are protected.
        for protected_title in ("M.D.", "PRIVATE 1/16 REGIMENT", "J. O'Neill"):
            res = aug.augment(
                AugmentationRecord("ap", protected_title, "en", ("u_p",), source="uk_1881"),
                force_operator=OP_ABBREVIATION,
            )
            self.assertFalse(res.modified)
            self.assertEqual(res.text, protected_title)

    def test_historical_spelling_case_preserves_accents_and_non_latin(self) -> None:
        aug = ControlledAugmenter(AugmentationPolicy.default_pilot(run_seed=3))

        # English historical spelling / case produces valid variant.
        r_en = aug.augment(
            AugmentationRecord("h1", "agricultural labourer", "en", ("u_ag",)),
            force_operator=OP_HISTORICAL_SPELLING_CASE,
        )
        self.assertTrue(r_en.modified)
        self.assertNotEqual(r_en.text, "agricultural labourer")

        # Accented French keeps accents (no blanket transliteration/stripping).
        r_fr = aug.augment(
            AugmentationRecord("h2", "maître charpentier", "fr", ("u_fr",)),
            force_operator=OP_HISTORICAL_SPELLING_CASE,
        )
        self.assertTrue(r_fr.modified)
        self.assertTrue("î" in r_fr.text.lower())

        # Non-bicameral Chinese skips case mutation without introducing ASCII characters.
        r_zh = aug.augment(
            AugmentationRecord("h3", "铁匠", "zh", ("u_zh",)),
            force_operator=OP_HISTORICAL_SPELLING_CASE,
        )
        self.assertFalse(r_zh.modified)
        self.assertEqual(r_zh.text, "铁匠")

        # Protected spans (ranks/units/initials/surname prefixes) are never case-mutated.
        for protected_title in ("PRIVATE 1/16 REGIMENT", "M.D."):
            r_prot = aug.augment(
                AugmentationRecord("h_prot", protected_title, "en", ("u_p",)),
                force_operator=OP_HISTORICAL_SPELLING_CASE,
            )
            self.assertFalse(r_prot.modified)
            self.assertEqual(r_prot.text, protected_title)
            self.assertEqual(r_prot.skipped_reason, "protected_span")

        r_mixed_prot = aug.augment(
            AugmentationRecord("h_oneill", "O'Neill, carpenter", "en", ("u_carp",)),
            force_operator=OP_HISTORICAL_SPELLING_CASE,
        )
        self.assertTrue(r_mixed_prot.modified)
        self.assertTrue(r_mixed_prot.text.startswith("O'Neill, "))

    def test_ocr_handwriting_script_aware_and_guardrails(self) -> None:
        # Conflicting known title: 'clerk' -> 'derk' conflicts with another target!
        known_titles = {
            make_grouping_key("clerk", "en"): frozenset({"u_clerk"}),
            make_grouping_key("derk", "en"): frozenset({"u_other"}),
        }
        heldout = {make_grouping_key("farner", "en"), make_grouping_key("farrner", "en")}

        aug = ControlledAugmenter(
            AugmentationPolicy.default_pilot(run_seed=4, allow_ocr_word_break_fuse=False),
            known_title_targets=known_titles,
            heldout_grouping_keys=heldout,
        )

        # Short title skipped.
        r_short = aug.augment(
            AugmentationRecord("o_short", "cook", "en", ("u_cook",)),
            force_operator=OP_OCR_HANDWRITING,
        )
        self.assertFalse(r_short.modified)
        self.assertEqual(r_short.skipped_reason, "title_too_short_for_ocr")

        # Military rank/unit protected.
        r_mil = aug.augment(
            AugmentationRecord("o_mil", "PRIVATE 1/16 REGIMENT", "en", ("u_mil",)),
            force_operator=OP_OCR_HANDWRITING,
        )
        self.assertFalse(r_mil.modified)
        self.assertEqual(r_mil.skipped_reason, "protected_span")

        # Conflicting-label OCR candidate ('clerk' -> 'derk') rejected.
        r_conflict = aug.augment(
            AugmentationRecord("o_conf", "clerk", "en", ("u_clerk",)),
            force_operator=OP_OCR_HANDWRITING,
        )
        self.assertFalse(r_conflict.modified)
        self.assertEqual(r_conflict.skipped_reason, "conflicting_known_title")

        # Held-out key collision ('farmer' -> 'farrner') rejected.
        r_held = aug.augment(
            AugmentationRecord("o_held", "farmer", "en", ("u_farm",)),
            force_operator=OP_OCR_HANDWRITING,
        )
        self.assertFalse(r_held.modified)
        self.assertEqual(r_held.skipped_reason, "heldout_key_collision")

        # Clean Latin OCR succeeds with single-span rn<->m / cl<->d edit.
        r_ok = aug.augment(
            AugmentationRecord("o_ok", "modern clerkship", "en", ("u_mc",)),
            force_operator=OP_OCR_HANDWRITING,
        )
        self.assertTrue(r_ok.modified)
        self.assertNotEqual(r_ok.text, "modern clerkship")

        # Cyrillic OCR uses Cyrillic confusions only (no Latin characters injected).
        r_ru = aug.augment(
            AugmentationRecord("o_ru", "плотник", "ru", ("u_ru",)),
            force_operator=OP_OCR_HANDWRITING,
        )
        self.assertTrue(r_ru.modified)
        self.assertFalse(any("a" <= ch.lower() <= "z" for ch in r_ru.text))

        # Overlength OCR expansion (>128 CANINE tokens) rejected cleanly.
        # 'en[SEP]' + 2 special tokens = 5 + 123 = 128 exactly; expanding 'm'->'rn' makes 129!
        long_text = "m" + "a" * 122
        prepared = build_model_input(long_text, "en", profile=PST2_V2_PROFILE, max_input_len=128)
        self.assertFalse(prepared.is_overlength)
        r_ol = aug.augment(
            AugmentationRecord("o_ol", long_text, "en", ("u_ol",)),
            force_operator=OP_OCR_HANDWRITING,
        )
        self.assertFalse(r_ol.modified)
        self.assertEqual(r_ol.skipped_reason, "overlength")
        self.assertTrue(r_ol.is_overlength)

    def test_verified_combinations_guardrails_and_replay_mode(self) -> None:
        pool = [
            AugmentationRecord("c1", "blacksmith", "en", ("u_smith",), source="uk_1881", parent_id="p1"),
            AugmentationRecord("c2", "wheelwright", "en", ("u_wheel",), source="uk_1881", parent_id="p2"),
            AugmentationRecord("c3", "farmer", "en", ("u_farm",), source="other_src", parent_id="p3"),
            AugmentationRecord("c4", "кузнец", "ru", ("u_smith",), source="ru_1897", parent_id="p4"),
            AugmentationRecord("c5", "плотник", "ru", ("u_carp",), source="ru_1897", parent_id="p5"),
            AugmentationRecord("c6", "农夫", "zh", ("u_farm",), source="zh_src", parent_id="p6"),
            AugmentationRecord("c7", "木匠", "zh", ("u_carp",), source="zh_src", parent_id="p7"),
        ]
        policy = AugmentationPolicy.default_pilot(run_seed=11, enable_composition=True)
        aug = ControlledAugmenter(policy, combination_pool=pool)

        # 1. Refusal to double-combine incoming synthetic_combination=1 row.
        already_synth = AugmentationRecord(
            "synth_1",
            "blacksmith and wheelwright",
            "en",
            ("u_smith", "u_wheel"),
            source="uk_1881",
            parent_id="p_synth",
            synthetic_combination=1,
        )
        with self.assertRaises(DoubleCombinationError):
            aug.augment(already_synth, force_operator=OP_VERIFIED_COMBINATION)
        with self.assertRaises(DoubleCombinationError):
            aug.compose_pair(already_synth, pool[0])

        # Non-strict mode skips cleanly instead of combining.
        aug_nonstrict = ControlledAugmenter(
            AugmentationPolicy.default_pilot(
                run_seed=11, enable_composition=True
            ).__class__(
                enable_composition=True, strict_refuse_double_combination=False
            ),
            combination_pool=pool,
        )
        res_skip = aug_nonstrict.augment(already_synth, force_operator=OP_VERIFIED_COMBINATION)
        self.assertFalse(res_skip.modified)
        self.assertEqual(res_skip.skipped_reason, "already_synthetic_combination")

        # 2. Within-(lang, source) combination records pair, order, and union.
        res_en = aug.augment(pool[0], force_operator=OP_VERIFIED_COMBINATION)
        self.assertTrue(res_en.modified)
        self.assertEqual(res_en.operator, OP_VERIFIED_COMBINATION)
        self.assertEqual(set(res_en.parent_ids), {"p1", "p2"})
        self.assertEqual(res_en.targets, ("u_smith", "u_wheel"))
        self.assertEqual(res_en.distinct_target_count, 2)
        self.assertTrue(res_en.target_count_changed)
        self.assertEqual(len(res_en.presentation_order), 3)

        # Source without a same-source partner is not combined cross-source.
        res_lonely = aug.augment(pool[2], force_operator=OP_VERIFIED_COMBINATION)
        self.assertFalse(res_lonely.modified)
        self.assertEqual(res_lonely.skipped_reason, "no_eligible_combination_partner")

        # Missing source provenance skips combination.
        no_src = AugmentationRecord("ns1", "blacksmith", "en", ("u_smith",), source=None, parent_id="p_ns")
        res_ns = aug.augment(no_src, force_operator=OP_VERIFIED_COMBINATION)
        self.assertFalse(res_ns.modified)
        self.assertEqual(res_ns.skipped_reason, "missing_source_provenance")

        # Russian & Chinese within-source combinations use script-appropriate connectors.
        res_ru = aug.augment(pool[3], force_operator=OP_VERIFIED_COMBINATION)
        self.assertTrue(res_ru.modified)
        self.assertNotIn("and", res_ru.text)
        res_zh = aug.augment(pool[5], force_operator=OP_VERIFIED_COMBINATION)
        self.assertTrue(res_zh.modified)
        self.assertNotIn(" ", res_zh.text)

        # 3. Explicit genuine same-code pair retains 1 distinct label.
        same_a = AugmentationRecord("sa", "blacksmith", "en", ("u_smith",), source="uk_1881", parent_id="pa")
        same_b = AugmentationRecord("sb", "iron smith", "en", ("u_smith",), source="uk_1881", parent_id="pb")
        res_same = aug.compose_pair(same_a, same_b, allow_same_code_pair=True)
        self.assertTrue(res_same.modified)
        self.assertEqual(res_same.targets, ("u_smith",))
        self.assertEqual(res_same.distinct_target_count, 1)
        self.assertEqual(set(res_same.parent_ids), {"pa", "pb"})

        # 4. Over-capacity (>5 distinct codes) rejected.
        heavy_a = AugmentationRecord("ha", "job a", "en", ("u1", "u2", "u3"), source="uk_1881", parent_id="pha")
        heavy_b = AugmentationRecord("hb", "job b", "en", ("u4", "u5", "u6"), source="uk_1881", parent_id="phb")
        res_cap = aug.compose_pair(heavy_a, heavy_b)
        self.assertFalse(res_cap.modified)
        self.assertEqual(res_cap.skipped_reason, "over_capacity")

        # 5. Overlength (>128 CANINE tokens) rejected.
        long_a = AugmentationRecord("la", "agricultural " * 6 + "worker", "en", ("u1",), source="uk_1881", parent_id="pla")
        long_b = AugmentationRecord("lb", "commercial " * 6 + "traveller", "en", ("u2",), source="uk_1881", parent_id="plb")
        res_len = aug.compose_pair(long_a, long_b)
        self.assertFalse(res_len.modified)
        self.assertEqual(res_len.skipped_reason, "overlength")
        self.assertTrue(res_len.is_overlength)

        # 6. Exclude ambiguous rollups, status-only, junk, doubtful translations.
        for bad_kwargs, expected_reason in (
            ({"is_rollup": True}, "partner_ambiguous_rollup"),
            ({"is_status_only": True}, "partner_status_only"),
            ({"is_junk": True}, "partner_junk_or_no_signal"),
            ({"is_doubtful_translation": True}, "partner_doubtful_translation"),
        ):
            bad_rec = AugmentationRecord(
                "bad", "grocer", "en", ("u_groc",), source="uk_1881", parent_id="p_bad", **bad_kwargs
            )
            r_bad = aug.compose_pair(pool[0], bad_rec)
            self.assertFalse(r_bad.modified)
            self.assertEqual(r_bad.skipped_reason, expected_reason)

        # 7. Held-out key collision rejected.
        held_combo = format_combined_title("blacksmith", "wheelwright", "en", template="{a} and {b}")
        held_keys = {
            make_grouping_key(format_combined_title(a, b, "en", template=tpl), "en")
            for a, b in (("blacksmith", "wheelwright"), ("wheelwright", "blacksmith"))
            for tpl in LANG_CONNECTORS_V1["en"].join_templates
        }
        aug_held = ControlledAugmenter(policy, heldout_grouping_keys=held_keys)
        self.assertIn(make_grouping_key(held_combo, "en"), aug_held.heldout_grouping_keys)
        r_held = aug_held.compose_pair(pool[0], pool[1])
        self.assertFalse(r_held.modified)
        self.assertEqual(r_held.skipped_reason, "heldout_key_collision")

        # 8. Historical English-seeded replay mode (seed 20260514) projects into ru & zh.
        en_seeds = [
            AugmentationRecord("e1", "blacksmith", "en", ("u_smith",), source="core", parent_id="s1"),
            AugmentationRecord("e2", "carpenter", "en", ("u_carp",), source="core", parent_id="s2"),
        ]
        translations = {
            ("s1", "ru"): AugmentationRecord("r1", "кузнец", "ru", ("u_smith",), source="tr", parent_id="s1"),
            ("s2", "ru"): AugmentationRecord("r2", "плотник", "ru", ("u_carp",), source="tr", parent_id="s2"),
            ("s1", "zh"): AugmentationRecord("z1", "铁匠", "zh", ("u_smith",), source="tr", parent_id="s1"),
            ("s2", "zh"): AugmentationRecord("z2", "木匠", "zh", ("u_carp",), source="tr", parent_id="s2"),
        }
        replay_a = aug.generate_historical_en_replay_combinations(
            en_seeds, translations, target_langs=("en", "ru", "zh", "nl"), max_pairs=1, seed=HISTORICAL_REPLAY_SEED
        )
        replay_b = aug.generate_historical_en_replay_combinations(
            en_seeds, translations, target_langs=("en", "ru", "zh", "nl"), max_pairs=1, seed=HISTORICAL_REPLAY_SEED
        )
        self.assertEqual(replay_a, replay_b)
        langs_generated = {r.lang for r in replay_a}
        self.assertEqual(langs_generated, {"en", "ru", "zh"})
        for r in replay_a:
            if r.lang == "zh":
                self.assertNotIn(" ", r.text)
            if r.lang == "ru":
                self.assertNotIn("and", r.text)

        # Audit report sanity check.
        report = aug.audit.to_dict()
        self.assertGreater(report["total_draws"], 0)
        self.assertIn("unmodified_share", report)
        self.assertIn("skip_rate", report)
        self.assertIn("parent_overlap_rate", report)


# ===========================================================================
# 4. N3 Multilingual Negative Pool & Exposure Controller
# ===========================================================================


class TestN3NegativePoolAndExposureController(unittest.TestCase):
    def _build_temp_pool_dir(self, tmpdir: Path) -> Path:
        neg_csv = tmpdir / "multilingual_negatives.csv"
        hp_csv = tmpdir / "hard_positives.csv"
        rf_csv = tmpdir / "rule_fixtures.csv"

        with neg_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "record_id", "text", "lang", "script", "outcome", "source",
                    "origin", "is_synthetic", "generator", "generator_family",
                    "parent_id", "seed", "reviewer", "review_status", "split",
                ]
            )
            w.writerow(["real_1", "asdf qwer", "en", "latin", "no_signal", "uk_1881", "real", "0", "real", "real_ocr_damage", "p_r1", "", "rev_a", "reviewed", "train"])
            w.writerow(["real_2", "ыфва прол", "ru", "cyrillic", "no_signal", "ru_1897", "real", "0", "real", "real_ocr_damage", "p_r2", "", "rev_a", "reviewed", "train"])
            for i in range(20):
                w.writerow([f"syn_lat_{i}", f"qxzwv{i} bnmkl", "en", "latin", "no_signal", "n3_gen", "synthetic", "1", "latin_noise_v1", "latin_char_noise", f"p_s{i}", "42", "rev_b", "reviewed", "train"])
            for i in range(10):
                w.writerow([f"syn_hold_{i}", f"жщъы{i} фцчш", "ru", "cyrillic", "no_signal", "n3_gen", "synthetic", "1", "cyrillic_noise_v1", "heldout_cyrillic_family", f"p_h{i}", "42", "rev_b", "reviewed", "train"])

        with hp_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["record_id", "text", "lang", "outcome", "source", "curies", "reviewer", "split"])
            w.writerow(["hp_1", HARD_POSITIVE_EMBEDDED_NOISE_EXAMPLE, "en", "usable", "constructed_n3", "pst2:22222222-2222-4222-8222-222222222222", "rev_a", "train"])
            w.writerow(["hp_2", "Ag. lab.", "en", "usable", "uk_1881", "pst2:11111111-1111-4111-8111-111111111111", "rev_a", "train"])
            w.writerow(["hp_3", "農", "zh", "usable", "zh_src", "pst2:11111111-1111-4111-8111-111111111111", "rev_a", "train"])
            w.writerow(["hp_4", "PRIVATE 1/16 REGIMENT", "en", "usable", "uk_1881", "pst2:33333333-3333-4333-8333-333333333333", "rev_a", "train"])

        with rf_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["record_id", "text", "lang", "expected_status", "expected_reason", "source"])
            w.writerow(["rf_1", "1234", "en", "no_signal", "digits_only", "free_text"])
            w.writerow(["rf_2", "***", "en", "no_signal", "punctuation_only", "free_text"])

        manifest = {
            "version": "n3_test_v1",
            "files": {
                "multilingual_negatives.csv": {
                    "sha256": compute_file_sha256(neg_csv),
                    "rows": 32,
                },
                "hard_positives.csv": {
                    "sha256": compute_file_sha256(hp_csv),
                    "rows": 4,
                },
                "rule_fixtures.csv": {
                    "sha256": compute_file_sha256(rf_csv),
                    "rows": 2,
                },
            },
        }
        (tmpdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return tmpdir

    def test_loader_validator_read_only_and_integrity_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pool_dir = self._build_temp_pool_dir(Path(tmp))
            before_hashes = {
                p.name: compute_file_sha256(p) for p in pool_dir.iterdir() if p.is_file()
            }

            bundle = load_negative_pool(pool_dir, verify_manifest_hashes=True, strict=True)
            self.assertEqual(len(bundle.negatives), 32)
            self.assertEqual(len(bundle.hard_positives), 4)
            self.assertEqual(len(bundle.rule_fixtures), 2)

            # Dataset files remain byte-for-byte unmodified.
            after_hashes = {
                p.name: compute_file_sha256(p) for p in pool_dir.iterdir() if p.is_file()
            }
            self.assertEqual(before_hashes, after_hashes)

            # Corrupting manifest hash triggers validation failure.
            manifest_path = pool_dir / "manifest.json"
            bad_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            bad_manifest["files"]["hard_positives.csv"]["sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
            with self.assertRaises(NegativePoolValidationError):
                load_negative_pool(pool_dir, verify_manifest_hashes=True, strict=True)

            # Hard positive marked no_signal triggers validation failure.
            hp_path = pool_dir / "hard_positives.csv"
            hp_path.write_text(
                "record_id,text,lang,outcome\nhp_bad,xqz smith 17,en,no_signal\n",
                encoding="utf-8",
            )
            with self.assertRaises(NegativePoolValidationError):
                load_negative_pool(pool_dir, verify_manifest_hashes=False, strict=True)

    def test_synthetic_negative_filtered_when_colliding_with_hard_positive_or_heldout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pool_dir = self._build_temp_pool_dir(Path(tmp))
            neg_csv = pool_dir / "multilingual_negatives.csv"
            with neg_csv.open("a", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                # Collides with hard_positives.csv ('xqz smith 17')
                w.writerow(["syn_col_hp", HARD_POSITIVE_EMBEDDED_NOISE_EXAMPLE, "en", "latin", "no_signal", "n3_gen", "synthetic", "1", "latin_noise_v1", "latin_char_noise", "p_c1", "42", "rev_b", "reviewed", "train"])
                # Collides with heldout grouping key
                w.writerow(["syn_col_ho", "heldout trade title", "en", "latin", "no_signal", "n3_gen", "synthetic", "1", "latin_noise_v1", "latin_char_noise", "p_c2", "42", "rev_b", "reviewed", "train"])

            bundle = load_negative_pool(
                pool_dir,
                verify_manifest_hashes=False,
                heldout_grouping_keys=[make_grouping_key("heldout trade title", "en")],
                strict=True,
            )
            loaded_ids = {r.record_id for r in bundle.negatives}
            self.assertNotIn("syn_col_hp", loaded_ids)
            self.assertNotIn("syn_col_ho", loaded_ids)
            self.assertTrue(any("syn_col_hp" in w for w in bundle.validation_warnings))
            self.assertTrue(any("syn_col_ho" in w for w in bundle.validation_warnings))

    def test_migrated_legacy_gibberish_and_archived_csv_discards_psti_labels(self) -> None:
        self.assertEqual(LEGACY_ASCII_GIBBERISH_PROVENANCE["source_lines"], "406-471")
        s1 = generate_legacy_ascii_gibberish(random.Random(77))
        s2 = generate_legacy_ascii_gibberish(random.Random(77))
        self.assertEqual(s1, s2)
        self.assertTrue(len(s1) > 0)

        recs = generate_legacy_ascii_gibberish_records(5, seed=99)
        self.assertEqual(len(recs), 5)
        for r in recs:
            self.assertEqual(r.targets, ())
            self.assertEqual(r.outcome, STATUS_NO_SIGNAL)
            self.assertTrue(r.is_synthetic)
            self.assertEqual(r.generator_family, "legacy_ascii_gibberish")

        # OCCPAST archived CSV inside /home/alexis/OCCPAST is strictly PROHIBITED under Req 1!
        with self.assertRaises(ProvenanceError):
            load_archived_adversarial_csv(ARCHIVED_ADVERSARIAL_CSV, max_rows=25)

        # A repo-owned synthetic fixture outside OCCPAST discards inherited PSTI/HISCO labels cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            repo_root = Path(tmp) / "pst2-training-pipeline"
            neg_dir = repo_root / "negatives"
            neg_dir.mkdir(parents=True)
            synth_csv = neg_dir / "approved_archived_fixture.csv"
            with synth_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["occ1", "lang", "Adversarial_method", "PSTI_1", "hisco_1"])
                w.writerow(["zqxw vbnm", "ge", "gibberish", "6,0,0,0,0,0,0,0", "-1"])
                w.writerow(["qwer tyui", "se", "gibberish", "6,0,0,0,0,0,0,0", "-1"])
                w.writerow(["hjkl mnbv", "gr", "gibberish", "6,0,0,0,0,0,0,0", "-1"])
            archived, _ = load_archived_adversarial_csv(
                synth_csv,
                max_rows=25,
                allowed_data_root=repo_root,
            )
            self.assertEqual(len(archived), 3)
            for rec in archived:
                self.assertEqual(rec.targets, ())  # Inherited PSTI 6,0,... / HISCO -1 discarded!
                self.assertEqual(rec.origin, "archived_synthetic")
                self.assertTrue(rec.is_synthetic)
                self.assertTrue(rec.is_archived_synthetic)
                self.assertNotIn(rec.lang, {"ge", "se", "gr"})

    def test_exposure_cap_0pct_and_1pct_including_archived_and_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pool_dir = self._build_temp_pool_dir(Path(tmp))
            archived_recs = [
                NegativePoolRecord(
                    record_id=f"arch_{i}",
                    text=f"zqxw{i} vbnm",
                    lang="en",
                    script="latin",
                    pool_kind="archived_synthetic",
                    outcome=STATUS_NO_SIGNAL,
                    source="merged_results.csv",
                    origin="archived_synthetic",
                    is_synthetic=True,
                    generator="archived_gibberish",
                    generator_family="legacy_ascii_gibberish",
                    targets=(),
                    split="train",
                )
                for i in range(20)
            ]
            bundle = load_negative_pool(pool_dir, verify_manifest_hashes=True, strict=True)

            # 1. Default policy has 0% synthetic cap -> 0 synthetic & 0 archived synthetic draws.
            ctrl_0 = NegativeExposureController(
                bundle,
                archived_synthetics=archived_recs,
                policy=NegativeExposurePolicy(
                    max_synthetic_share=0.0,
                    heldout_generator_families=frozenset({"heldout_cyrillic_family"}),
                ),
            )
            plan_0 = ctrl_0.select_training_draws(total_training_draws=1000, epoch=0)
            self.assertEqual(plan_0.audit.total_synthetic_draws, 0)
            self.assertEqual(plan_0.audit.archived_synthetic_draws, 0)
            self.assertEqual(plan_0.audit.realized_synthetic_share, 0.0)
            self.assertEqual(plan_0.audit.real_negative_draws, 2)
            # Heldout generator family excluded from training and routed to stress tests.
            self.assertEqual(len(ctrl_0.stress_test_records()), 10)
            self.assertEqual(plan_0.audit.excluded_by_holdout_count, 10)

            # 2. Pilot cap enforcement rejects > 1% synthetic share.
            with self.assertRaises(ValueError):
                NegativeExposurePolicy(max_synthetic_share=0.05, enforce_pilot_cap=True)

            # 3. Pilot 1% cap counts BOTH new synthetic AND archived synthetic inside <= 1%.
            ctrl_1 = NegativeExposureController(
                bundle,
                archived_synthetics=archived_recs,
                policy=NegativeExposurePolicy(
                    max_synthetic_share=PILOT_MAX_SYNTHETIC_NEGATIVE_SHARE,
                    heldout_generator_families=frozenset({"heldout_cyrillic_family"}),
                    unk_lang_prob=0.5,
                    run_seed=123,
                ),
            )
            plan_1 = ctrl_1.select_training_draws(total_training_draws=1000, epoch=0)
            self.assertLessEqual(plan_1.audit.total_synthetic_draws, 10)
            self.assertEqual(
                plan_1.audit.total_synthetic_draws,
                plan_1.audit.synthetic_negative_draws + plan_1.audit.archived_synthetic_draws,
            )
            self.assertLessEqual(plan_1.audit.realized_synthetic_share, 0.01)
            # Archived synthetics actually participate inside the combined 1% cap.
            self.assertGreater(plan_1.audit.archived_synthetic_draws, 0)
            # Ordinary training draws are separated cleanly from N3 allocation.
            self.assertEqual(
                plan_1.ordinary_training_draws + plan_1.audit.total_negative_draws, 1000
            )

            # 4. Every negative is excluded from multi-job quotas and D1 augmentation.
            for item in plan_1.negative_draws:
                self.assertFalse(item.eligible_for_multi_job_quota)
                self.assertFalse(item.eligible_for_d1_augmentation)
                self.assertEqual(item.occupational_loss_mask, 0)
                self.assertEqual(item.record.targets, ())
                self.assertNotEqual(item.record.generator_family, "heldout_cyrillic_family")

            # Verify D1 augmenter also refuses to augment a negative record.
            d1_aug = ControlledAugmenter(AugmentationPolicy.default_pilot())
            neg_as_d1 = AugmentationRecord(
                "n_check", "asdf qwer", "en", (), is_junk=True, input_status=STATUS_NO_SIGNAL
            )
            d1_res = d1_aug.augment(neg_as_d1, force_operator=OP_OCR_HANDWRITING)
            self.assertFalse(d1_res.modified)
            self.assertEqual(d1_res.skipped_reason, "non_usable_excluded_from_d1")

            # 5. 'xqz smith 17' hard positive preserved as usable with occupational loss active.
            hp_map = {item.record.text: item for item in plan_1.hard_positive_draws}
            self.assertIn(HARD_POSITIVE_EMBEDDED_NOISE_EXAMPLE, hp_map)
            xqz = hp_map[HARD_POSITIVE_EMBEDDED_NOISE_EXAMPLE]
            self.assertEqual(xqz.record.outcome, STATUS_USABLE)
            self.assertEqual(xqz.occupational_loss_mask, 1)
            self.assertEqual(xqz.abstention_target, 0)
            self.assertTrue(xqz.eligible_for_d1_augmentation)

            # 6. Independent unk masking applies to BOTH negatives and hard positives at ~0.5.
            neg_masked = 0
            neg_total = 0
            hp_masked = 0
            hp_total = 0
            for ep in range(40):
                p_ep = ctrl_1.select_training_draws(total_training_draws=1000, epoch=ep)
                neg_masked += p_ep.audit.unk_masked_negative_count
                neg_total += p_ep.audit.total_negative_draws
                hp_masked += p_ep.audit.unk_masked_hard_positive_count
                hp_total += p_ep.audit.hard_positive_draws
            neg_rate = neg_masked / neg_total
            hp_rate = hp_masked / hp_total
            self.assertGreater(neg_rate, 0.35)
            self.assertLess(neg_rate, 0.65)
            self.assertGreater(hp_rate, 0.35)
            self.assertLess(hp_rate, 0.65)

            # 7. Required audit log fields present.
            self.assertTrue(len(plan_1.audit.entries) > 0)
            entry = plan_1.audit.entries[0]
            for field_name in (
                "source", "lang", "script", "generator", "generator_family",
                "parent_id", "seed", "reviewer", "outcome", "repeat_index",
            ):
                self.assertIn(field_name, entry)

    def test_declared_csv_labels_split_recommendations_abstention_none_and_synthetic_flags(self) -> None:
        from histocc.dataloader import TypedOccupationStore
        from histocc.formatter.general_purpose import construct_pst2_v2_formatter
        from histocc.pst2_lookup import PST2Lookup
        from histocc.target_prep import prepare_targets

        with tempfile.TemporaryDirectory() as tmp:
            repo_root = Path(tmp) / "pst2-training-pipeline"
            pool_dir = repo_root / "negatives"
            pool_dir.mkdir(parents=True)

            neg_csv = pool_dir / "multilingual_negatives.csv"
            hp_csv = pool_dir / "hard_positives.csv"
            rf_csv = pool_dir / "rule_fixtures.csv"

            # Exercise repository-declared labels, split_recommendation values, missing reviewer,
            # missing targets ('NA' / ''), and synthetic vs real vs rule origin classification.
            with neg_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(
                    [
                        "record_id", "text", "lang", "script", "outcome", "source",
                        "generator", "generator_family", "parent_id", "seed",
                        "reviewer", "split_recommendation", "curies",
                    ]
                )
                # 1) Unreviewed synthetic candidate in train -> outcome=no_signal, is_synthetic=True, abstention=None -> -1
                w.writerow(["syn_cand_1", "qxzwv bnmkl", "en", "latin", "no_signal_synthetic_candidate", "n3_gen", "latin_char_noise", "latin_char_noise", "p_sc1", "42", "", "train", "NA"])
                # 2) Heldout generator stress -> MUST be excluded from training and routed to stress_test_records!
                w.writerow(["stress_1", "жщъы фцчш", "ru", "cyrillic", "no_signal_synthetic_candidate", "n3_gen", "cyrillic_noise", "cyrillic_stress", "p_st1", "42", "", "heldout_generator_stress", ""])
                # 3) Rule regression test row -> MUST be excluded from training, is_synthetic=False!
                w.writerow(["rule_neg_1", "12345", "en", "non_letter", "no_signal_rule", "rule_suite", "rule", "digits_only", "p_rn1", "", "rev_a", "rule_regression_test", ""])
                # 4) Reviewed real negative in train -> is_synthetic=False, abstention=1
                w.writerow(["real_neg_1", "asdf qwer", "en", "latin", "no_signal_real", "uk_1881", "real", "real_ocr_damage", "p_rl1", "", "rev_a", "train", ""])

            with hp_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(
                    [
                        "record_id", "text", "lang", "outcome", "source",
                        "curies", "pst2_1", "reviewer", "split_recommendation",
                    ]
                )
                # 1) Hard positive in train with missing targets -> safe empty targets, abstention=0, occ_mask=False
                w.writerow(["hp_missing_tgt", HARD_POSITIVE_EMBEDDED_NOISE_EXAMPLE, "en", "usable_hard_positive", "constructed_n3", "", "", "rev_a", "train"])
                # 2) Hard positive in train with CURIE -> resolves via lookup!
                w.writerow(["hp_with_curie", "Ag. lab.", "en", "usable_hard_positive", "uk_1881", "pst2:22222222-2222-4222-8222-222222222222", "", "rev_a", "train"])
                # 3) Hard positive in train with 8-comp code -> canonicalizes to 9-comp!
                w.writerow(["hp_with_8comp", "PRIVATE 1/16 REGIMENT", "en", "usable_hard_positive", "uk_1881", "", "1,1,1,0,0,0,0,0", "rev_a", "train"])
                # 4) Paired hard positive eval -> MUST be excluded from training exposure!
                w.writerow(["hp_eval_only", "農", "zh", "usable_hard_positive", "zh_src", "pst2:11111111-1111-4111-8111-111111111111", "", "rev_a", "paired_hard_positive_eval"])

            with rf_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["record_id", "text", "lang", "expected_status", "expected_reason", "split_recommendation"])
                w.writerow(["rf_1", "1234", "en", "no_signal_rule", "digits_only", "rule_regression_test"])
                w.writerow(["rf_2", "ditto", "en", "needs_context_rule", "source_ditto_mark", "rule_regression_test"])
                w.writerow(["rf_3", "12/34", "en", "needs_review_rule", "mixed_non_letter_symbols", "rule_regression_test"])
                w.writerow(["rf_4", "   ", "en", "missing_rule", "empty_or_whitespace", "rule_regression_test"])

            manifest = {
                "version": "n3_declared_labels_v1",
                "files": {
                    "multilingual_negatives.csv": compute_file_sha256(neg_csv),
                    "hard_positives.csv": {"sha256": compute_file_sha256(hp_csv), "rows": 4},
                    "rule_fixtures.csv": {"sha256": compute_file_sha256(rf_csv), "rows": 4},
                },
            }
            (pool_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            bundle = load_negative_pool(
                pool_dir,
                verify_manifest_hashes=True,
                strict=True,
                allowed_data_root=repo_root,
            )
            neg_by_id = {r.record_id: r for r in bundle.negatives}
            hp_by_id = {r.record_id: r for r in bundle.hard_positives}
            rf_by_id = {r.record_id: r for r in bundle.rule_fixtures}

            # Verify explicit outcome normalization & synthetic flag classification.
            self.assertEqual(neg_by_id["syn_cand_1"].outcome, STATUS_NO_SIGNAL)
            self.assertTrue(neg_by_id["syn_cand_1"].is_synthetic)
            self.assertFalse(neg_by_id["syn_cand_1"].is_reviewed)
            self.assertIsNone(neg_by_id["syn_cand_1"].abstention_target)
            self.assertEqual(neg_by_id["syn_cand_1"].targets, ())
            self.assertTrue(neg_by_id["syn_cand_1"].is_training_eligible_split)

            self.assertEqual(neg_by_id["stress_1"].outcome, STATUS_NO_SIGNAL)
            self.assertTrue(neg_by_id["stress_1"].is_synthetic)
            self.assertFalse(neg_by_id["stress_1"].is_training_eligible_split)

            self.assertEqual(neg_by_id["rule_neg_1"].outcome, STATUS_NO_SIGNAL)
            self.assertFalse(neg_by_id["rule_neg_1"].is_synthetic)
            self.assertEqual(neg_by_id["rule_neg_1"].origin, "rule")
            self.assertFalse(neg_by_id["rule_neg_1"].is_training_eligible_split)

            self.assertEqual(neg_by_id["real_neg_1"].outcome, STATUS_NO_SIGNAL)
            self.assertFalse(neg_by_id["real_neg_1"].is_synthetic)
            self.assertEqual(neg_by_id["real_neg_1"].origin, "real")
            self.assertEqual(neg_by_id["real_neg_1"].abstention_target, 1)
            self.assertTrue(neg_by_id["real_neg_1"].is_training_eligible_split)

            self.assertEqual(hp_by_id["hp_missing_tgt"].outcome, STATUS_USABLE)
            self.assertFalse(hp_by_id["hp_missing_tgt"].is_synthetic)
            self.assertEqual(hp_by_id["hp_missing_tgt"].targets, ())
            self.assertEqual(hp_by_id["hp_missing_tgt"].abstention_target, 0)
            self.assertTrue(hp_by_id["hp_missing_tgt"].is_training_eligible_split)

            self.assertEqual(hp_by_id["hp_eval_only"].outcome, STATUS_USABLE)
            self.assertFalse(hp_by_id["hp_eval_only"].is_training_eligible_split)

            self.assertEqual(rf_by_id["rf_1"].outcome, STATUS_NO_SIGNAL)
            self.assertFalse(rf_by_id["rf_1"].is_synthetic)
            self.assertFalse(rf_by_id["rf_1"].is_training_eligible_split)
            self.assertEqual(rf_by_id["rf_2"].outcome, "needs_context")
            self.assertEqual(rf_by_id["rf_3"].outcome, "needs_review")
            self.assertEqual(rf_by_id["rf_4"].outcome, "missing")

            # Unknown/undeclared outcome label still raises NegativePoolValidationError!
            bad_csv = pool_dir / "bad_labels.csv"
            bad_csv.write_text("record_id,text,lang,outcome\nb1,xyz,en,totally_unknown_label\n", encoding="utf-8")
            from histocc.negative_pool import _parse_csv_records

            with self.assertRaises(NegativePoolValidationError):
                _parse_csv_records(
                    bad_csv,
                    pool_kind="negative",
                    default_outcome=STATUS_NO_SIGNAL,
                    default_origin="synthetic",
                    default_is_synthetic=True,
                )

            # Controller strictly excludes heldout_generator_stress, paired_hard_positive_eval, rule_regression_test!
            ctrl = NegativeExposureController(
                bundle,
                policy=NegativeExposurePolicy(max_synthetic_share=0.01),
            )
            self.assertEqual([r.record_id for r in ctrl.training_real_negatives()], ["real_neg_1"])
            self.assertEqual([r.record_id for r in ctrl.training_synthetic_negatives()], ["syn_cand_1"])
            self.assertEqual([r.record_id for r in ctrl.stress_test_records()], ["stress_1"])
            self.assertEqual(
                [r.record_id for r in ctrl.training_hard_positives()],
                ["hp_missing_tgt", "hp_with_curie", "hp_with_8comp"],
            )
            self.assertEqual([r.record_id for r in ctrl.eval_hard_positives()], ["hp_eval_only"])

            # TypedOccupationStore.with_negative_records:
            # - maps abstention_target=None to -1 (no TypeError!)
            # - handles missing targets safely (occ_mask=False, count=0)
            # - resolves CURIE & 8-comp hard positive targets via lookup
            # - classifies synthetic negatives from multilingual_negatives.csv accurately (is_synthetic_negative=True!)
            # - excludes heldout_generator_stress / paired_hard_positive_eval / rule_regression_test!
            lookup = PST2Lookup.from_mapping(
                {
                    "11111111-1111-4111-8111-111111111111": {"code": "1,1,1,0,0,0,0,0", "name": "farmer"},
                    "22222222-2222-4222-8222-222222222222": {"code": "2,35,4,1,2,0,0,0", "name": "blacksmith"},
                },
                profile=PST2_V2_PROFILE,
            )
            fmt = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
            base_prep = prepare_targets(
                [
                    {
                        "RowID": "ord_1",
                        "lang": "en",
                        "occ1": "farmer & blacksmith",
                        "pst2_1": "1,1,1,0,0,0,0,0",
                        "pst2_2": "2,35,4,1,2,0,0,0",
                        "pst2_3": "",
                        "pst2_4": "",
                        "pst2_5": "",
                    }
                ],
                profile=PST2_V2_PROFILE,
                lookup=lookup,
                formatter=fmt,
            )
            # Pass EVERY record (including heldout/eval/rule rows) directly to test store-level defense-in-depth!
            store = TypedOccupationStore.from_prepared_result(
                base_prep,
                negative_records=list(bundle.negatives) + list(bundle.hard_positives) + list(bundle.rule_fixtures),
                formatter=fmt,
                lookup=lookup,
            )
            idx_by_id = {rid: i for i, rid in enumerate(store.row_ids)}
            self.assertNotIn("stress_1", idx_by_id)
            self.assertNotIn("rule_neg_1", idx_by_id)
            self.assertNotIn("hp_eval_only", idx_by_id)
            self.assertNotIn("rf_1", idx_by_id)

            i_syn = idx_by_id["syn_cand_1"]
            self.assertTrue(bool(store.is_negative[i_syn]))
            self.assertTrue(bool(store.is_synthetic_negative[i_syn]))
            self.assertTrue(bool(store.is_synthetic[i_syn]))
            self.assertEqual(int(store.abstention_targets[i_syn]), -1)  # None -> -1!
            self.assertFalse(bool(store.occupational_loss_mask[i_syn]))

            i_real = idx_by_id["real_neg_1"]
            self.assertTrue(bool(store.is_negative[i_real]))
            self.assertFalse(bool(store.is_synthetic_negative[i_real]))
            self.assertFalse(bool(store.is_synthetic[i_real]))
            self.assertEqual(int(store.abstention_targets[i_real]), 1)

            i_hp_empty = idx_by_id["hp_missing_tgt"]
            self.assertFalse(bool(store.is_negative[i_hp_empty]))
            self.assertFalse(bool(store.occupational_loss_mask[i_hp_empty]))
            self.assertEqual(int(store.distinct_counts[i_hp_empty]), 0)
            self.assertEqual(int(store.abstention_targets[i_hp_empty]), 0)

            i_hp_curie = idx_by_id["hp_with_curie"]
            self.assertTrue(bool(store.occupational_loss_mask[i_hp_curie]))
            self.assertEqual(int(store.distinct_counts[i_hp_curie]), 1)
            self.assertEqual(store.canonical_code_sets[i_hp_curie], ("2,35,4,1,2,0,0,0,0",))

            i_hp_8comp = idx_by_id["hp_with_8comp"]
            self.assertTrue(bool(store.occupational_loss_mask[i_hp_8comp]))
            self.assertEqual(int(store.distinct_counts[i_hp_8comp]), 1)
            self.assertEqual(store.canonical_code_sets[i_hp_8comp], ("1,1,1,0,0,0,0,0,0",))

            # JointStratifiedBatchSampler MUST respect synthetic negative cap (0% -> 0 syn_cand_1 draws!)
            sampler_0 = JointStratifiedBatchSampler(
                store,
                config=JointSamplerConfig(
                    batch_size=4,
                    total_draws=40,
                    seed=7,
                    max_negative_share=0.10,
                    max_synthetic_negative_share=0.0,
                ),
                num_replicas=1,
                rank=0,
            )
            self.assertEqual([r.index for r in sampler_0._real_negative_records], [i_real])
            self.assertEqual([r.index for r in sampler_0._synthetic_negative_records], [i_syn])
            drawn_0 = [idx for batch in sampler_0 for idx in batch]
            self.assertNotIn(i_syn, drawn_0)
            self.assertEqual(sampler_0.last_audit_report.synthetic_negative_draws, 0)

            # With 1% cap (and real negatives disabled), synthetic negative is counted in
            # synthetic_negative_draws (never miscounted as real!) and capped at <= 1%.
            sampler_1 = JointStratifiedBatchSampler(
                store,
                config=JointSamplerConfig(
                    batch_size=10,
                    total_draws=100,
                    seed=7,
                    max_negative_share=0.05,
                    max_synthetic_negative_share=0.01,
                ),
                num_replicas=1,
                rank=0,
                negative_controller=NegativeExposureController(
                    policy=NegativeExposurePolicy(
                        include_real_negatives=False,
                        max_synthetic_share=0.01,
                    )
                ),
            )
            _ = list(sampler_1)
            assert sampler_1.last_audit_report is not None
            self.assertEqual(sampler_1.last_audit_report.synthetic_negative_draws, 1)
            self.assertLessEqual(sampler_1.last_audit_report.synthetic_negative_share, 0.01 + 1e-9)


# ===========================================================================
# 5. D2 Joint Pre-Tokenization Sampler & Exposure Budget
# ===========================================================================


class TestD2JointSamplerAndExposureBudget(unittest.TestCase):
    def _build_synthetic_corpus(self) -> list[SamplerRecordMeta]:
        records: list[SamplerRecordMeta] = []
        idx = 0
        # 40 English singles (core + translations across 20 families)
        for fam_i in range(20):
            records.append(
                SamplerRecordMeta(
                    index=idx, lang="en", source_family=f"fam_en_s_{fam_i}",
                    distinct_code_count=1, is_translation=False, is_synthetic=False,
                )
            )
            idx += 1
            records.append(
                SamplerRecordMeta(
                    index=idx, lang="en", source_family=f"fam_en_s_{fam_i}",
                    distinct_code_count=1, is_translation=True, is_synthetic=False,
                )
            )
            idx += 1

        # 10 English doubles (core + synthetic combos across 10 families)
        for fam_i in range(10):
            records.append(
                SamplerRecordMeta(
                    index=idx, lang="en", source_family=f"fam_en_d_{fam_i}",
                    distinct_code_count=2, is_translation=False, is_synthetic=(fam_i >= 6),
                )
            )
            idx += 1

        # 12 German rows (8 singles, 4 doubles; half translations)
        for fam_i in range(8):
            records.append(
                SamplerRecordMeta(
                    index=idx, lang="de", source_family=f"fam_de_s_{fam_i}",
                    distinct_code_count=1, is_translation=(fam_i % 2 == 1), is_synthetic=False,
                )
            )
            idx += 1
        for fam_i in range(4):
            records.append(
                SamplerRecordMeta(
                    index=idx, lang="de", source_family=f"fam_de_d_{fam_i}",
                    distinct_code_count=2, is_translation=(fam_i % 2 == 1), is_synthetic=False,
                )
            )
            idx += 1

        # 6 Russian rows (4 singles, 2 triples; minority language)
        for fam_i in range(4):
            records.append(
                SamplerRecordMeta(
                    index=idx, lang="ru", source_family=f"fam_ru_s_{fam_i}",
                    distinct_code_count=1, is_translation=True, is_synthetic=False,
                )
            )
            idx += 1
        for fam_i in range(2):
            records.append(
                SamplerRecordMeta(
                    index=idx, lang="ru", source_family=f"fam_ru_t_{fam_i}",
                    distinct_code_count=3, is_translation=False, is_synthetic=False,
                )
            )
            idx += 1

        # 4 negative rows (2 real, 1 new synthetic, 1 archived synthetic)
        records.append(
            SamplerRecordMeta(
                index=idx, lang="en", source_family="neg_real_1", distinct_code_count=0,
                is_negative=True, is_synthetic_negative=False, generator_family="real",
            )
        )
        idx += 1
        records.append(
            SamplerRecordMeta(
                index=idx, lang="ru", source_family="neg_real_2", distinct_code_count=0,
                is_negative=True, is_synthetic_negative=False, generator_family="real",
            )
        )
        idx += 1
        records.append(
            SamplerRecordMeta(
                index=idx, lang="en", source_family="neg_syn_1", distinct_code_count=0,
                is_negative=True, is_synthetic_negative=True, generator_family="latin_noise",
            )
        )
        idx += 1
        records.append(
            SamplerRecordMeta(
                index=idx, lang="en", source_family="neg_arch_1", distinct_code_count=0,
                is_negative=True, is_synthetic_negative=True, is_archived_synthetic_negative=True,
                generator_family="legacy_ascii_gibberish",
            )
        )
        return records

    def test_1rank_vs_4rank_global_plan_sharding_equivalence(self) -> None:
        corpus = self._build_synthetic_corpus()
        cfg = JointSamplerConfig(
            batch_size=4,
            total_draws=64,
            seed=2026,
            drop_last=False,
            phase=PHASE_GENTLE_BOOST,
            multi_code_boost={2: 1.5, 3: 2.0},
            lang_smoothing_alpha=0.7,
            max_repeats_per_family=3,
            max_translation_share=0.40,
            max_synthetic_share=0.05,
        )

        sampler_1 = JointStratifiedBatchSampler(corpus, config=cfg, num_replicas=1, rank=0)
        draws_1 = [idx for batch in sampler_1 for idx in batch]

        samplers_4 = [
            JointStratifiedBatchSampler(corpus, config=cfg, num_replicas=4, rank=r)
            for r in range(4)
        ]
        per_rank_draws = [[idx for batch in s for idx in batch] for s in samplers_4]
        combined_4 = [idx for rank_list in per_rank_draws for idx in rank_list]

        # Exact same global multiset of draws across 1-rank and 4-rank runs!
        self.assertEqual(len(draws_1), 64)
        self.assertEqual(Counter(draws_1), Counter(combined_4))
        # Every rank got exact 16 draws (4 batches of 4).
        for rank_list in per_rank_draws:
            self.assertEqual(len(rank_list), 16)
        # Re-interleaving ranks reconstructs the exact 1-rank global order.
        reconstructed = []
        for pos in range(16):
            for r in range(4):
                reconstructed.append(per_rank_draws[r][pos])
        self.assertEqual(reconstructed, draws_1)

        # Also test uneven total_draws (67) with drop_last=False.
        cfg_uneven = JointSamplerConfig(batch_size=4, total_draws=67, seed=99, drop_last=False)
        s1_u = JointStratifiedBatchSampler(corpus, config=cfg_uneven, num_replicas=1, rank=0)
        d1_u = [idx for batch in s1_u for idx in batch]
        d4_u = [
            idx
            for r in range(4)
            for batch in JointStratifiedBatchSampler(corpus, config=cfg_uneven, num_replicas=4, rank=r)
            for idx in batch
        ]
        self.assertEqual(len(d1_u), 67)
        self.assertEqual(Counter(d1_u), Counter(d4_u))

    def test_hard_family_repeat_cap_translation_synthetic_and_negative_caps(self) -> None:
        corpus = self._build_synthetic_corpus()

        # Binding Req 3: max_multi_code_share up to 1.0 is supported for >=0.90 quota,
        # while enforced quota < 0.90 is rejected immediately with MultiTargetQuotaError!
        cfg_v2_ok = JointSamplerConfig.for_pst2_v2(batch_size=8)
        self.assertGreaterEqual(cfg_v2_ok.min_multi_code_share, MIN_MULTI_TARGET_DRAW_QUOTA)
        self.assertEqual(cfg_v2_ok.max_multi_code_share, 1.0)
        with self.assertRaises(MultiTargetQuotaError):
            JointSamplerConfig(
                min_multi_code_share=0.50,
                enforce_min_multi_target_quota=True,
            )
        with self.assertRaises(ValueError):
            JointSamplerConfig(max_multi_code_share=1.05)

        # Hard family repeat cap enforced even when requested draws exceed cap capacity.
        cfg_cap = JointSamplerConfig(
            batch_size=8,
            total_draws=200,
            seed=7,
            max_repeats_per_family=2,
            max_translation_share=0.25,
            max_synthetic_share=0.04,
            max_negative_share=0.0,
        )
        sampler = JointStratifiedBatchSampler(corpus, config=cfg_cap, num_replicas=1, rank=0)
        drawn = [idx for batch in sampler for idx in batch]
        audit = sampler.last_audit_report
        self.assertIsNotNone(audit)
        assert audit is not None

        fam_counts = Counter(corpus[idx].source_family for idx in drawn)
        self.assertLessEqual(max(fam_counts.values()), 2)
        self.assertEqual(audit.max_family_repeats, max(fam_counts.values()))
        self.assertTrue(audit.cap_exhausted)
        self.assertLessEqual(audit.translation_share, 0.25 + 1e-9)
        self.assertLessEqual(audit.synthetic_share, 0.04 + 1e-9)
        self.assertEqual(audit.negative_draws, 0)

        # Negative cap at 1% includes archived synthetic negatives cleanly.
        cfg_neg = JointSamplerConfig(
            batch_size=10,
            total_draws=200,
            seed=8,
            max_negative_share=0.02,
            max_synthetic_negative_share=0.01,
        )
        sampler_neg = JointStratifiedBatchSampler(corpus, config=cfg_neg, num_replicas=1, rank=0)
        _ = list(sampler_neg)
        audit_neg = sampler_neg.last_audit_report
        assert audit_neg is not None
        self.assertLessEqual(audit_neg.negative_share, 0.02 + 1e-9)
        self.assertLessEqual(audit_neg.synthetic_negative_share, 0.01 + 1e-9)

    def test_single_process_epoch_advancement_and_resume_cursor(self) -> None:
        corpus = self._build_synthetic_corpus()
        cfg = JointSamplerConfig(batch_size=4, total_draws=40, seed=55, auto_advance_epoch=True)
        sampler = JointStratifiedBatchSampler(corpus, config=cfg, num_replicas=1, rank=0)

        # Single-process iteration without calling set_epoch advances epoch deterministically.
        ep0 = [idx for batch in sampler for idx in batch]
        ep1 = [idx for batch in sampler for idx in batch]
        self.assertEqual(sampler.epoch, 2)
        self.assertNotEqual(ep0, ep1)

        # Explicit set_epoch(0) replays epoch 0 identically.
        sampler.set_epoch(0)
        ep0_replay = [idx for batch in sampler for idx in batch]
        self.assertEqual(ep0, ep0_replay)

        # Cursor resume partway through epoch 0 matches remaining batches exactly.
        full_batches = list(sampler.iter_rank_batches(epoch=0))
        sampler.set_epoch(0)
        sampler.set_cursor(3)
        resumed_batches = list(sampler)
        self.assertEqual(resumed_batches, full_batches[3:])

        # state_dict / load_state_dict round-trip.
        sampler.set_epoch(4)
        sampler.set_step(1234)
        sampler.set_cursor(2)
        state = sampler.state_dict()
        sampler_restored = JointStratifiedBatchSampler(corpus, config=cfg, num_replicas=1, rank=0)
        sampler_restored.load_state_dict(state)
        self.assertEqual(sampler_restored.state_dict(), state)

        # Legacy DistributedLanguageBalancedSampler / LanguageBalancedBatchSampler also advances in 1-proc.
        self.assertIs(LanguageBalancedBatchSampler, DistributedLanguageBalancedSampler)
        ds = _SimpleRecordsDataset(
            [{"lang": "en"} for _ in range(12)] + [{"lang": "ru"} for _ in range(12)]
        )
        legacy_sampler = DistributedLanguageBalancedSampler(
            ds, batch_size=4, num_replicas=1, rank=0, seed=42
        )
        l_ep0 = list(legacy_sampler)
        l_ep1 = list(legacy_sampler)
        self.assertEqual(legacy_sampler.epoch, 2)
        self.assertNotEqual(l_ep0, l_ep1)
        legacy_sampler.set_epoch(0)
        self.assertEqual(list(legacy_sampler), l_ep0)

    def test_gentle_boost_vs_final_phase_natural_deployment_mix(self) -> None:
        corpus = self._build_synthetic_corpus()
        # Ordinary natural stats: 68 ordinary rows -> 52 singles, 16 multi-code (~23.5%), 6 ru (~8.8%).
        cfg = JointSamplerConfig(
            batch_size=8,
            total_draws=200,
            seed=17,
            phase=PHASE_GENTLE_BOOST,
            multi_code_boost={2: 2.0, 3: 3.0},
            max_multi_code_share=0.45,
            lang_smoothing_alpha=0.5,
            max_synthetic_share=0.05,
            final_natural_start_epoch=2,
            final_natural_synthetic_share=0.0,
        )
        sampler = JointStratifiedBatchSampler(corpus, config=cfg, num_replicas=1, rank=0)

        # Epoch 0 (gentle_boost): boosted multi-code & smoothed minority language ('ru').
        plan_boost = sampler.build_global_plan(epoch=0)
        self.assertEqual(plan_boost.phase, PHASE_GENTLE_BOOST)
        self.assertGreater(plan_boost.audit_report.multi_code_share, 0.30)
        self.assertLessEqual(plan_boost.audit_report.multi_code_share, 0.46)

        # Epoch 2 (>= final_natural_start_epoch): returns to natural deployment mix & 0% synthetic.
        plan_final = sampler.build_global_plan(epoch=2)
        self.assertEqual(plan_final.phase, PHASE_FINAL_NATURAL)
        self.assertEqual(plan_final.audit_report.synthetic_draws, 0)
        self.assertLess(plan_final.audit_report.multi_code_share, plan_boost.audit_report.multi_code_share)
        self.assertAlmostEqual(plan_final.audit_report.multi_code_share, 16 / 68, delta=0.04)
        self.assertLess(
            plan_final.audit_report.language_shares["ru"],
            plan_boost.audit_report.language_shares["ru"],
        )

    def test_exposure_budget_estimator_matches_plan_slurm_schedule(self) -> None:
        # Plan D2 check: 4 ranks x 512 batch x 150,000 steps with late grad accum 2/4/8
        # at 50k/75k/100k -> 1,228,800,000 (~1.23 billion) examples seen.
        est = estimate_exposure_budget(
            num_train_rows=300_000,
            num_distinct_families=41_478,
            num_multi_code_families=7_007,
            per_gpu_batch_size=512,
            world_size=4,
            max_steps=150_000,
            grad_accum_steps=1,
            late_phase_schedule=[(50_000, 2), (75_000, 4), (100_000, 8)],
            multi_code_share=0.20,
            synthetic_share=0.02,
            negative_share=0.01,
        )
        self.assertEqual(est.global_micro_batch_size, 2048)
        self.assertEqual(est.total_examples_seen, 1_228_800_000)
        self.assertEqual(len(est.step_phases), 4)
        self.assertGreater(est.mean_draws_per_family, 29_000)
        self.assertGreater(len(est.warnings), 0)

        # Binding 90% multi-target window check (20,000 steps * 2048 * 0.90 = 36,864,000).
        quota_est = estimate_exposure_budget(
            num_train_rows=300_000,
            num_distinct_families=41_478,
            num_multi_code_families=7_007,
            per_gpu_batch_size=512,
            world_size=4,
            max_steps=20_000,
            grad_accum_steps=1,
            multi_code_share=0.90,
        )
        self.assertEqual(quota_est.total_examples_seen, 40_960_000)
        self.assertAlmostEqual(quota_est.expected_multi_code_draws, 36_864_000.0)
        self.assertFalse(any("below_binding_multi_target_quota" in w for w in quota_est.warnings))
        # Sub-0.90 multi-code share emits explicit below_binding_multi_target_quota warning!
        self.assertTrue(any("below_binding_multi_target_quota" in w for w in est.warnings))

    def test_pre_tokenization_selection_mid_epoch_restart_and_n3_integration(self) -> None:
        # 1. Prove sampling operates strictly BEFORE tokenization (never invokes __getitem__).
        class _NoTokenizeDataset:
            def __init__(self, frame: dict[str, list[object]]) -> None:
                self.frame = frame

            def __len__(self) -> int:
                return len(self.frame["lang"])

            def __getitem__(self, idx: int) -> object:
                raise AssertionError(f"Sampler must NOT call __getitem__({idx}) during planning!")

        dict_frame = {
            "lang": ["en"] * 12 + ["de"] * 8,
            "source_family": [f"f_{i}" for i in range(20)],
            "distinct_code_count": [1] * 16 + [2] * 4,
            "is_translation": [0] * 20,
            "synthetic_combination": [0] * 20,
        }
        no_tok_ds = _NoTokenizeDataset(dict_frame)
        sampler = JointStratifiedBatchSampler(
            no_tok_ds,
            config=JointSamplerConfig(batch_size=4, total_draws=20, seed=101),
            num_replicas=1,
            rank=0,
        )
        full_batches = list(sampler.iter_rank_batches(epoch=0))
        self.assertEqual(len(full_batches), 5)

        # 2. Mid-epoch interruption saves exact active epoch & consumed cursor for Package E restarts.
        sampler.set_epoch(0)
        consumed_first: list[list[int]] = []
        for batch in sampler:
            consumed_first.append(batch)
            if len(consumed_first) == 2:
                mid_state = sampler.state_dict()
                break
        self.assertEqual(mid_state["epoch"], 0)
        self.assertEqual(mid_state["cursor"], 2)

        resumed = JointStratifiedBatchSampler(
            no_tok_ds,
            config=JointSamplerConfig(batch_size=4, total_draws=20, seed=101),
            num_replicas=1,
            rank=0,
        )
        resumed.load_state_dict(mid_state)
        self.assertEqual(len(resumed), 3)
        consumed_rest = list(resumed)
        self.assertEqual(consumed_first + consumed_rest, full_batches)
        # After finishing epoch 0 cleanly, epoch auto-advances to 1 and cursor resets to 0.
        self.assertEqual(resumed.epoch, 1)
        self.assertEqual(resumed.state_dict()["cursor"], 0)

        # 3. Direct integration of NegativePoolRecord objects + NegativeExposureController bounds.
        mixed_records: list[object] = [
            {"lang": "en", "source_family": f"ord_{i}", "targets": [f"pst2:u{i}"]}
            for i in range(95)
        ] + [
            NegativePoolRecord(
                record_id="neg_real_a", text="asdf qwer", lang="en", script="latin",
                pool_kind="negative", outcome=STATUS_NO_SIGNAL, source="uk",
                origin="real", is_synthetic=False, generator="real",
                generator_family="real_damage", split="train",
            ),
            NegativePoolRecord(
                record_id="neg_syn_a", text="zqxw vbnm", lang="en", script="latin",
                pool_kind="negative", outcome=STATUS_NO_SIGNAL, source="n3",
                origin="synthetic", is_synthetic=True, generator="gen_v1",
                generator_family="latin_noise", split="train",
            ),
            NegativePoolRecord(
                record_id="neg_hold_a", text="жщъы фцчш", lang="ru", script="cyrillic",
                pool_kind="negative", outcome=STATUS_NO_SIGNAL, source="n3",
                origin="synthetic", is_synthetic=True, generator="gen_ru",
                generator_family="heldout_ru_noise", split="train",
            ),
        ]
        neg_ctrl = NegativeExposureController(
            policy=NegativeExposurePolicy(
                max_synthetic_share=0.01,
                include_real_negatives=False,
                heldout_generator_families=frozenset({"heldout_ru_noise"}),
            )
        )
        ds_mixed = _SimpleRecordsDataset(mixed_records)  # type: ignore[arg-type]
        sampler_n3 = JointStratifiedBatchSampler(
            ds_mixed,
            config=JointSamplerConfig(batch_size=10, total_draws=100, seed=77),
            num_replicas=1,
            rank=0,
            negative_controller=neg_ctrl,
        )
        drawn_n3 = [idx for batch in sampler_n3 for idx in batch]
        audit_n3 = sampler_n3.last_audit_report
        assert audit_n3 is not None
        self.assertLessEqual(audit_n3.synthetic_negative_share, 0.01 + 1e-9)
        # Real negatives disabled by controller policy, and heldout family excluded.
        self.assertNotIn(95, drawn_n3)
        self.assertNotIn(97, drawn_n3)

    def test_staged_floor_per_rank_including_partial_microbatch(self):
        corpus = [SamplerRecordMeta(index=i, lang="en", source_family=str(i),
                                    distinct_code_count=1 + i % 2, source_dataset="src")
                  for i in range(240)]
        cfg = JointSamplerConfig.for_pst2_v2(batch_size=10, total_draws=81, drop_last=False, seed=7)
        for rank in range(3):
            sampler = JointStratifiedBatchSampler(corpus, config=cfg, num_replicas=3, rank=rank)
            for stage, expected in enumerate((.90, .50, .20)):
                sampler.set_quota_stage(stage)
                batches = list(sampler.iter_rank_batches(epoch=4))
                self.assertEqual([len(b) for b in batches], [10, 10, 7])
                self.assertEqual(sum(i % 2 for i in batches[0]), int(10 * expected))
                for batch in batches:
                    self.assertGreaterEqual(sum(i % 2 for i in batch) / len(batch), expected)
            sampler.set_quota_stage(None)
            self.assertEqual(sampler.active_quota, .90)

    def test_binding_090_multi_occupation_quota_preflight_infeasibility_and_repeat_accounting(self) -> None:
        """Verify Req 3: pre-training infeasibility checks fail BEFORE training starts,
        realized draws >= 0.90 across DDP ranks + grad_accum + negatives + augmentation,
        and per-language / per-source / per-family repeat accounting is retained."""
        from concurrent.futures import ThreadPoolExecutor
        from histocc.dataloader import (
            BatchTokenizingCollator,
            PreparedOccupationDataset,
            TypedOccupationStore,
        )
        from histocc.formatter.general_purpose import construct_pst2_v2_formatter
        from histocc.pst2_lookup import PST2Lookup
        from histocc.target_prep import prepare_targets

        # 1. Pre-training infeasibility failures BEFORE training starts:
        # (a) Zero >=2-occupation rows in pool -> raises MultiTargetQuotaError in __init__!
        single_only = [
            SamplerRecordMeta(
                index=i, lang="en", source_family=f"fam_{i}", distinct_code_count=1, source_dataset="src_a"
            )
            for i in range(20)
        ]
        with self.assertRaises(MultiTargetQuotaError) as ctx_empty:
            JointStratifiedBatchSampler(
                single_only,
                config=JointSamplerConfig.for_pst2_v2(batch_size=4, total_draws=20, seed=1),
            )
        self.assertEqual(ctx_empty.exception.audit.get("reason"), "no_multi_target_rows_in_pool")

        # (b) Conflicting max_negative_share (> 0.10 forces multi-occ < 0.90) -> fails in __init__!
        corpus = self._build_synthetic_corpus()
        with self.assertRaises(MultiTargetQuotaError) as ctx_neg:
            JointStratifiedBatchSampler(
                corpus,
                config=JointSamplerConfig.for_pst2_v2(
                    batch_size=10,
                    total_draws=100,
                    max_negative_share=0.20,
                    max_synthetic_negative_share=0.0,
                    seed=2,
                ),
            )
        self.assertEqual(ctx_neg.exception.audit.get("reason"), "conflicting_negative_share_cap")

        # (c) Conflicting max_repeats_per_family caps achievable multi-occ draws below required -> fails in __init__!
        with self.assertRaises(MultiTargetQuotaError) as ctx_fam:
            JointStratifiedBatchSampler(
                corpus,
                config=JointSamplerConfig.for_pst2_v2(
                    batch_size=10,
                    total_draws=100,
                    max_repeats_per_family=1,  # Only 16 multi-occ families exist, need >= 90 draws!
                    seed=3,
                ),
            )
        self.assertEqual(
            ctx_fam.exception.audit.get("reason"),
            "insufficient_achievable_multi_target_draws",
        )

        # (d) Conflicting max_synthetic_share when all multi-occ rows are synthetic -> fails in __init__!
        synth_only_multi = [
            SamplerRecordMeta(
                index=i,
                lang="en",
                source_family=f"fam_{i}",
                distinct_code_count=2 if i < 10 else 1,
                is_synthetic=(i < 10),
                source_dataset="src_syn",
            )
            for i in range(20)
        ]
        with self.assertRaises(MultiTargetQuotaError):
            JointStratifiedBatchSampler(
                synth_only_multi,
                config=JointSamplerConfig.for_pst2_v2(
                    batch_size=10,
                    total_draws=40,
                    max_synthetic_share=0.10,
                    seed=4,
                ),
            )

        # (e) Batch / rank drop_last geometry yielding 0 batches -> fails in __init__!
        with self.assertRaises(MultiTargetQuotaError) as ctx_geom:
            JointStratifiedBatchSampler(
                corpus,
                config=JointSamplerConfig.for_pst2_v2(
                    batch_size=32,
                    total_draws=40,
                    drop_last=True,
                    seed=5,
                ),
                num_replicas=4,
                rank=0,
            )
        self.assertEqual(ctx_geom.exception.audit.get("reason"), "zero_effective_draws")

        # 2. End-to-end realized >=0.90 quota across PreparedOccupationDataset + ControlledAugmenter
        #    + negatives + BatchTokenizingCollator + multi-worker parallel fetch + 4-rank DDP sharding!
        lookup = PST2Lookup.from_mapping(
            {
                "11111111-1111-4111-8111-111111111111": {"code": "1,1,1,0,0,0,0,0", "name": "farmer"},
                "22222222-2222-4222-8222-222222222222": {"code": "2,35,4,1,2,0,0,0", "name": "blacksmith"},
                "33333333-3333-4333-8333-333333333333": {"code": "4,2,1,0,0,0,0,0", "name": "baker"},
            },
            profile=PST2_V2_PROFILE,
        )
        fmt = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
        raw_rows = []
        for i in range(30):
            lang = ("en", "de", "ru")[i % 3]
            src = ("census_core", "llm_train_accepted")[i % 2]
            is_multi = i < 12
            raw_rows.append(
                {
                    "RowID": f"row_{i}",
                    "lang": lang,
                    "occ1": f"farmer & baker {i}" if is_multi else f"farmer {i}",
                    "source": src,
                    "source_dataset": src,
                    "family_id": f"fam_{i % 15}",
                    "pst2_1": "1,1,1,0,0,0,0,0",
                    "pst2_2": "4,2,1,0,0,0,0,0" if is_multi else "",
                    "pst2_3": "2,35,4,1,2,0,0,0" if (is_multi and i % 4 == 0) else "",
                    "pst2_4": "",
                    "pst2_5": "",
                }
            )
        prepared = prepare_targets(raw_rows, profile=PST2_V2_PROFILE, lookup=lookup, formatter=fmt)
        neg_recs = [
            NegativePoolRecord(
                record_id=f"neg_{j}",
                text=f"zqxw {j}",
                lang="en",
                script="latin",
                pool_kind="negative",
                outcome=STATUS_NO_SIGNAL,
                source="neg_pool",
                origin="synthetic" if j % 2 else "real",
                is_synthetic=bool(j % 2),
                generator="gen_v1",
                generator_family="latin_noise",
                split="train",
            )
            for j in range(6)
        ]
        store = TypedOccupationStore.from_prepared_result(
            prepared,
            negative_records=neg_recs,
            formatter=fmt,
        )
        aug = ControlledAugmenter(
            AugmentationPolicy.default_pilot(run_seed=42, unk_lang_prob=0.1, enable_composition=True)
        )
        aug.register_combination_pool(store.to_augmentation_records())
        ds = PreparedOccupationDataset(
            store=store,
            formatter=fmt,
            training=True,
            controlled_augmenter=aug,
        )
        collator = BatchTokenizingCollator(
            tokenizer=None,
            num_classes_flat=store.num_classes_flat,
            max_input_len=128,
            return_tensors="np",
        )

        # Multi-rank DDP (world_size=4) + grad_accum_steps=2 + capped negatives (5% total, 1% synthetic).
        world_size = 4
        batch_size = 10
        grad_accum = 2
        cfg = JointSamplerConfig.for_pst2_v2(
            batch_size=batch_size,
            grad_accum_steps=grad_accum,
            total_draws=160,
            seed=2026,
            drop_last=True,
            max_negative_share=0.05,
            max_synthetic_negative_share=0.01,
            lang_smoothing_alpha=0.75,
        )

        # Simulate 4 ranks AND 4 concurrent DataLoader workers per rank calling ds[idx] + collator!
        rank_samplers = [
            JointStratifiedBatchSampler(ds, config=cfg, num_replicas=world_size, rank=r)
            for r in range(world_size)
        ]
        rank_batches_collated: list[list[dict[str, object]]] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for r, sampler_r in enumerate(rank_samplers):
                plan_r = sampler_r.build_global_plan(epoch=0)
                self.assertTrue(plan_r.audit_report.quota_met)
                self.assertGreaterEqual(plan_r.audit_report.overall_multi_code_share, 0.90)
                self.assertGreaterEqual(plan_r.audit_report.per_rank_min_multi_share, 0.90)
                self.assertGreaterEqual(plan_r.audit_report.per_global_batch_min_multi_share, 0.90)
                self.assertLessEqual(plan_r.audit_report.negative_share, 0.05 + 1e-9)
                self.assertLessEqual(plan_r.audit_report.synthetic_negative_share, 0.01 + 1e-9)

                # Verify per-language, per-source, and per-family repeat accounting!
                audit_dict = plan_r.audit_report.to_dict()
                self.assertIn("language_repeat_stats", audit_dict)
                self.assertIn("source_repeat_stats", audit_dict)
                self.assertIn("family_repeat_stats", audit_dict)
                self.assertIn("family_repeat_counts", audit_dict)
                self.assertIn("top_repeated_families", audit_dict)
                for lg in ("en", "de", "ru"):
                    self.assertIn(lg, audit_dict["language_repeat_stats"])
                    lg_stat = audit_dict["language_repeat_stats"][lg]
                    self.assertGreater(lg_stat["draws"], 0)
                    self.assertGreaterEqual(lg_stat["mean_family_repeats"], 1.0)
                for src in ("census_core", "llm_train_accepted"):
                    self.assertIn(src, audit_dict["source_repeat_stats"])
                    self.assertGreater(audit_dict["source_repeat_stats"][src]["draws"], 0)
                self.assertGreater(len(audit_dict["family_repeat_counts"]), 0)
                self.assertGreaterEqual(audit_dict["family_repeat_stats"]["max"], 1.0)

                collated_r = []
                for idx_batch in sampler_r.iter_rank_batches(epoch=0):
                    fetched = list(pool.map(ds.__getitem__, idx_batch))
                    collated = collator(fetched)
                    gnc = collated["gold_num_codes"]
                    occ_m = collated["occupational_loss_mask"]
                    realized_multi = int(((gnc >= 2) & occ_m).sum())
                    realized_total = int(len(gnc))
                    self.assertGreaterEqual(
                        realized_multi / realized_total,
                        0.90 - 1e-12,
                        f"Rank {r} micro-batch diluted below 0.90: {realized_multi}/{realized_total}",
                    )
                    collated_r.append(collated)
                rank_batches_collated.append(collated_r)

        # Verify EVERY global optimizer step (union across 4 ranks x grad_accum=2) has >=0.90 realized multi-occ!
        n_rank_batches = len(rank_batches_collated[0])
        self.assertGreater(n_rank_batches, 0)
        for step_start in range(0, n_rank_batches, grad_accum):
            opt_multi = 0
            opt_total = 0
            for r in range(world_size):
                for b_i in range(step_start, min(step_start + grad_accum, n_rank_batches)):
                    cb = rank_batches_collated[r][b_i]
                    gnc = cb["gold_num_codes"]
                    occ_m = cb["occupational_loss_mask"]
                    opt_multi += int(((gnc >= 2) & occ_m).sum())
                    opt_total += int(len(gnc))
            self.assertGreaterEqual(opt_multi / opt_total, 0.90 - 1e-12)

    @unittest.skipUnless(HAS_TORCH, "torch not available in pure-Python sandbox")
    def test_torch_sampler_inheritance_and_real_multiprocess_dataloader_quota(self) -> None:
        import torch
        from torch.utils.data import DataLoader

        corpus = self._build_synthetic_corpus()
        sampler = JointStratifiedBatchSampler(
            corpus,
            config=JointSamplerConfig.for_pst2_v2(batch_size=10, total_draws=80, seed=11),
            num_replicas=2,
            rank=0,
        )
        self.assertIsInstance(sampler, torch.utils.data.Sampler)

        class _TensorMetaDS(torch.utils.data.Dataset):
            def __init__(self, recs):
                self.records = recs

            def __len__(self):
                return len(self.records)

            def __getitem__(self, idx):
                r = self.records[idx]
                return {
                    "gold_num_codes": torch.tensor(0 if r.is_negative else r.distinct_code_count, dtype=torch.long),
                    "occupational_loss_mask": torch.tensor(not r.is_negative, dtype=torch.bool),
                }

        ds = _TensorMetaDS(corpus)
        loader = DataLoader(ds, batch_sampler=sampler, num_workers=2)
        total_multi = 0
        total_rows = 0
        for batch in loader:
            is_m = (batch["gold_num_codes"] >= 2) & batch["occupational_loss_mask"]
            b_multi = int(is_m.sum().item())
            b_tot = int(is_m.numel())
            self.assertGreaterEqual(b_multi / b_tot, 0.90 - 1e-12)
            total_multi += b_multi
            total_rows += b_tot
        self.assertGreater(total_rows, 0)
        self.assertGreaterEqual(total_multi / total_rows, 0.90 - 1e-12)


if __name__ == "__main__":
    unittest.main()
