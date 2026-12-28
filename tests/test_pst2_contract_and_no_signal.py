"""Focused tests for OCCPAST Package A (A0-A2) and N (N1-N2) contracts.

Compatible with both ``pytest`` and ``python3 -m unittest``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import unicodedata

from format_preds import (
    deserialize_formatted_entries,
    format_predictions,
    serialize_formatted_entries,
)
from histocc.input_profiles import (
    LEGACY_HISCO_PROFILE,
    LEGACY_PST2_V1_PROFILE,
    PST2_V2_PROFILE,
    build_model_input,
    default_profile_for_system,
    get_input_profile,
    is_missing_raw_value,
    make_grouping_key,
    normalize_input_text,
    normalize_language_tag,
    read_csv_kwargs_no_na_coercion,
)
from histocc.no_signal import (
    DEFAULT_FREE_TEXT_POLICY,
    HISCO_PASSTHROUGH_POLICY,
    NO_SIGNAL_POLICY_VERSION,
    STATUS_MISSING,
    STATUS_NEEDS_CONTEXT,
    STATUS_NEEDS_REVIEW,
    STATUS_NO_SIGNAL,
    STATUS_USABLE,
    MixedSymbolRule,
    SourceDictionaryEntry,
    SourcePolicy,
    make_free_text_policy,
    make_numeric_id_policy,
    screen_batch,
    screen_input,
)
from histocc.pst2_lookup import (
    CANONICAL_PST2_CODE_WIDTH,
    LEGACY_PST2_V1_LOOKUP_SHA256,
    PST2_NO_SIGNAL_SINGLETON_CURIE,
    PST2_NO_SIGNAL_SINGLETON_UUID,
    PST2_V2_LOOKUP_SHA256,
    CheckpointLookupCompatibilityError,
    LookupConflictError,
    LookupDigestMismatchError,
    LookupValidationError,
    PST2Lookup,
    canonicalize_pst2_code,
    canonicalize_pst2_targets,
    compute_file_sha256,
    format_pst2_curies,
    load_legacy_pst2_lookup,
    load_pst2_v2_lookup,
    parse_pst2_curies,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
LEGACY_LOOKUP_PATH = REPO_ROOT / "predictions" / "occpast" / "updatedPST2CodeDict.json"
SIBLING_V2_LOOKUP_PATH = REPO_ROOT.parent / "pst2-training-pipeline" / "PST2_Code_Lookup.json"
HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_TORCH_AND_PANDAS = (
    HAS_PANDAS
    and importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


def _sample_v2_lookup_dict() -> dict[str, dict[str, str]]:
    """Small realistic PST2 v2 fixture covering 8-comp, 9-comp, multi-digit, singleton, and TBD."""
    return {
        "11111111-1111-4111-8111-111111111111": {
            "code": "1,1,1,0,0,0,0,0",
            "name": "Animal products and husbandry",
        },
        "22222222-2222-4222-8222-222222222222": {
            "code": "2,35,4,1,2,0,0,0",
            "name": "blacksmith",
        },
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
            "code": "5,3,0,0,0,0,0,0",
            "name": "On the move",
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


class TestInputProfilesA1(unittest.TestCase):
    def test_pst2_v2_preserves_punctuation_case_diacritics_scripts_and_literal_na(self):
        cases = [
            ("smith/baker", "smith/baker"),
            ("Smith,Clerk", "Smith,Clerk"),
            ("O’Neill", "O’Neill"),
            ("[weaver]", "[weaver]"),
            ("  Ag.   lab.  ", "Ag. lab."),
            ("WINE & SPIRIT AGENT", "WINE & SPIRIT AGENT"),
            ("host: clerk; tailor", "host: clerk; tailor"),
            ("農、工（修）", "農、工（修）"),
            ("foo[SEP]bar", "foo[SEP]bar"),
            ("NA", "NA"),
            ("na", "na"),
            ("cultivateur-propriétaire", "cultivateur-propriétaire"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_input_text(raw, profile=PST2_V2_PROFILE), expected)

    def test_unicode_nfc_equivalence(self):
        nfc = unicodedata.normalize("NFC", "café propriétaire")
        nfd = unicodedata.normalize("NFD", "café propriétaire")
        self.assertNotEqual(nfc, nfd)

        prep_nfc = build_model_input(nfc, lang="fr", profile=PST2_V2_PROFILE)
        prep_nfd = build_model_input(nfd, lang="FR", profile=PST2_V2_PROFILE)
        self.assertEqual(prep_nfc.normalized_text, prep_nfd.normalized_text)
        self.assertEqual(prep_nfc.model_input, prep_nfd.model_input)
        self.assertEqual(prep_nfc.model_input, f"fr[SEP]{nfc}")

    def test_missing_values_handled_safely_without_na_coercion(self):
        self.assertTrue(is_missing_raw_value(None))
        self.assertTrue(is_missing_raw_value(float("nan")))
        self.assertFalse(is_missing_raw_value("NA"))
        self.assertFalse(is_missing_raw_value(""))
        self.assertEqual(normalize_input_text(None, profile=PST2_V2_PROFILE), "")
        self.assertEqual(normalize_input_text(float("nan"), profile=PST2_V2_PROFILE), "")
        self.assertEqual(normalize_input_text("NA", profile=PST2_V2_PROFILE), "NA")
        kwargs = read_csv_kwargs_no_na_coercion()
        self.assertIs(kwargs["keep_default_na"], False)
        self.assertIs(kwargs["na_filter"], False)

    def test_legacy_profiles_preserve_archived_behavior(self):
        self.assertEqual(default_profile_for_system("hisco").name, LEGACY_HISCO_PROFILE)
        self.assertEqual(default_profile_for_system("pst").name, LEGACY_PST2_V1_PROFILE)

        # Legacy CLI stage removes , ; : . / \ while pst2_v2 keeps them.
        self.assertEqual(
            normalize_input_text("Smith, metal/wood.", profile=LEGACY_PST2_V1_PROFILE, stage="cli"),
            "Smith metalwood",
        )
        self.assertEqual(
            normalize_input_text("Smith, metal/wood.", profile=PST2_V2_PROFILE, stage="cli"),
            "Smith, metal/wood.",
        )

        # Legacy model stage lowercases & transliterates while pst2_v2 preserves case & accents.
        self.assertEqual(
            normalize_input_text("Bäcker", profile=LEGACY_PST2_V1_PROFILE, stage="model"),
            "backer",
        )
        self.assertEqual(
            normalize_input_text("Bäcker", profile=PST2_V2_PROFILE, stage="model"),
            "Bäcker",
        )

    def test_preserve_line_breaks_versioned_exception(self):
        raw = "  baker \r\n\t butcher  \n  tailor "
        self.assertEqual(
            normalize_input_text(raw, profile=PST2_V2_PROFILE, preserve_line_breaks=False),
            "baker butcher tailor",
        )
        self.assertEqual(
            normalize_input_text(raw, profile=PST2_V2_PROFILE, preserve_line_breaks=True),
            "baker\nbutcher\ntailor",
        )

    def test_overlength_truncation_tracking_and_language_normalization(self):
        long_title = "agricultural labourer and " * 10 + "final_clause_blacksmith"
        prep = build_model_input(long_title, lang=None, profile=PST2_V2_PROFILE, max_input_len=128)
        self.assertEqual(prep.normalized_lang, "unk")
        self.assertTrue(prep.is_overlength)
        self.assertGreater(prep.truncated_token_count, 0)
        self.assertEqual(prep.raw_text, long_title)
        self.assertTrue(prep.model_input.startswith("unk[SEP]"))

        # Custom tokenizer measurement path without breaking tokenizers.
        class _DummyTokenizer:
            def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False):
                return list(range(len(text) + (2 if add_special_tokens else 0)))

        prep_tok = build_model_input(
            "smith/baker",
            lang=" EN ",
            profile=PST2_V2_PROFILE,
            tokenizer=_DummyTokenizer(),
            max_input_len=128,
        )
        self.assertEqual(prep_tok.length_source, "tokenizer")
        self.assertFalse(prep_tok.is_overlength)
        self.assertEqual(prep_tok.truncated_token_count, 0)

        self.assertEqual(normalize_language_tag(""), "unk")
        self.assertEqual(normalize_language_tag("NA"), "unk")
        self.assertEqual(normalize_language_tag("  FR "), "fr")

    def test_grouping_key_separate_from_model_text(self):
        k1 = make_grouping_key("  Smith, Baker ", "EN")
        k2 = make_grouping_key("smith, baker", "en")
        self.assertEqual(k1, k2)
        self.assertNotEqual(
            normalize_input_text("Smith, Baker", profile=PST2_V2_PROFILE),
            k1[1],
        )

    def test_unknown_profile_rejected(self):
        with self.assertRaises(ValueError):
            get_input_profile("nonexistent_profile")


class TestPST2LookupAndCanonicalTargetsA0A2(unittest.TestCase):
    def test_canonical_9_component_padding_and_validation(self):
        self.assertEqual(canonicalize_pst2_code("1,1,1,0,0,0,0,0"), "1,1,1,0,0,0,0,0,0")
        self.assertEqual(canonicalize_pst2_code("2,35,4,1,2,0,0,0"), "2,35,4,1,2,0,0,0,0")
        self.assertEqual(canonicalize_pst2_code("3,5,13,1,4,1,2,7,1"), "3,5,13,1,4,1,2,7,1")

        with self.assertRaises(LookupValidationError):
            canonicalize_pst2_code("TBD")
        with self.assertRaises(LookupValidationError):
            canonicalize_pst2_code("1,2,TBD,0,0,0,0,0")
        with self.assertRaises(LookupValidationError):
            canonicalize_pst2_code("1,2,3,4,5")  # fewer than 8 components rejected in v2
        with self.assertRaises(LookupValidationError):
            canonicalize_pst2_code("1,2,3,4,5,6,7,8,9,10")  # exceeds 9
        with self.assertRaises(LookupValidationError):
            canonicalize_pst2_code("1,-1,0,0,0,0,0,0")

    def test_v2_lookup_round_trip_excludes_tbd_and_preserves_exact_external_codes(self):
        lookup = PST2Lookup.from_mapping(_sample_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        self.assertEqual(lookup.code_width, CANONICAL_PST2_CODE_WIDTH)
        self.assertEqual(lookup.size, 8)
        self.assertEqual(len(lookup.excluded_tbd), 1)
        self.assertIsNone(lookup.resolve_uuid("99999999-9999-4999-8999-999999999999"))

        # Round-trip every assigned UUID (both 8-component and 9-component widths).
        for rec in lookup.records:
            self.assertEqual(len(rec.machine_code.split(",")), 9)
            by_uid = lookup.require_uuid(rec.curie)
            by_machine = lookup.resolve_machine_code(rec.machine_code, allow_8_to_9_pad=False)
            self.assertEqual(by_uid, rec)
            self.assertEqual(by_machine, rec)
            self.assertEqual(lookup.resolve_code_to_uri(rec.machine_code), rec.curie)
            self.assertEqual(lookup.resolve_code_to_exact_external_code(rec.machine_code), rec.exact_code)

        # 8-component external code preserved verbatim; 9-component preserved verbatim.
        rec8 = lookup.require_uuid("22222222-2222-4222-8222-222222222222")
        self.assertEqual(rec8.exact_code, "2,35,4,1,2,0,0,0")
        self.assertEqual(rec8.machine_code, "2,35,4,1,2,0,0,0,0")
        self.assertEqual(
            lookup.resolve_code_to_exact_external_code("2,35,4,1,2,0,0,0,0"),
            "2,35,4,1,2,0,0,0",
        )

        rec9 = lookup.require_uuid("33333333-3333-4333-8333-333333333333")
        self.assertEqual(rec9.exact_code, "3,5,13,1,4,1,2,7,1")
        self.assertEqual(rec9.machine_code, "3,5,13,1,4,1,2,7,1")

        # No trailing-zero guessing in PST2 v2: an unknown child does NOT resolve to a parent.
        self.assertIsNone(lookup.resolve_machine_code("1,1,1,99,0,0,0,0,0"))
        self.assertIsNone(lookup.resolve_machine_code("1,1,1"))

        # Singleton UUID resolves dynamically to 5,6,0,0,0,0,0,0 in v2 (NOT 5,3,0,0,0,0,0,0).
        singleton = lookup.resolve_singleton_no_signal()
        self.assertEqual(singleton.curie, PST2_NO_SIGNAL_SINGLETON_CURIE)
        self.assertEqual(singleton.exact_code, "5,6,0,0,0,0,0,0")
        self.assertEqual(singleton.machine_code, "5,6,0,0,0,0,0,0,0")

    def test_lookup_rejects_digest_mismatch_and_conflicting_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            lookup_path = Path(tmp) / "lookup.json"
            lookup_path.write_text(json.dumps(_sample_v2_lookup_dict()), encoding="utf-8")
            actual_sha = compute_file_sha256(lookup_path)

            # Matching digest succeeds.
            loaded = PST2Lookup.from_json_file(
                lookup_path,
                profile=PST2_V2_PROFILE,
                expected_sha256=actual_sha,
            )
            self.assertEqual(loaded.sha256, actual_sha)

            # Mismatched digest fails loudly even when counts/shapes agree.
            with self.assertRaises(LookupDigestMismatchError):
                PST2Lookup.from_json_file(
                    lookup_path,
                    profile=PST2_V2_PROFILE,
                    expected_sha256="0" * 64,
                )

            # Conflicting machine codes (8-component + 9-component trailing-zero collision).
            conflicting = {
                "aaaa": {"code": "1,1,1,0,0,0,0,0", "name": "node A"},
                "bbbb": {"code": "1,1,1,0,0,0,0,0,0", "name": "node B"},
            }
            with self.assertRaises(LookupConflictError):
                PST2Lookup.from_mapping(conflicting, profile=PST2_V2_PROFILE)

            # Duplicate UUID in list/table form rejected.
            dup_list_path = Path(tmp) / "dup_list.json"
            dup_list_path.write_text(
                json.dumps(
                    [
                        {"uuid": "aaaa", "code": "1,0,0,0,0,0,0,0", "name": "A"},
                        {"uuid": "aaaa", "code": "2,0,0,0,0,0,0,0", "name": "A2"},
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(LookupConflictError):
                PST2Lookup.from_json_file(dup_list_path, profile=PST2_V2_PROFILE)

    def test_checkpoint_lookup_compatibility_checks(self):
        v2_lookup = PST2Lookup.from_mapping(_sample_v2_lookup_dict(), profile=PST2_V2_PROFILE)

        # Matching metadata passes.
        v2_lookup.verify_checkpoint_compatibility(
            {
                "lookup_sha256": v2_lookup.sha256,
                "input_profile": PST2_V2_PROFILE,
                "code_width": 9,
                "key": {r.index: r.machine_code for r in v2_lookup.records},
            },
            require_digest=True,
        )

        # Mismatched digest fails even if key/shape match.
        with self.assertRaises(LookupDigestMismatchError):
            v2_lookup.verify_checkpoint_compatibility(
                {"lookup_sha256": "f" * 64, "code_width": 9},
                require_digest=True,
            )

        # Archived v1 checkpoint profile cannot silently use v2 lookup.
        with self.assertRaises(CheckpointLookupCompatibilityError):
            v2_lookup.verify_checkpoint_compatibility(
                {"input_profile": LEGACY_PST2_V1_PROFILE, "code_width": 8}
            )

        # Unknown code in checkpoint key rejected.
        with self.assertRaises(CheckpointLookupCompatibilityError):
            v2_lookup.verify_checkpoint_compatibility(
                {"key": {0: "9,9,9,9,9,9,9,9,9"}}
            )

    def test_legacy_archived_lookup_round_trip_and_singleton_code(self):
        self.assertTrue(LEGACY_LOOKUP_PATH.exists(), f"Missing legacy lookup at {LEGACY_LOOKUP_PATH}")
        legacy_lookup = load_legacy_pst2_lookup(
            LEGACY_LOOKUP_PATH,
            expected_sha256=LEGACY_PST2_V1_LOOKUP_SHA256,
        )
        self.assertEqual(legacy_lookup.size, 4133)
        self.assertEqual(legacy_lookup.code_width, 8)
        self.assertEqual(legacy_lookup.profile, LEGACY_PST2_V1_PROFILE)

        # In legacy lookup, ea390331 is 5,3,0,0,0,0,0,0 (changed to 5,6,0,0,0,0,0,0 in v2).
        legacy_singleton = legacy_lookup.resolve_singleton_no_signal()
        self.assertEqual(legacy_singleton.exact_code, "5,3,0,0,0,0,0,0")

        # Every archived UUID round-trips cleanly.
        for rec in legacy_lookup.records:
            self.assertEqual(legacy_lookup.resolve_machine_code(rec.exact_code), rec)

    @unittest.skipUnless(
        SIBLING_V2_LOOKUP_PATH.exists(),
        "Sibling PST2_Code_Lookup.json not accessible in current environment",
    )
    def test_real_v2_lookup_full_4733_uuid_round_trip(self):
        v2_lookup = load_pst2_v2_lookup(
            SIBLING_V2_LOOKUP_PATH,
            expected_sha256=PST2_V2_LOOKUP_SHA256,
        )
        self.assertEqual(v2_lookup.size, 4733)
        self.assertEqual(v2_lookup.code_width, 9)
        self.assertEqual(len(v2_lookup.excluded_tbd), 1)
        nine_comp = [r for r in v2_lookup.records if len(r.exact_code.split(",")) == 9]
        self.assertEqual(len(nine_comp), 5)
        for rec in v2_lookup.records:
            self.assertEqual(v2_lookup.resolve_machine_code(rec.machine_code, allow_8_to_9_pad=False), rec)
            self.assertEqual(v2_lookup.require_uuid(rec.curie), rec)
        self.assertEqual(v2_lookup.resolve_singleton_no_signal().exact_code, "5,6,0,0,0,0,0,0")

    def test_canonicalize_pst2_targets_dedup_overflow_and_quarantine(self):
        lookup = PST2Lookup.from_mapping(_sample_v2_lookup_dict(), profile=PST2_V2_PROFILE)

        # [A, A, B] -> 2 distinct sorted UUIDs, had_duplicates=True.
        res_dup = canonicalize_pst2_targets(
            ["2,35,4,1,2,0,0,0", "2,35,4,1,2,0,0,0", "1,1,1,0,0,0,0,0", None, None],
            lookup,
            curies="pst2:22222222-2222-4222-8222-222222222222;pst2:11111111-1111-4111-8111-111111111111;occmod:99",
        )
        self.assertEqual(res_dup.disposition, "valid")
        self.assertEqual(res_dup.distinct_count, 2)
        self.assertTrue(res_dup.had_duplicates)
        self.assertEqual(
            res_dup.distinct_uuids,
            ("11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"),
        )
        self.assertEqual(res_dup.foreign_curies, ("occmod:99",))
        self.assertEqual(
            res_dup.padded_slots,
            ("1,1,1,0,0,0,0,0,0", "2,35,4,1,2,0,0,0,0", None, None, None),
        )

        # Constructed pair covering both 8-component and 9-component widths.
        res_pair = canonicalize_pst2_targets(
            ["3,5,13,1,4,1,2,7,1", "2,35,4,1,2,0,0,0", None, None, None],
            lookup,
        )
        self.assertEqual(res_pair.disposition, "valid")
        self.assertEqual(
            res_pair.distinct_exact_codes,
            ("2,35,4,1,2,0,0,0", "3,5,13,1,4,1,2,7,1"),
        )
        self.assertEqual(
            res_pair.distinct_machine_codes,
            ("2,35,4,1,2,0,0,0,0", "3,5,13,1,4,1,2,7,1"),
        )

        # 6th slot triggers explicit overflow (never silently truncated to 5).
        six_slots = [
            "1,1,1,0,0,0,0,0",
            "2,35,4,1,2,0,0,0",
            "3,5,13,1,4,1,2,7,1",
            "4,2,1,0,0,0,0,0",
            "4,3,1,0,0,0,0,0",
            "4,4,1,0,0,0,0,0",
        ]
        res_overflow = canonicalize_pst2_targets(six_slots, lookup, slot_capacity=5)
        self.assertEqual(res_overflow.disposition, "overflow")
        self.assertTrue(res_overflow.is_overflow)
        self.assertEqual(res_overflow.distinct_count, 6)
        self.assertIn("overflow", res_overflow.issues)
        self.assertEqual(res_overflow.padded_slots, (None, None, None, None, None))

        # TBD, missing-middle, and curie-slot mismatch trigger explicit quarantine.
        res_tbd = canonicalize_pst2_targets(["TBD", None, None, None, None], lookup)
        self.assertEqual(res_tbd.disposition, "quarantined")
        self.assertIn("tbd", res_tbd.issues)

        res_mid = canonicalize_pst2_targets(
            ["1,1,1,0,0,0,0,0", None, "4,2,1,0,0,0,0,0", None, None],
            lookup,
        )
        self.assertEqual(res_mid.disposition, "quarantined")
        self.assertIn("missing_middle", res_mid.issues)

        res_mismatch = canonicalize_pst2_targets(
            ["1,1,1,0,0,0,0,0", None, None, None, None],
            lookup,
            curies="pst2:44444444-4444-4444-8444-444444444444",
        )
        self.assertEqual(res_mismatch.disposition, "quarantined")
        self.assertIn("curie_slot_mismatch", res_mismatch.issues)

        # CURIE parse/format helpers match scripts/lib/curies.ts semantics.
        uuids, foreign = parse_pst2_curies("pst2:b;psti:1-1-0;pst2:a;pst2:b;occmod:7")
        self.assertEqual(uuids, ["b", "a"])
        self.assertEqual(foreign, ["psti:1-1-0", "occmod:7"])
        self.assertEqual(format_pst2_curies(uuids), "pst2:a;pst2:b")

    def test_pst2_v2_rejects_stale_occpast_lookup_paths_legacy_digest_and_fixes_builder(self):
        from histocc.formatter.constants import EOS_IDX
        from histocc.provenance import ProvenanceError
        from histocc.pst2_lookup import build_pst2_v2_formatter

        # Stale OCCPAST lookup path rejected in pst2_v2 even when expected_sha256 is omitted.
        with self.assertRaises(ProvenanceError):
            PST2Lookup.from_json_file(
                LEGACY_LOOKUP_PATH,
                profile=PST2_V2_PROFILE,
                expected_sha256=None,
            )

        # Even a renamed copy of the archived legacy v1 lookup in /tmp is rejected by digest under pst2_v2.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            copied_legacy = tmp_path / "renamed_v2_lookup.json"
            copied_legacy.write_bytes(LEGACY_LOOKUP_PATH.read_bytes())
            with self.assertRaises(LookupDigestMismatchError):
                PST2Lookup.from_json_file(
                    copied_legacy,
                    profile=PST2_V2_PROFILE,
                    expected_sha256=None,
                )

            # Valid synthetic v2 lookup outside allowed_data_root is rejected when containment is requested.
            valid_outside = tmp_path / "outside_lookup.json"
            valid_outside.write_text(json.dumps(_sample_v2_lookup_dict()), encoding="utf-8")
            allowed_root = tmp_path / "allowed_repo"
            allowed_root.mkdir()
            with self.assertRaises(ProvenanceError):
                PST2Lookup.from_json_file(
                    valid_outside,
                    profile=PST2_V2_PROFILE,
                    allowed_data_root=allowed_root,
                )

            # Inside allowed_root succeeds cleanly.
            valid_inside = allowed_root / "PST2_Code_Lookup.json"
            valid_inside.write_text(json.dumps(_sample_v2_lookup_dict()), encoding="utf-8")
            loaded_in = PST2Lookup.from_json_file(
                valid_inside,
                profile=PST2_V2_PROFILE,
                allowed_data_root=allowed_root,
            )
            self.assertEqual(loaded_in.code_width, 9)

            # Disallowed code_width=8 rejected under pst2_v2.
            with self.assertRaises(LookupValidationError):
                PST2Lookup.from_json_file(
                    valid_inside,
                    profile=PST2_V2_PROFILE,
                    code_width=8,
                )

        # Obsolete OCCPAST directories rejected before reading.
        for bad_path in (
            REPO_ROOT / "Data" / "Key.csv",
            REPO_ROOT / "histocc" / "Data" / "Key.csv",
            REPO_ROOT / "predictions" / "OLD_PST_data" / "lookup.json",
        ):
            with self.subTest(bad_path=str(bad_path)):
                with self.assertRaises(ProvenanceError):
                    PST2Lookup.from_json_file(bad_path, profile=PST2_V2_PROFILE)

        # build_pst2_v2_formatter() returns a real fixed-width zero-padded 9-component 5-slot formatter.
        fmt = build_pst2_v2_formatter()
        self.assertEqual(fmt.slot_capacity, 5)
        self.assertEqual(fmt.block_size, 9)
        self.assertTrue(fmt.fixed_width_zero_pad)
        self.assertTrue(fmt.strict_fixed_width)
        self.assertTrue(fmt.stop_on_pad_block)
        enc = fmt.transform_label("2,35,4,1,2,0,0,0")
        self.assertIsNotNone(enc)
        self.assertNotIn(EOS_IDX, enc[:-1].astype(int).tolist())
        self.assertEqual(fmt.clean_pred(enc), "2,35,4,1,2,0,0,0,0")
        with self.assertRaises(LookupValidationError):
            build_pst2_v2_formatter(slot_capacity=6)
        with self.assertRaises(LookupValidationError):
            build_pst2_v2_formatter(block_size=8)

        # SourceDictionaryEntry rejects >5 UUIDs.
        with self.assertRaises(ValueError):
            SourceDictionaryEntry(uuids=tuple(f"u{i}" for i in range(6)))


class TestNoSignalRoutingN1N2(unittest.TestCase):
    def setUp(self):
        self.v2_lookup = PST2Lookup.from_mapping(_sample_v2_lookup_dict(), profile=PST2_V2_PROFILE)
        self.legacy_lookup = load_legacy_pst2_lookup(
            LEGACY_LOOKUP_PATH,
            expected_sha256=LEGACY_PST2_V1_LOOKUP_SHA256,
        )

    def test_step1_missing_empty_whitespace_and_literal_na_preservation(self):
        for raw in (None, float("nan"), "", "   ", "\t\n", "\u00a0\u3000"):
            with self.subTest(raw=raw):
                d = screen_input(raw, policy=DEFAULT_FREE_TEXT_POLICY, lookup=self.v2_lookup)
                self.assertEqual(d.input_status, STATUS_MISSING)
                self.assertTrue(d.skip_encoder)
                self.assertEqual(d.codes, ())
                self.assertEqual(d.uris, ())
                self.assertIsNone(d.learned_score)
                self.assertEqual(d.decision_method, "rule")
                self.assertEqual(d.policy_version, NO_SIGNAL_POLICY_VERSION)
                self.assertEqual(d.scheme_digest, self.v2_lookup.sha256)

        # Literal "NA" is NOT coerced to missing!
        d_na_default = screen_input("NA", policy=DEFAULT_FREE_TEXT_POLICY, lookup=self.v2_lookup)
        self.assertEqual(d_na_default.input_status, STATUS_USABLE)
        self.assertEqual(d_na_default.raw_text, "NA")

        # Source-specific policy can explicitly handle literal "NA" as placeholder -> needs_context.
        na_policy = make_free_text_policy(source_placeholders=("NA", "N/A"))
        d_na_source = screen_input("NA", policy=na_policy, lookup=self.v2_lookup)
        self.assertEqual(d_na_source.input_status, STATUS_NEEDS_CONTEXT)
        self.assertEqual(d_na_source.reason, "source_placeholder")
        self.assertEqual(d_na_source.codes, ())
        self.assertIsNone(d_na_source.learned_score)

    def test_step2_source_configured_ditto_continuation_and_numeric_id_vs_free_text(self):
        num_policy = make_numeric_id_policy(
            ditto_marks=('"', "〃", "do."),
            continuation_signs=("//",),
            source_placeholders=("---",),
            source_dictionary={
                "101": "agricultural labourer",
                "999": SourceDictionaryEntry(
                    input_status=STATUS_USABLE,
                    reason="source_dictionary_mapped",
                    uuids=("22222222-2222-4222-8222-222222222222",),
                ),
            },
        )

        # Same numeric text "1234" follows different policies!
        d_num_unknown = screen_input("1234", policy=num_policy, lookup=self.v2_lookup)
        self.assertEqual(d_num_unknown.input_status, STATUS_NEEDS_CONTEXT)
        self.assertEqual(d_num_unknown.reason, "source_numeric_id")
        self.assertTrue(d_num_unknown.skip_encoder)
        self.assertEqual(d_num_unknown.codes, ())
        self.assertIsNone(d_num_unknown.learned_score)

        d_free = screen_input("1234", policy=DEFAULT_FREE_TEXT_POLICY, lookup=self.v2_lookup)
        self.assertEqual(d_free.input_status, STATUS_NO_SIGNAL)
        self.assertEqual(d_free.reason, "digits_only")
        self.assertTrue(d_free.skip_encoder)
        self.assertEqual(d_free.codes, ())

        # Source dictionary maps known numeric ID to text or direct UUID.
        d_mapped_text = screen_input("101", policy=num_policy, lookup=self.v2_lookup)
        self.assertEqual(d_mapped_text.input_status, STATUS_USABLE)
        self.assertEqual(d_mapped_text.decision_method, "source_dictionary")
        self.assertEqual(d_mapped_text.resolved_text, "agricultural labourer")
        self.assertFalse(d_mapped_text.skip_encoder)

        d_mapped_uuid = screen_input("999", policy=num_policy, lookup=self.v2_lookup)
        self.assertEqual(d_mapped_uuid.decision_method, "source_dictionary")
        self.assertTrue(d_mapped_uuid.skip_encoder)
        self.assertEqual(d_mapped_uuid.codes, ("2,35,4,1,2,0,0,0",))
        self.assertEqual(d_mapped_uuid.uris, ("pst2:22222222-2222-4222-8222-222222222222",))

        # Ditto marks & continuation signs return needs_context (never guess previous job).
        for mark in ('"', "〃", "do."):
            d_ditto = screen_input(mark, policy=num_policy, lookup=self.v2_lookup)
            self.assertEqual(d_ditto.input_status, STATUS_NEEDS_CONTEXT)
            self.assertEqual(d_ditto.reason, "source_ditto_mark")
            self.assertEqual(d_ditto.codes, ())

        d_cont = screen_input("//", policy=num_policy, lookup=self.v2_lookup)
        self.assertEqual(d_cont.input_status, STATUS_NEEDS_CONTEXT)
        self.assertEqual(d_cont.reason, "source_continuation_sign")

    def test_step3_digits_only_across_numeral_systems_and_punctuation_only(self):
        digit_cases = ["1234", "12 34", "１２３", "١٢٣", "१२३", " 0042\u00a099 "]
        for raw in digit_cases:
            with self.subTest(raw=raw):
                d = screen_input(raw, policy=DEFAULT_FREE_TEXT_POLICY, lookup=self.v2_lookup)
                self.assertEqual(d.input_status, STATUS_NO_SIGNAL)
                self.assertEqual(d.reason, "digits_only")
                self.assertTrue(d.skip_encoder)
                self.assertEqual(d.codes, ())
                self.assertEqual(d.uris, ())
                self.assertIsNone(d.learned_score)

        punct_cases = ["***", "...", "?!?", "-", "—", "（…）", " ? ! "]
        for raw in punct_cases:
            with self.subTest(raw=raw):
                d = screen_input(raw, policy=DEFAULT_FREE_TEXT_POLICY, lookup=self.v2_lookup)
                self.assertEqual(d.input_status, STATUS_NO_SIGNAL)
                self.assertEqual(d.reason, "punctuation_only")
                self.assertTrue(d.skip_encoder)
                self.assertEqual(d.codes, ())
                self.assertEqual(d.uris, ())
                self.assertIsNone(d.learned_score)

    def test_step4_mixed_symbols_routed_to_review_not_no_signal(self):
        singleton_policy = make_free_text_policy(emit_singleton_on_no_signal=True)
        for raw in ("12/34", "£5", "+++", "$100", "12-34", "--- 123 ---", "50%"):
            with self.subTest(raw=raw):
                d = screen_input(raw, policy=singleton_policy, lookup=self.v2_lookup)
                self.assertEqual(d.input_status, STATUS_NEEDS_REVIEW)
                self.assertEqual(d.reason, "mixed_non_letter_symbols")
                self.assertTrue(d.skip_encoder)
                # Must NEVER emit singleton UUID for needs_review!
                self.assertEqual(d.codes, ())
                self.assertEqual(d.uris, ())
                self.assertIsNone(d.learned_score)

        # Documented source rule can explicitly handle a mixed-symbol pattern.
        wage_policy = make_free_text_policy(
            mixed_symbol_rules=(
                MixedSymbolRule(
                    name="gbp_wage",
                    pattern=r"£\d+",
                    entry=SourceDictionaryEntry(
                        input_status=STATUS_NEEDS_CONTEXT,
                        reason="source_wage_column_shift",
                    ),
                ),
            )
        )
        d_wage = screen_input("£5", policy=wage_policy, lookup=self.v2_lookup)
        self.assertEqual(d_wage.input_status, STATUS_NEEDS_CONTEXT)
        self.assertEqual(d_wage.reason, "source_wage_column_shift")
        self.assertEqual(d_wage.decision_method, "source_rule:gbp_wage")

    def test_step5_protects_all_hard_positives_and_multilingual_titles(self):
        hard_positives = [
            "Ag. lab.",
            "M.D.",
            "PRIVATE 1/16 REGIMENT",
            "...SERVANT",
            "農",
            "smith/baker",
            "retired",
            "xqz smith 17",
            "furnace man",
            "O’Neill",
            "[weaver]",
            "WINE & SPIRIT AGENT",
            "cultivateur-propriétaire",
            "Stadtrat,Kirchenpfleger, Rittmeister",
            "слесарь",
            "大工",
            "købmand",
            "skräddare",
            "krawiec",
            "bracciante",
            "jornalero",
            "Bäcker",
            "no stated occupation",
            "1st mate",
        ]
        for raw in hard_positives:
            with self.subTest(raw=raw):
                d = screen_input(raw, policy=DEFAULT_FREE_TEXT_POLICY, lookup=self.v2_lookup)
                self.assertEqual(d.input_status, STATUS_USABLE)
                self.assertEqual(d.reason, "usable_text")
                self.assertFalse(d.skip_encoder)
                self.assertEqual(d.codes, ())
                self.assertEqual(d.uris, ())
                self.assertIsNone(d.learned_score)

    def test_singleton_uuid_opt_in_is_dynamic_and_default_is_empty(self):
        # Default policy: empty codes & URIs.
        d_default = screen_input("***", policy=DEFAULT_FREE_TEXT_POLICY, lookup=self.v2_lookup)
        self.assertEqual(d_default.codes, ())
        self.assertEqual(d_default.uris, ())

        # Explicit opt-in against PST2 v2 lookup -> 5,6,0,0,0,0,0,0 (machine 5,6,0,0,0,0,0,0,0).
        opt_in = make_free_text_policy(emit_singleton_on_no_signal=True)
        d_v2 = screen_input("***", policy=opt_in, lookup=self.v2_lookup)
        self.assertEqual(d_v2.input_status, STATUS_NO_SIGNAL)
        self.assertEqual(d_v2.codes, ("5,6,0,0,0,0,0,0",))
        self.assertEqual(d_v2.machine_codes, ("5,6,0,0,0,0,0,0,0",))
        self.assertEqual(d_v2.uris, (PST2_NO_SIGNAL_SINGLETON_CURIE,))
        self.assertIsNone(d_v2.learned_score)

        # Same opt-in against legacy lookup dynamically resolves to 5,3,0,0,0,0,0,0 (never hardcoded!).
        d_v1 = screen_input("***", policy=opt_in, lookup=self.legacy_lookup)
        self.assertEqual(d_v1.codes, ("5,3,0,0,0,0,0,0",))
        self.assertEqual(d_v1.uris, (PST2_NO_SIGNAL_SINGLETON_CURIE,))

        # Opt-in without an active lookup fails loudly rather than hardcoding a numeric code.
        with self.assertRaises(ValueError):
            screen_input("***", policy=opt_in, lookup=None)

    def test_hisco_isolation_and_policy_cache_keys(self):
        with self.assertRaises(ValueError):
            SourcePolicy(system="hisco", emit_singleton_on_no_signal=True)

        d_hisco = screen_input("***", policy=HISCO_PASSTHROUGH_POLICY, lookup=self.v2_lookup)
        self.assertEqual(d_hisco.input_status, STATUS_USABLE)
        self.assertEqual(d_hisco.reason, "hisco_passthrough")
        self.assertFalse(d_hisco.skip_encoder)
        self.assertEqual(d_hisco.codes, ())
        self.assertEqual(d_hisco.uris, ())
        self.assertIsNone(d_hisco.scheme_digest)

        # Cache key distinguishes policies and scheme digests.
        k_free = DEFAULT_FREE_TEXT_POLICY.cache_key(scheme_digest=self.v2_lookup.sha256)
        k_num = make_numeric_id_policy().cache_key(scheme_digest=self.v2_lookup.sha256)
        k_sing = make_free_text_policy(emit_singleton_on_no_signal=True).cache_key(
            scheme_digest=self.v2_lookup.sha256
        )
        self.assertEqual(len({k_free, k_num, k_sing}), 3)

    def test_screen_batch_preserves_exact_count_and_order(self):
        batch = ["", "1234", "***", "12/34", "smith/baker", "NA", "農"]
        decisions = screen_batch(batch, policy=DEFAULT_FREE_TEXT_POLICY, lookup=self.v2_lookup)
        self.assertEqual(len(decisions), len(batch))
        self.assertEqual(
            [d.input_status for d in decisions],
            [
                STATUS_MISSING,
                STATUS_NO_SIGNAL,
                STATUS_NO_SIGNAL,
                STATUS_NEEDS_REVIEW,
                STATUS_USABLE,
                STATUS_USABLE,
                STATUS_USABLE,
            ],
        )


class TestFormatPredsV2AndLegacyParity(unittest.TestCase):
    def test_format_preds_v2_preserves_punctuation_metadata_and_hisco_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_path = tmp_path / "PST2_Code_Lookup.json"
            lookup_path.write_text(json.dumps(_sample_v2_lookup_dict()), encoding="utf-8")
            lookup_sha = compute_file_sha256(lookup_path)

            pst_csv = tmp_path / "jobs_predictions_pst_v2.csv"
            pst_csv.write_text(
                "occ1,occ1_raw,lang,conf,pst_1,pst_2,input_status,reason,decision_method,policy_version,uris\n"
                '"en[SEP]smith/baker","smith/baker",en,0.91,"2,35,4,1,2,0,0,0,0","3,5,13,1,4,1,2,7,1",usable,usable_text,model,pst2_no_signal_v1,""\n'
                '"en[SEP]***","***",en,"","","",no_signal,punctuation_only,rule,pst2_no_signal_v1,"[]"\n'
                '"en[SEP]1234","1234",en,0.99,"","",no_signal,digits_only,rule,pst2_no_signal_v1,"[""pst2:ea390331-c0b0-438a-bb7d-8633eb790e2c""]"\n',
                encoding="utf-8",
            )
            hisco_csv = tmp_path / "jobs_predictions_hisco.csv"
            hisco_csv.write_text(
                "occ1,occ1_raw,conf,hisco_1\n"
                '"en[SEP]smith/baker","smith/baker",0.88,83110\n',
                encoding="utf-8",
            )

            entries, stats = format_predictions(
                hisco_csv_path=hisco_csv,
                pst2_csv_path=pst_csv,
                pst2_lookup_json_path=lookup_path,
                profile=PST2_V2_PROFILE,
                expected_lookup_sha256=lookup_sha,
            )

            self.assertEqual(stats.failures, 0)
            self.assertEqual(stats.scheme_digest, lookup_sha)
            self.assertEqual(stats.profile, PST2_V2_PROFILE)
            serialized = serialize_formatted_entries(entries)

            # Row 1: slash preserved ("smith/baker"), exact 8- and 9-component external codes,
            # plus isolated HISCO prediction on the same entry.
            smith = serialized[0]
            self.assertEqual(smith["string"], "smith/baker")
            self.assertEqual(len(smith["predictions"]), 2)
            pst_pred, hisco_pred = smith["predictions"]
            self.assertEqual(pst_pred["system"], "pst")
            self.assertEqual(
                pst_pred["uris"],
                [
                    "pst2:22222222-2222-4222-8222-222222222222",
                    "pst2:33333333-3333-4333-8333-333333333333",
                ],
            )
            self.assertEqual(pst_pred["codes"], ["2,35,4,1,2,0,0,0", "3,5,13,1,4,1,2,7,1"])
            self.assertEqual(pst_pred["scheme_digest"], lookup_sha)
            self.assertEqual(hisco_pred["system"], "hisco")
            self.assertEqual(hisco_pred["uris"], ["hisco:83110"])
            self.assertNotIn("scheme_digest", hisco_pred)
            self.assertNotIn("input_status", hisco_pred)

            # Row 2: status-only no_signal keeps empty URIs and conf=None.
            punct = serialized[1]
            self.assertEqual(punct["string"], "***")
            self.assertEqual(punct["predictions"][0]["uris"], [])
            self.assertEqual(punct["predictions"][0]["codes"], [])
            self.assertIsNone(punct["predictions"][0]["conf"])
            self.assertIsNone(punct["predictions"][0]["learned_score"])
            self.assertEqual(punct["predictions"][0]["input_status"], "no_signal")

            # Row 3: rule-routed singleton opt-in forces conf=None (even if stale conf in CSV)
            # and dynamically resolves 5,6,0,0,0,0,0,0 by UUID.
            digits = serialized[2]
            self.assertEqual(digits["string"], "1234")
            self.assertIsNone(digits["predictions"][0]["conf"])
            self.assertEqual(digits["predictions"][0]["uris"], [PST2_NO_SIGNAL_SINGLETON_CURIE])
            self.assertEqual(digits["predictions"][0]["codes"], ["5,6,0,0,0,0,0,0"])

            # Round-trip JSON deserialization preserves structured fields.
            round_tripped = serialize_formatted_entries(deserialize_formatted_entries(serialized))
            self.assertEqual(round_tripped, serialized)

            # Digest mismatch rejected in format_predictions too.
            with self.assertRaises(LookupDigestMismatchError):
                format_predictions(
                    pst2_csv_path=pst_csv,
                    pst2_lookup_json_path=lookup_path,
                    profile=PST2_V2_PROFILE,
                    expected_lookup_sha256="0" * 64,
                )


@unittest.skipUnless(HAS_PANDAS, "pandas is required for predict_OCCPAST CLI integration tests")
class TestPredictOCCPASTV2Integration(unittest.TestCase):
    def test_v2_preprocess_and_run_predictions_lossless_and_isolated(self):
        import pandas as pd
        from tqdm import tqdm
        from predict_OCCPAST import _preprocess_dataset, _run_system_predictions

        tqdm.pandas(desc="Cleaning strings")
        v2_lookup = PST2Lookup.from_mapping(_sample_v2_lookup_dict(), profile=PST2_V2_PROFILE)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "sample.csv"
            out_dir = tmp_path / "predicted"
            out_dir.mkdir()
            # Include leading-zero IDs, duplicate titles, empty row, literal "NA",
            # digits-only, punctuation-only, mixed symbols, and hard positives.
            csv_path.write_text(
                "id,occ1_original,lang_col\n"
                '001,"",en\n'
                '002,"***",en\n'
                '003,"1234",en\n'
                '004,"12/34",en\n'
                '005,"NA",en\n'
                '006,"smith/baker",en\n'
                '007,"smith/baker",en\n'
                '008,"no stated occupation",en\n',
                encoding="utf-8",
            )

            df = _preprocess_dataset(
                csv_path,
                out_dir,
                "sample",
                "2026-12-21_120000",
                "utf-8",
                chunksize=10,
                language_column="lang_col",
                profile=PST2_V2_PROFILE,
                source_policy=DEFAULT_FREE_TEXT_POLICY,
                pst2_lookup=v2_lookup,
            )

            # Zero dropped rows; leading-zero IDs and literal "NA" preserved!
            self.assertEqual(len(df), 8)
            self.assertEqual(df["id"].tolist(), ["001", "002", "003", "004", "005", "006", "007", "008"])
            self.assertEqual(df.loc[4, "occ1_raw"], "NA")
            self.assertEqual(df.loc[5, "occ1_clean"], "smith/baker")
            self.assertEqual(df.loc[5, "occ1_hisco_clean"], "smithbaker")

            seen_pst_inputs: list[str] = []

            def _mock_pst_model(texts, lang, k_pred, debug, max_num_codes):
                seen_pst_inputs.extend(texts)
                rows = []
                for t in texts:
                    if t == "no stated occupation":
                        # Verify ea390331 is NOT suppressed from ordinary supervised predictions.
                        rows.append({"occ1": t, "pst_1": "5,6,0,0,0,0,0,0,0", "desc_1": "no stated", "conf": 0.92})
                    else:
                        rows.append({"occ1": t, "pst_1": "2,35,4,1,2,0,0,0,0", "desc_1": "blacksmith", "conf": 0.85})
                return pd.DataFrame(rows)

            _, pst_out = _run_system_predictions(
                "pst",
                _mock_pst_model,
                df["occ1_clean"].tolist(),
                df["lang"].tolist(),
                df["id"].tolist(),
                df["occ1_raw"].tolist(),
                out_dir,
                "sample",
                "2026-12-21_120000",
                "utf-8",
                k_pred=5,
                debug=False,
                max_num_codes=5,
                pst_model_slug="pst2-v2-test",
                profile=PST2_V2_PROFILE,
                source_policy=DEFAULT_FREE_TEXT_POLICY,
                pst2_lookup=v2_lookup,
                row_ordinals=df["row_ordinal"].tolist(),
            )

            # Encoder skipped missing, ***, 1234, 12/34 and deduplicated duplicate "smith/baker".
            self.assertEqual(seen_pst_inputs, ["NA", "smith/baker", "no stated occupation"])

            out_df = pd.read_csv(pst_out, dtype=str, keep_default_na=False)
            self.assertEqual(len(out_df), 8)
            self.assertEqual(out_df.loc[0, "input_status"], STATUS_MISSING)
            self.assertEqual(out_df.loc[1, "input_status"], STATUS_NO_SIGNAL)
            self.assertEqual(out_df.loc[1, "conf"], "")
            self.assertEqual(out_df.loc[1, "uris"], "[]")
            self.assertEqual(out_df.loc[7, "input_status"], STATUS_USABLE)
            self.assertEqual(out_df.loc[7, "uris"], json.dumps([PST2_NO_SIGNAL_SINGLETON_CURIE]))

            # HISCO runs independently from raw text in pst2_v2 mode with zero PST2 fallback.
            seen_hisco_inputs: list[str] = []

            def _mock_hisco_model(texts, lang, k_pred, debug, max_num_codes):
                seen_hisco_inputs.extend(texts)
                return pd.DataFrame(
                    [{"occ1": t, "hisco_1": "83110", "desc_1": "Blacksmith", "conf": 0.9} for t in texts]
                )

            _, hisco_out = _run_system_predictions(
                "hisco",
                _mock_hisco_model,
                df["occ1_clean"].tolist(),
                df["lang"].tolist(),
                df["id"].tolist(),
                df["occ1_raw"].tolist(),
                out_dir,
                "sample",
                "2026-12-21_120000",
                "utf-8",
                k_pred=5,
                debug=False,
                max_num_codes=5,
                profile=PST2_V2_PROFILE,
                row_ordinals=df["row_ordinal"].tolist(),
            )
            hisco_df = pd.read_csv(hisco_out, dtype=str, keep_default_na=False)
            self.assertEqual(len(hisco_df), 8)
            self.assertIn("smithbaker", seen_hisco_inputs)
            self.assertNotIn("input_status", hisco_df.columns)
            self.assertNotIn("scheme_digest", hisco_df.columns)


@unittest.skipUnless(
    HAS_TORCH_AND_PANDAS,
    "torch, transformers, and pandas are required for OccCANINE/BlockyFormatter integration tests",
)
class TestOccCANINEAndFormatterIntegration(unittest.TestCase):
    def test_blocky_formatter_9_component_round_trip(self):
        from histocc.formatter.constants import EOS_IDX, PAD_IDX
        from histocc.pst2_lookup import build_pst2_v2_formatter

        formatter = build_pst2_v2_formatter()
        self.assertEqual(formatter.block_size, 9)
        self.assertEqual(formatter.max_num_codes, 5)
        self.assertEqual(formatter.within_block_sep, ",")

        # Multi-digit component '35' and numeric '0' are real tokens independent of PAD/EOS.
        self.assertNotEqual(formatter.map_char_idx["0"], PAD_IDX)
        self.assertNotEqual(formatter.map_char_idx["0"], EOS_IDX)
        self.assertIn("35", formatter.map_char_idx)

        pair = "2,35,4,1,2,0,0,0,0&3,5,13,1,4,1,2,7,1"
        encoded = formatter.transform_label(pair)
        self.assertIsNotNone(encoded)
        # No EOS inside the code region (only final EOS token at index -1).
        self.assertNotIn(EOS_IDX, encoded[:-1].tolist())
        self.assertEqual(formatter.clean_pred(encoded), pair)

    def test_occcanine_profile_prep_lookup_and_hisco_isolation(self):
        from histocc.prediction_assets import OccCANINE

        # Lightweight instance without loading HF/checkpoint weights.
        pst_v2 = object.__new__(OccCANINE)
        pst_v2.system = "pst"
        pst_v2.use_within_block_sep = True
        pst_v2.input_profile = get_input_profile(PST2_V2_PROFILE)
        pst_v2.key = {0: "2,35,4,1,2,0,0,0,0", 1: "3,5,13,1,4,1,2,7,1"}

        self.assertEqual(
            pst_v2._prep_str(["smith/baker", "Bäcker", "O’Neill", "NA"]),
            ["smith/baker", "Bäcker", "O’Neill", "NA"],
        )
        # Exact 8->9 canonicalization works; trailing-zero guessing is disabled in pst2_v2.
        inv_key = {v: k for k, v in pst_v2.key.items()}
        self.assertEqual(
            pst_v2._normalize_code_for_lookup("2,35,4,1,2,0,0,0", inv_key),
            "2,35,4,1,2,0,0,0,0",
        )
        self.assertEqual(
            pst_v2._normalize_code_for_lookup("2,35,4,1,2,9,0,0,0", inv_key),
            "2,35,4,1,2,9,0,0,0",
        )

        # Legacy PST2 v1 keeps lowercase + unidecode + trailing-zero stripping parity.
        pst_v1 = object.__new__(OccCANINE)
        pst_v1.system = "pst"
        pst_v1.use_within_block_sep = True
        pst_v1.input_profile = get_input_profile(LEGACY_PST2_V1_PROFILE)
        pst_v1.key = {0: "2,35,4,1,2"}
        self.assertEqual(pst_v1._prep_str(["Bäcker"]), ["backer"])
        self.assertEqual(
            pst_v1._normalize_code_for_lookup("2,35,4,1,2,0,0,0", {v: k for k, v in pst_v1.key.items()}),
            "2,35,4,1,2",
        )

        # HISCO rejects PST2 no-signal policy / singleton fallback in predict().
        hisco_mod = object.__new__(OccCANINE)
        hisco_mod.system = "hisco"
        hisco_mod.model_type = "mix"
        hisco_mod.verbose = False
        hisco_mod.input_profile = get_input_profile(LEGACY_HISCO_PROFILE)
        hisco_mod.no_signal_policy = None
        hisco_mod.pst2_lookup = None
        hisco_mod.disallow_pad_inside_block = False
        hisco_mod.disallow_zero_at_block_start = False
        hisco_mod.constrain_to_valid_pst2 = False
        hisco_mod.valid_pst2_decode_mode = "trie"

        with self.assertRaises(ValueError):
            hisco_mod.predict(
                ["***"],
                no_signal_policy=make_free_text_policy(emit_singleton_on_no_signal=True),
            )


if __name__ == "__main__":
    unittest.main()
