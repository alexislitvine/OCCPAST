"""Unit tests for predict_OCCPAST.py split by compatibility profile and output mode."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tqdm import tqdm

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]
    HAS_PANDAS = False

from format_preds import (
    OUTPUT_MODE_DICTIONARY,
    OUTPUT_MODE_RECORD,
    RunMetadata,
    write_run_metadata,
)
from histocc.artifact_manifest import build_artifact_manifest
from histocc.input_profiles import LEGACY_PST2_V1_PROFILE, PST2_V2_PROFILE
from histocc.pst2_lookup import PST2Lookup, compute_file_sha256
from predict_OCCPAST import (
    _discover_format_only_datasets,
    _explicit_format_only_dataset,
    _format_prediction_dataset,
    _parse_csv_selection,
    _preprocess_dataset,
    _select_format_only_datasets,
    _validate_language_mode_args,
    clean_string,
    derive_slot_capacity,
    stream_predict_csv,
    validate_cli_max_num_codes,
)


class TestPredictOCCPASTSelection(unittest.TestCase):
    def test_parse_csv_selection_accepts_comma_separated_indexes(self):
        self.assertEqual(_parse_csv_selection("1,3,5", 5), [1, 3, 5])

    def test_parse_csv_selection_accepts_comma_separated_indexes_with_spaces(self):
        self.assertEqual(_parse_csv_selection("1, 3, 5", 5), [1, 3, 5])

    def test_parse_csv_selection_accepts_ranges_and_deduplicates(self):
        self.assertEqual(_parse_csv_selection("1,3-5,4", 6), [1, 3, 4, 5])


class TestPredictOCCPASTFormatOnly(unittest.TestCase):
    def test_discovers_dataset_with_only_pst_prediction_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pst_csv = tmp_path / "jobs_predictions_pst_2026-06-08_120000_model.csv"
            pst_csv.write_text("id,occ1,pst_1\n1,Baker,\"1,2,3\"\n", encoding="utf-8")

            datasets = _discover_format_only_datasets(tmp_path, "both")

            self.assertEqual(len(datasets), 1)
            self.assertEqual(datasets[0].base, "jobs")
            self.assertIsNone(datasets[0].hisco_csv)
            self.assertEqual(datasets[0].pst_csv, pst_csv)

    def test_discovers_dataset_with_only_hisco_prediction_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hisco_csv = tmp_path / "jobs_predictions_hisco_2026-06-08_120000.csv"
            hisco_csv.write_text("id,occ1,hisco_1\n1,Baker,12345\n", encoding="utf-8")

            datasets = _discover_format_only_datasets(tmp_path, "both")

            self.assertEqual(len(datasets), 1)
            self.assertEqual(datasets[0].hisco_csv, hisco_csv)
            self.assertIsNone(datasets[0].pst_csv)

    def test_discovers_multiple_datasets_and_selects_requested_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "jobs_predictions_pst_2026-06-08_120000_model.csv").write_text("", encoding="utf-8")
            (tmp_path / "miners_predictions_hisco_2026-06-08_120000.csv").write_text("", encoding="utf-8")
            (tmp_path / "tailors_predictions_pst_2026-06-08_120000_model.csv").write_text("", encoding="utf-8")

            datasets = _discover_format_only_datasets(tmp_path, "both")

            with patch("builtins.input", return_value="1,3"):
                selected = _select_format_only_datasets(datasets)

            self.assertEqual([dataset.base for dataset in selected], ["jobs", "tailors"])

    def test_explicit_csv_paths_skip_dataset_discovery(self):
        args = SimpleNamespace(
            hisco_csv="/tmp/jobs_predictions_hisco_2026-06-08_120000.csv",
            pst_csv=None,
            predict_system="both",
            run_metadata=None,
        )

        dataset = _explicit_format_only_dataset(args)

        self.assertEqual(dataset.base, "jobs")
        self.assertEqual(dataset.hisco_csv, Path(args.hisco_csv))
        self.assertIsNone(dataset.pst_csv)

    def test_run_metadata_sidecar_pairs_format_only_and_honors_output_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_path = tmp_path / "lookup.json"
            lookup_path.write_text(
                json.dumps({"11111111-1111-4111-8111-111111111111": {"code": "1,1,1,0,0,0,0,0", "name": "farmer"}}),
                encoding="utf-8",
            )
            lookup_sha = compute_file_sha256(lookup_path)
            pst_csv = tmp_path / "jobs_predictions_pst_2026-12-21_120000_v2.csv"
            pst_csv.write_text(
                "row_ordinal,id,is_duplicate_id,occ1_raw,lang,conf,pst_1\n"
                '0,001,True,"farmer",en,0.90,"1,1,1,0,0,0,0,0,0"\n'
                '1,001,True,"farmer",en,0.90,"1,1,1,0,0,0,0,0,0"\n',
                encoding="utf-8",
            )
            meta_path = tmp_path / "jobs_run_metadata_2026-12-21_120000_v2.json"
            write_run_metadata(
                meta_path,
                RunMetadata(
                    run_id="meta_pair_test",
                    timestamp="2026-12-21_120000",
                    source_file="jobs.csv",
                    input_row_count=2,
                    input_profile=PST2_V2_PROFILE,
                    output_mode=OUTPUT_MODE_RECORD,
                    pst_csv=pst_csv.name,
                    lookup_path=str(lookup_path),
                    lookup_sha256=lookup_sha,
                    slot_capacity=5,
                    max_num_codes=5,
                ),
            )

            args = SimpleNamespace(
                hisco_csv=None,
                pst_csv=None,
                predict_system="pst",
                run_metadata=str(meta_path),
                lookup=str(lookup_path),
                output_dir=str(tmp_path),
                input_profile=PST2_V2_PROFILE,
                output_mode=OUTPUT_MODE_RECORD,
                expected_lookup_sha256=lookup_sha,
                max_num_codes=5,
            )
            dataset = _explicit_format_only_dataset(args)
            self.assertEqual(dataset.pst_csv, pst_csv.resolve())
            self.assertEqual(dataset.metadata_path, meta_path)

            out_json = _format_prediction_dataset(dataset, args, csv_encoding="utf-8")
            entries = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(entries), 2)
            self.assertEqual([e["id"] for e in entries], ["001", "001"])
            self.assertEqual([e["is_duplicate_id"] for e in entries], [True, True])


class TestPredictOCCPASTProfileSplitAndStreaming(unittest.TestCase):
    """Profile-split (legacy_pst2_v1 vs pst2_v2) and output-mode (record vs dictionary) tests."""

    def test_clean_string_splits_legacy_v1_vs_pst2_v2(self):
        self.assertEqual(clean_string("Smith, Baker/Clerk", profile=LEGACY_PST2_V1_PROFILE), "Smith BakerClerk")
        self.assertEqual(clean_string("Smith,  Baker/Clerk", profile=PST2_V2_PROFILE), "Smith, Baker/Clerk")

    def test_slot_capacity_derivation_and_max_num_codes_validation(self):
        lookup = PST2Lookup.from_mapping(
            {"11111111-1111-4111-8111-111111111111": {"code": "1,1,1,0,0,0,0,0", "name": "farmer"}},
            profile=PST2_V2_PROFILE,
        )
        manifest = build_artifact_manifest(
            model_type="mix",
            input_profile=PST2_V2_PROFILE,
            slot_capacity=5,
            component_width=9,
            lookup=lookup,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_bin = tmp_path / "last.bin"
            model_bin.write_bytes(b"stub")
            manifest.save(tmp_path / "artifact_manifest.json")

            cap = derive_slot_capacity(model_bin=model_bin, profile=LEGACY_PST2_V1_PROFILE)
            self.assertEqual(cap, 5)
            self.assertEqual(validate_cli_max_num_codes(None, cap), 5)
            self.assertEqual(validate_cli_max_num_codes(1, cap), 1)
            self.assertEqual(validate_cli_max_num_codes(2, cap), 2)
            with self.assertRaises(ValueError):
                validate_cli_max_num_codes(0, cap)
            with self.assertRaises(ValueError):
                validate_cli_max_num_codes(6, cap)

        # Without manifest, legacy_pst2_v1 retains archived 4-slot default while pst2_v2 defaults to 5.
        self.assertEqual(derive_slot_capacity(profile=LEGACY_PST2_V1_PROFILE), 4)
        self.assertEqual(derive_slot_capacity(profile=PST2_V2_PROFILE), 5)

    def test_streaming_v2_record_and_dictionary_modes_with_hisco_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_path = tmp_path / "lookup.json"
            lookup_path.write_text(
                json.dumps(
                    {
                        "11111111-1111-4111-8111-111111111111": {"code": "1,1,1,0,0,0,0,0", "name": "farmer"},
                        "22222222-2222-4222-8222-222222222222": {"code": "2,35,4,1,2,0,0,0", "name": "blacksmith"},
                    }
                ),
                encoding="utf-8",
            )
            csv_path = tmp_path / "census.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "occ1_original", "lang_col"])
                w.writerow(["001", "smith/baker", "en"])
                w.writerow(["001", "  smith/baker ", "en"])
                w.writerow(["002", "smith/baker", "fr"])
                w.writerow(["003", "", "en"])
                w.writerow(["004", "***", "en"])

            pst_seen: list[str] = []
            hisco_seen: list[str] = []

            def _mock_pst(texts, lang, k_pred, debug, max_num_codes):
                pst_seen.extend(texts)
                return [{"pst_1": "2,35,4,1,2,0,0,0,0", "desc_1": "blacksmith", "conf": 0.9} for _ in texts]

            def _mock_hisco(texts, lang, k_pred, debug, max_num_codes):
                hisco_seen.extend(texts)
                return [{"hisco_1": "83110", "desc_1": "Blacksmith", "conf": 0.88} for _ in texts]

            # Record mode (chunksize=2, SQLite cache)
            rec_res = stream_predict_csv(
                csv_path,
                output_dir=tmp_path / "rec",
                pst_model=_mock_pst,
                hisco_model=_mock_hisco,
                lookup_path=lookup_path,
                profile=PST2_V2_PROFILE,
                output_mode=OUTPUT_MODE_RECORD,
                language_column="lang_col",
                chunksize=2,
                cache_max_entries=10,
                cache_sqlite_path="auto",
                max_num_codes=5,
                slot_capacity=5,
            )
            self.assertEqual(rec_res.total_source_rows, 5)
            self.assertEqual(rec_res.duplicate_id_rows, 2)
            self.assertIn("smith/baker", pst_seen)
            self.assertIn("smithbaker", hisco_seen)  # HISCO keeps independent cleaning from raw text!

            rec_entries = json.loads(rec_res.output_json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(rec_entries), 5)
            self.assertEqual([e["id"] for e in rec_entries], ["001", "001", "002", "003", "004"])
            self.assertEqual([e["is_duplicate_id"] for e in rec_entries], [True, True, False, False, False])

            # Dictionary mode accounts for all 5 source rows across (lang, model_text) entries.
            dict_res = stream_predict_csv(
                csv_path,
                output_dir=tmp_path / "dict",
                pst_model=_mock_pst,
                lookup_path=lookup_path,
                profile=PST2_V2_PROFILE,
                output_mode=OUTPUT_MODE_DICTIONARY,
                language_column="lang_col",
                chunksize=2,
                max_num_codes=5,
                slot_capacity=5,
            )
            dict_entries = json.loads(dict_res.output_json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(dict_entries), 4)  # (en, smith/baker), (fr, smith/baker), (en, ""), (en, ***)
            self.assertEqual(sum(e["row_count"] for e in dict_entries), 5)


@unittest.skipUnless(HAS_PANDAS, "pandas is required for legacy _preprocess_dataset DataFrame tests")
class TestPredictOCCPASTPreprocessLegacyV1(unittest.TestCase):
    def setUp(self):
        tqdm.pandas(desc="Cleaning strings")

    def test_prompts_for_prediction_column_when_occ1_original_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "jobs.csv"
            predicted_dir = tmp_path / "predicted"
            predicted_dir.mkdir()
            pd.DataFrame(
                {
                    "id": [1, 2, 3],
                    "job_title": ["Baker", "Smith, metal", ""],
                    "note": ["a", "b", "c"],
                }
            ).to_csv(csv_path, index=False)

            with patch("builtins.input", return_value="job_title"):
                df = _preprocess_dataset(
                    csv_path,
                    predicted_dir,
                    "jobs",
                    "2026-06-08_120000",
                    "utf-8",
                    chunksize=2,
                    language="en",
                    profile=LEGACY_PST2_V1_PROFILE,
                )

            self.assertEqual(df["occ1_original"].tolist(), ["Baker", "Smith, metal"])
            self.assertEqual(df["occ1_clean"].tolist(), ["Baker", "Smith metal"])

    def test_uses_requested_prediction_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "jobs.csv"
            predicted_dir = tmp_path / "predicted"
            predicted_dir.mkdir()
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "job_title": ["Tailor", "Miner"],
                }
            ).to_csv(csv_path, index=False)

            df = _preprocess_dataset(
                csv_path,
                predicted_dir,
                "jobs",
                "2026-06-08_120000",
                "utf-8",
                chunksize=2,
                prediction_column="job_title",
                language="en",
                profile=LEGACY_PST2_V1_PROFILE,
            )

            self.assertEqual(df["occ1_original"].tolist(), ["Tailor", "Miner"])

    def test_multilingual_mode_uses_language_column_and_unk_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "jobs.csv"
            predicted_dir = tmp_path / "predicted"
            predicted_dir.mkdir()
            pd.DataFrame(
                {
                    "id": [1, 2, 3, 4],
                    "occ1_original": ["Tailor", "Miner", "Baker", "Teacher"],
                    "lang_col": ["en", "", None, "fr"],
                }
            ).to_csv(csv_path, index=False)

            df = _preprocess_dataset(
                csv_path,
                predicted_dir,
                "jobs",
                "2026-06-08_120000",
                "utf-8",
                chunksize=2,
                language_column="lang_col",
                unk_lang="unk",
                profile=LEGACY_PST2_V1_PROFILE,
            )

            self.assertEqual(df["lang"].tolist(), ["en", "unk", "unk", "fr"])

    def test_deduplicates_by_occ_and_language_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "jobs.csv"
            predicted_dir = tmp_path / "predicted"
            predicted_dir.mkdir()
            pd.DataFrame(
                {
                    "id": [1, 2, 3],
                    "occ1_original": ["Baker", "Baker", "Baker"],
                    "lang_col": ["en", "fr", "en"],
                }
            ).to_csv(csv_path, index=False)

            df = _preprocess_dataset(
                csv_path,
                predicted_dir,
                "jobs",
                "2026-06-08_120000",
                "utf-8",
                chunksize=3,
                language_column="lang_col",
                unk_lang="unk",
                profile=LEGACY_PST2_V1_PROFILE,
            )

            self.assertEqual(len(df), 2)
            self.assertEqual(sorted(df["lang"].tolist()), ["en", "fr"])


class TestPredictOCCPASTLanguageArgs(unittest.TestCase):
    def test_requires_exactly_one_language_mode(self):
        args = SimpleNamespace(
            format_only=False,
            language=None,
            language_column=None,
            unk_lang="unk",
        )
        with self.assertRaises(ValueError):
            _validate_language_mode_args(args)

    def test_rejects_both_language_modes(self):
        args = SimpleNamespace(
            format_only=False,
            language="en",
            language_column="lang",
            unk_lang="unk",
        )
        with self.assertRaises(ValueError):
            _validate_language_mode_args(args)

    def test_accepts_single_language_mode(self):
        args = SimpleNamespace(
            format_only=False,
            language="EN",
            language_column=None,
            unk_lang="UNK",
        )
        _validate_language_mode_args(args)
        self.assertEqual(args.language, "en")
        self.assertEqual(args.unk_lang, "unk")

    def test_accepts_multilingual_mode(self):
        args = SimpleNamespace(
            format_only=False,
            language=None,
            language_column=" lang ",
            unk_lang="UNK",
        )
        _validate_language_mode_args(args)
        self.assertEqual(args.language_column, "lang")
        self.assertEqual(args.unk_lang, "unk")


class TestPredictOCCPASTHardMaxFiveAndCleanDefaults(unittest.TestCase):
    def test_how_many_preds_and_stream_defaults_capped_at_five(self):
        import inspect
        import predict_OCCPAST

        self.assertEqual(predict_OCCPAST.HOW_MANY_PREDS, 5)
        sig = inspect.signature(stream_predict_csv)
        self.assertEqual(sig.parameters["k_pred"].default, 5)

        # No hardcoded HPC /rds/ paths remain in predict_OCCPAST.py defaults.
        source_text = Path(predict_OCCPAST.__file__).read_text(encoding="utf-8")
        self.assertNotIn("/rds/user/adl38", source_text)

    def test_derive_slot_capacity_and_stream_reject_six_codes(self):
        with self.assertRaises(ValueError):
            derive_slot_capacity(SimpleNamespace(slot_capacity=6), profile=PST2_V2_PROFILE)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "in.csv"
            csv_path.write_text("id,occ1_original\n1,smith\n", encoding="utf-8")

            def _mock_pst(texts, lang, k_pred, debug, max_num_codes):
                return [{"pst_1": "1,1,1,0,0,0,0,0,0", "desc_1": "farmer", "conf": 0.9} for _ in texts]

            for bad_kwargs in (
                {"slot_capacity": 6},
                {"max_num_codes": 6},
                {"k_pred": 6},
                {"k_pred": 10},
            ):
                with self.subTest(bad_kwargs=bad_kwargs):
                    with self.assertRaises(ValueError):
                        stream_predict_csv(
                            csv_path,
                            output_dir=tmp_path / "out",
                            pst_model=_mock_pst,
                            profile=PST2_V2_PROFILE,
                            language="en",
                            **bad_kwargs,
                        )

            # Emitted CSV columns for PST and HISCO never include slot 6+.
            def _mock_hisco(texts, lang, k_pred, debug, max_num_codes):
                return [{"hisco_1": "83110", "desc_1": "Blacksmith", "conf": 0.9} for _ in texts]

            res = stream_predict_csv(
                csv_path,
                output_dir=tmp_path / "ok",
                pst_model=_mock_pst,
                hisco_model=_mock_hisco,
                profile=PST2_V2_PROFILE,
                language="en",
                max_num_codes=5,
                slot_capacity=5,
                k_pred=5,
            )
            with res.pst_csv_path.open("r", encoding="utf-8-sig") as f:
                pst_header = next(csv.reader(f))
            with res.hisco_csv_path.open("r", encoding="utf-8-sig") as f:
                hisco_header = next(csv.reader(f))
            self.assertIn("pst_5", pst_header)
            self.assertNotIn("pst_6", pst_header)
            self.assertIn("hisco_5", hisco_header)
            self.assertNotIn("hisco_6", hisco_header)

    def test_v2_rejects_stale_lookup_overflow_predictor_and_protects_outputs(self):
        from histocc.provenance import ProvenanceError
        from histocc.pst2_lookup import LookupDigestMismatchError
        from predict_OCCPAST import prediction_output_dir

        repo_root = Path(__file__).resolve().parents[1]
        legacy_lookup = repo_root / "predictions" / "occpast" / "updatedPST2CodeDict.json"

        # Default output directory for pst2_v2 is isolated from legacy 'predicted/'.
        sample_in = Path("/tmp/work/to_predict/jobs.csv")
        self.assertEqual(
            prediction_output_dir(sample_in, None, profile=PST2_V2_PROFILE),
            Path("/tmp/work/predicted_pst2_v2"),
        )
        self.assertEqual(
            prediction_output_dir(sample_in, None, profile=LEGACY_PST2_V1_PROFILE),
            Path("/tmp/work/predicted"),
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "in.csv"
            csv_path.write_text("id,occ1_original\n001,smith\n", encoding="utf-8")
            lookup_path = tmp_path / "PST2_Code_Lookup.json"
            lookup_path.write_text(
                json.dumps(
                    {
                        "11111111-1111-4111-8111-111111111111": {"code": "1,1,1,0,0,0,0,0", "name": "farmer"},
                    }
                ),
                encoding="utf-8",
            )

            def _ok_pst(texts, lang, k_pred, debug, max_num_codes):
                return [{"pst_1": "1,1,1,0,0,0,0,0,0", "desc_1": "farmer", "conf": 0.9} for _ in texts]

            # Stale OCCPAST lookup & copied legacy digest rejected in pst2_v2!
            if legacy_lookup.is_file():
                with self.assertRaises(ProvenanceError):
                    stream_predict_csv(
                        csv_path,
                        output_dir=tmp_path / "bad_legacy_path",
                        pst_model=_ok_pst,
                        lookup_path=legacy_lookup,
                        profile=PST2_V2_PROFILE,
                        language="en",
                    )
                copied_legacy = tmp_path / "copied_legacy.json"
                copied_legacy.write_bytes(legacy_lookup.read_bytes())
                with self.assertRaises(LookupDigestMismatchError):
                    stream_predict_csv(
                        csv_path,
                        output_dir=tmp_path / "bad_legacy_sha",
                        pst_model=_ok_pst,
                        lookup_path=copied_legacy,
                        profile=PST2_V2_PROFILE,
                        language="en",
                    )

            # allowed_data_root containment rejects lookup outside allowed directory.
            allowed_root = tmp_path / "allowed_repo"
            allowed_root.mkdir()
            with self.assertRaises(ProvenanceError):
                stream_predict_csv(
                    csv_path,
                    output_dir=tmp_path / "bad_outside",
                    pst_model=_ok_pst,
                    lookup_path=lookup_path,
                    profile=PST2_V2_PROFILE,
                    language="en",
                    allowed_data_root=allowed_root,
                )

            # Predictor returning non-empty slot 6 (pst_6 / pst2_6) is explicitly rejected!
            def _overflow_pst(texts, lang, k_pred, debug, max_num_codes):
                return [
                    {
                        "pst_1": "1,1,1,0,0,0,0,0,0",
                        "pst_6": "1,1,1,0,0,0,0,0,0",
                        "conf": 0.9,
                    }
                    for _ in texts
                ]

            with self.assertRaises(ValueError):
                stream_predict_csv(
                    csv_path,
                    output_dir=tmp_path / "overflow_out",
                    pst_model=_overflow_pst,
                    lookup_path=lookup_path,
                    profile=PST2_V2_PROFILE,
                    language="en",
                )

            # Output path safety: running twice with identical timestamp fails unless overwrite=True.
            safe_dir = tmp_path / "safe_out"
            fixed_ts = "2026-12-21_120000"
            first = stream_predict_csv(
                csv_path,
                output_dir=safe_dir,
                pst_model=_ok_pst,
                lookup_path=lookup_path,
                profile=PST2_V2_PROFILE,
                language="en",
                ts=fixed_ts,
            )
            self.assertTrue(first.output_json_path.is_file())
            with self.assertRaises(FileExistsError):
                stream_predict_csv(
                    csv_path,
                    output_dir=safe_dir,
                    pst_model=_ok_pst,
                    lookup_path=lookup_path,
                    profile=PST2_V2_PROFILE,
                    language="en",
                    ts=fixed_ts,
                    overwrite=False,
                )
            second = stream_predict_csv(
                csv_path,
                output_dir=safe_dir,
                pst_model=_ok_pst,
                lookup_path=lookup_path,
                profile=PST2_V2_PROFILE,
                language="en",
                ts=fixed_ts,
                overwrite=True,
            )
            self.assertEqual(second.output_json_path, first.output_json_path)

            # _format_prediction_dataset rejects max_num_codes=0 (no falsy fallback to metadata!).
            args_zero = SimpleNamespace(
                hisco_csv=None,
                pst_csv=None,
                predict_system="pst",
                run_metadata=str(first.metadata_path),
                lookup=str(lookup_path),
                output_dir=str(tmp_path / "fmt_zero"),
                input_profile=PST2_V2_PROFILE,
                output_mode=OUTPUT_MODE_RECORD,
                expected_lookup_sha256=None,
                max_num_codes=0,
            )
            ds = _explicit_format_only_dataset(args_zero)
            with self.assertRaises(ValueError):
                _format_prediction_dataset(ds, args_zero)


if __name__ == "__main__":
    unittest.main()
