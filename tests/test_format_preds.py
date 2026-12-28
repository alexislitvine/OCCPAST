"""Unit tests for format_preds.py split cleanly by profile and output mode."""

import json
import tempfile
import unittest
from pathlib import Path

from format_preds import (
    MAPPING_STATUS_COMPLETE,
    MAPPING_STATUS_INCOMPLETE,
    OUTPUT_MODE_DICTIONARY,
    OUTPUT_MODE_RECORD,
    RunMetadata,
    deserialize_formatted_entries,
    format_predictions,
    format_predictions_from_metadata,
    serialize_formatted_entries,
    stream_format_record_mode_to_json,
    write_run_metadata,
)
from histocc.input_profiles import LEGACY_PST2_V1_PROFILE, PST2_V2_PROFILE
from histocc.pst2_lookup import compute_file_sha256


class TestFormatPredictionsLegacyV1(unittest.TestCase):
    """Legacy profile (legacy_pst2_v1) compatibility and dictionary parity tests."""

    def test_formats_pst_only_predictions_legacy_dictionary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pst_csv = tmp_path / "predictions_pst.csv"
            lookup_json = tmp_path / "PST2CodeDict.json"

            pst_csv.write_text(
                "occ1,conf,pst_1,pst_2\n"
                "unk[SEP]smith/baker,0.91,\"1,2,3,4,5\",0\n",
                encoding="utf-8",
            )
            lookup_json.write_text(
                json.dumps({"42": {"code": "1,2,3,4,5,0,0,0"}}),
                encoding="utf-8",
            )

            entries, stats = format_predictions(
                pst2_csv_path=pst_csv,
                pst2_lookup_json_path=lookup_json,
                profile=LEGACY_PST2_V1_PROFILE,
                output_mode=OUTPUT_MODE_DICTIONARY,
            )

            self.assertEqual(stats.total_predictions_processed, 1)
            self.assertEqual(stats.failures, 0)
            self.assertEqual(
                serialize_formatted_entries(entries),
                [
                    {
                        "string": "smith baker",
                        "predictions": [{"uris": ["pst2:42"], "conf": "0.91"}],
                    }
                ],
            )

    def test_formats_nine_level_pst_code_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pst_csv = tmp_path / "predictions_pst.csv"
            lookup_json = tmp_path / "PST2CodeDict.json"

            pst_csv.write_text(
                "occ1,pst_1\n"
                "worker,\"1,2,3,4,5,6,7,8\"\n",
                encoding="utf-8",
            )
            lookup_json.write_text(
                json.dumps({"99": {"code": "1,2,3,4,5,6,7,8,0"}}),
                encoding="utf-8",
            )

            entries, stats = format_predictions(
                pst2_csv_path=pst_csv,
                pst2_lookup_json_path=lookup_json,
                profile=LEGACY_PST2_V1_PROFILE,
                output_mode=OUTPUT_MODE_DICTIONARY,
            )

            self.assertEqual(stats.failures, 0)
            self.assertEqual(entries[0].predictions[0].uris, ["pst2:99"])

    def test_requires_at_least_one_prediction_csv(self):
        with self.assertRaisesRegex(ValueError, "At least one prediction CSV"):
            format_predictions()


class TestFormatPredictionsV2RecordAndDictionary(unittest.TestCase):
    """PST2 v2 profile tests split by record (1:1) vs dictionary ((lang, model_text)) mode."""

    def _sample_lookup(self) -> dict:
        return {
            "11111111-1111-4111-8111-111111111111": {"code": "2,1,0,0,0,0,0,0", "name": "miller"},
            "22222222-2222-4222-8222-222222222222": {"code": "2,1,0,0,0,0,0,0,1", "name": "windmiller"},
            "33333333-3333-4333-8333-333333333333": {"code": "3,5,13,1,4,1,2,7,1", "name": "wine agent"},
        }

    def test_v2_record_mode_preserves_order_ids_trailing_zeros_and_incomplete_uri(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_json = tmp_path / "PST2_Code_Lookup.json"
            lookup_json.write_text(json.dumps(self._sample_lookup()), encoding="utf-8")
            lookup_sha = compute_file_sha256(lookup_json)

            pst_csv = tmp_path / "jobs_predictions_pst.csv"
            pst_csv.write_text(
                "row_ordinal,id,occ1,occ1_raw,lang,conf,pst_1,pst_2\n"
                '0,001,"en[SEP]smith/baker","smith/baker",en,0.92,"2,1,0,0,0,0,0,0,0","2,1,0,0,0,0,0,0,1"\n'
                '1,001,"en[SEP]smith/baker","  smith/baker  ",en,0.92,"2,1,0,0,0,0,0,0,1","2,1,0,0,0,0,0,0,0"\n'
                '2,002,"fr[SEP]smith/baker","smith/baker",fr,0.88,"3,5,13,1,4,1,2,7,1","9,9,9,9,9,9,9,9,9"\n',
                encoding="utf-8",
            )

            # Record mode: 1:1 count and exact order, leading-zero IDs, duplicate-ID flags.
            entries, stats = format_predictions(
                pst2_csv_path=pst_csv,
                pst2_lookup_json_path=lookup_json,
                profile=PST2_V2_PROFILE,
                expected_lookup_sha256=lookup_sha,
                output_mode=OUTPUT_MODE_RECORD,
            )
            self.assertEqual(len(entries), 3)
            self.assertEqual(stats.total_source_rows, 3)
            self.assertEqual(stats.total_output_entries, 3)
            self.assertEqual(stats.duplicate_id_rows, 2)
            self.assertEqual(stats.incomplete_uri_mappings, 1)
            self.assertEqual([e.record_id for e in entries], ["001", "001", "002"])
            self.assertEqual([e.is_duplicate_id for e in entries], [True, True, False])
            # Row 0 preserves exact external codes including meaningful trailing zero vs 9th-level '1'.
            self.assertEqual(entries[0].string, "smith/baker")
            self.assertEqual(entries[0].predictions[0].codes, ["2,1,0,0,0,0,0,0", "2,1,0,0,0,0,0,0,1"])
            self.assertTrue(entries[0].predictions[0].uri_mapping_complete)
            self.assertEqual(entries[0].predictions[0].mapping_status, MAPPING_STATUS_COMPLETE)

            # Row 2 has missing 2nd URI -> marked incomplete while retaining BOTH original predicted codes.
            p2 = entries[2].predictions[0]
            self.assertFalse(p2.uri_mapping_complete)
            self.assertEqual(p2.mapping_status, MAPPING_STATUS_INCOMPLETE)
            self.assertEqual(p2.uris, ["pst2:33333333-3333-4333-8333-333333333333"])
            self.assertEqual(p2.unmapped_codes, ["9,9,9,9,9,9,9,9,9"])
            self.assertEqual(p2.original_predicted_codes, ["3,5,13,1,4,1,2,7,1", "9,9,9,9,9,9,9,9,9"])

            # Streaming record-mode writer produces byte-equivalent JSON records.
            streamed_path = tmp_path / "streamed.json"
            stream_stats = stream_format_record_mode_to_json(
                streamed_path,
                pst2_csv_path=pst_csv,
                pst2_lookup_json_path=lookup_json,
                profile=PST2_V2_PROFILE,
                expected_lookup_sha256=lookup_sha,
            )
            self.assertEqual(stream_stats.total_output_entries, 3)
            streamed_data = json.loads(streamed_path.read_text(encoding="utf-8"))
            self.assertEqual(streamed_data, serialize_formatted_entries(entries))

    def test_v2_dictionary_mode_keys_by_lang_and_model_text_and_pairs_with_run_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_json = tmp_path / "PST2_Code_Lookup.json"
            lookup_json.write_text(json.dumps(self._sample_lookup()), encoding="utf-8")
            lookup_sha = compute_file_sha256(lookup_json)

            pst_csv = tmp_path / "jobs_predictions_pst_2026-12-21_120000_v2.csv"
            pst_csv.write_text(
                "row_ordinal,id,occ1_raw,lang,conf,pst_1,pst_2\n"
                '0,001,"smith/baker",en,0.92,"2,1,0,0,0,0,0,0,0","2,1,0,0,0,0,0,0,1"\n'
                '1,002,"  smith/baker  ",en,0.92,"2,1,0,0,0,0,0,0,1","2,1,0,0,0,0,0,0,0"\n'
                '2,003,"smith/baker",fr,0.88,"3,5,13,1,4,1,2,7,1",""\n',
                encoding="utf-8",
            )
            meta_path = tmp_path / "jobs_run_metadata_2026-12-21_120000_v2.json"
            write_run_metadata(
                meta_path,
                RunMetadata(
                    run_id="run_test_1",
                    timestamp="2026-12-21_120000",
                    source_file="jobs.csv",
                    input_row_count=3,
                    input_profile=PST2_V2_PROFILE,
                    output_mode=OUTPUT_MODE_DICTIONARY,
                    pst_csv=pst_csv.name,
                    lookup_path=str(lookup_json),
                    lookup_sha256=lookup_sha,
                    slot_capacity=5,
                    max_num_codes=5,
                ),
            )

            entries, stats, meta = format_predictions_from_metadata(meta_path, csv_encoding="utf-8")
            self.assertEqual(meta.run_id, "run_test_1")
            self.assertEqual(stats.total_source_rows, 3)
            # Two entries: ("en", "smith/baker") with 2 rows (order-invariant code-set dedup!) and ("fr", "smith/baker").
            self.assertEqual(len(entries), 2)
            self.assertEqual(sum(e.row_count for e in entries), 3)

            en_entry = next(e for e in entries if e.lang == "en")
            self.assertEqual(en_entry.original_variants, ["smith/baker", "  smith/baker  "])
            self.assertEqual(len(en_entry.row_links), 2)
            # Reordered identical code set [A,B] vs [B,A] deduplicated cleanly!
            self.assertEqual(len(en_entry.predictions), 1)

            # JSON round-trip preserves all v2 fields.
            ser = serialize_formatted_entries(entries)
            self.assertEqual(serialize_formatted_entries(deserialize_formatted_entries(ser)), ser)

            # Mismatched CSV filename in metadata pairing fails explicitly.
            wrong_csv = tmp_path / "other_predictions_pst.csv"
            wrong_csv.write_text(pst_csv.read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaises(ValueError):
                format_predictions(
                    pst2_csv_path=wrong_csv,
                    pst2_lookup_json_path=lookup_json,
                    profile=PST2_V2_PROFILE,
                    metadata_path=meta_path,
                )


class TestFormatPredictionsHardMaxFiveCap(unittest.TestCase):
    """Req 3: format_preds must NEVER emit a 6th prediction and must reject max_num_codes > 5."""

    def _six_code_lookup(self) -> dict:
        return {
            f"{i}{i}{i}{i}{i}{i}{i}{i}-{i}{i}{i}{i}-4{i}{i}{i}-8{i}{i}{i}-{i}{i}{i}{i}{i}{i}{i}{i}{i}{i}{i}{i}": {
                "code": f"{i},1,0,0,0,0,0,0",
                "name": f"occ_{i}",
            }
            for i in range(1, 7)
        }

    def test_never_emits_sixth_prediction_even_when_max_num_codes_is_none(self):
        from format_preds import _ordered_slot_columns, main_cli, validate_export_max_num_codes

        self.assertEqual(validate_export_max_num_codes(None), 5)
        self.assertEqual(validate_export_max_num_codes(5), 5)
        self.assertEqual(validate_export_max_num_codes(2), 2)
        for bad in (0, -1, 6, 10, True):
            with self.assertRaises(ValueError):
                validate_export_max_num_codes(bad)  # type: ignore[arg-type]

        row_6 = {f"pst_{i}": f"{i},1,0,0,0,0,0,0,0" for i in range(1, 7)}
        row_6.update({f"hisco_{i}": f"1000{i}" for i in range(1, 7)})
        self.assertEqual(_ordered_slot_columns(row_6, "pst", max_num_codes=None), [f"pst_{i}" for i in range(1, 6)])
        self.assertEqual(_ordered_slot_columns(row_6, "hisco", max_num_codes=None), [f"hisco_{i}" for i in range(1, 6)])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_json = tmp_path / "PST2_Code_Lookup.json"
            lookup_json.write_text(json.dumps(self._six_code_lookup()), encoding="utf-8")
            lookup_sha = compute_file_sha256(lookup_json)

            pst_csv = tmp_path / "six_pst.csv"
            pst_csv.write_text(
                "row_ordinal,id,occ1_raw,lang,conf,pst_1,pst_2,pst_3,pst_4,pst_5,pst_6\n"
                '0,001,"multi-occ",en,0.9,"1,1,0,0,0,0,0,0,0","2,1,0,0,0,0,0,0,0","3,1,0,0,0,0,0,0,0","4,1,0,0,0,0,0,0,0","5,1,0,0,0,0,0,0,0","6,1,0,0,0,0,0,0,0"\n',
                encoding="utf-8",
            )
            hisco_csv = tmp_path / "six_hisco.csv"
            hisco_csv.write_text(
                "row_ordinal,id,occ1_raw,lang,conf,hisco_1,hisco_2,hisco_3,hisco_4,hisco_5,hisco_6\n"
                '0,001,"multi-occ",en,0.9,10001,10002,10003,10004,10005,10006\n',
                encoding="utf-8",
            )

            # Record mode with max_num_codes=None drops slot 6 for BOTH PST and HISCO.
            entries, _ = format_predictions(
                hisco_csv_path=hisco_csv,
                pst2_csv_path=pst_csv,
                pst2_lookup_json_path=lookup_json,
                profile=PST2_V2_PROFILE,
                expected_lookup_sha256=lookup_sha,
                output_mode=OUTPUT_MODE_RECORD,
                max_num_codes=None,
            )
            pst_pred = next(p for p in entries[0].predictions if p.system == "pst")
            hisco_pred = next(p for p in entries[0].predictions if p.system == "hisco")
            self.assertEqual(len(pst_pred.uris), 5)
            self.assertEqual(len(pst_pred.codes), 5)
            self.assertNotIn("6,1,0,0,0,0,0,0", pst_pred.codes)
            self.assertEqual(len(hisco_pred.uris), 5)
            self.assertNotIn("hisco:10006", hisco_pred.uris)

            # Dictionary mode + streaming + main_cli all enforce <= 5 and honor explicit cap=2.
            dict_entries, _ = format_predictions(
                pst2_csv_path=pst_csv,
                pst2_lookup_json_path=lookup_json,
                profile=PST2_V2_PROFILE,
                expected_lookup_sha256=lookup_sha,
                output_mode=OUTPUT_MODE_DICTIONARY,
                max_num_codes=None,
            )
            self.assertEqual(len(dict_entries[0].predictions[0].uris), 5)

            out_cli_json = tmp_path / "cli_out.json"
            main_cli(
                hisco_csv=None,
                pst2_csv=str(pst_csv),
                pst2_lookup_json=str(lookup_json),
                output_formatted_json=str(out_cli_json),
                profile=PST2_V2_PROFILE,
                expected_lookup_sha256=lookup_sha,
                output_mode=OUTPUT_MODE_RECORD,
                max_num_codes=2,
            )
            cli_payload = json.loads(out_cli_json.read_text(encoding="utf-8"))
            self.assertEqual(len(cli_payload[0]["predictions"][0]["uris"]), 2)

            # Explicit max_num_codes=6 rejected everywhere.
            with self.assertRaises(ValueError):
                format_predictions(
                    pst2_csv_path=pst_csv,
                    pst2_lookup_json_path=lookup_json,
                    profile=PST2_V2_PROFILE,
                    max_num_codes=6,
                )
            with self.assertRaises(ValueError):
                stream_format_record_mode_to_json(
                    tmp_path / "bad.json",
                    pst2_csv_path=pst_csv,
                    pst2_lookup_json_path=lookup_json,
                    profile=PST2_V2_PROFILE,
                    max_num_codes=6,
                )
            with self.assertRaises(ValueError):
                RunMetadata(run_id="r", timestamp="t", source_file="s", slot_capacity=6)
            with self.assertRaises(ValueError):
                RunMetadata(run_id="r", timestamp="t", source_file="s", slot_capacity=5, max_num_codes=6)

            # strict_slot_cap=True explicitly rejects non-empty slot 6 (including pst2_6).
            pst2_six_csv = tmp_path / "six_pst2.csv"
            pst2_six_csv.write_text(
                "row_ordinal,id,occ1_raw,lang,conf,pst2_1,pst2_2,pst2_3,pst2_4,pst2_5,pst2_6\n"
                '0,001,"multi-occ",en,0.9,"1,1,0,0,0,0,0,0,0","2,1,0,0,0,0,0,0,0","3,1,0,0,0,0,0,0,0","4,1,0,0,0,0,0,0,0","5,1,0,0,0,0,0,0,0","6,1,0,0,0,0,0,0,0"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                format_predictions(
                    pst2_csv_path=pst2_six_csv,
                    pst2_lookup_json_path=lookup_json,
                    profile=PST2_V2_PROFILE,
                    expected_lookup_sha256=lookup_sha,
                    output_mode=OUTPUT_MODE_RECORD,
                    strict_slot_cap=True,
                )

            # >5 semicolon-delimited URIs or codes in CSV cells are explicitly rejected in pst2_v2.
            six_uuids = list(self._six_code_lookup().keys())
            semi_uris_csv = tmp_path / "six_semi_uris.csv"
            semi_uris_csv.write_text(
                "row_ordinal,id,occ1_raw,lang,input_status,reason,decision_method,uris\n"
                f'0,001,"weird",en,no_signal,rule_test,rule,"{";".join("pst2:" + u for u in six_uuids)}"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                format_predictions(
                    pst2_csv_path=semi_uris_csv,
                    pst2_lookup_json_path=lookup_json,
                    profile=PST2_V2_PROFILE,
                    expected_lookup_sha256=lookup_sha,
                    output_mode=OUTPUT_MODE_RECORD,
                )

            semi_codes_csv = tmp_path / "six_semi_codes.csv"
            semi_codes_csv.write_text(
                "row_ordinal,id,occ1_raw,lang,pst_1,codes\n"
                '0,001,"multi",en,"1,1,0,0,0,0,0,0,0","1,1,0,0,0,0,0,0,0;2,1,0,0,0,0,0,0,0;3,1,0,0,0,0,0,0,0;4,1,0,0,0,0,0,0,0;5,1,0,0,0,0,0,0,0;6,1,0,0,0,0,0,0,0"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                format_predictions(
                    pst2_csv_path=semi_codes_csv,
                    pst2_lookup_json_path=lookup_json,
                    profile=PST2_V2_PROFILE,
                    expected_lookup_sha256=lookup_sha,
                    output_mode=OUTPUT_MODE_RECORD,
                )

    def test_v2_rejects_stale_occpast_lookup_and_protects_existing_outputs(self):
        from format_preds import main_cli, write_json
        from histocc.provenance import ProvenanceError
        from histocc.pst2_lookup import LookupDigestMismatchError

        repo_root = Path(__file__).resolve().parents[1]
        legacy_lookup = repo_root / "predictions" / "occpast" / "updatedPST2CodeDict.json"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lookup_json = tmp_path / "PST2_Code_Lookup.json"
            lookup_json.write_text(json.dumps(self._six_code_lookup()), encoding="utf-8")
            pst_csv = tmp_path / "ok.csv"
            pst_csv.write_text(
                "row_ordinal,id,occ1_raw,lang,conf,pst_1\n"
                '0,001,"farmer",en,0.9,"1,1,0,0,0,0,0,0,0"\n',
                encoding="utf-8",
            )

            # Stale OCCPAST lookup path rejected under pst2_v2 even without expected_lookup_sha256!
            if legacy_lookup.is_file():
                with self.assertRaises(ProvenanceError):
                    format_predictions(
                        pst2_csv_path=pst_csv,
                        pst2_lookup_json_path=legacy_lookup,
                        profile=PST2_V2_PROFILE,
                    )
                copied_legacy = tmp_path / "copied_legacy.json"
                copied_legacy.write_bytes(legacy_lookup.read_bytes())
                with self.assertRaises(LookupDigestMismatchError):
                    stream_format_record_mode_to_json(
                        tmp_path / "never_written.json",
                        pst2_csv_path=pst_csv,
                        pst2_lookup_json_path=copied_legacy,
                        profile=PST2_V2_PROFILE,
                    )
                self.assertFalse((tmp_path / "never_written.json").exists())

            # allowed_data_root containment rejects lookup outside allowed directory.
            allowed_dir = tmp_path / "allowed_repo"
            allowed_dir.mkdir()
            with self.assertRaises(ProvenanceError):
                format_predictions(
                    pst2_csv_path=pst_csv,
                    pst2_lookup_json_path=lookup_json,
                    profile=PST2_V2_PROFILE,
                    allowed_data_root=allowed_dir,
                )

            # Output path safety: refuses silent overwrite unless overwrite=True.
            out_json = tmp_path / "existing.json"
            write_json(out_json, [{"legacy": True}])
            with self.assertRaises(FileExistsError):
                write_json(out_json, [{"new": True}])
            with self.assertRaises(FileExistsError):
                stream_format_record_mode_to_json(
                    out_json,
                    pst2_csv_path=pst_csv,
                    pst2_lookup_json_path=lookup_json,
                    profile=PST2_V2_PROFILE,
                )
            with self.assertRaises(FileExistsError):
                main_cli(
                    hisco_csv=None,
                    pst2_csv=str(pst_csv),
                    pst2_lookup_json=str(lookup_json),
                    output_formatted_json=str(out_json),
                    profile=PST2_V2_PROFILE,
                )
            # Legacy content remained completely untouched!
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8")), [{"legacy": True}])

            # Explicit overwrite=True succeeds cleanly.
            stream_format_record_mode_to_json(
                out_json,
                pst2_csv_path=pst_csv,
                pst2_lookup_json_path=lookup_json,
                profile=PST2_V2_PROFILE,
                overwrite=True,
            )
            self.assertEqual(len(json.loads(out_json.read_text(encoding="utf-8"))), 1)


if __name__ == "__main__":
    unittest.main()
