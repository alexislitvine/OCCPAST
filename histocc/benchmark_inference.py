"""End-to-end inference benchmark and output parity harness (Package F5).

Pure-Python + NumPy with optional PyTorch/CUDA instrumentation. Records:
- Cold load time (``cold_load_seconds``)
- Warm throughput in unique inputs/sec AND source rows/sec
- Per-batch latency distribution (``p50``, ``p95``, ``mean`` in milliseconds)
- Peak host memory (``tracemalloc`` + OS RSS) and peak device memory (CUDA when active)
- Truncations, cache hits/misses/evictions, URI failures, incomplete URI mappings,
  and review volume/rate
- Declared ``device``, ``batch_size``, and ``input_mix`` metadata
- Explicit output parity check between baseline and candidate implementations
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import resource
import sys
import time
import tracemalloc
from typing import Any, Callable, Mapping, Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - pure-Python environment without torch
    torch = None  # type: ignore[assignment]

from .calibration import (
    RawPredictionSignals,
    SetCorrectnessCalibrator,
    route_prediction_for_review,
)
from .input_profiles import (
    HARD_MAX_PREDICTED_CODES,
    PST2_V2_PROFILE,
    InputProfile,
    build_model_input,
    get_input_profile,
)
from .no_signal import (
    DEFAULT_FREE_TEXT_POLICY,
    STATUS_MISSING,
    STATUS_NEEDS_CONTEXT,
    STATUS_NEEDS_REVIEW,
    STATUS_NO_SIGNAL,
    SourcePolicy,
    screen_batch,
)
from .prediction_assets import (
    BoundedInferenceCache,
    build_inference_cache_key,
)
from .pst2_lookup import PST2Lookup
from .utils.decoder import DECODER_VERSION, DecodedRowScore, validate_max_num_codes


@dataclass(frozen=True)
class BenchmarkRow:
    """One labeled workload entry declaring its representative input mix category."""

    raw_text: str
    lang: str = "en"
    category: str = "single"  # "single", "multi", "no_signal", "blank", "overlength"
    expected_code_count: int = 1


@dataclass(frozen=True)
class BenchmarkInputMix:
    """Declared composition of the benchmark workload."""

    total_source_rows: int
    unique_inputs: int
    single_occupation_rows: int
    multi_occupation_rows: int
    no_signal_or_blank_rows: int
    overlength_rows: int
    languages: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_source_rows": self.total_source_rows,
            "unique_inputs": self.unique_inputs,
            "single_occupation_rows": self.single_occupation_rows,
            "multi_occupation_rows": self.multi_occupation_rows,
            "no_signal_or_blank_rows": self.no_signal_or_blank_rows,
            "overlength_rows": self.overlength_rows,
            "languages": dict(sorted(self.languages.items())),
        }


@dataclass(frozen=True)
class ParityCheckResult:
    """Output parity verification comparing baseline vs candidate predictions."""

    passed: bool
    checked_rows: int
    mismatch_count: int
    mismatches: tuple[dict[str, Any], ...] = ()
    score_atol: float = 1e-5

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checked_rows": self.checked_rows,
            "mismatch_count": self.mismatch_count,
            "mismatches": list(self.mismatches),
            "score_atol": self.score_atol,
        }


@dataclass(frozen=True)
class InferenceBenchmarkReport:
    """Complete end-to-end Package F5 measurement report."""

    cold_load_seconds: float
    warm_total_seconds: float
    warm_throughput_unique_per_sec: float
    warm_throughput_source_rows_per_sec: float
    batch_latency_p50_ms: float
    batch_latency_p95_ms: float
    batch_latency_mean_ms: float
    batch_count: int
    peak_host_memory_bytes: int
    peak_rss_bytes: int
    peak_device_memory_bytes: int | None
    truncations: int
    cache_hits: int
    cache_misses: int
    cache_evictions: int
    uri_failures: int
    incomplete_uri_mappings: int
    review_volume: int
    review_rate: float
    device: str
    batch_size: int
    input_mix: BenchmarkInputMix
    parity: ParityCheckResult | None = None
    profile: str = PST2_V2_PROFILE
    decoder_version: str = DECODER_VERSION
    calibration_version: str | None = None
    weights_id: str | None = None
    notes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cold_load_seconds": self.cold_load_seconds,
            "warm_total_seconds": self.warm_total_seconds,
            "warm_throughput_unique_per_sec": self.warm_throughput_unique_per_sec,
            "warm_throughput_source_rows_per_sec": self.warm_throughput_source_rows_per_sec,
            "batch_latency_p50_ms": self.batch_latency_p50_ms,
            "batch_latency_p95_ms": self.batch_latency_p95_ms,
            "batch_latency_mean_ms": self.batch_latency_mean_ms,
            "batch_count": self.batch_count,
            "peak_host_memory_bytes": self.peak_host_memory_bytes,
            "peak_rss_bytes": self.peak_rss_bytes,
            "peak_device_memory_bytes": self.peak_device_memory_bytes,
            "truncations": self.truncations,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_evictions": self.cache_evictions,
            "uri_failures": self.uri_failures,
            "incomplete_uri_mappings": self.incomplete_uri_mappings,
            "review_volume": self.review_volume,
            "review_rate": self.review_rate,
            "device": self.device,
            "batch_size": self.batch_size,
            "input_mix": self.input_mix.to_dict(),
            "parity": None if self.parity is None else self.parity.to_dict(),
            "profile": self.profile,
            "decoder_version": self.decoder_version,
            "calibration_version": self.calibration_version,
            "weights_id": self.weights_id,
            "notes": dict(self.notes),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False, ensure_ascii=False)

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.to_json() + "\n", encoding="utf-8")
        return out_path


REPRESENTATIVE_BENCHMARK_SEEDS: tuple[BenchmarkRow, ...] = (
    # Single occupations across languages & punctuation conventions
    BenchmarkRow("blacksmith", "en", "single", 1),
    BenchmarkRow("Ag. lab.", "en", "single", 1),
    BenchmarkRow("WINE & SPIRIT AGENT", "en", "single", 1),
    BenchmarkRow("cultivateur-propriétaire", "fr", "single", 1),
    BenchmarkRow("Bäcker", "de", "single", 1),
    BenchmarkRow("слесарь", "ru", "single", 1),
    BenchmarkRow("農", "ja", "single", 1),
    BenchmarkRow("PRIVATE 1/16 REGIMENT", "en", "single", 1),
    # Multiple occupations (2..5 codes)
    BenchmarkRow("smith/baker", "en", "multi", 2),
    BenchmarkRow("farmer & carrier", "en", "multi", 2),
    BenchmarkRow("draper, grocer", "en", "multi", 2),
    BenchmarkRow("Stadtrat,Kirchenpfleger, Rittmeister", "de", "multi", 3),
    BenchmarkRow("baker, butcher, brewer, miller and innkeeper", "en", "multi", 5),
    BenchmarkRow("meunier / boulanger", "fr", "multi", 2),
    # Textual normalization variant of an earlier title
    BenchmarkRow("  smith/baker  ", "en", "multi", 2),
    # Blanks / no-signal / mixed symbols
    BenchmarkRow("", "en", "blank", 0),
    BenchmarkRow("***", "en", "no_signal", 0),
    BenchmarkRow("1234", "da", "no_signal", 0),
    BenchmarkRow("12/34", "en", "no_signal", 0),
)


def build_representative_workload(
    *,
    n_repeats: int = 4,
    include_overlength: bool = True,
    include_no_signal: bool = True,
) -> list[BenchmarkRow]:
    """Build a representative benchmark workload covering singles, multiples, duplicates, blanks, and overlength."""
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}.")

    seeds = [
        row
        for row in REPRESENTATIVE_BENCHMARK_SEEDS
        if include_no_signal or row.category not in {"blank", "no_signal"}
    ]
    if include_overlength:
        long_title = (
            "master agricultural labourer and seasonal estate bailiff, "
            "assistant parish surveyor, licensed carrier, timber merchant "
            "and blacksmith"
        )
        seeds.append(BenchmarkRow(long_title, "en", "overlength", 3))

    workload: list[BenchmarkRow] = []
    for _ in range(n_repeats):
        workload.extend(seeds)
    return workload


def _coerce_workload_rows(
    workload: Sequence[BenchmarkRow | tuple[str, str] | Mapping[str, Any]],
) -> list[BenchmarkRow]:
    rows: list[BenchmarkRow] = []
    for item in workload:
        if isinstance(item, BenchmarkRow):
            rows.append(item)
        elif isinstance(item, tuple) and len(item) >= 2:
            rows.append(
                BenchmarkRow(
                    raw_text=str(item[0]),
                    lang=str(item[1]),
                    category=str(item[2]) if len(item) >= 3 else "single",
                    expected_code_count=int(item[3]) if len(item) >= 4 else 1,
                )
            )
        elif isinstance(item, Mapping):
            rows.append(
                BenchmarkRow(
                    raw_text=str(item.get("raw_text", "")),
                    lang=str(item.get("lang", "unk")),
                    category=str(item.get("category", "single")),
                    expected_code_count=int(item.get("expected_code_count", 1)),
                )
            )
        else:
            raise TypeError(f"Unsupported workload row type: {type(item).__name__}")
    return rows


def summarize_input_mix(
    workload: Sequence[BenchmarkRow | tuple[str, str] | Mapping[str, Any]],
    *,
    profile: str | InputProfile = PST2_V2_PROFILE,
    source_policy: SourcePolicy | None = DEFAULT_FREE_TEXT_POLICY,
    lookup: PST2Lookup | None = None,
) -> BenchmarkInputMix:
    """Summarize source-row vs unique-input composition of a benchmark workload."""
    rows = _coerce_workload_rows(workload)
    prof = get_input_profile(profile)
    raw_texts = [r.raw_text for r in rows]
    decisions = (
        screen_batch(raw_texts, policy=source_policy, lookup=lookup)
        if source_policy is not None
        else None
    )

    unique_pairs: set[tuple[str, str]] = set()
    langs: dict[str, int] = {}
    single_cnt = 0
    multi_cnt = 0
    no_sig_cnt = 0
    overlen_cnt = 0

    for idx, row in enumerate(rows):
        prep = build_model_input(row.raw_text, row.lang, profile=prof)
        langs[prep.normalized_lang] = langs.get(prep.normalized_lang, 0) + 1
        if prep.is_overlength:
            overlen_cnt += 1

        is_skipped = decisions is not None and decisions[idx].skip_encoder
        if is_skipped or row.category in {"blank", "no_signal"}:
            no_sig_cnt += 1
        else:
            unique_pairs.add((prep.normalized_lang, prep.normalized_text))
            if row.category == "multi" or row.expected_code_count > 1:
                multi_cnt += 1
            else:
                single_cnt += 1

    return BenchmarkInputMix(
        total_source_rows=len(rows),
        unique_inputs=len(unique_pairs),
        single_occupation_rows=single_cnt,
        multi_occupation_rows=multi_cnt,
        no_signal_or_blank_rows=no_sig_cnt,
        overlength_rows=overlen_cnt,
        languages=langs,
    )


def _sync_device_if_cuda(device: str) -> None:
    if torch is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(torch.device(device))


def _reset_cuda_peak_memory(device: str) -> bool:
    if torch is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.device(device))
        return True
    return False


def _read_cuda_peak_memory(device: str) -> int | None:
    if torch is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated(torch.device(device)))
    return None


def _read_process_max_rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On Linux ru_maxrss is in KiB; on macOS it is in bytes.
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def check_output_parity(
    baseline_outputs: Sequence[Mapping[str, Any]],
    candidate_outputs: Sequence[Mapping[str, Any]],
    *,
    score_atol: float = 1e-5,
    max_reported_mismatches: int = 20,
) -> ParityCheckResult:
    """Verify exact prediction parity for implementation-only speed optimizations (F5)."""
    mismatches: list[dict[str, Any]] = []
    if len(baseline_outputs) != len(candidate_outputs):
        mismatches.append(
            {
                "row": None,
                "field": "row_count",
                "baseline": len(baseline_outputs),
                "candidate": len(candidate_outputs),
            }
        )
        return ParityCheckResult(
            passed=False,
            checked_rows=min(len(baseline_outputs), len(candidate_outputs)),
            mismatch_count=1,
            mismatches=tuple(mismatches),
            score_atol=score_atol,
        )

    exact_fields = ("codes", "uris", "input_status", "review_status", "hit_slot_cap")
    float_fields = ("log_prob_sum", "mean_log_prob", "calibrated_prob")
    total_mismatches = 0

    for idx, (base_row, cand_row) in enumerate(zip(baseline_outputs, candidate_outputs)):
        for fld in exact_fields:
            b_val = base_row.get(fld)
            c_val = cand_row.get(fld)
            if isinstance(b_val, (list, tuple)) and isinstance(c_val, (list, tuple)):
                b_cmp = tuple(b_val)
                c_cmp = tuple(c_val)
            else:
                b_cmp = b_val
                c_cmp = c_val
            if b_cmp != c_cmp:
                total_mismatches += 1
                if len(mismatches) < max_reported_mismatches:
                    mismatches.append(
                        {"row": idx, "field": fld, "baseline": b_val, "candidate": c_val}
                    )

        for fld in float_fields:
            b_val = base_row.get(fld)
            c_val = cand_row.get(fld)
            if b_val is None and c_val is None:
                continue
            if (b_val is None) != (c_val is None) or abs(float(b_val) - float(c_val)) > score_atol:
                total_mismatches += 1
                if len(mismatches) < max_reported_mismatches:
                    mismatches.append(
                        {"row": idx, "field": fld, "baseline": b_val, "candidate": c_val}
                    )

    return ParityCheckResult(
        passed=(total_mismatches == 0),
        checked_rows=len(baseline_outputs),
        mismatch_count=total_mismatches,
        mismatches=tuple(mismatches),
        score_atol=score_atol,
    )


def _normalize_batch_prediction_item(raw_item: Mapping[str, Any]) -> dict[str, Any]:
    codes_raw = raw_item.get("codes")
    if codes_raw is None:
        codes_list: list[str] = []
        slot_i = 1
        while f"pst_{slot_i}" in raw_item:
            val = raw_item.get(f"pst_{slot_i}")
            if val is not None and str(val).strip() not in {"", "0", "nan", "None"}:
                codes_list.append(str(val).strip())
            slot_i += 1
        codes_tuple = tuple(codes_list)
    else:
        codes_tuple = tuple(str(c).strip() for c in codes_raw if str(c).strip())

    score_obj = raw_item.get("score")
    if isinstance(score_obj, DecodedRowScore):
        score_dict = score_obj.to_dict()
    elif isinstance(score_obj, Mapping):
        score_dict = dict(score_obj)
    else:
        score_dict = None

    return {
        "codes": codes_tuple,
        "score": score_obj if isinstance(score_obj, DecodedRowScore) else None,
        "score_dict": score_dict,
        "log_prob_sum": (
            score_obj.log_prob_sum
            if isinstance(score_obj, DecodedRowScore)
            else raw_item.get("log_prob_sum")
        ),
        "mean_log_prob": (
            score_obj.mean_log_prob
            if isinstance(score_obj, DecodedRowScore)
            else raw_item.get("mean_log_prob")
        ),
        "hit_slot_cap": (
            score_obj.hit_slot_cap
            if isinstance(score_obj, DecodedRowScore)
            else bool(raw_item.get("hit_slot_cap", False))
        ),
        "flat_agreement": raw_item.get("flat_agreement"),
        "is_invalid_prediction": bool(raw_item.get("is_invalid_prediction", False)),
    }


def _execute_pipeline_pass(
    *,
    loaded_artifact: Any,
    batch_predict_fn: Callable[[Any, list[str], list[str], int], Sequence[Mapping[str, Any]]],
    rows: list[BenchmarkRow],
    batch_size: int,
    device: str,
    prof: InputProfile,
    source_policy: SourcePolicy | None,
    pst2_lookup: PST2Lookup | None,
    calibrator: SetCorrectnessCalibrator | None,
    max_num_codes: int,
    slot_capacity: int,
    cache_max_entries: int,
    weights_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_texts = [r.raw_text for r in rows]
    raw_langs = [r.lang for r in rows]

    lookup_sha = pst2_lookup.sha256 if pst2_lookup is not None else None
    policy_key = (
        source_policy.cache_key(scheme_digest=lookup_sha)
        if source_policy is not None
        else "none"
    )
    decoding_opts = {
        "slot_capacity": slot_capacity,
        "max_num_codes": max_num_codes,
        "decoder_version": DECODER_VERSION,
    }

    cache = BoundedInferenceCache(max_entries=cache_max_entries)
    decisions = (
        screen_batch(raw_texts, policy=source_policy, lookup=pst2_lookup)
        if source_policy is not None
        else None
    )
    prepared = [
        build_model_input(
            (decisions[i].resolved_text if decisions is not None and decisions[i].resolved_text is not None else raw_texts[i]),
            raw_langs[i],
            profile=prof,
        )
        for i in range(len(rows))
    ]

    truncations = sum(1 for p in prepared if p.is_overlength)

    # Identify unique uncached usable inputs while measuring cache hits cleanly.
    row_cache_key: dict[int, str] = {}
    cached_results: dict[int, dict[str, Any]] = {}
    miss_key_to_uidx: dict[str, int] = {}
    miss_keys: list[str] = []
    miss_texts: list[str] = []
    miss_langs: list[str] = []
    miss_row_to_uidx: dict[int, int] = {}

    for idx, prep in enumerate(prepared):
        if decisions is not None and decisions[idx].skip_encoder:
            continue
        ck = build_inference_cache_key(
            weights_id=weights_id,
            input_profile=prof,
            source_policy_cache_key=policy_key,
            lookup_sha256=lookup_sha,
            decoding_options=decoding_opts,
            lang=prep.normalized_lang,
            model_text=prep.normalized_text,
        )
        row_cache_key[idx] = ck
        if ck in miss_key_to_uidx:
            cache.hits += 1
            miss_row_to_uidx[idx] = miss_key_to_uidx[ck]
        else:
            hit = cache.get(ck)
            if hit is not None:
                cached_results[idx] = hit
            else:
                miss_key_to_uidx[ck] = len(miss_keys)
                miss_keys.append(ck)
                miss_texts.append(prep.normalized_text)
                miss_langs.append(prep.normalized_lang)
                miss_row_to_uidx[idx] = miss_key_to_uidx[ck]

    batch_latencies_ms: list[float] = []
    miss_predictions: list[dict[str, Any]] = []

    for start in range(0, len(miss_texts), batch_size):
        b_texts = miss_texts[start : start + batch_size]
        b_langs = miss_langs[start : start + batch_size]
        _sync_device_if_cuda(device)
        t0 = time.perf_counter()
        raw_out = batch_predict_fn(loaded_artifact, b_texts, b_langs, max_num_codes)
        _sync_device_if_cuda(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        batch_latencies_ms.append(elapsed_ms)

        if len(raw_out) != len(b_texts):
            raise ValueError(
                f"batch_predict_fn returned {len(raw_out)} items for batch of {len(b_texts)}."
            )
        for item in raw_out:
            miss_predictions.append(_normalize_batch_prediction_item(item))

    for uidx, pred_item in enumerate(miss_predictions):
        cache.put(miss_keys[uidx], pred_item)
    for row_idx, uidx in miss_row_to_uidx.items():
        cached_results[row_idx] = miss_predictions[uidx]

    # Assemble row-level outputs + count URI failures, incomplete mappings, review volume.
    outputs: list[dict[str, Any]] = []
    uri_failures = 0
    incomplete_uri_mappings = 0
    review_volume = 0

    for idx, prep in enumerate(prepared):
        dec = decisions[idx] if decisions is not None else None
        if dec is not None and dec.skip_encoder:
            routing = route_prediction_for_review(
                signals=None,
                calibrator=calibrator,
                input_status=dec.input_status,
                input_reason=dec.reason,
            )
            if routing.needs_review:
                review_volume += 1
            outputs.append(
                {
                    "row_ordinal": idx,
                    "raw_text": rows[idx].raw_text,
                    "lang": prep.normalized_lang,
                    "codes": list(dec.codes),
                    "uris": list(dec.uris),
                    "unmapped_codes": [],
                    "input_status": dec.input_status,
                    "review_status": routing.status,
                    "review_reasons": list(routing.reasons),
                    "hit_slot_cap": False,
                    "is_overlength": prep.is_overlength,
                    "log_prob_sum": None,
                    "mean_log_prob": None,
                    "calibrated_prob": None,
                }
            )
            continue

        pred = cached_results[idx]
        pred_codes = list(pred["codes"])
        if len(pred_codes) > max_num_codes or len(pred_codes) > HARD_MAX_PREDICTED_CODES:
            raise ValueError(
                f"Benchmark predictor returned {len(pred_codes)} codes for row {idx}, "
                f"exceeding limit min(max_num_codes={max_num_codes}, {HARD_MAX_PREDICTED_CODES})."
            )
        mapped_uris: list[str] = []
        exact_codes: list[str] = []
        unmapped_codes: list[str] = []

        if pst2_lookup is not None:
            for code in pred_codes:
                rec = pst2_lookup.resolve_machine_code(code)
                if rec is not None:
                    if rec.curie not in mapped_uris:
                        mapped_uris.append(rec.curie)
                        exact_codes.append(rec.exact_code)
                else:
                    unmapped_codes.append(code)
                    uri_failures += 1
            if unmapped_codes:
                incomplete_uri_mappings += 1
        else:
            exact_codes = pred_codes

        score_obj = pred.get("score")
        signals = (
            RawPredictionSignals.from_decoded_score(
                score_obj,
                is_truncated=prep.is_overlength,
                truncated_token_count=prep.truncated_token_count,
                flat_agreement=pred.get("flat_agreement"),
                lang=prep.normalized_lang,
            )
            if isinstance(score_obj, DecodedRowScore)
            else None
        )
        routing = route_prediction_for_review(
            signals=signals,
            calibrator=calibrator,
            input_status="usable",
            is_invalid_prediction=bool(pred.get("is_invalid_prediction", False)),
            has_duplicate_codes=(len(pred_codes) != len(set(pred_codes))),
            unmapped_codes=unmapped_codes,
        )
        if routing.needs_review:
            review_volume += 1

        outputs.append(
            {
                "row_ordinal": idx,
                "raw_text": rows[idx].raw_text,
                "lang": prep.normalized_lang,
                "codes": exact_codes,
                "uris": mapped_uris,
                "unmapped_codes": unmapped_codes,
                "input_status": dec.input_status if dec is not None else "usable",
                "review_status": routing.status,
                "review_reasons": list(routing.reasons),
                "hit_slot_cap": bool(pred.get("hit_slot_cap", False)),
                "is_overlength": prep.is_overlength,
                "log_prob_sum": pred.get("log_prob_sum"),
                "mean_log_prob": pred.get("mean_log_prob"),
                "calibrated_prob": routing.calibrated_prob,
            }
        )

    cache_stats = cache.stats()
    cache.close()
    metrics = {
        "batch_latencies_ms": batch_latencies_ms,
        "truncations": truncations,
        "cache_hits": cache_stats["hits"],
        "cache_misses": cache_stats["misses"],
        "cache_evictions": cache_stats["evictions"],
        "uri_failures": uri_failures,
        "incomplete_uri_mappings": incomplete_uri_mappings,
        "review_volume": review_volume,
    }
    return outputs, metrics


def run_inference_benchmark(
    *,
    loader_fn: Callable[[], Any],
    batch_predict_fn: Callable[[Any, list[str], list[str], int], Sequence[Mapping[str, Any]]],
    workload: Sequence[BenchmarkRow | tuple[str, str] | Mapping[str, Any]] | None = None,
    batch_size: int = 32,
    device: str = "cpu",
    profile: str | InputProfile = PST2_V2_PROFILE,
    source_policy: SourcePolicy | None = DEFAULT_FREE_TEXT_POLICY,
    pst2_lookup: PST2Lookup | None = None,
    calibrator: SetCorrectnessCalibrator | None = None,
    max_num_codes: int = 5,
    slot_capacity: int = 5,
    cache_max_entries: int = 50_000,
    warmup_batches: int = 1,
    baseline_outputs: Sequence[Mapping[str, Any]] | None = None,
    baseline_batch_predict_fn: Callable[[Any, list[str], list[str], int], Sequence[Mapping[str, Any]]] | None = None,
    score_atol: float = 1e-5,
    weights_id: str | None = None,
    notes: Mapping[str, Any] | None = None,
) -> InferenceBenchmarkReport:
    """Measure end-to-end cold load, warm throughput, latency, memory, quality counters, and parity."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    eff_max_codes = validate_max_num_codes(max_num_codes, slot_capacity)
    prof = get_input_profile(profile)
    rows = _coerce_workload_rows(workload if workload is not None else build_representative_workload())
    if not rows:
        raise ValueError("Benchmark workload cannot be empty.")

    input_mix = summarize_input_mix(
        rows,
        profile=prof,
        source_policy=source_policy,
        lookup=pst2_lookup,
    )

    # 1. Measure cold load time.
    _sync_device_if_cuda(device)
    t_load_start = time.perf_counter()
    loaded_artifact = loader_fn()
    _sync_device_if_cuda(device)
    cold_load_seconds = time.perf_counter() - t_load_start

    resolved_weights_id = weights_id or str(getattr(loaded_artifact, "weights_id", "benchmark_weights"))

    # 2. Warmup pass (excluded from warm throughput & latency timings).
    if warmup_batches > 0:
        warm_sample_texts = [r.raw_text for r in rows[: min(len(rows), batch_size)] if r.raw_text.strip()]
        warm_sample_langs = [r.lang for r in rows[: len(warm_sample_texts)]]
        if warm_sample_texts:
            for _ in range(warmup_batches):
                batch_predict_fn(loaded_artifact, warm_sample_texts, warm_sample_langs, eff_max_codes)
                _sync_device_if_cuda(device)

    # 3. Timed warm measurement pass with host & optional CUDA peak memory tracking.
    has_cuda = _reset_cuda_peak_memory(device)
    tracemalloc_was_running = tracemalloc.is_tracing()
    if not tracemalloc_was_running:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    _sync_device_if_cuda(device)
    t_warm_start = time.perf_counter()
    candidate_outputs, metrics = _execute_pipeline_pass(
        loaded_artifact=loaded_artifact,
        batch_predict_fn=batch_predict_fn,
        rows=rows,
        batch_size=batch_size,
        device=device,
        prof=prof,
        source_policy=source_policy,
        pst2_lookup=pst2_lookup,
        calibrator=calibrator,
        max_num_codes=eff_max_codes,
        slot_capacity=slot_capacity,
        cache_max_entries=cache_max_entries,
        weights_id=resolved_weights_id,
    )
    _sync_device_if_cuda(device)
    warm_total_seconds = max(time.perf_counter() - t_warm_start, 1e-9)

    _, peak_host_bytes = tracemalloc.get_traced_memory()
    if not tracemalloc_was_running:
        tracemalloc.stop()
    peak_rss_bytes = _read_process_max_rss_bytes()
    peak_device_bytes = _read_cuda_peak_memory(device) if has_cuda else None

    latencies = metrics["batch_latencies_ms"]
    if latencies:
        lat_arr = np.asarray(latencies, dtype=np.float64)
        p50_ms = float(np.percentile(lat_arr, 50))
        p95_ms = float(np.percentile(lat_arr, 95))
        mean_ms = float(np.mean(lat_arr))
    else:
        p50_ms = 0.0
        p95_ms = 0.0
        mean_ms = 0.0

    # 4. Optional output parity check against baseline outputs or baseline predictor.
    parity_result: ParityCheckResult | None = None
    if baseline_outputs is not None:
        parity_result = check_output_parity(
            baseline_outputs,
            candidate_outputs,
            score_atol=score_atol,
        )
    elif baseline_batch_predict_fn is not None:
        base_out, _ = _execute_pipeline_pass(
            loaded_artifact=loaded_artifact,
            batch_predict_fn=baseline_batch_predict_fn,
            rows=rows,
            batch_size=batch_size,
            device=device,
            prof=prof,
            source_policy=source_policy,
            pst2_lookup=pst2_lookup,
            calibrator=calibrator,
            max_num_codes=eff_max_codes,
            slot_capacity=slot_capacity,
            cache_max_entries=cache_max_entries,
            weights_id=resolved_weights_id,
        )
        parity_result = check_output_parity(
            base_out,
            candidate_outputs,
            score_atol=score_atol,
        )

    total_rows = input_mix.total_source_rows
    review_rate = metrics["review_volume"] / total_rows if total_rows > 0 else 0.0

    return InferenceBenchmarkReport(
        cold_load_seconds=float(cold_load_seconds),
        warm_total_seconds=float(warm_total_seconds),
        warm_throughput_unique_per_sec=float(input_mix.unique_inputs / warm_total_seconds),
        warm_throughput_source_rows_per_sec=float(total_rows / warm_total_seconds),
        batch_latency_p50_ms=p50_ms,
        batch_latency_p95_ms=p95_ms,
        batch_latency_mean_ms=mean_ms,
        batch_count=len(latencies),
        peak_host_memory_bytes=int(peak_host_bytes),
        peak_rss_bytes=int(peak_rss_bytes),
        peak_device_memory_bytes=peak_device_bytes,
        truncations=int(metrics["truncations"]),
        cache_hits=int(metrics["cache_hits"]),
        cache_misses=int(metrics["cache_misses"]),
        cache_evictions=int(metrics["cache_evictions"]),
        uri_failures=int(metrics["uri_failures"]),
        incomplete_uri_mappings=int(metrics["incomplete_uri_mappings"]),
        review_volume=int(metrics["review_volume"]),
        review_rate=float(review_rate),
        device=str(device),
        batch_size=int(batch_size),
        input_mix=input_mix,
        parity=parity_result,
        profile=prof.name,
        decoder_version=DECODER_VERSION,
        calibration_version=(
            calibrator.binding.calibrator_version if calibrator is not None else None
        ),
        weights_id=resolved_weights_id,
        notes=dict(notes or {}),
    )


def run_decoder_smoke_benchmark(
    *,
    batch_size: int = 8,
    n_repeats: int = 3,
    max_num_codes: int = 5,
    calibrator: SetCorrectnessCalibrator | None = None,
) -> InferenceBenchmarkReport:
    """Pure-Python + NumPy end-to-end smoke benchmark using ``ConstrainedSetDecoder``."""
    from .formatter.general_purpose import construct_pst2_v2_formatter
    from .utils.decoder import CompiledPrefixTable, ConstrainedSetDecoder

    sample_lookup_dict = {
        "11111111-1111-4111-8111-111111111111": {"code": "1,1,1,0,0,0,0,0", "name": "farmer"},
        "22222222-2222-4222-8222-222222222222": {"code": "2,35,4,1,2,0,0,0", "name": "blacksmith"},
        "33333333-3333-4333-8333-333333333333": {"code": "3,5,13,1,4,1,2,7,1", "name": "wine agent"},
        "44444444-4444-4444-8444-444444444444": {"code": "2,35,4,1,3,0,0,0", "name": "baker"},
        "55555555-5555-4555-8555-555555555555": {"code": "4,2,1,0,0,0,0,0", "name": "carrier"},
    }
    lookup = PST2Lookup.from_mapping(sample_lookup_dict, profile=PST2_V2_PROFILE)
    formatter = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)

    def _loader():
        table = CompiledPrefixTable.from_lookup(lookup, formatter, strict=True)
        decoder = ConstrainedSetDecoder(table, slot_capacity=5)
        code_order = [rec.machine_code for rec in lookup.records]
        blocks_by_code = {c: table.code_to_block[c] for c in code_order}
        return {"table": table, "decoder": decoder, "code_order": code_order, "blocks": blocks_by_code}

    def _predict_batch(ctx: dict[str, Any], texts: list[str], langs: list[str], eff_cap: int):
        table: CompiledPrefixTable = ctx["table"]
        decoder: ConstrainedSetDecoder = ctx["decoder"]
        code_order: list[str] = ctx["code_order"]
        blocks_by_code: dict[str, tuple[int, ...]] = ctx["blocks"]

        # Deterministic target block plan per input (1 code for singles, 2..5 for multiples).
        targets_per_row: list[list[tuple[int, ...]]] = []
        for txt in texts:
            low = txt.lower()
            if "innkeeper" in low:
                wanted = code_order[: min(5, eff_cap)]
            elif any(sep in txt for sep in ("/", "&", ",")):
                wanted = code_order[: min(2, eff_cap)]
            else:
                wanted = [code_order[1]]
            targets_per_row.append([blocks_by_code[c] for c in wanted])

        def _step_logits(active_seq: np.ndarray, active_rows: list[int]) -> np.ndarray:
            pos = active_seq.shape[1] - 1
            block_idx = pos // table.block_size
            pos_in_block = pos % table.block_size
            logits = np.full((len(active_rows), table.vocab_size), -2.0, dtype=np.float64)
            for li, r in enumerate(active_rows):
                plan = targets_per_row[r]
                if block_idx < len(plan):
                    logits[li, plan[block_idx][pos_in_block]] = 6.0
                else:
                    logits[li, table.pad_idx] = 6.0
            return logits

        res = decoder.decode_stepwise(_step_logits, len(texts), max_num_codes=eff_cap)
        return [
            {
                "codes": res.codes[i],
                "score": res.scores[i],
            }
            for i in range(len(texts))
        ]

    return run_inference_benchmark(
        loader_fn=_loader,
        batch_predict_fn=_predict_batch,
        baseline_batch_predict_fn=_predict_batch,
        workload=build_representative_workload(n_repeats=n_repeats),
        batch_size=batch_size,
        device="cpu",
        profile=PST2_V2_PROFILE,
        source_policy=DEFAULT_FREE_TEXT_POLICY,
        pst2_lookup=lookup,
        calibrator=calibrator,
        max_num_codes=max_num_codes,
        slot_capacity=5,
        weights_id="smoke_synthetic_weights",
        notes={"mode": "pure_python_decoder_smoke"},
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="End-to-end OCCPAST inference benchmark harness (F5)")
    parser.add_argument("--smoke", action="store_true", help="Run pure-Python decoder smoke benchmark.")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size.")
    parser.add_argument("--repeats", type=int, default=3, help="Workload repeat multiplier.")
    parser.add_argument("--max-num-codes", type=int, default=5, help="Maximum output codes per row.")
    parser.add_argument("--out-json", type=str, default=None, help="Optional path to write JSON report.")
    args = parser.parse_args()

    if not args.smoke:
        raise SystemExit("Pass --smoke for pure-Python smoke benchmark, or invoke run_inference_benchmark() from Python.")

    report = run_decoder_smoke_benchmark(
        batch_size=args.batch_size,
        n_repeats=args.repeats,
        max_num_codes=args.max_num_codes,
    )
    if args.out_json:
        report.save_json(args.out_json)
    print(report.to_json())


__all__ = [
    "BenchmarkInputMix",
    "BenchmarkRow",
    "InferenceBenchmarkReport",
    "ParityCheckResult",
    "REPRESENTATIVE_BENCHMARK_SEEDS",
    "build_representative_workload",
    "check_output_parity",
    "run_decoder_smoke_benchmark",
    "run_inference_benchmark",
    "summarize_input_mix",
]


if __name__ == "__main__":
    main()
