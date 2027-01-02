"""Export anonymous evaluation arrays for both 180k best_val.bin and 200k last.bin.

Reuses the exact data loading, preprocessing, lookup verification, model construction,
and ConstrainedSetDecoder decoding path from audit_pst2_checkpoint.py, while keeping
RUN_DIR and CODE_DIR strictly read-only (all temp dirs and outputs live in --eval-dir).
No raw input strings or test-split rows are exported or scored.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_module_prefix(state_dict: dict) -> dict:
    if any(k.startswith("module.") for k in state_dict):
        return {k[len("module."):] if k.startswith("module.") else k: v for k, v in state_dict.items()}
    return state_dict


def load_ckpt(path: Path) -> tuple[dict, str]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return payload, "weights_only=True"
    except Exception as exc:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return payload, f"weights_only=False ({type(exc).__name__})"


def compare_state_dicts(sd_a: dict, sd_b: dict) -> dict:
    keys_a = set(sd_a.keys())
    keys_b = set(sd_b.keys())
    if keys_a != keys_b:
        return {
            "keys_match": False,
            "only_in_a": len(keys_a - keys_b),
            "only_in_b": len(keys_b - keys_a),
            "max_abs_diff": None,
            "num_tensors_differ": None,
        }
    max_abs = 0.0
    n_diff = 0
    for k in sd_a:
        ta = sd_a[k]
        tb = sd_b[k]
        if torch.is_floating_point(ta) or torch.is_floating_point(tb):
            diff = (ta.float() - tb.float()).abs().max().item()
        else:
            diff = (ta != tb).any().item()
            diff = 1.0 if diff else 0.0
        if diff > 0.0:
            n_diff += 1
            if diff > max_abs:
                max_abs = diff
    return {
        "keys_match": True,
        "only_in_a": 0,
        "only_in_b": 0,
        "max_abs_diff": float(max_abs),
        "num_tensors_differ": int(n_diff),
        "total_tensors": int(len(keys_a)),
    }


def padded(ids, width: int = 5) -> list[int]:
    vals = list(ids)
    if len(vals) > width:
        raise ValueError(f"Expected <= {width} codes, got {len(vals)}")
    return vals + [-1] * (width - len(vals))


def write_status(eval_dir: Path, payload: dict) -> None:
    payload = dict(payload)
    payload["updated_at_utc"] = utc_now()
    tmp = eval_dir / "status.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")
    tmp.replace(eval_dir / "status.json")


def token_jaccard(a_tokens: set[str], b_tokens: set[str]) -> float:
    if not a_tokens and not b_tokens:
        return 1.0
    if not a_tokens or not b_tokens:
        return 0.0
    union = len(a_tokens | b_tokens)
    return float(len(a_tokens & b_tokens) / union) if union else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("/home/adl38/occpast_runs/mixer-pst2_coverage_weighted_seed42_names_v1"),
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("/home/adl38/occpast_runs/eval_pair_jan_names_v1"),
    )
    parser.add_argument(
        "--code-dir",
        type=Path,
        default=Path("/home/adl38/alexis/occpast_coverage_names_v1"),
    )
    parser.add_argument("--batch-size", type=int, default=170)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    run_dir: Path = args.run_dir.resolve()
    eval_dir: Path = args.eval_dir.resolve()
    code_dir: Path = args.code_dir.resolve()
    arrays_dir = eval_dir / "arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)

    # Guard against writing inside RUN_DIR or CODE_DIR
    if run_dir in eval_dir.parents or eval_dir == run_dir:
        raise ValueError(f"eval_dir {eval_dir} must be separate from run_dir {run_dir}")
    if code_dir in eval_dir.parents or eval_dir == code_dir:
        raise ValueError(f"eval_dir {eval_dir} must be separate from code_dir {code_dir}")

    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))

    from histocc.dataloader import (
        BatchTokenizingCollator,
        PreparedOccupationDataset,
        TypedOccupationStore,
    )
    from histocc.formatter.general_purpose import construct_pst2_v2_formatter
    from histocc.model_assets import Seq2SeqMixerOccCANINE, load_tokenizer
    from histocc.pst2_lookup import PST2Lookup
    from histocc.scheme_names import name_key
    from histocc.utils.decoder import CompiledPrefixTable, ConstrainedSetDecoder

    write_status(eval_dir, {"stage": "verifying_artifacts", "completed_exports": []})

    print(f"[{utc_now()}] Loading config from {run_dir / 'args.yaml'}", flush=True)
    config = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf8"))
    assert config.get("scheme_names", False), "Expected scheme_names=True in args.yaml"

    source = Path(config["dataset"]).resolve()
    expected_source = Path(config["allowed_data_root"]).resolve() / "out/final_training_data.csv"
    if source != expected_source:
        raise ValueError(f"Dataset path mismatch: {source} != {expected_source}")
    expected_release_sha = (run_dir / "release.sha256").read_text(encoding="utf8").strip()
    actual_release_sha = sha256_file(source)
    if actual_release_sha != expected_release_sha:
        raise ValueError(
            f"Release SHA256 mismatch: {actual_release_sha} != {expected_release_sha}"
        )
    print(f"[{utc_now()}] Verified release.sha256 = {actual_release_sha}", flush=True)

    digest = config["expected_lookup_sha256"]
    lookup = PST2Lookup.from_json_file(
        config["pst2_lookup"],
        profile="pst2_v2",
        expected_sha256=digest,
    )
    print(
        f"[{utc_now()}] Verified PST2Lookup ({len(lookup.records)} records), sha256={digest}",
        flush=True,
    )

    fmt = construct_pst2_v2_formatter(
        slot_capacity=5,
        block_size=9,
        target_cols=config["target_cols"],
    )

    # Load and verify checkpoints in-place (read-only; no copies)
    best_path = run_dir / "best_val.bin"
    last_path = run_dir / "last.bin"
    inf_path = run_dir / "inference_weights.bin"

    print(f"[{utc_now()}] Loading best_val.bin metadata & weights (CPU read-only)...", flush=True)
    best_payload, best_load_mode = load_ckpt(best_path)
    best_step = int(best_payload.get("step", best_payload.get("global_step", -1)))
    if best_step != 180000:
        raise ValueError(f"Expected best_val.bin step == 180000, got {best_step}")
    labels = best_payload["key"]
    best_sd = strip_module_prefix(best_payload["model"])

    print(f"[{utc_now()}] Verifying best_val.bin == inference_weights.bin...", flush=True)
    inf_payload, inf_load_mode = load_ckpt(inf_path)
    inf_labels = inf_payload["key"]
    inf_sd = strip_module_prefix(inf_payload["model"])
    if labels != inf_labels:
        raise ValueError("Label key mismatch between best_val.bin and inference_weights.bin")
    best_vs_inf = compare_state_dicts(best_sd, inf_sd)
    print(f"[{utc_now()}] best_val vs inference_weights: {best_vs_inf}", flush=True)
    if not best_vs_inf["keys_match"] or best_vs_inf["max_abs_diff"] != 0.0:
        raise ValueError(f"best_val.bin differs from inference_weights.bin: {best_vs_inf}")
    del inf_payload, inf_sd
    gc.collect()

    print(f"[{utc_now()}] Loading last.bin metadata & weights (CPU read-only)...", flush=True)
    last_payload, last_load_mode = load_ckpt(last_path)
    last_step = int(last_payload.get("step", last_payload.get("global_step", -1)))
    if last_step != 200000:
        raise ValueError(f"Expected last.bin step == 200000, got {last_step}")
    last_labels = last_payload["key"]
    last_sd = strip_module_prefix(last_payload["model"])
    if labels != last_labels:
        raise ValueError("Label key mismatch between best_val.bin and last.bin")
    best_vs_last = compare_state_dicts(best_sd, last_sd)
    print(f"[{utc_now()}] best_val vs last: {best_vs_last}", flush=True)
    if not best_vs_last["keys_match"] or (best_vs_last["max_abs_diff"] or 0.0) == 0.0:
        raise ValueError(f"Unexpected best_val vs last comparison: {best_vs_last}")

    # Capture compact checkpoint metadata then release full payloads (keep only state_dicts)
    ckpt_meta = {
        "best_val.bin": {
            "path": str(best_path),
            "size_bytes": best_path.stat().st_size,
            "load_mode": best_load_mode,
            "step": best_step,
            "global_step": best_payload.get("global_step"),
            "global_micro_step": best_payload.get("global_micro_step"),
            "epoch": best_payload.get("epoch"),
            "best_val_step": best_payload.get("best_val_step"),
            "best_val_metric": best_payload.get("best_val_metric"),
            "num_labels": len(labels),
        },
        "last.bin": {
            "path": str(last_path),
            "size_bytes": last_path.stat().st_size,
            "load_mode": last_load_mode,
            "step": last_step,
            "global_step": last_payload.get("global_step"),
            "global_micro_step": last_payload.get("global_micro_step"),
            "epoch": last_payload.get("epoch"),
            "best_val_step": last_payload.get("best_val_step"),
            "best_val_metric": last_payload.get("best_val_metric"),
            "num_labels": len(last_labels),
        },
        "inference_weights.bin": {
            "path": str(inf_path),
            "size_bytes": inf_path.stat().st_size,
            "load_mode": inf_load_mode,
            "num_labels": len(inf_labels),
        },
        "best_vs_inference_weights": best_vs_inf,
        "best_vs_last": best_vs_last,
    }
    del best_payload, last_payload
    gc.collect()

    # Validate lookup record mapping against checkpoint key
    num_classes = len(labels)
    if len(lookup.records) != num_classes:
        raise ValueError(f"Lookup count {len(lookup.records)} != num_classes {num_classes}")
    code_idx_to_name_key: dict[int, str] = {}
    code_idx_to_name_tokens: dict[int, set[str]] = {}
    uuid_to_code_idx: dict[str, int] = {}
    code_idx_to_machine: list[str] = [""] * num_classes
    scheme_names: set[str] = set()
    for r in lookup.records:
        idx = labels[r.machine_code]
        if idx != r.index:
            raise ValueError(f"Index mismatch for {r.uuid}: {idx} != {r.index}")
        nk = name_key(r.name)
        scheme_names.add(nk)
        code_idx_to_name_key[idx] = nk
        code_idx_to_name_tokens[idx] = set(nk.split())
        uuid_to_code_idx[r.uuid] = idx
        code_idx_to_machine[idx] = r.machine_code

    # Double-check scheme_exclusions.json parity
    excl_json = set(json.loads((run_dir / "scheme_exclusions.json").read_text(encoding="utf8")))
    exclusions_match = excl_json == scheme_names
    print(
        f"[{utc_now()}] Scheme unique normalized names: {len(scheme_names)}, "
        f"matches scheme_exclusions.json: {exclusions_match}",
        flush=True,
    )
    if not exclusions_match:
        raise ValueError(
            f"scheme_exclusions.json mismatch: len(excl)={len(excl_json)} vs len(names)={len(scheme_names)}"
        )

    # Parse scheme_name_audit.csv
    scheme_added_any = np.zeros(num_classes, dtype=bool)
    scheme_added_lang_count = np.zeros(num_classes, dtype=np.int32)
    scheme_added_pairs: dict[tuple[str, str], set[int]] = defaultdict(set)
    scheme_added_texts_any_lang: set[str] = set()
    scheme_audit_rows = 0
    scheme_audit_decisions: dict[str, int] = defaultdict(int)
    with (run_dir / "scheme_name_audit.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scheme_audit_rows += 1
            dec = row["decision"].strip()
            scheme_audit_decisions[dec] += 1
            if dec == "added":
                cidx = uuid_to_code_idx[row["uuid"].strip()]
                lg = row["lang"].strip()
                nk = name_key(row["name"])
                scheme_added_any[cidx] = True
                scheme_added_lang_count[cidx] += 1
                scheme_added_pairs[(lg, nk)].add(cidx)
                scheme_added_texts_any_lang.add(nk)

    print(
        f"[{utc_now()}] scheme_name_audit rows={scheme_audit_rows}, "
        f"added_codes={int(scheme_added_any.sum())}, decisions={dict(scheme_audit_decisions)}",
        flush=True,
    )

    def read_split(csv_path: Path):
        return TypedOccupationStore.from_csv(
            str(csv_path),
            formatter=fmt,
            map_code_label=labels,
            target_cols=config["target_cols"],
            profile="pst2_v2",
            lookup=lookup,
            expected_lookup_sha256=digest,
        )

    # Compute original pre-augmentation training code frequencies identically to audit_pst2_checkpoint.py
    print(f"[{utc_now()}] Loading data_train.csv for pre-augmentation frequencies...", flush=True)
    tr = read_split(run_dir / "data_train.csv")
    freq = np.bincount(
        [i for ids in tr.sparse_flat_ids for i in set(ids)],
        minlength=num_classes,
    ).astype(np.int64)
    n_orig_train = len(tr)
    orig_train_lang_text = {
        (str(lg), name_key(txt)) for lg, txt in zip(tr.langs, tr.raw_texts)
    }
    print(
        f"[{utc_now()}] Orig train rows={n_orig_train}, seen codes={int((freq > 0).sum())}/{num_classes}, "
        f"unseen codes={int((freq == 0).sum())}",
        flush=True,
    )
    del tr
    gc.collect()

    # Build evaluation stores using TemporaryDirectory inside eval_dir (NEVER run_dir!)
    write_status(eval_dir, {"stage": "preparing_splits", "completed_exports": []})
    stores = {}
    cal_split_counts = {"cal_non_scheme": 0, "cal_exact_scheme": 0}
    val_total_rows = 0
    with tempfile.TemporaryDirectory(dir=eval_dir) as tmpdir_str:
        tmpdir = Path(tmpdir_str)

        # 1) val_non_scheme (directly from RUN_DIR/data_val_non_scheme.csv)
        stores["val_non_scheme"] = ("val", read_split(run_dir / "data_val_non_scheme.csv"))

        # 2) val_exact_scheme (filtered from RUN_DIR/data_val.csv)
        val_exact_csv = tmpdir / "val_exact_scheme.csv"
        with (run_dir / "data_val.csv").open(encoding="utf-8-sig", newline="") as src, \
                val_exact_csv.open("w", encoding="utf8", newline="") as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            for r in reader:
                val_total_rows += 1
                if name_key(r["occ1"]) in scheme_names:
                    writer.writerow(r)
        stores["val_exact_scheme"] = ("val_exact_scheme", read_split(val_exact_csv))

        assert len(stores["val_non_scheme"][1]) + len(stores["val_exact_scheme"][1]) == val_total_rows, (
            f"val split mismatch: {len(stores['val_non_scheme'][1])} + {len(stores['val_exact_scheme'][1])} != {val_total_rows}"
        )

        # 3) cal_non_scheme & cal_exact_scheme (from final_training_data.csv; NEVER read/export test!)
        cal_non_csv = tmpdir / "cal_non_scheme.csv"
        cal_exact_csv = tmpdir / "cal_exact_scheme.csv"
        with source.open(encoding="utf-8-sig", newline="") as src, \
                cal_non_csv.open("w", encoding="utf8", newline="") as dst_non, \
                cal_exact_csv.open("w", encoding="utf8", newline="") as dst_ex:
            reader = csv.DictReader(src)
            w_non = csv.DictWriter(dst_non, fieldnames=reader.fieldnames)
            w_ex = csv.DictWriter(dst_ex, fieldnames=reader.fieldnames)
            w_non.writeheader()
            w_ex.writeheader()
            for r in reader:
                sp = r["split"].strip().lower()
                if sp not in {"cal", "calibration"}:
                    continue
                if name_key(r["occ1"]) in scheme_names:
                    w_ex.writerow(r)
                    cal_split_counts["cal_exact_scheme"] += 1
                else:
                    w_non.writerow(r)
                    cal_split_counts["cal_non_scheme"] += 1
        stores["cal_non_scheme"] = ("cal", read_split(cal_non_csv))
        stores["cal_exact_scheme"] = ("cal_exact_scheme", read_split(cal_exact_csv))

        # 4) scheme_train_added (from RUN_DIR/data_train_names.csv)
        scheme_train_csv = tmpdir / "scheme_train_added.csv"
        with (run_dir / "data_train_names.csv").open(encoding="utf-8-sig", newline="") as src, \
                scheme_train_csv.open("w", encoding="utf8", newline="") as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            for r in reader:
                if r.get("source_dataset", "").strip() == "pst2_scheme_name":
                    writer.writerow(r)
        stores["scheme_train_added"] = ("scheme_train_added", read_split(scheme_train_csv))

    split_meta = {}
    for skey, (label_split, st) in stores.items():
        if not len(st):
            raise ValueError(f"Empty store for split {skey}")
        assert st.occupational_loss_mask.all(), f"Non-occupational row found in {skey}"
        split_meta[skey] = {
            "npz_split_label": label_split,
            "rows": int(len(st)),
            "gold_labels": int(sum(len(ids) for ids in st.sparse_flat_ids)),
            "multi_rows": int(sum(len(ids) > 1 for ids in st.sparse_flat_ids)),
        }
        print(f"[{utc_now()}] Split {skey}: {split_meta[skey]}", flush=True)

    # Precompute anonymous per-row arrays & dataloaders once
    tok = load_tokenizer(model_domain="Multilingual_CANINE")
    collator = BatchTokenizingCollator(
        tokenizer=tok,
        num_classes_flat=num_classes,
        max_input_len=128,
        padding="max_length",
        return_tensors="pt",
    )
    split_inputs = {}
    for skey, (label_split, st) in stores.items():
        n_rows = len(st)
        y = np.asarray([padded(row) for row in st.sparse_flat_ids], dtype=np.int32)
        lang_arr = np.asarray(st.langs)
        row_lex_jaccard = np.zeros(n_rows, dtype=np.float32)
        row_exact_cat = np.zeros(n_rows, dtype=np.int8)
        for i in range(n_rows):
            nk = name_key(st.raw_texts[i])
            t_set = set(nk.split())
            gold_ids = st.sparse_flat_ids[i]
            best_j = 0.0
            for cid in gold_ids:
                jv = token_jaccard(t_set, code_idx_to_name_tokens[cid])
                if jv > best_j:
                    best_j = jv
            row_lex_jaccard[i] = best_j

            lg = str(st.langs[i])
            if nk not in scheme_names:
                row_exact_cat[i] = 0
            elif (lg, nk) in scheme_added_pairs:
                row_exact_cat[i] = 1 if set(gold_ids) == scheme_added_pairs[(lg, nk)] else 2
            elif nk in scheme_added_texts_any_lang or (lg, nk) in orig_train_lang_text:
                row_exact_cat[i] = 3
            else:
                row_exact_cat[i] = 4

        dataset = PreparedOccupationDataset(
            st, fmt, training=False, tokenizer=tok, input_profile="pst2_v2"
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            collate_fn=collator,
        )
        split_inputs[skey] = {
            "split_label": label_split,
            "y": y,
            "lang": lang_arr,
            "row_lex_jaccard": row_lex_jaccard,
            "row_exact_cat": row_exact_cat,
            "loader": loader,
        }

    # Build model & decoder exactly matching audit_pst2_checkpoint.py
    model = Seq2SeqMixerOccCANINE(
        model_domain="Multilingual_CANINE",
        num_classes=fmt.num_classes,
        num_classes_flat=num_classes,
        use_encoder_padding_mask=config.get("use_encoder_padding_mask", False),
        enable_abstention_head=config.get("enable_abstention_head", False),
        enable_count_head=config.get("enable_count_head", False),
        count_num_classes=6 if config.get("enable_count_head") else None,
    )
    zero = config.get("disallow_zero_at_block_start", False)
    decoder = ConstrainedSetDecoder(
        CompiledPrefixTable.from_lookup(lookup, fmt, strict=True),
        slot_capacity=5,
        disallow_zero_at_block_start=zero,
        zero_idx=fmt.map_char_idx.get("0") if zero else None,
    )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[{utc_now()}] CUDA device: {gpu_name}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for evaluation export")

    metadata = {
        "created_at_utc": utc_now(),
        "run_dir": str(run_dir),
        "code_dir": str(code_dir),
        "eval_dir": str(eval_dir),
        "gpu_name": gpu_name,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "release_sha256": actual_release_sha,
        "expected_lookup_sha256": digest,
        "lookup_records": len(lookup.records),
        "scheme_unique_normalized_names": len(scheme_names),
        "scheme_exclusions_json_matches": exclusions_match,
        "scheme_audit_rows": scheme_audit_rows,
        "scheme_audit_decisions": dict(scheme_audit_decisions),
        "scheme_added_distinct_codes": int(scheme_added_any.sum()),
        "orig_train_rows": n_orig_train,
        "orig_train_seen_codes": int((freq > 0).sum()),
        "orig_train_unseen_codes": int((freq == 0).sum()),
        "val_total_rows": val_total_rows,
        "cal_split_counts": cal_split_counts,
        "splits": split_meta,
        "checkpoints": ckpt_meta,
        "decoder_config": {
            "slot_capacity": 5,
            "block_size": 9,
            "disallow_zero_at_block_start": bool(zero),
            "use_encoder_padding_mask": bool(config.get("use_encoder_padding_mask", False)),
            "enable_abstention_head": bool(config.get("enable_abstention_head", False)),
            "enable_count_head": bool(config.get("enable_count_head", False)),
            "max_num_codes": 5,
        },
        "row_exact_cat_legend": {
            "0": "not_scheme_name",
            "1": "exact_same_lang_added_same_code",
            "2": "exact_same_lang_added_other_or_multi",
            "3": "added_other_lang_or_in_orig_train",
            "4": "never_added_ambiguous_or_conflict",
        },
        "script_sha256": {
            "audit_pst2_checkpoint.py": sha256_file(code_dir / "audit_pst2_checkpoint.py"),
            "analyze_pst2_checkpoint.py": sha256_file(code_dir / "analyze_pst2_checkpoint.py"),
            "export_eval_pair.py": sha256_file(Path(__file__)),
        },
        "test_split_touched": False,
    }
    (eval_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")

    # Save machine-code lookup list for hierarchy prefix matching (anonymous integer index -> code string)
    (eval_dir / "code_index_to_machine.json").write_text(
        json.dumps(code_idx_to_machine), encoding="utf8"
    )

    completed_exports: list[str] = []
    ckpt_list = [
        ("best_val_180k", best_sd),
        ("last_200k", last_sd),
    ]
    split_order = [
        "val_non_scheme",
        "cal_non_scheme",
        "val_exact_scheme",
        "cal_exact_scheme",
        "scheme_train_added",
    ]

    with torch.inference_mode():
        for ckpt_name, sd in ckpt_list:
            t_ckpt = time.time()
            print(f"[{utc_now()}] Loading {ckpt_name} state_dict into model (strict=True)...", flush=True)
            model.load_state_dict(sd, strict=True)
            model.cuda().eval()

            for skey in split_order:
                t_sp = time.time()
                info = split_inputs[skey]
                y = info["y"]
                n_rows = len(y)
                predicted: list[list[int]] = []
                idx_list: list[np.ndarray] = []
                score_list: list[np.ndarray] = []
                gold_flat_prob = np.full((n_rows, 5), -1.0, dtype=np.float32)
                groups: dict[bytes, int] = {}
                group_ids: list[int] = []
                offset = 0

                for batch in info["loader"]:
                    bsz = len(batch["input_ids"])
                    x = batch["input_ids"].cuda(non_blocking=True)
                    m = batch["attention_mask"].cuda(non_blocking=True)
                    res = decoder.decode_torch(model, x, m, "cuda", max_num_codes=5)
                    predicted.extend(padded([labels[c] for c in row]) for row in res.codes)
                    probs = res.flat_logits.float().sigmoid()
                    top = probs.topk(6, dim=1)
                    idx_list.append(top.indices.cpu().numpy().astype(np.int32))
                    score_list.append(top.values.cpu().numpy().astype(np.float32))

                    probs_np = probs.cpu().numpy()
                    yb = y[offset:offset + bsz]
                    valid_y = yb >= 0
                    safe_y = np.where(valid_y, yb, 0)
                    gp = np.take_along_axis(probs_np, safe_y, axis=1)
                    gold_flat_prob[offset:offset + bsz] = np.where(valid_y, gp, -1.0).astype(np.float32)
                    offset += bsz

                    for row in batch["input_ids"].numpy():
                        group_ids.append(groups.setdefault(row.tobytes(), len(groups)))

                assert offset == n_rows
                pred = np.asarray(predicted, dtype=np.int32)
                p = np.concatenate(score_list, axis=0)
                rank = np.concatenate(idx_list, axis=0)
                assert y.shape == pred.shape == (n_rows, 5)
                assert np.isfinite(p).all()
                assert (p[:, :-1] >= p[:, 1:]).all()

                exact = (np.sort(pred, axis=1) == np.sort(y, axis=1)).all(1).mean()
                empty = (p[:, 0] < 0.5).mean()
                top1 = (rank[:, :1] == y).any(1).mean()
                max_sixth = float(p[:, 5].max())
                out_path = arrays_dir / f"{ckpt_name}_{skey}.npz"
                np.savez_compressed(
                    out_path,
                    run=f"{run_dir.name}:{ckpt_name}",
                    split=info["split_label"],
                    y=y,
                    pred=pred,
                    p=p,
                    rank=rank,
                    gold_flat_prob=gold_flat_prob,
                    groups=np.asarray(group_ids, dtype=np.int32),
                    lang=info["lang"],
                    freq=freq,
                    scheme_added_any=scheme_added_any,
                    scheme_added_lang_count=scheme_added_lang_count,
                    row_lex_jaccard=info["row_lex_jaccard"],
                    row_exact_cat=info["row_exact_cat"],
                )
                completed_exports.append(f"{ckpt_name}/{skey}")
                print(
                    f"[{utc_now()}] EXPORT {ckpt_name}/{skey} ({time.time() - t_sp:.1f}s): "
                    f"N={n_rows} exact={exact:.4f} flat_empty={empty:.4f} top1={top1:.4f} "
                    f"max6={max_sixth:.4f} size={out_path.stat().st_size / 1024:.1f}KB",
                    flush=True,
                )
                write_status(
                    eval_dir,
                    {
                        "stage": "exporting_arrays",
                        "current_checkpoint": ckpt_name,
                        "completed_exports": completed_exports,
                        "total_exports": len(ckpt_list) * len(split_order),
                    },
                )

            print(
                f"[{utc_now()}] Finished checkpoint {ckpt_name} in {time.time() - t_ckpt:.1f}s",
                flush=True,
            )

    write_status(
        eval_dir,
        {
            "stage": "export_complete",
            "completed_exports": completed_exports,
            "total_exports": len(ckpt_list) * len(split_order),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
    )
    print(f"[{utc_now()}] export_eval_pair.py COMPLETE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
