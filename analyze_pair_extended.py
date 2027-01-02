"""Compute canonical + extended six evaluations for 180k best_val.bin and 200k last.bin.

Runs unmodified analyze_pst2_checkpoint.py on each (checkpoint, non-scheme split) archive,
then generates extended tables for:
  (1) per language
  (2) training code frequency including rare
  (3) 1, 2, 3, 4, 5 occupations
  (4) flat confidence calibration, ECE, thresholds + cross-split transfer
  (5) count vs wrong code errors (6-way mutually exclusive decomposition + hierarchy match)
  (6) scheme-name augmentation coverage (strictly separating genuine non-scheme validation
      from dictionary memorization diagnostics; zero causal claims)
Plus parity verification against RUN_DIR/evaluation and RUN_DIR/calibration.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


CHECKPOINTS = ["best_val_180k", "last_200k"]
CORE_SPLITS = ["val_non_scheme", "cal_non_scheme"]

EXACT_CAT_LABELS = {
    0: "not_scheme_name",
    1: "exact_same_lang_added_same_code",
    2: "exact_same_lang_added_other_or_multi",
    3: "added_other_lang_or_in_orig_train",
    4: "never_added_ambiguous_or_conflict",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_csv(path: Path, rows: list[list], cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=cols)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.7f")
    return df


def logit(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(np.float64), 1e-7, 1.0 - 1e-7)
    return np.log(x / (1.0 - x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def fit_platt(conf: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    n = len(conf)
    x = np.column_stack([np.ones(n, dtype=np.float64), logit(conf)])
    y = truth.astype(np.float64)
    from histocc.confidence import fit_confidence
    b = fit_confidence(x, y)
    return float(b[0]), float(b[1])


def apply_platt(conf: np.ndarray, intercept: float, slope: float) -> np.ndarray:
    return sigmoid(intercept + slope * logit(conf))


def compute_ece_brier(conf: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    if len(conf) == 0:
        return float("nan"), float("nan")
    conf = np.asarray(conf, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    ece = 0.0
    for i in range(10):
        lo = i / 10.0
        hi = (i + 1) / 10.0
        m = (conf >= lo) & (conf < hi if i < 9 else conf <= 1.0)
        if m.any():
            ece += abs(truth[m].mean() - conf[m].mean()) * m.mean()
    brier = float(((conf - truth) ** 2).mean())
    return float(ece), brier


def safe_mean(x: np.ndarray, m: np.ndarray) -> float:
    return float(x[m].mean()) if m.any() else float("nan")


def load_archive(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def compute_row_stats(z: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    y = z["y"]
    pred = z["pred"]
    p = z["p"]
    rank = z["rank"]
    gold_flat_prob = z["gold_flat_prob"]
    n_rows = len(y)
    n = (y >= 0).sum(1)
    k_dec = (pred >= 0).sum(1)
    seq_hits = (y[:, :, None] == pred[:, None, :]).any(2) & (y >= 0)
    tp_dec = seq_hits.sum(1)
    seq_exact = (tp_dec == n) & (k_dec == n)

    hits_rank = (rank[:, :5, None] == y[:, None, :]).any(2)
    cum = np.column_stack([np.zeros(n_rows, dtype=np.int32), hits_rank.cumsum(1)])
    ar = np.arange(n_rows)
    k_flat = (p[:, :5] >= 0.50).sum(1)
    tp_flat = cum[ar, k_flat]
    flat_exact = (k_flat == n) & (tp_flat == n)

    return {
        "N": n_rows,
        "n": n,
        "K": k_dec,
        "tp_dec": tp_dec,
        "seq_hits": seq_hits,
        "seq_exact": seq_exact,
        "hits_rank": hits_rank,
        "cum": cum,
        "k_flat": k_flat,
        "tp_flat": tp_flat,
        "flat_exact": flat_exact,
        "h1": hits_rank[:, 0].astype(np.float64),
        "h2": hits_rank[:, 1].astype(np.float64),
        "fmatch": (y[:, :, None] == rank[:, None, :5]) & (y[:, :, None] >= 0),
        "gold_flat_prob": gold_flat_prob,
    }


def flat_stats_for_k(st: dict, k: np.ndarray) -> dict[str, float]:
    n = st["n"]
    n_rows = st["N"]
    ar = np.arange(n_rows)
    tp = st["cum"][ar, k]
    exact = (k == n) & (tp == n)
    prec = float(tp.sum() / max(1, k.sum()))
    rec = float(tp.sum() / n.sum())
    f1 = float(2.0 * tp.sum() / (n.sum() + k.sum()))
    return {
        "Exact": float(exact.mean()),
        "Single": safe_mean(exact, n == 1),
        "Multiple": safe_mean(exact, n > 1),
        "Empty": float((k == 0).mean()),
        "Mean count": float(k.mean()),
        "Precision": prec,
        "Recall": rec,
        "Micro F1": f1,
    }


def choose_k(p: np.ndarray, t: float, force: bool = False) -> np.ndarray:
    return np.maximum(int(force), (p[:, :5] >= t).sum(1))


def decomp_row(label: str, m: np.ndarray, n: np.ndarray, k: np.ndarray, tp: np.ndarray) -> list:
    cnt = int(m.sum())
    if cnt == 0:
        return [label, 0] + [float("nan")] * 19
    nm, km, tpm = n[m], k[m], tp[m]
    exact = (km == nm) & (tpm == nm)
    rc_wc = (km == nm) & (tpm < nm)
    rc_partial = rc_wc & (tpm > 0)
    rc_zero = rc_wc & (tpm == 0)
    uc_pure = (km < nm) & (tpm == km)
    uc_wc = (km < nm) & (tpm < km)
    oc_pure = (km > nm) & (tpm == nm)
    oc_wc = (km > nm) & (tpm < nm)
    assert int(exact.sum() + rc_wc.sum() + uc_pure.sum() + uc_wc.sum() + oc_pure.sum() + oc_wc.sum()) == cnt

    total_err = cnt - int(exact.sum())
    total_cnt_err = int((km != nm).sum())
    pure_cnt_err = int(uc_pure.sum() + oc_pure.sum())
    wc_only_err = int(rc_wc.sum())
    compound_err = int(uc_wc.sum() + oc_wc.sum())
    assert pure_cnt_err + wc_only_err + compound_err == total_err
    assert pure_cnt_err + compound_err == total_cnt_err

    def err_share(v: int) -> float:
        return float(v / total_err) if total_err > 0 else float("nan")

    return [
        label,
        cnt,
        int(exact.sum()),
        int(rc_wc.sum()),
        int(rc_partial.sum()),
        int(rc_zero.sum()),
        int(uc_pure.sum()),
        int(uc_wc.sum()),
        int(oc_pure.sum()),
        int(oc_wc.sum()),
        total_err,
        total_cnt_err,
        pure_cnt_err,
        wc_only_err,
        compound_err,
        float(exact.mean()),
        err_share(wc_only_err),
        err_share(pure_cnt_err),
        err_share(compound_err),
        err_share(total_cnt_err),
        err_share(int(uc_pure.sum() + uc_wc.sum())),
    ]


DECOMP_COLS = [
    "Group",
    "Rows",
    "exact_match",
    "right_count_wrong_code",
    "right_count_partial_overlap",
    "right_count_zero_overlap",
    "undercount_pure_subset",
    "undercount_and_wrong_code",
    "overcount_pure_superset",
    "overcount_and_wrong_code",
    "total_errors",
    "total_count_errors",
    "pure_count_errors",
    "wrong_code_only_errors",
    "compound_count_and_code_errors",
    "exact_rate",
    "pct_of_errors_wrong_code_only",
    "pct_of_errors_pure_count",
    "pct_of_errors_compound",
    "pct_of_errors_any_count",
    "pct_of_errors_undercount",
]


def parse_code_components(code_str: str) -> tuple[str, ...]:
    s = str(code_str).strip()
    for sep in (",", ".", "-", "/"):
        if sep in s:
            return tuple(part.strip() for part in s.split(sep))
    return tuple(s)


def prefix_match_depth(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    depth = 0
    for ca, cb in zip(a, b):
        if ca == cb:
            depth += 1
        else:
            break
    return depth


def write_extended_tables(
    ckpt_name: str,
    split_key: str,
    z: dict[str, np.ndarray],
    out_dir: Path,
    code_components: list[tuple[str, ...]],
) -> dict:
    st = compute_row_stats(z)
    y = z["y"]
    pred = z["pred"]
    p = z["p"]
    rank = z["rank"]
    lang = z["lang"]
    freq = z["freq"]
    scheme_added_any = z["scheme_added_any"].astype(bool)
    row_lex_jaccard = z["row_lex_jaccard"]
    n_rows = st["N"]
    n = st["n"]
    k_dec = st["K"]
    tp_dec = st["tp_dec"]
    seq_hits = st["seq_hits"]
    seq_exact = st["seq_exact"]
    k_flat = st["k_flat"]
    tp_flat = st["tp_flat"]
    flat_exact = st["flat_exact"]
    fmatch = st["fmatch"]
    g = np.arange(5)
    flat_hit_pos = (fmatch & (g < k_flat[:, None])[:, None, :]).any(2)
    top1_hit_pos = fmatch[:, :, 0]
    top5_hit_pos = fmatch.any(2)
    valid_y = y >= 0
    per_freq = np.where(valid_y, freq[np.maximum(y, 0)], -1)
    per_added = np.where(valid_y, scheme_added_any[np.maximum(y, 0)], False)
    lang_order = list(pd.Series(lang).value_counts().index)
    gfp = st["gold_flat_prob"]

    # --- Eval (1): Language summary & extended ---
    lang_ext_rows = []
    lang_ge50_exact = []
    lang_ge50_rec = []
    lang_ge50_flat = []
    lang_all_exact = []
    lang_all_rec = []
    lang_all_flat = []
    for lg in lang_order:
        m = lang == lg
        cnt = int(m.sum())
        d_ex = float(seq_exact[m].mean())
        d_prec = float(tp_dec[m].sum() / max(1, k_dec[m].sum()))
        d_rec = float(tp_dec[m].sum() / n[m].sum())
        d_f1 = float(2.0 * tp_dec[m].sum() / (n[m].sum() + k_dec[m].sum()))
        f_ex = float(flat_exact[m].mean())
        f_prec = float(tp_flat[m].sum() / max(1, k_flat[m].sum()))
        f_rec = float(tp_flat[m].sum() / n[m].sum())
        f_f1 = float(2.0 * tp_flat[m].sum() / (n[m].sum() + k_flat[m].sum()))
        lang_ext_rows.append([
            lg, cnt, float((n[m] > 1).mean()), d_ex, d_prec, d_rec, d_f1,
            safe_mean(seq_exact, m & (n == 1)), safe_mean(seq_exact, m & (n > 1)),
            float((k_dec[m] == n[m]).mean()), f_ex, f_prec, f_rec, f_f1,
            float((k_flat[m] == 0).mean()), float(st["h1"][m].mean()),
            safe_mean(k_dec > 1, m & (n > 1)), safe_mean(k_dec > 1, m & (n == 1)),
        ])
        lang_all_exact.append(d_ex)
        lang_all_rec.append(d_rec)
        lang_all_flat.append(f_ex)
        if cnt >= 50:
            lang_ge50_exact.append(d_ex)
            lang_ge50_rec.append(d_rec)
            lang_ge50_flat.append(f_ex)

    save_csv(
        out_dir / "language_extended.csv",
        lang_ext_rows,
        [
            "Language", "Rows", "Multi share", "Decoder exact", "Decoder precision",
            "Decoder recall", "Decoder micro F1", "Single exact", "Multiple exact",
            "Count correct", "Flat exact", "Flat precision", "Flat recall", "Flat micro F1",
            "Flat empty", "Top1 hit", "Multi detected", "False split",
        ],
    )
    lang_sum_rows = [
        ["All languages (macro)", len(lang_order), n_rows, float(np.mean(lang_all_exact)), float(np.mean(lang_all_rec)), float(np.mean(lang_all_flat))],
        ["Languages >= 50 rows (macro)", len(lang_ge50_exact), int(sum(int((lang == lg).sum()) for lg in lang_order if (lang == lg).sum() >= 50)),
         float(np.mean(lang_ge50_exact)) if lang_ge50_exact else float("nan"),
         float(np.mean(lang_ge50_rec)) if lang_ge50_rec else float("nan"),
         float(np.mean(lang_ge50_flat)) if lang_ge50_flat else float("nan")],
        ["All rows (micro)", len(lang_order), n_rows, float(seq_exact.mean()), float(tp_dec.sum() / n.sum()), float(flat_exact.mean())],
    ]
    save_csv(
        out_dir / "language_summary.csv",
        lang_sum_rows,
        ["Summary", "Languages", "Rows", "Decoder exact", "Code recall", "Flat exact"],
    )

    # --- Eval (2): Fine-grained rare code breakdown ---
    rare_defs = [
        ("Unseen_0_scheme_added", valid_y & (per_freq == 0) & per_added),
        ("Unseen_0_no_scheme", valid_y & (per_freq == 0) & (~per_added)),
        ("1", valid_y & (per_freq == 1)),
        ("2–4", valid_y & (per_freq >= 2) & (per_freq <= 4)),
        ("5–9", valid_y & (per_freq >= 5) & (per_freq <= 9)),
        ("10–49", valid_y & (per_freq >= 10) & (per_freq <= 49)),
        ("50–99", valid_y & (per_freq >= 50) & (per_freq <= 99)),
        ("100–499", valid_y & (per_freq >= 100) & (per_freq <= 499)),
        ("500–999", valid_y & (per_freq >= 500) & (per_freq <= 999)),
        ("1,000+", valid_y & (per_freq >= 1000)),
        ("ROLLUP_All_Unseen (0)", valid_y & (per_freq == 0)),
        ("ROLLUP_All_Rare (1–9)", valid_y & (per_freq >= 1) & (per_freq <= 9)),
        ("ROLLUP_All_Rare (1–49)", valid_y & (per_freq >= 1) & (per_freq <= 49)),
        ("ROLLUP_All_Rare (<100)", valid_y & (per_freq < 100)),
        ("ROLLUP_All_Seen (>=1)", valid_y & (per_freq >= 1)),
        ("ROLLUP_All", valid_y),
    ]
    rare_rows = []
    for label, m in rare_defs:
        gold_n = int(m.sum())
        if gold_n == 0:
            rare_rows.append([label, 0, 0] + [float("nan")] * 6 + [0])
            continue
        ys = y[m]
        counts = np.bincount(ys, minlength=len(freq))
        corr = np.bincount(ys, weights=seq_hits[m], minlength=len(freq))
        present = counts > 0
        rare_rows.append([
            label,
            int(present.sum()),
            gold_n,
            float(seq_hits[m].mean()),
            float((corr[present] / counts[present]).mean()),
            float(flat_hit_pos[m].mean()),
            float(top1_hit_pos[m].mean()),
            float(top5_hit_pos[m].mean()),
            float(gfp[m].mean()),
            int((corr[present] > 0).sum()),
        ])
    save_csv(
        out_dir / "rare_code_breakdown.csv",
        rare_rows,
        [
            "Band", "Distinct codes", "Gold labels", "Decoder micro recall",
            "Decoder macro recall", "Flat@0.50 recall", "Flat Top1 hit",
            "Flat Top5 recall", "Mean gold flat prob", "Distinct codes hit (>=1)",
        ],
    )

    # --- Eval (3): 1, 2, 3, 4, 5 occupations extended + flat count confusion ---
    occ_rows = []
    for label, m in [("All", n > 0)] + [(str(i), n == i) for i in range(1, 6)]:
        cnt = int(m.sum())
        if cnt == 0:
            occ_rows.append([label, 0] + [float("nan")] * 13)
            continue
        nm, km, tpm = n[m], k_dec[m], tp_dec[m]
        kfm, tpfm = k_flat[m], tp_flat[m]
        occ_rows.append([
            label,
            cnt,
            float(seq_exact[m].mean()),
            float((km == nm).mean()),
            float((km < nm).mean()),
            float((km > nm).mean()),
            float(km.mean()),
            float(tpm.sum() / max(1, km.sum())),
            float(tpm.sum() / nm.sum()),
            float(2.0 * tpm.sum() / (nm.sum() + km.sum())),
            float(flat_exact[m].mean()),
            float((kfm == 0).mean()),
            float(kfm.mean()),
            float(2.0 * tpfm.sum() / (nm.sum() + kfm.sum())),
            float(st["h1"][m].mean()),
        ])
    save_csv(
        out_dir / "occupation_count_extended.csv",
        occ_rows,
        [
            "Group", "Rows", "Decoder exact", "Count correct", "Under-count (K<n)",
            "Over-count (K>n)", "Mean pred count", "Code precision", "Code recall",
            "Code micro F1", "Flat@0.50 exact", "Flat@0.50 empty",
            "Flat@0.50 mean count", "Flat@0.50 micro F1", "Top1 hit",
        ],
    )
    save_csv(
        out_dir / "flat_count_confusion.csv",
        [[i] + [int(((n == i) & (k_flat == j)).sum()) for j in range(6)] for i in range(1, 6)],
        ["True count"] + [f"Flat pred {j}" for j in range(6)],
    )

    # --- Eval (4): Multi-label flat calibration diagnostics ---
    raw_ece1, raw_brier1 = compute_ece_brier(p[:, 0], st["h1"])
    raw_ece2, raw_brier2 = compute_ece_brier(p[:, 1], st["h2"])
    # Pooled top-5 slot predictions (all slots >= 0.50)
    top5_p = p[:, :5]
    top5_h = st["hits_rank"].astype(np.float64)
    pos_mask = top5_p >= 0.50
    pos_ece, pos_brier = compute_ece_brier(top5_p[pos_mask], top5_h[pos_mask])
    all5_ece, all5_brier = compute_ece_brier(top5_p.ravel(), top5_h.ravel())
    # Exact-set reliability using min score of predicted flat@0.50 set (where k_flat >= 1)
    has_flat = k_flat >= 1
    min_pos_conf = np.take_along_axis(top5_p, np.maximum(k_flat - 1, 0)[:, None], axis=1)[:, 0]
    min_ece, min_brier = compute_ece_brier(min_pos_conf[has_flat], flat_exact[has_flat].astype(np.float64))
    save_csv(
        out_dir / "calibration_multilabel_diag.csv",
        [
            ["Rank 1 (raw)", n_rows, float(p[:, 0].mean()), float(st["h1"].mean()), float(st["h1"].mean() - p[:, 0].mean()), raw_ece1, raw_brier1],
            ["Rank 2 (raw)", n_rows, float(p[:, 1].mean()), float(st["h2"].mean()), float(st["h2"].mean() - p[:, 1].mean()), raw_ece2, raw_brier2],
            ["All predicted positive (top-5, p>=0.50)", int(pos_mask.sum()), float(top5_p[pos_mask].mean()) if pos_mask.any() else float("nan"),
             float(top5_h[pos_mask].mean()) if pos_mask.any() else float("nan"),
             float(top5_h[pos_mask].mean() - top5_p[pos_mask].mean()) if pos_mask.any() else float("nan"), pos_ece, pos_brier],
            ["All top-5 candidate slots pooled", int(top5_p.size), float(top5_p.mean()), float(top5_h.mean()), float(top5_h.mean() - top5_p.mean()), all5_ece, all5_brier],
            ["Min score of flat@0.50 set vs exact set (non-empty)", int(has_flat.sum()),
             float(min_pos_conf[has_flat].mean()) if has_flat.any() else float("nan"),
             float(flat_exact[has_flat].mean()) if has_flat.any() else float("nan"),
             float(flat_exact[has_flat].mean() - min_pos_conf[has_flat].mean()) if has_flat.any() else float("nan"), min_ece, min_brier],
        ],
        ["Diagnostic", "Count", "Mean score", "Observed rate", "Gap (obs-score)", "ECE (10-bin)", "Brier"],
    )

    # --- Eval (5): 6-way mutually exclusive count vs wrong code error decomposition ---
    dec_cnt_rows = [decomp_row("All", n > 0, n, k_dec, tp_dec),
                    decomp_row("Singles (1)", n == 1, n, k_dec, tp_dec),
                    decomp_row("Multiples (2-5)", n > 1, n, k_dec, tp_dec)] + [
                        decomp_row(str(i), n == i, n, k_dec, tp_dec) for i in range(1, 6)
                    ]
    save_csv(out_dir / "error_decomposition_by_count.csv", dec_cnt_rows, DECOMP_COLS)

    flat_cnt_rows = [decomp_row("All", n > 0, n, k_flat, tp_flat),
                     decomp_row("Singles (1)", n == 1, n, k_flat, tp_flat),
                     decomp_row("Multiples (2-5)", n > 1, n, k_flat, tp_flat)] + [
                         decomp_row(str(i), n == i, n, k_flat, tp_flat) for i in range(1, 6)
                     ]
    save_csv(out_dir / "flat_error_decomposition_by_count.csv", flat_cnt_rows, DECOMP_COLS)

    save_csv(
        out_dir / "error_decomposition_by_language.csv",
        [decomp_row("All", n > 0, n, k_dec, tp_dec)] + [
            decomp_row(lg, lang == lg, n, k_dec, tp_dec) for lg in lang_order
        ],
        DECOMP_COLS,
    )

    edges = [0, 1, 10, 50, 100, 500, 1000, np.inf]
    bands = ["Unseen (0)", "1–9", "10–49", "50–99", "100–499", "500–999", "1,000+"]
    rarest_freq = np.where(valid_y, freq[np.maximum(y, 0)], np.inf).min(1)
    rarest_band = np.array(bands)[np.digitize(rarest_freq, edges) - 1]
    save_csv(
        out_dir / "error_decomposition_by_frequency.csv",
        [decomp_row("All", n > 0, n, k_dec, tp_dec)] + [
            decomp_row(b, rarest_band == b, n, k_dec, tp_dec) for b in bands
        ],
        DECOMP_COLS,
    )

    # Hierarchy prefix agreement for singleton right_count_wrong_code errors
    sg_err = (n == 1) & (k_dec == 1) & (tp_dec == 0)
    depths = np.array([
        prefix_match_depth(code_components[int(y[i, 0])], code_components[int(pred[i, 0])])
        for i in np.where(sg_err)[0]
    ], dtype=np.int32)
    hier_rows = []
    n_sg_err = int(sg_err.sum())
    sample_width = len(code_components[0]) if code_components else 0
    for d in range(0, sample_width):
        cnt = int((depths == d).sum())
        hier_rows.append([
            f"{d}_matching_prefix_components",
            cnt,
            float(cnt / n_sg_err) if n_sg_err else float("nan"),
            float((depths >= d).sum() / n_sg_err) if n_sg_err else float("nan"),
        ])
    save_csv(
        out_dir / "wrong_code_hierarchy_match.csv",
        hier_rows,
        ["Prefix depth", "Singleton wrong-code errors", "Share exact depth", "Cumulative share >= depth"],
    )

    # --- Eval (6): Scheme-name augmentation coverage (NON-SCHEME GENUINE VALIDATION) ---
    freq_band_specs = [
        ("Unseen (0)", valid_y & (per_freq == 0)),
        ("1–9", valid_y & (per_freq >= 1) & (per_freq <= 9)),
        ("10–49", valid_y & (per_freq >= 10) & (per_freq <= 49)),
        ("50–99", valid_y & (per_freq >= 50) & (per_freq <= 99)),
        ("100–499", valid_y & (per_freq >= 100) & (per_freq <= 499)),
        ("500–999", valid_y & (per_freq >= 500) & (per_freq <= 999)),
        ("1,000+", valid_y & (per_freq >= 1000)),
        ("All", valid_y),
    ]
    sg_rows = []
    for blabel, bm in freq_band_specs:
        for slabel, sm in [("scheme_added", per_added), ("not_scheme_added", ~per_added), ("all", np.ones_like(per_added))]:
            if blabel == "All" and slabel == "all":
                pass
            m = bm & sm
            gold_n = int(m.sum())
            if gold_n == 0:
                sg_rows.append([blabel, slabel, 0, 0] + [float("nan")] * 6 + [0, "genuine_non_scheme_validation"])
                continue
            ys = y[m]
            counts = np.bincount(ys, minlength=len(freq))
            corr = np.bincount(ys, weights=seq_hits[m], minlength=len(freq))
            present = counts > 0
            sg_rows.append([
                blabel, slabel, int(present.sum()), gold_n,
                float(seq_hits[m].mean()),
                float((corr[present] / counts[present]).mean()),
                float(flat_hit_pos[m].mean()),
                float(top1_hit_pos[m].mean()),
                float(top5_hit_pos[m].mean()),
                float(gfp[m].mean()),
                int((corr[present] > 0).sum()),
                "genuine_non_scheme_validation",
            ])
    save_csv(
        out_dir / "scheme_generalization_non_scheme.csv",
        sg_rows,
        [
            "Orig train freq band", "Scheme status", "Distinct codes", "Gold labels",
            "Decoder micro recall", "Decoder macro recall", "Flat@0.50 recall",
            "Flat Top1 hit", "Flat Top5 recall", "Mean gold flat prob",
            "Distinct codes hit (>=1)", "Evaluation type",
        ],
    )

    # Unseen (0) + scheme_added by language (non-scheme genuine rows)
    unseen_added_pos = valid_y & (per_freq == 0) & per_added
    row_lang_2d = np.broadcast_to(lang[:, None], y.shape)
    ul_rows = []
    for label, lm in [("All", np.ones_like(unseen_added_pos)), ("en", row_lang_2d == "en"), ("non_en_combined", row_lang_2d != "en")] + [
        (lg, row_lang_2d == lg) for lg in lang_order if lg != "en"
    ]:
        m = unseen_added_pos & lm
        gold_n = int(m.sum())
        if gold_n == 0:
            ul_rows.append([label, 0, 0] + [float("nan")] * 5 + [0])
            continue
        ys = y[m]
        counts = np.bincount(ys, minlength=len(freq))
        corr = np.bincount(ys, weights=seq_hits[m], minlength=len(freq))
        present = counts > 0
        ul_rows.append([
            label, int(present.sum()), gold_n,
            float(seq_hits[m].mean()),
            float((corr[present] / counts[present]).mean()),
            float(flat_hit_pos[m].mean()),
            float(top5_hit_pos[m].mean()),
            float(gfp[m].mean()),
            int((corr[present] > 0).sum()),
        ])
    save_csv(
        out_dir / "scheme_unseen_by_lang.csv",
        ul_rows,
        [
            "Language", "Distinct codes", "Gold labels", "Decoder micro recall",
            "Decoder macro recall", "Flat@0.50 recall", "Flat Top5 recall",
            "Mean gold flat prob", "Distinct codes hit (>=1)",
        ],
    )

    # Unseen (0) + scheme_added by lexical overlap (non-scheme genuine rows)
    lex_2d = np.broadcast_to(row_lex_jaccard[:, None], y.shape)
    lex_bins = [
        ("0.0 (no token overlap)", lex_2d == 0.0),
        ("(0.0, 0.25]", (lex_2d > 0.0) & (lex_2d <= 0.25)),
        ("(0.25, 0.50]", (lex_2d > 0.25) & (lex_2d <= 0.50)),
        ("(0.50, 1.0]", lex_2d > 0.50),
    ]
    lex_rows = []
    for label, lm in lex_bins:
        m = unseen_added_pos & lm
        gold_n = int(m.sum())
        if gold_n == 0:
            lex_rows.append([label, 0, 0] + [float("nan")] * 5)
            continue
        ys = y[m]
        counts = np.bincount(ys, minlength=len(freq))
        present = counts > 0
        lex_rows.append([
            label, int(present.sum()), gold_n,
            float(seq_hits[m].mean()),
            float(flat_hit_pos[m].mean()),
            float(top1_hit_pos[m].mean()),
            float(top5_hit_pos[m].mean()),
            float(gfp[m].mean()),
        ])
    save_csv(
        out_dir / "scheme_unseen_by_lexical_overlap.csv",
        lex_rows,
        [
            "Token Jaccard vs scheme name", "Distinct codes", "Gold labels",
            "Decoder micro recall", "Flat@0.50 recall", "Flat Top1 hit",
            "Flat Top5 recall", "Mean gold flat prob",
        ],
    )

    # Vocabulary coverage & precision audit on non-scheme rows (predicted codes across full 4,736 scheme)
    pred_valid = pred >= 0
    pred_hit = (pred[:, :, None] == y[:, None, :]).any(2) & pred_valid
    pred_freq = np.where(pred_valid, freq[np.maximum(pred, 0)], -1)
    pred_added = np.where(pred_valid, scheme_added_any[np.maximum(pred, 0)], False)
    num_scheme = len(freq)
    audit_defs = [
        ("Unseen_0_scheme_added", (freq == 0) & scheme_added_any, pred_valid & (pred_freq == 0) & pred_added),
        ("Unseen_0_no_scheme", (freq == 0) & (~scheme_added_any), pred_valid & (pred_freq == 0) & (~pred_added)),
        ("1–9", (freq >= 1) & (freq <= 9), pred_valid & (pred_freq >= 1) & (pred_freq <= 9)),
        ("10–49", (freq >= 10) & (freq <= 49), pred_valid & (pred_freq >= 10) & (pred_freq <= 49)),
        ("50–99", (freq >= 50) & (freq <= 99), pred_valid & (pred_freq >= 50) & (pred_freq <= 99)),
        ("100–499", (freq >= 100) & (freq <= 499), pred_valid & (pred_freq >= 100) & (pred_freq <= 499)),
        ("500–999", (freq >= 500) & (freq <= 999), pred_valid & (pred_freq >= 500) & (pred_freq <= 999)),
        ("1,000+", freq >= 1000, pred_valid & (pred_freq >= 1000)),
        ("All", np.ones(num_scheme, dtype=bool), pred_valid),
    ]
    prec_rows = []
    for label, cmask, pm in audit_defs:
        tot_codes = int(cmask.sum())
        tot_pred = int(pm.sum())
        tp_cnt = int(pred_hit[pm].sum())
        fp_cnt = tot_pred - tp_cnt
        dist_pred = int(len(np.unique(pred[pm]))) if tot_pred > 0 else 0
        dist_tp = int(len(np.unique(pred[pm & pred_hit]))) if tp_cnt > 0 else 0
        prec_rows.append([
            label, tot_codes, dist_pred, dist_tp, tot_pred, tp_cnt, fp_cnt,
            float(tp_cnt / tot_pred) if tot_pred > 0 else float("nan"),
        ])
    save_csv(
        out_dir / "scheme_only_precision_audit.csv",
        prec_rows,
        [
            "Band", "Total scheme codes", "Distinct codes predicted",
            "Distinct codes TP (>=1)", "Total predicted occurrences",
            "True positives", "False positives", "Precision",
        ],
    )

    # Return headline summary dict for unified overview
    all_dec = dec_cnt_rows[0]
    unseen_added_row = [r for r in sg_rows if r[0] == "Unseen (0)" and r[1] == "scheme_added"][0]
    unseen_noadd_row = [r for r in sg_rows if r[0] == "Unseen (0)" and r[1] == "not_scheme_added"][0]
    rare_1_9_row = [r for r in rare_rows if r[0] == "ROLLUP_All_Rare (1–9)"][0]
    rare_1_49_row = [r for r in rare_rows if r[0] == "ROLLUP_All_Rare (1–49)"][0]
    scheme_unseen_prec = prec_rows[0]

    return {
        "rows": n_rows,
        "gold_labels": int(n.sum()),
        "multi_rows": int((n > 1).sum()),
        "decoder_exact": float(seq_exact.mean()),
        "single_exact": safe_mean(seq_exact, n == 1),
        "multiple_exact": safe_mean(seq_exact, n > 1),
        "count_correct": float((k_dec == n).mean()),
        "code_micro_precision": float(tp_dec.sum() / max(1, k_dec.sum())),
        "code_micro_recall": float(tp_dec.sum() / n.sum()),
        "code_micro_f1": float(2.0 * tp_dec.sum() / (n.sum() + k_dec.sum())),
        "multi_detection_recall": safe_mean(k_dec > 1, n > 1),
        "false_split_on_singles": safe_mean(k_dec > 1, n == 1),
        "lang_macro_exact_ge50": lang_sum_rows[1][3],
        "lang_macro_exact_all": lang_sum_rows[0][3],
        "flat_050_exact": float(flat_exact.mean()),
        "flat_050_empty": float((k_flat == 0).mean()),
        "flat_050_micro_f1": float(2.0 * tp_flat.sum() / (n.sum() + k_flat.sum())),
        "flat_top1_hit": float(st["h1"].mean()),
        "flat_top5_recall": float(top5_hit_pos[valid_y].mean()),
        "raw_top1_ece": raw_ece1,
        "raw_top1_brier": raw_brier1,
        "total_errors": all_dec[10],
        "wrong_code_only_errors": all_dec[13],
        "pure_count_errors": all_dec[12],
        "compound_count_and_code_errors": all_dec[14],
        "total_count_errors": all_dec[11],
        "rare_1_9_decoder_micro_recall": rare_1_9_row[3],
        "rare_1_9_decoder_macro_recall": rare_1_9_row[4],
        "rare_1_49_decoder_micro_recall": rare_1_49_row[3],
        "unseen_scheme_added_gold_labels": unseen_added_row[3],
        "unseen_scheme_added_distinct_codes": unseen_added_row[2],
        "unseen_scheme_added_decoder_recall": unseen_added_row[4],
        "unseen_scheme_added_flat_top5": unseen_added_row[8],
        "unseen_scheme_added_pred_occurrences": scheme_unseen_prec[4],
        "unseen_scheme_added_pred_tp": scheme_unseen_prec[5],
        "unseen_scheme_added_pred_precision": scheme_unseen_prec[7],
        "unseen_no_scheme_gold_labels": unseen_noadd_row[3],
        "unseen_no_scheme_decoder_recall": unseen_noadd_row[4],
    }


def write_scheme_memorization_diagnostics(ckpt_name: str, eval_dir: Path, diag_dir: Path) -> dict:
    diag_dir.mkdir(parents=True, exist_ok=True)
    # 1) Training dictionary probes (55,259 rows)
    z_tr = load_archive(eval_dir / "arrays" / f"{ckpt_name}_scheme_train_added.npz")
    st_tr = compute_row_stats(z_tr)
    y_tr = z_tr["y"][:, 0]
    freq = z_tr["freq"]
    lang_tr = z_tr["lang"]
    f_tr = freq[y_tr]
    seq_tr = st_tr["seq_exact"]
    flat_tr = st_tr["flat_exact"]
    h1_tr = st_tr["h1"]
    top5_tr = st_tr["hits_rank"].any(1)
    gfp_tr = st_tr["gold_flat_prob"][:, 0]
    edges = [0, 1, 10, 50, 100, 500, 1000, np.inf]
    bands = ["Unseen_0_scheme_only", "1–9", "10–49", "50–99", "100–499", "500–999", "1,000+"]
    band_tr = np.array(bands)[np.digitize(f_tr, edges) - 1]
    rows_freq = []
    for label in ["All"] + bands:
        m = np.ones(len(y_tr), dtype=bool) if label == "All" else (band_tr == label)
        if not m.any():
            continue
        rows_freq.append([
            label, int(len(np.unique(y_tr[m]))), int(m.sum()),
            float(seq_tr[m].mean()), float(flat_tr[m].mean()),
            float(h1_tr[m].mean()), float(top5_tr[m].mean()),
            float(gfp_tr[m].mean()),
            "memorization_train_dictionary_NOT_generalization",
        ])
    save_csv(
        diag_dir / "scheme_memorization_by_orig_freq.csv",
        rows_freq,
        [
            "Orig train freq band", "Distinct codes", "Rows",
            "Decoder exact", "Flat@0.50 exact", "Top1 hit", "Top5 recall",
            "Mean gold flat prob", "Evaluation type",
        ],
    )

    lang_order = list(pd.Series(lang_tr).value_counts().index)
    rows_lang = []
    for subset_label, sm in [("All added scheme rows", np.ones(len(y_tr), dtype=bool)), ("Unseen_0_scheme_only", f_tr == 0)]:
        for lg_label, lm in [("All", np.ones(len(y_tr), dtype=bool)), ("en", lang_tr == "en"), ("non_en_combined", lang_tr != "en")] + [
            (lg, lang_tr == lg) for lg in lang_order if lg != "en"
        ]:
            m = sm & lm
            if not m.any():
                continue
            rows_lang.append([
                subset_label, lg_label, int(len(np.unique(y_tr[m]))), int(m.sum()),
                float(seq_tr[m].mean()), float(flat_tr[m].mean()),
                float(h1_tr[m].mean()), float(top5_tr[m].mean()),
                float(gfp_tr[m].mean()),
                "memorization_train_dictionary_NOT_generalization",
            ])
    save_csv(
        diag_dir / "scheme_memorization_by_lang.csv",
        rows_lang,
        [
            "Subset", "Language", "Distinct codes", "Rows",
            "Decoder exact", "Flat@0.50 exact", "Top1 hit", "Top5 recall",
            "Mean gold flat prob", "Evaluation type",
        ],
    )

    # 2) Held-out exact scheme-name rows (excluded from non-scheme validation/cal)
    heldout_summary = {}
    for skey, short in [("val_exact_scheme", "val"), ("cal_exact_scheme", "cal")]:
        z_ex = load_archive(eval_dir / "arrays" / f"{ckpt_name}_{skey}.npz")
        st_ex = compute_row_stats(z_ex)
        y_ex = z_ex["y"]
        n_ex = st_ex["n"]
        valid_ex = y_ex >= 0
        min_freq_ex = np.where(valid_ex, freq[np.maximum(y_ex, 0)], np.inf).min(1)
        cat_ex = z_ex["row_exact_cat"]
        seq_ex = st_ex["seq_exact"]
        flat_ex = st_ex["flat_exact"]
        h1_ex = st_ex["h1"]
        rows_ex = []
        for f_lbl, fm in [("All_freq", n_ex > 0), ("Unseen_0", min_freq_ex == 0), ("Seen_gt0", min_freq_ex > 0)]:
            for c_val in [None, 1, 2, 3, 4]:
                c_lbl = "all_categories" if c_val is None else EXACT_CAT_LABELS[c_val]
                cm = np.ones(len(n_ex), dtype=bool) if c_val is None else (cat_ex == c_val)
                m = fm & cm
                if not m.any():
                    continue
                rows_ex.append([
                    f_lbl, c_lbl, int(m.sum()), int((n_ex[m] > 1).sum()),
                    float(seq_ex[m].mean()), float(flat_ex[m].mean()),
                    float(h1_ex[m].mean()),
                    float(st_ex["tp_dec"][m].sum() / n_ex[m].sum()),
                    "memorization_heldout_exact_scheme_NOT_generalization",
                ])
        save_csv(
            diag_dir / f"memorization_heldout_exact_scheme_{short}.csv",
            rows_ex,
            [
                "Orig train freq", "Scheme audit match category", "Rows", "Multi rows",
                "Decoder exact", "Flat@0.50 exact", "Top1 hit", "Code recall", "Evaluation type",
            ],
        )
        heldout_summary[f"{short}_exact_scheme_rows"] = int(len(n_ex))
        heldout_summary[f"{short}_exact_scheme_decoder_exact"] = float(seq_ex.mean())
        heldout_summary[f"{short}_exact_scheme_flat_exact"] = float(flat_ex.mean())

    return {
        "scheme_train_added_rows": int(len(y_tr)),
        "scheme_train_added_decoder_exact": float(seq_tr.mean()),
        "scheme_train_added_unseen_rows": int((f_tr == 0).sum()),
        "scheme_train_added_unseen_decoder_exact": float(seq_tr[f_tr == 0].mean()),
        "scheme_train_added_unseen_en_decoder_exact": float(seq_tr[(f_tr == 0) & (lang_tr == "en")].mean()),
        "scheme_train_added_unseen_non_en_decoder_exact": float(seq_tr[(f_tr == 0) & (lang_tr != "en")].mean()),
        **heldout_summary,
    }


def write_calibration_transfer(eval_dir: Path, comp_dir: Path) -> None:
    grid = np.arange(1, 96) / 100.0
    rows = []
    for ckpt in CHECKPOINTS:
        data = {}
        stats = {}
        for sp in CORE_SPLITS:
            z = load_archive(eval_dir / "arrays" / f"{ckpt}_{sp}.npz")
            data[sp] = z
            stats[sp] = compute_row_stats(z)

        for fit_sp, eval_sp in [("cal_non_scheme", "val_non_scheme"), ("val_non_scheme", "cal_non_scheme")]:
            zf, sf = data[fit_sp], stats[fit_sp]
            ze, se = data[eval_sp], stats[eval_sp]
            intercept, slope = fit_platt(zf["p"][:, 0], sf["h1"])
            raw_ece, raw_brier = compute_ece_brier(ze["p"][:, 0], se["h1"])
            cal_p = apply_platt(ze["p"][:, 0], intercept, slope)
            cal_ece, cal_brier = compute_ece_brier(cal_p, se["h1"])

            # Threshold tuning on fit_sp
            f_scores_0 = np.array([((choose_k(zf["p"], t, False) == sf["n"]) & (sf["cum"][np.arange(sf["N"]), choose_k(zf["p"], t, False)] == sf["n"])).mean() for t in grid])
            t0 = float(grid[int(f_scores_0.argmax())])
            f_scores_1 = np.array([((choose_k(zf["p"], t, True) == sf["n"]) & (sf["cum"][np.arange(sf["N"]), choose_k(zf["p"], t, True)] == sf["n"])).mean() for t in grid])
            t1 = float(grid[int(f_scores_1.argmax())])

            for rule_name, k_eval, used_t in [
                ("Default 0.50 (no force)", choose_k(ze["p"], 0.50, False), 0.50),
                ("Fit-split tuned (no force)", choose_k(ze["p"], t0, False), t0),
                ("Always one", np.ones(se["N"], dtype=np.int32), float("nan")),
                ("Fit-split tuned (force first)", choose_k(ze["p"], t1, True), t1),
            ]:
                fs = flat_stats_for_k(se, k_eval)
                rows.append([
                    ckpt, fit_sp, eval_sp, se["N"], rule_name, used_t,
                    intercept, slope, raw_ece, cal_ece, raw_brier, cal_brier,
                    fs["Exact"], fs["Single"], fs["Multiple"], fs["Empty"],
                    fs["Mean count"], fs["Precision"], fs["Recall"], fs["Micro F1"],
                ])
    save_csv(
        comp_dir / "compare_calibration_transfer.csv",
        rows,
        [
            "Checkpoint", "Fit split", "Eval split", "Eval rows", "Rule", "Threshold",
            "Platt intercept", "Platt slope", "Raw top1 ECE", "Transferred top1 ECE",
            "Raw top1 Brier", "Transferred top1 Brier", "Exact", "Single", "Multiple",
            "Empty", "Mean count", "Precision", "Recall", "Micro F1",
        ],
    )


def write_inventory_and_audit(run_dir: Path, eval_dir: Path, comp_dir: Path) -> None:
    z_vnon = load_archive(eval_dir / "arrays/best_val_180k_val_non_scheme.npz")
    z_vex = load_archive(eval_dir / "arrays/best_val_180k_val_exact_scheme.npz")
    z_cnon = load_archive(eval_dir / "arrays/best_val_180k_cal_non_scheme.npz")
    z_cex = load_archive(eval_dir / "arrays/best_val_180k_cal_exact_scheme.npz")
    freq = z_vnon["freq"]
    added = z_vnon["scheme_added_any"].astype(bool)

    def label_counts(z):
        y = z["y"]
        ys = y[y >= 0]
        return np.bincount(ys, minlength=len(freq))

    c_vnon = label_counts(z_vnon)
    c_vex = label_counts(z_vex)
    c_cnon = label_counts(z_cnon)
    c_cex = label_counts(z_cex)

    inv_rows = []
    for seen_lbl, sm in [("unseen_orig_train_0", freq == 0), ("seen_orig_train_gt0", freq > 0), ("all", np.ones(len(freq), dtype=bool))]:
        for add_lbl, am in [("scheme_added", added), ("not_scheme_added", ~added), ("all", np.ones(len(freq), dtype=bool))]:
            m = sm & am
            inv_rows.append([
                seen_lbl, add_lbl, int(m.sum()),
                int((c_vnon[m] > 0).sum()), int(c_vnon[m].sum()),
                int((c_vex[m] > 0).sum()), int(c_vex[m].sum()),
                int((c_cnon[m] > 0).sum()), int(c_cnon[m].sum()),
                int((c_cex[m] > 0).sum()), int(c_cex[m].sum()),
            ])
    save_csv(
        comp_dir / "scheme_coverage_inventory.csv",
        inv_rows,
        [
            "Orig train status", "Scheme name status", "Distinct scheme codes",
            "val_non_scheme codes", "val_non_scheme labels",
            "val_exact_scheme codes", "val_exact_scheme labels",
            "cal_non_scheme codes", "cal_non_scheme labels",
            "cal_exact_scheme codes", "cal_exact_scheme labels",
        ],
    )

    # Audit decisions overall and by language
    overall = Counter()
    by_lang = defaultdict(Counter)
    with (run_dir / "scheme_name_audit.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            dec = r["decision"].strip()
            lg = r["lang"].strip()
            overall[dec] += 1
            by_lang[lg][dec] += 1
    all_decs = sorted(overall.keys())
    audit_rows = [["ALL", sum(overall.values())] + [overall[d] for d in all_decs]]
    for lg in sorted(by_lang.keys()):
        audit_rows.append([lg, sum(by_lang[lg].values())] + [by_lang[lg][d] for d in all_decs])
    save_csv(comp_dir / "scheme_audit_decisions.csv", audit_rows, ["Language", "Total"] + all_decs)


def build_side_by_side(
    comp_dir: Path,
    results_dir: Path,
    filename: str,
    rel_csv: str,
    key_cols: list[str],
    out_name: str,
) -> None:
    parts = []
    for sp in CORE_SPLITS:
        a = pd.read_csv(results_dir / "best_val_180k" / sp / rel_csv)
        b = pd.read_csv(results_dir / "last_200k" / sp / rel_csv)
        num_cols = [c for c in a.columns if c not in key_cols and pd.api.types.is_numeric_dtype(a[c])]
        merged = a.merge(b, on=key_cols, how="outer", suffixes=("_180k", "_200k"))
        merged.insert(0, "split", sp)
        for c in num_cols:
            c1, c2 = f"{c}_180k", f"{c}_200k"
            if c1 in merged and c2 in merged:
                merged[f"{c}_delta_200k_minus_180k"] = merged[c2] - merged[c1]
        parts.append(merged)
    pd.concat(parts, ignore_index=True).to_csv(comp_dir / out_name, index=False, float_format="%.7f")


def run_parity_check(run_dir: Path, results_dir: Path, comp_dir: Path, tol: float = 1e-4) -> dict:
    pairs = [
        ("val_non_scheme", run_dir / "evaluation", results_dir / "best_val_180k" / "val_non_scheme"),
        ("cal_non_scheme", run_dir / "calibration", results_dir / "best_val_180k" / "cal_non_scheme"),
    ]
    report = {"tolerance": tol, "all_passed": True, "splits": {}}
    for sp, ref_dir, new_dir in pairs:
        sp_rep = {"passed": True, "tables": {}}
        for ref_csv in sorted(ref_dir.glob("*.csv")):
            new_csv = new_dir / ref_csv.name
            if not new_csv.exists():
                sp_rep["passed"] = False
                sp_rep["tables"][ref_csv.name] = {"passed": False, "error": "missing_new_file"}
                continue
            df_ref = pd.read_csv(ref_csv)
            df_new = pd.read_csv(new_csv)
            if list(df_ref.columns) != list(df_new.columns) or len(df_ref) != len(df_new):
                sp_rep["passed"] = False
                sp_rep["tables"][ref_csv.name] = {
                    "passed": False,
                    "error": f"shape_or_cols_mismatch ref={df_ref.shape} new={df_new.shape}",
                }
                continue
            max_diff = 0.0
            worst_col = None
            for col in df_ref.columns:
                if pd.api.types.is_numeric_dtype(df_ref[col]) and pd.api.types.is_numeric_dtype(df_new[col]):
                    a = df_ref[col].to_numpy(dtype=np.float64)
                    b = df_new[col].to_numpy(dtype=np.float64)
                    both_nan = np.isnan(a) & np.isnan(b)
                    valid = ~both_nan
                    if valid.any():
                        diffs = np.abs(a[valid] - b[valid])
                        cd = float(np.nanmax(diffs)) if not np.isnan(diffs).all() else float("inf")
                        if np.isnan(a[valid]).any() != np.isnan(b[valid]).any():
                            cd = float("inf")
                        if cd > max_diff:
                            max_diff = cd
                            worst_col = col
                else:
                    if not df_ref[col].fillna("").astype(str).equals(df_new[col].fillna("").astype(str)):
                        max_diff = float("inf")
                        worst_col = col
            passed = bool(max_diff <= tol)
            if not passed:
                sp_rep["passed"] = False
            sp_rep["tables"][ref_csv.name] = {
                "passed": passed,
                "max_abs_diff": max_diff if np.isfinite(max_diff) else "inf",
                "worst_col": worst_col,
                "rows": int(len(df_ref)),
            }
        if not sp_rep["passed"]:
            report["all_passed"] = False
        report["splits"][sp] = sp_rep

    (comp_dir / "parity_check_180k_vs_existing.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    return report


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
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    eval_dir = args.eval_dir.resolve()
    code_dir = args.code_dir.resolve()
    results_dir = eval_dir / "results"
    comp_dir = results_dir / "comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)

    code_machines = json.loads((eval_dir / "code_index_to_machine.json").read_text(encoding="utf8"))
    code_components = [parse_code_components(c) for c in code_machines]
    print(f"[{utc_now()}] Parsed {len(code_components)} PST2 codes (sample width={len(code_components[0])}, sample={code_machines[0]!r})", flush=True)

    analyze_script = code_dir / "analyze_pst2_checkpoint.py"
    overview: dict[str, dict] = {"core": {}, "memorization_diagnostics": {}}

    for ckpt in CHECKPOINTS:
        overview["core"][ckpt] = {}
        for sp in CORE_SPLITS:
            npz_path = eval_dir / "arrays" / f"{ckpt}_{sp}.npz"
            out_dir = results_dir / ckpt / sp
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"[{utc_now()}] Running analyze_pst2_checkpoint.py on {ckpt}/{sp}...", flush=True)
            subprocess.run(
                [sys.executable, str(analyze_script), str(npz_path), str(out_dir)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            z = load_archive(npz_path)
            overview["core"][ckpt][sp] = write_extended_tables(ckpt, sp, z, out_dir, code_components)
            print(f"[{utc_now()}] Completed extended tables for {ckpt}/{sp}", flush=True)

        diag_dir = results_dir / ckpt / "scheme_diagnostics"
        print(f"[{utc_now()}] Running memorization diagnostics for {ckpt}...", flush=True)
        overview["memorization_diagnostics"][ckpt] = write_scheme_memorization_diagnostics(ckpt, eval_dir, diag_dir)

    print(f"[{utc_now()}] Building comparison & cross-split calibration tables...", flush=True)
    write_calibration_transfer(eval_dir, comp_dir)
    write_inventory_and_audit(run_dir, eval_dir, comp_dir)

    build_side_by_side(comp_dir, results_dir, "language", "language.csv", ["Group"], "compare_language.csv")
    build_side_by_side(comp_dir, results_dir, "code_frequency", "code_frequency.csv", ["Training rows"], "compare_code_frequency.csv")
    build_side_by_side(comp_dir, results_dir, "rarest_code", "rarest_code.csv", ["Group"], "compare_rarest_code.csv")
    build_side_by_side(comp_dir, results_dir, "rare_code_breakdown", "rare_code_breakdown.csv", ["Band"], "compare_rare_code_breakdown.csv")
    build_side_by_side(comp_dir, results_dir, "occupation_count", "occupation_count_extended.csv", ["Group"], "compare_occupation_count.csv")
    build_side_by_side(comp_dir, results_dir, "rules", "rules.csv", ["Rule"], "compare_calibration_thresholds.csv")
    build_side_by_side(comp_dir, results_dir, "error_decomp", "error_decomposition_by_count.csv", ["Group"], "compare_error_decomposition.csv")
    build_side_by_side(comp_dir, results_dir, "scheme_gen", "scheme_generalization_non_scheme.csv", ["Orig train freq band", "Scheme status", "Evaluation type"], "compare_scheme_augmentation.csv")

    # Summary overview CSV with deltas
    sum_rows = []
    metric_keys = list(overview["core"]["best_val_180k"]["val_non_scheme"].keys())
    for sp in CORE_SPLITS:
        for mk in metric_keys:
            v1 = overview["core"]["best_val_180k"][sp][mk]
            v2 = overview["core"]["last_200k"][sp][mk]
            delta = (v2 - v1) if (isinstance(v1, (int, float)) and isinstance(v2, (int, float)) and np.isfinite(v1) and np.isfinite(v2)) else float("nan")
            sum_rows.append([sp, "genuine_non_scheme_validation", mk, v1, v2, delta])
    mem_keys = list(overview["memorization_diagnostics"]["best_val_180k"].keys())
    for mk in mem_keys:
        v1 = overview["memorization_diagnostics"]["best_val_180k"][mk]
        v2 = overview["memorization_diagnostics"]["last_200k"][mk]
        delta = (v2 - v1) if (isinstance(v1, (int, float)) and isinstance(v2, (int, float)) and np.isfinite(v1) and np.isfinite(v2)) else float("nan")
        sum_rows.append(["scheme_diagnostics", "memorization_NOT_generalization", mk, v1, v2, delta])
    save_csv(
        comp_dir / "summary_overview.csv",
        sum_rows,
        ["Split", "Evaluation type", "Metric", "best_val_180k", "last_200k", "delta_200k_minus_180k"],
    )
    (comp_dir / "summary_overview.json").write_text(json.dumps(overview, indent=2) + "\n", encoding="utf8")

    # Parity check against existing 180k RUN_DIR/evaluation and RUN_DIR/calibration
    parity = run_parity_check(run_dir, results_dir, comp_dir, tol=1e-4)
    print(f"[{utc_now()}] Parity check 180k vs existing RUN_DIR outputs: all_passed={parity['all_passed']}", flush=True)
    for sp, sp_rep in parity["splits"].items():
        if not sp_rep["passed"]:
            print(f"  FAIL in {sp}:", {k: v for k, v in sp_rep["tables"].items() if not v["passed"]}, flush=True)
        else:
            mx = max(v["max_abs_diff"] for v in sp_rep["tables"].values())
            print(f"  PASS in {sp}: {len(sp_rep['tables'])} tables, max_abs_diff={mx:.3e}", flush=True)

    print(f"[{utc_now()}] analyze_pair_extended.py COMPLETE", flush=True)


if __name__ == "__main__":
    main()
