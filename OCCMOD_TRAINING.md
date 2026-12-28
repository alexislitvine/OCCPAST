# OCCMOD Independent Training Support (`occmod_contract_v1`)

This document defines the standalone OCCMOD training, evaluation, and data-validation path in `OCCPAST`. It is intentionally decoupled from PST2 and HISCO pipelines so OCCMOD work can proceed safely without altering archived weights, PST2 targets, PST2 lookup files, sampler quotas, losses, or promotion gates.

## 1. Taxonomy Structure & Model Architecture

OCCMOD consists of **five dimensions** totaling **28 independent leaf modifiers**:

| Dimension | Name | Leaf Count | Output Slice (`[B, 28]`) |
| --- | --- | ---: | --- |
| `E` | `employer_relationship` | 5 | `[0:5]` |
| `L` | `location` | 8 | `[5:13]` |
| `P` | `payment` | 3 | `[13:16]` |
| `Q` | `qualification` | 8 | `[16:24]` |
| `R` | `periodicity` | 4 | `[24:28]` |
| **Total** | | **28** | `[0:28]` |

Because real assembled rows include **multi-label cases inside a single dimension** (notably in `Q`, ~0.6% of positive assembled rows), `CANINEOccmodClassifier` (`histocc/occmod/model.py`) uses:

- A shared CANINE encoder (`google/canine-s`, reusing `histocc.model_assets.getModel`).
- Dropout over pooled encoder features (`pooler` by default, or attention-masked `mean` pooling).
- **Five independent linear heads** in `nn.ModuleDict` (`E: 5`, `L: 8`, `P: 3`, `Q: 8`, `R: 4`) concatenated to `[B, 28]` raw logits.
- **28 independent sigmoid probabilities** (`torch.sigmoid(logits)`) trained with **masked BCEWithLogitsLoss** (`MaskedOccmodBCELoss`). Never uses softmax or single-class-per-dimension argmax.
- Labels apply to the **whole occupational string/ensemble** (`lang[SEP]text`, normalized with `PST2_V2_PROFILE`: NFC + collapsed whitespace, punctuation/case preserved).

## 2. Strict Independence from PST2 and HISCO

- Lives entirely in new modules: `histocc/occmod/*`, `train_occmod.py`, `tests/test_occmod_training.py`, and this document.
- Zero edits to `finetune.py`, `predict_OCCPAST.py`, `format_preds.py`, `histocc/samplers.py`, `histocc/loss/mixer.py`, `histocc/eval_metrics.py`, or HISCO code.
- Never uses PST2 `JointStratifiedBatchSampler` quotas, `PST2MixerLoss`, PST2 lookup digests, or PST2 collapse/promotion gates.
- Checkpoint selection (`select_occmod_checkpoint`) tracks OCCMOD-only validation metrics (`macro_f1`, `micro_f1`, `dim_macro_f1`, `exact_match`, or `val_loss`).
- Output paths inside `/home/alexis/OCCPAST` are refused by `validate_occmod_save_path`, and checkpoint dirs without a matching `occmod_artifact_manifest.json` (`schema_digest`) are never reused or overwritten.
- Input paths resolving inside `/home/alexis/OCCPAST` (including legacy `Data/`, `predictions/`, `histocc/Data/`) are rejected by `validate_no_occpast_occupational_path`.

## 3. Input Data Contract (`occmod_contract_v1`)

### 3.1 External Taxonomy Schema File (No Taxonomy Bundled Here)

No real external OCCMOD leaf labels or training rows are checked into `OCCPAST`. Production runs supply an external schema file via `--occmod-schema` (optionally pinned with `--expected-schema-sha256`).

Supported schema formats:
1. **Flat OCCMOD taxonomy CSV/TSV (`value,name,label,description,parent`)**:
   - Contains **5 root rows** (blank `parent`, root slug in `value`, dimension letter `E`/`L`/`P`/`Q`/`R` in `label`) and **28 leaf rows** (leaf UUID in `value`, display name in `name`, short hierarchical code such as `E,1` in `label`, and matching root `value` in `parent`).
   - The 5 root rows are validated for complete `E`/`L`/`P`/`Q`/`R` coverage and ignored as non-targets.
   - Each leaf UUID (`value`) becomes the canonical training `code` (with default binary column `occmod_<uuid>` unless an explicit `column`/`target_col` column is supplied).
   - Each leaf's dimension is derived from the short `label` prefix (e.g. `E,1` -> `E`) and cross-checked against its `parent` root row's dimension label; any mismatch or unknown parent fails fast.
   - Each leaf's display `name` is preserved on `OccmodLeaf.name`; its short hierarchical `label` (e.g. `E,1`) and unique display `name` are preserved as resolution aliases (`OccmodLeaf.aliases`).
   - Exact leaf counts `E=5, L=8, P=3, Q=8, R=4` (total `28`) and optional file SHA-256 pinning (`--expected-schema-sha256`) are enforced identically to other schema formats.
2. **Explicit leaf CSV/TSV**: header columns `code` (or `leaf_code`/`id`), `dimension` (or `dim`), optional `column` (or `target_col`), optional `name`/`label`, optional `aliases` (`;`/`|`-delimited).
3. **JSON object with `"leaves"`**: list of 28 objects `{ "code", "dimension", "column"?, "name"?, "aliases"? }`.
4. **JSON object with `"dimensions"`**: `{ "E": [...5...], "L": [...8...], "P": [...3...], "Q": [...8...], "R": [...4...] }`.
5. **Top-level JSON list** of 28 leaf objects (or flat parent-child rows).

The schema validator enforces exact counts `E=5, L=8, P=3, Q=8, R=4` (total `28`), canonical dimension order `E, L, P, Q, R`, zero duplicate codes/columns, zero alias collisions, and computes an order-sensitive SHA-256 `schema_digest` saved into `occmod_artifact_manifest.json`.

### 3.2 Annotation Masking Rules (Core Safety Invariant)

**Unavailable annotations are NEVER treated as negative ("no modifier") examples.**

- `occmod_annotated=0` (or `occmod_loss_mask=0`): masked out (`target_mask=0.0`). Excluded strictly from BCE loss, gradient updates, `pos_weight` computation, TP/FP/FN/TN, exact match, no-modifier metrics, and multi-label metrics.
- `occmod_annotated=1` with empty label set (`""`, `"[]"`, `"{}"`, or all-zero binary columns): **valid negative / no-modifier row** (`targets=0.0, target_mask=1.0`).
- Optional per-dimension masks (`occmod_annotated_E`, `occmod_annotated_L`, `occmod_annotated_P`, `occmod_annotated_Q`, `occmod_annotated_R`, or `occmod_mask_{E,L,P,Q,R}`): allow partial dimension-level annotation cleanly. If both row-level and per-dimension masks exist, they are intersected.
- Contradictory rows fail fast:
  - `occmod_annotated=0` with non-empty codes or binary `1` raises `OccmodContractError`.
  - `occmod_annotated=1` with suspicious missing marker (`NA`, `N/A`, `nan`, `null`, `none`) in `label_field` format raises `OccmodContractError`.
  - `occmod_annotated` and `occmod_loss_mask` disagreeing on any row raises `OccmodContractError`.
  - Blank/missing binary cells on an annotated row raise `OccmodContractError` unless `--allow-partial-label-mask` is explicitly enabled.

### 3.3 Format A — 28 Binary Target Columns (Recommended)

- Columns: `occ1` (input text), `lang`, `row_id`, `family_id`, `split`, `origin` (e.g. `english_core`, `translation_inherited`), `source`, `occmod_annotated` (`0`/`1`), plus all **28 binary columns** declared by `--occmod-schema`.
- Each cell on an annotated row is strictly `0`/`1` (`true`/`false`/`yes`/`no`). Missing/blank/`NA`/`-1` cells are never coerced to `0`.
- If `occmod_annotated` is omitted in `binary_columns` format: all-missing rows become unannotated (`target_mask=0.0`), all-explicit `0`/`1` rows become annotated (`target_mask=1.0`), and mixed rows fail unless `--allow-partial-label-mask` is passed.

Synthetic placeholder example (**synthetic IDs/codes only, NOT real taxonomy labels**):

```csv
row_id,family_id,split,lang,origin,occ1,occmod_annotated,occmod_E1,...,occmod_Q1,occmod_Q2,...,occmod_R4
syn_1,fam_1,train,en,synthetic,"example role alpha",1,0,...,1,1,...,0
syn_2,fam_2,train,en,synthetic,"example role beta",1,0,...,0,0,...,0
syn_3,fam_3,train,en,synthetic,"example role gamma",0,,...,,,...,,
```

### 3.4 Format B — Canonical Label Field + Required Annotation Mask

- Columns: metadata columns above + `occmod_codes` (configurable via `--label-col`) + **mandatory** `occmod_annotated` / `occmod_loss_mask` (or all 5 per-dimension mask columns).
- Without an explicit mask column, `load_occmod_records` **refuses** to load `label_field` data so blank strings are never mistaken for negative examples.
- Accepted `occmod_codes` values when `occmod_annotated=1`: `""`, `"[]"`, `"{}"` (no modifier), JSON array `'["Q1","Q2"]'`, or `;` / `|`-delimited codes (and `,`-delimited codes when codes do not contain commas), with optional `occmod:` CURIE prefix. Multiple codes inside the same dimension are preserved and sorted by leaf index. When referencing short hierarchical labels that contain commas (e.g. `E,1`), delimit multi-label values with `;`, `|`, or JSON arrays (or use canonical leaf UUIDs).
- If **both** all 28 binary columns and `occmod_codes` exist when `--target-format auto`, every annotated row is checked for exact agreement between the two representations.

Synthetic placeholder example (**synthetic IDs/codes only**):

```csv
row_id,family_id,split,lang,origin,occ1,occmod_codes,occmod_annotated
syn_1,fam_1,train,en,synthetic,"example role alpha","Q1;Q2",1
syn_2,fam_2,train,en,synthetic,"example role beta","",1
syn_3,fam_3,train,en,synthetic,"example role gamma","",0
```

### 3.5 CSV & Split Integrity

- CSV/TSV files are read via stdlib `csv.DictReader` so literal strings like `"NA"` are never coerced to `NaN`.
- Multi-split inputs (`--train-data` + `--val-data`, or `--dataset` with `split` column) are checked with `validate_occmod_split_integrity` for zero overlap across `family_id`, `row_id`, normalized `(lang, title)`, and cross-language text-only keys. (Records are sanitized before calling `histocc.provenance.verify_zero_split_overlap` so OCCMOD rows are never falsely blocked by PST2's `label_source="occmod"` rule.)

## 4. CLI Usage (`train_occmod.py`)

### 4.1 Pure-Python Data & Contract Validation (No PyTorch Required)

```bash
python3 train_occmod.py \
  --mode validate_data \
  --dataset /path/to/training-data-repo/out/occmod_dataset.csv \
  --occmod-schema /path/to/training-data-repo/schemas/occmod_schema.json \
  --expected-schema-sha256 <64-hex-sha256> \
  --allowed-data-root /path/to/training-data-repo \
  --eval-output /tmp/occmod_validation_report.json
```

### 4.2 Dry-Run Schedule Inspection (No Training Launched)

```bash
python3 train_occmod.py \
  --print-schedule-only \
  --train-data /path/to/training-data-repo/out/occmod_train.csv \
  --val-data /path/to/training-data-repo/out/occmod_val.csv \
  --occmod-schema /path/to/training-data-repo/schemas/occmod_schema.json \
  --per-gpu-batch-size 64 \
  --grad-accum-steps 2 \
  --epochs 5 \
  --save-path /path/to/external-runs/occmod-v1
```

### 4.3 Training (Single GPU or `torchrun` DDP) — Run Only When Data Is Ready

```bash
python3 train_occmod.py \
  --mode train \
  --train-data /path/to/training-data-repo/out/occmod_train.csv \
  --val-data /path/to/training-data-repo/out/occmod_val.csv \
  --occmod-schema /path/to/training-data-repo/schemas/occmod_schema.json \
  --expected-schema-sha256 <64-hex-sha256> \
  --allowed-data-root /path/to/training-data-repo \
  --allowlist-manifest /path/to/training-data-repo/out/manifest.json \
  --init-encoder-checkpoint occ-canine-v1 \
  --pos-weight-mode sqrt_inv_freq \
  --per-gpu-batch-size 64 \
  --grad-accum-steps 2 \
  --epochs 5 \
  --mixed-precision bf16 \
  --save-path /path/to/external-runs/occmod-v1
```

Multi-GPU launch:

```bash
torchrun --nproc_per_node=4 train_occmod.py --distributed --mode train ...
```

### 4.4 Standalone Evaluation & Prediction Export

```bash
python3 train_occmod.py \
  --mode eval \
  --eval-data /path/to/training-data-repo/out/occmod_test.csv \
  --checkpoint /path/to/external-runs/occmod-v1/best_val.bin \
  --eval-output /path/to/external-runs/occmod-v1/test_metrics.json \
  --predictions-output /path/to/external-runs/occmod-v1/test_predictions.jsonl
```

Output metrics include coverage (`annotated_rows`, `fully_annotated_rows`, `unannotated_rows_skipped`), overall (`val_loss`, micro/macro P/R/F1, `exact_match`, `hamming_accuracy`), no-modifier vs any-modifier P/R/F1, within-dimension multi-label exact match and recall, per-dimension (`E`, `L`, `P`, `Q`, `R`), per-leaf (28 leaves), `by_lang`, and `by_origin`.

## 5. Remaining Pipeline-Side Work (Separate Training-Data Repo)

Before launching OCCMOD training, the separate training-data repository still needs to:

1. **Finish OCCMOD tagging** on English core rows (distinguishing explicitly reviewed empty / no-modifier rows from genuinely unannotated rows).
2. **Propagate OCCMOD tags to translations** (preserving inherited origin metadata such as `origin=english_core` vs `origin=translation_inherited` and family links via `family_id`).
3. **Stop assembly from stripping OCCMOD** and emit a dedicated, manifest-pinned OCCMOD export (`.csv` or `.parquet`) in either Format A (28 binary columns + `occmod_annotated`) or Format B (`occmod_codes` + mandatory `occmod_annotated`).
4. **Pin the 28-leaf OCCMOD schema file** (`E=5, L=8, P=3, Q=8, R=4`) — either the flat `value,name,label,description,parent` taxonomy CSV directly or an explicit JSON/CSV schema — and record its SHA-256 in the assembly manifest (`--expected-schema-sha256`).
5. **Preserve within-dimension multi-label annotations** (especially in `Q`) without collapsing them to one code per dimension during assembly or export.
6. **Build leak-free `train` / `val` / `test` splits** grouped by `family_id` (so English core and its translations never straddle splits) with zero text/ID overlap, keeping unannotated source rows explicitly flagged `occmod_annotated=0` (or excluded from eval splits).
7. **Provide runtime environment for GPU training** (`torch`, `transformers`, `google/canine-s` weights, and optionally `pyarrow` for parquet input).
