OCCPAST
=======

This repository extends the original OccCANINE project for OCCUPATIONSPAST.ORG workflows, including training, finetuning, prediction, and post-processing.

Original OccCANINE repository:
https://github.com/christianvedels/OccCANINE

Project Structure
-----------------

- histocc: Core package (models, dataloaders, training/eval utilities)
- tests: Test suite
- Data: Example data and keys
- predictions: Prediction inputs/outputs and lookup JSONs
- train.py, train_mixer.py, finetune.py, finetune-2.py, predict_OCCPAST.py, format_preds.py: Main runnable scripts

Requirements
------------

- Python 3.10+
- PyTorch
- pandas
- numpy
- tqdm
- scikit-learn
- pyarrow (if reading/writing parquet)

Example setup:

```bash
conda create -n occpast python=3.10 -y && conda activate occpast && pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu && pip install pandas numpy pyarrow tqdm scikit-learn
```

Script Quick Reference
----------------------

All example commands below are one-liners for easy copy/paste.

### train.py

Purpose: Train baseline OccCANINE flow.

Help:

```bash
python3 train.py --help
```

Example:

```bash
python3 train.py --epochs 1 --batch-size 64 --learning-rate 2e-5
```

### train_mixer.py

Purpose: Train mixer architecture variant.

Help:

```bash
python3 train_mixer.py --help
```

Example:

```bash
python3 train_mixer.py --train-data Data/TOYDATA.csv --val-data Data/TOYDATA.csv --target-col-naming hisco --target-cols hisco_1 hisco_2 --num-epochs 1 --batch-size 64
```

### finetune.py

Purpose: Finetune a model on a custom dataset. Training is step-centric:
`global_step` means optimizer update step, while `global_micro_step` means one dataloader batch per rank.

Help:

```bash
python3 finetune.py --help
```

Example:

```bash
python3 finetune.py --dataset Data/Training_data_other/pst2.csv --input-col occ1 --target-cols pst2_1 pst2_2 --use-within-block-sep --max-steps 1000 --per-gpu-batch-size 64 --grad-accum-steps 1 --save-path ./Finetuned
```

Batch-size semantics:

- `per_gpu_batch_size`: samples per GPU/process per dataloader forward/backward pass.
- `world_size`: number of distributed processes/GPUs.
- `grad_accum_steps`: micro-batches accumulated before `optimizer.step()`.
- `global_micro_batch_size = per_gpu_batch_size * world_size`.
- `effective_batch_size = per_gpu_batch_size * world_size * grad_accum_steps`.

`--batch-size` is still accepted as a deprecated alias for `--per-gpu-batch-size`.

Print the resolved schedule without training:

```bash
python3 finetune.py --dataset Data/Training_data_other/pst2.csv --input-col occ1 --target-cols pst2_1 pst2_2 --use-within-block-sep --max-steps 1000 --per-gpu-batch-size 64 --grad-accum-steps 1 --save-path ./Finetuned --print-training-schedule-only
```

Late-phase accumulation example:

```bash
python3 finetune.py --dataset Data/Training_data_other/pst2.csv --input-col occ1 --target-cols pst2_1 pst2_2 --use-within-block-sep --max-steps 100000 --per-gpu-batch-size 512 --grad-accum-steps 1 --late-phase-start-step 50000 --late-phase-steps 75000 --late-phase-grad-accum-steps 2 4 --late-phase-lr-mults 0.7 0.7 --save-path ./Finetuned
```

All scheduling arguments (`--max-steps`, `--eval-interval`, `--save-interval`, `--late-phase-start-step`, `--late-phase-steps`, LR schedule steps, W&B step logging) use optimizer update steps. Epochs are only a backward-compatible way to derive `--max-steps` when `--max-steps` is omitted.

The script writes `training_schedule.csv` in `--save-path` and logs the same table to W&B when `--log-wandb` is enabled.

Restart behavior:

- Checkpoints are written to `<save-path>/last.bin` and `<save-path>/<global_step>.bin`.
- Restart with the same `--save-path`; model, optimizer, scheduler, `global_step`, and `global_micro_step` are restored.
- In Slurm, send `SIGUSR1` before the time limit so the trainer saves at the next optimizer-step boundary and exits cleanly.
- The included `slurm_finetune_pst2.sbatch` uses `#SBATCH --signal=USR1@600` for this purpose.

### finetune-2.py

Purpose: Wrapper entrypoint that calls finetune.py main() (useful for cluster script naming compatibility).

Help (same args as finetune.py):

```bash
python3 finetune-2.py --help
```

Example:

```bash
python3 finetune-2.py --dataset Data/Training_data_other/pst2.csv --input-col occ1 --target-cols pst2_1 pst2_2 --use-within-block-sep --max-steps 1000 --per-gpu-batch-size 64 --grad-accum-steps 1 --save-path ./Finetuned
```

### predict_OCCPAST.py

Purpose: Run prediction pipeline (cleaning, inference, CSV outputs, optional merged JSON formatting when predict-system is both).

Recent behavior updates:

- `--lookup` must be specified explicitly when predicting or formatting PST (no hidden fallback to obsolete OCCPAST lookup paths); under `--input-profile pst2_v2`, stale OCCPAST lookup paths (such as `predictions/occpast/updatedPST2CodeDict.json`) and archived legacy v1 digests are rejected explicitly.
- Hard max-five predicted occupation codes (`<= 5`, retaining 9 components per code in `pst2_v2`) is enforced across formatter, decoder, API, CLI, export, and `format_preds.py`.
- Output writes refuse to silently overwrite existing files unless `--overwrite` / `overwrite=True` is passed, and `pst2_v2` defaults to a separate `predicted_pst2_v2/` output directory rather than legacy `predicted/`.
- If an input CSV is missing `occ1_original`, the script prompts for the column to use for prediction.
- Interactive CSV selection accepts multiple files separated by commas, ranges, or `all`.
- Format-only mode can skip inference and build final JSON from existing CSV outputs (with optional `--run-metadata` sidecar pairing).
- Output filenames are timestamp-aligned, and final merged JSON appends the PST model suffix: `_processedPredictions_<timestamp>_<model_name>.json`.

Help:

```bash
python3 predict_OCCPAST.py --help
```

Example (full inference, non-interactive input):

```bash
python3 predict_OCCPAST.py --input predictions/to_predict/cedric_french_strings.csv --predict-system both --lookup predictions/occpast/updatedPST2CodeDict.json --output-dir predictions/predicted
```

Example (multiple non-interactive inputs):

```bash
python3 predict_OCCPAST.py --input predictions/to_predict/file1.csv,predictions/to_predict/file2.csv --predict-system both --lookup predictions/occpast/updatedPST2CodeDict.json --output-dir predictions/predicted
```

Example (explicit prediction column):

```bash
python3 predict_OCCPAST.py --input predictions/to_predict/jobs.csv --prediction-column job_title --predict-system both --lookup predictions/occpast/updatedPST2CodeDict.json --output-dir predictions/predicted
```

Example (parallel HISCO+PST inference on one node/GPU):

```bash
python3 predict_OCCPAST.py --input predictions/to_predict/cedric_french_strings.csv --predict-system both --parallel-systems --batch-size 512 --parallel-workers 2 --lookup predictions/occpast/updatedPST2CodeDict.json --output-dir predictions/predicted
```

Example (format-only using latest files automatically):

```bash
python3 predict_OCCPAST.py --format-only --predict-system both --lookup predictions/occpast/updatedPST2CodeDict.json --output-dir predictions/predicted
```

Example (format-only with explicit CSV paths):

```bash
python3 predict_OCCPAST.py --format-only --predict-system both --hisco-csv predictions/predicted/cedric_french_strings_predictions_hisco_2025-11-29_163101.csv --pst-csv predictions/predicted/cedric_french_strings_predictions_pst_2025-09-17_214339_mixer-pst2-v3.csv --lookup predictions/occpast/updatedPST2CodeDict.json --output-dir predictions/predicted
```

### format_preds.py

Purpose: Merge HISCO + PST prediction CSVs into formatted JSON; optionally write sampled quarter chunks.

Help:

```bash
python3 format_preds.py --help
```

Example:

```bash
python3 format_preds.py --hisco predictions/predicted/cedric_french_strings_predictions_hisco_2025-11-29_163101.csv --pst2 predictions/predicted/cedric_french_strings_predictions_pst_2025-09-17_214339.csv --lookup predictions/occpast/updatedPST2CodeDict.json --out predictions/predicted/formatted_predictions.json --chunks predictions/predicted/chunks --base sample --n 300 --seed 42
```

Distributed Notes
-----------------

When using Slurm, use one launcher strategy consistently. For multi-GPU finetuning in this repo, the recommended pattern is one `srun` task per node and `torchrun` spawning one rank per GPU on that node.

Example single-node local launch:

```bash
torchrun --nproc_per_node=4 finetune.py --dataset Data/Training_data_other/pst2.csv --input-col occ1 --target-cols pst2_1 pst2_2 --use-within-block-sep --max-steps 1000 --per-gpu-batch-size 64 --grad-accum-steps 1
```

Example Slurm script:

```bash
export WANDB_API_KEY=...
sbatch slurm_finetune_pst2.sbatch
```

For 4 GPUs with `--per-gpu-batch-size 512` and `--grad-accum-steps 1`, the initial `global_micro_batch_size` and `effective_batch_size` are both `2048`. A late schedule of `--late-phase-grad-accum-steps 2 4 8` changes effective batch to `4096`, `8192`, and `16384` without changing per-GPU memory use.

Legacy direct Slurm launch without torchrun is still possible when using one task per GPU:

```bash
srun --mpi=pmix_v3 --ntasks=4 --gpus-per-task=1 python3 finetune.py --dataset Data/Training_data_other/pst2.csv --input-col occ1 --target-cols pst2_1 pst2_2 --use-within-block-sep --max-steps 1000 --per-gpu-batch-size 64 --grad-accum-steps 1 --distributed
```

Notes
-----

- Run commands from the repository root so imports of histocc resolve correctly.
- Prefer python3 in this repository environment.
- Use each script's --help for the complete and current flag list.

PST2 Redesign (`pst2_v2`) & Migration Notes
-------------------------------------------

The PST2 redesign introduces an explicit, versioned `pst2_v2` profile while preserving archived checkpoints, HISCO behavior, and legacy JSON consumers behind explicit compatibility profiles.

### Named Profiles & Contract Pinning

- `pst2_v2`: Punctuation-preserving NFC + whitespace normalization (`histocc/input_profiles.py`), 5 slots × 9 comma-separated machine-code components (8-component codes right-zero-padded; exact external codes preserved by UUID via `histocc/pst2_lookup.py`), SHA-256 lookup digest pinning (`--expected-lookup-sha256`), pre-encoder source-aware no-signal screening (`histocc/no_signal.py`, status-only by default; opt-in singleton resolved dynamically by UUID), lossless row identity (`row_ordinal`, leading-zero IDs, `is_duplicate_id`), and strict HISCO isolation when running both systems on the same file.
- `legacy_pst2_v1`: Freezes archived PST2 v1 preprocessing, 8-component code handling, and legacy JSON shape so archived weights never silently change behavior.
- `legacy_hisco`: Keeps HISCO preprocessing, formatting, and outputs independently configurable and completely isolated from PST2 lookup and no-signal rules.

### Inference, Export & Streaming (`predict_OCCPAST.py` / `format_preds.py`)

- Explicit export modes: `--output-mode record` (1:1 row-order preserving output) or `--output-mode dictionary` (grouped by `(lang, model_text)` with original variants and row links).
- Strict `pst2_v2` contract enforcement: at most 5 predicted occupation codes (`--max-num-codes <= 5`, `--strict-slot-cap` optional on `format_preds.py`), 9-component exact UUID round-trip without trailing-zero guessing, rejection of stale OCCPAST lookup paths and legacy v1 lookup digests (with optional `--allowed-data-root` containment), and no silent output overwrites without `--overwrite`.
- Source-aware pre-encoder screening: `--source-policy {auto,none,free_text,numeric_id}` (never applied to HISCO) and optional `--emit-no-signal-singleton` (default off).
- Streaming & bounded caching: `--chunksize`, `--cache-max-entries`, `--cache-sqlite`, optional `--calibrator`, and `RunMetadata` sidecar pairing (`--run-metadata`) for `--format-only`, with cache keys sensitive to weights, profile, policy, lookup SHA-256, decoding options (`max_num_codes`), calibration version, language, and normalized text.
- Benchmarking: `python3 -m histocc.benchmark_inference --smoke` verifies end-to-end throughput, memory, cache hits, and output parity.

### Training (`finetune.py`) & Tracked Launch Example

- Use the sanitized tracked template `slurm_finetune_pst2_v2.example.sbatch` for new PST2 v2 runs (the local `slurm_finetune_pst2.sbatch` is preserved unchanged for historical reference).
- For direct non-Slurm execution on Splinter, use `./run_splinter_pst2_v2.sh` (forces `CUDA_VISIBLE_DEVICES=0,1,2` and 3 `torchrun` ranks via `.venv-training/bin/python -m torch.distributed.run`, defaults to `PER_GPU_BS=170`, `GRAD_ACCUM_STEPS=2` for effective batch 1020, and `SAVE_INTERVAL=20000`, reads from `/home/adl38/alexis/pst2-training-pipeline`, writes under `/home/adl38/alexis/occpast_runs`, and pins lookup SHA-256 `83a66e9ca300c671f921ab2e3e94e5a3c440a2d654eb8c4126988dd1549cdc12`). Supports `--preflight` (passes `--print-training-schedule-only`), `--dry-run`, `--run-suffix <name>`, `--help`, and default 3-GPU training launch. Matches `slurm_finetune_pst2_v2.example.sbatch` by omitting `--allowlist-manifest` by default (since `PST2_Code_Lookup.json` is intentionally marked excluded in `data_lineage_allowlist.json` as a derived compatibility lookup, while `--allowed-data-root` and `--expected-lookup-sha256` remain enforced; set `ALLOWLIST_MANIFEST` explicitly to opt in).

### PST2 quota pilot on Splinter

For the recovery comparison, run `bash run_splinter_comparison.sh` in tmux
with GPUs 0–2 available. It uses the current PST2 release and starts each
pilot with only the November encoder (`INIT_CKPT`). Set `VENV_DIR` to the
training environment if the code is in a separate checkout. The default
output root for these experiments is `/home/adl38/occpast_runs`.
Existing outputs are protected. Pass individual arm names to run a subset
and use a fresh `RUN_TAG` for a new replicate.

| Arm | Objective | Minimum share of multiple occupations |
| --- | --- | --- |
| canonical50 | Canonical components and boundary stop | 50% |
| legacy90 | Historical block matching and double coverage | 90% |
| legacy50 | Historical block matching and double coverage | 50% |
| canonical90 | Canonical components and boundary stop | 90% |

Each arm runs 10,000 optimizer steps with controlled augmentation, decoder
dropout 0.1, seed 42, effective batch 1,020 and full validation every 2,000
updates. Compare at matched steps using free decoding exact set match,
multi-target recall, complete recovery and false multiples on singles.
Historical block matching can reuse a candidate and sees the gold prefix
during training. Treat it as an experimental baseline. Loss magnitudes
are specific to each objective.

New PST2 v2 `seq_acc` and `token_acc` are teacher-forced percentages.
Scoring ignores everything after a predicted boundary stop, excludes
masked rows and uses strict set matching. Historical raw padding scores
are incompatible. Free decoding metrics in logs.csv are fractions.

After reviewing results, select the objective for the adaptive run with
`WINNING_OBJECTIVE=canonical_pst2 bash run_splinter_comparison.sh adaptive`
or substitute `legacy_order_invariant`. This run starts at 90% with
accumulation 2 and allows accumulation 4 after a qualifying 50% evaluation.
The fixed comparisons intentionally omit the adaptive schedule.

The direct launcher defaults to `gate_staged` and a separate `mixer-pst2_v2_splinter_gate_v1` output directory. The generic CLI and Slurm example default to `fixed`. Use the same release, worker count, world size and settings to resume a staged run. Use a new suffix for a fresh experiment.

```bash
./run_splinter_pst2_v2.sh --preflight --run-suffix pst2_gate_01
./run_splinter_pst2_v2.sh --run-suffix pst2_gate_01
```

- The 256-row panel runs every 1,000 applied updates. A full validation replaces it every 2,000 updates. Only full passes can promote a checkpoint or change sampling. See the [thresholds and recovery plan](PST2_TRAINING_RECOVERY_PLAN.md).
- Training starts at 90% multiple occupations and accumulation 2. After three qualifying passes and at least 6,000 updates in a stage, the next epoch can move to 50%, then 20%. The pilot pauses at 12,000 updates if the initial gate still fails, on two consecutive regressions after a change, or after 50 consecutive skipped optimizer updates. Inspect the failure before starting another branch.
- Open `progress.html` in the run directory. `validation_history.json` holds the per-language results and `transitions.json` records the decision and effective steps. `last.bin` covers recovery, including interrupted full evaluations. The step-numbered snapshots remain at 20,000 and 40,000. `pre_transition.bin` is replaced at each change.
- To compare from the first transition, preserve a copy of that snapshot before the next transition. In each fresh comparison directory copy it as `last.bin` alongside its matching manifest and any baseline metrics. With the same settings the pending change applies once. Set `QUOTA_CONTROL=1` on the control branch to hold 90% for two full evaluations, or `QUOTA_LATE_GRAD_ACCUM=4` on a separate treatment to trial accumulation 4 after a qualifying full pass at 50%. Keep the chosen flag on subsequent resumes. Use `QUOTA_SCHEDULE_MODE=fixed` with a new suffix for a full fixed-quota run.

- Recommended `pst2_v2` flags: `--input-profile pst2_v2 --target-cols pst2_1 pst2_2 pst2_3 pst2_4 pst2_5 --block-size 9 --use-within-block-sep --all-codes-file <scheme.csv> --all-codes-col label --pst2-lookup <PST2_Code_Lookup.json> --expected-lookup-sha256 <sha256> --loss-objective canonical_pst2 --sampler-mode joint_stratified --augmentation-mode controlled_pilot --eval-free-decoding`.
- Under `pst2_v2`, `--drop-bad-labels`, `--min-double-ratio >= 0.85`, `--augmentation-mode legacy`, and implicit column-0 scheme inference are rejected explicitly in favor of quarantine ledgers (`histocc/target_prep.py`), cache/artifact manifests (`histocc/artifact_manifest.py`), and atomic checkpoints (`last.bin`, `best_val.bin`, lightweight `inference_weights.bin` + `artifact_manifest.json`).

### Rollback Path (Archived Checkpoints & Legacy JSON Consumers)

- Archived PST2 v1 checkpoints continue to load under the default `--input-profile legacy_pst2_v1` (using `resolve_legacy_checkpoint_metadata` and `predictions/occpast/updatedPST2CodeDict.json`).
- Existing JSON consumers expecting legacy `{string, predictions: [{uris, conf}]}` entries can keep calling `format_preds.py --profile legacy_pst2_v1` (the default).
- Opt-in architectural extensions in `Seq2SeqMixerOccCANINE` (`--use-encoder-padding-mask`, `--enable-abstention-head`, `--enable-count-head`) all default to `False` so archived `state_dict` keys remain 100% compatible.

### Package G Legacy Removal & Retention Inventory

- **Removed:**
  - `histocc/put_occ_in_sentence.py` — 0 in-repo callers/exports; executed a model-loading demo at import time (recoverable from Git history if ever needed).
- **Retained for external/cluster/checkpoint compatibility:**
  - `train.py` (fixed `args.dropout` vs undefined `args.dropout_rate` bug) and `histocc/trainer.py` (standalone flat training; `trainer_loop` lazy-exported by `histocc`).
  - `histocc/seq2seq_wrapper.py`, `histocc/seq2seq_engine.py`, and `histocc/loss/sequence_loss.py` (standalone sequence training; `Seq2SeqCrossEntropy` lazy-exported by `histocc.loss` and `histocc`).
  - `train_mixer.py` (separate training entrypoint; `finetune.py` now imports `load_states` directly from `histocc.utils.io`).
  - `finetune-2.py` (forwarding shim to `finetune.main()` for cluster script compatibility) and local `slurm_finetune_pst2.sbatch`.
  - `Data/Key.csv` (root copy identical to packaged `histocc/Data/Key.csv`), `histocc/version.py`, `histocc/adversarial_occupations.py` (retained alongside `histocc/negative_pool.py`), and `predictions/occpast/updatedPST2CodeDict.json` (archived `legacy_pst2_v1` lookup).
- **Migrated tests:**
  - `tests/test_finetune_args.py`, `tests/test_dataloader_args.py`, and `tests/test_warmup_pct.py` now test real `finetune.py` CLI/DataLoader behavior instead of already-absent `finetune_with_wrapper.py` and `train_v2.py`, while preserving surviving checks for `train.py`, `train_mixer.py`, `seq2seq_mixer_engine.py`, `seq2seq_wrapper.py`, and `prediction_assets.py`.
  - `tests/test_format_preds.py` and `tests/test_predict_occpast.py` are split by compatibility profile (`legacy_pst2_v1` vs `pst2_v2`) and export mode (`record` vs `dictionary`).
