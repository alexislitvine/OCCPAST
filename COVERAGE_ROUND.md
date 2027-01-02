# PST2 coverage experiment

## Experiment C

Use the matched training repository containing the pinned release,
`scheme_names/names.csv` and `rare_occurence_llm_augmentation/experiment_c.json`.
The launcher uses only the experimental snapshot, never the review CSVs.
It verifies the lookup, dataset and both augmentation digests. Each epoch
draws up to 5% of non-negative singleton slots from the 284 experimental
titles without replacement, plus the usual 5% from the localized dictionary.
The remaining singleton budget goes to ordinary examples. Neither extra pool
affects frequency weights. Online text edits are disabled for both.

```bash
bash run_splinter_coverage.sh --dry-run experiment_c
bash run_splinter_coverage.sh --preflight experiment_c
# On three free H100s after reviewing the sampler audit
bash run_splinter_coverage.sh --train experiment_c
```

Compare against the 180k and 200k names_v1 results on the same validation panel.
This comparison changes both dictionary language and title coverage. It cannot
isolate either effect. The paired export scripts export_eval_pair.py and
analyze_pair_extended.py specifically reproduce the earlier names_v1 comparison
with a 180k best checkpoint. For C the launcher uses audit_pst2_checkpoint.py
and analyze_pst2_checkpoint.py on the promoted weights at completion.

The new launcher runs from the same base encoder as the 40k experiment. It never
resumes the completed 40k scheduler. A fresh output directory is mandatory. The
default action is preflight. A repeated preflight needs a new RUN_TAG.

The launcher now expects the training repository's pinned
`scheme_names/names.csv` on Splinter. Localized mode draws native names
from that file only. It adds Dutch dictionary evidence and leaves Welsh
without an official name pool until a Welsh export is supplied.
Set `NAME_MODE=names_v1` to reproduce the previous English-across-tags
experiment. Use a fresh output tag for every experiment.

In localized mode, guard all three held-out splits across language tags before
adding a name. Keep the original English exclusions to compare validation
on the same panel. Review `scheme_name_audit.csv` for per-language outcomes.
The synthetic review queue is separate and is never loaded by this launcher.

```bash
bash run_splinter_coverage.sh --dry-run weighted
bash run_splinter_coverage.sh --preflight weighted
# Only when GPUs 0, 1 and 2 are free and training is authorised
tmux new-session -d -s pst2-coverage 'bash run_splinter_coverage.sh --train weighted > /home/adl38/occpast_runs/coverage_weighted.log 2>&1'
```

Run the control separately with `control` instead of `weighted`. Check space
first. Both arms have the same seed, split, learning rate, stage rules and
augmentation. Only the training frequency adjustment differs. Their actual
transition times may differ. The 40k model is a historical comparison, not a
matched control for the longer schedule.

## What changes

* 200,000 optimiser updates, 2,000 warmup steps, peak learning rate 0.00002.
  Three ranks at 170 rows each, accumulation 2 then 4 after 50,000 applied steps.
  Quota decisions never reset this scheduled batch size.
* The minimum multi-occupation share moves from 90% to 50% and then 30%.
  Require three qualifying full checks 2,000 steps apart. Stage zero uses
  detection F1 of 82%, later stages 85.5%. Retain 85% multiple and double
  recall, language checks, false-split limits and regression safeguards.
  The first stage pauses at 12,000 without stability. A pause requires review.
* The sampler counts each distinct training label once per eligible row. Use
  the rarest code per row. For 1–9, 10–49, 50–99, 100–499 and 500+ rows the
  relative priorities are 4, 3, 2, 1.5 and 1. Cap priority at 2 for multiples.
  These are priorities within each language and count, not guaranteed draw
  ratios. The audit field frequency_draws groups draws by the untruncated
  priority band. The control reports the same bins without applying weights.
* Epoch and global draw position travel with each training index. This avoids
  relying on counters inside persistent workers when a row repeats.
* Keep the constrained five-code decoder and existing flat loss. Numbered
  checkpoints every 20k. Inspect progress.html for exact match, mean language
  accuracy for languages with 50+ rows, pair accuracy and false splits. Inspect
  the per-language table even when the mean looks good.
* After completion, evaluate the best promoted inference weights. Report
  validation and the separate repository cal split in evaluation/ and
  calibration/. The logistic coefficients in calibration/candidate_calibration.csv
  apply to the top choice only. Use sigmoid(intercept + slope * top_logit).
  The cross-fitted estimates in the report measure calibration within that
  split. Do not deploy forced-first selection or change abstention automatically.
  Leave test untouched for the final comparison.

## Generating titles without introducing new data sources

Run `python build_coverage_review.py ../pst2-training-pipeline OUTPUT` locally.
No generated title enters the training release. The separate coverage audit
includes validation counts for diagnosis. The generator uses approved English
training singletons, the scheme and same-label rewrite evidence. It checks
existing English strings across splits to exclude collisions. Never use held-out
titles as prompts, positive evidence or templates.

1. Review the codes with one source family first. A translation, spelling
   variant or punctuation edit does not constitute an independent source.
   Treat hyphen variants as candidates for occasional online augmentation.
   Keep all original punctuation and never introduce a second occupation.
2. For multi-only codes, review the actual training ensemble. Extract a
   singleton only when a human can unambiguously identify its span and code.
   Keep the parent's split and family. Never split mechanically at commas.
3. Review unseen nodes against parent, siblings and scheme description. A
   category may describe an industry or residual class. A scheme name alone
   does not establish historical usage. Leave unsupported codes ungenerated.
4. For a later language-model pilot, use a fixed evidence packet per UUID.
   Supply approved training titles in the same language, scheme definition,
   nearby confusing categories and permitted transformations derived from train.
   Request at most three variants and require abstention if evidence is thin.
   Require source IDs, exact changes and a reason each preserves meaning.
   Exclude additions about rank, ownership, period, material, employer,
   domestic status or circumstances unless supported explicitly. No inherited
   modifier may change. A second reviewer should recover the same UUID blind.
5. Reject duplicates and collisions with the pipeline grouping keys across
   all splits, ambiguous labels and changed modifiers. Retain UUID, parent
   family, operator, language, provenance, approval and model version. Keep
   approved variants train-only. Start at a 5% draw ceiling as a separate arm.
   Compare against the weighted-only arm at equal steps. Measure rare-code
   recall, exact set, language mean, common-code accuracy and double recall.
   Never add candidates to validation, calibration or test.
