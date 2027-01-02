# PST2 dictionary and rare-title experiments

## Dictionary experiment

This version of the coverage launcher enables `--scheme-names` for both
arms. Its default suffix is `names_v1`. The frozen base CSV remains unchanged.
The run directory contains the combined `data_train_names.csv`, an audit of all
UUID–language decisions in `scheme_name_audit.csv`, the scoring subset
`data_val_non_scheme.csv` and the normalised dictionary in
`scheme_exclusions.json`. These files are specific to this run.

The repository has a single name per code. The model sees that English spelling
under each of the 12 training language tags. This is a dictionary exercise, not
a translation. The sampler rotates the new names through 5% of singleton slots.
The share of all draws is therefore about 0.5%, 2.5% and 3.5% at the three
quota stages. Dictionary rows do not receive historical augmentation or change
the frequency weights computed on the original training split.

For validation and calibration remove every exact scheme name after the
normalisation in `histocc.scheme_names.name_key`, regardless of language.
Apply the same exclusion when scoring test or comparing other checkpoints.
Do not report dictionary recall as evidence of generalisation. There are 294
such validation strings, 118 calibration strings and 256 test strings in the
current release. The 40k comparison on the remaining 35,154 validation strings
is 57.72% free exact, 58.88% single, 51.07% multiple and 38.30% flat exact.

The network cannot guarantee that every dictionary input is predicted correctly.
If an application requires deterministic lookup, resolve only unambiguous
whole-title matches with a unique UUID and no conflict in that language. Never
use a partial match or discard punctuation to force a result.

## Offline model-assisted variants

From OCCPAST, start with an empty destination. The scripts never call a model
provider, import generated strings into training or edit the release.

```bash
python pst2_titles.py prepare ../pst2-training-pipeline /tmp/title-review --limit 20
python pst2_titles.py screen /tmp/title-review /tmp/generator-replies.jsonl
python pst2_titles.py review /tmp/title-review /tmp/verifier-replies.jsonl
```

Omit the limit for all eligible English leaf codes with 1–99 training rows.
The source must be an approved core singleton without rollup or synthetic
combination. Each prompt includes up to five independent source families.
Scheme names, descriptions and neighbouring categories come from the same
repository. The manifest records input hashes. Held-out text enters only the
collision list. Keep files marked private local and never give them to a model.

1. Run the messages in `generate.jsonl` separately through the selected model.
   Preserve the request ID. Save one response per request with fields
   `id`, `model` and `candidates`. The last is a list of at most three
   objects containing `source_id`, `text` and `rationale`. Use an empty
   list for abstention. Use a fresh directory for another batch.
2. Screen responses. The script checks source IDs, vocabulary, punctuation,
   combined occupations, selected modifiers, length and collisions. It blocks
   even case, space or punctuation variants of existing strings. The code
   cannot establish historical usage or semantic equivalence.
3. Give a different model only the messages in `verify.jsonl`. It must choose
   a letter or NONE from the title and shuffled definitions. Store `id`,
   `model`, `choice` and `rationale`. Use trustworthy model identifiers.
   The script compares those identifiers but cannot authenticate a model.
4. Only matching decisions reach `human_review.jsonl`. Review the title,
   historical plausibility, UUID, modifiers, parent family and split. Even a
   model agreement is pending. Do not present generated wording as a transcription.
   Any future import must preserve lineage, original family and train-only status,
   pass the training repo's normal approval and leakage checks, and be evaluated
   in a separate experiment.
