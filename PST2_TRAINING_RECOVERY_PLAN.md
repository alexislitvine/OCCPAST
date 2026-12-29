# PST2 training recovery and gate-controlled sampling

Proposed implementation for OCCPAST at `59ba7cf` on Splinter. This is a plan for the next run. All thresholds below are pilot settings to check against the first full evaluations.

## What to recover

The November run enforced 90% multiple occupations until step 20,000 and then returned to language-balanced sampling. Its accumulation changed separately at 50,000 and 75,000 updates (1 → 2 → 4). The older gate switch could change accumulation and learning rate. It never controlled the quota. The proposal below ties the quota to measured performance for the first time.

The December run failed at its first panel evaluation at step 1,000. It left no resumable checkpoint. Its fixed 90% minimum would have persisted for all 40,000 updates, even in the final natural phase. Start fresh in a new output directory using the same approved repository release, split fingerprint, lookup hash, CANINE initialization, clean augmentation, seed 42, five-code limit and three H100s. Keep the November weights out of this run. They use a different scheme and label space.

## 1. Repair validation and recovery first

**Target files** — `finetune.py`, `histocc/seq2seq_mixer_engine.py`, `histocc/evaluation_runner.py` and `histocc/dataloader.py`.

- Fix the `panel.record_ids` access in `evaluate()`. The panel exposes `row_ids` and `indices`. Build a small validation loader from the selected indices before distributed sharding. Preserve formatter and label-map access through the parent dataset. Keep `row_ids` for checking membership and record the panel fingerprint. Reject missing or mismatched identities. Never silently widen a panel to the full split.
- Use an unshuffled distributed sampler on the panel subset and check its world size before summing across ranks. Each rank gets 86 positions for a 256-row panel. Mask the two padded copies, combine that mask with the collator's validity mask, and use the same selected rows in every metric. Assert global counts and membership after reduction. Avoid rank-dependent calls through the distributed model wrapper when an entire batch is masked. Use the synchronized underlying model in evaluation mode and have every rank join the same reductions, even for zero local support. Keep the training caller's existing `run_probe=False`, propagate validation errors to all ranks before collectives and restore training mode on success and failure.
- Map the collator's `disposition` field explicitly to evaluation semantics (including `valid` → `eligible`). Keep screened, invalid and missing predictions visible in end-to-end counts. Ensure validation labels cannot influence decoding. Confirm exactly 256 panel rows and 35,448 full rows for this release, with no padded duplicates. A panel can flag trouble but cannot change the quota or select the best checkpoint.
- Keep numbered files at 20k and 40k. Add a rolling atomic `last.bin` immediately before the first evaluation and at every full evaluation, plus one replaceable `pre_transition.bin`. Record pending evaluation and decision state so recovery retries an interrupted evaluation before consuming another training batch. Retain the best-model selection rules separately. Capture the epoch length once for progress and ETA because the sampler length shrinks as work is queued.

**Acceptance** — A short three-rank run with evaluation intervals temporarily shortened must finish a panel, a full pass, a checkpoint write and a resume. Compare row identities, counts and scores on the same weights with one rank. Include uneven shards and empty local slices. Schedule-only preflight cannot exercise this failure.

## 2. Measure whether the second occupation is actually learnt

**Target files** — `histocc/eval_metrics.py`, `histocc/evaluation_runner.py` and the evaluation logger in `histocc/seq2seq_mixer_engine.py`.

Use free decoding with the same constraints as inference on the unmodified validation split. Do a panel check every 1,000 successful optimizer updates and a full check every 2,000, replacing the panel when they coincide. Time the first full pass. Keep test and calibration data out of all decisions.

| Distinct reference codes | Validation rows in this release | What to measure |
| --- | ---: | --- |
| 1 | 30,226 | False extra occupations and exact accuracy on singles |
| 2 | 4,646 | Fraction yielding ≥2 distinct valid codes and fraction recovering exactly the right pair |
| 3–5 | 576 | Full set recovery and missed codes by true count |
| All 2–5 | 5,222 | Multiple detection precision, recall and F1, code recall and exact set accuracy |

Reduce raw counts across ranks before computing ratios. For detection, a positive means at least two **distinct** valid PST2 occupations. A true multiple sent for review, rejected, or decoded as a single is a miss for the end-to-end gate. Keep zero-occupation inputs in a separate rejection audit. Use the existing `_SliceCounters` where its eligible denominator matches, adding end-to-end counts where needed. Report recall of the correct codes alongside detection so adding an arbitrary second code cannot unlock a transition.

Log support, flat-head exact accuracy from the actual linear logits, free-decoded exact set accuracy, teacher-forced sequence accuracy, detection metrics and exact-pair recovery per language and overall. Keep units consistent internally (0–1) and label percentages in the HTML report. The legacy `flat_acc` can be derived from sequence output. Do not use it as the flat head score. Show unsupported ratios as unavailable. Welsh currently has three validation rows and zero multiples. Its gate performance is unknown.

## 3. Introduce an explicit quota controller

Add a small, deterministic controller in `histocc/quota_schedule.py`. It consumes one complete full-validation result per successful evaluation step and returns a decision with reasons. Add `--quota-schedule-mode fixed|gate_staged` to `finetune.py`. Preserve the fixed mode's existing checks and explicitly opt the Splinter pilot into staged mode. Disable conflicting legacy quota, final-natural and late-phase triggers in staged mode. Require free decoding and a full evaluation interval divisible by the evaluation interval.

| Stage | Minimum multiple share | Minimum out of 170 per GPU | Decision |
| --- | ---: | ---: | --- |
| Learn to emit a second code | 90% | 153 | Advance after three consecutive qualifying full passes. Earliest decision at 6k. |
| Rebalance towards singles | 50% | 85 | Stay for at least 6k successful updates and three new qualifying full passes. Tighten the false multiple limit to 4%. |
| Consolidate | 20% | 34 | Hold through the pilot, with continued regression checks. Compare a natural finish separately if recovery holds. |

All criteria below must hold on the same three full passes in the current stage. Start a new window after any stage or accumulation change. A missing or non-finite required metric blocks advancement. Duplicate steps cannot count twice.

- Multiple detection F1 ≥ 0.88 on each pass, with a maximum spread of 0.025 and a decline of at most 0.01 from first to last.
- Detection recall ≥ 0.85 on both genuine doubles and all multiples. At most 6% of genuine singles receive extra occupations in the first stage.
- Correct-code recall on multiples ≥ 0.40. Exact-pair recovery must clear a pilot floor of 0.10 and stay within 0.03 of its best value in the current stage. Record how often the model emits exactly one code for genuine doubles.
- Detection recall ≥ 0.75 in every language with at least 50 multiple rows. Display smaller groups with sample counts and inspect separately. Use the same validation pool every time.

**If stability never arrives**, checkpoint and pause at 12k updates in the initial stage. Report the failed criteria and affected languages. A high false-positive rate combined with good recall suggests trying a separate 50% calibration branch from the saved checkpoint. Poor recall calls for inspecting second-code supervision, stop decisions and label coverage first. Do not automatically reduce the quota on timeout.

**If quality falls after a change**, freeze further advances immediately on a detection recall drop over 5 percentage points for doubles or all multiples, a drop over 3 points in exact-pair accuracy, multiple-set accuracy or multi-code recall, or a supported language falling below its floor. Compare with the last full pass before the change. If confirmed twice, checkpoint and pause for recovery from the preceding snapshot. Keep a record of the unsuccessful branch. Prevent regression checkpoints from replacing the best model. A model that always emits one code or always emits two must fail these checks.

## 4. Coordinate sampling, optimizer updates and restarts

**Target files** — `finetune.py`, `histocc/samplers.py`, `histocc/seq2seq_mixer_engine.py`, `run_splinter_pst2_v2.sh` and the example Slurm launcher.

1. Replace the hard-coded minimum in staged mode with one authoritative active floor shared by CLI validation, sampler configuration, plan generation, per-rank and global quota audits, and exposure estimates. Preflight all candidate stages under the existing language, family, negative and source constraints. Use the actual microbatch size for partial batches. Log realized shares, repeats, unique families, and failed caps. Retain pre-tokenization sampling and reject silent fallback to legacy replacement.
2. Rank 0 decides after global reductions and broadcasts the pending change to all ranks. Apply it at the next epoch boundary with no pending gradients and a fresh sampler plan. This avoids mixing prefetched batches from different stages. Log both the decision step and first effective step. Save the prior state before mutating the sampler. Reset stage-specific audit minima and retain history. Derive plan seeds deterministically from the run seed, stage and epoch.
3. Save a versioned controller state in every resumable checkpoint. Include thresholds, history, stage, quota, pending action, next evaluation, transition reference metrics, regression streak, applied update count, accumulation, learning-rate state, sampler seed, epoch and **consumed** batch position. The current sampler cursor advances when workers prefetch. Replace its saved value with the trainer's committed position and restore it before creating the iterator. Preserve optimizer, scaler, scheduler, per-rank RNG and data fingerprint. Reject incompatible resume settings or require a new run. Resume must apply a pending change exactly once.
4. Count only successful optimizer updates towards the schedule. Keep the current skipped-update protection and log attempted versus applied steps, scaler changes and consecutive skips. Save diagnostics and stop after 50 consecutive skips. Verify that the optimizer is advancing after a resume. The November checkpoint's optimizer counters lagged far behind the displayed step count.
5. Keep the first staged pilot at accumulation 2 (3 × 170 × 2 = 1,020) with the existing learning-rate schedule. In a second branch from the same 50% transition, wait one successful full evaluation cycle after the drop, then try accumulation 4 (2,040). Evaluate a 0.7 learning-rate multiplier separately if needed. Never change quota and accumulation at the same boundary. Compare at equal examples seen, with learning-rate progress aligned to that budget. Keep 40k as a ceiling for the first pilot.

## 5. Verify the change on Splinter

1. **Regression checks.** Extend `tests/test_eval_metrics_c.py`, `tests/test_training_engine_e.py`, `tests/test_augmentation_and_sampling_d_n3.py` and `tests/test_finetune_args.py`. Cover stable and unstable windows, partial batches, missing support, single-only collapse, spurious extra codes, false progress after skipped updates and incompatible resume. Keep existing fixed-mode quota tests.
2. **Three-GPU rehearsal.** Use the real panel and validation paths on the pinned release. In a separate short diagnostic run, force a transition using scripted decisions. Check the first batch after the boundary, audit all three ranks with persistent workers and compare the next consumed row IDs after a restart against uninterrupted execution. Repeat immediately before and after a transition. Exclude scripted decisions from production.
3. **Matched pilot.** Fork from the same pre-transition checkpoint with identical data and optimizer state. Continue one control at 90% and let the other follow the gate. Compare at matched examples through at least two full evaluations after each change. Stop the control once it provides the comparison. Use a fresh output directory for each branch and budget storage for the retained files and an atomic write.
4. **Decision.** Prefer the staged schedule if singleton exact accuracy improves or false multiples fall, overall end-to-end exact set accuracy holds or improves, and double detection, exact-pair recovery, multi-code recall and supported languages remain within the regression limits above. Examine paired differences by source family so translations of the same string do not count as independent evidence. Use a held-out test evaluation only after choosing the schedule.
5. **Progress report.** Save one structured record per evaluation with run and split identity, panel/full flag, optimizer and micro steps, realized quota, next action and reasons, learning rate, accumulation, denominators and metrics. Refresh a local HTML report from those records. Mark decisions and effective transitions on the chart. Never mix panel and full scores into a single trend.

**Illustrative exposure.** If the first 8k updates use 90%, the next 8k use 50% and the final 24k use 20%, an effective batch of 1,020 would give about 16.32 million multiple draws versus 36.72 million at fixed 90%. That is about 56% fewer multiple draws at the same nominal 40.8 million total draws. Actual transitions depend on validation. Report observed counts, including partial windows, and compare unique-family coverage alongside averages.
