# Historical sector pruning implementation plan

> **For agentic workers:** Execute inline with superpowers:executing-plans and test-driven-development.

**Goal:** Train and evaluate candidate filters based on past sector similarity across 1, 3, 5 and 10 years.

**Architecture:** One reproducible Python experiment, a small notebook entry point, saved ranking models and CSV diagnostics. Use the existing 11 historical pair features plus sector overlap features with logistic regression (C=.01), fitted separately within each retained population. Preserve the full eligible positive denominator when measuring recall.

**Tech Stack:** Existing locked Python environment, pandas, SciPy, scikit-learn, matplotlib.

**Spec:** User requests historical similar-sector pruning, suggested additional filters, model training, and comparison of 1/3/5/10-year histories. Routine implementation choices below are the assistant's decisions.

## Global constraints

- Do not modify existing datasets, notebooks, weights, or unrelated pending changes.
- All historically known endpoints remain eligible; next-year shared-case participation includes repeats.
- Feature and filter lookbacks are [Y-W,Y); no target-year sector information.
- Train targets 1991–2019, validate 2020–2022, refit through 2022, exploratory evaluation 2023–2025. Exclude partial 2026.
- Compare no filter, shared section, shared division, shared class, division Jaccard >=.25, division OR missing division profile, division OR any historical repeat.
- Missing profiles have zero similarity; the explicit fallback filter retains them.
- All-history repeat status remains independent of window history.
- All positives retained by a filter plus up to 20 uniformly sampled retained negatives per positive; seed 42. Record actual sample sizes. Scores are uncalibrated rankings.
- Select filtered and unrestricted configurations separately by validation hits@100, then hits@1000, then retained positives, then smaller candidate counts; freeze before evaluation.
- Exact streaming candidate counts and top rankings; report filter coverage, candidate reduction, precision and overall recall at 100/500/1000, new/repeat hits and known-endpoint coverage. No claim of untouched test data.

## Review focus

- Window boundaries and future sectors must not affect historical profiles.
- Ancestor deduplication must not inflate overlap; missing and empty profiles must remain finite.
- Repeat fallback must retain links outside the lookback.
- Sampling must exclude target positives and obey each filter without hanging on tiny populations.
- Empty candidate sets must produce zero predictions and retain the full positive denominator.

### Task 1: Historical profiles, masks and samples

**Files:** Create `src/sector_pruning.py`, `tests/test_sector_pruning.py`.

**Interfaces:** `sector_snapshot(cases, names, year, window)`, `sector_features(profile, keys)`, `filter_masks(profile, keys, historical_keys)`, `sample_training(base, profile, ratio=20, seed=42)`.

- [x] Write and run failing fixture tests for boundaries, deduplication, unknown profiles, repeat fallback, and exact sampling on tiny populations.
- [x] Implement sparse profiles and vectorized sector comparisons; run tests.

### Task 2: Training and full-population evaluation

**Files:** Extend `src/sector_pruning.py`; create `notebooks/sector_pruning_experiment.ipynb` and `results/analysis/sector_pruning/` outputs.

**Interfaces:** `run_experiment()` consumes canonical case and incidence Parquet tables; produces models, manifest, frozen selection, yearly metrics and ranked predictions.

- [x] Test full-population recall and exclusion of pruned pairs with a hand-computed tiny fixture.
- [x] Implement training, deterministic streaming ranking, validation selection and refitting.
- [x] Run all 28 window/filter combinations on validation and evaluation years.
- [x] Reconcile candidates and positives with canonical feasibility tables; replay prediction counts and source hashes.

### Task 3: Report and verify

- [x] Save comparison figures, a readable results report, and executed notebook.
- [x] Run the complete repository test suite and an independent output reconciliation.
- [x] Record completion and limitations below.

## Execution ledger

- User authorized model training and filter comparisons; proceeding inline without an additional approval exchange.
- Reuse current checkout; existing pending sector-retraining work is left untouched. New experiment files are separate.

- Completed 28 development and 28 refitted ranking models; 168 full-population year/configuration evaluations and 168,000 exported ranked pairs.
- Ruling: strict filters may have fewer negatives than the target quota; use exact sparse candidate enumeration after bounded rejection sampling. Regression test reproduced the missing-negative case and now passes.
- Validation selected five-year shared division and five-year unrestricted controls. Choices were saved before test scoring.
- All 42 repository tests pass. Independent report checks reconcile denominators, positive coverage, input hashes, selection and all 56 model scoring conversions. A fresh reviewer independently checked exported observed/repeat labels and ranking order for all 168,000 pairs; no blocking findings.
- The notebook was executed in-process with IPython and saved with real outputs; local kernel socket creation was unavailable in this environment.
- No measured inference speedup is claimed: this controlled experiment scores the full pool before masking.
- Interpretation: selected filter yields 22 versus 18 pooled top300 hits, ties at 4/100 in 2025, and retains 43.47% of eligible positives pooled. Five-year Jaccard finds two first-time pairs in 2025 but was not the selected winner.
