# Historical feature-window comparison

Executable analysis: `notebooks/history_window_comparison.ipynb`.

## Observed results, 28 October 2026

The raw 0.5-cutoff accuracy is reported alongside useful recovery measures. Each task/window makes 100 ranked predictions per year, totaling 300 for 2023–2025. **These accuracy values do not establish good prediction:** the no-link baseline in the final column predicts no positive pairs at all. Mean AP averages full-universe annual AP; recall pools the same observed positives across years.

| task           |   window |   hits100 | precision100   | recall100   | mean_AP   | accuracy_cutoff_05   | accuracy_top100   | no_link_accuracy   |
|:---------------|---------:|----------:|:---------------|:------------|:----------|:---------------------|:------------------|:-------------------|
| any_occurrence |        1 |        13 | 4.333%         | 2.439%      | 0.514%    | 99.845119%           | 99.999672%        | 99.999783%         |
| any_occurrence |        3 |        18 | 6.000%         | 3.377%      | 1.007%    | 99.792293%           | 99.999676%        | 99.999783%         |
| any_occurrence |        5 |        17 | 5.667%         | 3.189%      | 1.293%    | 99.725888%           | 99.999675%        | 99.999783%         |
| any_occurrence |       10 |        20 | 6.667%         | 3.752%      | 1.218%    | 99.710878%           | 99.999677%        | 99.999783%         |
| first_time     |        1 |         2 | 0.667%         | 0.480%      | 0.032%    | 99.807546%           | 99.999710%        | 99.999830%         |
| first_time     |        3 |         2 | 0.667%         | 0.480%      | 0.168%    | 99.716817%           | 99.999710%        | 99.999830%         |
| first_time     |        5 |         5 | 1.667%         | 1.199%      | 0.138%    | 99.655670%           | 99.999712%        | 99.999830%         |
| first_time     |       10 |         5 | 1.667%         | 1.199%      | 0.108%    | 99.616772%           | 99.999712%        | 99.999830%         |

The 5- and 10-year inputs each recover 5/300 first-time predictions (recall 1.20%), compared with 2/300 for 1 or 3 years. Ten-year input recovers 20/300 repeat-inclusive predictions (recall 3.75%), compared with 13/300 for one year. **All successful repeat-inclusive predictions are previously observed pairs.** These are modest top-budget improvements, not strong first-time discovery. The best window differs by metric: three years has the highest first-time test AP, while five years has the highest repeat-inclusive test AP. Those test-favorable choices are not substituted for validation selection.

### Validation-only window selection

The windows selected by validation mean AP were **10 years for first-time** and **5 years for any occurrence**. This is recorded before test scoring. All requested windows are reported; test-favorable alternatives are not retroactively described as independently validated winners.

| task           |   window | validation_selected   |   hits100 | precision100   | recall100   | mean_AP   |
|:---------------|---------:|:----------------------|----------:|:---------------|:------------|:----------|
| any_occurrence |        1 | False                 |        14 | 4.667%         | 2.273%      | 1.315%    |
| any_occurrence |        3 | False                 |        20 | 6.667%         | 3.247%      | 1.852%    |
| any_occurrence |        5 | True                  |        23 | 7.667%         | 3.734%      | 2.355%    |
| any_occurrence |       10 | False                 |        23 | 7.667%         | 3.734%      | 2.123%    |
| first_time     |        1 | False                 |         7 | 2.333%         | 1.580%      | 0.468%    |
| first_time     |        3 | False                 |         9 | 3.000%         | 2.032%      | 0.327%    |
| first_time     |        5 | False                 |         9 | 3.000%         | 2.032%      | 0.413%    |
| first_time     |       10 | True                  |        10 | 3.333%         | 2.257%      | 0.557%    |

### Activity information available within each window

| task           |   window |   positives |   both_active |   both_active_share |
|:---------------|---------:|------------:|--------------:|--------------------:|
| any_occurrence |        1 |         533 |           140 |              0.2627 |
| any_occurrence |        3 |         533 |           257 |              0.4822 |
| any_occurrence |        5 |         533 |           346 |              0.6492 |
| any_occurrence |       10 |         533 |           420 |              0.788  |
| first_time     |        1 |         417 |            82 |              0.1966 |
| first_time     |        3 |         417 |           160 |              0.3837 |
| first_time     |        5 |         417 |           236 |              0.5659 |
| first_time     |       10 |         417 |           305 |              0.7314 |

This diagnostic does not remove inactive endpoints or impose a recall ceiling. A short window leaves more companies indistinguishable on empty activity features.

### New versus recurring successful predictions

| task           |   window | previously_linked   |   predictions |   hits |
|:---------------|---------:|:--------------------|--------------:|-------:|
| any_occurrence |        1 | False               |             3 |      0 |
| any_occurrence |        1 | True                |           297 |     13 |
| any_occurrence |        3 | True                |           300 |     18 |
| any_occurrence |        5 | True                |           300 |     17 |
| any_occurrence |       10 | True                |           300 |     20 |
| first_time     |        1 | False               |           300 |      2 |
| first_time     |        3 | False               |           300 |      2 |
| first_time     |        5 | False               |           300 |      5 |
| first_time     |       10 | False               |           300 |      5 |

A longer input window is not the same as adding training target years: all four models are fitted on the same chronological target examples, with the same negative pair identities and fixed hyperparameters. Only their reconstructed predictive history changes. Candidate endpoints and the all-history definition of first-time remain fixed. Participants with no appearances inside the window are included with empty window histories.

The old logistic model already used all prior years, and the earlier paper model used ten-year weighted graphs. This experiment therefore measures controlled shorter lookbacks rather than correcting an earlier one-year-only input assumption. The data are unchanged; there is no independent generalization claim from these reused test outcomes.


## Exact protocol

- Prediction horizon: the next single calendar year; feature lookbacks: 1, 3, 5, 10 years.
- Example for a 2025 forecast: input cases from 2024; 2022–2024; 2020–2024; or 2015–2024 respectively.
- Development training targets: 1991–2019; validation: 2020–2022; final training: 1991–2022; test: 2023–2025. Partial 2026 excluded.
- Eleven historical graph/activity features; fixed logistic C=1 first-time and C=0.01 repeat-inclusive, selected in earlier work. Same target examples and sampled pair identities for every lookback; all positives plus up to 30 negatives per positive in fitting.
- Window-specific counts, degrees, paths and recency. Inactive endpoints: zero counts, gap W+1. Recent-count feature covers min(5,W) years. Earlier snapshots use only available data since 1990.
- All historically known company pairs are evaluated. First-time excludes pairs seen in any earlier year, even outside the input window. These history-based eligibility checks are separate from predictive features.
- Raw logistic scores are not calibrated population probabilities. The 0.5 cutoff supplies a conventional classification accuracy; annual top100 supplies an explicit alternative decision rule. Precision/recall/AP and the no-link accuracy expose imbalance.
- The same cohorts have been reused in previous experiments. Report all four comparisons as exploratory; no significance or future-performance claim.

## Outputs and verification

`metrics_by_year.csv` includes 48 task/year/window comparisons. `aggregate_metrics.csv` includes pooled top100 precision/recall, mean annual AP/AUC, and both explicitly defined accuracy rules with confusion counts at 0.5. `top100_predictions.csv` supports hit-count verification; `new_repeat_breakdown.csv` separates known relationships. `positive_activity_coverage.csv` measures, without filtering, how many eligible positives have two window-active endpoints. `selection_before_test.json` freezes validation selection. `experiment_manifest.json` records dates, features, input hashes and package versions. `history_window_precision.png` compares ranking precision.

Notebook checks cover window boundaries, future invariance, forgotten-link exclusions, full-history feature equivalence, exact streaming metrics, all candidate/positive denominators, prediction hit counts and unchanged cleaned-data hashes. Independent verification also compared metrics against scikit-learn on 100 tied-score samples, checked four exact lookback boundaries and matched the original training-sample counts. Seven existing parser/feasibility regression tests passed.

No source-cleaning scripts, raw cases or cleaned datasets were modified by this experiment. Entity-resolution, partial-year, case-date and public-availability limitations remain as documented in the earlier notebooks.
