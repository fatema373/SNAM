# Historical feature windows

[Notebook](../../../notebooks/history_window_comparison.ipynb)

Retrained 30–31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

Longer history helps modestly. Validation chose 5 years for any pair and 10 years for first-time pairs, before test scoring. Every any-pair hit is a repeat.

| Correct /300, 2023–2025 | 1 year | 3 years | 5 years | 10 years |
|---|---:|---:|---:|---:|
| Any pair | 12 | 18 | 16 | 20 |
| First-time | 2 | 3 | 5 | 5 |

The 10-year any-pair input scored best on the test years, but it was not the validation choice, so it is not promoted.

## Method

- **Inputs:** features built from the last 1, 3, 5 or 10 years. Candidates and the first-time definition still use all history.
- **Years:** fit 1991–2019, validate 2020–2022, refit 1991–2022, test 2023–2025.
- **Fixed settings:** C = 1 for first-time and C = 0.01 for any pair; same target examples and negatives for every window.

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, pairs from one case are dependent, and companies not seen before the forecast year cannot be scored. Scores are rankings, not calibrated probabilities. The differences are small counts.

## Files

- [Aggregate metrics](aggregate_metrics.csv)
- [Metrics by year](metrics_by_year.csv)
- [Validation metrics](validation_metrics.csv)
- [New and repeat hits](new_repeat_breakdown.csv)
- [Activity coverage](positive_activity_coverage.csv)
- [Frozen selection](selection_before_test.json)
- [Settings and input hash](experiment_manifest.json)
