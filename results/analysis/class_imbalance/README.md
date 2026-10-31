# Class-imbalance interventions

[Notebook](../../../notebooks/class_imbalance_experiments.ipynb)

Retrained 30–31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

Validation chose **no extra class weight and a 5-year activity filter** for both tasks. The gain is small: 20 against 19 correct pairs for any pair, and no change for first-time pairs. The filter also removes positives from scope.

| Task | Scope | Top 100 /300 | Precision | Recall, all known positives | Positives kept |
|---|---|---:|---:|---:|---:|
| Any pair | 5-year filter | 20 | 6.67% | 3.90% | 63.5% |
| Any pair | All history | 19 | 6.33% | 3.70% | 100.0% |
| First-time | 5-year filter | 3 | 1.00% | 0.74% | 55.5% |
| First-time | All history | 3 | 1.00% | 0.74% | 100.0% |

Calibration fixes most of the sampled-score scale, but probabilities are still not reliable. At the validation-selected any-pair cutoff of 5%, the model predicted 852 pairs with 3.64% precision and 6.04% recall.

## Method

- **Grid:** class weights 1, 10, 30; all-history, 10-year or 5-year candidate scope.
- **Years:** fit 1991–2018, calibrate 2019, select 2020–2021, refit 1991–2021, calibrate 2022, test 2023–2025.
- **Recall:** counts positives outside the filter as missed.

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, pairs from one case are dependent, and companies not seen before the forecast year cannot be scored. Scores are rankings, not calibrated probabilities. Class weights were tested only on this linear model.

## Files

- [Baseline comparison](matched_baseline_comparison.csv)
- [All ranking results](aggregate_ranking.csv)
- [Cutoff decisions](selected_test_decisions.csv)
- [Filter coverage](selected_scope_coverage.csv)
- [Reliability summary](selected_reliability_summary.csv)
- [Frozen selection](selection_frozen.json)
- [Settings and input hash](experiment_manifest.json)
