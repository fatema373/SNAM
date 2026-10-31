# Temporal-model diagnosis and follow-up

[Notebook](../../../notebooks/temporal_model_diagnostics.ipynb)

Retrained 30–31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

The checks do not point to classic overfitting as the main problem. Validation chose uniform negatives and C = 0.01 for both tasks. The any-pair model found **19/300** on 2023–2025 and the first-time model **3/300**. Half-hard negative mixtures scored 0/300 on validation, against 20/300 for uniform negatives.

| Selected model | Fit years 2018–19, top 100 each | Validation /300 | Test /300 |
|---|---:|---:|---:|
| Any pair | 14 | 20 | 19 |
| First-time | 1 | 7 | 3 |

Reviewing more pairs raises recall and lowers precision: at the validation-selected budget of 250 first-time pairs per year, the model found 9 of 407 (2.21% recall, 1.20% precision).

## Method

- **Baseline:** the initial logistic model, compared across in-sample, validation and test years.
- **Grid:** uniform or half-hard negatives, with C = 1 or C = 0.01.
- **Selection:** mean validation AP, then top-100 hits, frozen in `selection_frozen.json` before test scoring.

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, pairs from one case are dependent, and companies not seen before the forecast year cannot be scored. Scores are rankings, not calibrated probabilities. Hard negatives were tested only as this one unweighted mixture on a linear model.

## Files

- [Aggregate metrics](aggregate_metrics.csv)
- [Comparison with simple baselines](simple_baseline_comparison.csv)
- [Rank-threshold decisions](selected_decision_test_metrics.csv)
- [Fit diagnostics](sampled_fit_diagnostics.csv)
- [Validation selection](validation_selection.csv)
- [Settings and input hash](experiment_manifest.json)
