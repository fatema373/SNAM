# Initial temporal model

[Notebook](../../../notebooks/initial_temporal_model.ipynb)

Retrained 30–31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

The model shows some ranking signal, but it is not yet useful prediction. Across 2023–2025, logistic regression found **18 correct pairs in 300 predictions** for any pair and **3** for first-time pairs. All any-pair hits were repeats.

| Method | Any pair /300 | Precision | Recall | First-time /300 |
|---|---:|---:|---:|---:|
| Logistic regression | 18 | 6.00% | 3.51% | 3 |
| Pair memory | 15 | 5.00% | 2.92% | n/a |
| Common neighbours | 6 | 2.00% | 1.17% | 2 |
| Activity | 2 | 0.67% | 0.39% | 1 |

There are 513 eligible any-pair positives and 407 first-time positives across the three years. At the raw 0.5 cutoff the any-pair model predicts 890,712 pairs and gets 258 right, so its 99.68% accuracy is misleading.

## Method

- **Features:** 11 historical pair and company features, standardized on training samples only.
- **Training:** fixed-C logistic regression, all positives plus up to 30 uniform negatives per positive.
- **Years:** fit 1991–2019, validate 2020–2022, refit 1991–2022, test 2023–2025. Every eligible pair is scored.
- **Decision rule:** 100 predicted pairs per year.

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, pairs from one case are dependent, and companies not seen before the forecast year cannot be scored. Scores are rankings, not calibrated probabilities.

## Files

- [Metrics by year](metrics_by_year.csv)
- [Pooled test metrics](aggregate_test_metrics.csv)
- [Raw 0.5 cutoff](default_threshold_test_metrics.csv)
- [Top 100 predictions](top100_predictions.csv)
- [Coefficients](model_coefficients.csv)
- [Settings and input hash](experiment_manifest.json)
