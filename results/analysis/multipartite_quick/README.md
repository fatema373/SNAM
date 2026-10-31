# Quick multipartite experiment

[Notebook](../../../notebooks/multipartite_quick_experiment.ipynb)

Retrained 30–31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

Multipartite spectral features did not improve the top 100 for 2025. They found more pairs deeper in the list: 15 against 9 in the top 1,000 for any pair with 3-year input. This is one year and one quick comparison.

| Task and input | Company only /100 | Multipartite /100 | Company only /1000 | Multipartite /1000 |
|---|---:|---:|---:|---:|
| Any pair, 1-year input | 1 | 1 | 6 | 9 |
| First-time, 1-year input | 0 | 0 | 3 | 3 |
| Any pair, 3-year input | 3 | 2 | 9 | 15 |
| First-time, 3-year input | 1 | 1 | 5 | 9 |

## Method

- **Graph:** case, company, sector and regulation nodes, built from the 1-year or 3-year window before 2025.
- **Model:** logistic regression with spectral graph features added to the company-only baseline. This is not a trained GNN.
- **Years:** fit 2013–2022, test 2025. All 99,920,316 candidate pairs are scored against 184 positives.

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, pairs from one case are dependent, and companies not seen before the forecast year cannot be scored. Scores are rankings, not calibrated probabilities. The regulation node is a proxy because the legal-basis fields are empty, and sector codes describe cases rather than verified company industries.

## Files

- [Metrics](metrics.csv)
- [New and repeat hits](new_repeat_breakdown.csv)
- [Graph sizes](typed_graph_counts.csv)
- [Coefficients](coefficients.csv)
- [Top 100 predictions](top100_predictions.csv)
- [Settings and input hash](experiment_manifest.json)
