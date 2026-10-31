# Repeat pairs: a wide search

[Notebook](../../../notebooks/repeat_search.ipynb)

Run on 31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

**Across 110 options, nothing reliably beat the simple baseline.** Validation chose boosted trees with pair features, which found 19 of 300 on 2023–2025, against 21 for the baseline logistic model on the 11 existing features. The difference is −2.0, with a 95% case-level interval from −9.0 to +5.5.

| 2023–2025, repeat pairs | Top 10 /30 | Top 100 /300 | Precision | Recall | Top 1000 recall | AP | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: logistic, 11 features | 6 | 21 | 7.0% | 19.8% | 51.9% | 0.066 | 0.908 |
| **Frozen choice:** trees + pair features | 5 | 19 | 6.3% | 17.9% | 45.3% | 0.055 | 0.900 |
| Pair memory | 6 | 15 | 5.0% | 14.2% | 34.9% | 0.063 | 0.870 |

The highest test scores among the other options, none chosen by validation:

| Option | Top 10 /30 | Top 100 /300 | AP |
|---|---:|---:|---:|
| Small trees + network features | 5 | 24 | 0.074 |
| Small trees + company features | 6 | 24 | 0.060 |
| Small trees, all features | 9 | 22 | 0.079 |

These are not promoted. With 110 options, some will score well on the test years by chance, and the option that won on validation did not hold up.

## Feature groups

Top-100 hits on the test years, across all options using each group:

| Features added to the 11 | Mean /300 | Best /300 | Mean AP |
|---|---:|---:|---:|
| None | 19.4 | 23 | 0.062 |
| Pair history detail | 19.9 | 21 | 0.058 |
| Company activity and return rate | 19.5 | 24 | 0.058 |
| Recent partners and Adamic–Adar | 20.5 | 24 | 0.063 |
| Sector similarity | 19.5 | 22 | 0.061 |
| JV flag from earlier cases | 19.6 | 22 | 0.060 |
| All of them | 18.8 | 22 | 0.063 |

No group stands out. The JV flag adds about 0.2 hits on average.

## Method

- **Options:** 9 models (logistic with 4 settings, boosted trees with 3, random forest, extra trees), 7 feature sets, all years or the last 10 years, pair memory and 3 rank ensembles. Random forest and extra trees use only the base and full feature sets.
- **Selection:** fit through 2019 and freeze one option on 2020–2022 by top-100 hits, then AP. Each test year refits on all earlier years.
- **Leakage:** features use only earlier cases. Titles are reduced to a JV flag from earlier cases, with no names and no target-year title. The notebook removes all later cases and confirms the features for 2023 do not change.
- **Baseline:** the notebook checks that it reproduces 21 of 300.

## Limits

The evaluation years were used in earlier experiments, the results use one seed, and pairs from one case are dependent. Hyperparameters were a small fixed grid, not an exhaustive search. Company data, documents and ownership records were not tested.

## Files

- [Test summary, all options](test_summary.csv)
- [Test by year](test_by_year.csv)
- [Validation metrics](validation_metrics.csv)
- [Validation selection](validation_selection.csv)
- [Feature group summary](feature_group_summary.csv)
- [Frozen selection](selection_frozen.json)
- [Settings and input hashes](manifest.json)
