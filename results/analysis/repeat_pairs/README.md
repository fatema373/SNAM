# Repeat pairs only

[Notebook](../../../notebooks/repeat_pairs.ipynb)

Run on 31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

**Among pairs that have already shared a case, logistic regression trained on those pairs finds 21 of 300, with 7.0% precision and 19.8% recall.** Validation chose this model. Random picks on these candidates would have 0.17% precision, so that is about 41 times the base rate.

| 2023–2025 | Top 100 /300 | Precision | Recall | Top 1000 recall | AP | ROC-AUC | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic, repeat pairs | 21 | 7.0% | 19.8% | 51.9% | 0.066 | 0.908 | 0.031 |
| Logistic, all pairs | 19 | 6.3% | 17.9% | 46.2% | 0.050 | 0.838 | 0.027 |
| Pair memory | 15 | 5.0% | 14.2% | 34.9% | 0.063 | 0.870 | 0.036 |
| Trees, repeat pairs | 15 | 5.0% | 14.2% | 48.1% | 0.051 | 0.898 | 0.024 |

Smaller review lists have higher precision. For the selected model:

| Pairs reviewed per year | Correct, 3 years | Precision | Recall |
|---:|---:|---:|---:|
| 10 | 6 | 20.0% | 5.7% |
| 25 | 9 | 12.0% | 8.5% |
| 50 | 15 | 10.0% | 14.2% |
| 100 | 21 | 7.0% | 19.8% |
| 500 | 43 | 2.9% | 40.6% |
| 1000 | 55 | 1.8% | 51.9% |

There are 106 real repeat pairs among 61,820 candidate pair-years. The task is much easier mainly because the candidate list is far smaller and recall has a smaller denominator: the correct count rose only from 19 to 21.

## Method

- **Candidates:** every previously linked pair, with no sampling.
- **Features:** the same 11 historical features.
- **Training:** the repeat models use every previously linked pair from target years 1993 onward. Logistic on all pairs uses the existing sampled training set.
- **Years:** fit through 2019 and choose on 2020–2022 by top-100 hits, then AP. Each test year refits on all earlier years.

## Limits

These models cannot find new partnerships, which are 407 of the 513 known-company pairs in these years, and companies never seen before remain out of reach. The evaluation years were used in earlier experiments, models were chosen among four, and pairs from one case are dependent. No confidence interval was calculated for the differences. The results use one seed.

## Files

- [Test summary](test_summary.csv)
- [Test by year](test_by_year.csv)
- [Validation metrics](validation_metrics.csv)
- [Validation selection](validation_selection.csv)
- [Frozen selection](selection_frozen.json)
- [Settings and input hashes](manifest.json)
