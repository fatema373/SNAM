# What works: final comparison

[Notebook](../../../notebooks/what_works.ipynb)

Retrained 30–31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

**No model beat logistic regression, which found 19 of 300 on 2023–2025.** The GNN trained with weighted cross-entropy tied it. Validation chose the feature-only neural model (25.3/300), but it fell to 15.3/300 on the test years, so a good validation score did not transfer. All case-level intervals against logistic regression for the GNNs and the feature-only model include zero.

| Any pair | Validation /300 | Test /300 (seed range) | Top 500 | Top 1000 | Difference from logistic, 95% interval |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 20.7 | 19.0 (19–19) | 37.7 | 52.7 | reference |
| GNN, weighted cross-entropy | 19.3 | 19.0 (18–20) | 39.3 | 52.3 | +0.0 (-2.3 to +2.7) |
| GNN, cross-entropy | 20.7 | 17.7 (16–19) | 38.7 | 50.7 | -1.3 (-5.0 to +2.0) |
| GNN, focal loss | 21.3 | 16.7 (15–19) | 37.7 | 49.0 | -2.3 (-6.7 to +1.7) |
| Feature-only neural model | 25.3 | 15.3 (14–16) | 38.3 | 48.7 | -3.7 (-8.3 to +0.7) |
| Pair memory | 22.0 | 15.0 (15–15) | 26.0 | 37.0 | -4.0 (-10.0 to +1.0) |
| Trees, more features | 12.7 | 13.7 (12–16) | 41.0 | 54.3 | -5.3 (-11.7 to +0.5) |
| Trees, same features | 16.3 | 11.3 (10–13) | 37.0 | 50.0 | -7.7 (-15.3 to -0.5) |
| Trees, more features, hard negatives | 0.0 | 1.0 (1–1) | 3.7 | 5.7 | -18.0 (-26.0 to -10.8) |

**Focal or weighted cross-entropy on the GNN:** there is no reliable winner. On the test years the order is weighted (19.0), plain (17.7), focal (16.7), but on validation it reverses: focal (21.3), plain (20.7), weighted (19.3). Their seed ranges overlap.

**First-time pairs remain the hard problem.**

| First-time | Validation /300 | Test /300 | Top 500 | Top 1000 |
|---|---:|---:|---:|---:|
| Logistic regression | 7.0 | 3.0 | 12.0 | 17.3 |
| Trees, more features | 8.3 | 3.3 | 12.3 | 17.3 |
| Trees, more features, hard negatives | 2.7 | 0.3 | 3.3 | 3.3 |
| Resource allocation | 0.0 | 0.0 | 0.0 | 3.0 |

## Method

- **Pass rule, set before scoring:** beat logistic regression on 2023–2025 by more than case-level noise, or find first-time pairs well above chance.
- **Models:** logistic regression, gradient-boosted trees on the 11 features or 25 richer features, trees with harder negatives, the `shared_3yr` temporal GNN with three losses, a feature-only neural model and two no-training references.
- **Candidates:** pairs active in the last 10 years, plus previously linked pairs for any-pair prediction. Positives outside this scope count as missed.
- **Years:** fit through 2019 and select on 2020–2022 by top-100, top-500, then top-1000 hits. Each test year then refits on all earlier years, so 2023 and 2024 outcomes help predict 2025.
- **Seeds:** 42, 43, 44, with 20 negatives per positive. Neural models use hidden size 16 and 25 epochs. Weighted cross-entropy uses `pos_weight = 5`.
- **Intervals:** whole cases are resampled, because pairs from one case are dependent.

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, pairs from one case are dependent, and companies not seen before the forecast year cannot be scored. Scores are rankings, not calibrated probabilities. Three seeds is a small sample. `logistic_base_fixed2022` and `tree_rich_fixed2022` are frozen at 2022 to show what the yearly refit is worth: logistic regression stays at 19 either way.

## Files

- [Test summary](test_summary.csv)
- [Test by year](test_by_year.csv)
- [Test metrics by seed](test_metrics.csv)
- [Validation selection](validation_selection.csv)
- [Case-level intervals](bootstrap_vs_logistic.csv)
- [Top 100 predictions](top100_predictions.csv)
- [Frozen selection](selection_frozen.json)
- [Settings and input hashes](manifest.json)
