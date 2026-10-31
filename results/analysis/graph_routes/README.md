# Graph routes: connecting companies through sectors or regulation

[Notebook](../../../notebooks/graph_routes.ipynb)

Run on 31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

**No version passed. Opening routes through sector or regulation nodes barely changed the GNN.** Validation chose logistic regression. Across 2023–2025, every version found about 19 of 300 correct pairs.

| Any pair | Validation /300 | Test /300 (seed range) | Top 500 | Top 1000 | Difference from logistic, 95% interval | Top 100 shared with current |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 20.7 | 19.0 (19–19) | 37.7 | 52.7 | reference | 80–90 |
| GNN, current | 19.3 | 19.0 (18–20) | 39.3 | 52.3 | 0.0 (−2.3 to +2.7) | n/a |
| GNN, through sector divisions | 19.7 | 19.0 (18–20) | 39.3 | 52.3 | 0.0 (−2.3 to +2.7) | 98–100 |
| GNN, through regulation | 19.7 | 19.0 (18–20) | 39.0 | 52.3 | 0.0 (−2.3 to +2.7) | 99–100 |
| GNN, through both | 19.7 | 19.3 (19–20) | 39.7 | 52.7 | +0.3 (−2.0 to +3.0) | 98–100 |

Every top-100 pair is a repeat in every version, and none is a first-time pair. The current version matches the weighted cross-entropy GNN in [the final comparison](../what_works/README.md) on hits at 100, 500 and 1000.

## What this means

The [typed graph analysis](../typed_graph/README.md) found that real first-time pairs share a sector about six times more often than other active candidates. This experiment does not contradict that. It tested any-pair prediction, where pair features fill the top of the ranking with repeats, so sector signal has little room to change the result. A first-time model with these routes has not been tested.

Regulation adding nothing matches the analysis, which found a lift of exactly 1.

## Method

- **Routes:** inside each year, cases send messages to division or regulation nodes, which send them back to cases before cases update companies. The sector and both versions use two-digit divisions as sector nodes.
- **Fixed:** 11 pair features, three annual graphs, weighted cross-entropy with `pos_weight = 5`, hidden size 16, 25 epochs, seeds 42, 43, 44 and 4,465 parameters.
- **Years:** fit through 2019 and select on 2020–2022. Each test year then refits on all earlier years.
- **Candidates:** pairs active in the last 10 years, plus previously linked pairs. Positives outside this scope count as missed.
- **Pass rule, set before scoring:** beat logistic regression on 2023–2025 by more than case-level noise.

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, three seeds is a small sample, and pairs from one case are dependent. `pos_weight = 5` comes from the final comparison, where it scored best on the test years, so it is not an independent choice. One added step per year is a limited test of these routes, and message weights are shared across relations. Sector codes describe cases, not verified company industries.

## Files

- [Test summary](test_summary.csv)
- [Test by year](test_by_year.csv)
- [Test metrics by seed](test_metrics.csv)
- [Validation selection](validation_selection.csv)
- [Case-level intervals](bootstrap_comparisons.csv)
- [Top-100 overlap with the current GNN](top100_overlap_with_current.csv)
- [Top 100 predictions](top100_predictions.csv)
- [Frozen selection](selection_frozen.json)
- [Settings and input hashes](manifest.json)
