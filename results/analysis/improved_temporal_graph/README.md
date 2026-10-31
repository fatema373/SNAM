# Improved temporal graph model

[Notebook](../../../notebooks/improved_temporal_graph.ipynb)

Retrained 30–31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

The selected temporal GNN found **5 correct pairs in its top 100 for 2025**: 5% precision and 2.72% recall of 184 positives. All five are repeats, across five cases. That improves on the minimal GNN's 0/100, but the feature-only neural model and the logistic control also found 5, with the same five pairs, so graph layers have not shown added value.

| Method | Validation /300 | Test /100 | Recall | Test /1000 |
|---|---:|---:|---:|---:|
| Improved 1-year temporal GNN | 20 | 5 | 2.72% | 13 |
| Feature-only neural model | 21 | 5 | 2.72% | 12 |
| Logistic control | 20 | 5 | 2.72% | 13 |
| Pair memory | 22 | 3 | 1.63% | 10 |

The relational GNN found 0/300 on validation without pair features and 19/300 with them. The gain comes from those features.

## What changed

Added historical company activity, sector identities and pair-history input. Compared shared and relation-specific messages, 1-year and 3-year graph sequences, a version without pair features and mixed hard negatives. Validation selected shared messages with one annual graph (`shared_1yr`).

## Method

- History from 1990. Fit 1991–2019, select on 2020–2022, refit through 2022, test 2025.
- Hidden size 16, 25 epochs, learning rate 0.001, seed 42.
- All 99,920,316 known-company candidate pairs are scored.

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, pairs from one case are dependent, and companies not seen before the forecast year cannot be scored. Scores are rankings, not calibrated probabilities. No 2026 forecast was produced.

## Files

- [Correct pairs and case IDs](correct_predictions_2025.csv)
- [Test metrics](test_metrics.csv)
- [Benchmark comparison](benchmark_comparison.csv)
- [Validation comparisons](validation_selection.csv)
- [New and repeat hits](new_repeat_breakdown.csv)
- [Settings and input hashes](manifest.json)
