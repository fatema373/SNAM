# Paper-based temporal models

[Notebook](../../../notebooks/paper_based_temporal_models.ipynb)

Retrained 30–31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

None of the selected methods beat the logistic baseline. Validation chose time-weighted Katz for any pair and sector-aware logistic for first-time pairs. Katz scored 30/300 on validation but **13/300** on 2023–2025, below the baseline's 19. Sector-aware logistic matched the first-time baseline at **3/300**.

| Method | Any pair, validation /300 | Any pair, test /300 | First-time, test /300 |
|---|---:|---:|---:|
| Time-weighted Katz | 30 | 13 | 0 |
| Truncated SVD | 26 | 13 | 0 |
| Decayed memory | 25 | 15 | 0 |
| Resource allocation | 18 | 12 | 0 |
| Local path | 6 | 6 | 2 |
| Sector cosine | 0 | 0 | 0 |
| Sector-aware logistic | 21 | 18 | 3 |
| Sector boosted, depth 7 | 16 | 13 | 1 |
| Sector boosted, depth 15 | 18 | 17 | 0 |

## Method

- **Sources:** Dunlavy, Kolda and Acar (2011) for Katz and SVD, Zhou, Lü and Zhang (2009) for resource allocation and local path. Sector rerankers are our own extension, motivated by Jin et al. (2016).
- **Years:** supervised rerankers fit 2010–2019, select on 2020–2022, refit 2013–2022, test 2023–2025.
- **Selection:** mean validation AP, then top-100 hits, then method name. Test results did not change the choice.
- **Hybrid coverage:** the sector screen keeps 56.7% of any-pair and 45.5% of first-time positives in the test years. Missed positives still count against recall.

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, pairs from one case are dependent, and companies not seen before the forecast year cannot be scored. Scores are rankings, not calibrated probabilities. Published results do not transfer directly because the papers use different networks, activity filters and definitions of a new link.

## Files

- [All methods](aggregate_metrics.csv)
- [Selected methods against the baseline](selected_vs_incumbent.csv)
- [Validation selection](validation_selection.csv)
- [Retrieval coverage by year](retrieval_coverage.csv)
- [Test retrieval summary](test_retrieval_summary.csv)
- [Top 100 predictions](top100_predictions.csv)
- [Settings and input hash](experiment_manifest.json)
