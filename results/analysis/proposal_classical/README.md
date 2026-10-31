# Classical methods from the proposal

[Notebook](../../../notebooks/proposal_classical.ipynb)

Run on 31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

**None of these methods reached logistic regression, which found 19 of 300 in [the final comparison](../what_works/README.md).** Pair memory is the strongest, at 15 of 300. All are far above random.

| Any pair, 2023–2025 | Top 100 /300 | Top 500 | Top 1000 | AP | MRR |
|---|---:|---:|---:|---:|---:|
| Pair memory | 15 | 26 | 37 | 0.0137 | 0.0074 |
| Adamic–Adar | 13 | 20 | 21 | 0.0083 | 0.0054 |
| Resource Allocation | 12 | 19 | 21 | 0.0089 | 0.0056 |
| DCSBM | 9 | 15 | 17 | 0.0020 | 0.0011 |
| Common neighbours | 6 | 10 | 17 | 0.0043 | 0.0036 |
| Preferential Attachment | 4 | 11 | 20 | 0.0010 | 0.0003 |
| Company activity | 2 | 9 | 14 | 0.0008 | 0.0002 |
| Recency | 0 | 0 | 0 | 0.00005 | 0.000002 |
| Random, expected | 0.0006 | 0.003 | 0.006 | 0.000002 | 0.0000002 |

| First-time, 2023–2025 | Top 100 /300 | Top 500 | Top 1000 | AP | MRR |
|---|---:|---:|---:|---:|---:|
| Common neighbours | 2 | 6 | 8 | 0.00043 | 0.00032 |
| Preferential Attachment | 1 | 6 | 8 | 0.00058 | 0.00031 |
| Company activity | 1 | 4 | 7 | 0.00038 | 0.00017 |
| DCSBM | 1 | 3 | 6 | 0.00024 | 0.00020 |
| Adamic–Adar | 0 | 0 | 5 | 0.00009 | 0.00003 |
| Resource Allocation | 0 | 0 | 0 | 0.00004 | 0.00001 |
| Recency | 0 | 0 | 0 | 0.00003 | 0.000001 |
| Pair memory | 0 | 0 | 0 | 0.000001 | 0.00000002 |

There are 513 any-pair and 407 first-time positives across the three years. Recency finds nothing because recently active companies give millions of tied pairs, and ties break by key order.

## Method

- **Scope:** every pair of known companies each year, up to 99,920,316 in 2025. Every score uses only earlier cases.
- **DCSBM:** Karrer and Newman (2011), fitted to the weighted company graph before each target year. Groups start from Louvain and improve with greedy single-node moves. Validation on 2020–2022 chose Louvain's own group count (about 1,500) over 50 and 200.
- **Ranks:** tied scores share an average rank. Pairs with no path tie at zero.

Resource Allocation and common neighbours match the earlier experiments, at 12 and 6, and the notebook checks this. The DCSBM fit recovers two planted groups on a small test graph.

## Limits

This DCSBM is our own compact implementation, with one seed and a greedy search: only about 100–200 companies move away from their starting group, so it stays close to Louvain and does not guarantee the best partition. Logistic regression comes from a different notebook and candidate scope. The evaluation years were used in earlier experiments, and pairs from one case are dependent.

## Files

- [Test summary](test_summary.csv)
- [Test by year](test_by_year.csv)
- [Validation metrics](validation_metrics.csv)
- [Validation selection](validation_selection.csv)
- [DCSBM fits](dcsbm_fits.csv)
- [Frozen selection](selection_frozen.json)
- [Settings and input hashes](manifest.json)
