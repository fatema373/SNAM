# Weighted cross-entropy versus focal loss

[Notebook](../../../notebooks/loss_comparison.ipynb)

Retrained 30–31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

**The two losses tied.** Across 2023–2025, the selected settings found 18.6 correct pairs in 300 predictions on average over 5 seeds. Neither found a first-time pair.

| Selected setting | Hits, top 100 per year (seed range) | Top 500 | Top 1000 | First-time hits |
|---|---:|---:|---:|---:|
| Weighted cross-entropy, `pos_weight = 1` | 18.6 (17–19) | 36.8 | 49.0 | 0 |
| Focal loss, `alpha = 0.5`, `gamma = 1` | 18.6 (17–19) | 36.8 | 48.8 | 0 |

The top-100 gap was 0, 0, 0, 0, 0 across seeds, and the two top-100 lists share 98–100 pairs in every year and seed. Validation chose `pos_weight = 1`, which is plain cross-entropy. On 2020–2022, raising the weight to 50 lowered top-1000 hits from 79.6 to 66.0.

## Method

- **Model:** logistic regression on the 11 historical pair features.
- **Training pairs:** all positives plus 20 uniform negatives per positive, for 5 seeds. Every loss sees the same pairs for a given seed.
- **Grid:** `pos_weight` 1, 5, 20, 50; focal `alpha` 0.25, 0.5, 0.75 with `gamma` 1, 2, 5.
- **Selection:** fit 1991–2019, choose on 2020–2022 by top-100, top-500, then top-1000 hits. Refit 1991–2022 and score every eligible pair in 2023–2025.

The GNN comparison of these losses is in [what_works](../what_works/README.md).

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, pairs from one case are dependent, and companies not seen before the forecast year cannot be scored. Scores are rankings, not calibrated probabilities. This applies to a linear model with these features. Focal loss had 9 settings to choose from and weighted cross-entropy had 4.

## Files

- [Test summary](test_summary.csv)
- [Test by year](test_by_year.csv)
- [Paired differences](paired_differences.csv)
- [Top-100 overlap](top100_overlap.csv)
- [Validation selection](validation_selection.csv)
- [Frozen selection](selection_frozen.json)
- [Settings and input hash](manifest.json)
