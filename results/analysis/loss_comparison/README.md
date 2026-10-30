# Weighted cross-entropy versus focal loss

[Notebook](../../../notebooks/loss_comparison.ipynb)

## Result

**The two losses tied.** Across 2023–2025, the selected settings found about 22 correct pairs in 300 predictions (top 100 per year, averaged over 5 seeds). Neither found a first-time pair.

| Selected setting | Hits, top 100 per year (seed range) | Hits, top 500 per year | Hits, top 1000 per year | First-time hits |
|---|---:|---:|---:|---:|
| Weighted cross-entropy, `pos_weight = 1` | 22.0 (21–23) | 44.8 | 57.0 | 0 |
| Focal loss, `alpha = 0.25`, `gamma = 1` | 22.2 (22–23) | 45.4 | 58.2 | 0 |

There were 533 eligible positive pairs across the three years. The two top-100 lists share 96–99 pairs in every year and seed. On the same training pairs, the top-100 gap between the losses was +1, 0, −1, −1 and 0 hits (weighted minus focal).

Validation chose `pos_weight = 1`, which is plain cross-entropy with no extra weighting. On 2020–2022, raising the weight from 1 to 50 lowered top-1000 hits from 92.4 to 82.6. All 13 settings stayed within 19.0–20.4 top-100 hits.

Plain cross-entropy is the better default here: it performs the same and has no extra settings to tune.

## Method

- **Model:** logistic regression on the 11 historical pair features.
- **Target:** two already-known participants share at least one case next year, new or repeat.
- **Training pairs:** all positives plus 20 uniform negatives per positive, for 5 seeds. Every loss sees the same pairs for a given seed.
- **Selection:** fit targets 1991–2019, choose on 2020–2022 by top-100, then top-500, then top-1000 hits. `selection_frozen.json` was saved before later years were scored.
- **Comparison:** refit targets 1991–2022, then score every eligible pair in 2023, 2024 and 2025.
- **Grid:** `pos_weight` 1, 5, 20, 50; focal `alpha` 0.25, 0.5, 0.75 with `gamma` 1, 2, 5.
- **Regularization:** the same very small L2 penalty (`1e-5`) for every setting, so that focal loss's smaller loss scale does not change regularization.

## Limits

- This applies to a linear model with these features. A neural model could respond differently.
- Focal loss had 9 settings to choose from and weighted cross-entropy had 4.
- 2023–2025 were inspected in earlier project experiments, so this is exploratory.
- Pairs from the same case are dependent, so the effective sample is smaller than the hit counts suggest.
- Comparisons use ranking only; raw scores are not calibrated probabilities.

## Checks and reproduction

The notebook checks the gradient of every setting against a numerical gradient, checks that focal loss with `gamma = 0` and `alpha = 0.5` is half of cross-entropy, compares unweighted fitting with scikit-learn, and matches positive counts to the improved-model results. All fits converged.

The run used data freshly regenerated from `data/raw/case-data-M.json` with the current `main.py` (edge file hash in `manifest.json`). The notebook stops with a clear message if `data/processed` is out of date. To rerun it:

```sh
uv sync --extra temporal
uv run --extra temporal python main.py
```
