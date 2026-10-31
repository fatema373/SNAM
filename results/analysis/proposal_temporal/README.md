# Temporal graph models from the proposal

[Notebook](../../../notebooks/proposal_temporal.ipynb)

Run on 31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

**No model passed. With our pair features, TGN and DyGFormer come very close to logistic regression but do not beat it. With the papers' inputs alone, they fall far behind.** Validation chose logistic regression for any pair and DyGFormer with pair features for first-time pairs.

| Any pair, 2023–2025 | Validation /300 | Test /300 (seed range) | Top 500 | Top 1000 | AP | MRR | Difference from logistic, 95% interval | Positives in scope |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 20.7 | 19.0 (19–19) | 37.7 | 52.7 | 0.0113 | 0.0055 | reference | 400 |
| TGN + pair features | 19.7 | 18.7 (18–19) | 38.7 | 52.0 | 0.0120 | 0.0058 | −0.3 (−1.0 to 0.0) | 400 |
| DyGFormer + pair features | 20.0 | 18.7 (17–20) | 39.7 | 56.0 | 0.0119 | 0.0058 | −0.3 (−1.7 to +0.7) | 128 |
| DyGFormer, paper inputs | 8.7 | 6.0 (5–8) | 21.3 | 33.0 | 0.0032 | 0.0009 | −13.0 (−20.7 to −6.2) | 128 |
| TGN, paper inputs | 0.7 | 1.0 (0–3) | 5.0 | 8.0 | 0.0008 | 0.0004 | −18.0 (−26.2 to −10.7) | 400 |

| First-time, 2023–2025 | Validation /300 | Test /300 (seed range) | Top 500 | Top 1000 | Positives in scope |
|---|---:|---:|---:|---:|---:|
| TGN + pair features | 6.0 | 3.3 (3–4) | 12.3 | 18.3 | 294 |
| DyGFormer, paper inputs | 1.7 | 3.3 (2–4) | 9.7 | 16.0 | 23 |
| DyGFormer + pair features | 7.3 | 3.0 (3–3) | 12.7 | 17.3 | 23 |
| Logistic regression | 7.0 | 3.0 (3–3) | 12.0 | 17.0 | 294 |
| TGN, paper inputs | 0.7 | 0.7 (0–2) | 2.3 | 4.3 | 294 |

There are 513 any-pair and 407 first-time positives. DyGFormer with pair features has the highest top-1000 count, at 56.0, even though its pool holds only 128 positives.

Logistic regression matches [the final comparison](../what_works/README.md) at 19.0, scored here in the same run.

## Method

- **TGN (Rossi et al., 2020):** a memory for each company updates through a GRU at each pair event. Attention over 10 recent partners gives an embedding, and a decoder scores pairs. Memory 32, time encoding 8, batch 500, 5 epochs, 5 negatives per positive.
- **DyGFormer (Yu et al., 2023):** the last 32 partners of each company, with time gaps, partner history and co-occurrence encoding, read by a two-layer transformer. Dimension 32, 5 epochs, target years from 2005, 5 negatives per positive.
- **Pair-feature versions:** add the same 11 features as logistic regression to the decoder.
- **Years:** fit through 2019 and select on 2020–2022. Each test year then refits on all earlier years. TGN replays all earlier events before scoring a year. Seeds 42, 43, 44.
- **Scope:** TGN and logistic regression score pairs active in the last 10 years, plus previously linked pairs. DyGFormer reranks previously linked active pairs plus logistic regression's top 2,000 overall and top 2,000 first-time pairs. Positives outside a scope count as missed.
- **Pass rule, set before scoring:** beat logistic regression on 2023–2025 by more than case-level noise.

## Limits

- These are compact versions written for this data, not the authors' code. Settings were fixed in advance with no tuning and short training, so the paper-input results may understate these methods.
- DyGFormer's pool depends on logistic regression, so its results are not independent of it, and it does not use the paper's patching.
- A first-time result uses the same model, trained on all pairs, ranking only never-linked pairs.
- The evaluation years were used in earlier experiments, three seeds is a small sample, and pairs from one case are dependent.

## Files

- [Test summary](test_summary.csv)
- [Test metrics by year and seed](test_metrics.csv)
- [Validation metrics](validation_metrics.csv)
- [Validation selection](validation_selection.csv)
- [Case-level intervals](bootstrap_vs_logistic.csv)
- [Top 100 predictions](top100_predictions.csv)
- [Frozen selection](selection_frozen.json)
- [Settings and input hashes](manifest.json)
