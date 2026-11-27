# Broader all-graph trial: spectral embeddings, wider networks, ensembles, pooled validation (26 November 2026)

**Question:** can the temporal graph pair model raise combined any-pair F1 by 3–5× over the November Temporal Graph Neural Network, with both precision and recall higher? The reference is F1 0.0295, precision 5.41%, recall 2.03% and average precision 0.00464. Four changes were tried together:
- spectral graph-embedding features;
- a wider network trained longer;
- ensembles;
- thresholds and selection pooled over three validation years.

**Answer: no.**
- **F1:** every configuration landed at **0.023–0.030 (0.76–1.01×)**. The best was the validation pick by average precision, at 0.0299 (1.01×), with precision 3.85% and recall 2.50%.
- **Average precision:** 0.0049–0.0067, no better than the earlier all-graph trial (0.0061 for its best model).
- **Validation:** pooling three validation years did not make the thresholds transfer better.

These results are exploratory, because the forecast years had been examined in earlier experiments.

## Protocol

- **Target, population and activity model:** all as in `../temporal_graph_anypair/README.md`.
  - Every model and seed scores all **204,627,573 eligible pair-years**, with 345 first-time and 81 repeated positives.
  - Graph activity: Partitioned Message Passing for 2015 and 2020, the shared-weight graph network for 2025.
- **Spectral graph embeddings:**
  - For each cutoff, a rank-16 truncated SVD of the degree-normalised matrix [company–company | company–sector division]. Each shared case is weighted exp(−age / 5 years), and only cases before 1 January of the cutoff year are used.
  - Only six basis-free pair quantities are used: two- and four-hop low-rank proximity, embedding cosine, same dominant component, and the two companies' embedding norms. SVD bases are not comparable between cutoff years, and a first version that used per-dimension products produced extreme inputs; it was discarded before any test result.
  - On 2014 and 2019 first-time pairs against random pairs, two-hop proximity alone had AUC 0.88, against 0.53 for common neighbours.
- **Members:** fixed in advance, all trained on first-time and repeated pairs together.
  - **Temporal Graph Neural Network, 7- and 10-year history, average-precision loss:** 32 hidden units, 24 epochs, as before.
  - **The 7-year network, wider:** 64 hidden units, 40 epochs.
  - **The 7-year network with spectral features:** in both the standard and the wider settings.
  - **Feature-only Neural Network controls:** pairwise ranking loss, with and without spectral features.
- **Ensembles, fixed in advance:**
  - the mean log-score of all seven members;
  - the mean of the three members with the highest mean validation average precision. Those were chosen on validation separately for each forecast year.
- **Validation:** the three years before each forecast (2012–14, 2017–19, 2022–24), seed 42. Each validation model was fitted only on years before its own validation year.
  - **Thresholds:** for each model and population, the threshold maximising F1 pooled over the three years, on a fixed 0.005-wide log-score grid.
  - **Selection:** pooled F1, ties broken by mean validation average precision. A second rule picks the highest mean validation average precision.
  - Separate first-time/repeated thresholds were not tried here; in the earlier trial they changed F1 by less than 0.003.
- **Test:** seeds 42–44 for 2015, 2020 and 2025, with frozen thresholds.

## Combined results

| Model | Average precision (seed range) | Precision | Recall | F1 (seed range) | Correct / false alerts per seed |
|---|---:|---:|---:|---:|---:|
| November Temporal Graph Neural Network (reference) | 0.00464 | 5.41% | 2.03% | 0.0295 | 8.7 / 151.7 |
| Temporal GNN, 7-year | 0.00617 (0.0049–0.0076) | 2.88% | 2.35% | 0.0256 (0.020–0.029) | 10.0 / 349.0 |
| Temporal GNN, 10-year | 0.00582 (0.0046–0.0079) | 4.14% | 2.19% | 0.0282 (0.022–0.033) | 9.3 / 222.7 |
| Temporal GNN, 7-year, wide | 0.00512 (0.0036–0.0071) | 4.33% | 2.03% | 0.0276 (0.019–0.033) | 8.7 / 192.7 |
| Temporal GNN, 7-year, spectral | 0.00493 (0.0041–0.0062) | 3.30% | 1.80% | 0.0226 (0.018–0.029) | 7.7 / 229.0 |
| Temporal GNN, 7-year, spectral, wide | 0.00611 (0.0037–0.0094) | 3.85% | 2.27% | 0.0285 (0.020–0.036) | 9.7 / 244.7 |
| Feature-only Neural Network | 0.00579 (0.0035–0.0092) | 2.50% | 2.19% | 0.0229 (0.018–0.026) | 9.3 / 363.7 |
| Feature-only Neural Network, spectral | 0.00642 (0.0044–0.0081) | 2.88% | 2.11% | 0.0237 (0.020–0.030) | 9.0 / 340.3 |
| Ensemble of all seven members | 0.00617 (0.0048–0.0082) | 2.90% | 2.27% | 0.0252 (0.021–0.029) | 9.7 / 328.3 |
| Ensemble of the three best validation members | 0.00652 (0.0046–0.0098) | 3.57% | 2.19% | 0.0268 (0.022–0.032) | 9.3 / 259.3 |
| Validation-selected by F1 | 0.00627 | 2.63% | 2.50% | 0.0254 (0.024–0.027) | 10.7 / 409.3 |
| Validation-selected by average precision | **0.00674** | 3.85% | 2.50% | **0.0299** (0.024–0.034) | 10.7 / 274.3 |

- **Validation picks by F1:** the feature-only network for 2015 and 2020, the spectral feature-only network for 2025.
- **Validation picks by average precision:** the 10-year network for 2015, the top-3 ensemble for 2020, the spectral feature-only network for 2025.
- **Combined average precision by year:** about 0.0008 in 2015 for every model, 0.008–0.011 in 2020, and 0.006–0.010 in 2025.

## Breakdown by relationship type (own pooled-validation threshold for each population)

| Model | First-time AP | First-time P / R | Repeated AP | Repeated P / R | Repeated F1 |
|---|---:|---:|---:|---:|---:|
| Temporal GNN, 7-year | 0.00011 | 0.07% / 0.58% | 0.0304 | 5.63% / 7.82% | 0.0638 |
| Temporal GNN, 7-year, spectral | 0.00011 | 0.09% / 1.06% | 0.0240 | 10.70% / 6.17% | 0.0763 |
| Temporal GNN, 7-year, spectral, wide | 0.00011 | 0.08% / 1.06% | 0.0296 | 5.94% / 8.64% | 0.0699 |
| Feature-only Neural Network | 0.00265 * | 0.05% / 0.58% | 0.0292 | 7.49% / 7.82% | 0.0758 |
| Feature-only Neural Network, spectral | 0.00013 | 0.06% / 0.68% | 0.0331 | 4.88% / 8.23% | 0.0599 |
| Ensemble of the three best validation members | 0.00011 | 0.05% / 0.29% | 0.0319 | 7.65% / 9.47% | 0.0835 |

\* Driven by two 2015 seeds (first-time AP 0.0115 and 0.0117), where a few positives ranked near the top. The same model's first-time AP was below 0.0003 in every other year and seed.

## What this shows

- **Spectral proximity did not help the temporal pair model.** It separates first-time positives from random pairs well, but the existing activity and pair features already carry most of that signal. In this model it added noise rather than precision.
- **Wider networks and ensembles did not help.** Both stayed within seed variation of the standard 7-year network.
- **Three-year pooled validation did not fix threshold transfer.** Precision at the frozen thresholds stayed at 2.5–4.3%, below the reference's 5.41%. The yearly base rates differ too much: 2015 is far harder than 2020 or 2025.
- **No configuration met the 3× target.**

## Limits

- The forecast years are reused, so these results are exploratory.
- One validation seed was used.
- Ensemble weights were equal and fixed in advance, not learned.
- For the 2020 forecast and the 2015 partner-plus forecast, the first run stopped when the SVD solver failed to converge for one cutoff. Those runs were repeated from scratch with a randomized-SVD fallback. The fallback was never triggered in the repeated runs, so all reported results use the original solver. The failed logs are kept as `run_2020_failed_arpack.log`.

## Files

- Code: `src/graph_boost_trial.py` (trial) and `src/graph_boost_report.py` (verification and summary). Tests are in `tests/test_graph_boost.py`; all 106 project tests pass.
- Results: `summary.csv`, `combined_vs_target.csv`, `yearly.csv`, `metrics_by_year_and_seed.csv` and `verification.json`. Per-year folders hold `validation.json` (pooled thresholds, per-year validation average precision, selections, ensemble members), `test.json` (rows and exact precision–recall curves), `checkpoints.json` and 63 checkpoints each.
- Verification: every test row was checked against its saved curve and frozen threshold, together with the first-time/repeated population partition.
- Re-run with `DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib python -m src.graph_boost_trial`, then `python -m src.graph_boost_report graph_boost`.
