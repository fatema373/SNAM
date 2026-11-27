# SNAM v2: activity-factorized first-time prediction

Added 3 November 2026. **Nothing from the 31 October version was modified.** The earlier README, update notes, results and a copy of the paper draft are preserved in `../_snapshots/2026-11-03_baseline_before_v2/`. All new code is in `src/v2_*.py` and `src/v3_*.py`; all new outputs are in `results/analysis/v2_full_population/`.

## Headline

**First-time pairs: about 13 times the baseline's average precision.** Splitting the problem into "which companies will appear in a case" and "who pairs with whom" raises full-population average precision from 0.000116 (Logistic Regression, 11 features) to **0.00151**. **Repeat pairs are unchanged:** the baseline Logistic Regression (0.0347) is still best.

| First-time pairs, every eligible pair scored | 2015 | 2020 | 2025 | Mean | × baseline |
|---|---:|---:|---:|---:|---:|
| Baseline: Logistic Regression (11 features) | 0.000102 | 0.000118 | 0.000128 | 0.000116 | 1.0 |
| Baseline: Temporal Graph Neural Network | 0.000041 | 0.000102 | 0.000059 | 0.000067 | 0.6 |
| Baseline: Feature-only Neural Network | 0.000046 | 0.000083 | 0.000055 | 0.000061 | 0.5 |
| **New: activity only** (P(A active) × P(B active)) | 0.000513 | 0.000450 | 0.000839 | 0.000601 | 5.2 |
| **New: activity × pairing** (adds P(pair \| both active)) | **0.001459** | 0.000447 | **0.002621** | **0.001509** | **13.0** |
| Control: Logistic Regression, 34 pair features | – | 0.000112 | 0.000126 | 0.000119 | 1.0 |
| Control: Boosted Trees, 11 features | – | 0.000057 | 0.000054 | 0.000056 | 0.5 |
| Control: Boosted Trees, 34 pair features | – | 0.000076 | 0.000242 | 0.000159 | 1.4 |

Average precision, mean over 3 seeds. Baseline rows are the published values from `results/analysis/full_population/README.md`; the first control rows reproduce them (Logistic Regression 0.000118 / 0.000128, matching to six digits). Chance level is about 1.5–2.3 × 10⁻⁶, so the new model is roughly 900× chance on average.

**Operating point (validation-frozen threshold, pooled over 2015/2020/2025):** precision 1.4%, recall 1.6%, F1 0.015, versus 0.08%, 1.35% and 0.0016 for the baseline. About 6 correct pairs per 400 predicted per seed. 2020 is weak (pairing adds nothing that year).

| Repeat pairs, every previously linked pair scored | 2015 | 2020 | 2025 | Mean |
|---|---:|---:|---:|---:|
| Logistic Regression, 11 features (baseline) | 0.0050 | 0.0427 | 0.0565 | **0.0347** |
| Boosted Trees, 34 pair + 3 activity features | 0.0046 | 0.0324 | 0.0675 | 0.0349 |
| Logistic Regression, 34 pair + 3 activity features | 0.0063 | 0.0434 | 0.0511 | 0.0336 |
| Activity only | 0.0072 | 0.0145 | 0.0096 | 0.0104 |

Repeat pairs are driven by pair history (how often and how recently they co-occurred), not company activity. No change is warranted.

## Why it works

- A first-time positive needs two known companies that are both active in the target year. About 2.5–3% of known companies are active in a given year.
- The baseline trained pair models on a few thousand positive pairs. The activity model trains on every known company in every earlier year (about 190,000 company-years for the 2025 forecast), so it learns far more from the same history.
- Company activity is predictable (AUC about 0.83). One-hop graph features add only about 0.001–0.002 AUC and sector profiles add nothing measurable. The first-listed-in-title share (a heuristic acquirer proxy) adds about 0.013–0.015 AUC.
- Given both companies are active, pairing is only modestly predictable: in 2025, among the 370 active companies (67,959 never-linked pairs), average precision is 0.0035–0.0078 against 0.0022 by chance. Most of the gain therefore comes from activity; pairing adds about 3× on top in 2015 and 2025 and nothing in 2020.

## Protocol (unchanged from the full-population protocol unless stated)

- Same forecast years (2015, 2020, 2025), same eligible populations (204.6M first-time and 51k repeat pair-years in total), same shared training samples (hashes match for all 102 year/seed pairs), primary metric exact tie-aware average precision.
- **Stage 1** (company activity): one model per forecast year, trained only on years before it; chosen among five candidates by the exact pair average precision over the **three preceding years**. **Stage 2** (pairing): gradient-boosted trees on both-active first-time pairs (all positives, 25% of negatives); chosen between two settings by oracle average precision on the same preceding years. Choices are in `first_time_v3_<year>/selection_frozen.json`.
- Score = log p_A + log p_B + log sigmoid(stage-2 logit). Three seeds.
- Thresholds: F1-optimal on the preceding year's full population, frozen before the test year. Computed exactly with a provable upper-bound prune (no count changes) and a rigorous search bound.
- **Exactness checks:** the additive evaluator matches brute-force enumeration of all 38.8M (2015) and 99.9M (2025) pairs; the product model's average precision matches scikit-learn's `average_precision_score` over all 38.8M 2015 pairs to 15 digits; all new features are unchanged when every case dated on or after the cutoff is deleted (tested for 2000–2025). Rerunning gives average precision within about 0.1% because 20 negatives tie exactly with positives and tie order depends on floating-point details.

## Limits to state in the paper

- **Exploratory.** The three forecast years were examined in earlier experiments. I also saw their test results for the Logistic Regression and tree models before designing the factorized model, so the design is test-informed, although every selection in the final run uses earlier years only. A fresh test would need data after August 2026 or an untouched earlier period.
- Only known companies are scored, so 2025 recall is capped near 20% of observed pairs.
- Pair average precision is noisy: stage-1 variants with the same activity AUC differ by up to 1.6× in pair average precision (see `first_time_factorized_company_model_selection.csv` and the ablation file). Seed spread for the full model is small (2025: 0.0025–0.0027), year-to-year spread is large (0.00045–0.0026).
- **Not tested in the new structure:** the temporal graph models (baseline versions were not retrained under the decomposition), so "graph beats Logistic Regression" remains open there. The tree controls for 2015 were not run (stopped to free compute; `python -m src.v2_experiment --task first_time --folds 2015` resumes it).
- The first-listed-in-title role proxy assumes the EC convention of naming the acquirer first; it is not verified.
- Diagnostics (`first_time_diagnostics_2025.csv`, 2025 only): partner ranking among active companies is weak (Hits@10 of 3–8%, chance 2.7%). Sampled-negative benchmarks (99 random negatives) give MRR 0.22–0.31 (chance 0.052), for comparison with the literature only.

## Files

- `results/analysis/v2_full_population/first_time_comparison.csv/.png`, `first_time_v3_results.csv`, `first_time_v3_pooled_threshold_metrics.csv`, `repeat_v3_results.csv`, `first_time_activity_feature_ablation.csv`, `first_time_factorized_*.csv`, per-year folders with frozen selections, saved stage-2 models and threshold metrics.
- Reproduce: `python -m src.v3_experiment`, `python -m src.v3_threshold`, `python -m src.v3_repeat`, `python -m src.v3_report`. These need `lightgbm` and `pyarrow` (not in `pyproject.toml` yet) and `results/analysis/v2_full_population/prepared_*.pkl`, which `src.v2_experiment` builds (about 1.3 GB, not copied here).
