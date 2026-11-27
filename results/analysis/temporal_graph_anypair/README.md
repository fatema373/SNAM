# All-graph temporal model, any-pair prediction (26 November 2026)

**Question:** can a fully graph-based temporal model, with no tree or logistic model anywhere, rank every eligible company pair well enough to raise combined F1 by 3–5×, with both precision and recall improving? The bar is the November Temporal Graph Neural Network: F1 0.0295, precision 5.41%, recall 2.03%, average precision 0.00464.

**Answer: no.** The best configuration, a 7-year history with the average-precision loss, reached **F1 0.0318 (1.08×)**, **precision 6.14%, recall 2.19%** and **average precision 0.00612 (1.32×)**. The configuration chosen on validation by F1 reached F1 0.0267 (0.90×). No configuration came close to 3×. These are exploratory results on previously examined forecast years.

## Protocol

- **Target:** an unordered pair of historically known companies shares at least one EU merger case in the forecast year, whether first-time or repeated. Source data: `data/processed/cases_clean.parquet`. Inputs use only cases dated before 1 January of the target year.
- **Company activity (graph):** rolling graph networks from `src/pmp_activity.py`, refit for every cutoff from 1998 to 2025 using earlier label years only. Two versions are compared on the validation year by company-level average precision: Partitioned Message Passing and a shared-weight graph network. The selection was PMP for the 2015 and 2020 forecasts and the shared-weight network for 2025.
- **Pairing (graph):** a temporal graph network from `src/temporal_residual.TemporalCaseEncoder`. It reads annual company–case–sector graphs over the last **3, 7 or 10 years**, keeps a GRU memory across years, and feeds a pair decoder over the two company states plus 44 historical pair features. Score = log P(A active) + log P(B active) + log P(pair | both active). Settings fixed in advance: 32 hidden units, 24 epochs, AdamW at learning rate 0.003, all positives plus a 25% sample of both-active negatives per training year.
- **Configurations:** 3 windows × 2 ranking losses (smooth average-precision surrogate, pairwise logistic) = 6 graph models, plus 2 feature-only neural controls with the same features and no graph encoder.
- **Selection and thresholds:** frozen on the year before each forecast (2014, 2019, 2024) using seed 42. The headline pick is the highest combined validation F1, ties broken by average precision; a second rule picks the highest combined validation average precision. Two decision rules are frozen: a single F1-optimal combined threshold, and separate F1-optimal thresholds for first-time and repeated pairs.
- **Test:** refits with seeds 42, 43 and 44 for the 2015, 2020 and 2025 forecasts. The activity network is seed-matched. Every model and seed scores all **204,627,573 eligible pair-years**, containing **345 first-time and 81 repeated positives**.
- **Aggregation:** average precision is averaged over years and seeds. Precision, recall and F1 pool confusion counts over the three years within a seed, then average over seeds.

## Combined results, single validation-frozen threshold

| Model | Average precision | Precision | Recall | F1 | F1 seed range | Correct / false alerts per seed |
|---|---:|---:|---:|---:|---:|---:|
| November Temporal Graph Neural Network (reference) | 0.00464 | 5.41% | 2.03% | 0.0295 | | 8.7 / 151.7 |
| Temporal GNN, 3-year, average-precision loss | 0.00518 | 3.71% | 2.50% | 0.0299 | 0.024–0.034 | 10.7 / 279.3 |
| Temporal GNN, 3-year, pairwise loss | 0.00517 | 3.53% | 2.03% | 0.0248 | 0.020–0.028 | 8.7 / 252.3 |
| **Temporal GNN, 7-year, average-precision loss** | 0.00612 | **6.14%** | 2.19% | **0.0318** | 0.025–0.037 | 9.3 / 145.7 |
| Temporal GNN, 7-year, pairwise loss | 0.00569 | 3.93% | 2.35% | 0.0286 | 0.027–0.030 | 10.0 / 262.7 |
| Temporal GNN, 10-year, average-precision loss | 0.00599 | 4.85% | 2.19% | 0.0300 | 0.024–0.036 | 9.3 / 182.0 |
| Temporal GNN, 10-year, pairwise loss | 0.00580 | 3.67% | 1.96% | 0.0251 | 0.022–0.027 | 8.3 / 228.7 |
| Feature-only Neural Network, average-precision loss | 0.00602 | 3.24% | 2.11% | 0.0253 | 0.023–0.028 | 9.0 / 274.0 |
| Feature-only Neural Network, pairwise loss | **0.00648** | 3.84% | 1.80% | 0.0244 | 0.023–0.026 | 7.7 / 195.0 |
| Validation-selected by F1 | 0.00512 | 4.34% | 2.03% | 0.0267 | 0.022–0.032 | 8.7 / 202.7 |
| Validation-selected by average precision | 0.00540 | 4.40% | 2.03% | 0.0269 | 0.022–0.032 | 8.7 / 198.3 |

The separate first-time/repeated thresholds changed F1 by less than 0.003 for every model; the best was again the 7-year average-precision model at 0.0319. See `combined_vs_target.csv`.

## Breakdown by relationship type (7-year average-precision model)

| Population | Average precision | Precision | Recall | F1 | Correct / false alerts per seed |
|---|---:|---:|---:|---:|---:|
| All pairs | 0.00612 | 6.14% | 2.19% | 0.0318 | 9.3 / 145.7 |
| First-time | 0.00010 | 0.06% | 1.55% | 0.0011 | 5.3 / 9,341.7 |
| Repeated | 0.02982 | 7.34% | 9.47% | 0.0809 | 7.7 / 99.7 |

Each relationship type uses its own validation threshold, so these rows are independent operating points. By year, the same model's combined average precision was 0.0008 in 2015, 0.0099 in 2020 and 0.0077 in 2025. It made no correct alerts in 2015.

## What this shows

- **Longer history helped modestly.** The 7- and 10-year windows ranked better than the 3-year window for both losses: average precision 0.0058–0.0061, against 0.0052. Validation picked the 3-year window twice and the 7-year window once, so the gain was not reliably detectable before testing.
- **The graph's contribution is mixed.** The best graph model has the highest combined F1 and precision. The pairwise feature-only control still has the highest combined average precision, and the graph models do not beat it on first-time ranking.
- **First-time pairs remain the barrier.** 345 of the 426 positives are first-time pairs among about 204.6 million candidates. Every model's first-time precision stays below 0.2%. Combined recall therefore cannot rise much above the roughly 19% share of repeated positives without first-time precision collapsing, and that caps combined F1.
- **No model reached the 3× target** (F1 ≥ 0.089 with higher precision and recall), under either decision rule.

## Limits

- Forecast years 2015, 2020 and 2025 had been examined in earlier experiments, so the results are exploratory.
- Selection uses one validation year and one seed, which proved noisy: validation picks underperformed the best test configuration.
- Activity networks and pairing settings were fixed in advance, not tuned. A tuned or larger model might do better, but such tuning would need fresh test years.
- Only companies with earlier case history are eligible. In 2025 they cover 184 of the 896 observed pairs.

## Files

- Code: `src/pmp_activity.py` (graph activity), `src/temporal_graph_anypair.py` (trial), `src/temporal_graph_anypair_report.py` (verification and summary), tests in `tests/test_pmp_activity.py`.
- Results: `summary.csv`, `combined_vs_target.csv`, `yearly.csv`, `metrics_by_year_and_seed.csv`, `policy_by_year_and_seed.csv`, `verification.json`. Per-year folders contain `validation.json` (selections, thresholds, curves), `test.json` (rows and exact precision–recall curves) and all 72 checkpoints.
- Graph activity logits: `data/processed/pmp_activity_cache/`.
- Verification: each of the 216 test rows was checked against its saved curve and frozen threshold (confusion counts and average precision), along with the population partition. All 103 project tests pass.
- Re-run with `DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib python -m src.temporal_graph_anypair`, then `python -m src.temporal_graph_anypair_report`.

The earlier PMP-in-LightGBM trial (`results/analysis/pmp_activity/`) was stopped on request before any test results; only its first-stage logits are kept.
