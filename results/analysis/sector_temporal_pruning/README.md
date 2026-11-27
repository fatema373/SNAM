# Sector filtering with a temporal graph neural network

**Every trained model in this experiment is the sector-enriched GCN–GRU. No logistic, feature-only, or non-graph model is trained here.** Seven candidate policies × four histories give28 configurations, each fitted for development and refitted for final evaluation (56 neural checkpoints).

## Validation-selected comparison

| selection               | period    |   window | policy                      |   hits100 |   first_hits100 | precision100   | recall100   | filter_recall   | candidate_reduction   |
|:------------------------|:----------|---------:|:----------------------------|----------:|----------------:|:---------------|:------------|:----------------|:----------------------|
| filtered                | 2023–2025 |        5 | Division OR missing profile |        16 |               0 | 5.33%          | 3.12%       | 79.92%          | 6.50%                 |
| filtered                | 2025      |        5 | Division OR missing profile |         4 |               0 | 4.00%          | 2.17%       | 83.15%          | 5.96%                 |
| unfiltered              | 2023–2025 |        3 | No filter                   |        14 |               0 | 4.67%          | 2.73%       | 100.00%         | 0.00%                 |
| unfiltered              | 2025      |        3 | No filter                   |         3 |               0 | 3.00%          | 1.63%       | 100.00%         | 0.00%                 |
| matched_history_control | 2023–2025 |        5 | No filter                   |        15 |               0 | 5.00%          | 2.92%       | 100.00%         | 0.00%                 |
| matched_history_control | 2025      |        5 | No filter                   |         3 |               0 | 3.00%          | 1.63%       | 100.00%         | 0.00%                 |

Filtered and unrestricted choices were selected separately using pooled 2020–2022 hits@100, then hits@1000, retained positives, fewer candidates, and deterministic window/policy order. Selection was saved before test scoring. When their lookbacks differ, matched_history_control additionally shows no filtering at the selected filtered model’s history length, without another selection step. All alternatives below are reported without substituting a test-favorable winner.

## Every 2025 configuration

|   window | policy                      |   hits100 |   first_hits100 | precision100   | recall100   | filter_recall   | candidate_reduction   |
|---------:|:----------------------------|----------:|----------------:|:---------------|:------------|:----------------|:----------------------|
|        1 | No filter                   |         1 |               0 | 1.00%          | 0.54%       | 100.00%         | 0.00%                 |
|        1 | Shared broad sector         |         2 |               0 | 2.00%          | 1.09%       | 14.13%          | 99.91%                |
|        1 | Shared division             |         2 |               0 | 2.00%          | 1.09%       | 11.41%          | 99.96%                |
|        1 | Shared exact class          |         2 |               0 | 2.00%          | 1.09%       | 5.98%           | 99.99%                |
|        1 | Division overlap ≥25%       |         1 |               0 | 1.00%          | 0.54%       | 7.07%           | 99.97%                |
|        1 | Division OR missing profile |         1 |               0 | 1.00%          | 0.54%       | 89.13%          | 0.34%                 |
|        1 | Division OR previous pair   |         0 |               0 | 0.00%          | 0.00%       | 23.37%          | 99.94%                |
|        3 | No filter                   |         3 |               0 | 3.00%          | 1.63%       | 100.00%         | 0.00%                 |
|        3 | Shared broad sector         |         3 |               0 | 3.00%          | 1.63%       | 32.07%          | 99.40%                |
|        3 | Shared division             |         3 |               0 | 3.00%          | 1.63%       | 27.17%          | 99.77%                |
|        3 | Shared exact class          |         3 |               0 | 3.00%          | 1.63%       | 15.22%          | 99.97%                |
|        3 | Division overlap ≥25%       |         3 |               0 | 3.00%          | 1.63%       | 14.13%          | 99.84%                |
|        3 | Division OR missing profile |         3 |               0 | 3.00%          | 1.63%       | 88.04%          | 2.38%                 |
|        3 | Division OR previous pair   |         3 |               0 | 3.00%          | 1.63%       | 31.52%          | 99.75%                |
|        5 | No filter                   |         3 |               0 | 3.00%          | 1.63%       | 100.00%         | 0.00%                 |
|        5 | Shared broad sector         |         4 |               0 | 4.00%          | 2.17%       | 46.20%          | 98.53%                |
|        5 | Shared division             |         4 |               0 | 4.00%          | 2.17%       | 39.13%          | 99.44%                |
|        5 | Shared exact class          |         3 |               0 | 3.00%          | 1.63%       | 22.83%          | 99.92%                |
|        5 | Division overlap ≥25%       |         4 |               2 | 4.00%          | 2.17%       | 16.85%          | 99.61%                |
|        5 | Division OR missing profile |         4 |               0 | 4.00%          | 2.17%       | 83.15%          | 5.96%                 |
|        5 | Division OR previous pair   |         5 |               1 | 5.00%          | 2.72%       | 40.76%          | 99.42%                |
|       10 | No filter                   |         5 |               0 | 5.00%          | 2.72%       | 100.00%         | 0.00%                 |
|       10 | Shared broad sector         |         5 |               0 | 5.00%          | 2.72%       | 61.41%          | 94.88%                |
|       10 | Shared division             |         5 |               0 | 5.00%          | 2.72%       | 51.09%          | 98.18%                |
|       10 | Shared exact class          |         5 |               0 | 5.00%          | 2.72%       | 28.80%          | 99.75%                |
|       10 | Division overlap ≥25%       |         3 |               1 | 3.00%          | 1.63%       | 19.57%          | 98.77%                |
|       10 | Division OR missing profile |         5 |               0 | 5.00%          | 2.72%       | 80.43%          | 19.69%                |
|       10 | Division OR previous pair   |         5 |               0 | 5.00%          | 2.72%       | 51.63%          | 98.17%                |

![2025 temporal GNN comparison](temporal_sector_pruning_2025.png)

## Pooled 2023–2025

|   window | policy                      |   hits100 |   first_hits100 | precision100   | recall100   | filter_recall   | candidate_reduction   |
|---------:|:----------------------------|----------:|----------------:|:---------------|:------------|:----------------|:----------------------|
|        1 | Shared exact class          |         8 |               0 | 2.67%          | 1.56%       | 7.41%           | 99.99%                |
|        1 | Shared division             |        11 |               0 | 3.67%          | 2.14%       | 12.48%          | 99.97%                |
|        1 | Division OR previous pair   |        12 |               0 | 4.00%          | 2.34%       | 25.15%          | 99.95%                |
|        1 | Division OR missing profile |         7 |               0 | 2.33%          | 1.36%       | 88.30%          | 0.36%                 |
|        1 | Division overlap ≥25%       |        12 |               0 | 4.00%          | 2.34%       | 9.36%           | 99.97%                |
|        1 | No filter                   |         8 |               0 | 2.67%          | 1.56%       | 100.00%         | 0.00%                 |
|        1 | Shared broad sector         |        13 |               0 | 4.33%          | 2.53%       | 15.40%          | 99.92%                |
|        3 | Shared exact class          |        18 |               0 | 6.00%          | 3.51%       | 16.18%          | 99.97%                |
|        3 | Shared division             |        18 |               1 | 6.00%          | 3.51%       | 30.60%          | 99.77%                |
|        3 | Division OR previous pair   |        17 |               1 | 5.67%          | 3.31%       | 34.70%          | 99.75%                |
|        3 | Division OR missing profile |        10 |               0 | 3.33%          | 1.95%       | 84.02%          | 2.61%                 |
|        3 | Division overlap ≥25%       |        14 |               0 | 4.67%          | 2.73%       | 14.42%          | 99.83%                |
|        3 | No filter                   |        14 |               0 | 4.67%          | 2.73%       | 100.00%         | 0.00%                 |
|        3 | Shared broad sector         |        19 |               0 | 6.33%          | 3.70%       | 36.06%          | 99.38%                |
|        5 | Shared exact class          |        17 |               0 | 5.67%          | 3.31%       | 23.20%          | 99.93%                |
|        5 | Shared division             |        19 |               1 | 6.33%          | 3.70%       | 43.47%          | 99.43%                |
|        5 | Division OR previous pair   |        21 |               2 | 7.00%          | 4.09%       | 45.03%          | 99.41%                |
|        5 | Division OR missing profile |        16 |               0 | 5.33%          | 3.12%       | 79.92%          | 6.50%                 |
|        5 | Division overlap ≥25%       |        12 |               4 | 4.00%          | 2.34%       | 16.96%          | 99.60%                |
|        5 | No filter                   |        15 |               0 | 5.00%          | 2.92%       | 100.00%         | 0.00%                 |
|        5 | Shared broad sector         |        20 |               0 | 6.67%          | 3.90%       | 50.88%          | 98.43%                |
|       10 | Shared exact class          |        16 |               0 | 5.33%          | 3.12%       | 28.07%          | 99.76%                |
|       10 | Shared division             |        19 |               0 | 6.33%          | 3.70%       | 54.39%          | 98.17%                |
|       10 | Division OR previous pair   |        19 |               0 | 6.33%          | 3.70%       | 54.58%          | 98.16%                |
|       10 | Division OR missing profile |        18 |               0 | 6.00%          | 3.51%       | 76.61%          | 20.59%                |
|       10 | Division overlap ≥25%       |         8 |               2 | 2.67%          | 1.56%       | 19.10%          | 98.74%                |
|       10 | No filter                   |        18 |               0 | 6.00%          | 3.51%       | 100.00%         | 0.00%                 |
|       10 | Shared broad sector         |        18 |               0 | 6.00%          | 3.51%       | 64.52%          | 94.67%                |

![Pooled temporal GNN comparison](temporal_sector_pruning_2023_2025.png)

## Architecture and training

The graph contains company, case, sector and regulation nodes. A shared message transform combines company/sector/regulation information at cases; sector hierarchy and company–sector profile messages enrich company states. A GRU carries those states through ordered annual graphs. A symmetric neural pair decoder receives the company-state product and absolute difference plus11 historical graph/activity pair features. Hidden16, dropout.1, Adam lr.001/weight_decay.001,25 epochs, seed42, two CPU threads.

Every policy/window has its own learned graph encoder, GRU and decoder, and a StandardScaler fitted only on that policy’s training examples. All retained positives plus up to20 uniform retained negatives per positive are used per target year. No logistic regression or feature-only neural control is fitted. Scalers are preprocessing rather than prediction models. Actual sample counts and graph-gradient/parameter-change checks are saved.

Development targets1991–2019, validation2020–2022, final refit1991–2022, exploratory evaluation2023–2025. Partial2026 is unused. Targets with fewer available historical years use the available history since1990.

## History and rules

For target Y, graph annual sequence, company features, sector hierarchy/profile information and pair features all use the requested [Y-W,Y) window. In2025 the windows are2024,2022–2024,2020–2024 and2015–2024. Profiles accumulate only within that window up to each annual graph’s date. Company eligibility and any-prior relationship status use all pre-Y history. A target-local cache prevents lookbacks leaking into each other.

- **No filter:** all pairs with both endpoints historically known.
- **Shared broad sector:** a source section in common, e.g.C.
- **Shared division:** a source division in common, e.g.C.10.
- **Shared exact class:** a source class in common, e.g.C.10.11; broad codes do not imply detailed classes.
- **Division overlap ≥25%:** Jaccard intersection/union at least.25.
- **Division OR missing profile:** keep matching pairs or pairs where either endpoint lacks a division profile within the window.
- **Division OR previous pair:** keep matching pairs or any historically observed relationship, even before the window.

Sector evidence describes participation in sector-tagged cases rather than verified company industries. Prefix hierarchy does not harmonize mixed NACE revisions. Missing profiles have zero similarity unless the explicit fallback retains them.

## Evaluation and verification

All eligible pairs are checked against each filter and every retained pair is scored by its actual trained graph encoder/GRU/decoder. No evaluation negative sampling. Exact streamed top100/500/1000 use descending score and alphabetical pair order for ties. Precision uses actual predictions returned; recall always includes all known-endpoint positives, including pruned pairs. first_hits100 measures first-time hits inside the repeat-inclusive ranking, not a separately trained first-time task. Candidate reduction is not a measured runtime speedup.

Full eligible candidate and positive totals in all 168 yearly metric rows match the canonical feasibility counts. Filtered candidate counts were independently reconstructed using sector cliques and exact unions; actual positive coverage was reconstructed with sets. All 168,000 exported ranked pairs were checked against original future/history labels, and hit counts/order were replayed. All56 saved neural checkpoints were reloaded, checking10 exported predictions per checkpoint. This does not independently rescore the entire population to prove global top1000 completeness. Each fit recorded nonzero graph gradients and changed parameters. Input/source hashes match the manifest; saved outputs and checkpoints have separate SHA256 hashes.

One seed, fixed settings and repeatedly inspected evaluation years: results remain exploratory. Dates are case initiation dates; historical public availability of metadata and retrospective identity normalization are unverified. Previously unseen future companies are excluded. Scores from sampled-negative training are uncalibrated. These bounded-history models are not an exact reproduction of earlier cumulative-profile fitted weights.

## Reproduce

From SNAM run `.venv/bin/python -u -m src.sector_temporal_pruning`, then `.venv/bin/python -m src.sector_temporal_pruning_report`. The companion notebook loads saved results by default; set RUN_TRAINING=True to retrain. Prior datasets and experiments remain unchanged.

Artifacts: model_through*.pt, scaler_through*.npz, loss_through*.csv, learning_checks.csv, training_samples.csv, graph_counts.csv, metrics_by_year.csv, aggregate_metrics.csv, top1000_predictions.csv, correct_predictions_2025.csv, first_time_correct_predictions_2025.csv, selected_comparison.csv, selection_before_test.json, manifest.json and verification.json.
