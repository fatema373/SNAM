# All logical pruning methods × losses × histories

Completed **84 settings**: seven pruning methods × three fixed loss functions × four history lengths, all on the original simple two-layer GCN + GRUCell + symmetric MLP. No explicit historical pair features were added.

**Validation-selected model:** 1-year **Shared section**, **Focal**. It finds **5/300** across 2023–2025 and **1/100** in 2025. Its pooled precision is 1.67%, recall 0.97%.

The largest observed test count is 8/300 (1-year Shared section, Weighted BCE). This test outcome does not replace validation selection. The validation-selected unpruned setting finds 3/300 and 0/100 in 2025. Single-seed results on reused evaluation years are exploratory; no significance claim is made.

## All 84 results

Each year contributes 100 predictions at the top100 budget. The three-year totals use 300 predictions. Every retained pair is scored, and every known-endpoint positive stays in the recall denominator even when pruning removes it.

![All settings across 2023–2025](all_settings_2023_2025.png)

### 1-year history

|                        |   Plain BCE 2023–25 /300 |   Focal 2023–25 /300 |   Weighted BCE 2023–25 /300 |   Plain BCE 2025 /100 |   Focal 2025 /100 |   Weighted BCE 2025 /100 |
|:-----------------------|-------------------------:|---------------------:|----------------------------:|----------------------:|------------------:|-------------------------:|
| No pruning             |                        3 |                    4 |                           1 |                     0 |                 0 |                        0 |
| Shared section         |                        1 |                    5 |                           8 |                     0 |                 1 |                        2 |
| Shared division        |                        2 |                    7 |                           6 |                     0 |                 2 |                        2 |
| Shared class           |                        2 |                    5 |                           3 |                     0 |                 0 |                        0 |
| Division Jaccard ≥0.25 |                        1 |                    3 |                           1 |                     0 |                 0 |                        0 |
| Division OR unknown    |                        3 |                    5 |                           4 |                     1 |                 3 |                        2 |
| Division OR repeat     |                        4 |                    2 |                           4 |                     0 |                 0 |                        0 |

### 3-year history

|                        |   Plain BCE 2023–25 /300 |   Focal 2023–25 /300 |   Weighted BCE 2023–25 /300 |   Plain BCE 2025 /100 |   Focal 2025 /100 |   Weighted BCE 2025 /100 |
|:-----------------------|-------------------------:|---------------------:|----------------------------:|----------------------:|------------------:|-------------------------:|
| No pruning             |                        0 |                    0 |                           1 |                     0 |                 0 |                        0 |
| Shared section         |                        5 |                    5 |                           5 |                     3 |                 3 |                        2 |
| Shared division        |                        3 |                    5 |                           2 |                     3 |                 3 |                        0 |
| Shared class           |                        6 |                    7 |                           5 |                     1 |                 4 |                        1 |
| Division Jaccard ≥0.25 |                        5 |                    7 |                           4 |                     2 |                 3 |                        2 |
| Division OR unknown    |                        3 |                    0 |                           6 |                     0 |                 0 |                        1 |
| Division OR repeat     |                        4 |                    7 |                           5 |                     2 |                 2 |                        0 |

### 5-year history

|                        |   Plain BCE 2023–25 /300 |   Focal 2023–25 /300 |   Weighted BCE 2023–25 /300 |   Plain BCE 2025 /100 |   Focal 2025 /100 |   Weighted BCE 2025 /100 |
|:-----------------------|-------------------------:|---------------------:|----------------------------:|----------------------:|------------------:|-------------------------:|
| No pruning             |                        0 |                    0 |                           1 |                     0 |                 0 |                        0 |
| Shared section         |                        1 |                    3 |                           2 |                     0 |                 1 |                        2 |
| Shared division        |                        1 |                    5 |                           6 |                     0 |                 3 |                        4 |
| Shared class           |                        3 |                    7 |                           7 |                     2 |                 4 |                        4 |
| Division Jaccard ≥0.25 |                        2 |                    4 |                           2 |                     1 |                 2 |                        1 |
| Division OR unknown    |                        1 |                    0 |                           0 |                     0 |                 0 |                        0 |
| Division OR repeat     |                        3 |                    6 |                           3 |                     1 |                 3 |                        1 |

### 10-year history

|                        |   Plain BCE 2023–25 /300 |   Focal 2023–25 /300 |   Weighted BCE 2023–25 /300 |   Plain BCE 2025 /100 |   Focal 2025 /100 |   Weighted BCE 2025 /100 |
|:-----------------------|-------------------------:|---------------------:|----------------------------:|----------------------:|------------------:|-------------------------:|
| No pruning             |                        3 |                    0 |                           0 |                     0 |                 0 |                        0 |
| Shared section         |                        4 |                    0 |                           1 |                     2 |                 0 |                        0 |
| Shared division        |                        4 |                    3 |                           5 |                     2 |                 1 |                        2 |
| Shared class           |                        3 |                    4 |                           5 |                     1 |                 3 |                        1 |
| Division Jaccard ≥0.25 |                        3 |                    1 |                           2 |                     3 |                 0 |                        1 |
| Division OR unknown    |                        0 |                    0 |                           0 |                     0 |                 0 |                        0 |
| Division OR repeat     |                        3 |                    6 |                           3 |                     1 |                 2 |                        1 |


![All settings in 2025](all_settings_2025.png)

## Validation-selected setting within each pruning method

These rows choose history/loss using validation only under the same fixed ranking rule. They are not the best test rows within each method. Precision/recall and candidate reduction are fractions.

| policy              |   window | loss   |   validation_hits100 |   hits100_pooled |   hits100_2025 |   precision100_pooled |   recall100_pooled |   hits1000 |   filter_recall |   candidate_reduction |
|:--------------------|---------:|:-------|---------------------:|-----------------:|---------------:|----------------------:|-------------------:|-----------:|----------------:|----------------------:|
| none                |        1 | bce    |                    5 |                3 |              0 |             0.01      |         0.00584795 |         12 |        1        |            0          |
| section             |        1 | focal  |                   10 |                5 |              1 |             0.0166667 |         0.00974659 |         20 |        0.153996 |            0.999154   |
| division            |        5 | focal  |                    7 |                5 |              3 |             0.0166667 |         0.00974659 |         26 |        0.434698 |            0.994262   |
| class               |        5 | focal  |                    8 |                7 |              4 |             0.0233333 |         0.0136452  |         28 |        0.231969 |            0.999252   |
| jaccard_025         |        3 | focal  |                    8 |                7 |              3 |             0.0233333 |         0.0136452  |         15 |        0.14425  |            0.99834    |
| division_or_unknown |        1 | focal  |                    9 |                5 |              3 |             0.0166667 |         0.00974659 |         18 |        0.883041 |            0.00360544 |
| division_or_repeat  |        3 | focal  |                    8 |                7 |              2 |             0.0233333 |         0.0136452  |         24 |        0.346979 |            0.997533   |

## What each logical rule means

- **No pruning:** all pairs of historically known companies.
- **Shared section/division/class:** require overlapping historical sector profiles at that source-code level.
- **Jaccard ≥0.25:** shared divisions divided by their union is at least 0.25.
- **Division OR unknown:** division overlap, or either company has no division history.
- **Division OR repeat:** division overlap, or the pair shared a case at any earlier date. Unknown history alone does not qualify.

Sector profiles and graph inputs use [Y-W,Y). Eligibility for historically known companies and repeat status use all earlier history. Candidate filters use no target-year sector information. Sectors describe case participation rather than verified company industry. Mixed source-code revisions are not harmonized.

## Losses and tuning status

- **Plain BCE:** positive weight 1.
- **Weighted BCE:** positive weight 5.
- **Focal:** positive alpha 0.25, negative alpha 0.75, gamma 1.

This full factorial comparison uses **fixed loss parameters**. It does not tune those parameters on the GNN. Earlier [logistic loss tuning](../loss_comparison/README.md) searched positive weights 1/5/20/50 and focal alpha 0.25/0.5/0.75 × gamma 1/2/5; plain BCE and focal tied there. The follow-up [GNN loss-tuning report](../simple_gnn_loss_tuning/README.md) searches those parameters at the pruning/history selected on validation.

## Controlled training and selection

Hidden 16; 20 epochs; Adam learning rate 0.01/weight decay 0.0001; seed 42; two CPU threads per fit. Three isolated worker processes avoid shared RNG state. Every loss within a policy/window sees identical sampled pairs and starting weights; hashes are checked. All retained positives plus up to 20 unique uniformly sampled retained negatives per positive; evaluation is exhaustive over retained candidates.

Development targets 1991–2019; validation 2020–2022; selection frozen before final fits/test scoring. Final fitting uses 1991–2022 and weights stay fixed across test 2023–2025. Later test targets can use earlier test-year graphs, but not fitted weights trained on their outcomes. Annual graph histories begin in 1990 with shorter available histories in early years. Selection: pooled validation hits100, hits1000, smaller window, alphabetical policy, alphabetical loss.

There are **144 new fits and 24 verified reused checkpoints**. The reused division-or-unknown runs are the exact earlier same-setting controls after checking source/data and artifact hashes, initialization, sampled pairs and checkpoint metadata. All 84 settings are evaluated in this run. Existing experiments remain read-only.

## Verification and files

- [Notebook](../../../notebooks/simple_gnn_all_pruning_losses.ipynb)
- [All 84-setting table](comparison.csv), [yearly metrics](metrics_by_year.csv), [pooled metrics](aggregate_metrics.csv)
- [Validation-selected rows per policy](validation_selected_per_policy.csv), [global frozen selection](selection_before_test.json)
- [Top1000 ranked pairs per setting/year](top1000_predictions.csv), [correct top100 pairs with case IDs](correct_top100_predictions.csv)
- [Learning/init/sample checks](learning_checks.csv), [protocol and source hashes](manifest.json)
- Checkpoints, losses and per-year training sample counts are saved under `jobs/`; reused checkpoints remain linked to the preserved earlier experiment.
- [Saved-output audit](audit_saved_results.py), [audit results](verification.json)

The audit independently reconstructs set-based historical sector profiles, policy candidate counts, target labels and repeat flags; verifies exported ranking metrics, checkpoint reload scores, matched controls and frozen selection. It does not independently rerank the entire retained population.

Run `.venv/bin/python -m src.simple_gnn_all_pruning_losses_report` to rebuild this report. Training refuses to overwrite a completed output directory; use `run_experiment(destination=<new Path>)` for a new run. No 2026 forecast or calibrated event probabilities are produced.
