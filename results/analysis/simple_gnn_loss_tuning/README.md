# Simple GNN: validation-only loss hyperparameter tuning

The **1-year, Shared section** setup is held fixed from the full 84-setting experiment's validation choice. This follow-up tunes only the loss. It does not search every pruning/history/hyperparameter combination jointly.

**Selected weighted-loss setting:** BCE positive weight=50. **Selected focal setting:** focal alpha=0.75, gamma=1. Choices use 2020–2022 validation hits100, then hits1000, then candidate name, and were frozen before final refit/test scoring.

## Before/after tuning

Correct counts pool 100 predictions per year across 2023–2025. Precision/recall are fractions. All models here share the exact same pruning/history, sampled training pairs, initial weights, epochs and optimizer. Test outcomes do not replace validation choices.

| setting            | loss           | parameters                |   validation_hits100 |   test_hits100 |   precision100 |   recall100 |   correct_2025 |   test_hits1000 |
|:-------------------|:---------------|:--------------------------|---------------------:|---------------:|---------------:|------------:|---------------:|----------------:|
| Plain BCE control  | bce            | BCE positive weight=1     |                    0 |              1 |     0.00333333 |  0.00194932 |              0 |               2 |
| Fixed weighted BCE | weighted_bce   | BCE positive weight=5     |                    8 |              8 |     0.0266667  |  0.0155945  |              2 |              22 |
| Tuned weighted BCE | weighted_w50   | BCE positive weight=50    |                   10 |              7 |     0.0233333  |  0.0136452  |              2 |              17 |
| Fixed focal        | focal          | focal alpha=0.25, gamma=1 |                   10 |              5 |     0.0166667  |  0.00974659 |              1 |              20 |
| Tuned focal        | focal_a0.75_g1 | focal alpha=0.75, gamma=1 |                   11 |              6 |     0.02       |  0.0116959  |              2 |              21 |

![Loss tuning comparison](loss_tuning_comparison.png)

## All 13 validation candidates

- Weighted BCE positive weights: 1,5,20,50 (weight 1 is plain BCE).
- Focal alpha: 0.25,0.5,0.75 × gamma: 1,2,5.

| loss           | parameters                |   hits100 |   hits500 |   hits1000 |
|:---------------|:--------------------------|----------:|----------:|-----------:|
| focal_a0.75_g1 | focal alpha=0.75, gamma=1 |        11 |        27 |         33 |
| focal          | focal alpha=0.25, gamma=1 |        10 |        26 |         35 |
| focal_a0.5_g2  | focal alpha=0.5, gamma=2  |        10 |        27 |         33 |
| weighted_w50   | BCE positive weight=50    |        10 |        26 |         32 |
| weighted_w20   | BCE positive weight=20    |        10 |        26 |         30 |
| focal_a0.75_g2 | focal alpha=0.75, gamma=2 |        10 |        20 |         23 |
| focal_a0.25_g2 | focal alpha=0.25, gamma=2 |         9 |        25 |         29 |
| weighted_bce   | BCE positive weight=5     |         8 |        26 |         38 |
| focal_a0.5_g1  | focal alpha=0.5, gamma=1  |         2 |        27 |         35 |
| bce            | BCE positive weight=1     |         0 |         1 |          3 |
| focal_a0.25_g5 | focal alpha=0.25, gamma=5 |         0 |         0 |          1 |
| focal_a0.5_g5  | focal alpha=0.5, gamma=5  |         0 |         0 |          1 |
| focal_a0.75_g5 | focal alpha=0.75, gamma=5 |         0 |         0 |          1 |

Only the selected setting in each family and the plain-BCE control are evaluated in this tuning run's test phase. Fixed-weight/focal comparison rows come from the preserved same-setting full sweep.

## Protocol and limitations

Original minimal two-layer GCN + GRUCell + symmetric MLP, hidden 16, 20 epochs, Adam lr 0.01/weight decay 0.0001,seed 42, 2 threads per fit. Development targets 1991–2019, validation 2020–2022, final refit 1991–2022 held fixed for test 2023–2025. All retained candidates are scored; excluded known-endpoint positives remain recall misses. Graphs/sector profiles use only [Y-W,Y), with all-history known identities/repeat status.

The optimizer loop is reused with an isolated loss-spec namespace; the fixed-grid modules and their provenance hashes remain unchanged. Tests verify bitwise-identical plain-BCE training and unchanged fixed-grid globals. Matched sample/initialization hashes are checked for every candidate. There are 12 new fits and 4 reused fixed-control fits.

The selected pruning/history already used these validation years, so this is a second-stage conditional search. Results use one seed and reused evaluation years; no independent confirmation or general superiority of a loss is established. No 2026 forecast is produced.

## Files

- [Executed notebook](../../../notebooks/simple_gnn_loss_tuning.ipynb)
- [Full84 pruning/loss comparison](../simple_gnn_all_pruning_losses/README.md)
- [Before/after table](comparison.csv), [all metrics](metrics_by_year.csv), [pooled metrics](aggregate_metrics.csv)
- [Frozen loss choices](selection_before_test.json), [candidate grid/provenance](manifest.json)
- [Learning/init/sample checks](learning_checks.csv), [ranked predictions](top1000_predictions.csv)
- [Saved-output verification](verification.json)

Rebuild this report with `.venv/bin/python -m src.simple_gnn_loss_tuning_report`.
