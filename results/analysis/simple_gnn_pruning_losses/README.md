# Simple GNN: logical pruning × loss × history

Completed all 12 settings: 1/3/5/10-year history × plain BCE, weighted BCE and focal loss. There are 24 new fits: 12 development fits and 12 final fits. **The model is the original minimal two-layer GCN + GRUCell + symmetric MLP, with no explicit historical pair features or sector-enriched graph edges.**

Validation selected **1-year Focal** (9/300 validation hits). This frozen setting finds **5/300** across 2023–2025 and **3/100** in 2025. Every setting is shown below; test results do not replace the validation choice. Single-seed results on reused evaluation years are exploratory.

## Test comparison

`hits100_pooled` is correct pairs in 300 predictions, 100 per year across 2023–2025. `hits500`/`hits1000` use 500/1000 predictions per year. Precision and recall are fractions. Recall includes all eligible known-endpoint positives, including those discarded by pruning.

|   window | loss         |   hits100_2025 |   precision100_2025 |   recall100_2025 |   hits100_pooled |   first_hits100_pooled |   hits500 |   hits1000 |
|---------:|:-------------|---------------:|--------------------:|-----------------:|-----------------:|-----------------------:|----------:|-----------:|
|        1 | bce          |              1 |                0.01 |       0.00543478 |                3 |                      0 |         5 |          8 |
|        1 | focal        |              3 |                0.03 |       0.0163043  |                5 |                      1 |        15 |         18 |
|        1 | weighted_bce |              2 |                0.02 |       0.0108696  |                4 |                      0 |         6 |          8 |
|        3 | bce          |              0 |                0    |       0          |                3 |                      2 |         5 |         11 |
|        3 | focal        |              0 |                0    |       0          |                0 |                      0 |         1 |          2 |
|        3 | weighted_bce |              1 |                0.01 |       0.00543478 |                6 |                      1 |        21 |         26 |
|        5 | bce          |              0 |                0    |       0          |                1 |                      1 |         2 |          4 |
|        5 | focal        |              0 |                0    |       0          |                0 |                      0 |         1 |          2 |
|        5 | weighted_bce |              0 |                0    |       0          |                0 |                      0 |         5 |          9 |
|       10 | bce          |              0 |                0    |       0          |                0 |                      0 |         5 |          6 |
|       10 | focal        |              0 |                0    |       0          |                0 |                      0 |         1 |          2 |
|       10 | weighted_bce |              0 |                0    |       0          |                0 |                      0 |         3 |          8 |

![Loss and history comparison](loss_history_comparison.png)

## Logical pruning and 2025 coverage

Keep a pair if the companies share at least one historical sector division **or either company has no division profile**. Two companies with known, disjoint profiles are excluded, even if they shared a case previously. Profiles use only case dates in [Y-W,Y), as do graph inputs. The rule is fixed from the earlier pruning work; it is not retuned here.

|   window |   full_candidates |   candidates |   candidate_reduction |   positives |   retained_positives |   filter_recall |
|---------:|------------------:|-------------:|----------------------:|------------:|---------------------:|----------------:|
|        1 |       9.99203e+07 |  9.95854e+07 |            0.00335233 |         184 |                  164 |        0.891304 |
|        3 |       9.99203e+07 |  9.75437e+07 |            0.023785   |         184 |                  162 |        0.880435 |
|        5 |       9.99203e+07 |  9.39641e+07 |            0.0596093  |         184 |                  153 |        0.831522 |
|       10 |       9.99203e+07 |  8.02438e+07 |            0.196922   |         184 |                  148 |        0.804348 |

These counts explain how much pruning removes before the neural ranking. Unknown-profile fallback may keep many pairs. Case sectors are derived participation information, not verified company industries; mixed source-code revisions are not harmonized.

## Loss definitions

- Plain BCE: `binary_cross_entropy_with_logits`.
- Weighted BCE: positive terms multiplied by 5, negative terms unchanged.
- Focal: `alpha_t * (1-p_t)^gamma * BCE`, with positive alpha = .25, negative alpha = .75, gamma = 1. This matches the new GNN loss comparison, rather than the separately tuned logistic model.

## Matched protocol

Hidden 16; 20 epochs; Adam learning rate .01, weight decay .0001; seed 42; 2 CPU threads. These are the simple full-history GNN's original settings. No dropout, explicit pair-history decoder features, feature ablation, or added change inputs. Sector metadata controls eligibility only; the graph keeps its original company/case/sector/regulation construction.

Development targets 1991–2019 and validation 2020–2022. After validation selection was written, each setting was refit on 1991–2022 and held fixed for all 2023–2025 test years. For a later target, its graph inputs may include earlier test-year observations; fitted weights remain frozen through 2022. Available graphs begin in 1990; early windows are shortened without padding.

For each year/window, use all retained positives and up to 20 uniformly sampled retained negatives per positive. Losses share exact pair identities and initial model weights, checked by hashes. Initial state is reset to seed 42 for every fit. Training loss numbers have different weighting/scales and should not be compared directly across loss families.

Company identity eligibility and repeat labels use all history before the target year. The target includes repeated and first-time shared-case relationships, not acquisition direction. Companies never observed before the target are excluded. At evaluation every retained pair is scored; negative sampling is used only in training. Rankings use score then alphabetical pair order. Selection uses pooled validation hits100, then hits1000, then smaller window, then loss name.

## Validation

|   window | loss         |   hits100 |   hits500 |   hits1000 |
|---------:|:-------------|----------:|----------:|-----------:|
|        1 | bce          |         2 |         7 |          8 |
|        1 | focal        |         9 |        20 |         29 |
|        1 | weighted_bce |         3 |         6 |         12 |
|        3 | bce          |         3 |        10 |         15 |
|        3 | focal        |         0 |         0 |          1 |
|        3 | weighted_bce |         5 |        22 |         30 |
|        5 | bce          |         4 |         9 |         13 |
|        5 | focal        |         0 |         1 |          4 |
|        5 | weighted_bce |         0 |         7 |         14 |
|       10 | bce          |         2 |         3 |          4 |
|       10 | focal        |         1 |         1 |          1 |
|       10 | weighted_bce |         0 |         2 |          8 |

## Earlier unpruned simple GNN

The earlier full-history simple GNN used the same input file and plain BCE. Its saved 2025 top 100 results are below. The new runs change training and evaluation candidate filtering; weighted/focal runs also change the loss. This is a contextual comparison, not a fresh paired replay of the old checkpoints.

|   window |   hits_at_100 |   precision_at_100 |   recall_at_100 |
|---------:|--------------:|-------------------:|----------------:|
|        1 |             0 |                  0 |               0 |
|        3 |             0 |                  0 |               0 |
|        5 |             0 |                  0 |               0 |
|       10 |             0 |                  0 |               0 |

## Verification

The unit tests check temporal isolation, filter coverage, stable loss values/gradients, matched initialization, graph learning, and saved-model score symmetry/reloading. The [saved-output audit](audit_saved_results.py) independently reconstructs sector profiles, candidate counts and labels; verifies all exported ranking metrics; reloads all 24 checkpoints and checks 720 saved scores. Its results are in [verification.json](verification.json). The audit does not independently rerank the entire retained population.

## Files and rerun

- [Notebook](../../../notebooks/simple_gnn_pruning_losses.ipynb)
- [Experiment implementation](../../../src/simple_gnn_pruning_losses.py)
- [Correct top100 pairs and case IDs](correct_top100_predictions.csv)
- [Comparison table](comparison.csv), [yearly metrics](metrics_by_year.csv), [pooled metrics](aggregate_metrics.csv)
- [Frozen selection](selection_before_test.json), [source/data hashes and protocol](manifest.json)
- [Matched samples and learning checks](learning_checks.csv), [training counts](training_samples.csv), [graph counts](graph_counts.csv)
- [Top 1000 predictions per setting/year](top1000_predictions.csv); `model_through*_*.pt` and `loss_through*_*.csv` hold fitted states and losses.

From the SNAM directory: `.venv/bin/python -m src.simple_gnn_pruning_losses_report` rebuilds this report. To train again without overwriting this completed run, call `run_experiment(Path("results/analysis/<new-name>"))` in the experiment module under a two-thread PyTorch/threadpool context, then pass that directory to `build_report`.

No 2026 forecast was produced. Scores are not calibrated event probabilities. This study does not establish a generally superior loss or history length.
