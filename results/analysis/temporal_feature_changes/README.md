# Temporal GNN: graph changes and feature reduction

**All prediction models are sector-enriched GCN–GRUs.** This is a controlled comparison with five-year history, the fixed division-match OR missing-history candidate filter, and identical sampled training pairs.

The target is whether two historically known companies participate together in at least one merger case during the following calendar year, including repeated relationships. It does not identify a directed acquirer–target transaction.

## Four main results

| method                          |   correct_2025 |   first_time_2025 |   correct_2023_2025 |   first_time_2023_2025 |   precision_2025 |   recall_2025 |   correct_2023_2025_top500_per_year |   correct_2023_2025_top1000_per_year |   first_time_2023_2025_top1000_per_year |
|:--------------------------------|---------------:|------------------:|--------------------:|-----------------------:|-----------------:|--------------:|------------------------------------:|-------------------------------------:|----------------------------------------:|
| Current GNN                     |              4 |                 0 |                  16 |                      0 |             0.04 |     0.0217391 |                                  35 |                                   50 |                                       6 |
| GNN + changes                   |              4 |                 0 |                  16 |                      0 |             0.04 |     0.0217391 |                                  35 |                                   50 |                                       6 |
| GNN with reduced pair features  |              4 |                 0 |                  16 |                      0 |             0.04 |     0.0217391 |                                  30 |                                   48 |                                       5 |
| Reduced pair features + changes |              4 |                 0 |                  16 |                      0 |             0.04 |     0.0217391 |                                  30 |                                   46 |                                       5 |

Top100/year means300 predictions pooled over2023–2025; top500/year means1500; top1000/year means3000. None of the tested variants improves pooled recovery at those budgets. Reduced and combined variants tie the baseline at top100 but recover fewer true pairs at larger budgets.

![Feature comparison](feature_comparison.png)

Validation selected **combined** among the four methods. The reduced-feature candidate removes **activity**, columns[0, 1, 2, 3], chosen on2020–2022 validation only. The combined model removes those same columns and adds graph changes. Test outcomes do not replace these frozen decisions.

## Validation feature-removal trials

| policy                     |   hits100 |   hits1000 |   kept_pair_features |
|:---------------------------|----------:|-----------:|---------------------:|
| without_activity           |        41 |         92 |                    7 |
| without_pair_history       |        32 |         84 |                    9 |
| without_duplicate_activity |        27 |         93 |                    9 |
| without_recency            |        27 |         93 |                    9 |
| without_structure          |        19 |         67 |                    8 |

Five reductions were tried: all activity columns[0,1,2,3], recency/gaps[6,7], structure/shared-neighbor features[4,5,8], previous pair frequency/recency[9,10], and duplicate-only activity[2,3]. The duplicate-only columns exactly repeat[0,1] within a five-year history. Reduced features refers to the explicit pair decoder inputs; graph node descriptors remain unchanged. Removing a group successfully is evidence about this model/run, not proof the information is universally irrelevant.

## What changed between graphs

Each annual company node receives eight change inputs before graph messages: signed log change in case count; log numbers of newly observed, absent and continuing partners; log numbers of newly observed, absent and continuing sector divisions; and a previous-graph-available flag. Counts compare consecutive years with aligned company identities and deduplicated partners/sectors. A partner absent this year is not assumed to have ended a relationship. Changes refer to the preceding year, not first-ever observations.

Count features use log1p/5; the case-count difference preserves its sign. The first graph in each lookback has zero change features, because the preceding graph lies outside the fixed history. The added input is a learned8→16 projection into company representations before the existing company–case/sector graph messages and GRU. It does not replace graph processing.

## Training and controls

Hidden16,25 epochs, dropout.1, Adam lr.001/weight_decay.001, seed42, two CPU threads. Development targets1991–2019; validation2020–2022; final refit1991–2022; exploratory test2023–2025. Same candidate filter, training-pair identities, original eleven-column scaling statistics and full-population evaluation across methods. Features are dropped after preprocessing; surviving columns therefore keep identical scaling.

The baseline reuses the exact prior same-setting neural checkpoints after checking source/data hashes and exact scaling statistics. An attempted fresh baseline replay matched scaler statistics and almost matched losses but did not reproduce weights bitwise; that replay was stopped before validation and is not used as the control. There are10 new neural fits,2 reused baseline checkpoints, and one additional saved alias of the selected reduction’s development checkpoint. The alias is not a separate fit.

Removal selection: pooled validation hits100, then hits1000, fewer retained pair features, then name. The combined method uses that same selected group rather than choosing another removal. Final method selection uses validation hits100, then hits1000, then name, frozen before test evaluation. All four main methods are reported.

## Validation and test detail

| phase      | policy   |   hits100 |   first_hits100 |   hits500 |   first_hits500 |   hits1000 |   first_hits1000 |   precision100 |   recall100 |
|:-----------|:---------|----------:|----------------:|----------:|----------------:|-----------:|-----------------:|---------------:|------------:|
| test       | baseline |        16 |               0 |        35 |               3 |         50 |                6 |      0.0533333 |   0.0311891 |
| test       | changes  |        16 |               0 |        35 |               3 |         50 |                6 |      0.0533333 |   0.0311891 |
| test       | combined |        16 |               0 |        30 |               1 |         46 |                5 |      0.0533333 |   0.0311891 |
| test       | reduced  |        16 |               0 |        30 |               1 |         48 |                5 |      0.0533333 |   0.0311891 |
| validation | baseline |        36 |               0 |        73 |               3 |         97 |                9 |      0.12      |   0.0609137 |
| validation | changes  |        36 |               0 |        70 |               3 |         95 |                8 |      0.12      |   0.0609137 |
| validation | combined |        41 |               0 |        67 |               1 |         92 |                5 |      0.136667  |   0.0693739 |
| validation | reduced  |        41 |               0 |        68 |               1 |         92 |                6 |      0.136667  |   0.0693739 |

Every retained candidate is scored, without negative sampling at evaluation. Top100/500/1000 rankings use score then alphabetical pair order. Recall includes eligible positives excluded by the fixed filter. Known-endpoint eligibility uses all earlier history, while graph features and changes use only the five-year lookback.

## Verification and limits

39 metric rows and39,000 exported pairs were checked. Candidate counts were independently reconstructed through division-clique unions and missing-profile counts; actual future/history labels and ranking/hit counts were replayed. Both baseline weight sets and baseline ranking metrics match prior saved results. Every saved neural checkpoint was reloaded and10 exported scores checked. This is not a second exhaustive scoring to independently prove global top1000 completeness. Graph gradients and change-input gradients were checked during fitting.

One seed, different parameter counts between variants, reused evaluation years and a previously selected history/filter: results are exploratory and do not establish statistical significance or an independent performance improvement. Sector profiles describe case participation, not verified company industries. Source taxonomy revisions, retrospective entity normalization and metadata availability remain unresolved. Previously unseen companies and partial2026 are excluded. Sampled-training scores are uncalibrated.

## Reproduce

From SNAM: `.venv/bin/python -u -m src.temporal_feature_changes`, then `.venv/bin/python -m src.temporal_feature_changes_report`. The executed notebook loads saved results by default; RUN_TRAINING=True repeats the experiment. Existing datasets and earlier experiments are preserved.
