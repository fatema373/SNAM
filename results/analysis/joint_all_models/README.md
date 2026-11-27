# Joint training: all six model families, full populations

Completed 31 October 2026. All six families were freshly trained on first-time and repeated relationships together. The temporal graph model is tested with one output and with two task outputs sharing the same encoder. The Graph Convolutional Network with historical text and the Dynamic Graph Transformer are included under the revised exhaustive protocol.

## Full-population average precision

Higher is better. Values are means across forecast years 2015, 2020, and 2025 and final training seeds 42, 43, and 44. These are ranking scores, not overall classification accuracy. Each model/seed evaluates 204,627,573 combined pair-years: 204,576,459 first-time candidates and 51,114 repeated candidates. There are 426 combined positives: 345 first-time and 81 repeated. No activity filter, shortlist, sampled evaluation negatives or fixed top-count primary metric is used.

| Model | Combined | First-time | Repeated |
|---|---:|---:|---:|
| Joint Logistic Regression | 0.000751 | 0.000086 | 0.003103 |
| Joint Feature-only Neural Network | 0.001263 | 0.000056 | 0.005866 |
| Joint Temporal Graph Neural Network — one output | 0.001217 | 0.000052 | 0.005428 |
| Shared Temporal Graph Neural Network — two outputs | 0.001906 | 0.000051 | 0.008963 |
| Graph Convolutional Network with historical text and pair features | 0.000941 | 0.000037 | 0.004489 |
| Dynamic Graph Transformer with patching and pair features | 0.001345 | 0.000047 | 0.006540 |

## Precision, recall and F1 at frozen thresholds

Each view has its own threshold selected using validation F1 before test scoring. Counts are pooled across the three origins within each seed, then metrics are averaged across seeds. The combined threshold differs from the thresholds for the individual tasks, so combined confusion counts need not equal the sum of the separate-view decision counts.

### Combined relationships

| Model | Average precision | Precision | Recall | F1 score | Seed range of mean average precision |
|---|---:|---:|---:|---:|---:|
| Joint Logistic Regression | 0.000751 | 0.380% | 3.756% | 0.006906 | 0.000746–0.000760 |
| Joint Feature-only Neural Network | 0.001263 | 0.886% | 2.034% | 0.012234 | 0.001103–0.001450 |
| Joint Temporal Graph Neural Network — one output | 0.001217 | 0.701% | 1.408% | 0.009281 | 0.001017–0.001461 |
| Shared Temporal Graph Neural Network — two outputs | 0.001906 | 0.759% | 0.626% | 0.006497 | 0.001687–0.002166 |
| Graph Convolutional Network with historical text and pair features | 0.000941 | 0.504% | 3.130% | 0.008659 | 0.000800–0.001032 |
| Dynamic Graph Transformer with patching and pair features | 0.001345 | 1.290% | 1.017% | 0.010828 | 0.000962–0.001835 |
### First-time relationships

| Model | Average precision | Precision | Recall | F1 score | Seed range of mean average precision |
|---|---:|---:|---:|---:|---:|
| Joint Logistic Regression | 0.000086 | 0.056% | 0.580% | 0.001024 | 0.000086–0.000087 |
| Joint Feature-only Neural Network | 0.000056 | 0.008% | 4.348% | 0.000163 | 0.000048–0.000072 |
| Joint Temporal Graph Neural Network — one output | 0.000052 | 0.013% | 3.478% | 0.000264 | 0.000050–0.000056 |
| Shared Temporal Graph Neural Network — two outputs | 0.000051 | 0.016% | 3.671% | 0.000327 | 0.000049–0.000053 |
| Graph Convolutional Network with historical text and pair features | 0.000037 | 0.006% | 4.058% | 0.000117 | 0.000036–0.000038 |
| Dynamic Graph Transformer with patching and pair features | 0.000047 | 0.009% | 5.217% | 0.000182 | 0.000043–0.000051 |
### Repeated relationships

| Model | Average precision | Precision | Recall | F1 score | Seed range of mean average precision |
|---|---:|---:|---:|---:|---:|
| Joint Logistic Regression | 0.003103 | 0.416% | 19.753% | 0.008147 | 0.003081–0.003139 |
| Joint Feature-only Neural Network | 0.005866 | 0.886% | 10.700% | 0.016313 | 0.005257–0.006526 |
| Joint Temporal Graph Neural Network — one output | 0.005428 | 1.405% | 2.881% | 0.018470 | 0.004572–0.006448 |
| Shared Temporal Graph Neural Network — two outputs | 0.008963 | 0.880% | 2.881% | 0.012773 | 0.008063–0.010246 |
| Graph Convolutional Network with historical text and pair features | 0.004489 | 0.504% | 16.461% | 0.009772 | 0.003769–0.004984 |
| Dynamic Graph Transformer with patching and pair features | 0.006540 | 0.854% | 2.881% | 0.012485 | 0.004664–0.008852 |

## Comparison with earlier separate training

| model                                            | view       |   separate_training_average_precision |   joint_training_average_precision |   difference |
|:-------------------------------------------------|:-----------|--------------------------------------:|-----------------------------------:|-------------:|
| Joint Logistic Regression                        | first_time |                              0.000116 |                           8.6e-05  |    -3e-05    |
| Joint Logistic Regression                        | repeat     |                              0.034735 |                           0.003103 |    -0.031632 |
| Joint Feature-only Neural Network                | first_time |                              6.1e-05  |                           5.6e-05  |    -5e-06    |
| Joint Feature-only Neural Network                | repeat     |                              0.005743 |                           0.005866 |     0.000123 |
| Joint Temporal Graph Neural Network — one output | first_time |                              6.8e-05  |                           5.2e-05  |    -1.5e-05  |
| Joint Temporal Graph Neural Network — one output | repeat     |                              0.017611 |                           0.005428 |    -0.012183 |

These reference rows use the same forecast years and full populations. However, joint training adds the other task, task-balanced loss weighting, combined-average-precision configuration selection and a validation-selected cross-task score offset. The differences describe these complete pipelines, not a pure causal test of shared representations alone. The two-output comparison shares both training examples and the temporal encoder design with the one-output version, with two different output heads. Text and transformer models did not previously have a completed full-population result to reuse.

## Data, model and time rules

- Every training year combines the exact prior full-population protocol’s first-time samples (all known positives plus five uniform and five historical hard negatives per positive) and all historical repeated-pair candidates, including all-negative years. Rows and eleven symmetric pair features match across all six families. Loss weights give each available stratum equal total weight within its year. Logistic Regression receives the same weights, including weighted feature scaling.
- First-time and repeat membership are known from history. The two-output model uses the first-time head for a historically unlinked pair and the repeat head for a historical pair. Both heads send gradients through the shared temporal graph encoder. It never uses a future outcome to choose a head.
- Forecast 2015 uses development targets 1991–2013 and validation 2014, then refits through 2014. Forecast 2020 uses development through 2018 and validation 2019, then refits through 2019. Forecast 2025 uses development through 2023 and validation 2024, then refits through 2024. Each input uses only dates before its own annual cutoff; graph windows advance one year at a time. Partial 2026 is unused.
- Joint Logistic Regression tries regularization 0.001, 0.01 and 0.1. The feature-only network has width 32. One-/two-output temporal graph models use relation-specific company–case–sector messages and a Gated Recurrent Unit, trying three-/five-year histories. Other neural models have 50 epochs with Adam learning rate 0.001, weight decay 0.001 and dropout 0.1.
- The Graph Convolutional Network has two graph convolution layers on a three-year company co-participation graph with normalized self-loops. It receives 64 hashed historical sector-description word/bigram features and four historical activity descriptors per company, plus the same eleven pair features in its decoder. Full legal-document text is unavailable, so this is a historical-sector-text adaptation.
- The Dynamic Graph Transformer follows the DyGFormer design with 32 interactions (self plus up to 31 partners), patches of 32, four channels of width eight, two attention layers and two heads. Channels encode historical node features, event size, time gaps and pair-dependent neighbor co-occurrence. It receives the same pair features in its decoder and trains for 20 epochs. The changed patch size is explicit; it is a compact adaptation rather than the authors’ benchmark configuration.
- Transformer caching is algebraically exact: pair-independent token channels and within-history counts are reused; when there is no historical common neighbor or earlier link, cross-history counts are zero. Potentially overlapping pairs recompute actual pair-dependent tokens. Joint attention and the pair decoder still execute for every candidate; this is not shortlist reranking or sampled evaluation. Cached/uncached trained-model scores are checked within 0.00001.
- Model settings and the additive repeat-score offset are selected solely by combined validation average precision. Every family receives the same offset search: −6, −3, 0, 3, 6, 9. Ties favor smaller absolute offset and simpler settings. This makes cross-task ordering explicit when outputs and sampling prevalences differ. Within-stratum ordering is preserved by a constant shift. Scores remain uncalibrated ranking logits, not annual probabilities.
- After settings and offset selection, separate validation F1-maximizing thresholds are fixed for all three views. These seed-42 thresholds transfer to refits and other seeds, so calibration drift can affect classification results. No test outcome changes a setting, offset or threshold.

## Known-company coverage

|   year |   known_companies |   all_observed_future_pairs |   known_company_positive_pairs |   first_time_positive_pairs |   repeated_positive_pairs |   pairs_involving_unseen_companies |
|-------:|------------------:|----------------------------:|-------------------------------:|----------------------------:|--------------------------:|-----------------------------------:|
|   2015 |              8809 |                         799 |                            102 |                          88 |                        14 |                                697 |
|   2020 |             11482 |                         847 |                            140 |                         106 |                        34 |                                707 |
|   2025 |             14137 |                         896 |                            184 |                         151 |                        33 |                                712 |

The complete evaluation population covers every historically known company pair. Pairs involving a company first observed during the forecast year are outside that defined task and are disclosed above, rather than silently counted as predictable known-company pairs. No recent-activity restriction is applied to known companies.

## Limits and verification

A larger combined score can come mainly from repeated relationships, which have much higher prevalence than first-time pairs. Always inspect both separate task columns. Seed ranges describe training variability and are not confidence intervals. Histories and modelling choices have previously been examined, so these remain exploratory results rather than a new untouched final test. Additional graph/text inputs and parameter counts differ across families; a win does not isolate graph connectivity alone. Metadata availability, case-derived sector labels, entity cleaning, the annual forecast horizon and exclusion of future unseen companies retain their earlier limits.

Verified all 84 validation/test model evaluations, all 252 view-specific metric rows and all 54 final checkpoint reloads. Complete identity grids, source/input hashes, shared training row counts, actual positive/case mappings, full population counts and candidate digests, frozen model/offset/threshold choices, and all exported test decisions/confusion counts are checked. Repeat average precision is independently recomputed over every repeated candidate. Combined and first-time average precision are reconstructed from exact full-population rank sufficient statistics; the billion-row first-time evaluation is not run a second time. Transformer cache checks cover all nine final trained checkpoints.

## Files

- [Average precision comparison](average_precision_comparison.csv)
- [Full summary](summary.csv)
- [Yearly results](yearly_results.csv)
- [All validation and test metrics](all_metrics.csv)
- [Prior separate-training references](prior_separate_training_reference.csv)
- [Known-company coverage](known_company_coverage.csv)
- [Verification](verification.json)
- [Comparison chart](comparison.png)
- [Precision–recall curves](precision_recall.png)
- Forecast folders contain every newly fitted model, frozen per-family choices, all actual-positive scores, exact rank-count arrays and every predicted-positive test pair for each of the three views.

Run from SNAM: `.venv/bin/python -u -m src.joint_experiment`, followed by `.venv/bin/python -m src.joint_report`.
