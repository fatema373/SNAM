# Full-population temporal retraining: first-time and repeated relationships

Completed 31 October 2026. Both tasks were retrained independently and evaluated on every eligible known-company pair. No activity filter, retrieval shortlist, sampled evaluation negatives or top-100 metric is used. Model and threshold choices were fixed using the preceding year before each forecast was scored.

## Results

Average precision measures the full ranking and is the primary statistic. It is averaged equally across forecast years 2015, 2020, and 2025 and training seeds 42, 43, and 44. Precision, recall and F1 use frozen validation thresholds: counts are pooled across the three forecast years within each seed, then the metrics are averaged across seeds. The thresholds do not select a fixed number of predictions. Average precision is a ranking score on a zero-to-one scale, not overall classification accuracy.

### First-time relationships

| Model | Average precision | Seed range of mean average precision | Precision | Recall | F1 score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.000116 | 0.000115–0.000117 | 0.082% | 1.353% | 0.001552 |
| Temporal Graph Neural Network with pair features | 0.000068 | 0.000057–0.000073 | 0.015% | 2.802% | 0.000308 |
| Feature-only Neural Network | 0.000061 | 0.000059–0.000063 | 0.020% | 6.184% | 0.000386 |

Each final model/seed scores **204,576,459 pair-year candidates**, containing **345 positive pair-years**, across the three forecast origins. Every positive is inside the task population.

### Repeated relationships

| Model | Average precision | Seed range of mean average precision | Precision | Recall | F1 score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.034735 | 0.034735–0.034735 | 5.085% | 11.111% | 0.069767 |
| Temporal Graph Neural Network with pair features | 0.017611 | 0.005612–0.025358 | 1.866% | 6.584% | 0.028973 |
| Feature-only Neural Network | 0.005743 | 0.005025–0.006868 | 0.437% | 10.700% | 0.008390 |

Each final model/seed scores **51,114 pair-year candidates**, containing **81 positive pair-years**, across the three forecast origins. Every positive is inside the task population.

## Yearly results

| task       |   year | model                                            |   average_precision |   average_precision_min |   average_precision_max |   precision |   recall |       f1 |   true_positive |   false_positive |   false_negative |   true_negative |   candidates |   positives |
|:-----------|-------:|:-------------------------------------------------|--------------------:|------------------------:|------------------------:|------------:|---------:|---------:|----------------:|-----------------:|-----------------:|----------------:|-------------:|------------:|
| first_time |   2015 | Feature-only Neural Network                      |            4.6e-05  |                4.6e-05  |                4.6e-05  |    0.000177 | 0.083333 | 0.00035  |        7.33333  |       64537      |         80.6667  |     3.87176e+07 |     38782176 |          88 |
| first_time |   2015 | Temporal Graph Neural Network with pair features |            4.1e-05  |                3.7e-05  |                4.5e-05  |    0.000123 | 0.041667 | 0.000246 |        3.66667  |       30541      |         84.3333  |     3.87515e+07 |     38782176 |          88 |
| first_time |   2015 | Logistic Regression                              |            0.000102 |                0.000101 |                0.000103 |    0.000461 | 0.011364 | 0.000886 |        1        |        2173.33   |         87       |     3.87799e+07 |     38782176 |          88 |
| first_time |   2020 | Feature-only Neural Network                      |            8.3e-05  |                7e-05    |                9.5e-05  |    0.000197 | 0.08805  | 0.000391 |        9.33333  |      102059      |         96.6667  |     6.57933e+07 |     65895467 |         106 |
| first_time |   2020 | Temporal Graph Neural Network with pair features |            0.000102 |                8.2e-05  |                0.000117 |    0.000166 | 0.037736 | 0.000331 |        4        |       23587      |        102       |     6.58718e+07 |     65895467 |         106 |
| first_time |   2020 | Logistic Regression                              |            0.000118 |                0.000116 |                0.000121 |    0.001055 | 0.031447 | 0.002041 |        3.33333  |        3158.67   |        102.667   |     6.58922e+07 |     65895467 |         106 |
| first_time |   2025 | Feature-only Neural Network                      |            5.5e-05  |                4.8e-05  |                6.9e-05  |    0.00014  | 0.030905 | 0.000278 |        4.66667  |       21802.7    |        146.333   |     9.98769e+07 |     99898816 |         151 |
| first_time |   2025 | Temporal Graph Neural Network with pair features |            5.9e-05  |                5.3e-05  |                7e-05    |    0.000228 | 0.013245 | 0.000449 |        2        |        8881.33   |        149       |     9.98898e+07 |     99898816 |         151 |
| first_time |   2025 | Logistic Regression                              |            0.000128 |                0.000127 |                0.000128 |    0.000877 | 0.002208 | 0.001255 |        0.333333 |         342      |        150.667   |     9.98983e+07 |     99898816 |         151 |
| repeat     |   2015 | Feature-only Neural Network                      |            0.005581 |                0.00451  |                0.00747  |    0.003991 | 0.47619  | 0.007912 |        6.66667  |        1689      |          7.33333 | 10957           |        12660 |          14 |
| repeat     |   2015 | Temporal Graph Neural Network with pair features |            0.00169  |                0.001584 |                0.001899 |    0        | 0        | 0        |        0        |          14.6667 |         14       | 12631.3         |        12660 |          14 |
| repeat     |   2015 | Logistic Regression                              |            0.005002 |                0.005002 |                0.005002 |    0        | 0        | 0        |        0        |           6      |         14       | 12640           |        12660 |          14 |
| repeat     |   2020 | Feature-only Neural Network                      |            0.006219 |                0.005198 |                0.008098 |    0.004838 | 0.019608 | 0.007751 |        0.666667 |         124      |         33.3333  | 16796           |        16954 |          34 |
| repeat     |   2020 | Temporal Graph Neural Network with pair features |            0.011621 |                0.006668 |                0.014977 |    0.013791 | 0.068627 | 0.022949 |        2.33333  |         126.333  |         31.6667  | 16793.7         |        16954 |          34 |
| repeat     |   2020 | Logistic Regression                              |            0.042664 |                0.042664 |                0.042664 |    0.044776 | 0.176471 | 0.071429 |        6        |         128      |         28       | 16792           |        16954 |          34 |
| repeat     |   2025 | Feature-only Neural Network                      |            0.005429 |                0.005037 |                0.005881 |    0.008315 | 0.040404 | 0.013777 |        1.33333  |         159      |         31.6667  | 21308           |        21500 |          33 |
| repeat     |   2025 | Temporal Graph Neural Network with pair features |            0.039522 |                0.00827  |                0.059515 |    0.028791 | 0.090909 | 0.040997 |        3        |         137.667  |         30       | 21329.3         |        21500 |          33 |
| repeat     |   2025 | Logistic Regression                              |            0.056538 |                0.056538 |                0.056538 |    0.081081 | 0.090909 | 0.085714 |        3        |          34      |         30       | 21433           |        21500 |          33 |

## Time splits and model training

| Forecast | Development targets | Validation | Final refit targets |
|---|---|---|---|
| 2015 | 1991–2013 | 2014 | 1991–2014 |
| 2020 | 1991–2018 | 2019 | 1991–2019 |
| 2025 | 1991–2023 | 2024 | 1991–2024 |

Each annual input uses dates strictly before its own January 1 cutoff. Later folds may use observations from earlier forecast years because those observations are available at the later origin; no fold trains on its own forecast year or later labels. Partial 2026 is excluded. This tests several historical periods rather than randomly placing future years into a past forecast’s training. The selected three forecast years do not constitute an evaluation of every historical year.

- First-time candidates are all unordered pairs of historically known companies that have never shared a case. Training retains every positive, with five uniform and five historical same-sector/shared-neighbor negatives per positive, with uniform fallback when necessary. There is no recent-activity filter on the training positives or uniform negative population.
- Repeat candidates are every previously linked pair, including inactive companies. Every positive and negative candidate is retained in training as well as evaluation. All-negative historical years are retained for every model family.
- All three families receive the same eleven symmetric historical pair features and training rows within a task/fold/seed. The graph model also receives annual company–case–sector graphs and their node attributes; it is a larger model with additional raw information. Shared pair features do not imply identical total information or parameter counts.
- Logistic Regression tries regularization strengths 0.001, 0.01, and 0.1. The Feature-only Neural Network has width 32. The Temporal Graph Neural Network has width 32 and tries three- or five-year historical graph sequences, advancing one year at a time. Neural models use 50 epochs, Adam learning rate 0.001, weight decay 0.001, and dropout 0.1. Company, case and sector nodes use the existing input descriptors and relation-specific messages, with a Gated Recurrent Unit over annual snapshots. Neural optimization uses annual batches; Logistic Regression optimizes its global regularized objective.
- Validation seed 42 selects each family’s settings by full-population average precision. Its F1-maximizing score threshold is frozen, with higher threshold breaking ties, before final refits with seeds 42, 43, and 44. The same frozen threshold transfers across refits/seeds, which can introduce calibration drift. A default threshold 0.5 is not assumed. Scores are uncalibrated logits, not annual probabilities.

## Full-population metric computation

Pairs are exhaustively enumerated in canonical batches of 131,072. A preliminary pass scores positive-containing batches in the identical numerical batch context; the full pass then scores every candidate and confirms exact positive-score agreement. Candidate/score hashes, actual population totals and positive-pair scores are saved. Candidate counts at every positive-score threshold produce exact average precision with standard tie handling, without score binning or sampled negatives. These recall-changing thresholds also suffice to find the exact F1 optimum; adding negatives without another positive cannot improve F1.

The saved precision–recall curves contain recall-changing thresholds and the decision threshold. Intermediate thresholds containing only negatives are compressed out; no candidates are excluded from their counts. Every predicted-positive test pair is exported, and all other candidates contribute to false-negative/true-negative counts. First-time candidates can number nearly 100 million in a year.

## Verification and interpretation

Verified 90 complete evaluations and 54 final model reloads. Candidate counts match independent known-company population formulas; both task populations partition the entire known-company pair set. Candidate digests agree across models and seeds. Training-row totals match shared sample audits, including all-negative repeat years. Positive labels/case assignments, frozen settings/thresholds, predicted-positive exports and full confusion counts were replayed. Repeat-task average precision was independently recomputed with scikit-learn on its entire population. First-time average precision was independently reconstructed from full-population rank sufficient statistics; the billion-row evaluation was not run a second time. Input and source hashes are unchanged. All 86 project tests passed.

The prior top-100 results and recent-activity-filtered results are not directly comparable with these metrics or populations. The forecast years differ from the earlier 2023–2025-only comparison. Some years and modelling choices have previously been examined, so this remains exploratory and supplies no new untouched final test. Validation uses one year and one seed per fold; threshold transfer and changing class prevalence can make classification metrics unstable. Seed ranges describe training variability, not statistical confidence intervals. A graph-model advantage would support the complete model, not isolate connectivity alone from its extra inputs and parameters. Unknown future companies remain outside the known-company target; source dates, identities and historical metadata availability retain their earlier limitations.

## Files

- [Summary](summary.csv)
- [Yearly results](yearly_results.csv)
- [All validation and test metrics](all_metrics.csv)
- [Frozen test thresholds](frozen_test_thresholds.csv)
- [Verification](verification.json)
- [Comparison chart](comparison.png)
- [Precision–recall curves](precision_recall.png)
- Each task/year folder contains frozen validation choices, newly fitted checkpoints, complete test predicted-positive pair files, positive scores, compressed curves and exhaustive candidate counts.

Reproduce from SNAM: `.venv/bin/python -u -m src.full_population_experiment --task first_time`, `.venv/bin/python -u -m src.full_population_experiment --task repeat`, then `.venv/bin/python -m src.full_population_report`.
