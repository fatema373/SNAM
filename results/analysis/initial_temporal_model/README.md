# Initial temporal model results

## Observed results: initial run, 27 October 2026

**The models show some ranking signal, but performance is not yet good enough to describe as successful prediction.** First-time links are especially difficult. “Any occurrence” here means a next-year co-participation event including repeats, among previously observed participants.

Training/validation followed the chronological specification above. The test years are 2023–2025; each year evaluates all eligible pairs. The primary decision rule selects 100 pairs per year, totaling 300 predictions per task.

| Test measure | First-time links | Any occurrence, including repeats |
|---|---:|---:|
| Eligible positive pair-years | 417 | 533 |
| Correct among 300 top-ranked predictions | 3 | 21 |
| Precision at annual top 100 | 1.00% | 7.00% |
| Recall at annual top 100 | 0.72% | 3.94% |
| Mean annual average precision | 0.140% | 1.429% |
| Mean annual ROC-AUC | 0.9099 | 0.9293 |
| Accuracy at sampled-model default 0.5 cutoff | 99.5203% | 99.6310% |
| Accuracy using annual top-100 decision rule | 99.999711% | 99.999678% |
| Accuracy predicting no links at all | 99.999830% | 99.999783% |

The default accuracy numbers are **not** the percentage of predicted links that are correct. The overwhelming negative class explains why accuracy remains high despite many incorrect predictions. With the top-100 rule, there are 297 false positives for first-time links and 279 for the repeat-inclusive task.

### What the errors show

1. **Repeat predictions dominate the broader task.** Of its 300 top predictions, 296 were historical pairs and only four were previously unlinked. All 21 hits were repeats; none of the four new-pair predictions was correct. Its 7% precision therefore does not establish first-time discovery ability.
2. **First-time ranking is weak.** It finds one correct pair in each year's top 100. The activity and common-neighbor baselines each find two hits across all three years, compared with three for logistic regression: a one-hit advantage is not convincing evidence of a reliable improvement.
3. **The improvement over repeat memory is modest.** The repeat-inclusive model finds 21 hits compared with 16 for pair-frequency/recency memory, 12 for common neighbors and six for activity. These small differences have not been shown statistically reliable.
4. **The raw cutoff overpredicts severely.** At 0.5, the first-time model predicts 1,178,790 positive pair-years but gets only 182 right; the repeat-inclusive model predicts 907,111 and gets 285 right. Uniformly sampled training negatives do not represent the true event prevalence. Scores are not calibrated probabilities, and these thresholds are unsuitable for use as-is.
5. **Prominent firms dominate many false predictions.** For example, CVC–GOLDMAN SACHS is the highest-scoring first-time pair for 2025 but is not observed that year. GOLDMAN SACHS–OTPP, ranked ninth, is observed. This suggests historical activity alone cannot determine which plausible pair actually participates next year; it is an observed pattern, not a proven causal explanation.
6. **Coverage remains narrow.** The repeat-inclusive candidate universe contains 533 of the 2,873 observed test pair-years (18.55%). Unseen endpoints account for the remainder. Of those 533 eligible positives, 417 are first-time and 116 repeats. The 21 top-ranked hits cover only 0.73% of all observed test pair-years.
7. **Performance falls from validation.** First-time top-100 hits decline from 10/300 in validation to 3/300 in test. Repeat-inclusive hits are 19/300 and 21/300 respectively. This supports reporting years separately and avoiding a claim of stable performance from a single favorable split.

### What this means for the professor's question

The dataset is large enough to fit and evaluate a small temporal model, but these experiments do not support a claim that the current graph-only setup predicts first-time links well. Repeat-inclusive prediction performs better, largely by identifying recurrent relationships. More complex modeling should be justified by consistent gains over these simple baselines, not by the high accuracy number.

Next experiments should investigate harder training negatives (such as active firms and historical two-hop candidates), validation-based score calibration or decision thresholds, and attributes available before prediction such as sector similarity. Any harder-negative sampling changes the training distribution and must be documented. Resolve or sensitivity-test the retained identity/date/asset issues before treating performance as substantive evidence. Do not tune further on these already-inspected test years and still call them an untouched holdout.

No dataset corrections were made. The results remain conditional on title-based participant identities and initiation dates; a fully prospective information-availability audit has not been done.

## Annual test results

|   year | task           |   positives |   hits_at_100 |   hits_at_500 |   hits_at_1000 |   precision_at_100 |   recall_at_100 |   average_precision  |   roc_auc |
|-------:|:---------------|------------:|--------------:|--------------:|---------------:|-------------------:|----------------:|--------------------:|----------:|
|   2023 | first_time     |         140 |             1 |             5 |              5 |           0.010000 |        0.007143 |            0.001620 |  0.925298 |
|   2023 | any_occurrence |         181 |             7 |            18 |             21 |           0.070000 |        0.038674 |            0.007694 |  0.942205 |
|   2024 | first_time     |         120 |             1 |             5 |              7 |           0.010000 |        0.008333 |            0.001250 |  0.919155 |
|   2024 | any_occurrence |         157 |             7 |            15 |             20 |           0.070000 |        0.044586 |            0.019185 |  0.938044 |
|   2025 | first_time     |         157 |             1 |             4 |              5 |           0.010000 |        0.006369 |            0.001324 |  0.885289 |
|   2025 | any_occurrence |         195 |             7 |            12 |             16 |           0.070000 |        0.035897 |            0.015979 |  0.907524 |

## Baseline comparison across the three test years

| task           | method           |   tp |   precision_top100 |   recall_top100 |   mean_annual_AP |   mean_annual_ROC_AUC |
|:---------------|:-----------------|-----:|-------------------:|----------------:|-----------------:|----------------------:|
| any_occurrence | activity         |    6 |           0.020000 |        0.011257 |         0.003678 |              0.897629 |
| any_occurrence | common_neighbors |   12 |           0.040000 |        0.022514 |         0.006990 |              0.658897 |
| any_occurrence | logistic         |   21 |           0.070000 |        0.039400 |         0.014286 |              0.929258 |
| any_occurrence | pair_memory      |   16 |           0.053333 |        0.030019 |         0.013432 |              0.609417 |
| first_time     | activity         |    2 |           0.006667 |        0.004796 |         0.000349 |              0.890504 |
| first_time     | common_neighbors |    2 |           0.006667 |        0.004796 |         0.000565 |              0.583928 |
| first_time     | logistic         |    3 |           0.010000 |        0.007194 |         0.001398 |              0.909914 |

## Default 0.5 threshold (uncalibrated sampled-model scores)

| task           |   predicted_positive |   tp |      fp |   fn |        tn |   accuracy |   precision |   recall |       f1 |
|:---------------|---------------------:|-----:|--------:|-----:|----------:|-----------:|------------:|---------:|---------:|
| any_occurrence |               907111 |  285 |  906826 |  248 | 244906475 |   0.996310 |    0.000314 | 0.534709 | 0.000628 |
| first_time     |              1178790 |  182 | 1178608 |  235 | 244581232 |   0.995203 |    0.000154 | 0.436451 | 0.000309 |

## Reproduction and limits

Open [the executed notebook](../../../notebooks/initial_temporal_model.ipynb) and use the repository environment (`uv sync`). The notebook contains the implementation, checks, outputs and chart. The experiment uses fixed-C logistic regression and 11 historical feature columns; two pair-history columns are identically zero for first-time candidates. Features are standardized on training samples only. Both models use all known-endpoint training positives and up to 30 uniformly sampled negatives per positive per year. The initial training targets are 1991–2019, validation 2020–2022, final training 1991–2022, and test 2023–2025. Coefficients stay fixed in test; historical features expand through each preceding year.

All test and validation candidate pairs are evaluated, with no negative subsampling. AP and AUC are exact per-year calculations; the displayed averages are unweighted means of annual values. Top-K ties are resolved by alphabetical pair order. Classification accuracy depends on the stated decision rule. These are exploratory retrospective years whose descriptive statistics were inspected previously, not a pristine held-out trial. No statistical significance or confidence interval is claimed.

`metrics_by_year.csv` has annual metrics; `aggregate_test_metrics.csv` has pooled confusion counts and annual-average ranking scores; `default_threshold_test_metrics.csv` shows default-cutoff results; `top100_predictions.csv` records actual proposed pairs and outcomes; `model_coefficients.csv` gives standardized coefficients; and `experiment_manifest.json` records source hash, seed, feature definitions and fitted coefficients on the original feature scale. The runtime versions are recorded in the manifest. Execution used pandas 2.2.3, while the repository lock specifies its own pandas version; an exact locked-environment replay has not been claimed.

Temporal toy checks passed, streaming AP/AUC matched scikit-learn on tied-score data, all annual candidate/positive counts matched the independent feasibility pipeline, every exported top-100 list matched the recorded confusion counts, all ten notebook code cells executed without errors, and all seven existing repository regression tests passed. The cleaned input hash is unchanged.
