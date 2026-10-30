# Class-imbalance interventions

## Observed results, 27 October 2026

This run tested class weights 1/10/30, full-history versus recent-activity candidate scopes, and independent population-weighted probability calibration. The validation-selected setting was **no extra class weighting and a five-year activity scope for both tasks**, with a **1% calibrated probability cutoff** for the F1 decision rule. Choices were saved before applying them to the reused exploratory evaluation years.

### Ranking and coverage against a matched baseline

Both baseline and selected models below train through 2021 and calibrate on 2022; the test years are 2023–2025. Top-100 lists contribute 300 predictions per row. Broad recall counts missed positives outside an activity filter. Broad AP assigns those omitted pairs a tied bottom score, so narrowing the task cannot hide all lost coverage.

| task           | comparison          | scope       |   weight |   hits100 | precision100   | recall100_broad   | retention   | mean_broad_AP   |
|:---------------|:--------------------|:------------|---------:|----------:|:---------------|:------------------|:------------|:----------------|
| first_time     | matched_baseline    | all_history |        1 |         3 | 1.000%         | 0.719%            | 100.000%    | 0.140%          |
| first_time     | validation_selected | active5     |        1 |         4 | 1.333%         | 0.959%            | 56.595%     | 0.153%          |
| any_occurrence | matched_baseline    | all_history |        1 |        20 | 6.667%         | 3.752%            | 100.000%    | 1.320%          |
| any_occurrence | validation_selected | active5     |        1 |        23 | 7.667%         | 4.315%            | 64.916%     | 1.585%          |

Higher positive class weights were not preferred by validation. Training already oversamples positives substantially through its 30-negatives-per-positive sample; additional class weights increase their emphasis without adding cases or information. This does not establish that weighting is generally unhelpful: it is a result for this small linear model, the fixed features and the tested weights. Increasing weights also changes the aggregate loss weight and therefore the effective penalty relative to the data loss; nominal C was fixed, not a mathematically isolated effective regularization strength.

### Calibration versus the sampled-training probability scale

The table compares raw and calibrated probabilities on **identical selected scoped candidates**. Expected positives are sums of probabilities, not counts above a threshold. Losses are evaluated on the complete scored population. A lower proper score combines improvements in discrimination/calibration and does not by itself prove reliable probabilities in every bin; calibration is monotone and leaves a fixed model's ranking unchanged here.

| task           | kind       |   positives |   expected_positives |   expected_observed_ratio |      log_loss |    brier_loss |
|:---------------|:-----------|------------:|---------------------:|--------------------------:|--------------:|--------------:|
| any_occurrence | calibrated |         346 |                637   |                      1.84 | 0.00016804024 | 2.1237269e-05 |
| any_occurrence | raw        |         346 |             512469.8 |                   1481.13 | 0.033241664   | 0.0057129855  |
| first_time     | calibrated |         236 |                397.4 |                      1.68 | 0.00012401286 | 1.2799731e-05 |
| first_time     | raw        |         236 |             633921   |                   2686.11 | 0.040012101   | 0.0073248479  |

**Calibration remains imperfect on the later years.** It reduces the enormous sampled-training scale error, but expected event counts remain 68% too high for first-time links and 84% too high for the repeat-inclusive task. Among first-time predictions assigned at least 50% probability after calibration, **0 of 17** occurred. For repeat-inclusive predictions, **16 of 151** occurred (10.6%), despite an average assigned probability of about 73.4%. These probability estimates must not be treated as reliable event risks.

The historical-prior reference assigns every candidate the calibration year's event rate. Post-calibration log loss improves over that reference, but Brier loss is worse for both selected models, consistent with remaining excessive confidence in some false predictions:

| task           |   post_calibration_logloss |   historical_prior_logloss |   post_calibration_brier |   historical_prior_brier |
|:---------------|---------------------------:|---------------------------:|-------------------------:|-------------------------:|
| any_occurrence |              0.00016804024 |              0.00021074997 |            2.1237269e-05 |            1.7401006e-05 |
| first_time     |              0.00012401286 |              0.00014744701 |            1.2799731e-05 |            1.1878798e-05 |

### Decisions using the selected cutoff

The raw 0.5 cutoff, calibrated 0.5 cutoff and validation-selected 1% cutoff are different decision rules. Recall below uses the broad known-pair positives, including those excluded by the activity restriction. Read precision and recall together: eliminating almost all positive predictions can improve accuracy while failing to recover useful events.

| task           | decision            |   threshold |   predicted_positive |   tp |     fp | precision   | recall_broad   | f1_broad   |
|:---------------|:--------------------|------------:|---------------------:|-----:|-------:|:------------|:---------------|:-----------|
| any_occurrence | raw_default         |        0.5  |               118569 |  194 | 118375 | 0.16%       | 36.40%         | 0.33%      |
| any_occurrence | calibrated_default  |        0.5  |                  151 |   16 |    135 | 10.60%      | 3.00%          | 4.68%      |
| any_occurrence | validation_selected |        0.01 |                 2444 |   60 |   2384 | 2.45%       | 11.26%         | 4.03%      |
| first_time     | raw_default         |        0.5  |               158337 |  101 | 158236 | 0.06%       | 24.22%         | 0.13%      |
| first_time     | calibrated_default  |        0.5  |                   17 |    0 |     17 | 0.00%       | 0.00%          | 0.00%      |
| first_time     | validation_selected |        0.01 |                 2521 |   16 |   2505 | 0.63%       | 3.84%          | 1.09%      |

The frozen 1% cutoff does not generalize as well as its validation F1 suggested. In the repeat-inclusive task, its test F1 is 4.03%, versus 4.68% at the predeclared calibrated 0.5 diagnostic cutoff. The selected cutoff remains the reported choice; the test comparison does not justify switching thresholds after seeing the outcomes. First-time precision remains only 0.63% at the selected cutoff.

### Coverage cost of the five-year filter

| task           | scope   |   all_observed_task_pair_years |   broad_known_positive_pair_years |   retained_positive_pair_years | coverage_of_broad_known   | coverage_of_all_task_events   | top100_recall_all_task_events   |
|:---------------|:--------|-------------------------------:|----------------------------------:|-------------------------------:|:--------------------------|:------------------------------|:--------------------------------|
| first_time     | active5 |                           2757 |                               417 |                            236 | 56.59%                    | 8.56%                         | 0.15%                           |
| any_occurrence | active5 |                           2873 |                               533 |                            346 | 64.92%                    | 12.04%                        | 0.80%                           |

The filter reduces the mathematical candidate universe and concentrates events, but loses previously eligible positives and still cannot predict unseen companies. The evaluation enumerates broad candidates before masking, so no runtime-speedup claim is made.

### Are repeat-inclusive hits actually new relationships?

| task           | previously_linked   |   predictions |   hits |
|:---------------|:--------------------|--------------:|-------:|
| any_occurrence | False               |             2 |      0 |
| any_occurrence | True                |           298 |     23 |
| first_time     | False               |           300 |      4 |

Read this decomposition alongside the repeat-inclusive headline score; successful repeats do not establish first-time discovery.

The results remain exploratory: 2023–2025 was inspected in preceding experiments, only three annual cohorts are evaluated, and pairs are dependent within cases and repeated firms. The title-based identity, asset and initiation-date/public-availability comments remain open. None of these interventions creates missing predictive information. No data cleaning changes were made.

## Validation selection

| task           | scope       |   weight |    mean_AP |   mean_broad_AP |   hits100 |   retention |   candidates |   scope_order |
|:---------------|:------------|---------:|-----------:|----------------:|----------:|------------:|-------------:|--------------:|
| any_occurrence | active5     |        1 | 0.0226775  |      0.0162468  |        10 |    0.718986 |     12753231 |             2 |
| any_occurrence | active5     |       10 | 0.0221593  |      0.0159042  |        10 |    0.718986 |     12753231 |             2 |
| any_occurrence | active5     |       30 | 0.0220064  |      0.0158008  |        10 |    0.718986 |     12753231 |             2 |
| any_occurrence | active10    |        1 | 0.0175307  |      0.0152675  |        10 |    0.87073  |     34207660 |             1 |
| any_occurrence | active10    |       10 | 0.0171278  |      0.014917   |        10 |    0.87073  |     34207660 |             1 |
| any_occurrence | active10    |       30 | 0.0169346  |      0.0147485  |        10 |    0.87073  |     34207660 |             1 |
| any_occurrence | all_history |        1 | 0.0143203  |      0.0143203  |        10 |    1        |    119372295 |             0 |
| any_occurrence | all_history |       10 | 0.0142053  |      0.0142053  |        10 |    1        |    119372295 |             0 |
| any_occurrence | all_history |       30 | 0.0139725  |      0.0139725  |        10 |    1        |    119372295 |             0 |
| first_time     | active5     |        1 | 0.00548954 |      0.00373693 |         4 |    0.664735 |     12743402 |             2 |
| first_time     | active5     |       10 | 0.00525055 |      0.0035747  |         4 |    0.664735 |     12743402 |             2 |
| first_time     | active5     |       30 | 0.00521027 |      0.00353464 |         5 |    0.664735 |     12743402 |             2 |
| first_time     | active10    |        1 | 0.00416151 |      0.00348482 |         5 |    0.83429  |     34191484 |             1 |
| first_time     | all_history |        1 | 0.00344142 |      0.00344142 |         6 |    1        |    119343244 |             0 |
| first_time     | active10    |       10 | 0.00410873 |      0.00343932 |         5 |    0.83429  |     34191484 |             1 |
| first_time     | active10    |       30 | 0.00406097 |      0.00339899 |         5 |    0.83429  |     34191484 |             1 |
| first_time     | all_history |       10 | 0.00336386 |      0.00336386 |         6 |    1        |    119343244 |             0 |
| first_time     | all_history |       30 | 0.00330269 |      0.00330269 |         5 |    1        |    119343244 |             0 |

## Test grid: descriptive ablations, not reselection

| task           | scope       |   weight |   hits100 |   precision100 |   recall100_broad |   retention |   mean_broad_AP |
|:---------------|:------------|---------:|----------:|---------------:|------------------:|------------:|----------------:|
| any_occurrence | active10    |        1 |        24 |     0.08       |        0.0450281  |    0.787992 |      0.0150561  |
| any_occurrence | active10    |       10 |        23 |     0.0766667  |        0.043152   |    0.787992 |      0.0145391  |
| any_occurrence | active10    |       30 |        21 |     0.07       |        0.0393996  |    0.787992 |      0.0143428  |
| any_occurrence | active5     |        1 |        23 |     0.0766667  |        0.043152   |    0.649156 |      0.0158536  |
| any_occurrence | active5     |       10 |        23 |     0.0766667  |        0.043152   |    0.649156 |      0.0153668  |
| any_occurrence | active5     |       30 |        23 |     0.0766667  |        0.043152   |    0.649156 |      0.0151955  |
| any_occurrence | all_history |        1 |        20 |     0.0666667  |        0.0375235  |    1        |      0.0132001  |
| any_occurrence | all_history |       10 |        20 |     0.0666667  |        0.0375235  |    1        |      0.0127222  |
| any_occurrence | all_history |       30 |        19 |     0.0633333  |        0.0356473  |    1        |      0.0125284  |
| first_time     | active10    |        1 |         4 |     0.0133333  |        0.00959233 |    0.731415 |      0.00142328 |
| first_time     | active10    |       10 |         4 |     0.0133333  |        0.00959233 |    0.731415 |      0.0014228  |
| first_time     | active10    |       30 |         3 |     0.01       |        0.00719424 |    0.731415 |      0.00139395 |
| first_time     | active5     |        1 |         4 |     0.0133333  |        0.00959233 |    0.565947 |      0.00153355 |
| first_time     | active5     |       10 |         4 |     0.0133333  |        0.00959233 |    0.565947 |      0.00145822 |
| first_time     | active5     |       30 |         4 |     0.0133333  |        0.00959233 |    0.565947 |      0.00139133 |
| first_time     | all_history |        1 |         3 |     0.01       |        0.00719424 |    1        |      0.00140235 |
| first_time     | all_history |       10 |         3 |     0.01       |        0.00719424 |    1        |      0.0013816  |
| first_time     | all_history |       30 |         2 |     0.00666667 |        0.00479616 |    1        |      0.00137357 |

## Reproduction and verification

Open [the executed notebook](../../../notebooks/class_imbalance_experiments.ipynb) using the repository environment after `uv sync`. Development model fitting uses target years 1991–2018, calibration uses 2019, and selection uses 2020–2021. Final fitting uses 1991–2021 and independent calibration uses 2022. Exploratory evaluation covers 2023–2025; partial 2026 is unused. Previous notebooks used different fitting schedules, so their headline numbers are historical references rather than matched causal comparisons for these interventions.

Training uses all scoped positives and up to 30 uniform negatives per positive, shared across the weight variants. Calibration uses all held-out positives plus up to one million uniform held-out negatives per task/scope, weighted by their true negative population/sample ratio. It fits a strictly positive-slope sigmoid using weighted log loss. Calibration negatives remain a sample, with a modest positive population and possible temporal drift. Evaluation includes every eligible pair in the scope. Raw and calibrated losses are compared on identical candidates. The class weights change nominal loss contributions and can also change effective regularization; no isolated-weighting causal claim is made.

`selection_frozen.json` records choices before test evaluation. `aggregate_ranking.csv` and `matched_baseline_comparison.csv` compare full-candidate ranking. `aggregate_probability_metrics.csv` records probability losses and expected counts. `selected_test_decisions.csv` records the frozen cutoff's confusion counts. `selected_scope_coverage.csv` accounts for task-specific event denominators. `selected_reliability_summary.csv` records probability-bin diagnostics. `top100_predictions.csv` records actual proposed pairs, outcomes and calibrated scores. `experiment_manifest.json` records package versions, source hash, model coefficients and calibration parameters.

Correctness checks covered historical eligibility, no future-only nodes, population-weighted calibration on a constant-score example, monotonicity, streamed probability losses/threshold ties, scope-adjusted AP against direct calculation, independent pipeline candidate/positive counts, every exported top-100 hit count and unchanged source hash. The thirteen code cells have executed outputs without errors. Seven existing repository regression tests passed. Independent review also tested the probability helpers and scope-adjusted AP against direct calculations on 100 examples, and found no critical implementation bug.

Method background: [scikit-learn probability calibration](https://scikit-learn.org/stable/modules/calibration.html) explains independent calibration and proper-score interpretation; [logistic regression documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) specifies class weights. The sampling weights, strictly increasing map, split protocol and broad-AP definition are explicitly stated experimental choices.
