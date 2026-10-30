# Temporal-model diagnosis and follow-up

## Findings from the follow-up, 27 October 2026

**The checks do not show clear evidence that classic training overfit is the main cause of the original high accuracy. Class imbalance and training-negative distribution explain much of the misleading impression. Useful link prediction remains weak.**

The baseline did not achieve exceptionally strong training fit and then collapse on validation. On the 30-negatives-per-positive samples, validation AP is actually higher than training AP. Those samples contain approximately 3.2% positives, whereas the actual candidate universe contains only a few positives per million. The sampled scores and full-candidate scores therefore measure very different classification conditions.

| task           | period            | sampled_AP   | sampled_accuracy   |
|:---------------|:------------------|:-------------|:-------------------|
| first_time     | training_fit      | 43.87%       | 97.25%             |
| first_time     | validation_sample | 68.90%       | 97.98%             |
| any_occurrence | training_fit      | 56.30%       | 97.66%             |
| any_occurrence | validation_sample | 77.52%       | 98.41%             |

Full-candidate diagnostics for the original model are below. In-sample years are 2018–2019, validation is 2020–2022, and evaluation is 2023–2025. Their year cohorts and base rates differ, so the comparison cannot isolate overfitting from temporal change. It does show that in-sample graph-only performance was limited too.

| task           | period     |   positive_pair_years |   hits_top100 | precision100   | mean_annual_AP   |
|:---------------|:-----------|----------------------:|--------------:|:---------------|:-----------------|
| first_time     | in_sample  |                   314 |             2 | 1.00%          | 0.079%           |
| first_time     | validation |                   443 |            10 | 3.33%          | 0.588%           |
| first_time     | test       |                   417 |             3 | 1.00%          | 0.140%           |
| any_occurrence | in_sample  |                   415 |            13 | 6.50%          | 1.112%           |
| any_occurrence | validation |                   616 |            19 | 6.33%          | 1.875%           |
| any_occurrence | test       |                   533 |            21 | 7.00%          | 1.429%           |

### Did the changes improve prediction?

Validation retained uniform negatives for both tasks. It selected C=1 for first-time prediction and stronger regularization, C=0.01, for repeat-inclusive prediction. The half-hard-negative mixtures were substantially worse on full-candidate validation AP. This is evidence about this specific unweighted mixture and linear model, not a claim that hard negatives are generally unhelpful.

| task           | model               | config       |   hits_of_300 | precision100   | recall100   | mean_annual_AP   |
|:---------------|:--------------------|:-------------|--------------:|:---------------|:------------|:-----------------|
| first_time     | original            | uniform_C1   |             3 | 1.00%          | 0.72%       | 0.140%           |
| first_time     | validation-selected | uniform_C1   |             3 | 1.00%          | 0.72%       | 0.140%           |
| any_occurrence | original            | uniform_C1   |            21 | 7.00%          | 3.94%       | 1.429%           |
| any_occurrence | validation-selected | uniform_C001 |            22 | 7.33%          | 4.13%       | 1.442%           |

The first-time ranking is unchanged because validation selected the original configuration. The selected repeat-inclusive model finds 22 correct pairs rather than 21 across 300 predictions; all 22 are repeats. Its six top-100 predictions of previously unlinked pairs are all incorrect. The repeat-inclusive comparison must be judged by both AP and precision/recall, not the high accuracy. Small changes in AP or a handful of correct predictions across three years do not establish a reliable improvement. The test years were already inspected, and this follow-up remains exploratory.

### Validation-selected rank threshold

Pooled validation F1 selected a review budget of 250 pairs per year for both tasks. Applying that frozen rule to test yields:

| task           |   K |   predicted_positive |   tp |   fp |   fn | precision   | recall   | f1    |
|:---------------|----:|---------------------:|-----:|-----:|-----:|:------------|:---------|:------|
| any_occurrence | 250 |                  750 |   36 |  714 |  497 | 4.80%       | 6.75%    | 5.61% |
| first_time     | 250 |                  750 |    6 |  744 |  411 | 0.80%       | 1.44%    | 1.03% |

Changing the review budget can recover more positives while reducing precision and increasing false positives. It does not improve the underlying ranking or calibrate probabilities. Raw sigmoid scores remain unsuitable as literal occurrence probabilities; probability calibration was deliberately not claimed.

The repeat-inclusive mixed C=0.01 variant illustrates the accuracy problem directly: validation default-cutoff accuracy rises to 99.953%, versus 99.567% for the original model, while top-100 precision falls from 6.33% to 0.33%. Higher accuracy here accompanies worse useful ranking.

### What can be concluded

- High 99%+ full-space accuracy is mainly a consequence of the overwhelmingly negative class. It cannot establish useful prediction or diagnose overfitting.
- The evidence does not support “it is simply overfitting.” Weak historical features, prevalence mismatch in training samples, temporal changes, unseen-company coverage and inherited identity/date limitations remain relevant. Overfitting has not been ruled out.
- Stronger regularization and this harder-negative mixture did not solve first-time discovery. Keep the original model and simple baselines as benchmarks before making the model more complex.
- Further modeling should test additional historically available information, such as sector similarity, and sensitivity to node identity and event dates. Reserve genuinely untouched future data for confirmation; repeated work on 2023–2025 cannot recreate a pristine holdout.

The simple-baseline comparison is included at the end of this notebook. Original data and the first model notebook were preserved. All candidate counts, exported top lists and source hashes were checked. The current notebook ran with the repository's locked pandas, NumPy, SciPy and scikit-learn versions.

## All validation configurations

| task           | config       |   mean_AP |   hits100 |   positives |        C |
|:---------------|:-------------|----------:|----------:|------------:|---------:|
| any_occurrence | uniform_C001 |  0.019266 |        19 |         616 | 0.010000 |
| any_occurrence | uniform_C1   |  0.018752 |        19 |         616 | 1.000000 |
| any_occurrence | mixed_C001   |  0.000242 |         1 |         616 | 0.010000 |
| any_occurrence | mixed_C1     |  0.000224 |         1 |         616 | 1.000000 |
| first_time     | uniform_C1   |  0.005880 |        10 |         443 | 1.000000 |
| first_time     | uniform_C001 |  0.005864 |        10 |         443 | 0.010000 |
| first_time     | mixed_C1     |  0.000426 |         1 |         443 | 1.000000 |
| first_time     | mixed_C001   |  0.000408 |         1 |         443 | 0.010000 |

## Test comparison with simple baselines

| phase   | task           | model                 |   hits100 |   precision100 |   recall100 |   mean_AP |   mean_ROC_AUC |
|:--------|:---------------|:----------------------|----------:|---------------:|------------:|----------:|---------------:|
| test    | any_occurrence | activity              |         6 |       0.020000 |    0.011257 |  0.003678 |       0.897629 |
| test    | any_occurrence | common_neighbors      |        12 |       0.040000 |    0.022514 |  0.006990 |       0.658897 |
| test    | any_occurrence | logistic:uniform_C001 |        22 |       0.073333 |    0.041276 |  0.014422 |       0.929428 |
| test    | any_occurrence | logistic:uniform_C1   |        21 |       0.070000 |    0.039400 |  0.014286 |       0.929258 |
| test    | any_occurrence | pair_memory           |        16 |       0.053333 |    0.030019 |  0.013432 |       0.609417 |
| test    | first_time     | activity              |         2 |       0.006667 |    0.004796 |  0.000349 |       0.890504 |
| test    | first_time     | common_neighbors      |         2 |       0.006667 |    0.004796 |  0.000565 |       0.583928 |
| test    | first_time     | logistic:uniform_C1   |         3 |       0.010000 |    0.007194 |  0.001398 |       0.909914 |

## Reproduction and interpretation limits

Open [the executed notebook](../../../notebooks/temporal_model_diagnostics.ipynb) with the repository environment after `uv sync`. It contains historical feature construction, negative sampling, fit diagnostics, streaming full-candidate evaluation, validation-only selection, predictions and charts. `main.py` does not run this experiment.

`sampled_fit_diagnostics.csv` records fit and validation sample metrics, which are not population estimates. `metrics_by_year.csv` and `aggregate_metrics.csv` record full-candidate metrics. `selection_frozen.json` and `validation_budget_selection.csv` show choices made before exploratory test evaluation. `selected_decision_test_metrics.csv` records the chosen rank-threshold decisions. `simple_baseline_comparison.csv` includes the imported original activity, common-neighbor and pair-memory baselines after hash/denominator checks; all 12 original logistic validation/test year-task AP/AUC and top-K scores reproduce under the locked environment. `experiment_manifest.json` records package versions, source hash, model coefficients and selections.

Training samples include all eligible positives and up to 30 negatives per positive. Uniform and mixed policies are intentionally unweighted. The mixed policy attempts at least half hard negatives where available, requiring recent endpoint activity and a historical common neighbor or prior link (the latter only for repeat-inclusive candidates). It changes the training distribution and cannot produce calibrated population probabilities without additional work. The C grid is deliberately small. Selection maximizes mean annual validation AP, then validation top-100 hits, then stronger regularization; the decision budget maximizes pooled validation F1.

No confidence interval, statistical significance or successful prospective performance is claimed. Pairs within cases and repeated companies are dependent. In-sample full-candidate diagnostics cover only 2018–2019. Global normalization rules and initiation-date availability can still introduce retrospective assumptions even though direct graph features use only earlier years. Endpoint coverage excludes unseen companies. Partial 2026 is unused.

All twelve notebook code cells executed without errors, the source hash remained unchanged, candidate/positive counts matched the independent feasibility outputs, and exported top-K lists matched every reported hit count. Seven existing repository regression tests passed in the locked environment. An independent read-only review found no direct temporal leakage or streamed metric/tie bug; it also checked the importance of including the simple baselines, now resolved in the notebook and this report.
