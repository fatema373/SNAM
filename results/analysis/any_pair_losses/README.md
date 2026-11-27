# Any-pair loss trials

The target is whether an unordered pair of previously observed companies shares
at least one EU merger case in the forecast year. Evaluation covers all eligible
pairs. The combined ranking includes every previously linked pair and every
known-company pair with no earlier shared case.

## Protocol

- Source is `data/processed/cases_clean.parquet`. Inputs use case dates strictly
  before January 1 of each target year. Activity LightGBM uses expanding
  company-year labels from 1996 through the year before the target. The pairing
  model trains on targets from 1998 onward. The 2015, 2020 and 2025 forecasts use
  preceding-year validation, with development training ending before validation.
  Final fits include labels through the validation year. Partial 2026 is excluded.
- Version 5 and Version 6 use their original Gradient-Boosted Trees, conditional
  training rows and random seeds. Version 5 is first-time only. All new models
  learn first-time and repeated relationships jointly with one pair score.
- New models share the rolling activity scores and 44 historical pair features.
  The pairing model is a feature-only neural network with 24 hidden units.
  The graph control adds embeddings from the same project temporal encoder and
  a fixed three-year graph history to those features. Its objective and negative
  mixture are selected by the matched feature-only model's combined validation
  average precision.
- The activity-based negative population contains pairs that both appeared that
  year in different cases, with a 25% training subsample. The mixed variant adds
  up to 10 previously linked negatives and 10 wider-population random negatives
  per positive, with deduplication. All positive examples are kept. Each annual
  neural update sees up to 1,536 sampled negatives with all annual positives.
- Models train for 16 epochs using AdamW at learning rate 0.003, with 4 warm-up
  epochs of ordinary cross-entropy. Candidate objectives are ordinary cross-entropy,
  positive weights 4 or 12, focal loss with weight 4 and gamma 2, pairwise logistic
  ranking, and a smooth average-precision surrogate with temperature 0.5.
  The ranking objectives operate within each training year on the final product
  score, with 0.2 times the conditional cross-entropy as an auxiliary loss.
  The sampler comparison uses ordinary cross-entropy and both ranking losses.
- Primary selection uses combined full-population average precision. The
  secondary model-selection rule chooses the largest validation F1. Both
  rules use seed 42 validation fits. F1-maximizing thresholds are frozen
  separately for the combined, first-time and repeated views, with higher
  thresholds breaking ties. A secondary decision policy chooses two cutoffs jointly
  for combined validation F1, using historical link status. This policy is
  evaluated alongside the single combined threshold. Thresholds transfer from the validation fit to
  refits. Final seeds are 42, 43 and 44.
- The known-activity diagnostic compares pairing scores among companies that
  actually appear in the validation year, without the activity multiplier.
  That diagnostic uses future activity labels and serves only to isolate
  partner discrimination. Full-population forecasts use predicted activity
  scores and score every pair without activity filtering.
- Historic forecast years have already been examined. Repeated pairs and
  first-time pairs within a single multi-party case can be dependent. Seed
  ranges measure training variation. Eligibility excludes companies with no
  earlier case history.

## Reproduce

From SNAM, activate the project Python environment with its temporal extra and
LightGBM 4.7.0. Then run:

```sh
python -u -m src.any_pair_loss_trial --prepare
python -u -m src.any_pair_loss_trial --references --graph
python -m src.any_pair_loss_report
```

The cache lives under `data/processed/any_pair_loss_cache/`. Each forecast directory
contains selection and threshold records, model checkpoints, and exact
precision–recall curves. Curve levels include every observed positive-score
level and the frozen threshold. Scores tied at a threshold count together.

The reference tree evaluators can use a local C compiler to make exhaustive
scoring faster. The compiled predictor checks exact agreement with native
LightGBM on a real batch and falls back to native prediction on disagreement.
On macOS, PyTorch and LightGBM need to share one OpenMP library. This run
used the OpenMP library packaged with PyTorch for both.

## Results

Version 6 is the reference to retain for the combined ranking. It had the
highest combined test average precision in each of the three forecast years.
The best new ranking recipe selected on validation improved precision, recall
and F1 at a frozen operating point across the historical folds, with lower
average precision and much weaker first-time ranking. These are exploratory
comparisons on previously examined years.

Each any-pair model and seed was evaluated on the same **204,627,573
eligible pair-years**, including **345 first-time** and **81 repeated**
positives. Version 5 scored all **204,576,459 eligible first-time pair-years**.
Average precision is averaged over forecast years and seeds. For precision,
recall and F1, confusion counts are pooled across the three forecast years
within a seed and then the metrics are averaged over seeds. Counts below
are mean counts per seed, so they can be fractional.

| Model | Combined average precision | First-time average precision | Repeated average precision | Combined precision | Combined recall | Combined F1 | Correct alerts | False alerts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint Logistic Regression, October reference | 0.000751 | 0.000086 | 0.003103 | 0.38% | 3.76% | 0.0069 | 16.0 | 4,191.7 |
| Version 5 Gradient-Boosted Trees, first-time only | — | **0.005212** | — | — | — | — | — | — |
| Version 6 Gradient-Boosted Trees, jointly trained | **0.007519** | 0.003538 | **0.032829** | 3.36% | 1.33% | 0.0190 | 5.7 | 164.0 |
| Feature-only Neural Network, ordinary cross-entropy | 0.003299 | 0.002892 | 0.014061 | 2.24% | 2.74% | 0.0245 | 11.7 | 511.3 |
| Feature-only Neural Network, pairwise logistic ranking loss | 0.004986 | 0.001585 | 0.024795 | 3.83% | 1.88% | 0.0245 | 8.0 | 221.3 |
| Feature-only Neural Network, average-precision loss | 0.005362 | 0.000722 | 0.027132 | 3.62% | 2.50% | 0.0291 | 10.7 | 287.3 |
| Feature-only Neural Network, validation-selected pairing objective | 0.005584 | 0.000720 | 0.027318 | 4.12% | 2.43% | 0.0301 | 10.3 | 245.0 |
| Feature-only Neural Network, same ranking loss as the graph model | 0.005268 | 0.000723 | 0.027472 | 4.05% | 2.50% | 0.0305 | 10.7 | 255.7 |
| Temporal Graph Neural Network, validation-selected ranking loss | 0.004636 | 0.000222 | 0.023670 | 5.41% | 2.03% | 0.0295 | 8.7 | 151.7 |

The Version 5 first-time validation threshold yielded **0.86% precision,
1.26% recall and 0.0102 F1**. The October Logistic Regression entry comes
from the prior joint run, which used a different training sampler, weighting
and features. The stronger separately trained October repeated-pair
Logistic Regression reference had average precision **0.034735**.

### Results by forecast year

Each entry gives combined average precision and combined F1 at the single
validation-frozen threshold. The selected new model used mixed negatives
with cross-entropy for 2015 and the average-precision training loss with the
activity-based sampler for 2020 and 2025.

| Forecast year | Eligible pairs | Positives | Version 6 average precision / F1 | Selected new model average precision / F1 |
|---|---:|---:|---:|---:|
| 2015 | 38,794,836 | 102 | 0.002164 / 0.0000 | 0.001595 / 0.0000 |
| 2020 | 65,912,421 | 140 | 0.009405 / 0.0247 | 0.007773 / 0.0477 |
| 2025 | 99,920,316 | 184 | 0.010987 / 0.0220 | 0.007384 / 0.0251 |

The per-seed combined average-precision range was **0.006565–0.008674**
for Version 6 and **0.004638–0.006278** for the validation-selected new
recipe. Full per-year, per-seed results and classification counts using
each view's own validation threshold are in the CSV files.

### Loss, sampling and threshold effects

- On matched activity-based negatives, the average-precision objective
  raised the feature-only model's combined average precision from **0.003299
  to 0.005362** and F1 from **0.0245 to 0.0291**. Pairwise logistic ranking
  raised average precision to **0.004986**, with F1 about unchanged.
- Adding historical and random negatives lowered combined average
  precision for all three objectives tested under both negative mixtures.
  The mixed-negative average-precision variant still improved F1 slightly,
  from 0.0291 to 0.0309. This is evidence about this particular mixture,
  loss and model size.
- On the known-activity diagnostic, Version 6 led the combined comparison
  with **0.12246** conditional average precision, compared with **0.11291**
  for the ordinary cross-entropy control and **0.09432** for the
  average-precision surrogate. The average-precision surrogate did better
  on the repeated subset (**0.47526** versus **0.44757** for Version 6).
  The strongest first-time pairing score was Version 5 at **0.01671**.
- The graph model increased precision over the matched feature-only model
  at their operating points. It lost on combined, first-time and repeated
  average precision and on combined F1. These trials do not show a reliable
  graph-model gain.
- Optimizing two status-specific thresholds for combined validation F1
  raised Version 6 to **4.02% precision, 2.35% recall and 0.0296 F1**.
  It found **10.0 correct alerts**, including **1.0 first-time** and
  **9.0 repeats**, and made **239.0 false alerts** per seed across all years.
  The focal-loss model had the highest observed F1 under this policy
  (**0.0336**) with **2.86% precision, 4.07% recall, 17.3 correct alerts
  and 589.7 false alerts**. Only **0.7** of its correct alerts were first-time
  pairs. This is an exploratory operating-point comparison.

### Saved outputs and recommendation

Use the Version 6 ranking as the current reference. The two-threshold
policy is an exploratory alerting rule. For the 2025 forecast it abstained
from alerting on first-time pairs, despite scoring and ranking every
first-time pair. For an alert list intended to surface either type, the
2025 reference used a single threshold of `-1.6572550037932758` on the
combined log score, frozen on 2024. For a like-for-like new
challenger, use the feature-only average-precision loss with the
activity-based sampler. A fresh forecast assessment should choose the rule
before test labels are examined. In 2025, eligibility covered 184 of the
896 observed pairs, since both companies needed earlier case history.

- [Version 6 checkpoint for the 2025 forecast, seed 42](2025/trees_1_seed42.txt)
- [Validation-derived model selections and checkpoints](model_selections.json)
- [All model metrics by population, year and seed](metrics_by_year_and_seed.csv)
- [Pooled metrics and seed ranges](summary.csv)
- [Frozen validation thresholds](validation_thresholds.csv)
- [Two-threshold policy results](joint_f1_policy_by_year_and_seed.csv)
- [Known-activity diagnostic](known_activity_validation.csv)
- [2025 precision–recall curves for seed 42](precision_recall_2025.png)
- [Version 5 and 6 archive comparison](version_5_6_replay.csv)

The Version 5 and 6 decision metrics come from fresh, validation-threshold
replays. Archived and replayed combined Version 6 average precision are
0.007506 and 0.007519 respectively. The Version 6 first-time replay differs
more, moving from 0.004212 to 0.003538, chiefly in 2015. No November reference
results were overwritten.

The aggregation checks cover 279 newly evaluated population-level rows.
All 81 neural checkpoints were reloaded, and native and compiled scorer
outputs matched exactly on at least 29,035 representative pairs from each
of the 18 tree checkpoints. The project suite passed 99 tests.
