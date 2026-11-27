# Expanded any-pair validation search

This follow-up tests eight neural configurations, each with four scoring choices,
alongside the Version 6 Gradient-Boosted Trees. All new feature-only neural
networks train jointly on first-time and repeated pairs with one output. They
use the preceding experiment's 44 historical pair features and rolling company
activity model, from `data/processed/cases_clean.parquet`. Each annual update
keeps all positives and samples up to 4,096 negatives from companies that
appeared in different cases that year. The pairing head uses 24 or 64 hidden
units and 48 or 96 epochs. Objectives include
ordinary and weighted cross-entropy, focal loss, pairwise logistic ranking and
a smooth average-precision surrogate. Scoring choices use the original product,
a geometric blend with Version 6, and activity multipliers 0.5 or 1.5.

Each forecast scores unordered pairs of historically known companies for joint
case participation that year. Case features use dates before January 1 of each
target year. Pair training starts with 1998 targets. Development fits end one
year before validation, and final fits include the validation year. The
validation years are 2014, 2019 and 2024. Using seed 42, one rule selects the
recipe with the highest combined validation F1, breaking ties by average
precision. The other rule selects the highest combined validation average
precision. Each population's decision cutoff maximizes its own validation F1,
with higher thresholds breaking ties.
Those settings and thresholds are frozen before refits using seeds 42, 43 and
44. Each test scores all eligible pairs and reports combined, first-time and
repeated results. No fixed prediction budget is used. Version 6 checkpoints
from the preceding replay supply the matched reference.

The search was designed after seeing earlier results from these forecast years,
so its outcomes are exploratory. Changes to width, training length, loss,
negative batch size and scoring were tested as recipes. These results do not
isolate the effect of any one change. The preceding experiment reports the
matched comparison of the Temporal Graph Neural Network with its feature-only
control and the earlier Logistic Regression reference.

## Results

Average precision is the mean over 2015, 2020 and 2025 and seeds 42, 43 and
44. For precision, recall and F1, counts are pooled across years within each
seed, then the metrics are averaged across seeds. Correct and false alert
counts are means per seed across the three years. Each jointly trained model
scores all 204,627,573 eligible pair-years per seed, with 345 first-time and
81 repeated positives. The Version 5 Gradient-Boosted Trees score the full
first-time population of 204,576,459 pair-years.

| Population | Model or selection rule | Average precision | Precision | Recall | F1 | Correct alerts | False alerts |
|---|---|---:|---:|---:|---:|---:|---:|
| All pairs | Version 6 Gradient-Boosted Trees | **0.007519** | 3.36% | 1.33% | 0.0190 | 5.7 | 164.0 |
| All pairs | Earlier average-precision-selected feature-only neural network | 0.005584 | 4.12% | 2.43% | **0.0301** | 10.3 | 245.0 |
| All pairs | Expanded average-precision selection | 0.006997 | 2.24% | 2.27% | 0.0224 | 9.7 | 434.7 |
| All pairs | Expanded F1 selection | 0.005382 | 2.99% | 2.03% | 0.0241 | 8.7 | 288.0 |
| First-time | Version 5 Gradient-Boosted Trees | **0.005212** | 0.86% | 1.26% | **0.0102** | 4.3 | 500.3 |
| First-time | Version 6 Gradient-Boosted Trees | 0.003538 | 0.53% | 2.13% | 0.0085 | 7.3 | 1,380.0 |
| First-time | Expanded average-precision selection | 0.000547 | 0.18% | 6.09% | 0.0035 | 21.0 | 11,914.0 |
| First-time | Expanded F1 selection | 0.001332 | 0.27% | 1.64% | 0.0046 | 5.7 | 1,977.0 |
| Repeated | Version 6 Gradient-Boosted Trees | 0.032829 | 4.38% | 5.76% | 0.0496 | 4.7 | 102.0 |
| Repeated | Expanded average-precision selection | **0.034965** | 7.26% | 8.23% | 0.0766 | 6.7 | 86.0 |
| Repeated | Expanded F1 selection | 0.024204 | 3.94% | 10.70% | 0.0575 | 8.7 | 212.0 |

The first-time and repeated rows use their own validation cutoffs. Their
counts describe independent operating points from the combined row. The
earlier separately trained Logistic Regression repeated-pair reference had
0.034735 average precision under a different training protocol.

| Forecast | Version 6 Gradient-Boosted Trees, average precision / F1 | Expanded average-precision selection, average precision / F1 | Expanded F1 selection, average precision / F1 |
|---|---:|---:|---:|
| 2015 | 0.002164 / 0.0000 | 0.000582 / 0.0000 | 0.000844 / 0.0000 |
| 2020 | 0.009405 / 0.0246 | 0.006531 / 0.0305 | 0.006357 / 0.0404 |
| 2025 | 0.010987 / 0.0220 | 0.013879 / 0.0243 | 0.008945 / 0.0224 |

The 2024 validation average-precision winner was an equal-weight geometric
blend of the Version 6 Gradient-Boosted Trees and a feature-only neural network
trained with the smooth average-precision surrogate for 48 epochs. Its
combined 2025 ranking improved on Version 6 in all three seeds. At its
combined log-score cutoff of `-3.181585220131036`, it averaged 2.7 correct
alerts and 33.0 false alerts, compared with 2.7 correct and 54.3 false for
Version 6. The blend's 2025 repeated-pair average precision was 0.073525
versus 0.051112 for Version 6. Its 2025 first-time average precision was
0.001024 versus 0.003109 for Version 6.

Keep the Version 6 Gradient-Boosted Trees as the reference for ranking all
eligible pairs. Carry the 2024-selected blend forward as a challenger for a
fresh forecast. Its 2025 gains concentrated in repeated pairs, and the
expanded selection rules also lost to Version 6 on combined ranking in
2015 and 2020. The earlier feature-only neural search retained the highest
combined F1 among the validation average-precision selections reported here.

- [Metrics and thresholds by year, seed and population](metrics.csv)
- [Summary with average-precision ranges across seeds](summary.csv)
- [Pooled metrics for each seed](seed_summary.csv)
- [Validation selections](validation_selections.csv)
- [2025 precision–recall curves for seed 42](precision_recall.png)
- [2025 blend neural checkpoint for seed 42](2025/ap_48_seed42.pt)
- [2025 Version 6 checkpoint for seed 42](../any_pair_losses/2025/trees_1_seed42.txt)
- [Earlier loss, graph and baseline comparisons](../any_pair_losses/README.md)

The report verified 81 evaluation rows against the saved curves and frozen
thresholds and reloaded 15 final neural checkpoints. The matched Version 6
thresholds and confusion counts reproduced those in the preceding replay.
All 99 project tests passed.
