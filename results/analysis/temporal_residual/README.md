# Controlled temporal graph correction experiment

Completed 31 October 2026. Primary target: first-time joint merger-case participation among companies already known at the forecast cutoff. Every model was retrained for this target with the same eleven pair features, sampled training pairs and evaluation candidates.

**The directly trained temporal graph model finds 5.33 correct first-time pairs out of 300, versus 2.00 for Logistic Regression: a numerical gain of 3.33.** It was also the family selected using validation. The feature-only neural model finds 4.00. The temporal graph correction changes the baseline count by +0.00, so the correction approach did not improve the top 100 ranking. The direct graph model’s advantage over the feature-only neural control is uncertain; the paired interval includes zero. These reused test years do not supply independent confirmation. Read the control comparisons below before attributing any difference to graph information.

## Test results: 2023–2025

Each run makes 100 predictions per year, or 300 across the three years. Values are means across training seeds 42,43,44; seed ranges are not confidence intervals.

| Model | Correct /300 | Seed range | Precision | Recall | Correct /1,500 | Correct /3,000 |
|---|---:|---:|---:|---:|---:|---:|
| Temporal Graph Neural Network with pair features | 5.33 | 5–6 | 1.78% | 1.31% | 14.33 | 20.33 |
| Feature-only Neural Network | 4.00 | 3–5 | 1.33% | 0.98% | 14.33 | 20.00 |
| Logistic Regression plus feature-only correction | 3.33 | 2–4 | 1.11% | 0.82% | 10.33 | 17.33 |
| Logistic Regression plus temporal graph correction | 2.00 | 2–2 | 0.67% | 0.49% | 9.00 | 16.00 |
| Logistic Regression | 2.00 | 2–2 | 0.67% | 0.49% | 9.00 | 16.00 |
| Logistic Regression plus company-history correction | 2.00 | 2–2 | 0.67% | 0.49% | 9.33 | 16.00 |

There are 407 true first-time pairs among historically known companies across the test years. 151 are in the common scoring pool; all other known-company positives remain recall misses.

## Does the graph add value?

The feature-only correction tests whether a nonlinear adjustment alone helps. The company-history correction receives the same annual company descriptors and recurrent architecture as the graph model, with all graph message paths removed. Compare the temporal graph correction against both controls, as well as against Logistic Regression. The graph model additionally receives case-size, case-date, sector-count and sector-node attributes and has more parameters. A win would support this complete graph model, not isolate the value of connectivity alone.

| model                                               | control                                             |   correct_difference |   lower95 |   upper95 |
|:----------------------------------------------------|:----------------------------------------------------|---------------------:|----------:|----------:|
| Feature-only Neural Network                         | Logistic Regression                                 |                2     |     0.167 |     4.833 |
| Temporal Graph Neural Network with pair features    | Logistic Regression                                 |                3.333 |     0.667 |     6.667 |
| Logistic Regression plus feature-only correction    | Logistic Regression                                 |                1.333 |     0.167 |     3.167 |
| Logistic Regression plus company-history correction | Logistic Regression                                 |                0     |     0     |     0     |
| Logistic Regression plus temporal graph correction  | Logistic Regression                                 |                0     |     0     |     0     |
| Temporal Graph Neural Network with pair features    | Feature-only Neural Network                         |                1.333 |    -0.333 |     3.333 |
| Logistic Regression plus temporal graph correction  | Logistic Regression plus feature-only correction    |               -1.333 |    -3.167 |    -0.167 |
| Logistic Regression plus temporal graph correction  | Logistic Regression plus company-history correction |                0     |     0     |     0     |

Intervals come from 10,000 paired case-cluster resamples, stratified by year, using seed-averaged correct-prediction contributions. Pairs linked to multiple cases share credit across those cases. These intervals condition on fitted rankings and do not include all training, selection or temporal uncertainty. An interval including zero does not establish an improvement.

## Selection frozen before testing

| Model                                               |   History years |   Correction weight |   Validation correct /300 |   Validation correct /3,000 |
|:----------------------------------------------------|----------------:|--------------------:|--------------------------:|----------------------------:|
| Temporal Graph Neural Network with pair features    |               3 |                1    |                         8 |                          35 |
| Feature-only Neural Network                         |               0 |                1    |                         8 |                          30 |
| Logistic Regression plus temporal graph correction  |               3 |                0.25 |                         7 |                          27 |
| Logistic Regression plus company-history correction |               3 |                0.25 |                         7 |                          27 |
| Logistic Regression plus feature-only correction    |               0 |                1    |                         6 |                          31 |
| Logistic Regression                                 |               0 |                1    |                         5 |                          28 |

Validation used 2020–2022 and seed 42. Graph and company-history models tried three- and five-year histories. Corrections tried weights 0, 0.25, 0.5, and 1. Settings were selected separately for each family by pooled top 100 hits, then top 1,000 hits, then smaller correction weight and shorter history. A selected weight of zero means the graph correction was discarded and the deployed score is exactly Logistic Regression. All other neural settings were fixed: width 32, 50 epochs, Adam learning rate 0.001, weight decay 0.001, dropout 0.1. No test outcomes were used to change these choices.

## What changed from the previous comparison

- **Dedicated first-time training:** historical pairs are excluded from positive and negative examples. The previous literature experiment trained on new and repeated relationships together.
- **Shared pair information:** all models receive the same eleven symmetric history features: endpoint activity, degree and recency, shared neighbors, prior pair count and recency. The last two are zero for first-time candidates and are kept for consistent interfaces.
- **Harder examples:** each retained positive has up to five uniform and five deliberately harder negatives, sampled without replacement and without overlapping positive or historical pairs. Hard candidates share historical sector divisions or historical neighbors. Uniform fallback fills a short hard pool. All families use identical samples for each seed/year.
- **Preserved case structure:** annual company–case and case–sector incidences remain explicit. Separate learned transforms send company→case→sector→case→company messages. A Gated Recurrent Unit updates company states across the ordered years. Company/case descriptors include activity, timing and eight hashed historical sector-description features.
- **A baseline correction:** a bounded learned term is added to the frozen Logistic Regression score. The last layer starts at zero; a zero correction exactly preserves the baseline. Training uses earlier-year baseline fits for each annual example, with a constant prior only when no usable earlier fit exists. Baseline training scores from the same outcomes are never used as correction offsets.
- **Fresh baselines:** Logistic Regression was retrained on these dedicated first-time examples and harder negatives. Its result need not equal the earlier three-correct result from an any-pair-trained classifier.

## Time and candidate rules

Development targets 1991–2019; validation 2020–2022; final targets 1991–2022; test 2023–2025. Test weights remain frozen after 2022, with historical graph inputs advancing to each annual cutoff. Inputs use dates strictly before January 1 of the target year. Candidate pairs have both companies active in the preceding three years and have never appeared together before the cutoff. Every retained candidate is scored. The three- or five-year choice changes graph history only, not candidate scope or pair features. Previously unseen future companies remain outside this target.

## Yearly results

| model                                               |   year |   correct_mean |   minimum |   maximum |   positives |   positives_in_scope |
|:----------------------------------------------------|-------:|---------------:|----------:|----------:|------------:|---------------------:|
| Feature-only Neural Network                         |   2023 |          0.333 |         0 |         1 |         140 |                   56 |
| Feature-only Neural Network                         |   2024 |          1     |         1 |         1 |         116 |                   48 |
| Feature-only Neural Network                         |   2025 |          2.667 |         2 |         3 |         151 |                   47 |
| Logistic Regression plus feature-only correction    |   2023 |          0.333 |         0 |         1 |         140 |                   56 |
| Logistic Regression plus feature-only correction    |   2024 |          1     |         1 |         1 |         116 |                   48 |
| Logistic Regression plus feature-only correction    |   2025 |          2     |         1 |         3 |         151 |                   47 |
| Temporal Graph Neural Network with pair features    |   2023 |          1     |         1 |         1 |         140 |                   56 |
| Temporal Graph Neural Network with pair features    |   2024 |          1.667 |         1 |         2 |         116 |                   48 |
| Temporal Graph Neural Network with pair features    |   2025 |          2.667 |         2 |         3 |         151 |                   47 |
| Logistic Regression plus temporal graph correction  |   2023 |          0     |         0 |         0 |         140 |                   56 |
| Logistic Regression plus temporal graph correction  |   2024 |          1     |         1 |         1 |         116 |                   48 |
| Logistic Regression plus temporal graph correction  |   2025 |          1     |         1 |         1 |         151 |                   47 |
| Logistic Regression                                 |   2023 |          0     |         0 |         0 |         140 |                   56 |
| Logistic Regression                                 |   2024 |          1     |         1 |         1 |         116 |                   48 |
| Logistic Regression                                 |   2025 |          1     |         1 |         1 |         151 |                   47 |
| Logistic Regression plus company-history correction |   2023 |          0     |         0 |         0 |         140 |                   56 |
| Logistic Regression plus company-history correction |   2024 |          1     |         1 |         1 |         116 |                   48 |
| Logistic Regression plus company-history correction |   2025 |          1     |         1 |         1 |         151 |                   47 |

## Limits and checks

These test years have been reused in earlier experiments, so all results remain exploratory. A small increase cannot establish a reliable graph advantage. Sector labels describe cases, not independently verified company industries; historical metadata availability and entity cleaning remain limitations. This is an annual temporal graph model, not a reproduction of a continuous-time paper. No new external data was added. Scores are uncalibrated ranking scores. The six families differ in parameter counts and information beyond the shared pair features; graph attribution is limited as described above. Logistic Regression keeps its previously used regularization strength 0.01 while the temporal model receives a small history-length search. Validation uses one seed. This experiment is dedicated to first-time pairs and is not an any-pair performance comparison.

Verified 126 metric rows and 12,600 exported top 100 predictions. All exported labels, pair-to-case assignments and first-time/active membership were replayed, source/input hashes checked, validation choices reconstructed, and all 18 final saved models reloaded to reproduce saved 2025 scores within 0.00001. All 79 project tests passed. Global top 100 completeness was not independently re-scored a second time. Shared training sample hashes and chronological baseline-fit audits are saved.

- [Summary](summary.csv)
- [Yearly results](results_by_year.csv)
- [Correct predicted pairs and case identifiers](correct_predictions.csv)
- [All predictions](top100_predictions.csv)
- [Case-cluster comparisons](paired_case_intervals.csv)
- [Frozen choices](selection_frozen.json)
- [Training sample hashes](shared_training_samples.csv)
- [Verification](verification.json)
- [Comparison chart](comparison.png)

Run from SNAM: `.venv/bin/python -u -m src.temporal_residual_experiment`, followed by `.venv/bin/python -m src.temporal_residual_report`.
