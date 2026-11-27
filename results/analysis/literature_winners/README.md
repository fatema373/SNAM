# Literature models on the merger data

Completed 31 October 2026. Both requested graph models were trained and evaluated on the existing cleaned merger dataset. These are compact paper-informed adaptations, not reproductions of the original papers.

## Any shared-case pair, including repeats

Each model makes 100 predictions per year for 2023–2025: 300 predictions per seed. Counts below are averaged across three training seeds; ranges show the lowest and highest seed totals, not confidence intervals.

| Model | Correct out of 300 | Seed range | Precision | Recall | Correct out of 1,500 | Correct out of 3,000 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression with historical pair features | 18.00 | 17–20 | 6.00% | 3.51% | 39.67 / 1,500 | 53.67 / 3,000 |
| Graph Convolutional Network with historical sector text | 9.67 | 9–10 | 3.22% | 1.88% | 19.33 / 1,500 | 26.00 / 3,000 |
| Dynamic Graph Transformer with patching | 9.00 | 6–12 | 3.00% | 1.75% | 24.00 / 1,500 | 32.33 / 3,000 |

There are **513** actual known-company positive pairs across the three test years. The shared scoring pool contains **257** of them; all others count as recall misses.

## First-time shared-case pairs only

Each model makes 100 predictions per year for 2023–2025: 300 predictions per seed. Counts below are averaged across three training seeds; ranges show the lowest and highest seed totals, not confidence intervals.

| Model | Correct out of 300 | Seed range | Precision | Recall | Correct out of 1,500 | Correct out of 3,000 |
|---|---:|---:|---:|---:|---:|---:|
| Graph Convolutional Network with historical sector text | 3.00 | 3–3 | 1.00% | 0.74% | 8.00 / 1,500 | 13.33 / 3,000 |
| Logistic Regression with historical pair features | 3.00 | 3–3 | 1.00% | 0.74% | 12.00 / 1,500 | 18.33 / 3,000 |
| Dynamic Graph Transformer with patching | 1.67 | 1–2 | 0.56% | 0.41% | 7.67 / 1,500 | 13.67 / 3,000 |

There are **407** actual known-company positive pairs across the three test years. The shared scoring pool contains **151** of them; all others count as recall misses.

## Selection and yearly results

The model family with the most correct top-100 predictions on 2020–2022 was selected before test scoring. Ties were resolved using coverage-adjusted average precision. Hyperparameters were fixed in advance; validation used seed 42, and testing used seeds 42, 43, and 44.

- Any pair: **Logistic Regression with historical pair features**.
- First time: **Logistic Regression with historical pair features**.

| task       | model                                                   |   year |   correct_mean |   correct_min |   correct_max |   positives |   positives_in_scope |
|:-----------|:--------------------------------------------------------|-------:|---------------:|--------------:|--------------:|------------:|---------------------:|
| any_pair   | Dynamic Graph Transformer with patching                 |   2023 |           2    |             1 |             3 |         180 |                   96 |
| any_pair   | Dynamic Graph Transformer with patching                 |   2024 |           3    |             1 |             5 |         149 |                   81 |
| any_pair   | Dynamic Graph Transformer with patching                 |   2025 |           4    |             4 |             4 |         184 |                   80 |
| any_pair   | Graph Convolutional Network with historical sector text |   2023 |           2.67 |             2 |             3 |         180 |                   96 |
| any_pair   | Graph Convolutional Network with historical sector text |   2024 |           3    |             3 |             3 |         149 |                   81 |
| any_pair   | Graph Convolutional Network with historical sector text |   2025 |           4    |             4 |             4 |         184 |                   80 |
| any_pair   | Logistic Regression with historical pair features       |   2023 |           6.33 |             6 |             7 |         180 |                   96 |
| any_pair   | Logistic Regression with historical pair features       |   2024 |           7.33 |             7 |             8 |         149 |                   81 |
| any_pair   | Logistic Regression with historical pair features       |   2025 |           4.33 |             4 |             5 |         184 |                   80 |
| first_time | Dynamic Graph Transformer with patching                 |   2023 |           0    |             0 |             0 |         140 |                   56 |
| first_time | Dynamic Graph Transformer with patching                 |   2024 |           0.67 |             0 |             1 |         116 |                   48 |
| first_time | Dynamic Graph Transformer with patching                 |   2025 |           1    |             1 |             1 |         151 |                   47 |
| first_time | Graph Convolutional Network with historical sector text |   2023 |           0    |             0 |             0 |         140 |                   56 |
| first_time | Graph Convolutional Network with historical sector text |   2024 |           1    |             1 |             1 |         116 |                   48 |
| first_time | Graph Convolutional Network with historical sector text |   2025 |           2    |             2 |             2 |         151 |                   47 |
| first_time | Logistic Regression with historical pair features       |   2023 |           0    |             0 |             0 |         140 |                   56 |
| first_time | Logistic Regression with historical pair features       |   2024 |           2    |             2 |             2 |         116 |                   48 |
| first_time | Logistic Regression with historical pair features       |   2025 |           1    |             1 |             1 |         151 |                   47 |

## What was implemented

**Graph Convolutional Network with historical sector text:** an undirected company co-participation graph from the preceding three years; self-loops and symmetric degree normalization; two graph convolution layers of width 32; a symmetric pair decoder. Company features combine all earlier sector-description text, hashed into 64 normalized word/bigram features, with four historical activity features. Company names and future-case text are not text inputs. This tests a text-and-graph approach motivated by Kondo et al.; it does not reproduce their legal-text encoder or corpus.

**Dynamic Graph Transformer with patching:** historical first-hop interaction sequences of length 32, including the company itself and up to 31 earlier partners. Separate node, event-size, time, and pair-dependent neighbor co-occurrence channels are projected into patches of eight interactions. Two transformer layers jointly process both histories, followed by a symmetric pair decoder. Each channel has width eight. Historical node features are shared with the graph convolution model. No engineered pair features or baseline-derived shortlist are supplied. This follows the central design of Yu et al., adapted to a frozen annual cutoff.

**Logistic Regression:** a matched training-sample baseline using eleven historical pair features: endpoint activity, recency, graph degree, shared neighbors, repeated-case count, and pair recency. Its three-year recent-activity feature matches this experiment. It is newly fitted here; it is not copied from earlier result files.

## Evaluation rules

- The target is two already-known company labels sharing a merger case in the next calendar year. It does not identify a directed acquirer and acquisition target.
- Every model scores the same union of all pairs whose endpoints were active during the preceding three years and all previously linked pairs. This is about 2.6–2.8 million pairs per year. Unscored positives remain misses in recall.
- For first-time evaluation, remove every previously linked pair from the ranking. Both models are trained on the any-pair target; a separate first-time-only training objective was not tested.
- At each target year, graphs, descriptions, partner sequences and activity features use dates strictly before January 1. Scoring is frozen for that entire year.
- Development training targets are 2005–2019; validation years are 2020–2022. Final models train on 2005–2022 and retain those weights for 2023–2025 while historical inputs advance to each annual cutoff. Available graph/text history starts in 1990.
- All retained positives and five uniform negative pairs per positive are used in training. Samples match across models for each seed/year. Adam learning rate 0.001 and weight decay 0.0001; 25 epochs for the graph convolution model and 10 for the transformer. Logistic Regression uses regularization strength 0.01.
- Reported precision is correct predictions divided by the prediction budget. Recall uses all actual known-company positives, including those outside the candidate pool. Average precision in the detailed tables is computed exactly on the scored pool; the separately named coverage-adjusted measure gives excluded positives zero contribution.

## Interpretation and limits

The published 99.03% average precision cannot be transferred to this task. The paper used a different dataset, query-time event prediction and sampled negative examples. Here each ranking contains millions of candidate pairs, including very few positives.

Text consists of historical sector descriptions, not full legal documents or verified independent company descriptions. The word hashing and neural widths are deliberately small; these results do not exhaust either model family. The graph decoder can also learn from endpoint features, so a benefit cannot be attributed exclusively to message passing without additional ablations.

The test years have been used repeatedly in this project. Treat these as exploratory model comparisons. Three seeds do not measure all uncertainty, and pairs contributed by the same case are dependent. No claim of statistically established superiority is made. Future unseen companies remain outside the known-company target. Historical public availability of every exported field has not been independently audited.

## Verification and files

All 71 project tests passed. Cutoff leakage, unordered symmetry, graph dependence, transformer gradients, padding, candidate scope, changed-data resume rejection and interrupted-output recovery are covered. All nine final checkpoints were reloaded and reproduced saved 2025 prediction scores within 0.00001. The cleaned input file hash is unchanged.

- [Summary](summary.csv)
- [Yearly results](results_by_year.csv)
- [All yearly and seed metrics](metrics.csv)
- [Top 100 predictions and observed case identifiers](top100_predictions.csv)
- [Correct predicted pairs, with case identifiers and seed agreement](correct_predictions.csv)
- [Pre-test settings](selection_frozen.json)
- [Manifest and data hash](manifest.json)
- [Verification](verification.json)
- [Comparison chart](comparison.png)

Run from the project directory: `.venv/bin/python -u -m src.literature_winners`, then `.venv/bin/python -m src.literature_winners_report`.

Sources: [Kondo and colleagues](https://doi.org/10.1007/s10506-022-09336-5), [Yu and colleagues](https://arxiv.org/abs/2303.13047), [authors’ transformer implementation](https://github.com/yule-BUAA/DyGLib/blob/master/models/DyGFormer.py).
