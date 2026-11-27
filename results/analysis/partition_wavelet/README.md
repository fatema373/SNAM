# Two graph methods for forecasting joint participation in EU merger cases

The experiment fits Partitioning Message Passing and the Beta Wavelet Graph Neural Network independently. Each learns one score jointly from first-time and repeated pairs. The matched Feature-only Neural Network and Unpartitioned Message Passing Neural Network use the same company attributes, historical pair features, frozen company activity estimates, training pairs, optimizer, scoring head and validation rule. The experiment varies the company encoder. The four encoders have different trainable parameter counts.

## Findings

The Beta Wavelet Graph Neural Network improved first-time average precision by 16.8% over the matched Feature-only Neural Network. That gain came from 2025. Partitioning Message Passing trailed the unpartitioned control on repeated relationships in all three years. Neither adaptation improved the best historical ranking on either task.

### Full-population average precision

| model                                        |   first_time |   repeat |   combined |
|:---------------------------------------------|-------------:|---------:|-----------:|
| Beta Wavelet Graph Neural Network            |     0.001649 | 0.014249 |   0.002801 |
| Feature-only Neural Network                  |     0.001411 | 0.014693 |   0.003040 |
| Partitioning Message Passing                 |     0.001354 | 0.014850 |   0.003105 |
| Unpartitioned Message Passing Neural Network |     0.001324 | 0.015082 |   0.003195 |

The latest expanded neural search selected by combined validation average precision scored 0.000547 on first-time pairs, 0.034965 on repeated pairs and 0.006997 combined. Its separate F1-selected recipe scored 0.001332, 0.024204 and 0.005382 respectively. The Version 6 Gradient-Boosted Trees replay retained the best combined ranking at 0.007519. Version 5 Gradient-Boosted Trees for first-time pairs reached 0.005251 in the original archive and 0.005212 in the later replay. The strongest prior repeated result was the expanded average-precision selection at 0.034965. Earlier separately trained Logistic Regression scored 0.000116 and 0.034735 on first-time and repeated pairs. [Latest expanded search](../any_pair_extended/README.md) · [Version 5 and Version 6 archive and replay](../any_pair_losses/version_5_6_replay.csv) · [Earlier exhaustive baseline](../full_population/README.md)

### Original forecasting experiment

The Initial Temporal Model used Logistic Regression, a separate first-time score and a combined score, fitted through 2022 for its 2023–2025 forecasts. It found 3 first-time pairs in its 300 first-time predictions, and 18 repeats in its 300 combined predictions. In the shared 2025 evaluation its average precision was 0.001836 first-time and 0.008584 combined. Replaying its frozen combined classifier over all 21,500 previously linked pairs gives 0.043994 on repeated links. Each new model trained through 2024 for the 2025 forecast. [Initial experiment](../initial_temporal_model/README.md) · [Repeated-pair replay](initial_repeated_replay.csv)

### Yearly average precision

|                                                     |     2015 |     2020 |     2025 |
|:----------------------------------------------------|---------:|---------:|---------:|
| ('Beta Wavelet Graph Neural Network', 'combined')   | 0.000947 | 0.003849 | 0.003609 |
| ('Beta Wavelet Graph Neural Network', 'first_time') | 0.000761 | 0.000521 | 0.003664 |
| ('Beta Wavelet Graph Neural Network', 'repeat')     | 0.006790 | 0.021299 | 0.014657 |
| ('Partitioning Message Passing', 'combined')        | 0.000944 | 0.004674 | 0.003696 |
| ('Partitioning Message Passing', 'first_time')      | 0.000838 | 0.000574 | 0.002651 |
| ('Partitioning Message Passing', 'repeat')          | 0.006791 | 0.022587 | 0.015171 |

### Decisions at validation thresholds

Counts cover three forecast years and are means per seed. Precision and recall are proportions. The last two columns give the range of three-year mean average precision across the seeds.

| model                             | task       |   true_positive |   false_positive |   false_negative |    true_negative |   precision |   recall |       f1 |   seed_min |   seed_max |
|:----------------------------------|:-----------|----------------:|-----------------:|-----------------:|-----------------:|------------:|---------:|---------:|-----------:|-----------:|
| Beta Wavelet Graph Neural Network | first_time |        3.000000 |       257.333333 |       342.000000 | 204575856.666667 |    0.011707 | 0.008696 | 0.009884 |   0.001380 |   0.001966 |
| Beta Wavelet Graph Neural Network | repeat     |        5.000000 |       179.333333 |        76.000000 |     50853.666667 |    0.027187 | 0.061728 | 0.037731 |   0.013928 |   0.014441 |
| Partitioning Message Passing      | first_time |        3.000000 |       267.000000 |       342.000000 | 204575847.000000 |    0.010456 | 0.008696 | 0.009418 |   0.001315 |   0.001422 |
| Partitioning Message Passing      | repeat     |        7.000000 |       222.666667 |        74.000000 |     50810.333333 |    0.030499 | 0.086420 | 0.045080 |   0.014627 |   0.014986 |

### Frozen log-score thresholds

Columns give the validation years preceding the respective forecasts. All three final seeds use the same threshold per model, task and forecast.

|                                                     |      2014 |      2019 |      2024 |
|:----------------------------------------------------|----------:|----------:|----------:|
| ('Beta Wavelet Graph Neural Network', 'combined')   | -1.590502 | -1.269683 | -1.059703 |
| ('Beta Wavelet Graph Neural Network', 'first_time') | -1.230056 | -1.870880 | -0.920045 |
| ('Beta Wavelet Graph Neural Network', 'repeat')     | -0.303059 | -1.269683 | -0.415485 |
| ('Partitioning Message Passing', 'combined')        | -1.794213 | -1.583005 | -1.287867 |
| ('Partitioning Message Passing', 'first_time')      | -1.794213 | -2.476557 | -1.005536 |
| ('Partitioning Message Passing', 'repeat')          | -0.332271 | -1.583005 | -0.532715 |

## Forecast protocol

- Source data are the cleaned EU merger cases in `data/processed/cases_clean.parquet`. The experiment verifies the source hash against the historical feature cache. Forecasts use cases dated before January 1 of the target year. A positive is any unordered pair of previously observed companies that shares a case during that year.
- Test years are 2015, 2020 and 2025. Validation uses 2014, 2019 and 2024 respectively. Conditional pairing training starts in 1998 and ends the year before validation for development, and the year before forecast for final fits. Frozen rolling Gradient-Boosted Trees estimate company activity from earlier company-year labels starting in 1996.
- Every eligible positive training pair is used. Negatives come from companies active that year in different cases, using the existing 25% random subsample and up to 1,536 negative pairs per annual optimizer update. A negative can be a first-time or previously linked pair. Realized activity is used only for historical training labels and negative sampling. At inference the model uses predicted activity for every historically known company.
- Company inputs are historical sector text hashed into 64 dimensions, historical case counts, recent activity, degree, recency and the rolling activity logit. The symmetric pair head combines learned company scores and embedding products with common-neighbor count, prior joint case count and prior pair recency. The ranking score adds both companies' log activity probabilities to the log sigmoid of the conditional pair score.
- Partitioning Message Passing aggregates prior partners separately according to whether their latest joint case was in the preceding three calendar years or earlier. The focal company gates each channel. This substitutes observable relationship history for the original paper's fraud labels. The unpartitioned control takes one mean over the same historical partners. The Beta Wavelet Graph Neural Network applies three order-two beta graph filters in parallel to transformed company attributes on the symmetric normalized historical co-participation graph. It learns how to combine the bands for pair prediction. Each paper originally classified nodes. [Partitioning Message Passing](https://arxiv.org/abs/2412.00020) · [Beta Wavelet Graph Neural Network](https://arxiv.org/abs/2205.15508)
- Architectures were fixed in advance. Each encoder has width eight. Training uses 12 epochs of annual updates, binary cross-entropy and AdamW with learning rate 0.008 and weight decay 0.001. The experiment applies the same settings to all four models. It does not estimate an optimum over widths, graph partitions or wavelet orders.
- Each test seed scores 204,576,459 first-time pair-years with 345 positives and 51,114 repeated pair-years with 81 positives. The two populations together exhaust the known-company pairs. Scoring uses row blocks without retrieval, an activity filter, or an alert budget. Full-population, tie-aware average precision is averaged equally across forecast years and seeds 42, 43 and 44. Thresholds maximize validation F1 for each task and model at seed 42, with higher thresholds winning ties. Final refits use the frozen thresholds. Precision, recall and F1 are computed on pooled yearly confusion counts within each seed and then averaged. Run ranges reflect initialization and training sampling, not confidence intervals.
- The historical comparisons use the same eligible populations for matching years. The latest expanded search also tuned training loss, width, epochs, activity weight and blends with Version 6 Gradient-Boosted Trees. Its pairing model used 44 engineered pair features. Version 5 Gradient-Boosted Trees trained on first-time pairs. The new controls help isolate encoder choice within this experiment. Differences from historical recipes also reflect their features, training and model selection. All evaluation years have been reused and are exploratory.

## Reproduction and outputs

From the SNAM directory run `.venv/bin/python -m src.partition_wavelet YEAR` for each of 2015, 2020 and 2025, followed by `.venv/bin/python -m src.partition_wavelet_report`. To recover the original Logistic Regression repeated-pair ranking, run `.venv/bin/python results/analysis/partition_wavelet/replay_initial.py`. The replay uses the original notebook's feature functions and frozen coefficients and checks the archived scores for its top 100 pairs each year.

[Thresholds, confusion counts and average precision by model, year and seed](metrics.csv) · [Three-year results by seed](per_seed.csv) · [Mean results and seed ranges](summary.csv) · [Yearly results](yearly.csv) · [Precision–recall curves for seed 42](precision_recall.png) · [Original repeated-pair replay](initial_repeated_replay.csv). Each year folder contains full numerical curves, frozen thresholds and fitted checkpoints. The graph scorer checks selected pair logits against the training decoder, verifies complete population sizes, and checks repeated-pair average precision against scikit-learn. The replay independently checks the full first-time ranking for the 2015 seed-42 models, threshold transfers and test confusion counts.
