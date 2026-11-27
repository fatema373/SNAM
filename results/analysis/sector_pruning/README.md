# Historical sector pruning: 1, 3, 5 and 10 years

Twenty-eight logistic ranking models were trained separately on seven candidate policies × four history windows. Each was refitted through 2022 after validation. This is a new controlled experiment, not a GNN run or a comparison against earlier fitted weights.

## Validation-selected comparison

| selection   | period    |   window | policy   |   hits100 |   first_hits100 | precision100   | recall100   | filter_recall   | candidate_reduction   |
|:------------|:----------|---------:|:---------|----------:|----------------:|:---------------|:------------|:----------------|:----------------------|
| filtered    | 2023–2025 |        5 | division |        22 |               0 | 7.33%          | 4.29%       | 43.47%          | 99.43%                |
| filtered    | 2025      |        5 | division |         4 |               0 | 4.00%          | 2.17%       | 39.13%          | 99.44%                |
| unfiltered  | 2023–2025 |        5 | none     |        18 |               0 | 6.00%          | 3.51%       | 100.00%         | 0.00%                 |
| unfiltered  | 2025      |        5 | none     |         4 |               0 | 4.00%          | 2.17%       | 100.00%         | 0.00%                 |

Filtered and unfiltered configurations were selected separately using only 2020–2022: pooled hits@100, then hits@1000, then retained positives, then fewer candidates, then deterministic window/policy order. Selection was saved before 2023–2025 evaluation.

## Every 2025 configuration

|   window | policy                      |   hits100 |   first_hits100 | precision100   | recall100   | filter_recall   | candidate_reduction   |
|---------:|:----------------------------|----------:|----------------:|:---------------|:------------|:----------------|:----------------------|
|        1 | No filter                   |         0 |               0 | 0.00%          | 0.00%       | 100.00%         | 0.00%                 |
|        1 | Shared broad sector         |         3 |               0 | 3.00%          | 1.63%       | 14.13%          | 99.91%                |
|        1 | Shared division             |         3 |               0 | 3.00%          | 1.63%       | 11.41%          | 99.96%                |
|        1 | Shared exact class          |         2 |               0 | 2.00%          | 1.09%       | 5.98%           | 99.99%                |
|        1 | Division overlap ≥25%       |         2 |               0 | 2.00%          | 1.09%       | 7.07%           | 99.97%                |
|        1 | Division OR missing profile |         0 |               0 | 0.00%          | 0.00%       | 89.13%          | 0.34%                 |
|        1 | Division OR previous pair   |         2 |               0 | 2.00%          | 1.09%       | 23.37%          | 99.94%                |
|        3 | No filter                   |         3 |               0 | 3.00%          | 1.63%       | 100.00%         | 0.00%                 |
|        3 | Shared broad sector         |         3 |               0 | 3.00%          | 1.63%       | 32.07%          | 99.40%                |
|        3 | Shared division             |         3 |               0 | 3.00%          | 1.63%       | 27.17%          | 99.77%                |
|        3 | Shared exact class          |         2 |               0 | 2.00%          | 1.09%       | 15.22%          | 99.97%                |
|        3 | Division overlap ≥25%       |         2 |               0 | 2.00%          | 1.09%       | 14.13%          | 99.84%                |
|        3 | Division OR missing profile |         3 |               0 | 3.00%          | 1.63%       | 88.04%          | 2.38%                 |
|        3 | Division OR previous pair   |         3 |               0 | 3.00%          | 1.63%       | 31.52%          | 99.75%                |
|        5 | No filter                   |         4 |               0 | 4.00%          | 2.17%       | 100.00%         | 0.00%                 |
|        5 | Shared broad sector         |         4 |               0 | 4.00%          | 2.17%       | 46.20%          | 98.53%                |
|        5 | Shared division             |         4 |               0 | 4.00%          | 2.17%       | 39.13%          | 99.44%                |
|        5 | Shared exact class          |         3 |               0 | 3.00%          | 1.63%       | 22.83%          | 99.92%                |
|        5 | Division overlap ≥25%       |         4 |               2 | 4.00%          | 2.17%       | 16.85%          | 99.61%                |
|        5 | Division OR missing profile |         4 |               0 | 4.00%          | 2.17%       | 83.15%          | 5.96%                 |
|        5 | Division OR previous pair   |         4 |               0 | 4.00%          | 2.17%       | 40.76%          | 99.42%                |
|       10 | No filter                   |         4 |               0 | 4.00%          | 2.17%       | 100.00%         | 0.00%                 |
|       10 | Shared broad sector         |         5 |               0 | 5.00%          | 2.72%       | 61.41%          | 94.88%                |
|       10 | Shared division             |         5 |               0 | 5.00%          | 2.72%       | 51.09%          | 98.18%                |
|       10 | Shared exact class          |         5 |               0 | 5.00%          | 2.72%       | 28.80%          | 99.75%                |
|       10 | Division overlap ≥25%       |         3 |               1 | 3.00%          | 1.63%       | 19.57%          | 98.77%                |
|       10 | Division OR missing profile |         3 |               0 | 3.00%          | 1.63%       | 80.43%          | 19.69%                |
|       10 | Division OR previous pair   |         5 |               0 | 5.00%          | 2.72%       | 51.63%          | 98.17%                |

![2025 comparison](sector_pruning_2025.png)

## Every configuration, pooled 2023–2025

|   window | policy              |   hits100 |   first_hits100 |   precision100 |   recall100 |   filter_recall |   candidate_reduction |
|---------:|:--------------------|----------:|----------------:|---------------:|------------:|----------------:|----------------------:|
|        1 | class               |        12 |               0 |      0.04      |   0.0233918 |       0.0740741 |            0.99995    |
|        1 | division            |        12 |               0 |      0.04      |   0.0233918 |       0.124756  |            0.999671   |
|        1 | division_or_repeat  |        12 |               0 |      0.04      |   0.0233918 |       0.251462  |            0.99946    |
|        1 | division_or_unknown |         9 |               0 |      0.03      |   0.0175439 |       0.883041  |            0.00360544 |
|        1 | jaccard_025         |        11 |               0 |      0.0366667 |   0.0214425 |       0.0935673 |            0.999738   |
|        1 | none                |         9 |               0 |      0.03      |   0.0175439 |       1         |            0          |
|        1 | section             |        14 |               0 |      0.0466667 |   0.0272904 |       0.153996  |            0.999154   |
|        3 | class               |        16 |               0 |      0.0533333 |   0.0311891 |       0.161793  |            0.999708   |
|        3 | division            |        19 |               0 |      0.0633333 |   0.037037  |       0.306043  |            0.997721   |
|        3 | division_or_repeat  |        19 |               0 |      0.0633333 |   0.037037  |       0.346979  |            0.997533   |
|        3 | division_or_unknown |        17 |               0 |      0.0566667 |   0.0331384 |       0.840156  |            0.0261332  |
|        3 | jaccard_025         |        12 |               0 |      0.04      |   0.0233918 |       0.14425   |            0.99834    |
|        3 | none                |        18 |               0 |      0.06      |   0.0350877 |       1         |            0          |
|        3 | section             |        19 |               0 |      0.0633333 |   0.037037  |       0.360624  |            0.993825   |
|        5 | class               |        17 |               1 |      0.0566667 |   0.0331384 |       0.231969  |            0.999252   |
|        5 | division            |        22 |               0 |      0.0733333 |   0.042885  |       0.434698  |            0.994262   |
|        5 | division_or_repeat  |        22 |               0 |      0.0733333 |   0.042885  |       0.450292  |            0.994094   |
|        5 | division_or_unknown |        18 |               0 |      0.06      |   0.0350877 |       0.79922   |            0.0650277  |
|        5 | jaccard_025         |        13 |               4 |      0.0433333 |   0.0253411 |       0.169591  |            0.99598    |
|        5 | none                |        18 |               0 |      0.06      |   0.0350877 |       1         |            0          |
|        5 | section             |        22 |               1 |      0.0733333 |   0.042885  |       0.508772  |            0.984317   |
|       10 | class               |        17 |               0 |      0.0566667 |   0.0331384 |       0.280702  |            0.997553   |
|       10 | division            |        20 |               0 |      0.0666667 |   0.0389864 |       0.54386   |            0.981682   |
|       10 | division_or_repeat  |        21 |               0 |      0.07      |   0.0409357 |       0.545809  |            0.981559   |
|       10 | division_or_unknown |        16 |               0 |      0.0533333 |   0.0311891 |       0.766082  |            0.205899   |
|       10 | jaccard_025         |         9 |               2 |      0.03      |   0.0175439 |       0.191033  |            0.987431   |
|       10 | none                |        17 |               0 |      0.0566667 |   0.0331384 |       1         |            0          |
|       10 | section             |        19 |               0 |      0.0633333 |   0.037037  |       0.645224  |            0.946738   |

![Pooled comparison](sector_pruning_2023_2025.png)

## What the rules mean

- **No filter:** all pairs of companies observed before the cutoff.
- **Shared broad sector:** overlap at source section, e.g. C.
- **Shared division:** overlap at source division, e.g. C.10.
- **Shared exact class:** overlap in a four-digit source class, e.g. C.10.11; no class is inferred from a broad code.
- **Division overlap ≥25%:** Jaccard intersection/union of historical division sets is at least .25.
- **Division OR missing profile:** division overlap, or either company has no historical division profile within the window.
- **Division OR previous pair:** division overlap, or the pair appeared together at any earlier date, including before the lookback.

## Protocol

For forecast year Y and history W, both the sector profiles and the 11 graph/activity pair features use cases in [January 1 of Y−W, January 1 of Y). For 2025 these are 2024, 2022–2024, 2020–2024, and 2015–2024. Eligibility, known endpoints and repeat labels always use all earlier history. The forecast horizon is one year.

Sector profiles are binary sets with deduplicated ancestors. Eight sector features are added to every model, including the unrestricted controls: shared section/division/class, division Jaccard, division cosine, minimum/maximum log number of divisions, and a missing-profile flag. Thus the comparison tests filtering and conditional retraining beyond merely giving the model sector information.

Development targets: 1991–2019. Validation: 2020–2022. Final fitting: 1991–2022. Exploratory evaluation: 2023–2025. All 28 combinations are reported; test-favorable combinations do not replace the frozen selection. Logistic C=.01; StandardScaler fitted only on each training population; seed42; all retained positives plus up to20 uniform retained negatives per positive per year. Tiny/sparse populations use exact enumeration when the quota cannot be reached by rejection sampling. Actual training counts are in training_samples.csv.

Every eligible pair is checked at evaluation: no sampled-negative evaluation. This controlled implementation scores all pairs before masking, so candidate reduction measures population reduction and does not establish an inference speedup. Top100/500/1000 ranks use descending decision score and alphabetical company order for ties. Scores are uncalibrated. Precision uses the actual number of returned predictions; overall recall always divides by all known-endpoint positives, including those pruned out. Filter recall is a separate ceiling before ranking. first_hits100 identifies first-time successes within the repeat-inclusive ranking; this is not a separately trained first-time model.

## Verification and limits

All 168 yearly configuration rows were reconciled with canonical feasibility denominators; 168,000 exported ranked pairs were replayed against every reported hit count. Input and implementation hashes matched the manifest. Validation selection was independently replayed.
The same evaluation years have been inspected repeatedly; these are exploratory findings rather than independent confirmation. The filter treats historical case sectors as evidence about participation, not verified company industries. Source-prefix hierarchy does not harmonize mixed NACE revisions. Historical public availability of metadata and retrospective identity cleaning remain unverified. Future companies not previously seen are excluded; partial2026 is unused. A strict filter can raise precision simply by shrinking coverage; judge both.

## Reproduce

Run `.venv/bin/python -m src.sector_pruning` from SNAM, followed by `.venv/bin/python -m src.sector_pruning_report`. The notebook loads the saved results by default; set RUN_TRAINING=True to rerun fitting. No datasets, previous experiment notebooks or previous fitted weights are modified.

Files: metrics_by_year.csv, aggregate_metrics.csv, top1000_predictions.csv, training_samples.csv, selected_comparison.csv, validation_selection_ranking.csv, selection_before_test.json, manifest.json, model_final_* and model_development_* pickles. Load pickles only from this trusted local run.
