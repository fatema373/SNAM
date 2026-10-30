# Paper-based temporal modeling experiment

## Observed findings, 27 October 2026

**This experiment did not find a model that can be described as a good first-time predictor.** It tested nine paper-method/adaptation/hybrid comparators under chronological evaluation. The sector-aware linear reranker was selected within the paper suite for first-time links, and time-weighted truncated Katz for repeat-inclusive prediction. The original graph-logistic benchmark remains stronger on these results overall.

### Validation-selected methods versus the existing benchmark

The test lists contain 100 predictions per year for 2023–2025, totaling 300 per task/method. AP is the mean of annual full/broad average precision. Hybrid recall and AP count excluded candidates as missed; within-pool AP is not substituted for broad AP.

| task           | method                   |   hits100 | precision100   | recall100   | mean_AP   |
|:---------------|:-------------------------|----------:|:---------------|:------------|:----------|
| any_occurrence | tkatz                    |        15 | 5.000%         | 2.814%      | 1.063%    |
| first_time     | sector_logistic          |         3 | 1.000%         | 0.719%      | 0.130%    |
| first_time     | incumbent_graph_logistic |         3 | 1.000%         | 0.719%      | 0.140%    |
| any_occurrence | incumbent_graph_logistic |        22 | 7.333%         | 4.128%      | 1.442%    |

Dunlavy’s publication experiment filters authors to at least ten prior publications and defines new links relative to its ten-year training window. Our candidate universe keeps all previously seen participant labels and requires no link anywhere in the available earlier history. Those are materially different activity and novelty definitions, so their published performance cannot be assumed for this dataset.

The incumbent supervised model uses targets 1991–2019 for development and 1991–2022 for final fitting. The new rerankers use fixed ten-target-year fitting windows. The comparison is an empirical benchmark with identical annual outcomes/candidates, not an isolated estimate of the benefit of sectors or a specific model architecture.

### What validation selected and what happened later

| task           | method                   |   hits100 | precision100   | recall100   | mean_AP   |
|:---------------|:-------------------------|----------:|:---------------|:------------|:----------|
| any_occurrence | tkatz                    |        29 | 9.667%         | 4.708%      | 2.342%    |
| first_time     | sector_logistic          |         8 | 2.667%         | 1.806%      | 0.523%    |
| first_time     | incumbent_graph_logistic |        10 | 3.333%         | 2.257%      | 0.588%    |
| any_occurrence | incumbent_graph_logistic |        19 | 6.333%         | 3.084%      | 1.927%    |

Katz's validation AP was 2.342%, above the incumbent's 1.927%, but test AP fell to 1.063%, below the incumbent's 1.442%. Its 15 test hits were all recurring pairs. This is an unsuccessful transfer from the favorable validation cohorts, not evidence that a published method guarantees our desired performance.

The sector-aware first-time model had validation AP 0.523%, below the incumbent's 0.588%, even though it was best within the new suite. Its test precision remained 1% and recall 0.72%. There is no validated reason to replace the incumbent for that task. The original paper-suite selection is left unchanged; the test scores were not used to switch to another method.

### All predefined test methods, including unsuccessful ones

| task           | method              | selected   |   hits100 | precision100   | recall100   | mean_AP   | mean_retrieval_recall   |
|:---------------|:--------------------|:-----------|----------:|:---------------|:------------|:----------|:------------------------|
| any_occurrence | decayed_memory      | False      |        17 | 5.667%         | 3.189%      | 1.451%    | 100.000%                |
| any_occurrence | local_path          | False      |        13 | 4.333%         | 2.439%      | 0.823%    | 100.000%                |
| any_occurrence | resource_allocation | False      |        16 | 5.333%         | 3.002%      | 0.991%    | 100.000%                |
| any_occurrence | sector_boost_15     | False      |        17 | 5.667%         | 3.189%      | 0.858%    | 60.062%                 |
| any_occurrence | sector_boost_7      | False      |        20 | 6.667%         | 3.752%      | 0.799%    | 60.062%                 |
| any_occurrence | sector_cosine       | False      |         0 | 0.000%         | 0.000%      | 0.003%    | 100.000%                |
| any_occurrence | sector_logistic     | False      |        22 | 7.333%         | 4.128%      | 1.101%    | 60.062%                 |
| any_occurrence | tkatz               | True       |        15 | 5.000%         | 2.814%      | 1.063%    | 100.000%                |
| any_occurrence | tsvd                | False      |        15 | 5.000%         | 2.814%      | 1.257%    | 100.000%                |
| first_time     | decayed_memory      | False      |         0 | 0.000%         | 0.000%      | 0.000%    | 100.000%                |
| first_time     | local_path          | False      |         3 | 1.000%         | 0.719%      | 0.091%    | 100.000%                |
| first_time     | resource_allocation | False      |         0 | 0.000%         | 0.000%      | 0.005%    | 100.000%                |
| first_time     | sector_boost_15     | False      |         3 | 1.000%         | 0.719%      | 0.142%    | 48.961%                 |
| first_time     | sector_boost_7      | False      |         2 | 0.667%         | 0.480%      | 0.348%    | 48.961%                 |
| first_time     | sector_cosine       | False      |         0 | 0.000%         | 0.000%      | 0.001%    | 100.000%                |
| first_time     | sector_logistic     | True       |         3 | 1.000%         | 0.719%      | 0.130%    | 48.961%                 |
| first_time     | tkatz               | False      |         0 | 0.000%         | 0.000%      | 0.020%    | 100.000%                |
| first_time     | tsvd                | False      |         0 | 0.000%         | 0.000%      | 0.010%    | 100.000%                |

One unselected boosted model has a higher mean first-time AP on these test years, but it found only two links in the annual top-100 lists and performed worse on validation. Promoting it because of that favorable test metric would be further selection on reused outcomes. No such switch is made.

### Retrieval coverage for the supervised hybrid

| task           |   full_positives |   retrieved_positives |   scored_candidate_pair_years |   full_candidate_pair_years |   retrieval_recall |
|:---------------|-----------------:|----------------------:|------------------------------:|----------------------------:|-------------------:|
| any_occurrence |              533 |                   318 |                       8242468 |                   245813834 |           0.596623 |
| first_time     |              417 |                   202 |                       8188891 |                   245760257 |           0.484412 |

The screen uses prior paths and historical sector compatibility. It retains only about half of the otherwise eligible first-time positives in these years. This coverage limit is exposed in broad AP and recall, and makes the hybrid unsuitable as a complete forecast of all future company pairs. Unseen companies are excluded by the larger task definition as well.

### What the evidence supports

- The published structural methods did not fix first-time discovery: the spectral methods and resource allocation found no first-time positives in their test top-100 lists; local path found three. Structural link reconstruction and annual merger co-participation have different signal characteristics.
- Historical case-sector cosine alone found no positives in the test top-100 lists. Many pairs have equal similarity; shared case sectors do not by themselves identify a future counterpart. Case-sector profiles are not independently measured firm attributes.
- The boosted rerankers did not win validation. Model complexity did not supply missing information.
- Repeat-inclusive performance still comes largely from historical relationships. An improvement on that task cannot be presented as successful new-link discovery.
- A model from a relevant paper is a justified hypothesis, not a performance guarantee. Stronger company-specific inputs or a narrower research question may be necessary before calling the outcome useful. Repeatedly tuning on 2023–2025 would not create independent evidence of generalization.

These are exploratory results on already-inspected evaluation years. Entity resolution, assets, current-export sector labels and initiation-date information availability remain unresolved limitations. None of the data was corrected or overwritten for this experiment.


## Paper provenance and exact adaptations

| Source read | Implemented here | Important difference |
|---|---|---|
| Dunlavy, Kolda & Acar, 2011, Sections 2.1–2.3.1 and 4 | Ten-year time-weighted pair matrices, TSVD and symmetric truncated Katz; normalized rank ensembles | Undirected company pairs replace author–conference links; beta=0.5/radius; component correction; annual evaluation on all known pairs. |
| Zhou, Lü & Zhang, 2009, Equations 11 and 13 | Resource allocation and local-path scores | Original missing-link experiments are adapted to strictly earlier-year graph inputs and next-year labels. |
| Jin et al., 2016, Sections 4–6 | Motivation for temporal, attribute-aware company-pair prediction | No reproduction claimed: patents, directed roles and their temporal bias/factorization model are unavailable/not used. Our sectors and reranking are an explicitly new extension. |

Primary sources: [Dunlavy et al.](https://www.kolda.net/publication/ACM-TKDD-Link-Prediction.pdf), [Zhou et al.](https://arxiv.org/abs/0901.0553), [Jin et al.](https://www.kdd.org/kdd2016/papers/files/adf1122-jinA.pdf). Their reported performance is not transferred to this dataset.

## Reproduction and verification

Open [the executed notebook](../../../notebooks/paper_based_temporal_models.ipynb) with the repository environment after `uv sync`. It includes all feature builders and checked equations. Preparation rebuilds derived cached feature pools under `data/processed/paper_model_cache`, which is Git-ignored. The cleaned cases and incidence files are unchanged. Standalone methods evaluate all candidate pairs; sparse zero-score populations are counted exactly. The hybrid scores every retrieved candidate and penalizes excluded positives through tied-bottom AP and broad recall. Training negatives are sampled only within historical retrieval candidates, with all retrieved positives and up to 30 negatives each. Model outputs are ranking scores, not calibrated occurrence probabilities.

The supervised target windows are 2010–2019 development and 2013–2022 final. Validation is 2020–2022 and reused exploratory test is 2023–2025. Graph and sector features always use strictly earlier years. Binary RA/LP use all history; spectral and sector features use ten years with theta=0.2 decay. NACE coarse/fine profiles use historical TF-IDF. The logistic reranker and two fixed boosted variants share the same retrieval/training data and 22 features. Nominal settings are recorded in notebook code, with data hashes/versions/selection in `experiment_manifest.json`.

All thirteen code cells have successful saved outputs. New checks cover RA/LP equations, full-rank Katz identity, normalized spectral scores, future-sector invariance, and bulk-zero AP/AUC. Independent review additionally verified the actual spectral helper on three dense matrices and sparse-score metrics/top lists on 100 random examples. Annual candidate and positive counts match the feasibility pipeline; all top-100 hit counts match exported predictions. Hashes of both cleaned incidence and case files remain unchanged. A deterministic method-name tie-break is used, not an asserted complexity ranking.

Future-data robustness limitations remain for an empty recent graph, an empty sector vocabulary, or zero retained positives; the current evaluated years are nonempty and passed. Metadata availability and classification-version changes still require a prospective audit. No statistical significance, deployment readiness, or untouched-holdout claim is made.

Files include `validation_selection.csv`, `aggregate_metrics.csv`, `selected_vs_incumbent.csv`, `incumbent_comparison.csv`, `retrieval_coverage.csv`, `test_retrieval_summary.csv`, and `top100_predictions.csv`. The full test table is preserved; no model is promoted because it happens to look best on the reused test years.
