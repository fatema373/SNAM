# Is there enough data to build a next-year co-participation model?

Analysis date: 26 October 2026. Current cleaned data; no further cleaning changes and no fitted predictive model.

## Answer to the professor

There is sufficient historical case volume to justify a carefully scoped modeling experiment. However, the company-pair prediction problem is extremely sparse, and most future pairs involve at least one participant not previously observed. The evidence supports proceeding to simple chronological baselines; it does not establish that a model will perform well.

Across 1990–2025, the dataset contains 9,979 cleaned cases and 13,833 participant labels. Using 1990 as initial history, the 1991–2025 prediction targets provide 2,594 first-time links between previously observed participants, or 3,302 positive pair-year observations when repeat links are included. These are meaningful experimental sample sizes, but they are not independent observations and not all are available for training after reserving evaluation years. There is no universal density or case-count threshold that establishes model adequacy.

![Readiness overview](readiness_overview.png)

## Scope and definitions

- History starts in 1990. Each target year uses only preceding years to construct participant eligibility, prior links, components and activity filters.
- Main conclusions stop at 2025, the last full calendar year in this extract. This does not independently establish complete administrative coverage. The 190 cases in partial 2026 are shown separately.
- The event date remains the pipeline's initiation date. This is a retrospective forecast simulation, not a verified reconstruction of information publicly available at the cutoff.
- A pair is an unordered pair of distinct participant labels appearing in the same case. This means co-participation, not necessarily a direct acquisition, collaboration or legal dispute between those two parties.
- A pair occurring in several cases in the same target year counts once for binary prediction. The same pair can contribute again in a later year to the repeat-inclusive task. First-time links are first observed in this dataset, not necessarily the companies' first-ever relationship.
- A known participant appeared in a dated case before the target year. Unknown means unseen in this dataset, not a newly founded company.
- The current labels include asset labels and unresolved identity issues. The numbers are conditional on current preprocessing; they are not counts of fully verified legal entities.

## 1. Case volume and network density answer different questions

| Measure | 1990–2025 | 1990–2026, partial final year |
|---|---:|---:|
| Cleaned cases | 9,979 | 10,169 |
| Participant labels | 13,833 | 14,072 |
| Distinct co-participation pairs | 19,664 | 20,146 |

The cumulative network through 2025 has density about **0.0206%**: roughly two observed links per 10,000 possible pairs. This measures connections accumulated over decades. It is not the probability of a link next year.

Case volume in 2015–2025 is 340–433 per year, with a median of 387. That is useful sustained observation, rather than a study depending on just a few merger cases. But 10,718 of the 13,833 labels (77.5%) appear in only one case; only 690 appear in at least five and 233 in at least ten. Many nodes therefore have little repeated behavior for a model to learn. These lifetime counts are descriptive and must not be used to select nodes at earlier cutoffs.

## 2. Count eligible positives, not just cases

| Target period | First-time positives, both known | Repeat pair-year positives | All known-pair positives | All observed pair-years |
|---|---:|---:|---:|---:|
| 1991–2025 | 2,594 | 708 | 3,302 | 20,361 |
| 2015–2025 | 1,523 | 468 | 1,991 | 10,191 |
| 2025 | 157 | 38 | 195 | 923 |
| 2026, partial | 95 | 38 | 133 | 520 |

Across complete target years, eligible first-time positives cover **13.20% of all new pairs** (2,594/19,653). Allowing repeats gives **16.22% coverage of all observed pair-years** (3,302/20,361). These percentages have different denominators and should not be interpreted as a direct percentage-point improvement on an identical task.

For 2025, the 923 observed pairs comprise 157 first-time pairs with both endpoints known, 494 with only one known, 234 with neither known, and 38 repeats. Consequently, even perfect ranking of all previously seen participants could cover only **21.13% of all 2025 pairs**. The remaining 78.87% require handling unseen endpoints, perhaps through an external company universe and attributes available before the prediction year.

For the same year, 153 of 386 cases contain at least one predictable known pair (39.64%). That is case coverage, not pair coverage; it does not mean the entire participant set of those cases is predictable. Only 126 cases contain an eligible first-time pair.

## 3. How sparse is the actual next-year task?

At the end of 2024, there are 13,329 previously observed participants:

| Prediction target for 2025 | Candidate pairs | Positive pairs | Positives per million candidates |
|---|---:|---:|---:|
| First-time only | 88,805,677 | 157 | 1.77 |
| All next-year links, including repeats | 88,824,456 | 195 | 2.20 |

For first-time prediction, predicting no link for every pair would produce approximately **99.999823% accuracy** while finding nothing. Accuracy is therefore not a useful success criterion. Adding repeats raises the number of positive examples but does not remove extreme imbalance or the unseen-participant limitation.

The first-time candidate denominator is choose(known participants, 2) minus previously linked pairs. The repeat-inclusive denominator includes all unordered known-participant pairs. These denominators are calculated exactly without allocating a dense 89-million-row matrix.

## 4. Activity restrictions improve concentration but lose coverage

Both endpoints must have appeared within the specified historical window. Eligibility is defined before the target year; no future activity is used.

| 2025 first-time candidate rule | Candidates | Positives retained | Share of 157 eligible positives retained |
|---|---:|---:|---:|
| All preceding history | 88,805,677 | 157 | 100.0% |
| Active in preceding year | 375,065 | 29 | 18.5% |
| Active in preceding 3 years | 2,626,593 | 50 | 31.8% |
| Active in preceding 5 years | 6,570,199 | 77 | 49.0% |
| Active in preceding 10 years | 21,209,591 | 104 | 66.2% |

The five-year rule reduces candidates by 92.6% but loses 51.0% of otherwise eligible new links. Its positive rate rises to 11.72 per million, still very sparse. For repeat-inclusive prediction it retains 112/195 positives (57.4%). A smaller candidate universe is a different, narrower prediction task, not a free improvement in performance.

All years and all rules are saved in `candidate_policies.csv`. These are exploratory comparisons, not a tuned rule or a held-out performance result. Select any operational rule using validation years and report coverage against the broader task.

## 5. Is there evidence that graph structure may help?

The following are historical candidate-set diagnostics, not trained-model metrics:

- **Common neighbors:** 212,412 previously unlinked pairs shared a neighbor at the 2024 cutoff; 19 became linked in 2025. That is 89.45 positives per million, about 50.6 times the unrestricted first-time base rate. This is encouraging evidence of association, but these candidates contain only **12.1% of the 157 eligible new links**. A rule requiring a common neighbor cannot recover the other 87.9%. Common-neighbor scores can still be used with other features; pairs with zero scores would otherwise tie.
- **Same component:** restricting first-time candidates to the same historical connected component leaves 42,283,417 pairs and retains 117/157 positives (74.5%). This remains a very large search space and excludes 40 positives.
- **Historical-link memory:** predicting that every previously observed link recurs selects 18,779 pairs and captures all 38 repeats in 2025. Precision is **0.202%**, and recall within the 195 known-pair positives is **19.5%**. This is an exact binary memory diagnostic, not a top-K ranking result. It cannot predict first-time links.

Across 1991–2025, only 270/2,594 eligible first-time positives (10.4%) have a historical common neighbor; 1,592/2,594 (61.4%) are in the same historical component. Pure triangle-closing methods therefore have limited reach. Node activity, recency and attributes are sensible additional hypotheses to test. High cumulative clustering does not by itself establish forecastability: projecting a multi-party case automatically creates triangles.

## 6. Are pairs inflated by a few large cases?

Of the 9,979 cases through 2025, 55 have one participant, 6,271 have two and 3,653 have three or more. A nine-participant case creates 36 projected pair observations. Overall there are 20,666 pair-case instances but 19,664 distinct cumulative pairs.

The largest 100 cases by pair contribution (approximately the top 1%) produce 6.84% of pair-case instances. This does not suggest that nearly all evidence comes from a handful of giant cases. Nevertheless, pairs from the same case are dependent, and firms also recur across cases. The 3,302 eligible positive pair-years arise in 2,562 target cases; these are not 3,302 independent experiments.

Use chronological splits, keep a case's pairs in the same year/split, and report uncertainty with case/year dependence in mind. Naive independent-pair confidence intervals would overstate precision. With only a few evaluation years, year-level uncertainty will itself be imprecise.

## 7. How the papers inform this analysis

These claims were checked in the original papers' methods; recommendations in the final column are our application to this dataset.

| Paper and verified method | Application here |
|---|---|
| [Jin et al. (KDD 2016)](https://www.kdd.org/kdd2016/papers/files/adf1122-jinA.pdf), Sections 3.1 and 6.3: company-pair legal-risk prediction; train 2000–2012/test 2013 and train 2000–2013/test 2014. Reports 564 nonzero company-pair entries out of about two million in 2014. | Sparse legal-event histories can motivate a prediction experiment. Use chronological next-year evaluation. Their directed complainant–respondent task, patent information and RMSE evaluation differ from our undirected merger co-participation task; their results do not establish our expected performance. |
| [Dunlavy, Kolda and Acar (2011)](https://doi.org/10.1145/1921632.1921636), Section 4 and Tables I–II: ten-year training windows, next-year author–conference prediction, training-based author filtering, and separate all-link/new-link results. | Compare first-time and repeat-inclusive targets; consider historical activity windows while explicitly reporting lost coverage. Their bipartite publication network is not a company-merger network. |
| [Poursafaei et al. (2022)](https://arxiv.org/abs/2207.10128), Sections 3–4: temporal edge-appearance analysis, recurrence, EdgeBank memory baseline and harder historical/inductive negative sampling. | Decompose new/repeat links, include memory and recency baselines, and avoid interpreting easy random-negative evaluation as real-world performance. Our annual undirected setting requires a stated adaptation of their evaluation design. |

None of these papers supplies a transferable minimum density threshold. The legal precedent is relevant motivation; the dynamic-link papers inform evaluation rather than guaranteeing success.

## 8. Recommended experiment before a complex model

1. Use **next-year co-participation among previously observed participants, including repeats**, as the primary task if that matches the research question. Report first-time and repeat results separately. Keep unseen-participant coverage explicit. This is a recommendation; the existing first-time pipeline target has not been changed.
2. Start with history-only random ranking, activity/degree product, common neighbors or Adamic–Adar, and repeat frequency/recency baselines. Then compare a small regularized model using a modest feature set. Avoid jumping directly to a large GNN on the basis of total case count.
3. A possible chronological design is training target years 1991–2019, validation 2020–2022, evaluation 2023–2025. These contain respectively **2,153 / 616 / 533** repeat-inclusive positives, or **1,734 / 443 / 417** first-time positives. History for every target is strictly earlier. Refit timing and training windows must be fixed in advance. Early-year warm-up restrictions would reduce training counts and should be compared using validation only.
4. Recent annual sample sizes are modest: 2015–2025 has 81–184 first-time positives per year, and 97–239 repeat-inclusive positives. Report results for each year as well as pooled results; do not hide difficult years in an average.
5. Report precision@K and recall@K at predefined review budgets, average precision/PR-AUC under a fully stated candidate universe, lift over random ranking, and total-event coverage. ROC-AUC can be supplementary; accuracy should not be the headline. If negatives are sampled for training, document the ratio and probability calibration. For evaluation, rank the full eligible pool where practical; otherwise clearly distinguish sampled metrics, and test harder plausible non-links too.
6. Define success as stable improvement over the strongest simple baseline at a useful precision/recall tradeoff, not merely exceeding random guessing. A minimum practical precision or review budget should follow the intended use, not be invented after seeing model scores.

The proposed 2023–2025 evaluation years have already been inspected descriptively, including the 2025 candidate comparisons above. They must not be described as a pristine untouched holdout. Freeze choices using earlier validation; a future complete year or genuinely untouched data would provide stronger confirmation. Partial 2026 is unsuitable for a full-year score now.

## 9. Cleaning comments retained for later

No additional dataset corrections were made for this analysis. Keep these open:

- Agree on node identity: legal entity versus corporate group; check abbreviation splits and over-merging of funds/subsidiaries.
- Resolve compound participant names with case evidence, including PERMIRA–KKR; do not split real names such as Accel-KKR generically.
- Review initiation versus notification dates, including public availability at historical cutoffs.
- Preserve participant-type flags and decide whether asset labels belong in the company prediction universe. The current whole-period labels include 420 heuristic asset labels.
- Audit information discarded in parentheses and other exceptional title patterns.
- Before using decisions/outcomes as features, reconstruct what was known at each cutoff; do not use final outcomes or full-period graph statistics for historical prediction.

The current statistics are a baseline for this version of the data and should be recomputed after these decisions. History-only graph construction here does not resolve possible look-ahead in full-dataset alias normalization or metadata availability.

## Reproducibility and checks

The executable analysis is [the model-readiness Jupyter notebook](../../../notebooks/model_readiness.ipynb). It contains the explanations, calculations, tables and inline chart, with saved outputs. It does not alter `src`, cleaned inputs, or the canonical pipeline reports. Optional exports refresh this folder's analysis tables, summary and chart; exports are off by default. This explanatory report is maintained separately from the notebook.

Files: `annual.csv` (1990–2026), `periods.csv`, `candidate_policies.csv`, `structural_diagnostics.csv`, `summary.json`, and `readiness_overview.png`. Source SHA-256 hashes are recorded in `summary.json`. Open `notebooks/model_readiness.ipynb` using the repository Python environment and choose **Restart Kernel and Run All**. The notebook requires pandas, pyarrow, networkx, matplotlib and ipykernel, and supports starting Jupyter from the repository root or its notebooks folder.

Checks reconcile independently reconstructed annual pair counts and candidate counts against the pipeline feasibility function, verify new/repeat and endpoint-availability partitions, reject duplicate case-participant rows, and verify positives cannot exceed candidate counts. All passed for this run. No predictive model was trained, no hyperparameters selected, and no out-of-sample model performance claimed.
