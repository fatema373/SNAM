# Final tuned comparison: both proposed models vs the paper methods, settings chosen per forecast (27 November 2026)

**Question:** with hyperparameters chosen separately for each forecast year on validation data only, does either
proposed partner-choice Temporal Graph Neural Network beat Joint Logistic Regression and the published temporal
graph methods (Temporal Graph Network, DyGFormer, EdgeBank) on **any next-year connection**, scored over every
eligible company pair?

**Answer (exploratory, because 2015, 2020 and 2025 have been used before in this project):**
- **Against the paper methods, retrained here under the same protocol, yes.**
  - Full-population AP: the selected proposed model scores **0.0098**. That is **1.75× Joint Logistic Regression** (0.0056; better on 6 of 9 forecast-seed runs), 14× the Temporal Graph Network (0.0007; 9 of 9), 5× DyGFormer (0.0020; 7 of 9) and 12× EdgeBank (0.0008; 9 of 9).
  - Logistic Regression with its C chosen in hindsight on test still reaches only 0.0069.
- **Against our own simpler models, no.**
  - The earlier-best partner-choice network (0.0103) and the feature-only control (0.0099) match or beat both proposals.
  - Proposal 1 is the weakest partner model (0.0072). Proposal 2 scores 0.0094.
  - So the gain comes from the partner-choice formulation and its features. A graph-encoder gain is **not** shown, because the matched control ties the graph models.
- **Historical-negative training is what proposal 1 adds that clearly works.**
  - ROC-AUC against previously linked pairs that stay quiet rises from 0.39–0.42 (models trained without historical negatives) to **0.72–0.75**, at almost no AP cost. Under that harder literature protocol, the selected model scores 0.743, against 0.353 for DyGFormer and 0.472 for Logistic Regression.
- **The memory baseline is close.** The number of earlier joint cases reaches AP 0.0091 and is the best single model in 2020 (0.0184).
- **2015 is essentially unpredictable.** Every model has AP ≤ 0.001 and our models make no correct alert at their frozen thresholds.
- **First-time links remain the bottleneck.** First-time AP is about 0.001 for every partner model. Repeated-pair AP reaches 0.050, against 0.027 for Logistic Regression.

## Combined results (any next-year connection; 3 forecasts × 3 seeds; setting chosen per forecast on validation)

| Model | Full-population AP (seed range) | ROC-AUC | AP, 1 random negative | ROC-AUC, historical negatives | Precision | Recall | F1 | Correct / false alerts per forecast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Selected proposed model** (proposal 1 in 2015, merged in 2020 and 2025) | **0.0098** (0.0059–0.0126) | 0.932 | 0.943 | **0.743** | 2.68% | 1.56% | 0.019 | 2.4 / 100.1 |
| Proposal 1: Activity-Gated Partner-Choice Temporal Graph Neural Network | 0.0072 (0.0067–0.0075) | 0.932 | 0.944 | **0.745** | 2.17% | 1.32% | 0.015 | 2.2 / 111.3 |
| Proposal 2: Case-Level Partner-Choice Temporal Graph Neural Network with dated company evidence | 0.0094 (0.0087–0.0107) | 0.937 | 0.949 | 0.423 | 2.17% | 2.03% | 0.018 | 3.1 / 128.9 |
| Full-History Partner-Choice Temporal Graph Network (merged) | 0.0097 (0.0059–0.0126) | 0.931 | 0.943 | 0.737 | 2.68% | 1.56% | 0.019 | 2.4 / 89.8 |
| Feature-only partner-choice network (matched control) | 0.0099 (0.0094–0.0103) | 0.939 | 0.950 | 0.724 | 2.20% | 1.95% | 0.020 | 3.0 / 112.9 |
| Merged model without historical negatives (ablation) | 0.0092 (0.0079–0.0103) | 0.937 | 0.949 | 0.389 | 3.02% | 1.71% | 0.020 | 2.7 / 79.6 |
| Partner-Choice Temporal Graph Neural Network, 10-year, spectral (earlier best, re-run) | **0.0103** (0.0096–0.0110) | 0.937 | 0.949 | 0.409 | 2.66% | 2.58% | **0.023** | 4.1 / 124.3 |
| Joint Logistic Regression | 0.0056 (0.0055–0.0056) | 0.938 | 0.949 | 0.472 | 2.09% | 1.68% | 0.017 | 2.7 / 116.9 |
| Temporal Graph Network (Rossi et al. 2020) | 0.0007 (0.0006–0.0009) | 0.895 | 0.913 | 0.729 | 0.89% | 1.09% | 0.006 | 1.6 / 348.4 |
| DyGFormer (Yu et al. 2023) | 0.0020 (0.0013–0.0032) | 0.895 | 0.918 | 0.353 | 0.71% | 3.42% | 0.009 | 5.3 / 905.8 |
| EdgeBank (Poursafaei et al. 2022) | 0.0008 | 0.560 | 0.559 | 0.480 | 0.64% | 11.9% | 0.012 | 17.3 / 2,625.7 |
| Number of earlier joint cases | 0.0091 | 0.593 | 0.611 | 0.102 | 3.34% | 1.73% | 0.014 | 2.7 / 190.7 |

Precision, recall and F1 are averaged over the nine forecast-seed runs at each run's validation-chosen threshold. The
seed range is the lowest and highest seed's AP averaged over the three forecasts. EdgeBank and the count baseline
are deterministic. A random scorer's AP equals prevalence, about 2×10⁻⁶.

## By forecast year: chosen setting and test AP (seed range), correct / false alerts

| Model | 2015 | 2020 | 2025 |
|---|---|---|---|
| Selected proposed model | proposal 1, weight 0.5: 0.0006 (0.0005–0.0008), 0 / 60.7 | merged, weight 0.5: 0.0114 (0.0014–0.0166), 4.0 / 162.7 | merged, weight 1: 0.0173 (0.0155–0.0207), 3.3 / 77.0 |
| Proposal 1 | weight 0.5: 0.0006, 0 / 60.7 | weight 0.5: 0.0035 (0.0013–0.0076), 2.0 / 160.7 | weight 0.5: 0.0173 (0.0142–0.0196), 4.7 / 112.7 |
| Proposal 2 | hidden 32: 0.0007, 0 / 25.3 | hidden 32: 0.0130 (0.0106–0.0164), 6.0 / 264.7 | hidden 32: 0.0145 (0.0137–0.0149), 3.3 / 96.7 |
| Feature-only control | weight 0.5: 0.0007, 0 / 58.7 | weight 0.5: 0.0124, 5.7 / 165.3 | weight 1: 0.0166, 3.3 / 114.7 |
| Earlier best | 0.0007, 0 / 11.0 | 0.0120, 6.0 / 221.7 | 0.0181, 6.3 / 140.3 |
| Joint Logistic Regression | C = 0.0001: 0.0008, 0 / 11.7 | C = 0.0001: 0.0045, 4.0 / 256.7 | C = 1e-6: 0.0114, 4.0 / 82.3 |
| Temporal Graph Network | memory 64, random negatives: 0.0005, 1.0 / 176.3 | same: 0.0007, 1.7 / 528.7 | same: 0.0010, 2.0 / 340.3 |
| DyGFormer | random negatives: 0.0006, 0.3 / 134.3 | same: 0.0013, 8.3 / 1,360.7 | same: 0.0042, 7.3 / 1,222.3 |
| EdgeBank | 3-year window: 0.0003, 9 / 2,296 | same: 0.0011, 21 / 2,769 | same: 0.0009, 22 / 2,812 |
| Number of earlier joint cases | 0.0002, 0 / 3 | **0.0184**, 5 / 539 | 0.0085, 3 / 30 |

- **Settings did differ by year where the grid allowed it.**
  - The merged model and the control switched from historical-negative weight 0.5 to 1 in 2025.
  - Logistic Regression moved from C = 0.0001 to C = 1e-6.
  - The selected proposed model was proposal 1 in 2015 and the merged model in 2020 and 2025.
- **The selection rule weighs AP, ROC-AUC and historical-negative ROC-AUC equally, so it is not pure AP selection.**
  - For Logistic Regression it preferred C = 0.0001 over C = 1e-6 in 2020. That choice cost test AP (0.0045 against 0.0083).
  - For the selected model it chose the merged model, which has high historical-negative ROC-AUC, over higher-AP options in some years.
- **The 2020 merged model's low seed (0.0014)** is seed 44, whose top-ranked pairs held few true links (ROC-AUC still 0.926). Seeds 42 and 43 give 0.0166 and 0.0160.

## First-time and repeated slices (same predictions, same threshold; mean per forecast and seed)

| Model | First-time AP | First-time correct / alerts | Repeated AP | Repeated correct / alerts | Repeated precision / recall |
|---|---:|---:|---:|---:|---:|
| Selected proposed model | 0.0010 | 0.0 / 42.2 | **0.0505** | 2.4 / 60.3 | 3.4% / 7.3% |
| Proposal 1 | 0.0011 | 0.1 / 42.2 | 0.0397 | 2.1 / 71.3 | 2.5% / 6.3% |
| Proposal 2 | 0.0010 | 0.0 / 24.1 | 0.0438 | 3.1 / 107.9 | 2.5% / 9.3% |
| Feature-only control | 0.0011 | 0.1 / 32.8 | 0.0491 | 2.9 / 83.1 | 2.7% / 8.6% |
| Earlier best | **0.0014** | 0.4 / 17.4 | 0.0478 | 3.7 / 111.0 | 2.7% / 10.9% |
| Joint Logistic Regression | 0.0009 | 0.0 / 13.0 | 0.0274 | 2.7 / 106.6 | 2.2% / 8.0% |
| Temporal Graph Network | 0.0004 | 0.8 / 322.3 | 0.0121 | 0.8 / 27.7 | 4.1% / 2.8% |
| DyGFormer | 0.0003 | 0.2 / 46.8 | 0.0103 | 5.1 / 864.3 | 0.8% / 15.7% |
| EdgeBank | 0 | 0 / 0 | 0.0047 | 17.3 / 2,643 | 0.6% / 64.2% |
| Number of earlier joint cases | 0 | 0 / 0 | 0.0417 | 2.7 / 193.3 | 3.3% / 7.9% |

There are 345 first-time and 81 repeated links over the three test years, among about 68.2 million first-time
candidate pairs and 17,000 previously linked pairs per year.

## Published scores next to the same metric on our data

The published numbers come from other datasets and mostly easier protocols: one sampled negative per positive,
event-time prediction with test-time memory updates, or static edge hiding. They are context, not a head-to-head
result. The head-to-head result is the last column and the tables above.

| Paper (model, dataset) | Metric | Published | Ours: selected | Ours: proposal 1 | Ours: proposal 2 | Joint Logistic Regression (ours) | Same method retrained on our data |
|---|---|---:|---:|---:|---:|---:|---:|
| Rossi et al. 2020 (Temporal Graph Network, Wikipedia) | AP, 1 random negative | 0.985 | 0.943 | 0.944 | 0.949 | 0.949 | 0.913 |
| Rossi et al. 2020 (Temporal Graph Network, Reddit) | AP, 1 random negative | 0.987 | 0.943 | 0.944 | 0.949 | 0.949 | 0.913 |
| Rossi et al. 2020 (Temporal Graph Network, Twitter) | AP, 1 random negative | 0.945 | 0.943 | 0.944 | 0.949 | 0.949 | 0.913 |
| Yu et al. 2023 (DyGFormer, Wikipedia) | AP, 1 random negative | 0.990 | 0.943 | 0.944 | 0.949 | 0.949 | 0.918 |
| Yu et al. 2023 (DyGFormer, Wikipedia) | AP, 1 historical negative | 0.822 | 0.695 | 0.690 | 0.497 | 0.520 | 0.429 |
| Yu et al. 2023 (Temporal Graph Network, Wikipedia) | AP, 1 historical negative | 0.869 | 0.695 | 0.690 | 0.497 | 0.520 | 0.733 |
| Yu et al. 2023 (DyGFormer, UN Vote) | AP, 1 random negative | 0.556 | 0.943 | 0.944 | 0.949 | 0.949 | 0.918 |
| Poursafaei et al. 2022 (Temporal Graph Network, Wikipedia) | ROC-AUC, random negatives | 0.98 | 0.932 | 0.932 | 0.937 | 0.938 | 0.895 |
| Poursafaei et al. 2022 (Temporal Graph Network, Wikipedia) | ROC-AUC, historical negatives | 0.84 | 0.743 | 0.745 | 0.423 | 0.472 | 0.729 |
| Poursafaei et al. 2022 (EdgeBank, UN Trade) | ROC-AUC, historical negatives | 0.81 | 0.743 | 0.745 | 0.423 | 0.472 | 0.480 |
| Poursafaei et al. 2022 (Temporal Graph Network, UN Trade) | ROC-AUC, historical negatives | 0.61 | 0.743 | 0.745 | 0.423 | 0.472 | 0.729 |
| Zhou et al. 2009 (Resource Allocation, USAir, static) | ROC-AUC | 0.955 | 0.932 | 0.932 | 0.937 | 0.938 | — |
| Kondo et al. 2023 (Graph Convolutional Network with text, criminal) | ROC-AUC | 0.910 | 0.932 | 0.932 | 0.937 | 0.938 | — |
| Kondo et al. 2023 (Graph Convolutional Network with text, civil) | ROC-AUC | 0.901 | 0.932 | 0.932 | 0.937 | 0.938 | — |
| Kondo et al. 2023 (Graph Convolutional Network with text, criminal) | PR-AUC (negatives not documented) | 0.728 | not comparable | | | | |
| Mones et al. 2021 (random forest, EU Court of Justice) | ROC-AUC | > 0.95 | 0.932 | 0.932 | 0.937 | 0.938 | — |
| Wendlinger et al. 2025 (Heterogeneous Graph Enrichment, OLD201k) | macro AP, 1 random negative | 0.881 | 0.943 | 0.944 | 0.949 | 0.949 | — |
| No paper reports it | **AP over every eligible pair** | — | **0.0098** | 0.0072 | 0.0094 | 0.0056 | TGN 0.0007, DyGFormer 0.0020, EdgeBank 0.0008 |

- **On the papers' own metrics with our data:**
  - The proposals reach ROC-AUC 0.93–0.94 and AP 0.94–0.95 with one random negative.
  - On those two metrics, Logistic Regression matches them (0.938 / 0.949).
  - Only historical negatives and full-population AP separate the models.
- **The retrained paper methods score below their published values,** for example the Temporal Graph Network at 0.913 against 0.985. That is a task-difficulty effect: yearly forecasts of rare links with no test-time updates.
- **Against those retrained methods on our data,** the selected model is higher on every column except AP with one historical negative. There the Temporal Graph Network scores 0.733 against our 0.695, although its full-population AP is 14× lower.

## Limitations

- **Exploratory test years.** 2015, 2020 and 2025 were used in earlier trials, so these results are not a fresh untouched test.
- **Validation is one year (T−1).** Thresholds and settings transfer imperfectly. 2015 thresholds produced no correct alerts for any partner model.
- **Logistic Regression grid.** The grid was extended in three steps after validation results. This is disclosed above; no test result was used.
- **No patent or deal data.** Proposal 2's dated company evidence is limited to signals built from the merger-case graph.
- **Paper methods re-implemented, not run from the authors' code.** They are adapted to annual snapshots with no test-time memory updates, and DyGFormer's padding is masked.
- **Precision–recall curves** (`precision_recall_by_year.png`) are drawn for seed 42 only. Every seed's numbers are in the CSV files.

## Protocol

**Data.** `data/processed/cases_clean.parquet` (SHA-256 recorded in every validation file). A forecast for year T
uses only cases dated before 1 January T.

**Target and population.** The positive event is joint participation of two historically known companies in an EU
merger case during year T. First-time pairs (never linked before T) and repeated pairs (linked before T) are
predicted together by **one output** and ranked together. Every unordered pair of companies seen before T is
scored. No sampled negatives, no shortlist, no activity filter.

| Forecast T | Validation year | Training target years | Eligible test pairs | Test links |
|---|---|---|---:|---:|
| 2015 | 2014 | 1998–2013 | 38,794,836 | 102 |
| 2020 | 2019 | 1998–2018 | 65,912,421 | 140 |
| 2025 | 2024 | 1998–2023 | 99,920,316 | 184 |

**One fitted model per forecast and seed.** Each configuration is trained once on target years 1998 … T−2 (inputs
strictly before each target year). The same fitted model scores every eligible pair of the validation year T−1
and of the test year T. Seeds 42, 43, 44 (EdgeBank and the count baseline are deterministic and run once).

**Thresholds.** Each configuration's decision threshold maximises combined F1 on its own validation year and is
then frozen for the test year (no default 0.5). The first-time and repeated rows are slices of the same predictions
at that one threshold.

**Hyperparameter selection, separately for each forecast** (rule fixed before any test result was read): within a
model family, average each setting's validation full-population average precision (AP), validation ROC-AUC and
validation historical-negative ROC-AUC over seeds; rank the settings on each; keep the lowest mean rank, with ties
going to validation AP. The **selected proposed model** applies the same rule across the settings chosen for
proposal 1, proposal 2 and the merged model. Test rows of the chosen settings are looked up only afterwards.

**Model families and settings (training type: joint, one output, for every model).**

| Family | What it is | Settings searched |
|---|---|---|
| Proposal 1: Activity-Gated Partner-Choice Temporal Graph Neural Network | Activity tower with "ready for a new partner" company features (share of new-partner meetings, recent new and repeat meetings, years since each); 7- and 10-year company–case–sector graph encoders with a GRU over yearly snapshots; pair-history tower whose contribution is gated by the lower of the two companies' activity; trained with the listwise partner-choice loss plus a pairwise loss against historical negatives (old pairs that stay quiet). Score = mean of the 7- and 10-year models. | historical-negative weight 0.5 or 1 |
| Proposal 2: Case-Level Partner-Choice Temporal Graph Neural Network with dated company evidence | 10-year company–case–sector encoder with a symmetric pair decoder; dated evidence = case-size-weighted and 5-year time-decayed joint-history counts, time-decayed shared neighbours (spectral features) and sector affinity. Patent and deal data in the original proposal are not available, so these graph-derived dated signals substitute for them. | hidden size 32 or 48 |
| Full-History Partner-Choice Temporal Graph Network (merged proposal) | All yearly graphs since 1990, joint activity head, historical-negative training. | weight 0.5 or 1 |
| Feature-only partner-choice network (matched control) | Same features and losses, no graph encoder. Isolates the graph's contribution. | weight 0.5 or 1 |
| Ablation | Merged model without historical-negative training. | fixed |
| Earlier best | 10-year partner-choice network with spectral features, unnormalised score (the 0.0102 AP model of `../partner_plus/`), re-run under this protocol. | fixed |
| Joint Logistic Regression | 44 historical + 6 spectral pair features, standardised, L2. | C ∈ {1, 0.1, 0.01, 0.001, 0.0001, 1e-5, 1e-6} (see note) |
| Temporal Graph Network (Rossi et al. 2020) | GRU memory updated in yearly batches with case messages, one-layer temporal attention over the 10 most recent partners, symmetric MLP decoder, binary cross-entropy with one negative per positive. | memory 64 or 128 × negatives random or historical+random |
| DyGFormer (Yu et al. 2023) | Last 32 interactions per company, neighbour co-occurrence encoding, patches of 4, two-layer Transformer, symmetric decoder. Padding patches are masked; scoring drops padding exactly (max difference 1.3e-7). | negatives random or historical+random |
| EdgeBank (Poursafaei et al. 2022) | Predicts a link if the pair was linked before (unlimited memory) or in the last 3 years. | memory unlimited or 3-year |
| Number of earlier joint cases | Memory baseline. | fixed |

**Note on the Logistic Regression grid.** The first grid was C ∈ {1, 0.1}. On validation it fell far below the joint
Logistic Regression of `../rolling_origin/` (whose grid reached C = 0.001), so the grid was extended to 0.01 and
0.001, then to 0.0001, then to 1e-5 and 1e-6, each time because the smallest value was still the best on
**validation**. Validation AP is flat from 0.0001 to 1e-6 for 2020 and 2025. No test result was read before the grid
was final. Extra settings are in `src/final_tuned_logistic.py`; results in `*_logistic*_seed*.json`.

**Matching between our models and the paper methods.** The paper methods are re-implemented here and trained on the
same target years, seeds, cutoff-only inputs and full-population evaluation as our models; they do not see the
spectral or readiness features. Differences from the papers: annual snapshots instead of continuous time, no
test-time memory updates (all scoring happens at the 1 January cutoff), and our population of every eligible pair
instead of one sampled negative per positive.

## How the paper metrics are computed on our data

The papers report metrics on sampled negatives. We compute the same quantities from the full-population scores:
- **ROC-AUC with random negatives:** exact over all negatives (equal to the expected ROC-AUC with one random
  negative per positive).
- **AP with one random negative per positive:** Monte Carlo over 500 draws (a random scorer gives 0.5).
- **Historical negatives (Poursafaei et al. 2022, Yu et al. 2023):** all test positives against previously linked
  pairs that do not link in the test year; ROC-AUC exact, AP with one historical negative per positive.
- **Full-population AP:** our primary measure; no paper reports it.

## Files

- `selection_validation_only.csv`: every setting's validation means, ranks and the selection flag, per forecast.
- `summary_any.csv`: selected settings, combined test results averaged over forecasts and seeds (with seed range and per-year AP).
- `selected_by_year.csv`: the same per forecast, with the chosen setting.
- `summary_first_time_repeat.csv`: first-time and repeated slices at the same threshold.
- `head_to_head.csv`: wins, ties and losses on each forecast and seed.
- `literature_table.csv`: published scores next to the same metric on our data.
- `precision_recall_by_year.png`: full-population precision–recall curves (seed 42).
- `metrics_by_year_and_seed_all_configs.csv`: every setting's test result (diagnostic; never used for selection).
- `verification.json`: populations, positives, drift and threshold checks.
- Per forecast folder: `validation*_seed*.json`, `test*_seed*.json`, checkpoints and Logistic Regression models.
- Code: `src/final_tuned_trial.py`, `src/final_tuned_logistic.py`, `src/final_tuned_report.py`. Launchers:
  `launch.sh`, `launch_logistic*.sh`.

The fixed-setting 2015 record from earlier today is preserved in `../final_model/`.
