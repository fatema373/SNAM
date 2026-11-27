# SNAM: company co-participation prediction

CSCE 5265 Social Network Analysis and Mining project — Ahmad Abdelaal and Fatema Hesham.

The project asks whether two previously observed participants will share a merger case next year. A link means shared case participation. It does not identify an acquisition direction.

**Dataset updated 30 October 2026:** preprocessing now prefers structured `caseCompanies`, falls back to slash-separated titles, and excludes reviewed whole CVC/KKR identities. The new sector graph adds source-code hierarchy and historical company–sector profiles. [Scripts, data locations and rules](docs/PREPROCESSING_AND_GRAPH.md). All model results below were retrained on this dataset on 30–31 October 2026. Those experiments do not use the sector-graph extension; the local sector retraining below does.

[Current project update](PROJECT_UPDATE.md) · [Detailed earlier documentation](docs/updates/README_detailed_2026-10-30.md)

## Final model (27 November 2026): Partner-Choice Temporal Graph Neural Network

**Our final model is the Partner-Choice Temporal Graph Neural Network with historical-negative training.** We trained it
on the same EU merger data, with the same test, as the methods from the literature. We compare them in two ways.

**1. Ranking every pair (average precision).** Our model puts the real future connections higher in the ranking
than every method from the literature. Its average precision is:
- **14× the Temporal Graph Network** (Rossi et al. 2020)
- **12× EdgeBank** (Poursafaei et al. 2022)
- **4.9× DyGFormer** (Yu et al. 2023)
- **1.8× Joint Logistic Regression**

Every score here is small (ours is 0.0098), so these ratios are large even though each absolute gap is under 0.01.

**2. Actual yes/no predictions (alert threshold chosen on validation data).**
- **More accurate alerts.** About 2.7% of our alerts are correct, against 0.6–0.9% for the paper methods, so each of our alerts is 3–4× more likely to be right.
- **They find more links, at a cost.** DyGFormer and EdgeBank find more real links than we do: 5.3 and 17.3 a year, against our 2.4 out of 142. To do that they raise 9× and 26× as many alerts.
- **Overall (F1):** we beat the paper methods by 1.6–2.9×. Against Joint Logistic Regression the result is close: F1 0.019 against 0.017.

Full details, every number and the protocol are in [results/analysis/final_tuned/README.md](results/analysis/final_tuned/README.md).

### The task

For every pair of companies seen in EU merger cases before 1 January of year T, predict whether the two companies
will appear together in a merger case during year T. One model covers both kinds of link: **first-time pairs** that
have never shared a case, and **repeated pairs** that have. In 2025 that means ranking 99.9 million possible pairs
to find the 184 that actually link.

### What the model does

1. **It splits the question in two.**
   - *Will each company be active next year?* An activity model, built on the company co-participation graph, gives each company a probability `p`.
   - *If a company is active, which partner will it choose?* A partner model scores how well two companies fit together.

   The pair score is `log p(A) + log p(B) + log(q(A) + q(B)) + fit(A, B)`. Here `q` is a company's tendency to take part in joint cases. This matters because most of the 100 million pairs are impossible simply because one company will not be active.
2. **It learns by choosing partners, not by yes/no.** For every company that really linked in a training year, the model must rank its true partner above every other active company (a listwise softmax). Most link-prediction models instead compare one real link with one random fake link.
3. **It reads the graph over time.** Each year has a company–case–sector graph. A graph network encodes each year, and a recurrent unit (GRU) carries company states forward over 7 years, 10 years or the full history since 1990.
4. **It is trained against old pairs that went quiet.** An extra penalty fires whenever a pair that linked before, but does not link this year, outranks a true link. Its weight is 0.5 or 1. This is the technique that made the difference on the literature's hardest test.
5. **Pair inputs:**
   - 44 history features: earlier joint cases, recency, shared neighbours, sectors, activity.
   - 6 graph-shape (spectral) features.
   - Proposal 1 adds "ready for a new partner" company features and a pair-history signal that is switched on only when both companies are likely to be active.

**Two proposed versions were trained:**
- **Proposal 1: Activity-Gated Partner-Choice Temporal Graph Neural Network.**
- **Proposal 2: Case-Level Partner-Choice Temporal Graph Neural Network with dated company evidence.**

A full-history merged version was trained as well. The final model is chosen among them **separately for each
forecast year, using validation data only**: proposal 1 for 2015, the merged version for 2020 and 2025.

### How it was tested (identical for every model)

- **Forecasts:** 2015, 2020 and 2025.
- **Train / validate / test:** train on target years 1998 to T−2, choose settings and the alert threshold on year T−1, then test once on year T.
- **Population:** **every eligible pair is scored**, 204.6 million pair-years in total. No sampling and no shortlist.
- **Repeats:** three training runs (seeds 42, 43, 44) per forecast.
- **Literature methods:** the Temporal Graph Network, DyGFormer, EdgeBank and Joint Logistic Regression were trained on the same data and years and tuned the same way.

### Results on our data

#### Ranking every pair

The main measure is average precision over every eligible pair: how well the real future links are ranked at the top
among all ~100 million pairs. A random guess scores about 0.000002.

The comparison column is **ours ÷ theirs − 1, computed on average precision only**. It compares ranking scores, not
numbers of predictions; the next table shows those. Because every score is below 0.011, a small absolute gap gives a
large percentage: 0.0098 against 0.0007 is +1,292%, or 13.9 times.

| Model | Average precision | Our average precision compared with theirs | ROC-AUC | ROC-AUC against old quiet pairs |
|---|---:|---:|---:|---:|
| **Partner-Choice Temporal Graph Neural Network (our final model)** | **0.0098** | — | 0.932 | **0.743** |
| Proposal 1: Activity-Gated Partner-Choice Temporal Graph Neural Network | 0.0072 | +36% (1.4×) | 0.932 | 0.745 |
| Proposal 2: Case-Level Partner-Choice Temporal Graph Neural Network | 0.0094 | +4% (1.04×) | 0.937 | 0.423 |
| Joint Logistic Regression | 0.0056 | **+76% (1.8×)** | 0.938 | 0.472 |
| Temporal Graph Network (Rossi et al. 2020) | 0.0007 | **+1,292% (13.9×)** | 0.895 | 0.729 |
| DyGFormer (Yu et al. 2023) | 0.0020 | **+387% (4.9×)** | 0.895 | 0.353 |
| EdgeBank (Poursafaei et al. 2022) | 0.0008 | **+1,117% (12.2×)** | 0.560 | 0.480 |
| Count of earlier joint cases | 0.0091 | +8% (1.08×) | 0.593 | 0.102 |
| Earlier partner-choice model without historical negatives | 0.0103 | −5% (0.95×) | 0.937 | 0.409 |
| Same partner-choice model without the graph encoder | 0.0099 | −1% (0.99×) | 0.939 | 0.724 |

#### Actual predictions: correct alerts, precision and recall

Each model raises an alert for every pair whose score is above a threshold. The threshold is chosen on the validation
year to maximise F1, then frozen for the test year. Counts are per forecast year, averaged over the three forecasts
and three training runs. Each forecast year has on average **142 real links** among about 68 million pairs: 102 in
2015, 140 in 2020 and 184 in 2025.

| Model | Alerts per year | Correct | False alerts | Precision | Recall | F1 | Our F1 compared with theirs |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Partner-Choice Temporal Graph Neural Network (our final model)** | 103 | 2.4 | 100 | **2.7%** | 1.6% | **0.019** | — |
| Proposal 1: Activity-Gated Partner-Choice Temporal Graph Neural Network | 114 | 2.2 | 111 | 2.2% | 1.3% | 0.015 | +29% |
| Proposal 2: Case-Level Partner-Choice Temporal Graph Neural Network | 132 | 3.1 | 129 | 2.2% | 2.0% | 0.018 | +6% |
| Joint Logistic Regression | 120 | 2.7 | 117 | 2.1% | 1.7% | 0.017 | +14% |
| Temporal Graph Network (Rossi et al. 2020) | 350 | 1.6 | 348 | 0.9% | 1.1% | 0.006 | **+194% (2.9×)** |
| DyGFormer (Yu et al. 2023) | 911 | 5.3 | 906 | 0.7% | 3.4% | 0.009 | **+109% (2.1×)** |
| EdgeBank (Poursafaei et al. 2022) | 2,643 | 17.3 | 2,626 | 0.6% | 11.9% | 0.012 | **+56% (1.6×)** |
| Count of earlier joint cases | 193 | 2.7 | 191 | 3.3% | 1.7% | 0.014 | +35% |
| Earlier partner-choice model without historical negatives | 128 | 4.1 | 124 | 2.7% | 2.6% | 0.023 | −17% |
| Same partner-choice model without the graph encoder | 116 | 3.0 | 113 | 2.2% | 2.0% | 0.020 | −5% |

Precision, recall and F1 are averaged over the nine forecast-and-run combinations, so they differ slightly from
dividing the averaged counts.

What the two tables say together:
- **Against the paper methods:** our alerts are 3–4× more often correct. DyGFormer and EdgeBank find more real links, but only by raising 9× and 26× as many alerts, and over 99% of their alerts are wrong.
- **Against Joint Logistic Regression:** our ranking lead (+76% average precision) is much larger than our lead at the alert threshold (+14% F1). Both models find about 2–3 real links a year.
- **Two of our own variants have slightly higher F1:** the earlier partner-choice model and the version without the graph encoder.
- **By year, our final model found** 0 of 102 real links in 2015, 4.0 of 140 in 2020 and 3.3 of 184 in 2025.

### Published scores from the papers, next to ours

These papers used other datasets and mostly easier tests: one real link against one random fake link, or hiding
known edges rather than forecasting a year ahead. The comparison is context; the fair head-to-head is the table above.

| Paper (model, their dataset) | Metric | Published | Our final model | Difference |
|---|---|---:|---:|---:|
| Rossi et al. 2020 (Temporal Graph Network, Wikipedia) | AP, 1 random negative | 0.985 | 0.943 | −4% |
| Rossi et al. 2020 (Temporal Graph Network, Reddit) | AP, 1 random negative | 0.987 | 0.943 | −4% |
| Rossi et al. 2020 (Temporal Graph Network, Twitter) | AP, 1 random negative | 0.945 | 0.943 | −0.2% |
| Yu et al. 2023 (DyGFormer, Wikipedia) | AP, 1 random negative | 0.990 | 0.943 | −5% |
| Yu et al. 2023 (DyGFormer, Wikipedia) | AP, 1 old-pair negative | 0.822 | 0.695 | −15% |
| Yu et al. 2023 (Temporal Graph Network, Wikipedia) | AP, 1 old-pair negative | 0.869 | 0.695 | −20% |
| Yu et al. 2023 (DyGFormer, UN Vote) | AP, 1 random negative | 0.556 | 0.943 | **+70%** |
| Poursafaei et al. 2022 (Temporal Graph Network, Wikipedia) | ROC-AUC, random negatives | 0.98 | 0.932 | −5% |
| Poursafaei et al. 2022 (Temporal Graph Network, Wikipedia) | ROC-AUC, old-pair negatives | 0.84 | 0.743 | −12% |
| Poursafaei et al. 2022 (EdgeBank, UN Trade) | ROC-AUC, old-pair negatives | 0.81 | 0.743 | −8% |
| Poursafaei et al. 2022 (Temporal Graph Network, UN Trade) | ROC-AUC, old-pair negatives | 0.61 | 0.743 | **+22%** |
| Zhou et al. 2009 (Resource Allocation, USAir) | ROC-AUC | 0.955 | 0.932 | −2% |
| Kondo et al. 2023 (Graph Convolutional Network with text, criminal cases) | ROC-AUC | 0.910 | 0.932 | **+2%** |
| Kondo et al. 2023 (Graph Convolutional Network with text, civil cases) | ROC-AUC | 0.901 | 0.932 | **+3%** |
| Mones et al. 2021 (random forest, EU Court of Justice) | ROC-AUC | > 0.95 | 0.932 | about −2% |
| Wendlinger et al. 2025 (Heterogeneous Graph Enrichment, German legal citations) | AP, 1 random negative | 0.881 | 0.943 | **+7%** |

When the papers' methods are retrained on our data, their scores drop well below the published values: the Temporal
Graph Network falls from 0.985 to 0.913 on its own metric. Our model stays above all of them.

### Limitations

- **What actually drives the gain.** The gain comes from the partner-choice design and historical-negative training. The same model without the graph encoder scores within 1%, so the graph encoder itself adds little.
- **Few links are found.** At the alert threshold, every model finds only a small share of the real links. Ours finds on average 2.4 of the 142 a year, and none in 2015.
- **2015 cannot be predicted** by any model; every model has average precision ≤ 0.001.
- **First-time links stay hard:** first-time average precision is about 0.001, while repeated pairs reach 0.050.
- **Exploratory test years.** 2015, 2020 and 2025 were used in earlier experiments, so this is not a fresh untouched test.

### Reproduce

```sh
# 1. Company-activity probabilities (stage 1), once per seed
uv run --extra temporal python -m src.pmp_activity --prepare
uv run --extra temporal python -m src.pmp_activity --variant pmp --seed 42   # repeat for gnn and seeds 43, 44
# 2. Train and score every model for one forecast and seed (about 2 h on one CPU thread for 2025)
uv run --extra temporal python -m src.final_tuned_trial --year 2025 --seed 42 --threads 1
uv run --extra temporal python -m src.final_tuned_logistic --year 2025 --seed 42   # also --stronger, --strongest
# 3. Per-forecast selection, tables and figure
uv run --extra temporal python -m src.final_tuned_report
```

`results/analysis/final_tuned/launch*.sh` runs all forecasts and seeds in parallel. The trained weights are in
`results/analysis/final_tuned/<year>/checkpoints_seed*.pt`. The first run builds feature caches under
`data/processed/`, which needs `lightgbm` for the reference activity scores.

## Earlier results (October 2026): sector retraining

These and the following sections are kept as the record of earlier experiments. The final model above supersedes
their conclusion that no model beat logistic regression.

The [new three-year sector graph notebook](notebooks/sector_temporal_retraining.ipynb) finds **5/100 correct pairs in 2025: 5% precision and 2.72% recall**. The previous graph architecture retrained on the same data, feature-only neural model and logistic control also find 5. All five are repeats; no added graph benefit is demonstrated.

Continue with validation-selected `sector_graph_3yr` and keep the simpler controls. [Saved weights, preprocessing and results](results/analysis/sector_temporal_retraining/README.md). Three of the earlier 8 successes involve now-excluded CVC/KKR labels; the new graph finds the other 5. The old 8 and new 5 use different participant policies and candidate universes.

## Earlier results (October 2026): broader model comparison

**No model has beaten logistic regression.** In [the final comparison](results/analysis/what_works/README.md), logistic regression finds 19 of 300 correct pairs across 2023–2025, and the temporal GNN with weighted cross-entropy ties it. Weighted cross-entropy and focal loss show no reliable difference, on a [linear model](results/analysis/loss_comparison/README.md) or on the GNN. Nearly all hits are repeats; first-time pairs reach about 3 of 300. [Routing the GNN through sectors or regulation](results/analysis/graph_routes/README.md) barely changed its results. [TGN and DyGFormer](results/analysis/proposal_temporal/README.md) tie logistic regression with pair features and fall far behind without them, and [the classical methods](results/analysis/proposal_classical/README.md) stay below it. Overall accuracy is misleading because predicting no links gives about 99.9998%.

**Repeat pairs only:** among 61,820 candidates that have already shared a case, with 106 real pairs across 2023–2025, [logistic regression](results/analysis/repeat_pairs/README.md) finds 21 of 300, with 7.0% precision and 19.8% recall. [Grouping companies by parent](results/analysis/parent_groups/README.md), [a search of 110 options](results/analysis/repeat_search/README.md), [company types and EC documents](results/analysis/company_information/README.md) and [43 tuned options](results/analysis/company_information/README.md#tuning) each chose a model that found 18–19 of 300. None reliably beat the baseline.

These are exploratory results from reused evaluation years. No 2026 forecasts have been generated.

**Keep logistic regression as the number to beat**, and compare the temporal GNN in [the improved temporal GNN notebook](notebooks/improved_temporal_graph.ipynb) against it. Its fitted weights and scaler are saved.

The [continuation model and future-model plan](PROJECT_UPDATE.md#graph-model-to-continue) records the saved files and later experiments: text-feature GCN, attention TGN, Dynamic Graph Transformer, Heterogeneous Graph Enrichment, and revisiting Local Path and Resource Allocation.

## Data

The unchanged source is committed at `data/raw/case-data-M.json`, together with canonical cleaned data and sector-graph exports under `data/processed/`. Local caches, archived datasets and `.venv` remain Git-ignored. The EC document text in `data/external/` is also Git-ignored, so the tuning notebook cannot be re-run from a fresh clone; its results are committed. See [the data inventory](data/README.md).

The updated cleaned export has 10,169 cases and 14,878 participant labels from 1990 through partial 2026. It uses structured company metadata for 6,202 retained cases and title fallback for 3,967. Names remain heuristic identities; some labels represent funds or assets. See the regenerated reports for the current network counts.

Case initiation is the event date. Notification date is retained, and the two can fall in different years. Sector and regulation fields are available; dedicated legal-basis fields are empty. Historical public availability of the export fields is unverified.

## Run

```sh
uv sync --extra temporal
uv run --extra temporal python -m unittest discover -s tests -v
```

The temporal extra installs PyTorch. Open a notebook using the project's `.venv` Python kernel.

To rebuild preparation and graph outputs when needed:

```sh
uv run --extra temporal python main.py
```

`main.py` regenerates pipeline reports/tables and processed data. It does not run the model notebooks.

## Pipeline

| File | Job |
|---|---|
| `src/prepare_data.py` | Read merger cases, structured/title participants and dates |
| `src/names.py` | Split and normalize names |
| `src/clean_data.py` | Apply case/name cleaning rules |
| `src/build_network.py` | Build graphs, measures and historical snapshots |
| `src/build_sector_graph.py` | Export typed graph, sector hierarchy and annual company–sector profiles |
| `src/feasibility.py` | Count eligible future pairs and coverage |
| `src/robustness.py` | Compare resolved CVC/KKR exclusion with intact identities |

The main parser protects `A/S`, `NV/SA` and `SA/NV` before splitting participant strings. The cleaner excludes whole identities listed in `config/excluded_participants.csv`, retaining cases and compound names requiring review. Ancillary `.AP` cases and cases missing initiation dates are excluded. Asset labels are flagged, not removed. Broad suffix stripping, aliases and asset handling still need identity review. The earlier investment-firm check records background; the current user-selected exclusion policy is documented in [the preprocessing guide](docs/PREPROCESSING_AND_GRAPH.md).

## Graphs and models

The company projection has one undirected edge per shared-case pair. Weight counts shared cases. The complete 1990–2026 graph is saved as `data/processed/company_network.graphml`; 2026 is partial.

Temporal models use annual case/company/sector/regulation graphs. The GCN processes each graph, a GRU updates company states, and a decoder scores pairs. The improved model also uses cumulative pair/company summaries. First-time eligibility always checks all previous history, even when graph inputs cover fewer years.

| Notebook | Use |
|---|---|
| [Model readiness](notebooks/model_readiness.ipynb) | Data depth, sparsity and professor's feasibility question |
| [Network visualization](notebooks/network_visualization.ipynb) | Complete graph and a hub close-up |
| [Small temporal GNN](notebooks/simple_temporal_graph_model.ipynb) | Shortest GCN–GRU example |
| [Full-history GNN](notebooks/temporal_graph_full_history.ipynb) | History from 1990; 1/3/5/10-year graph inputs |
| [Simple GNN: pruning and losses](notebooks/simple_gnn_pruning_losses.ipynb) | Division-or-unknown filtering; BCE, weighted BCE and focal loss across 1/3/5/10-year histories |
| [Simple GNN: all pruning methods](notebooks/simple_gnn_all_pruning_losses.ipynb) | All 84 pruning/loss/history settings |
| [Simple GNN: loss tuning](notebooks/simple_gnn_loss_tuning.ipynb) | Validation-only positive-weight and focal alpha/gamma search |
| [Revised-data sector GNN](notebooks/sector_temporal_retraining.ipynb) | Current retraining and sector-enriched graph comparison |
| [Improved temporal GNN](notebooks/improved_temporal_graph.ipynb) | Richer features, graph variants and matched controls |
| [Ensembles](notebooks/temporal_model_ensembles.ipynb) | All model pairs/triples/all-four combinations |
| [Loss comparison](notebooks/loss_comparison.ipynb) | Weighted cross-entropy against focal loss on a linear model |
| [Final comparison](notebooks/what_works.ipynb) | Logistic regression, trees, feature-only model and GNN with three losses, on the same schedule |
| [Graph routes](notebooks/graph_routes.ipynb) | GNN versions that connect companies through sectors or regulation |
| [Classical proposal methods](notebooks/proposal_classical.ipynb) | Adamic-Adar, Resource Allocation, Preferential Attachment, DCSBM and baselines |
| [Temporal proposal models](notebooks/proposal_temporal.ipynb) | Compact TGN and DyGFormer, with and without pair features |
| [Repeat pairs](notebooks/repeat_pairs.ipynb) | Models trained and scored only on pairs that have already shared a case |
| [Parent groups](notebooks/parent_groups.ipynb) | Repeat-pair logistic regression with company names grouped by parent |
| [Repeat search](notebooks/repeat_search.ipynb) | 110 model and feature options on repeat pairs |
| [Company information](notebooks/company_information.ipynb) | Reranking repeat pairs with company types and EC document flags |
| [Company information tuning](notebooks/company_information_tuning.ipynb) | 43 tuned options, including document wording |

Earlier logistic, diagnostic, class-imbalance, paper-based, history-window and static multipartite experiments remain in `notebooks/`. Their detailed methods/results are in `results/analysis/` and [the complete work record](docs/updates/PROJECT_UPDATE_detailed_2026-10-30.md). Different schedules are documented; the results are not a single controlled league table.

## Keep in mind

- Models only score participants known before the forecast year.
- Full-period centralities and future outcomes must not enter historical features.
- Multi-party cases create several dependent pair labels.
- The final network table currently omits the cleaner's asset flag and Newman weights.
- Decision labels use a priority rule, not a full terminal-decision chronology.
- Older teaching notebooks (`data_preparation`, `cleaning_eda`, `explore`) contain earlier embedded pipeline code. Use `main.py` for canonical data; those notebooks can overwrite outputs with older logic.

The [project update](PROJECT_UPDATE.md) lists current results and open decisions. The archived documentation retains the longer review notes.
