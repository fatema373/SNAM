# SNAM: company co-participation prediction

CSCE 5265 Social Network Analysis and Mining project — Ahmad Abdelaal and Fatema Hesham.

The project asks whether two previously observed participants will share a merger case next year. A link means shared case participation. It does not identify an acquisition direction.

**Dataset updated 30 October 2026:** preprocessing now prefers structured `caseCompanies`, falls back to slash-separated titles, and excludes reviewed whole CVC/KKR identities. The new sector graph adds source-code hierarchy and historical company–sector profiles. [Scripts, data locations and rules](docs/PREPROCESSING_AND_GRAPH.md). All model results below were retrained on this dataset on 30–31 October 2026. The models do not use the sector-graph extension yet.

[Current project update](PROJECT_UPDATE.md) · [Detailed earlier documentation](docs/updates/README_detailed_2026-10-30.md)

## Model result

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
