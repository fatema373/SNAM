# SNAM: project update

Updated **30 October 2026**. This covers the local work on this project.

**Dataset revision:** the canonical dataset now uses structured company metadata first, slash-title fallback, and whole-identity CVC/KKR exclusion. The sector extension exports source-code hierarchy and historical company–sector profiles. See [the preprocessing guide](docs/PREPROCESSING_AND_GRAPH.md) for scripts, outputs and rules. The model results and earlier work record below predate this revision; no model has been retrained on the new data or graph extension. Main pipeline reports have been regenerated separately.

## Where we are now

The improved temporal graph model found **8 correct pairs among its top 100 predictions for 2025**. The feature-only neural model also found 8. Combining the models did not improve that result. All eight successes were repeated relationships, across six cases.

The code works, but prediction quality remains limited. We have not shown that graph message passing adds value over the simpler controls. No 2026 forecast list has been produced.

## What we predict

**Will two previously observed participants appear together in at least one merger case next year?** This predicts shared case participation; it does not identify an acquirer and target.

Earlier experiments also tested first-time relationships: pairs never observed together before. The latest GNN and ensemble experiments predict any occurrence, including repeats. Predicting two companies active in separate cases, or a single company's activity, was discussed but not implemented.

## Data and graph

| Period | Cleaned cases | Participant labels | Distinct pair links |
|---|---:|---:|---:|
| 1990–2025 | 9,979 | 13,833 | 19,664 |
| Including partial 2026 | 10,169 | 14,072 | 20,146 |

History starts on 4 October 1990. The export ends on 24 August 2026, so 2026 is partial. Main evaluation stops at 2025.

Through 2025, **77.5% of participants appear in only one case**. In the 2025 prediction task, there are 195 actual positive pairs among 88,824,456 candidates with two known endpoints. Future pairs involving previously unseen participants are excluded.

The company graph connects labels sharing a case. Repeated cases increase the edge weight. Multi-party cases create triangles automatically. The temporal model instead uses annual graphs with **case, company, sector and regulation nodes**. Its GRU carries company states across years. The regulation node is a proxy because the legal-basis fields are empty.

## Work completed

1. Reviewed the actual code, data and selected original papers; corrected the earlier 2014-start assumption.
2. Protected the internal slash in Danish `A/S`, preventing fake participant nodes.
3. Preserved CVC/KKR names after checking their identities; retained the old deletion rule only as a sensitivity comparison.
4. Rebuilt the full-period graphs, annual summaries and feasibility reports, separating partial 2026.
5. Analyzed sparsity, data depth, known-company coverage, recent activity and shared partners.
6. Tested logistic baselines, weighting, calibration, hard negatives, paper-based methods and 1/3/5/10-year histories.
7. Built multipartite graphs, static graph embeddings, actual GCN–GRU models and full-history variants.
8. Added richer node features and pair history; tested relation-specific messages and model ensembles.
9. Created graph visuals and checks for time cutoffs, labels, symmetry, gradient flow and ranking.

The complete experiment history, older numbers and file references are kept in [the detailed record](docs/updates/PROJECT_UPDATE_detailed_2026-10-30.md). Earlier papers, proposal files and graph pilots remain in the workspace.

## Latest results

All rows below use 2025 and 100 predictions. These are correct-pair counts, not overall classification accuracy.

| Model or combination | Correct /100 |
|---|---:|
| Minimal GNN, with 1/3/5/10-year inputs | 0 |
| Improved three-year temporal GNN | **8** |
| Feature-only neural control | **8** |
| Matched logistic control | 7 |
| Historical pair memory | 4 |
| Validation-selected three-model ensemble | 6 |
| All four: reciprocal-rank fusion | 7 |
| All four: Borda rank points | 6 |
| All four: agreement voting | 4 |

An earlier validated logistic run also found 8, using different training sampling. The new GNN is therefore an improvement over the minimal GNN, not a new overall best result. That is 8% precision and 4.10% recall among eligible pairs.

The improved study fitted targets 1991–2019, selected on 2020–2022, then refitted through 2022. The chosen graph input is 2022–2024; cumulative pair/company features use all earlier history.

We tested 33 ensemble variants. The selected triple combined the GNN, feature-only neural model and pair memory. Its validation gain did not transfer to 2025. The two neural models share 92 of their top 100 predictions. Expanding each component to 1,000 predictions gave the ensemble more candidates, but no tested combination exceeded 8/100.

## Graph model to continue

Continue with **`shared_3yr`**, the validation-selected graph model in [the improved temporal graph notebook](notebooks/improved_temporal_graph.ipynb). The implementation and fitted weights already exist.

- **Structure:** annual company–case–sector–regulation graphs, shared graph message transforms, a GRU over three years, and a symmetric pair decoder with 11 historical pair features.
- **History:** starts in 1990. For the 2025 evaluation, graph inputs are 2022–2024; cumulative features use all available earlier history.
- **Saved model:** [weights](results/analysis/improved_temporal_graph/model_shared_3yr.pt), [feature scaler](results/analysis/improved_temporal_graph/scaler_2022.npz) and [experiment settings](results/analysis/improved_temporal_graph/manifest.json). The notebook defines the model and checks reloading.
- **Result:** 8/100 correct, 8% precision and 4.10% recall; all eight are repeats. It is our selected graph baseline, while the feature-only control ties it. Keep that control in future comparisons.

## Models to try later

These are planned paper-inspired comparisons, not additional completed experiments. Keep the same target, historical cutoffs and evaluation rules when comparing them.

| Model | Plan |
|---|---|
| Graph Convolutional Network with text features | First priority: the proposed closest fit to our case data. Use only text available before the forecast cutoff. Choose and document the exact paper implementation before training. |
| Temporal Graph Network with attention | Try event-based graph memory and attention. Adapt it to next-year pair prediction; our current annual GCN–GRU is not TGN. |
| Dynamic Graph Transformer | High-priority candidate, such as DyGFormer. Test whether it improves our results; “absolute best” is not established for this dataset. |
| Heterogeneous Graph Enrichment model | Adapt the legal-graph enrichment approach to historical company/case information. The current typed graph is not a reproduction of that model. |
| Local Path similarity | Revisit as a simple graph baseline. A basic version was already tested in the paper-based experiment. |
| Resource Allocation similarity | Revisit as a simple graph baseline. A basic version was already tested in the paper-based experiment. |

Select the exact paper/version and verify that its inputs are available at prediction time before implementing each new model. The current evidence does not establish which proposed model will perform best.

## Main limits

- Results depend on current name cleaning; labels can include funds and assets.
- Dates use case initiation. Historical public availability and export completeness were not independently verified.
- Sector codes describe cases, rather than independently verified company industries.
- Most companies have little repeated history; unseen future companies are excluded.
- Predicting no links gives about 99.9998% accuracy. Correct pairs, precision and recall are the useful measures here.
- Evaluation years have been reused. These are exploratory findings, not independent confirmation or reliable event probabilities.

## Code, checks and files

The small GNN notebook has 185 code lines across six cells. The ensemble helpers now use clearer names and explicit steps. All 132 saved ensemble metric rows and 13,200 ranked prediction rows were replayed after that cleanup and matched exactly. No models were retrained in this documentation pass.

**All 21 tests pass.** Raw and cleaned datasets are unchanged. Detailed experiment outputs remain available.

- [Small GNN: start here to understand the code](notebooks/simple_temporal_graph_model.ipynb)
- [Full-history GNN comparison](notebooks/temporal_graph_full_history.ipynb)
- [Improved model and controls](notebooks/improved_temporal_graph.ipynb)
- [Ensemble comparison](notebooks/temporal_model_ensembles.ipynb)
- [Eight correct pairs and case IDs](results/analysis/improved_temporal_graph/correct_predictions_2025.csv)
- [Network visual](results/analysis/network_visualization/company_network_2025.png)

To run all checks:

```sh
uv sync --extra temporal
uv run --extra temporal python -m unittest discover -s tests -v
```

Questions for the professor: Is shared-case pair prediction the intended task, and can we add verified company attributes? Company identity and event dates also need review.
