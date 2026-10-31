# SNAM: project update

Updated **31 October 2026**. This covers the local work on this project.

**Dataset revision:** the canonical dataset now uses structured company metadata first, slash-title fallback, and whole-identity CVC/KKR exclusion. The sector extension exports source-code hierarchy and historical company–sector profiles. See [the preprocessing guide](docs/PREPROCESSING_AND_GRAPH.md) for scripts, outputs and rules. All model experiments were retrained on this dataset on 30–31 October 2026. They do not use the sector-graph extension yet.

## Where we are now

**No model has beaten logistic regression, which finds 19 of 300 correct pairs across 2023–2025.** The temporal GNN with weighted cross-entropy ties it. Validation chose the feature-only neural model, but it fell to 15.3 of 300 on the test years. Weighted cross-entropy and focal loss show no reliable difference. Nearly all hits are repeated relationships; first-time pairs reach about 3 of 300.

**On repeat pairs alone, logistic regression finds 21 of 300, with 7.0% precision and 19.8% recall.** Parent grouping, a wider search, outside information and tuning did not reliably improve on it.

The code works, but prediction quality remains limited. We have not shown that graph message passing adds value over the simpler controls. No 2026 forecast list has been produced.

## What we predict

**Will two previously observed participants appear together in at least one merger case next year?** This predicts shared case participation; it does not identify an acquirer and target.

Earlier experiments also tested first-time relationships: pairs never observed together before. The latest GNN and ensemble experiments predict any occurrence, including repeats. Predicting two companies active in separate cases, or a single company's activity, was discussed but not implemented.

## Data and graph

| Period | Cleaned cases | Participant labels | Distinct pair links |
|---|---:|---:|---:|
| 1990–2025 | 9,979 | 14,640 | 22,363 |
| Including partial 2026 | 10,169 | 14,878 | 22,835 |

History starts on 4 October 1990. The export ends on 24 August 2026, so 2026 is partial. Main evaluation stops at 2025.

Through 2025, **78.0% of participants appear in only one case**. In the 2025 prediction task, there are 184 actual positive pairs among 99,920,316 candidates with two known endpoints. Future pairs involving previously unseen participants are excluded.

The company graph connects labels sharing a case. Repeated cases increase the edge weight. Multi-party cases create triangles automatically. The temporal model instead uses annual graphs with **case, company, sector and regulation nodes**. Its GRU carries company states across years. The regulation node is a proxy because the legal-basis fields are empty.

## Work completed

1. Reviewed the actual code, data and selected original papers; corrected the earlier 2014-start assumption.
2. Protected the internal slash in Danish `A/S`, preventing fake participant nodes.
3. Reviewed participant identities; the current whole-identity exclusions are listed in `config/excluded_participants.csv`.
4. Rebuilt the full-period graphs, annual summaries and feasibility reports, separating partial 2026.
5. Analyzed sparsity, data depth, known-company coverage, recent activity and shared partners.
6. Tested logistic baselines, weighting, calibration, hard negatives, paper-based methods and 1/3/5/10-year histories.
7. Built multipartite graphs, static graph embeddings, actual GCN–GRU models and full-history variants.
8. Added richer node features and pair history; tested relation-specific messages and model ensembles.
9. Compared weighted cross-entropy and focal loss on a linear model and on the GNN, then compared all model families on one schedule.
10. Analysed the typed graph and tested GNN routes through sectors and regulation.
11. Compared the proposal's classical methods, TGN and DyGFormer.
12. Tested repeat pairs on their own, with parent grouping, a 110-option search, company types, EC documents and tuning.
13. Created graph visuals and checks for time cutoffs, labels, symmetry, gradient flow and ranking.

The complete experiment history, older numbers and file references are kept in [the detailed record](docs/updates/PROJECT_UPDATE_detailed_2026-10-30.md). Earlier papers, proposal files and graph pilots remain in the workspace.

## Latest results

**[Final comparison](results/analysis/what_works/README.md), 2023–2025, 100 predictions per year, 3 seeds.** These are correct-pair counts, not overall classification accuracy.

| Model, any pair | Correct /300 | Top 500 per year | Top 1000 per year |
|---|---:|---:|---:|
| Logistic regression | **19.0** | 37.7 | 52.7 |
| Temporal GNN, weighted cross-entropy | **19.0** | 39.3 | 52.3 |
| Temporal GNN, cross-entropy | 17.7 | 38.7 | 50.7 |
| Temporal GNN, focal loss | 16.7 | 37.7 | 49.0 |
| Feature-only neural model | 15.3 | 38.3 | 48.7 |
| Historical pair memory | 15.0 | 26.0 | 37.0 |
| Trees, 25 features | 13.7 | 41.0 | 54.3 |

For first-time pairs, trees find 3.3 of 300 and logistic regression 3.0. Those small gaps are within case-level noise.

**Earlier one-year studies, 2025 only, 100 predictions.**

| Model or combination | Correct /100 |
|---|---:|
| Minimal GNN, with 1/3/5/10-year inputs | 0 |
| Improved one-year temporal GNN | **5** |
| Feature-only neural control | **5** |
| Matched logistic control | **5** |
| Historical pair memory | 3 |
| Validation-selected three-model ensemble | 3 |
| All four: reciprocal-rank fusion | 5 |
| All four: Borda rank points | 3 |
| All four: agreement voting | 3 |

The improved GNN is therefore an improvement over the minimal GNN, not a new overall best result. All three models find the same five repeat pairs: 5% precision and 2.72% recall.

We tested 33 ensemble variants; none exceeded 5/100. The selected triple found 23/300 on validation and 3/100 on 2025.

**[Loss comparison on logistic regression](results/analysis/loss_comparison/README.md), 5 seeds:** both losses find 18.6 of 300, and their top-100 lists share 98–100 pairs.

**Typed graph analysis (kept locally, not yet in this repository):** among companies active in the last 3 years, 47.7% of first-time pairs share a sector division, against 7.9% of candidates. Regulation gives a lift of exactly 1.

**[Graph routes](results/analysis/graph_routes/README.md), 3 seeds:** letting messages travel through sector or regulation nodes gives 19.0–19.3 of 300, against 19.0 for logistic regression. No version passed. This tested any-pair prediction only.

**[Classical methods from the proposal](results/analysis/proposal_classical/README.md):** Adamic-Adar 13, Resource Allocation 12, DCSBM 9, common neighbours 6, Preferential Attachment 4 and company activity 2 of 300, on any pair.

**[TGN and DyGFormer](results/analysis/proposal_temporal/README.md), compact versions, 3 seeds:** with pair features, both reach 18.7 of 300, against 19.0 for logistic regression in the same run. With the papers' inputs alone, DyGFormer reaches 6.0 and TGN 1.0. No model passed.

**Repeat pairs only, 2023–2025, 100 predictions per year.** There are 106 real pairs among 61,820 candidates. Each row below shows the option chosen on 2020–2022 validation, then scored on the test years.

| Experiment | Correct /300 | Precision | Recall | Difference from baseline (95% interval) |
|---|---:|---:|---:|---:|
| [Baseline: logistic regression](results/analysis/repeat_pairs/README.md) | **21** | 7.0% | 19.8% | |
| [Parent grouping](results/analysis/parent_groups/README.md) | 19 | 6.3% | 16.7% | −2.0 (−6.0 to +2.0) |
| [110-option search](results/analysis/repeat_search/README.md) | 19 | 6.3% | 17.9% | −2.0 (−9.0 to +5.5) |
| [Company types and EC documents](results/analysis/company_information/README.md) | 18 | 6.0% | 17.0% | −3.0 (−10.5 to +4.0) |
| [Tuning, 43 options](results/analysis/company_information/README.md#tuning) | 19 | 6.3% | 17.9% | −2.0 (−10.0 to +6.0) |

Options that validation did not choose reached up to 24 of 300, so they are not promoted. All the intervals include zero. Parent grouping changes which pairs count as real, to 114, so its difference is measured on that shared grouped target.

The baseline's accuracy is 99.41%, while predicting no link gives 99.83%, so accuracy cannot show progress. A target of 0.85 for both precision and recall would need about 30 correct from about 35 guesses a year; the baseline finds 7 per 100 guesses.

Investor labels show a real relationship: in logistic's top 1,000 lists for 2015–2025, 5.1% of pairs with two investors shared a case, against 1.2% with no investor. It did not improve the ranking beyond what history already captures. Orbis and SDC company data have not been tested.

## Graph model to continue

Keep logistic regression as the number to beat. The graph model to compare with it is **`shared_1yr`**, the validation-selected model in [the improved temporal graph notebook](notebooks/improved_temporal_graph.ipynb). The final comparison used the `shared_3yr` design, which was the earlier selection and ties logistic regression when trained with weighted cross-entropy.

- **Structure:** annual company–case–sector–regulation graphs, shared graph message transforms, a GRU, and a symmetric pair decoder with 11 historical pair features.
- **History:** starts in 1990. For the 2025 evaluation, the graph input is 2024; cumulative features use all available earlier history.
- **Saved model:** [weights](results/analysis/improved_temporal_graph/model_shared_1yr.pt), [feature scaler](results/analysis/improved_temporal_graph/scaler_2022.npz) and [experiment settings](results/analysis/improved_temporal_graph/manifest.json). The notebook defines the model and checks reloading.
- **Result:** 5/100 correct on 2025, all repeats. Keep the logistic and feature-only controls in future comparisons.

## Models to try later

These are planned paper-inspired comparisons, not additional completed experiments. Keep the same target, historical cutoffs and evaluation rules when comparing them.

| Model | Plan |
|---|---|
| Graph Convolutional Network with text features | First priority: the proposed closest fit to our case data. Use only text available before the forecast cutoff. Choose and document the exact paper implementation before training. |
| Temporal Graph Network with attention | A compact version is [done](results/analysis/proposal_temporal/README.md). Tune a fuller version or use the authors' code. |
| Dynamic Graph Transformer | A compact DyGFormer that reranks a pool is [done](results/analysis/proposal_temporal/README.md). Scoring every pair and using patching are still untested. |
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

The small GNN notebook has 185 code lines across six cells. Each experiment README holds its method, limits and result files.

**All 33 tests pass.** Raw and cleaned datasets were not changed by retraining. Detailed experiment outputs remain available.

- [Small GNN: start here to understand the code](notebooks/simple_temporal_graph_model.ipynb)
- [Full-history GNN comparison](notebooks/temporal_graph_full_history.ipynb)
- [Improved model and controls](notebooks/improved_temporal_graph.ipynb)
- [Ensemble comparison](notebooks/temporal_model_ensembles.ipynb)
- [Final comparison](results/analysis/what_works/README.md)
- [Repeat pairs](results/analysis/repeat_pairs/README.md)
- [Correct 2025 pairs and case IDs](results/analysis/improved_temporal_graph/correct_predictions_2025.csv)
- [Network visual](results/analysis/network_visualization/company_network_2025.png)

To run all checks:

```sh
uv sync --extra temporal
uv run --extra temporal python -m unittest discover -s tests -v
```

Questions for the professor: Is shared-case pair prediction the intended task, and can we add verified company attributes, and which test does a 0.85 precision and recall target apply to? Company identity and event dates also need review.
