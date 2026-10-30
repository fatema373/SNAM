Archived on 30 October 2026 before the plain-language cleanup. Original file: `PROJECT_UPDATE.md`. Older statements describe their original experiment stages. Use the current project update for the latest status. Inline code paths refer to the original file location; clickable links were adjusted.

---

# SNAM — local project update

Updated: **30 October 2026**. This is a plain-language record of the SNAM work in this chat on this computer, including earlier experiments and the latest code cleanup.

## Current position

- The repository is available locally at `SNAM`, from `https://github.com/fatema373/SNAM`.
- We reviewed the actual code, data and selected source papers; corrected specific parsing/identity issues; rebuilt the graphs; and ran the analysis/model notebooks listed below.
- The latest model is a real **temporal graph neural model: annual multipartite graphs → two GCN layers → GRU → symmetric company-pair decoder**. A subsequent enriched, validation-selected model now recovers 8/100 pairs in 2025, matching a feature-only neural control; details are in section 12. A follow-up now trains from the first eligible target year, 1991, using initial history from 1990, and compares 1/3/5/10-year inputs.
- Its first fixed-setting run found **0 correct pairs in its top100 predictions** for both one- and three-year histories. The code runs and passes its checks; useful prediction has not been demonstrated.
- The current work remains local and uncommitted. No commit or push was performed in this work.

## 1. What we are predicting

The implemented task asks: **Will two already-known participants appear together in at least one merger case in the next calendar year?** Their earlier cases may be separate.

We tested two versions:

1. **First-time co-participation:** the pair has never shared a case in any earlier part of this dataset.
2. **Any next-year co-participation:** the pair shares a case next year, whether new or repeated.

The GCN–GRU notebook currently runs the second version; a switch supports first-time-only eligibility, but that setting has not been trained/evaluated in the completed neural runs. The separate objective of both companies being active in the same year, potentially in different cases, was discussed but was not implemented. A single-company activity model was not completed either. No 2026 forecast list was generated.

## 2. Data checked and prepared

The original input is `../case-data-M.json`; an unchanged working copy is in `data/raw/case-data-M.json`. Raw/processed data and the Python environment are Git-ignored.

- The raw export contains 10,337 records: 10,335 merger records and two other case records.
- We verified that history starts in **1990**, correcting the earlier 2014-start assumption.
- The cleaned data contains **10,169 cases and 14,072 participant labels**, including partial 2026.
- Through 2025 there are **9,979 cases and 13,833 participant labels**. The additional 190 cases are from partial 2026.
- Cleaned initiation dates run from 4 October 1990 to 24 August 2026. Calendar years through 2025 are the main evaluation period; export completeness/public availability was not independently established.
- Median cases per participant through 2025: **1**. **10,718 labels (77.5%)** occur only once. Only 690 occur in at least five cases and 233 in at least ten. Long time coverage therefore does not provide a long behavioral history for most companies.

The pipeline reads participants from case titles, normalizes names, applies existing aliases, removes ancillary `.AP` procedures and cases without initiation dates, and writes the cleaned case and participation tables. These existing rules were reviewed rather than all newly invented here.

## 3. Confirmed fixes and pipeline changes

- **Protected Danish `A/S` before splitting case titles.** Its internal slash no longer creates a fake participant such as `S`. Ordinary participant-separating slashes still work.
- **Checked CVC/KKR identities using primary sources.** These are investment-firm names, not legal suffixes. The main cleaner now keeps CVC, KKR and compound labels intact. The old token-deletion rule is retained only as a clearly labeled legacy sensitivity comparison.
- **Expanded feasibility summaries to the whole available period.** Initial history is 1990; annual prediction targets start in 1991. Complete-period totals stop at 2025; partial 2026 is shown separately. Repeat pair-years are counted separately from first-time links.
- Updated sensitivity reporting to match the new main identity policy and full-period summaries.
- Rebuilt the graphs, tables and reports using the existing full-range network builder. The builder already supported annual cumulative graphs and multi-year windows; it was not rewritten as a new graph algorithm.
- Revised the README to explain actual code choices, dates, output meanings and unresolved issues. The latest pass also corrected stale feasibility-report wording: that step counts events, while separate notebooks train models.

Main source edits are in `src/names.py`, `src/clean_data.py`, `src/feasibility.py` and `src/robustness.py`. The investment-firm evidence is in [the identity review](../reviews/cvc_kkr_entity_check.md). The earlier full code review is in `../output/reviews/SNAM_code_review_2026-10-26.md`; its historical counts may predate the fixes.

## 4. Graphs built and visualized

Two related graph forms are available:

- **Case–company graph:** cases and participants are different node types, joined by participation edges.
- **Company projection:** two labels are connected when they share a case. A pair has one undirected edge; its weight is the number of shared cases. A three-participant case creates a triangle automatically. These links do not identify acquirer/target roles.

| Cumulative period | Participant labels | Distinct links | Largest connected group |
|---|---:|---:|---:|
| 1990–2025 | 13,833 | 19,664 | 9,642 (69.7%) |
| 1990–2026, partial final year | 14,072 | 20,146 | 9,891 (70.3%) |

The complete 2025 graph has 1,534 connected groups, including 37 isolated labels. Its cumulative density is about **0.0206%**. This is density across decades, not the probability of a link next year.

We produced PNG/SVG views showing all nodes/edges, smaller disconnected groups and a close-up of KKR and its direct partners. Positions are for readability; colors are structural communities, not industries. See [the 2025 visual](../../results/analysis/network_visualization/company_network_2025.png) and [the visualization notebook](../../notebooks/network_visualization.ipynb).

Following the supplied screenshot, we also built **case–company–sector–regulation** graphs with shared identities connecting different cases, and saved typed GraphML exports. The one-year 2025 input graph has 14,086 nodes and 2,272 edges; the three-year graph has 15,007 nodes and 6,322 edges. Counts include all historically known company candidates, including those inactive within the window.

The raw legal-basis and primary/secondary-law fields are empty. Regulation is an explicit legal-basis proxy. “Section” was represented by the available economic sector codes. Recent cases share one regulation, so this node connects cases without distinguishing many potential partners.

## 5. Research and the professor's feasibility question

We checked the amount of historical data, eligible positive examples, sparsity, candidate coverage, common neighbors, connected components, recent activity and the influence of large multi-party cases.

For 2025 there are **157 eligible first-time pairs** among **88,805,677 candidates**. Including repeats gives **195 positives** among **88,824,456 candidates**. Only 195 of all 923 observed 2025 pairs involve two previously known endpoints. Predicting no links achieves about **99.9998% accuracy**, so precision, recall and average precision are more informative.

We inspected original research relevant to temporal link prediction and legal/company networks, including Dunlavy's temporal matrix methods, Zhou's local scores, Jin's legal-exposure model and temporal evaluation references. We distinguished citation prediction, merger-outcome classification, acquisition prediction and company co-participation. No verified exact match established that our task should perform well.

Downloaded PDFs, extracted text, reference notes and audit material are in `../research/` (currently 37 PDFs). A downloaded paper is not automatically a fully reviewed paper, and a paper-inspired adaptation is not an exact replication. Method-specific notebook notes record the actual implementations and their differences.

## 6. Experiments completed

All model experiments are Jupyter notebooks. Earlier experiments remain available as records of what was actually tested.

| Notebook | Work done | Main observed result |
|---|---|---|
| [Model readiness](../../notebooks/model_readiness.ipynb) | Counts, density, coverage, structural checks and professor's feasibility question | Enough history to justify experiments; strong prediction was not established |
| [Initial temporal model](../../notebooks/initial_temporal_model.ipynb) | Historical graph/activity features with regularized logistic regression and simple baselines | 2023–2025: first-time 3/300; repeat-inclusive 21/300 |
| [Temporal diagnostics](../../notebooks/temporal_model_diagnostics.ipynb) | Sampled/full evaluation, fit gaps, hard negatives, regularization and review-budget choices | Selected models: first-time 3/300; repeat-inclusive 22/300 |
| [Class imbalance](../../notebooks/class_imbalance_experiments.ipynb) | Class weights, held-out calibration and recent-activity candidate filters | Selected five-year scope: first-time 4/300; repeat-inclusive 23/300; filtering lost eligible positives |
| [Paper-based models](../../notebooks/paper_based_temporal_models.ipynb) | Nine comparators: local/spectral methods, memory, sector similarity, linear and boosted hybrids | Selected paper-suite models: first-time 3/300; repeat-inclusive 15/300; no strong improvement |
| [History windows](../../notebooks/history_window_comparison.ipynb) | Matched 1/3/5/10-year feature inputs with fixed training examples | Detailed counts below; longer inputs gave modest top100 improvements |
| [Multipartite quick test](../../notebooks/multipartite_quick_experiment.ipynb) | Typed graph incidence SVD and shared-attribute features, then logistic regression | 2025 only: first-time 0/100; repeat-inclusive 3/100 with one year and 5/100 with three |
| [Network visualization](../../notebooks/network_visualization.ipynb) | Full graphs and labeled hub neighborhoods for 2025 and partial 2026 | Visuals and graph-count checks saved |
| [Simple temporal GNN](../../notebooks/simple_temporal_graph_model.ipynb) | Jointly trained GCN + GRU + neural pair decoder | 2025 repeat-inclusive target: 0/100 for both one- and three-year input |

The 2023–2025 counts combine 100 predictions per year, totaling 300. The quick multipartite and GNN experiments use 2025 alone, totaling 100. Training schedules and features differ between experiment families; this table is a work log, not a controlled league table. All figures are conditional on known-company candidates and current labels.

### Controlled history-window comparison, 2023–2025

| Input history   |   First-time correct / 300 |   Any-occurrence correct / 300 |
|:----------------|---------------------------:|-------------------------------:|
| 1 year(s)       |                          2 |                             13 |
| 3 year(s)       |                          2 |                             18 |
| 5 year(s)       |                          5 |                             17 |
| 10 year(s)      |                          5 |                             20 |

First-time status always checks all earlier history, even when predictive features use only one or three years. Older models already used multiple years; this comparison explicitly varied the feature lookback.

Class weighting, hard negatives, probability calibration and longer input windows were tried. None supplied a substantial solution. Calibration improved the sampled probability scale but remained overconfident on later years. Successful repeat-inclusive predictions in the earlier headline comparisons were overwhelmingly or entirely repeats; they do not demonstrate first-time discovery. The same evaluation years were reused, so the results are exploratory.

## 7. The latest temporal graph model and simplification

The earlier multipartite model used a static SVD representation plus logistic regression. After the request for a temporal graph model, we implemented annual graph message passing and a GRU that processes years in order. The latest model has two shared GCN layers, a 16-dimensional GRU state and a symmetric pair-scoring neural network. It uses node type and degree features; there is no separate SVD/logistic estimator.

The fixed run trains on target years 2013–2022, uses up to 20 sampled negatives per positive, and trains for 20 epochs. It evaluates every eligible known-company pair for 2025. Checkpoints, losses, predictions and metrics are in `results/analysis/simple_temporal_graph/`.

The latest readability pass:

- renamed short hidden-state variables to `company_state` and `node_state`;
- replaced a compact training-batch comprehension with an explicit loop;
- simplified top100 selection to score sorting with alphabetical tie-breaking;
- added a short reading guide and made the implemented target explicit.

The notebook now has **185 code lines in six code cells**, down from 189. Earlier experiment notebooks were preserved. On rerunning, both top100 pair lists, their order/observed labels and all reported metrics matched the previous run exactly. Raw score values differed by at most about 0.000003 after retraining; floating-point model weights were not bit-identical. This does not change the reported results. The [verification record](../../results/analysis/simple_temporal_graph/simplification_check.json) also confirms identical graph inputs, all company states and 2,000 sampled pair scores per window when the same checkpoint is used, plus 100 tied-score comparisons of the old and simplified selectors.

## 8. Verification and local environment

- Added regression checks for title parsing, protected legal suffixes, identity preservation, full-period reporting, future-data exclusion, temporal order, symmetric pair scores, neural gradient flow, tiny-graph evaluation and alphabetical tie-breaking.
- **21 tests pass** with the optional temporal dependency installed. Without that dependency, the neural checks are skipped.
- The simplified GNN notebook was re-executed; its six code cells completed without errors. All nine earlier analysis notebooks were also checked for valid notebook structure and saved executed outputs without recorded errors; the older experiments were not all rerun during this cleanup.
- Canonical input hashes and annual candidate/positive counts are checked in the experiments. No raw or cleaned-data edits were made during the latest modeling/simplification work.
- Set up the local `.venv` with `uv`; recorded scikit-learn and optional PyTorch dependencies in `pyproject.toml` and `uv.lock`. PyTorch is 2.15.0 in the executed neural run. Temporary notebook-execution tools were used for verification.

To run the current project and full checks:

```sh
uv sync --extra temporal
uv run --extra temporal python -m unittest discover -s tests -v
```

Open the desired notebook in the project Python environment. `main.py` runs the five preparation/graph/feasibility/sensitivity stages; it does not run the model notebooks. Running it regenerates pipeline outputs.

## 9. Open issues and decisions

These comments were retained for later review; they were not silently fixed:

- confirm whether a node means a legal entity, parent group, fund or asset;
- review aliases, broad suffix stripping and ambiguous joint-company labels;
- review asset participants and retain their type flags in downstream graph tables if required;
- settle initiation versus notification date and historical public-availability rules;
- review decision chronology before using outcomes as features;
- obtain verified historical company attributes/roles if needed;
- handle unseen future companies or explicitly keep the known-company restriction;
- confirm the shared-case pair target before further modeling;
- use precision/recall and genuine chronological validation, with new data for final confirmation.

The current evidence supports further carefully scoped investigation. It does not establish a reliable first-time predictor or a reliable probability forecast. Larger graph models and additional graph edges do not guarantee better prediction.

## 10. Other local project material

The workspace also contains proposal/problem-statement Word/Markdown files and literature notes in `../output/documents/`, proposal presentations in `../output/presentations/` and `docs/`, earlier graph-pilot/sample explorers and exports in `../output/graph-pilot/` and `../output/graph-sample/`, and research/bibliography/audit material in `../research/`. These are useful context and are not all refreshed by the current pipeline or this cleanup. Their presence is not a claim that every older artifact or paper was rewritten or rechecked in this pass.

Older teaching notebooks (`data_preparation`, `cleaning_eda`, `explore`) contain embedded historical pipeline code and were not synchronized. Their outputs can differ from the current pipeline. Use the current notebooks and the per-experiment README files in `results/analysis/` for the recorded methods/results.

## 11. Full-history temporal graph follow-up

The earlier 2013–2022 training interval was a speed shortcut, not a dataset restriction. At the user's request, [the full-history notebook](../../notebooks/temporal_graph_full_history.ipynb) uses history from 1990 and targets 1991–2022. All four input windows (1/3/5/10 years) use the same model and fixed 20epochs. Early examples use available historical years only; no invented pre-1990 graphs are padded. Target 1991 has no eligible positives; the remaining 31 years supply 2,769 positive pair-years.

|   window |   hits_at_100 | precision_at_100   | recall_at_100   | accuracy_at_05   |
|---------:|--------------:|:-------------------|:----------------|:-----------------|
|        1 |             0 | 0.0000%            | 0.0000%         | 99.9998%         |
|        3 |             0 | 0.0000%            | 0.0000%         | 99.9998%         |
|        5 |             0 | 0.0000%            | 0.0000%         | 99.3163%         |
|       10 |             0 | 0.0000%            | 0.0000%         | 99.4939%         |

Evaluation is 2025 only and includes every known-company pair. All settings recover 0 correct top100 pairs. For 1/3 years, the highest scores are below 0.5 and accuracy matches the no-link baseline. The larger history did not fix this small model's prediction quality. The four-window execution took about 60 seconds after setup. No 2026 forecast was generated. The new notebook has six successfully executed code cells; all 14 project tests pass, including an early-window boundary check. Results, checkpoints, training counts and comparison with the shorter fit are in `results/analysis/temporal_graph_full_history/`.

## 12. Targeted temporal GNN improvements

Tested richer historical company features, actual sector-division indicators, an explicit pair-history decoder branch, shared versus relation-specific graph messages, one/three-year graph sequences, a no-pair-feature ablation and mixed hard negatives. Six graph configurations and one feature-only neural control were trained; logistic and historical-memory controls were evaluated too. Graph windows refer to annual snapshots; cumulative historical summaries use all earlier data.

Development fits 1991–2019; selection uses 2020–2022 full-candidate top100 hits, then top500, parameter count and shorter graph window. The selected graph model is shared_3yr. It was refitted on 1991–2022 and scored on 2025 alongside matched controls, without selecting again on 2025.

| config                     |   hits100 | precision100   | recall100   | accuracy05   |
|:---------------------------|----------:|:---------------|:------------|:-------------|
| logistic                   |         7 | 7.0000%        | 3.5897%     | 99.5119%     |
| pair_memory                |         4 | 4.0000%        | 2.0513%     | —            |
| shared_3yr                 |         8 | 8.0000%        | 4.1026%     | 99.5358%     |
| pair_mlp                   |         8 | 8.0000%        | 4.1026%     | 99.7840%     |
| earlier_validated_logistic |         8 | 8.0000%        | 4.1026%     | 99.6517%     |
| previous_minimal_gcn_gru   |         0 | 0.0000%        | 0.0000%     | —            |

All 8 successful GNN predictions are repeats across 6 actual cases, including three pairs from one case. The matched feature-only neural control also finds 8; the earlier validated logistic model also finds 8 under a different negative-sampling schedule. This improves the minimal GNN but is not a new overall best result or evidence that graph message passing adds value. No first-time-only model was trained in this experiment.

Validation showed 0/300 without explicit pair features versus 21/300 for the corresponding relational model with pair features; relation-specific weights and mixed negatives were not selected. The mixed-negative variant recovered 7/300, versus 21/300 for its uniform counterpart. All 18 project tests pass, and an independent read-only review found no critical/important issues. The review did not rerun full scoring. Data hashes and all test labels were independently checked against case records; saved checkpoints/preprocessing reproduce scores.

[Notebook](../../notebooks/improved_temporal_graph.ipynb) · [Results and full validation table](../../results/analysis/improved_temporal_graph/README.md) · [Eight correct pairs and case IDs](../../results/analysis/improved_temporal_graph/correct_predictions_2025.csv). The comparison took about 168 seconds after setup. Outcomes remain reused and exploratory; no 2026 predictions were generated.

## 13. Combining the models

Tested all 11 pairs/triples/four-model subsets of the selected temporal GNN, feature-only neural model, logistic regression and historical pair memory, using reciprocal-rank fusion, Borda and agreement voting (33 variants). Each component contributed its top1000 after full-candidate scoring. The saved final models were loaded unchanged; their validation weights were regenerated with the original fitting settings.

| combination                     | method                  |   correct100 | precision100   | recall100   |
|:--------------------------------|:------------------------|-------------:|:---------------|:------------|
| logistic                        | individual              |            7 | 7.00%          | 3.59%       |
| pair_memory                     | individual              |            4 | 4.00%          | 2.05%       |
| shared_3yr                      | individual              |            8 | 8.00%          | 4.10%       |
| pair_mlp                        | individual              |            8 | 8.00%          | 4.10%       |
| pair_memory+pair_mlp+shared_3yr | validation-selected rrf |            6 | 6.00%          | 3.08%       |
| all four                        | rrf                     |            7 | 7.00%          | 3.59%       |
| all four                        | borda                   |            6 | 6.00%          | 3.08%       |
| all four                        | vote                    |            4 | 4.00%          | 2.05%       |

Validation selected the memory+MLP+GNN triple with RRF (25/300 validation hits), but it recovered 6/100 in 2025. All four together gave 7/100 with RRF, 6 with Borda and 4 with voting. No tested combination beat 8/100; all ensemble top100 successes were repeats. The two neural models share 92/100 predictions and all 8 correct pairs. Their errors overlap, limiting useful diversity.

The expanded all-four candidate pool has 1,913 pairs with 23 actual positives, including 3 first-observed pairs; none of those first-observed pairs reached a tested ensemble's top100. Broad recall counts positives outside the pool as missed. Validation was reused for both model-family and ensemble selection, so results are exploratory. All 21 tests pass; an independent read-only review found no critical/important issues and did not rerun large scoring. Case labels, full-task denominators and input hashes were independently checked.

[Ensemble notebook](../../notebooks/temporal_model_ensembles.ipynb) · [Full comparison](../../results/analysis/temporal_model_ensembles/README.md). No dataset edits or 2026 forecasts were made.
