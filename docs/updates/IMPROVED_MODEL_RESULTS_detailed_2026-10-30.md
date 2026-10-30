Archived on 30 October 2026 before the plain-language cleanup. Original file: `results/analysis/improved_temporal_graph/README.md`. Older statements describe their original experiment stages. Use the current project update for the latest status. Inline code paths refer to the original file location; clickable links were adjusted.

---

# Improved temporal graph experiment

Notebook: `notebooks/improved_temporal_graph.ipynb`.

## Observed results, 30 October 2026

**The enriched temporal GNN recovered 8/100 correct pairs in 2025, versus 0/100 for the minimal GNN.** Its precision@100 is 8%, and recall is 8/195=4.10% among eligible known-company positives. All 8 successful predictions are repeat relationships, spanning 6 cases; three hits come from the same multi-party case. The repeat-inclusive model found no first-observed relationship in its top100. A separate first-time-only model was not trained here.

### Selected model and controls: full-candidate 2025 evaluation

| config                     |   hits100 | precision100   | recall100   | accuracy05   |
|:---------------------------|----------:|:---------------|:------------|:-------------|
| logistic                   |         7 | 7.0000%        | 3.5897%     | 99.5119%     |
| pair_memory                |         4 | 4.0000%        | 2.0513%     | —            |
| shared_3yr                 |         8 | 8.0000%        | 4.1026%     | 99.5358%     |
| pair_mlp                   |         8 | 8.0000%        | 4.1026%     | 99.7840%     |
| earlier_validated_logistic |         8 | 8.0000%        | 4.1026%     | 99.6517%     |
| previous_minimal_gcn_gru   |         0 | 0.0000%        | 0.0000%     | —            |

The selected model is **shared_3yr**: typed node inputs, shared relation-message weights, a three-graph GRU and the explicit pair-history branch. Its graph inputs are 2022–2024; cumulative node/pair features use all prior history. Fitting targets start in 1991 with initial history from 1990.

The matched logistic control uses the same target years, uniform 20-negative-per-positive training samples and pair-feature scaler; it recovers 7/100. The feature-only neural control recovers 8/100, matching the temporal GNN. It also has more top500 hits (15 versus 14). The earlier validated logistic experiment also recovered 8/100 under its different 30-negative sampling schedule. Therefore this improves the previously weak GNN but **does not establish a new overall best method or a predictive benefit from graph message passing**.

Raw accuracy remains dominated by negatives. The selected graph's raw 0.5-cutoff accuracy is 99.5358%, whereas predicting no links gives 99.9998%. These logits are not calibrated event probabilities.

### What validation showed

Selection used 2020–2022 only, before refitting and scoring 2025. The feature-only MLP and selected graph each recovered 23/300. Shared 3-year input won the graph tie on top500 hits. Relation-specific weights were not preferred; the mixed-hard-negative variant performed worse. Removing the pair-history branch produced 0/300 for the otherwise enriched relational 3-year model, compared with 21/300 when the branch was present.

| config             |   hits100 |   hits500 |   positives |   parameters |   window |
|:-------------------|----------:|----------:|------------:|-------------:|---------:|
| pair_mlp           |        23 |        73 |         616 |          209 |        0 |
| shared_3yr         |        23 |        63 |         616 |         4465 |        3 |
| relational_1yr     |        23 |        53 |         616 |         5233 |        1 |
| shared_1yr         |        22 |        65 |         616 |         4465 |        1 |
| pair_memory        |        22 |        43 |         616 |            0 |        0 |
| relational_3yr     |        21 |        47 |         616 |         5233 |        3 |
| logistic           |        19 |        47 |         616 |            0 |        0 |
| relational_mixed   |         7 |        15 |         616 |         5233 |        3 |
| relational_no_pair |         0 |         0 |         616 |         5057 |        3 |

These ablations support the value of explicit historical pair information in this experiment. Graph models additionally receive annual company activity and sector-code inputs, so this is not a completely feature-identical experiment isolating message passing from every extra attribute. One-year/three-year settings refer to graph sequences; cumulative summary features deliberately use more history.

### Correct predicted pairs, with their actual 2025 cases

|   rank | company_a   | company_b   | case_ids   | repeated   |
|-------:|:------------|:------------|:-----------|:-----------|
|      1 | PSPIB       | SEGRO       | M.11917    | True       |
|      2 | CINVEN      | CVC         | M.12191    | True       |
|     24 | CVC         | KKR         | M.12191    | True       |
|     26 | NBIM        | PLD         | M.12084    | True       |
|     39 | HPS         | MDP         | M.11869    | True       |
|     56 | CINVEN      | KKR         | M.12191    | True       |
|     82 | BLACKSTONE  | TPG         | M.12249    | True       |
|     93 | BCI         | OTPP        | M.11994    | True       |

The underlying company labels and case-year assignment follow current preprocessing and initiation dates. They are not independently verified legal-entity identities or a reconstruction of when information was publicly available. Pair outcomes within a multi-party case are dependent. Only one reused test year is evaluated; a one-hit difference from a matched baseline is not a significance claim.

### Reproducibility and checks

The notebook has nine executed code cells. Eighteen project tests pass, including future-attribute exclusion, shared sector identity, pair-memory correctness, symmetric scores and neural gradient flow. An independent read-only review found no critical or important code issues; it did not reproduce full scoring. Candidate/positive counts, all top100 hits, source hashes, and test labels were checked. Saved preprocessing plus neural checkpoints reproduce recorded top100 scores within floating-point tolerance.

No raw or cleaned data was edited. Checkpoints, scaler/linear coefficients, per-year validation metrics, frozen selection, prediction lists and an input-hash manifest are saved in this directory. Partial 2026 is excluded. These results are exploratory because the test outcomes have been reused.


Method background: relation-specific message transforms are inspired by [R-GCN](https://arxiv.org/abs/1703.06103); recurrence/negative-sampling controls follow questions raised by [dynamic link evaluation](https://arxiv.org/abs/2207.10128). These references do not establish performance on this dataset, and the code is not an exact replication.
