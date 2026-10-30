Archived on 30 October 2026 before the plain-language cleanup. Original file: `results/analysis/temporal_model_ensembles/README.md`. Older statements describe their original experiment stages. Use the current project update for the latest status. Inline code paths refer to the original file location; clickable links were adjusted.

---

# Temporal model ensembles

Notebook: `notebooks/temporal_model_ensembles.ipynb`.

## Observed results, 30 October 2026

**Combining the models did not beat the best individual model's 8/100 for 2025.** We tested every pair/triple/all-four subset of logistic regression, pair memory, the feature-only MLP and the selected temporal GNN: 11 subsets × 3 fusion rules = 33 combinations.

Each component scores all 88,824,456 eligible known-company pairs. Fusion uses each component's top1,000 ranks, rather than only top 100. The union of all four pools contains 1,913 pairs with 23 actual positives (including 3 first-observed relationships). Positives outside that union are still counted as misses in broad recall; maximum attainable recall from this pool is 23/195=11.79%.

### Full-task 2025 comparison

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

Validation selected **pair memory + feature-only MLP + temporal GNN, with reciprocal-rank fusion**. It found 25/300 in 2020–2022, versus 23/300 for either neural component, but only 6/100 in 2025. Adding all four with RRF gave 7/100; Borda gave 6 and voting 4. Several two-model combinations matched 8, but none of the 33 test combinations exceeded 8. The primary choice remains the validation-selected triple; a test-favorable alternative is not promoted after seeing outcomes.

All successful ensemble top100 predictions were recurring pairs. None of the tested combinations recovered a first-observed relationship in its top100. This is an outcome of these truncated-rank fusion rules, not a proof that no other ensemble could improve prediction.

### Why more models did not automatically help

The feature-only neural model and temporal GNN share 92 of their top100 pairs (Jaccard 85.2%) and the same 8 correct pairs. Their errors are highly overlapping. Adding pair memory supplied votes for other historical relationships and changed the order; the selected triple lost two hits relative to either neural model alone. The validation improvement did not carry to the reused2025 cohort.

The top100-only union initially contained only 8 unique correct pairs, so we expanded to top1,000 before testing fusion. The larger pool exposed more actual positives, but these fusion rules did not rank enough of them above the false predictions. No raw logits were averaged, no calibrated probabilities are claimed, and an overall accuracy threshold is not defined for these fusion scores.

### Validation selection table

| models                                   |   components | method   |   hits100 |   hits500 |   positives |   method_order |
|:-----------------------------------------|-------------:|:---------|----------:|----------:|------------:|---------------:|
| pair_memory+pair_mlp+shared_3yr          |            3 | rrf      |        25 |        71 |         616 |              0 |
| logistic+pair_memory+pair_mlp+shared_3yr |            4 | borda    |        25 |        66 |         616 |              1 |
| logistic+pair_memory+shared_3yr          |            3 | rrf      |        25 |        52 |         616 |              0 |
| pair_memory+pair_mlp                     |            2 | rrf      |        24 |        68 |         616 |              0 |
| pair_memory+shared_3yr                   |            2 | rrf      |        24 |        64 |         616 |              0 |
| logistic+pair_memory+pair_mlp            |            3 | rrf      |        24 |        62 |         616 |              0 |
| logistic+pair_memory+shared_3yr          |            3 | borda    |        24 |        57 |         616 |              1 |
| logistic+pair_memory                     |            2 | rrf      |        24 |        49 |         616 |              0 |
| pair_memory+pair_mlp+shared_3yr          |            3 | vote     |        23 |        74 |         616 |              2 |
| pair_mlp+shared_3yr                      |            2 | rrf      |        23 |        72 |         616 |              0 |
| pair_mlp+shared_3yr                      |            2 | vote     |        23 |        72 |         616 |              2 |
| pair_mlp+shared_3yr                      |            2 | borda    |        23 |        70 |         616 |              1 |
| logistic+pair_memory+pair_mlp            |            3 | borda    |        23 |        68 |         616 |              1 |
| logistic+pair_memory+pair_mlp+shared_3yr |            4 | rrf      |        23 |        65 |         616 |              0 |
| logistic+pair_memory+pair_mlp            |            3 | vote     |        22 |        68 |         616 |              2 |
| pair_memory+pair_mlp                     |            2 | vote     |        22 |        67 |         616 |              2 |
| pair_memory+shared_3yr                   |            2 | vote     |        22 |        67 |         616 |              2 |
| logistic+pair_memory+pair_mlp+shared_3yr |            4 | vote     |        22 |        66 |         616 |              2 |
| pair_memory+shared_3yr                   |            2 | borda    |        22 |        64 |         616 |              1 |
| logistic+pair_memory+shared_3yr          |            3 | vote     |        22 |        57 |         616 |              2 |
| logistic+pair_memory                     |            2 | borda    |        22 |        49 |         616 |              1 |
| pair_memory+pair_mlp+shared_3yr          |            3 | borda    |        21 |        75 |         616 |              1 |
| logistic+pair_mlp                        |            2 | borda    |        21 |        62 |         616 |              1 |
| pair_memory+pair_mlp                     |            2 | borda    |        21 |        62 |         616 |              1 |
| logistic+pair_mlp+shared_3yr             |            3 | borda    |        21 |        59 |         616 |              1 |
| logistic+pair_memory                     |            2 | vote     |        21 |        51 |         616 |              2 |
| logistic+pair_mlp                        |            2 | rrf      |        20 |        62 |         616 |              0 |
| logistic+pair_mlp+shared_3yr             |            3 | rrf      |        20 |        61 |         616 |              0 |
| logistic+pair_mlp                        |            2 | vote     |        20 |        51 |         616 |              2 |
| logistic+shared_3yr                      |            2 | rrf      |        20 |        50 |         616 |              0 |
| logistic+shared_3yr                      |            2 | vote     |        20 |        50 |         616 |              2 |
| logistic+pair_mlp+shared_3yr             |            3 | vote     |        20 |        50 |         616 |              2 |
| logistic+shared_3yr                      |            2 | borda    |        20 |        49 |         616 |              1 |

Selection was frozen before generating 2025 ranks. The same validation years had already informed graph architecture selection, so ensemble selection adds another layer of adaptation to that cohort. These are reused exploratory comparisons, not an independent confirmation or a statistical-significance claim. The 33 test rows are diagnostics, not a fresh selection exercise. All combinations use equal contributions under their specified rank rule; learned stacking/calibrated probability averaging was not tested.

### Checks and files

All 132 ensemble/year rows, 16 component/year rankings, 16,000 component pairs and 13,200 ensemble top100 records were checked. Observed/repeated flags were independently compared to actual case-participant records. Component top100 hit counts reproduce the previous experiment. Input hashes are unchanged. Twenty-one project tests pass, including outcome-independence, alphabetical ties and recall that counts omitted positives. An independent read-only review found no critical/important bugs; it did not repeat large scoring.

The saved final neural/scaler/linear checkpoints are reused unchanged; development weights are refitted with the same original settings solely to regenerate validation rankings. No data cleaning changes, model hyperparameter changes or 2026 forecasts are made. The notebook depends on the verified definitions in `improved_temporal_graph.ipynb`.
