# Model ensembles: results

[Notebook](../../../notebooks/temporal_model_ensembles.ipynb) · [Full earlier report](../../../docs/updates/ENSEMBLE_RESULTS_detailed_2026-10-30.md)

## Result

**None of the 33 tested combinations beat 8 correct pairs in the top 100 for 2025.**

| Approach | Correct /100 |
|---|---:|
| Strongest individual models | 8 |
| Validation-selected triple | 6 |
| All four: reciprocal-rank fusion | 7 |
| All four: Borda rank points | 6 |
| All four: agreement voting | 4 |

All successful top 100 predictions were repeats. The models share many choices: the two neural models overlap on 92/100 pairs and the same eight correct pairs. Combining their outputs added little new evidence.

## What we combined

The temporal GNN, feature-only neural model, logistic regression and historical pair memory. All 11 two-/three-/four-model subsets were tested with three fusion rules, giving 33 variants. They combine ranks, rather than incompatible raw probability scores.

Each model first scores all eligible pairs. Fusion uses each model's top 1,000. Their combined pool contains 1,913 pairs and 23 of the 195 actual positives; positives outside it count as misses. This pool limit is reported rather than hidden.

## How selection worked

Development fits 1991–2019. The 2020–2022 validation years choose the combination using top 100 hits, then top 500 hits, fewer components and a fixed method order. The chosen triple was **memory + feature-only neural model + temporal GNN**, using reciprocal ranks.

It found 25/300 on validation but 6/100 in 2025. The final 2022 model weights were loaded unchanged. Every predeclared test combination is shown, but no test-favorable alternative was promoted afterward.

Validation also informed the earlier graph-model choice, and 2025 has been reused. These results are exploratory. This experiment did not test learned stacking or calibrated probability averaging.

## Files and checks

- [Selected triple and all-four results](selected_and_all_four.csv)
- [All 33 test combinations](test_combinations.csv)
- [Validation selection](validation_selection.csv)
- [Component overlap](component_overlap.csv)
- [Ensemble top 100 lists](ensemble_top100.csv)
- [Settings and input hashes](manifest.json)

All 21 project tests pass. Outcomes do not enter fusion scores. Labels were checked against case records; recall includes omitted positives. The code-readability cleanup replayed 132 metric rows and 13,200 ranked rows exactly, without retraining models. Data was unchanged. [Cleanup check](documentation_cleanup_check.json).
