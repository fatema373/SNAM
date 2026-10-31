# Model ensembles

[Notebook](../../../notebooks/temporal_model_ensembles.ipynb)

Retrained 30–31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

**None of the 33 tested combinations beat 5 correct pairs in the top 100 for 2025.** The selected triple found 23/300 on validation but 3/100 on 2025. The GNN and feature-only model share 84 of their top 100 pairs and the same five hits, so combining them adds little new evidence.

| Approach | Correct /100 |
|---|---:|
| Strongest individual models | 5 |
| Validation-selected triple, Borda rank points | 3 |
| All four, reciprocal-rank fusion | 5 |
| All four, Borda rank points | 3 |
| All four, agreement voting | 3 |

## Method

Combines the temporal GNN, feature-only neural model, logistic regression and pair memory: 11 subsets × 3 fusion rules. Each model contributes its top 1,000. The all-four pool holds 1,945 pairs and 19 of 184 positives; positives outside it count as misses. Selection uses 2020–2022 only.

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, pairs from one case are dependent, and companies not seen before the forecast year cannot be scored. Scores are rankings, not calibrated probabilities. Learned stacking and calibrated averaging were not tested.

## Files

- [Comparison](comparison.csv)
- [Selected and all-four results](selected_and_all_four.csv)
- [All test combinations](test_combinations.csv)
- [Validation selection](validation_selection.csv)
- [Component overlap](component_overlap.csv)
- [Correct pairs of the selected triple](selected_correct_predictions.csv)
- [Settings and input hashes](manifest.json)
