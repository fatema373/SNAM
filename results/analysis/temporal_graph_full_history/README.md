# Full-history temporal graph

[Notebook](../../../notebooks/temporal_graph_full_history.ipynb)

Retrained 30–31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

**All four inputs found 0/100 correct pairs for 2025.** More training years and more graph history did not help this fixed model. A working GNN is not automatically a predictive one.

| Graph input | Correct /100 | Accuracy at 0.5 |
|---|---:|---:|
| 1 year | 0 | 99.9998% |
| 3 years | 0 | 99.9998% |
| 5 years | 0 | 99.9998% |
| 10 years | 0 | 99.5189% |

Predicting no links gives 99.9998%, so these accuracy values say nothing about usefulness.

## Method

History from 1990, targets 1991–2022, test 2025. Same GCN–GRU as the simple model: hidden size 16, 20 epochs, seed 42. Node features are node type and log degree. `comparison_with_short_training.csv` records the 2013–2022 schedule too.

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, pairs from one case are dependent, and companies not seen before the forecast year cannot be scored. Scores are rankings, not calibrated probabilities. This is one fixed design, not proof that every temporal model will fail.

## Files

- [Metrics](metrics.csv)
- [Comparison with short training](comparison_with_short_training.csv)
- [Training targets](training_targets.csv)
- [Settings and input hash](manifest.json)
