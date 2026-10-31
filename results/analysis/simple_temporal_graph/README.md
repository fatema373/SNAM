# Simple temporal graph model

[Notebook](../../../notebooks/simple_temporal_graph_model.ipynb)

Retrained 30–31 October 2026 on the current dataset (10,169 cases, 14,878 participant labels). The data hash is in the manifest.

## Result

The GCN–GRU model runs end to end, but **neither input found a correct pair in its top 100 for 2025**. All 99,920,316 candidate pairs were scored against 184 positives.

| Graph input | Correct /100 | Accuracy at 0.5 | Predicting no links |
|---|---:|---:|---:|
| 1 year | 0 | 99.7007% | 99.9998% |
| 3 year | 0 | 99.5634% | 99.9998% |

## Method

Annual case, company, sector and regulation graph → two GCN layers → company-state GRU → symmetric pair decoder. Hidden size 16, 20 epochs, seed 42, up to 20 negatives per positive. Fit on target years 2013–2022. Node features are node type and log degree only.

## Limits

These are exploratory results: the evaluation years were used in earlier experiments, pairs from one case are dependent, and companies not seen before the forecast year cannot be scored. Scores are rankings, not calibrated probabilities.

## Files

- [Metrics](metrics.csv)
- [1-year predictions](predictions_1yr.csv)
- [3-year predictions](predictions_3yr.csv)
- [1-year loss](loss_1yr.csv)
- [3-year loss](loss_3yr.csv)
- [Settings and input hash](manifest.json)
