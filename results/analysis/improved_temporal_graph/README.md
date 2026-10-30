# Improved temporal graph model: results

[Notebook](../../../notebooks/improved_temporal_graph.ipynb) · [Full earlier report](../../../docs/updates/IMPROVED_MODEL_RESULTS_detailed_2026-10-30.md)

## Result

The selected temporal GNN recovered **8 correct pairs in its top 100 for 2025**. Precision was 8%; recall was4.10% of 195 eligible positive pairs. All eight were repeat relationships, across six cases.

| Method | Correct /100 |
|---|---:|
| Improved temporal GNN | 8 |
| Feature-only neural model | 8 |
| Matched logistic control | 7 |
| Historical pair memory | 4 |

An earlier validated logistic model also found 8 under a different sampling schedule. The GNN improves on the minimal model's 0/100, but its graph layers have not shown added predictive value over the simpler controls.

## What changed

Added historical company activity, sector identities and an explicit pair-history input. Compared shared and relation-specific messages, one/three-year graph sequences, a version without pair features and mixed hard negatives.

The selected model uses shared messages and three annual graphs. Its GRU remains trained jointly with the graph encoder and pair decoder. It is a temporal GNN; it is not the earlier static SVD model.

## How it was tested

- Initial history: 1990.
- Fit targets: 1991–2019; choose settings using 2020–2022.
- Refit through 2022; evaluate 2025.
- Fixed neural settings: 16 hidden units, 25 epochs, learning rate 0.001.
- Score all 88,824,456 known-company candidate pairs, containing 195 positives.
- Three graph inputs cover 2022–2024. Cumulative summary features use all prior history.

The corresponding relational model recovered 0/300 validation hits without pair-history features and 21/300 with them. Relation-specific weights and mixed hard negatives were not selected. The feature-only model matched the selected GNN, so the experiment does not establish that message passing improves prediction.

## Limits and files

The evaluation year has been reused. Names, initiation dates and current-export metadata retain their documented limitations. Unknown future companies are excluded. Raw scores are not calibrated probabilities, and no 2026 forecast was produced.

- [Correct pairs and source case IDs](correct_predictions_2025.csv)
- [Test metrics](test_metrics.csv)
- [Validation comparisons](validation_selection.csv)
- [New/repeat breakdown](new_repeat_breakdown.csv)
- [Input hashes and settings](manifest.json)

Saved checkpoints, the scaler and linear coefficients reproduce the recorded scores. The model implementation, labels and time cutoffs were checked; the independent review did not repeat full scoring. [Current project checks and status](../../../PROJECT_UPDATE.md).
