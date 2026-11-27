# Retraining on revised data and sector graph

The sector-enriched graph ties the retrained previous graph and feature-only controls: **5/100**, or **5% precision and 2.72% recall** in 2025. No added graph benefit is demonstrated.

| config             |   hits100 |   hits500 |   hits1000 |   precision_at_100_percent |   recall_at_100_percent |
|:-------------------|----------:|----------:|-----------:|---------------------------:|------------------------:|
| logistic           |         5 |         8 |         13 |                          5 |                 2.71739 |
| pair_memory        |         3 |         6 |         10 |                          3 |                 1.63043 |
| previous_graph_3yr |         5 |         9 |         14 |                          5 |                 2.71739 |
| sector_graph_3yr   |         5 |         9 |         12 |                          5 |                 2.71739 |
| pair_mlp           |         5 |        10 |         12 |                          5 |                 2.71739 |

**All top100 predictions from every model are repeats.** The enriched graph finds no first-time pair in its top100. Its five hits span five cases.

Validation-selected graph: `sector_graph_3yr` (21/300 validation hits versus 20 for the previous graph; feature-only neural21, logistic20, pair-memory22). Both fixed graph variants were evaluated in 2025.

Coverage: {'known_participants': 14137, 'eligible_positive_pairs': 184, 'eligible_first_time_pairs': 151, 'eligible_repeat_pairs': 33, 'all_observed_2025_pairs': 896, 'known_endpoint_coverage': 0.20535714285714285}

Known-endpoint coverage is 20.54% of all 896 observed pairs. The task excludes future pairs involving unseen participants.
Both graph variants and controls use the revised dataset and identical fitting examples.
The earlier 8/100 result used different identities. 3 of those eight hits involve now-excluded CVC/KKR labels; the new model recovers the other five. This is not a controlled 8-to-5 deterioration.

Raw accuracy at a 0.5 score threshold is 99.558% for the enriched graph, versus 99.999816% for predicting no links. Scores are uncalibrated; ranking precision/recall are the main measures.
History starts in 1990; development targets1991–2019; validation2020–2022; final fit through2022.
Three graph inputs for2025:2022–2024. Cumulative profiles and pair features use all prior history.
The enriched snapshot uses weighted company–sector profiles and bidirectional source-prefix hierarchy messages. Graph counts are in graph_counts.csv.
One seed, fixed settings, reused evaluation years: exploratory results. NACE revisions and historical metadata availability remain unverified.
No 2026 forecast or new paper-model training.

[Notebook](../../../notebooks/sector_temporal_retraining.ipynb) · [Correct pairs](correct_predictions_2025.csv) · [Settings and hashes](manifest.json)
