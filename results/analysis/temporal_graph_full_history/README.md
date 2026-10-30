# Full-history temporal graph experiment

Notebook: `notebooks/temporal_graph_full_history.ipynb`.

## Executed full-history comparison, 30 October 2026

All four models used initial history from 1990, training target years 1991–2022, and the same fixed 20-epoch GCN–GRU specification. For target 1991 there are no eligible positive pairs, so that year contributes history but no positive training batch. The other 31 target years supply **2,769 positive pair-years** per window. Early windows contain only observed years since 1990.

The test remains 2025 only: 88,824,456 eligible pairs and 195 actual positives. Each model returns 100 highest-ranked pairs.

|   window |   hits_at_100 | precision_at_100   | recall_at_100   | accuracy_at_05   |
|---------:|--------------:|:-------------------|:----------------|:-----------------|
|        1 |             0 | 0.0000%            | 0.0000%         | 99.9998%         |
|        3 |             0 | 0.0000%            | 0.0000%         | 99.9998%         |
|        5 |             0 | 0.0000%            | 0.0000%         | 99.3163%         |
|       10 |             0 | 0.0000%            | 0.0000%         | 99.4939%         |

**All four models recover 0/100.** More training history did not produce useful top100 predictions in this fixed model. The one- and three-year models put even their highest score below the raw 0.5 cutoff, so their 99.9998% accuracy is entirely the no-link decision rule. Five- and ten-year models produce above-cutoff scores but none of the top100 pairs is correct. These sampled-loss scores are not calibrated probabilities.

This is the requested fast four-window comparison, not an exhaustive search. It does not establish that every temporal architecture will fail. The previous 2013–2022 run is retained; `comparison_with_short_training.csv` records both schedules. No settings were selected after seeing these test results. Partial 2026 is excluded and no 2026 forecast list was produced.


The architecture, hidden size 16, negative ratio 20, learning rate 0.01, seed 42 and 20 epochs are unchanged. Features are node type and log degree. The supplied graph uses case, company, sector and regulation nodes; the dedicated legal-basis field is empty. First-time-only mode was not run. Source data was unchanged. Checkpoints, loss traces, ordered top100 pairs, per-target training counts and an experiment manifest are saved here.
