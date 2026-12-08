# Our model on the papers' datasets, and the papers' models on ours (draft, 28 November 2026)

**Status (28 November, 11:30):** everything is finished except DyGFormer on LastFM (running) and the full-size
DyGFormer on the merger data (starts when the GPU is free). The protocol was written before any result:
[PROTOCOL.md](PROTOCOL.md).

## The two questions

1. **Our model on their data:** does the Partner-Choice Temporal Graph Neural Network still win on the datasets and
   rules the paper methods were published with?
2. **Their models on our data, at their own size:** was the merger result caused by shrunken baselines?

Before either, we checked that our re-implementations of the paper methods reproduce the published scores.

## Answers so far

- **Reproduction:** EdgeBank reproduces DyGLib to within 0.3 points on all 15 cells. The Temporal Graph Network
  reproduces on Wikipedia, Reddit and UN Trade (within 1.6 points), but is 4.2 points low on LastFM and 7.8 points
  low on UN Vote random negatives (10-epoch cap). DyGFormer reproduces on Reddit (within 2.1 points) and UN Vote (within 5.4), and on random negatives on Wikipedia, but
  is 4–13 points low on Wikipedia's
  historical and inductive negatives and 8–10 points low on UN Trade random and historical negatives. Comparisons below therefore use
  the **published** scores, which are the stronger of the two.
- **On their streaming datasets, our model wins with historical negatives on all five datasets, wins with inductive
  negatives on four of five, and loses or ties with random negatives on all five:**

  | Dataset | Random: ours vs best published | Historical: ours vs best published | Inductive: ours vs best published |
  |---|---|---|---|
  | Wikipedia | **96.7** vs 99.0 (DyGFormer): **−2.3** | **92.1** vs 86.9 (Temporal Graph Network): **+5.2** | **88.7** vs 85.6 (Temporal Graph Network): **+3.1** |
  | UN Trade | **63.4** vs 66.5 (DyGFormer): **−3.1** | **93.7** vs 81.3 (EdgeBank): **+12.3** | **89.4** vs 73.0 (EdgeBank): **+16.4** |
  | UN Vote | **59.9** vs 65.7 (Temporal Graph Network): **−5.9** | **94.3** vs 84.9 (EdgeBank): **+9.4** | **80.2** vs 67.6 (Temporal Graph Network): **+12.6** |
  | Reddit | **99.1** vs 99.2 (DyGFormer): **−0.1** | **86.3** vs 81.6 (DyGFormer): **+4.7** | **92.6** vs 91.1 (DyGFormer): **+1.5** |
  | LastFM | **88.2** vs 93.0 (DyGFormer): **−4.8** | **90.8** vs 81.6 (DyGFormer): **+9.2** | **73.8** vs 75.5 (EdgeBank): **−1.7** |

  Random negatives mostly test whether a model knows which nodes are active; historical and inductive negatives test
  whether it knows *which pair* will interact again, which is what the partner-choice design targets.
- **The graph encoder's contribution is not shown on these datasets either.** The feature-only control is within
  1.7 points of the graph model on Wikipedia, Reddit and UN Vote; on LastFM the graph model is better on historical
  negatives (90.8 vs 87.0) and worse on random negatives (88.2 vs 90.7); on UN Trade the graph model is better on historical negatives
  (93.7 vs 89.3) and worse on random negatives (63.4 vs 68.2). This matches the merger finding.
- **German legal citations (OLD201k):** the validation-selected version of our model reaches macro average precision
  86.6 (ROC-AUC 86.7) against 88.1 (85.9) for the published best, Heterogeneous Graph Enrichment: lower on average
  precision, higher on ROC-AUC, and without the decision texts the published models use. Our feature-only control
  reaches 88.0 (87.1), a tie on average precision. An untrained popularity count reaches 83.8, above four of the six
  published models.
- **Merger data, full-size Temporal Graph Network (9 of 9 runs):** full-population average precision 0.0005, against
  0.0007 for the smaller version used before and 0.0098 for the selected proposed model. The merger result is not
  caused by a shrunken Temporal Graph Network.

## 1. Reproduction check (average precision ×100, DyGLib transductive protocol)

Our re-implementation, mean ± standard deviation over seeds 0–2 (published value in brackets).

| Dataset | Model | Random | Historical | Inductive |
|---|---|---:|---:|---:|
| Wikipedia | EdgeBank | 90.37 (90.37) | 73.09 (73.35) | 80.65 (80.63) |
| Wikipedia | Temporal Graph Network | 98.22 ± 0.08 (98.45) | 87.55 ± 0.61 (86.86) | 86.29 ± 1.29 (85.62) |
| Wikipedia | DyGFormer | 99.23 ± 0.03 (99.03) | 78.20 ± 4.44 (82.23) | 64.95 ± 8.26 (78.29) |
| Reddit | EdgeBank | 94.86 (94.86) | 73.66 (73.59) | 85.57 (85.48) |
| Reddit | Temporal Graph Network | 98.48 ± 0.05 (98.63) | 79.74 ± 0.36 (81.22) | 87.24 ± 0.25 (88.10) |
| Reddit | DyGFormer | 99.25 ± 0.01 (99.22) | 79.50 ± 1.24 (81.57) | 91.46 ± 0.55 (91.11) |
| LastFM | EdgeBank | 79.29 (79.29) | 73.21 (73.03) | 75.47 (75.49) |
| LastFM | Temporal Graph Network | 72.86 ± 2.16 (77.07) | 77.16 ± 4.55 (76.87) | 68.84 ± 4.65 (65.95) |
| LastFM | DyGFormer | running | running | running |
| UN Trade | EdgeBank | 60.41 (60.41) | 81.08 (81.32) | 73.00 (72.97) |
| UN Trade | Temporal Graph Network | 63.46 ± 0.65 (65.03) | 57.08 ± 2.29 (58.44) | 59.51 ± 2.76 (61.04) |
| UN Trade | DyGFormer | 58.30 ± 1.12 (66.46) | 54.70 ± 3.54 (64.41) | 58.20 ± 4.86 (55.79) |
| UN Vote | EdgeBank | 58.49 (58.49) | 84.76 (84.89) | 66.31 (66.30) |
| UN Vote | Temporal Graph Network | 57.96 ± 1.57 (65.72) | 60.16 ± 5.52 (69.37) | 58.25 ± 3.85 (67.63) |
| UN Vote | DyGFormer | 53.83 ± 1.71 (55.55) | 55.43 ± 0.12 (60.84) | 51.01 ± 1.81 (51.91) |

EdgeBank has no training, so its match confirms the split, the three negative samplers and the metric. Likely causes
of the remaining gaps: at most 20 (Wikipedia, UN Trade) or 10 epochs instead of DyGLib's 100 (the Temporal Graph
Network's Wikipedia runs were still improving at the cap); and for DyGFormer on UN Trade, raw trade
values up to 5×10⁷ enter a linear layer, which needs many small Adam steps to tame. DyGLib's own standard deviations
on Wikipedia DyGFormer historical and inductive are ±2.5 and ±5.4.

## 2. Our model on the streaming datasets (average precision ×100)

Event-stream version of the Partner-Choice Temporal Graph Neural Network (see PROTOCOL.md); historical-negative
weight chosen per dataset on validation only; mean ± standard deviation over seeds 0–2. Published scores of the three
paper methods in the right-hand columns.

| Dataset | Negatives | Ours | Control (no graph encoder) | Temporal Graph Network (published) | DyGFormer (published) | EdgeBank (published) |
|---|---|---:|---:|---:|---:|---:|
| Wikipedia | random | 96.72 ± 0.35 | 97.18 ± 0.07 | 98.45 | **99.03** | 90.37 |
| Wikipedia | historical | **92.08 ± 0.86** | 90.45 ± 0.30 | 86.86 | 82.23 | 73.35 |
| Wikipedia | inductive | **88.74 ± 1.07** | 87.70 ± 0.72 | 85.62 | 78.29 | 80.63 |
| UN Trade | random | 63.37 ± 0.59 | **68.23 ± 0.15** | 65.03 | 66.46 | 60.41 |
| UN Trade | historical | **93.66 ± 0.29** | 89.26 ± 0.39 | 58.44 | 64.41 | 81.32 |
| UN Trade | inductive | **89.35 ± 0.13** | 89.08 ± 0.04 | 61.04 | 55.79 | 72.97 |
| UN Vote | random | 59.86 ± 0.07 | 59.87 ± 0.13 | **65.72** | 55.55 | 58.49 |
| UN Vote | historical | 94.32 ± 0.71 | **94.45 ± 0.48** | 69.37 | 60.84 | 84.89 |
| UN Vote | inductive | 80.21 ± 0.45 | **80.56 ± 0.11** | 67.63 | 51.91 | 66.30 |
| Reddit | random | 99.14 ± 0.08 | 99.03 ± 0.05 | 98.63 | **99.22** | 94.86 |
| Reddit | historical | **86.26 ± 0.19** | 85.72 ± 0.53 | 81.22 | 81.57 | 73.59 |
| Reddit | inductive | **92.62 ± 0.38** | 92.57 ± 0.23 | 88.10 | 91.11 | 85.48 |
| LastFM | random | 88.20 ± 0.11 | 90.72 ± 0.69 | 77.07 | **93.00** | 79.29 |
| LastFM | historical | **90.79 ± 0.18** | 87.04 ± 2.91 | 76.87 | 81.57 | 73.03 |
| LastFM | inductive | 73.79 ± 0.91 | 74.61 ± 2.20 | 65.95 | 73.97 | **75.49** |

DyGLib also reports other methods (JODIE, DyRep, TGAT, CAWN, TCL, GraphMixer); we compare only with the three we
re-implemented, so "best published" above means best of these three, not the state of the art.

## 3. German legal citations: OLD201k, Wendlinger et al. 2025 protocol

Neo4j dump loaded and exported with exactly the published counts. Four date cut-offs × five draws × three seeds = 60
evaluations per model; published models: 4 × 5 = 20. Macro = mean over Case→Case and Case→Law.

| Model | Macro AP | Macro ROC-AUC | Case→Case AP | Case→Law AP |
|---|---:|---:|---:|---:|
| **Validation-selected setting of our model (protocol headline)** | **86.6** | **86.7** | 76.5 | 96.7 |
| Our model, graph version (weight chosen on validation) | 85.2 | 85.5 | 74.2 | 96.2 |
| Our model without the temporal graph encoder (control) | 88.0 | 87.1 | 78.3 | 97.7 |
| Visible popularity, untrained (preferential attachment) | 83.8 | 84.2 | 70.2 | 97.5 |
| Heterogeneous Graph Enrichment (published) | 88.1 | 85.9 | 78.2 | 98.0 |
| Relational Graph Convolutional Network (published) | 85.9 | 82.8 | n/a | n/a |
| Variational Graph Autoencoder (published) | 82.9 | 82.7 | n/a | n/a |
| Graph Convolutional Network (published) | 80.4 | 81.7 | n/a | n/a |
| Graph Attention Network (published) | 79.6 | 81.2 | n/a | n/a |
| Text-only SGD (published) | 72.1 | 72.6 | n/a | n/a |

Macro AP by cut-off (share of cases in the training graph):

| Model | 20% | 40% | 60% | 80% |
|---|---:|---:|---:|---:|
| Validation-selected | 76.2 | 88.7 | 89.7 | 91.9 |
| Graph version | 76.2 | 85.9 | 88.4 | 90.3 |
| Control | 81.8 | 88.7 | 89.7 | 91.9 |
| Visible popularity | 81.5 | 82.6 | 84.7 | 86.6 |

- **Why the graph version fails at the 20% cut-off.** Its temporal encoder sees yearly citation histories of the ten
  years before the cut-off. At 20% the cut-off is 2006, but test cases run to 2020 and many cite cases from after
  2006, which look "never recently cited". The pseudo-validation inside the training graph spans only 2004–2006, so it
  cannot see this, and it picks the graph version (94.7 validation, 76 test). This was the design fixed before any
  result; it is reported as is, not tuned after the fact.
- Seed spread of macro AP: control 86.5–88.9, graph version 84.9–85.4.
- **Differences from the published setting:** the published models use German text embeddings of the full decisions;
  ours use graph structure, dates, court and law-book attributes only. Our five draws follow the authors' procedure but
  not their random generator. A profiling pass printed single-feature test scores on one cut-off before training;
  nothing was changed afterwards.

## 4. The paper models on the merger data at their published size

Every eligible pair scored; one validation-chosen threshold per run; same nine forecast-seed runs for every model.
Full table: [../final_fullsize_report/README.md](../final_fullsize_report/README.md).

| Model | Full-population AP | ROC-AUC, historical negatives | Precision | Recall | Correct / false alerts per forecast |
|---|---:|---:|---:|---:|---:|
| Selected proposed model (earlier result) | **0.0098** | 0.743 | 2.68% | 1.56% | 2.4 / 100.1 |
| Joint Logistic Regression (earlier result) | 0.0056 | 0.472 | 2.09% | 1.68% | 2.7 / 116.9 |
| Temporal Graph Network, smaller (earlier result) | 0.0007 | 0.729 | 0.89% | 1.09% | 1.6 / 348.4 |
| **Temporal Graph Network at DyGLib size (new)** | 0.0005 | 0.744 | 0.30% | 0.60% | 0.9 / 338.9 |
| DyGFormer at DyGLib size (new) | queued for the GPU | | | | |

The full-size DyGFormer runs one forecast-seed at a time once the GPU finishes the streaming benchmarks, one seed per
forecast first; `uv run python -m src.merger_fullsize_report` reports whatever has finished, matched run for run.

## Limitations

- 3 seeds instead of DyGLib's 5; at most 20 or 10 epochs instead of 100. Wikipedia and UN Trade also served as
  development data for the event-stream adaptation (one smoke run on UN Trade led to the stricter visibility rule).
- Transductive setting only; USAir97 has no time stamps; Twitter, the Kondo et al. corpus and the Mones et al. data
  are not public.
- Our model's pair features use only events with an earlier time stamp than the batch (stricter than needed), which
  can only lower its scores.
- The merger evaluation years 2015, 2020 and 2025 have been used before in this project, so those results are
  exploratory, not a fresh test.

## Files

- Code: `src/dyglib_benchmark.py` (data, split, negatives, EdgeBank), `src/stream_models.py` (Temporal Graph Network,
  DyGFormer), `src/stream_partner.py` (our model), `src/benchmark_report.py`; `src/legal_citation_benchmark.py`,
  `src/legal_report.py`; `src/merger_tgn_fullsize.py`, `src/merger_dygformer_fullsize.py`,
  `src/merger_fullsize_report.py`.
- Results: `<dataset>/*.json` per run, `summary.csv`, `tables.md`, `selected_settings.json`; `legal/` (per-run JSON,
  `summary.csv`, `tables.md`, `selected_settings.csv`, export and load scripts); `logs/`.
- Data: `data/benchmarks/` (Zenodo 7213796 processed files; OSF 8d2v4 Neo4j dump, sha256 checked).
