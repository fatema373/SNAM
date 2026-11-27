# Temporal GNN sector-pruning retraining plan

**Goal:** Retrain only graph temporal models for all seven existing sector-filter policies and 1/3/5/10-year histories. User explicitly rejected non-graph training and authorized immediate retraining.

**Model:** Existing sector-enriched company–case–sector–regulation graph encoder, sector hierarchy and company-sector profile messages, GRU across annual graphs, symmetric neural pair decoder with the existing 11 pair features. Hidden16, dropout.1, Adam lr.001/weight_decay.001, 25 epochs, seed42, CPU two threads. No logistic or feature-only models are fitted.

**History:** Both graph information (including derived cumulative profiles within the lookback) and pair features are restricted to [Y-W,Y). Known endpoints and historical repeat eligibility use all pre-Y history. Distinct target-local caches avoid mixing lookback scopes. For early targets use the available years since1990.

**Filters:** none, section, division, class, division Jaccard≥.25, division OR missing profile, division OR any historical repeat. Reuse independently tested masks and conditional uniform sampling; all retained positives plus up to20 retained negatives per positive.

**Split:** Development1991–2019, validation2020–2022; final refit1991–2022; exploratory test2023–2025. Save all validation outcomes and freeze the selection before any new test scores. Select filtered and unrestricted configs separately by pooled validation hits100, hits1000, retained positives, fewer candidates, then deterministic window/policy order.

**Evaluation:** Score every retained candidate with the actual learned graph encoder/GRU/decoder; stream exact counts and deterministic top1000 lists. Recall includes pruned eligible positives. All seven×four configs and test years reported; no claim of untouched evaluation or calibrated probabilities. No comparison equating these weights to the earlier cumulative-history model.

**Outputs:** Separate `results/analysis/sector_temporal_pruning/`, runnable `src/sector_temporal_pruning.py`, executed notebook, saved development/final weights and scalers, losses, sample counts, graph counts, metrics, rankings, frozen selection, hashes and report/figures. Previous outputs and pending user work preserved.

## Tasks

- [x] Add fixture tests before implementation for strict history boundaries, future invariance, preserved repeat fallback, graph/GRU gradient flow, sequence sensitivity and checkpoint reload.
- [x] Implement graph-only training and full retained-population evaluation, then run the 28 configurations with development and final fitting.
- [x] Independently verify labels, candidate coverage, rankings and reloaded neural scores; execute notebook and complete repository tests.
- [x] Write visual results and report.

## Ledger

- Executing inline under the user's explicit retrain-now instruction; no additional approval exchange.
- The original enriched graph used cumulative profiles before each annual graph; this comparison deliberately limits those to the requested lookback as well as limiting annual graph sequences. All-history repeat membership is kept separate.

- Completed all56 GCN-GRU fits (28 development and28 final refits),25 epochs each. No non-graph prediction estimator was fitted by the experiment. All fits recorded nonzero graph gradients and parameter changes.
- Validation selection frozen before test scoring: filtered5yr division_or_unknown; unrestricted3yr none. A5yr unrestricted control is reported separately to isolate history length.
- Completed168 year/configuration metrics and168,000 exported top1000 predictions. Candidate counts were independently reconstructed using sector-clique unions; positive retention and future/history labels were reconstructed directly from canonical cases.
- All56 neural checkpoints were reloaded and10 exported scores per checkpoint reproduced. Global top1000 completeness is supported by streamed selection implementation and fixture tests, not an independent second scoring of the entire population.
- Saved model/output hashes, visual comparisons, original case IDs for correct predictions, and an executed notebook.
- Results: selected5yr filter16/300 versus matched5yr unrestricted15/300 (selected3yr unrestricted14/300). In2025,4/100 versus3/100. All selected-config hits are repeats; exploratory5yr Jaccard finds2 first-time hits in2025.
- Fresh review found no blocking correctness issues. Candidate-count and output-hash audit gaps identified during review were addressed. Full test suite:47 passing tests.
