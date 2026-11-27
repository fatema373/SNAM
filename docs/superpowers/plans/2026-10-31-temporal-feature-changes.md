# Controlled temporal GNN feature experiment

User authorized comparing current temporal GNN, added graph changes, reduced features, and both. Execute inline; no further approval needed.

## Fixed protocol

- Existing sector-enriched GCN–GRU, hidden16, Adam lr.001/weight_decay.001, dropout.1,25 epochs, seed42, two CPU threads. Only graph temporal prediction models.
- Five-year graph history and candidate filter `division_or_unknown`, both fixed from previous validation. Identical sampled training pairs for all models, using original seed42+target year and up to20 retained negatives per positive.
- Develop on1991–2019, validate2020–2022; freeze decisions before test; refit through2022; exploratory test2023–2025. Historical graph inputs and changes use only [Y-5,Y). First available graph has no prior-year change information, so its change features are zero.
- Reuse the exact existing same-setting baseline neural checkpoints, verifying their input/source hashes and exact scaler statistics. Preserve all previous datasets/outputs.

## Feature changes

Append an8-value change input to the company message representation before graph message passing: signed log change in annual case count; log newly observed partners, partners absent this year, continuing partners; log newly observed divisions, absent divisions, continuing divisions; previous graph available flag. All counts compare consecutive annual graphs with aligned company IDs, deduplicate cases/partners/divisions, and use log1p/5 scaling. Absence is not relationship termination. No new/lost case-node counts or raw whole-graph subtraction.

Reduced features refers specifically to the11 explicit pair features; original graph-node descriptors remain fixed. Four disjoint groups: activity[0,1,2,3], recency[6,7], structure/shared-partners[4,5,8], previous-pair history[9,10]. Also test removing only duplicate_activity[2,3], which exactly duplicates columns[0,1] within a five-year window. Train each candidate and select the reduced candidate by validation hits100, then hits1000, fewer retained pair features, then name. If it underperforms baseline, report it as an unsuccessful reduction rather than establishing irrelevance. The combined model uses that same removed group.

## Work

- [x] Write failing tests for aligned annual changes, lower-bound/future isolation, duplicate-event handling, graph/change gradients, pair symmetry, reduced decoder width and saved-model roundtrip.
- [x] Implement `src/temporal_feature_changes.py` using established graph/sampling helpers; train baseline, changes, four ablations, then selected combined model. Evaluate full retained populations on validation; freeze selection.
- [x] Refit four main methods and evaluate2023–2025 with identical candidate populations. Save checkpoints, scalers, losses, masks, samples, hashes, metrics and top1000 predictions.
- [x] Independently audit coverage/labels and neural reload scores, execute a notebook, create a visual report, review code and run the full test suite.

## Ledger

- Input changes are added before graph message passing, not used to replace the graph/GRU with another predictor.
- No model history or filter retuning in this experiment. Evaluation years have been reused and results remain exploratory.
- Baseline replay investigation: scaler statistics matched exactly and maximum loss difference was7.1e-7, but independently replayed weights were not bitwise identical (maximum difference1.43e-4). A three-epoch fixture replay was exact; the origin of the full-run numerical variation was not established. Use the trusted prior baseline checkpoints as the exact control rather than relaxing an equality guard or treating numerical drift as an experimental change. No validation or test scoring occurred before this decision.
- Added duplicate-only activity reduction before any validation scoring, after confirming the redundant columns on a hand-checked fixture.

- Completed10 new successful GCN-GRU fits,2 exact reused baseline checkpoints,1 reduced-development alias;13 checkpoints saved and audited.
- Validation selected removal of explicit activity columns[0,1,2,3] and the combined method. All choices were frozen before2023–2025 scoring. Original graph node descriptors remain unchanged.
- All four main methods found4/100 in2025 and16/300 over2023–2025, with zero first-time top100 hits. At1000 predictions/year, pooled hits were50 baseline,50 changes,48 reduced,46 combined. The validation improvement did not transfer to evaluation.
- Verified39 metric rows,39,000 ranked pairs, independently reconstructed candidate counts/labels, identical scaler statistics, exact baseline weights and baseline ranking metrics. Reloaded13 checkpoints and checked10 scores each. Global top1000 completeness was not independently rescored.
- Full suite:53 tests passed. Fresh read-only review found no blocking issues. Executed notebook, visual report, case IDs, source/data hashes and saved-output hashes are complete.
