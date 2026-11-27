# Simple GNN pruning and loss comparison implementation plan

> Execute inline using superpowers:executing-plans and test-driven-development. User approved the description in chat on 31 October 2026.

**Goal:** Apply the latest division-or-unknown logical pruning to the original minimal GCN–GRU across 1/3/5/10-year histories and compare three losses.

**Architecture:** Reuse the original two-layer GCN + GRUCell + symmetric MLP definitions from `temporal_graph_full_history.ipynb`, with no explicit historical pair features. Sector profiles control candidate eligibility only. Keep all previous notebooks/results intact and save a separate reproducible experiment.

**Tech stack:** Existing Python environment, PyTorch, pandas, numpy, matplotlib.

**Spec:** The approved chat description: 12 settings, plain BCE, positive-weight-5 BCE, focal alpha .25/gamma 1; identical samples and initial weights within each window; historical filtering in training/evaluation; excluded positives count as misses; validation 2020–2022 and test 2023–2025.

## Fixed protocol

- Minimal model: hidden16, 20 epochs, Adam lr .01/weight decay .0001, seed42, 2 CPU threads, matching the full-history simple GNN.
- Development targets1991–2019; final refit1991–2022, frozen across all test years. Available graphs from1990, clipped to [Y-W,Y); no prehistory padding.
- Historical company identities and repeat labels use all history before Y. Sector profiles and graph attributes use only the chosen lookback. Future/unseen companies excluded.
- Validation selects by pooled hits100, then hits1000, then smaller window, then loss name. Write frozen selection before any final-test scoring; report all settings regardless of selection.
- All retained positives and up to20 uniform retained negatives per positive; samples drawn once per year/window and shared by losses. All retained candidate pairs scored at evaluation.
- Report full candidate counts, retained positives, filter recall, top100/500/1000 hits, precision, recall and first-time hits; deterministic score/alphabetical tie-breaking.
- Single seed and reused evaluation years: exploratory. No2026 forecast or new hyperparameter search.

## Review focus

Future sector leakage; logical filter silently admitting disjoint known profiles; filtered positives disappearing from recall denominator; weighted/focal numerical stability; checkpoint identity and loss metadata mismatches.

## Tasks

- [x] Test hand-checked loss values/gradients, lookback/future isolation, exact tiny candidate population and pruned-positive denominator, matched sampling/initialization and model reload.
- [x] Implement `src/simple_gnn_pruning_losses.py` with definition-only reuse, filtered sampling, fit/evaluation, frozen validation selection and provenance/checkpoints.
- [x] Run all12 settings through development/validation then final refit/test; save results under `results/analysis/simple_gnn_pruning_losses`.
- [x] Add `notebooks/simple_gnn_pruning_losses.ipynb` and report with result tables/chart and usage; verify saved models, labels/counts and full test suite.

## Ledger

- Approved scope is complete; no further design approval required.
- Ruling: reuse current checkout on a new local branch to retain the uncommitted pruning dependencies and existing datasets; no new worktree or dependency install.
- Ruling: keep minimal model's original20-epoch optimizer, rather than enriched model's25 epochs; isolates the requested model/loss changes.

- Baseline suite:53 tests passed. New five behavioral tests failed first because the experiment was absent, then passed; full suite58/58.
- Definition-only reuse compiles the original notebook functions/class through AST, so no old experiment cells run.
- Independent source review reported no actionable findings. Full24-fit run is active.

- Completed24 successful fits in635.4 seconds; validation choice frozen before final fits/testing:1-year focal (9/300 validation,29/3000 top1000).
- Selected setting test:5/300 across2023–2025,3/100 in2025 (precision3%, recall1.6304%). Largest observed pooled test count:3-year weighted BCE6/300; it does not replace the validation selection.
- Independent audit passed72 metric rows,72,000 predictions, exact set-based filtered populations/labels, all ranking metrics,24 checkpoint reloads and720 scores (maximum absolute score error7.15e-7). Frozen validation CSV digest and all source/data hashes match. Full top1000 completeness was not independently rescored.
- All58 tests pass; experiment/report/notebook compile; all four notebook code cells executed successfully with saved results; chart visually checked. Final independent review: no findings.
- Original experiments and outputs preserved. New experiment is on local branch codex/simple-gnn-pruning-losses; no commit or push made. README gains one notebook-table link.
