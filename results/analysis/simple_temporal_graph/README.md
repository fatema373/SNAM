# Simple temporal graph neural model

Notebook: `notebooks/simple_temporal_graph_model.ipynb`.

Architecture: annual case/company/sector/regulation graph → two graph-convolution layers → company-state GRU → symmetric neural pair decoder. The graph and temporal layers learn jointly; no SVD or logistic estimator is used. Shared GCN weights and type/degree node features keep the code small; there are no relation-specific learned weights or semantic company attributes.

Install: `uv sync --extra temporal`. Run all notebook cells in the project kernel. Six code cells contain 185 lines, including data preparation, sampling, training and complete candidate evaluation. CPU execution uses two threads. Hyperparameters: hidden size 16, epochs 20, Adam learning rate 0.01, weight decay 0.0001, seed 42, up to 20 negatives per positive. Default target includes all next-year shared-case pairs; a first-time-only switch excludes every historical pair.

Training targets: 2013–2022. Evaluation: 2025 only, with 2024 inputs for 1 year and ordered 2022–2024 inputs for 3 years. All 88,824,456 known-company candidate pairs are evaluated against 195 observed positives; first-appearing companies are excluded. Partial 2026 is excluded. Data and previous experiment notebooks remain unchanged.

## First executed run, 30 October 2026

The end-to-end neural model ran successfully with the settings below. Neither the 1-year nor the 3-year input recovered a positive in its top100 list for 2025 (0/100 each). Accuracy at the raw 0.5 cutoff was 99.6354% and 99.5431%; predicting no links achieves 99.9998%. This is an unsuccessful prediction baseline, not evidence that implementing a temporal GNN guarantees good performance. Training loss decreases, but that does not establish generalization or identify overfitting as the sole cause.

The same test year has already been used in earlier experiments. No hyperparameters were changed after this result. The implementation remains deliberately small: shared graph convolutions on the typed annual graph, a temporal GRU, and a symmetric neural decoder. Thirteen tests passed, including chronological isolation, shared node types, permutation symmetry of pair scores, temporal-order sensitivity and gradient flow through both graph layers and the GRU.

Outputs: per-window checkpoints, training-loss traces, top100 prediction tables, metrics and an input-hash manifest. Raw sampled-loss scores are not calibrated population probabilities. The compact evaluator supplies top100 precision/recall and full-pair 0.5-cutoff accuracy, not AP/AUC. Graph metadata comes from the current export; historical public availability remains unverified. Regulation is a proxy because the dedicated legal-basis field is empty.

Readability cleanup on 30 October 2026 preserves top100 identities/order/labels and reported metrics. Retrained raw scores have small floating-point differences; model weights are not claimed bit-identical. Full project work log: `PROJECT_UPDATE.md` in the repository root.
