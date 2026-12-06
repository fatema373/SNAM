# Revised classical Partner-Choice Temporal Graph Neural Network: multi-company cases, no partner-tendency head

Run on 2026-11-30 (Codex started it; Claude Code finished runs 3–9 and the benchmarks). Single-output training: one score for any next-year connection, one validation-selected threshold per run.

## What changed against the earlier classical model (`quantum_partner_choice_20_three_forecasts`)

| Change requested | Status |
|---|---|
| Remove cases with only one company | **Done.** 195 of 10,169 cleaned cases removed, 9,974 kept. They no longer feed the graph, features, activity models or training. Companies seen only in removed cases stay in the candidate list, so the eligible pairs are identical to the earlier model (38,794,836 / 65,912,421 / 99,920,316 pairs for 2015 / 2020 / 2025). |
| Remove the "has a participant" (partner-tendency) head | **Done.** Its layer, loss and contribution to the pair score are gone. The company activity head and the pair-compatibility head remain. |
| Add legal basis to the graph | **Not done.** The `caseLegalBasisLabel` field is not in our export (`caseLegalBasis` is empty for all 10,337 records). No file with the label has been found. Waiting for the source. |

Everything else matches the earlier classical model: 20 pair features, seeds 42–44, forecasts 2015 / 2020 / 2025, 5 epochs, historical-negative weight 0.5, activity model chosen on validation, every eligible pair scored, threshold maximising F1 on the preceding year only.

Code: `src/filtered_partner_prepare.py`, `src/filtered_partner_trial.py`, `src/filtered_partner_report.py`. Per-run results: `<year>/filtered_seed<seed>.json`. Tables: `summary_vs_earlier.csv`, `yearly.csv`, `paired_differences.json`.

## Merger result (9 runs: 3 forecasts × 3 seeds, all eligible pairs)

| Model | Mean AP | Seed SD | 2015 | 2020 | 2025 | Correct / false alerts per seed (3 forecasts) | Pooled precision | Pooled recall | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Revised classical (this run)** | **0.00983** | 0.00141 | 0.00175 | 0.01172 | 0.01602 | 9.0 / 275.0 | 3.27% | 2.11% | 0.0254 |
| Earlier classical | 0.00975 | 0.00132 | 0.00178 | 0.01137 | 0.01611 | 10.7 / 353.7 | 2.95% | 2.50% | 0.0268 |
| Feature-only control | 0.00909 | 0.00075 | 0.00158 | 0.01040 | 0.01528 | 11.0 / 345.7 | 3.07% | 2.58% | 0.0280 |

Paired by forecast and seed (9 pairs), average precision of the revised model minus:
- earlier classical: **+0.00008**, 5 wins / 4 losses. A tie, well inside the seed spread (0.0013).
- feature-only control: +0.00074, 7 / 2.

Historical-negative ROC-AUC 0.630 (earlier 0.635); ROC-AUC over all pairs 0.936 (earlier 0.939).

**Reading:** removing single-company cases and the partner-tendency head does not change ranking quality; it also does not hurt it. It fires fewer alerts (275 against 354 false alerts) with slightly higher pooled precision and lower recall, but the thresholds move more between runs than the model does (for example 2025 seed 43: 3 correct / 26 false against 7 / 182 before), so the alert-count differences are not a reliable gain. The simpler model is, as before, not separable from the feature-only control (+0.0007, inside one seed SD).

All other metrics (ROC-AUC over all pairs and against historical negatives, 1:1-sampled AP, precision, recall, F1, correct / false / missed counts, and each forecast year) are in [full_metrics.md](full_metrics.md), produced by `src/filtered_partner_full_metrics.py`.

The EU merger benchmark with the paper models (EdgeBank, DyGFormer, Temporal Graph Network) alongside all four of our models, with every metric, is in [merger_benchmark.md](merger_benchmark.md). The paper-model rows come from earlier runs on the unfiltered data; they were not re-run on the filtered cases.

## Benchmarks from the presentation

The five DyGLib streams (Wikipedia, Reddit, LastFM, UN Trade, UN Vote) and OLD201k use `StreamPartnerNet` and `CitationNet`. **Neither has a partner-tendency head**, event streams and citations have no multi-company cases to filter, and legal basis was not added. The benchmark model is therefore unchanged by this edit. We re-ran the exact earlier protocol (`src/compact_stream_benchmark.py`, seed 0, 3 epochs; `src/compact_legal_benchmark.py`, seed 0, 2 epochs, 4 cutoffs × 5 draws) as a check; the results reproduce the earlier classical numbers:

See [benchmark_rerun/comparison.md](benchmark_rerun/comparison.md). Across the 15 stream settings the mean absolute difference is 0.033 average-precision points (largest 0.32, LastFM inductive); OLD201k macro AP is identical to two decimals at all four cutoffs (mean 85.08 both). The differences are run-to-run numerical noise, not an effect of the edit. Earlier published-model comparisons from `results/analysis/benchmarks` and `docs/BENCHMARKS_20_FEATURES.md` therefore carry over unchanged.

## Retraining check

All 9 runs were retrained from scratch into `retrain/` with the same code, settings and seeds (launcher: `retrain/launch.sh`). Every run reproduced the first set exactly: same average precision, thresholds, correct and false alerts. The company activity logits (stage-1 inputs in `data/processed/filtered_partner_trial/activity`) were reused, not rebuilt.

## Limitations

- The 2023–2025 evaluation years were reused in earlier trials, so results are exploratory rather than a fresh untouched test.
- Revised and earlier models share seeds and features, but activity models and graph caches were rebuilt on the filtered cases, so some of the per-run differences come from that rebuild, not only from the architecture.
- The DyGFormer, Temporal Graph Network and EdgeBank merger results were not re-run on the filtered data, so they are not in the table above (earlier values: DyGFormer 0.0020, Temporal Graph Network 0.0007 and 0.0005 at DyGLib size, EdgeBank 0.0008).
- The quick-screen stream and OLD201k protocols use 1 seed and sampled negatives, and are not full-population evaluations.
- No legal-basis result exists.
