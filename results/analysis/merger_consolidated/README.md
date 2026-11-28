# Merger data: precision, recall and F1 for every model (consolidated, 28 November 2026)

Everything here is copied from saved result files; nothing was re-run. Data: EU merger case database (input hash
`eef33f89…`). Target: any next-year connection (first-time and repeated pairs together, one score). Forecasts 2015,
2020, 2025; seeds 42–44; every unordered pair of historically known companies is scored; one decision threshold per
model, forecast and seed, chosen on the validation year only (maximises combined F1). 2015/2020/2025 were used before,
so results are exploratory, not a fresh test.

## Table 1. Models from the main comparison (source: [../final_tuned/README.md](../final_tuned/README.md))

Precision, recall and F1 are averaged over the nine forecast-seed runs. "Correct / false alerts" is per forecast.

| Model | Full-population AP | Precision | Recall | F1 | Correct / false alerts |
|---|---:|---:|---:|---:|---:|
| Selected proposed model (validation-selected per forecast) | 0.0098 | 2.68% | 1.56% | 0.019 | 2.4 / 100.1 |
| Activity-Gated Partner-Choice Temporal Graph Neural Network (proposal 1) | 0.0072 | 2.17% | 1.32% | 0.015 | 2.2 / 111.3 |
| Case-Level Partner-Choice Temporal Graph Neural Network (proposal 2) | 0.0094 | 2.17% | 2.03% | 0.018 | 3.1 / 128.9 |
| Full-History Partner-Choice Temporal Graph Network (merged) | 0.0097 | 2.68% | 1.56% | 0.019 | 2.4 / 89.8 |
| Feature-only partner-choice network (matched control) | 0.0099 | 2.20% | 1.95% | 0.020 | 3.0 / 112.9 |
| Merged model without historical negatives (ablation) | 0.0092 | 3.02% | 1.71% | 0.020 | 2.7 / 79.6 |
| Partner-Choice Temporal Graph Neural Network, 10-year, spectral (earlier best, re-run) | 0.0103 | 2.66% | 2.58% | 0.023 | 4.1 / 124.3 |
| Joint Logistic Regression | 0.0056 | 2.09% | 1.68% | 0.017 | 2.7 / 116.9 |
| Temporal Graph Network, smaller (Rossi et al. 2020) | 0.0007 | 0.89% | 1.09% | 0.006 | 1.6 / 348.4 |
| Temporal Graph Network, full DyGLib size (9/9 runs) | 0.0005 | 0.30% | 0.60% | 0.004 | 0.9 / 338.9 |
| DyGFormer, smaller (Yu et al. 2023) | 0.0020 | 0.71% | 3.42% | 0.009 | 5.3 / 905.8 |
| **DyGFormer, full DyGLib size** | **not run** | | | | |
| EdgeBank (Poursafaei et al. 2022) | 0.0008 | 0.64% | 11.93% | 0.012 | 17.3 / 2,625.7 |
| Number of earlier joint cases | 0.0091 | 3.34% | 1.73% | 0.014 | 2.7 / 190.7 |

## Table 2. Quantum comparison, 20 pair features (source: [../quantum_partner_choice_20_three_forecasts/README.md](../quantum_partner_choice_20_three_forecasts/README.md))

Same data, forecasts and seeds, but a different feature set (20 features) and 5 epochs, so these are **not** the same
models as Table 1. Precision, recall and F1 here are **pooled over the three forecasts** (alerts and the 426 observed
links summed, then averaged over seeds), which is a different aggregation from Table 1. Compare within this table.

| Model | Mean AP | Precision | Recall | F1 | Correct / false alerts (3 forecasts summed) |
|---|---:|---:|---:|---:|---:|
| Classical Partner-Choice Temporal Graph Neural Network | 0.00975 | 2.95% | 2.50% | 0.0268 | 10.7 / 353.7 |
| Quantum Partner-Choice Temporal Graph Neural Network (six simulated qubits) | 0.00925 | 3.35% | 2.58% | 0.0291 | 11.0 / 318.3 |
| Feature-only partner-choice network (matched control) | 0.00909 | 3.07% | 2.58% | 0.0280 | 11.0 / 345.7 |
| Joint Logistic Regression (20 features) | 0.00594 | 2.54% | 1.41% | 0.0180 | 6.0 / 236.0 |

The quantum model's slightly higher F1 comes from a cutoff that raises fewer false alerts, not from better ranking
(quantum loses to classical on AP in 7 of 9 paired runs).

## Status

- Complete: every row above except full-size DyGFormer.
- Missing: full-size DyGFormer (channel 50, 100 epochs, patience 20; 9 runs). No finished run exists and none is
  running; only a 2-epoch smoke test was done. Its launcher
  (`../final_dygformer_fullsize/launch_when_gpu_free.sh`) was waiting for the GPU. The smaller DyGFormer is in Table 1.
- Interim wording if needed: "DyGFormer at the published size was not completed in time; the smaller version is
  reported."
