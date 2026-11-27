# 8-qubit Quantum Temporal Graph Neural Network, any-pair prediction (27 November 2026)

Same protocol as `../quantum_temporal_anypair` (all 204,627,573 eligible pair-years per run, seeds 42–44, forecasts 2015/2020/2025, thresholds frozen on the previous year, average-precision loss, joint training on the combined any-pair target), 7-year history only. Quantum circuit: 8 qubits, 2 layers, 48 trainable angles, 32-number readout; the classical-memory control has the same 32-number readout. Exploratory (reused evaluation years).

## Combined any-pair (single validation-frozen threshold, 3 seeds × 3 years)
| Model | Average precision | Precision | Recall | F1 | Correct / false alerts per seed |
|---|---:|---:|---:|---:|---:|
| Quantum, 8 qubits, 7-year | **0.00671** | 3.99% | 1.96% | 0.0260 | 8.3 / 212 |
| Classical matched, 7-year | 0.00558 | 5.38% | 2.03% | 0.0291 | 8.7 / 152 |
| Temporal Graph Neural Network (32-unit), 7-year | 0.00626 | 5.14% | 2.03% | 0.0286 | 8.7 / 162 |
| Feature-only Neural Network | 0.00602 | 3.24% | 2.11% | 0.0253 | 9.0 / 274 |

The 8-qubit model has the highest combined average precision of the four, but the paired difference against the matched classical model is +0.0011 ± 0.0027 over 9 runs (better in 3 of 9), and its precision and F1 are lower. That is within run-to-run spread, so **no reliable advantage**. The 6-qubit model had 0.00609 (7-year).

## Beneath the headline (same combined model scored on each subset)
| Subset | Quantum 8q AP | Matched classical AP | Quantum correct / false alerts |
|---|---:|---:|---:|
| First-time pairs | 0.00072 | 0.00011 | 10.7 / 20,666 |
| Repeated pairs | 0.03277 | 0.02731 | 7.0 / 123 |

First-time precision is 0.06% for the quantum model, so its higher first-time average precision comes with many false alerts. Paired differences vs matched classical: first-time +0.0006 ± 0.0019, repeated +0.0055 ± 0.0143.

## Caveat: reruns are not bit-identical
The Temporal Graph Neural Network (32-unit) reference is the same configuration as in the 6-qubit run, with the same seeds, yet scored 0.00626 here against 0.00609 there. Threading and floating-point order make identical reruns differ by a few percent, which is the size of the differences between models. The gate-fusion speed-up (mathematically identical) was also introduced between the runs. Only large, consistent gains could be trusted.

Files: `summary.csv`, `metrics_by_year_and_seed.csv`, `paired_differences.csv`, per-year `validation.json`, `test.json`, checkpoints.
