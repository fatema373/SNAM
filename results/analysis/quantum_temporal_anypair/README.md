# Quantum Temporal Graph Neural Network, any-pair prediction (26–27 November 2026)

**Target:** an unordered pair of historically known companies shares at least one EU merger case in the forecast year, of any type. One model, one combined ranking over all eligible pairs.

**Answer: the 6-qubit Quantum Temporal Graph Neural Network matches the classical temporal graph models and does not beat them; it is also robust to finite-shot measurement noise.** Exploratory: forecast years 2015, 2020, 2025 were examined before.

## Protocol
Identical to `results/analysis/temporal_graph_anypair`: same graph activity logits, seeds 42–44, all 204,627,573 eligible pair-years per run, thresholds frozen on the year before each forecast, average-precision loss, joint training on the combined target. Only the model configurations differ.
- **Quantum Temporal Graph Neural Network (6 qubits), 3- and 7-year history:** classical company–case–sector message passing; per-company statevector memory evolved by a data-re-uploading circuit (2 layers, RY/RZ data angles, trainable rotations, CNOT ring); readout of X, Y, Z and neighbouring ZZ expectations. 36 trainable circuit angles; exact simulation.
- **Classical-memory Temporal Graph Neural Network (matched):** same message passing and 24-number readout, Gated Recurrent Unit instead of the circuit (~3,500 memory parameters, a more generous control).
- **Temporal Graph Neural Network (32-unit memory), 7-year; Feature-only Neural Network:** reference and no-graph control.

## Headline: combined any-pair (single validation-frozen threshold, 3 seeds × 3 years)
| Model | Average precision | Precision | Recall | F1 | Correct / false alerts per seed |
|---|---:|---:|---:|---:|---:|
| Quantum, 7-year | 0.00609 | 5.11% | 2.27% | 0.0308 | 9.7 / 189 |
| Classical matched, 7-year | 0.00624 | 6.25% | 2.03% | 0.0305 | 8.7 / 129 |
| Temporal Graph Neural Network (32-unit), 7-year | 0.00609 | 6.08% | 2.11% | 0.0310 | 9.0 / 143 |
| Quantum, 3-year | 0.00503 | 4.21% | 2.03% | 0.0270 | 8.7 / 205 |
| Classical matched, 3-year | 0.00527 | 4.23% | 2.11% | 0.0280 | 9.0 / 204 |
| Feature-only Neural Network | 0.00602 | 3.24% | 2.11% | 0.0253 | 9.0 / 274 |

Paired quantum − matched classical (9 runs): 7-year combined average precision −0.00015 ± 0.0015 (quantum better in 4 of 9); 3-year −0.00024 ± 0.0022 (6 of 9). Within run-to-run spread, so a tie. See `paired_differences.csv`.

## Finite-shot noise (combined any-pair average precision, noise-free weights reloaded, no retraining)
Each company's Pauli expectations estimated from a limited number of shots (variance (1−⟨P⟩²)/shots, one draw per company and seed).
| Model | Exact | 10,000 shots | 1,000 shots | 100 shots |
|---|---:|---:|---:|---:|
| Quantum, 7-year | 0.00609 | 0.00608 | 0.00606 | 0.00604 |
| Quantum, 3-year | 0.00503 | 0.00501 | 0.00498 | 0.00467 |

Ranking quality survives realistic shot counts. F1 at frozen thresholds is in `shot_noise/`; thresholds were not re-tuned under noise, so average precision is the reliable measure here.

## Breakdown beneath the headline (7-year Quantum model; the same combined model scored on each subset)
| Subset | Average precision | Precision | Recall |
|---|---:|---:|---:|
| First-time pairs | 0.00145 | 0.07% | 2.13% |
| Repeated pairs | 0.02946 | 6.60% | 11.93% |

First-time precision stays below 0.1% for every model; matched-classical and quantum paired differences are inside run-to-run spread for both subsets.

## Larger circuit: 8 qubits
Full protocol, 7-year history (`../quantum_temporal_anypair_8q`): combined average precision 0.00671, against 0.00558 for the matched classical model and 0.00626 for the 32-unit Temporal Graph Neural Network. The paired gain over the matched classical model (+0.0011 ± 0.0027, 3 of 9 runs) is inside run-to-run spread, and precision and F1 are lower, so it is not a reliable improvement.

## Limits
Exact simulation (shot noise tested at evaluation only, not training); only memory and readout are quantum; one circuit size and decoder, untuned; reused evaluation years. A 10-qubit variant is supported (`--qubits 10`) but costs about 66 minutes per fit, so it has not been run.

## Files
Code: `src/quantum_temporal.py`, `src/quantum_temporal_anypair.py`, `src/quantum_shot_noise.py`, `src/quantum_temporal_anypair_report.py`; tests: `tests/test_quantum_temporal.py` (simulator vs dense matrices). Results: `summary.csv`, `paired_differences.csv`, `yearly.csv`, `metrics_by_year_and_seed.csv`, `shot_noise/`, per-year folders with checkpoints and curves, `verification.json`.
Re-run: `DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib python -m src.quantum_temporal_anypair` then `python -m src.quantum_temporal_anypair_report`.
