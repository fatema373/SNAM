# Quantum partner-choice Temporal Graph Network, any next-year connection (27–28 November 2026)

**Question:** can the merged partner-choice recipe (activity/partner split, listwise ranking, historical-negative penalty, 50 pair features) match or beat its classical version when the graph memory is a 6-qubit quantum circuit?

**Answer (exploratory; forecast years 2015, 2020, 2025 were used before):** the Quantum Full-History Partner-Choice Temporal Graph Network reached the **highest combined average precision of the partner-choice models, 0.0108**, ahead of the classical merged reference (0.0097), the feature-only control (0.0099), the earlier best (0.0103) and Logistic Regression (0.0056). **The gains over the partner-choice models are inside run-to-run spread, so this is a tie, not a proven win.** Against Logistic Regression it is clearly better on repeated pairs (9 of 9 runs).

## Protocol
Identical to `../final_tuned/README.md`: one joint output for any next-year connection, every eligible pair scored (38.8M / 65.9M / 99.9M pairs for 2015 / 2020 / 2025), training years 1998 to T−2, validation year T−1 (threshold maximising F1, frozen for test), seeds 42–44. The graph encoder sees every yearly graph since 1990. Only the encoder differs from the merged model: per-company 6-qubit statevector memory (data re-uploading, 2 layers, CNOT ring, X/Y/Z/ZZ readout, 24 numbers), exact simulation on CPU.
- **Models retrained here:** Quantum merged model and a **matched classical-memory control** (same message passing and readout width, recurrent unit instead of the circuit), each with historical-negative weight 0.5 and 1.
- **Setting choice:** per forecast and family, lowest mean rank over validation AP, ROC-AUC and historical-negative ROC-AUC (same rule as `final_tuned`). Quantum chose weight 1 (2015) and 0.5 (2020, 2025); the classical control chose 0.5 in all three.
- **Reference rows** (merged, feature-only control, earlier best, Logistic Regression, memory baseline) are the saved `final_tuned` results, not retrained.

## Combined any-pair results (3 forecasts × 3 seeds, one validation-frozen threshold)
| Model | Average precision (seed range) | Precision | Recall | F1 | Hist.-negative ROC-AUC | Correct / false alerts per run |
|---|---:|---:|---:|---:|---:|---:|
| **Quantum merged model (6 qubits)** | **0.01081** (0.0103–0.0116) | **3.92%** | 1.87% | 0.0222 | 0.732 | 2.9 / 90 |
| Classical-memory control (matched) | 0.00859 (0.0082–0.0093) | 2.32% | 1.70% | 0.0190 | 0.707 | 2.7 / 89 |
| Merged model, reference | 0.00974 (0.0059–0.0126) | 2.68% | 1.56% | 0.0190 | 0.737 | 2.4 / 90 |
| Feature-only control, reference | 0.00989 (0.0094–0.0103) | 2.21% | 1.95% | 0.0199 | 0.724 | 3.0 / 113 |
| Earlier best, reference | 0.01025 (0.0097–0.0110) | 2.66% | 2.58% | 0.0230 | 0.409 | 4.1 / 124 |
| Joint Logistic Regression, reference | 0.00556 (0.0055–0.0056) | 2.09% | 1.68% | 0.0167 | 0.472 | 2.7 / 117 |
| Number of earlier joint cases, reference | 0.00906 | 3.34% | 1.73% | 0.0141 | 0.102 | 2.7 / 191 |

Average precision by forecast (seed range): Quantum 0.0006 / **0.0133** (0.0119–0.0143) / 0.0186 (0.0168–0.0199); classical merged reference 0.0005 / 0.0114 (0.0014–0.0166) / 0.0173; matched classical 0.0006 / 0.0065 / 0.0186. 2015 is essentially unpredictable for every model (≈0.0005, no correct alert).

## Paired differences in average precision (quantum minus other, 9 runs)
| Versus | Combined | Quantum better | First-time | Repeated |
|---|---:|---:|---:|---:|
| Matched classical memory | +0.0022 ± 0.0036 | 5 of 9 | −0.0004 | +0.0086 ± 0.0137 (7 of 9) |
| Merged reference | +0.0011 ± 0.0047 | 5 of 9 | +0.0002 | +0.0033 |
| Feature-only control | +0.0009 ± 0.0030 | 3 of 9 | +0.0000 | +0.0047 |
| Logistic Regression | +0.0053 ± 0.0043 | 6 of 9 | +0.0002 | **+0.0264 ± 0.0199 (9 of 9)** |

## Beneath the headline (same combined predictions, same threshold)
| Model | First-time AP | First-time correct / false | Repeated AP | Repeated precision / recall |
|---|---:|---:|---:|---:|
| Quantum merged model | 0.00115 | 0 / 31 | **0.0538** | 4.6% / 8.6% |
| Matched classical | 0.00152 | 0 / 23 | 0.0453 | 3.0% / 8.0% |
| Merged reference | 0.00098 | 0 / 36 | 0.0505 | 3.4% / 7.3% |
| Logistic Regression | 0.00092 | 0 / 13 | 0.0274 | 2.2% / 8.0% |

First-time links stay the bottleneck: at the combined threshold no model makes a correct first-time alert on average.

## What this shows and does not show
- The quantum model is as good as, and on average slightly better than, every classical partner-choice model, and it is the best on precision and on 2020 stability (three seeds 0.0119–0.0143, while the classical merged reference has a seed at 0.0014).
- It does **not** reliably beat them: every paired difference is smaller than its spread, and its F1 (0.0222) is below the earlier best (0.0230).
- The matched classical control scored lowest of the partner models, which suggests the circuit memory is not worse than a recurrent unit here. With a 6-qubit circuit and one setting grid this is a ceiling-level tie.
- Run-to-run nondeterminism and tiny positive counts (102–184 links per forecast) are as large as the model differences.

## Limits
Exact simulation, 6 qubits, 2 layers, no shot noise tested for this model; reference rows were trained in a different session, not matched seed-for-seed; reused evaluation years; the quantum fit took about 100 minutes on a heavily loaded CPU.

## Files
Code: `src/quantum_partner_choice.py`, `src/quantum_partner_choice_report.py`, launcher `launch.sh`. Results: `summary_any.csv`, `summary_first_time_repeated.csv`, `yearly.csv`, `paired_differences.csv`, `selection_validation_only.csv`, `metrics_by_year_and_seed_selected.csv`, per-year `validation_seed*.json`, `test_seed*.json` (exact precision–recall curves), checkpoints, run logs.
Re-run: `bash results/analysis/quantum_partner_choice/launch.sh`, then `python -m src.quantum_partner_choice_report`.
