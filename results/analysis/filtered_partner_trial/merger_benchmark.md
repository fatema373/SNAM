## EU merger benchmark: any next-year connection, every eligible pair

Mean over forecasts 2015, 2020, 2025 and seeds 42-44 (9 runs unless stated). Counts are totals over the three forecasts (426 real connections), averaged over seeds. Sorted by average precision. One-off trials (seed ensembles, case attributes) are in their own folders.

| Model | Average precision | ROC-AUC (all pairs) | ROC-AUC (historical negatives) | AP 1:1 random | AP 1:1 historical | Precision | Recall | F1 | Correct | False alerts | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Revised classical (multi-company cases, no partner-tendency head) | **0.00983** | 0.936 | 0.630 | 0.948 | 0.628 | 3.27% | 2.11% | 0.0254 | 9.0 | **275.0** | 417.0 |
| Earlier classical | 0.00975 | 0.939 | 0.635 | 0.950 | 0.631 | 2.95% | 2.50% | 0.0268 | 10.7 | 353.7 | 415.3 |
| Quantum Partner-Choice (six simulated qubits) | 0.00925 | 0.939 | 0.630 | 0.950 | 0.628 | **3.35%** | 2.58% | **0.0291** | 11.0 | 318.3 | 415.0 |
| Feature-only control | 0.00909 | **0.939** | 0.636 | **0.951** | 0.628 | 3.07% | 2.58% | 0.0280 | 11.0 | 345.7 | 415.0 |
| DyGFormer (smaller implementation) (9 runs) | 0.00200 | 0.895 | 0.353 | 0.918 | 0.429 | 0.59% | 3.76% | 0.0101 | 16.0 | 2717.3 | 410.0 |
| EdgeBank (3 runs) | 0.00080 | 0.560 | 0.480 | 0.559 | 0.462 | 0.66% | **12.21%** | 0.0124 | **52.0** | 7877.0 | **374.0** |
| Temporal Graph Network (smaller implementation) (9 runs) | 0.00070 | 0.895 | 0.729 | 0.913 | 0.733 | 0.44% | 1.10% | 0.0063 | 4.7 | 1045.3 | 421.3 |
| Temporal Graph Network (DyGLib size) (9 runs) | 0.00054 | 0.904 | **0.744** | 0.919 | **0.745** | 0.26% | 0.63% | 0.0037 | 2.7 | 1016.7 | 423.3 |

Bold = best value in the column (lower is better for false alerts and missed).
