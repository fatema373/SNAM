| Dataset | Negatives | Earlier AP | Re-run AP | Earlier ROC-AUC | Re-run ROC-AUC |
|---|---|---:|---:|---:|---:|
| wikipedia | random | 95.68 | 95.66 | 94.05 | 94.02 |
| wikipedia | historical | 89.16 | 89.15 | 86.54 | 86.52 |
| wikipedia | inductive | 84.66 | 84.67 | 78.40 | 78.41 |
| reddit | random | 99.01 | 99.02 | 98.87 | 98.87 |
| reddit | historical | 84.90 | 84.89 | 81.52 | 81.53 |
| reddit | inductive | 87.92 | 87.93 | 81.46 | 81.48 |
| lastfm | random | 86.97 | 86.95 | 85.65 | 85.62 |
| lastfm | historical | 90.32 | 90.32 | 90.21 | 90.18 |
| lastfm | inductive | 73.33 | 73.64 | 68.56 | 68.81 |
| UNtrade | random | 62.58 | 62.56 | 69.46 | 69.45 |
| UNtrade | historical | 94.10 | 94.10 | 93.61 | 93.61 |
| UNtrade | inductive | 89.28 | 89.28 | 90.15 | 90.15 |
| UNvote | random | 59.71 | 59.71 | 64.92 | 64.92 |
| UNvote | historical | 93.35 | 93.40 | 94.77 | 94.80 |
| UNvote | inductive | 80.75 | 80.76 | 86.45 | 86.45 |

OLD201k, mean over five test draws (Case to Case = CC, Case to Law = CL):

| Cutoff | Run | Macro AP | Macro ROC-AUC | CC AP | CC ROC-AUC | CL AP | CL ROC-AUC | Micro AP | Micro ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20% | earlier | 74.09 | 76.37 | 56.23 | 57.97 | 91.95 | 94.78 | 89.72 | 92.00 |
| 20% | re-run | 74.09 | 76.37 | 56.23 | 57.97 | 91.95 | 94.78 | 89.72 | 92.00 |
| 40% | earlier | 85.85 | 85.83 | 74.20 | 74.08 | 97.49 | 97.59 | 96.30 | 96.30 |
| 40% | re-run | 85.85 | 85.83 | 74.20 | 74.08 | 97.49 | 97.59 | 96.30 | 96.30 |
| 60% | earlier | 89.28 | 88.74 | 80.86 | 79.70 | 97.69 | 97.77 | 95.91 | 95.38 |
| 60% | re-run | 89.28 | 88.74 | 80.86 | 79.70 | 97.69 | 97.77 | 95.91 | 95.38 |
| 80% | earlier | 91.11 | 90.24 | 84.21 | 82.43 | 98.00 | 98.04 | 96.22 | 95.87 |
| 80% | re-run | 91.11 | 90.24 | 84.21 | 82.43 | 98.00 | 98.04 | 96.22 | 95.87 |
| mean of 4 | earlier | 85.08 | 85.30 | 73.88 | 73.54 | 96.28 | 97.05 | 94.54 | 94.89 |
| mean of 4 | re-run | 85.08 | 85.30 | 73.88 | 73.54 | 96.28 | 97.05 | 94.54 | 94.89 |

Stream datasets: largest absolute difference in AP or ROC-AUC across the 15 settings 0.32 points; mean 0.037.
