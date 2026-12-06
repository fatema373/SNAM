## 1. All eligible pairs, mean over seeds 42-44 (alert counts pooled over the three forecasts, 426 real connections)

| Model | Average precision | ROC-AUC (all pairs) | ROC-AUC (historical negatives) | AP 1:1 random | AP 1:1 historical | Precision | Recall | F1 | Correct | False alerts | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Revised classical (multi-company cases, no partner-tendency head) | 0.00983 | 0.936 | 0.630 | 0.948 | 0.628 | 3.27% | 2.11% | 0.0254 | 9.0 | 275.0 | 417.0 |
| Earlier classical | 0.00975 | 0.939 | 0.635 | 0.950 | 0.631 | 2.95% | 2.50% | 0.0268 | 10.7 | 353.7 | 415.3 |
| Feature-only control | 0.00909 | 0.939 | 0.636 | 0.951 | 0.628 | 3.07% | 2.58% | 0.0280 | 11.0 | 345.7 | 415.0 |

## 2. By forecast year, mean over seeds (counts per forecast)

**Revised classical (multi-company cases, no partner-tendency head)**

| Forecast | Average precision | ROC-AUC | ROC-AUC (hist. neg.) | Precision | Recall | F1 | Correct | False alerts | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 0.00175 | 0.927 | 0.605 | 0.00% | 0.00% | 0.0000 | 0.0 | 7.7 | 102.0 |
| 2020 | 0.01172 | 0.947 | 0.654 | 3.02% | 4.29% | 0.0353 | 6.0 | 193.0 | 134.0 |
| 2025 | 0.01602 | 0.934 | 0.629 | 5.47% | 1.63% | 0.0234 | 3.0 | 74.3 | 181.0 |

**Earlier classical**

| Forecast | Average precision | ROC-AUC | ROC-AUC (hist. neg.) | Precision | Recall | F1 | Correct | False alerts | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 0.00178 | 0.931 | 0.610 | 0.58% | 0.98% | 0.0073 | 1.0 | 62.0 | 101.0 |
| 2020 | 0.01137 | 0.949 | 0.659 | 3.18% | 3.81% | 0.0347 | 5.3 | 162.3 | 134.7 |
| 2025 | 0.01611 | 0.936 | 0.636 | 3.13% | 2.36% | 0.0263 | 4.3 | 129.3 | 179.7 |

**Feature-only control**

| Forecast | Average precision | ROC-AUC | ROC-AUC (hist. neg.) | Precision | Recall | F1 | Correct | False alerts | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 0.00158 | 0.931 | 0.598 | 0.00% | 0.00% | 0.0000 | 0.0 | 9.0 | 102.0 |
| 2020 | 0.01040 | 0.949 | 0.663 | 2.88% | 4.29% | 0.0342 | 6.0 | 206.0 | 134.0 |
| 2025 | 0.01528 | 0.936 | 0.646 | 3.87% | 2.72% | 0.0313 | 5.0 | 130.7 | 179.0 |
