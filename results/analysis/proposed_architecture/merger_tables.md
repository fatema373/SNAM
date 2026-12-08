## EU merger data: any next-year connection, every eligible pair

Forecasts 2015, 2020 and 2025, seeds 42-44. Counts are totals over the three forecasts (426 real connections), averaged over seeds. Best value in each column in bold. The new architecture uses only cases with at least two companies and no partner-tendency head. Earlier and literature models come from earlier runs on all cases.

| Model | Average precision | ROC-AUC (all pairs) | ROC-AUC (historical negatives) | AP 1:1 random | AP 1:1 historical | Precision | Recall | F1 | Correct | False alerts | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical model (new architecture) | **0.00983** | 0.936 | 0.630 | 0.948 | 0.628 | 3.27% | 2.11% | 0.0254 | 9.0 | **275.0** | 417.0 |
| Earlier classical model | 0.00975 | 0.939 | 0.635 | 0.950 | 0.631 | 2.95% | 2.50% | 0.0268 | 10.7 | 353.7 | 415.3 |
| Quantum model (new architecture) | 0.00936 | 0.936 | 0.628 | 0.948 | 0.628 | **3.45%** | 2.50% | 0.0288 | 10.7 | 302.3 | 415.3 |
| Earlier quantum model | 0.00925 | 0.939 | 0.630 | 0.950 | 0.628 | 3.35% | 2.58% | **0.0291** | 11.0 | 318.3 | 415.0 |
| Earlier Feature-only Neural Network | 0.00909 | **0.939** | 0.636 | **0.951** | 0.628 | 3.07% | 2.58% | 0.0280 | 11.0 | 345.7 | 415.0 |
| DyGFormer (smaller implementation) (9 runs) | 0.00200 | 0.895 | 0.353 | 0.918 | 0.429 | 0.59% | 3.76% | 0.0101 | 16.0 | 2717.3 | 410.0 |
| EdgeBank (3 runs) | 0.00080 | 0.560 | 0.480 | 0.559 | 0.462 | 0.66% | **12.21%** | 0.0124 | **52.0** | 7877.0 | **374.0** |
| Temporal Graph Network (smaller implementation) (9 runs) | 0.00070 | 0.895 | 0.729 | 0.913 | 0.733 | 0.44% | 1.10% | 0.0063 | 4.7 | 1045.3 | 421.3 |
| Temporal Graph Network (DyGLib size) (9 runs) | 0.00054 | 0.904 | **0.744** | 0.919 | **0.745** | 0.26% | 0.63% | 0.0037 | 2.7 | 1016.7 | 423.3 |

## Variation across seeds (mean average precision over the three forecasts)

| Model | Seed 42 | Seed 43 | Seed 44 | Standard deviation |
|---|---:|---:|---:|---:|
| Classical model (new architecture) | 0.01146 | 0.00911 | 0.00893 | 0.00141 |
| Quantum model (new architecture) | 0.00840 | 0.01088 | 0.00879 | 0.00133 |
| Earlier classical model | 0.01119 | 0.00947 | 0.00860 | 0.00132 |
| Earlier quantum model | 0.00904 | 0.01081 | 0.00789 | 0.00147 |
| Earlier Feature-only Neural Network | 0.00990 | 0.00893 | 0.00843 | 0.00075 |

## Paired differences (same forecast and seed, 9 pairs)

| Comparison | Mean difference in average precision | Wins | Losses |
|---|---:|---:|---:|
| Classical model (new architecture) minus Quantum model (new architecture) | +0.00047 | 4 | 5 |
| Classical model (new architecture) minus Earlier classical model | +0.00008 | 5 | 4 |
| Quantum model (new architecture) minus Earlier quantum model | +0.00011 | 5 | 4 |
| Classical model (new architecture) minus Earlier Feature-only Neural Network | +0.00074 | 7 | 2 |
| Quantum model (new architecture) minus Earlier Feature-only Neural Network | +0.00027 | 6 | 3 |

## By forecast year (mean over seeds, counts per forecast)

| Forecast | Model | Average precision | Precision | Recall | F1 | Correct | False alerts | Real connections | Eligible pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2015 | Classical model (new architecture) | 0.00175 | 0.00% | 0.00% | 0.0000 | 0.0 | 7.7 | 102 | 38,794,836 |
| 2015 | Quantum model (new architecture) | 0.00176 | 0.00% | 0.00% | 0.0000 | 0.0 | 7.3 | 102 | 38,794,836 |
| 2015 | Earlier classical model | 0.00178 | 0.58% | 0.98% | 0.0073 | 1.0 | 62.0 | 102 | 38,794,836 |
| 2015 | Earlier quantum model | 0.00177 | 1.39% | 0.33% | 0.0053 | 0.3 | 12.3 | 102 | 38,794,836 |
| 2015 | Earlier Feature-only Neural Network | 0.00158 | 0.00% | 0.00% | 0.0000 | 0.0 | 9.0 | 102 | 38,794,836 |
| 2020 | Classical model (new architecture) | 0.01172 | 3.02% | 4.29% | 0.0353 | 6.0 | 193.0 | 140 | 65,912,421 |
| 2020 | Quantum model (new architecture) | 0.01157 | 3.46% | 4.29% | 0.0382 | 6.0 | 168.3 | 140 | 65,912,421 |
| 2020 | Earlier classical model | 0.01137 | 3.18% | 3.81% | 0.0347 | 5.3 | 162.3 | 140 | 65,912,421 |
| 2020 | Earlier quantum model | 0.01151 | 3.24% | 4.29% | 0.0369 | 6.0 | 179.0 | 140 | 65,912,421 |
| 2020 | Earlier Feature-only Neural Network | 0.01040 | 2.88% | 4.29% | 0.0342 | 6.0 | 206.0 | 140 | 65,912,421 |
| 2025 | Classical model (new architecture) | 0.01602 | 5.47% | 1.63% | 0.0234 | 3.0 | 74.3 | 184 | 99,920,316 |
| 2025 | Quantum model (new architecture) | 0.01473 | 3.57% | 2.54% | 0.0290 | 4.7 | 126.7 | 184 | 99,920,316 |
| 2025 | Earlier classical model | 0.01611 | 3.13% | 2.36% | 0.0263 | 4.3 | 129.3 | 184 | 99,920,316 |
| 2025 | Earlier quantum model | 0.01446 | 3.53% | 2.54% | 0.0290 | 4.7 | 127.0 | 184 | 99,920,316 |
| 2025 | Earlier Feature-only Neural Network | 0.01528 | 3.87% | 2.72% | 0.0313 | 5.0 | 130.7 | 184 | 99,920,316 |

## Validation-selected thresholds

Rule: highest combined F1 on the preceding year, frozen for the forecast year.

| Model | 2015 | 2020 | 2025 |
|---|---:|---:|---:|
| Classical model (new architecture) | 3.741 to 5.146 | 1.890 to 3.486 | 2.590 to 5.455 |
| Quantum model (new architecture) | 4.268 to 5.275 | 2.610 to 3.135 | 2.504 to 3.483 |
| Earlier classical model | 1.754 to 5.273 | 2.874 to 3.679 | 3.049 to 4.081 |
| Earlier quantum model | 3.317 to 5.149 | 2.524 to 3.075 | 2.557 to 3.584 |
