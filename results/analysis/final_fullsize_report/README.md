# Full-size paper models on the merger data: matched results so far

## Temporal Graph Network at DyGLib size (new): 9 of 9 forecast-seed runs finished (2015 seed 42, 2015 seed 43, 2015 seed 44, 2020 seed 42, 2020 seed 43, 2020 seed 44, 2025 seed 42, 2025 seed 43, 2025 seed 44)

Every model below is scored on exactly these forecasts and seeds (all eligible pairs each).

| Model | Full-population AP | First-time AP | Repeated AP | ROC-AUC | ROC-AUC, historical negatives | Precision | Recall | F1 | Correct / false alerts per run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Partner-Choice Temporal Graph Neural Network, 10-year (earlier result) | 0.0103 | 0.0014 | 0.0478 | 0.937 | 0.409 | 2.66% | 2.58% | 0.023 | 4.1 / 124.3 |
| Feature-only partner-choice network (earlier result) | 0.0099 | 0.0011 | 0.0491 | 0.939 | 0.724 | 2.20% | 1.95% | 0.020 | 3.0 / 112.9 |
| Selected proposed model (earlier result) | 0.0098 | 0.0010 | 0.0505 | 0.932 | 0.743 | 2.68% | 1.56% | 0.019 | 2.4 / 100.1 |
| Number of earlier joint cases (earlier result) | 0.0091 | 0.0000 | 0.0417 | 0.593 | 0.102 | 3.34% | 1.73% | 0.014 | 2.7 / 190.7 |
| Joint Logistic Regression (earlier result) | 0.0056 | 0.0009 | 0.0274 | 0.938 | 0.472 | 2.09% | 1.68% | 0.017 | 2.7 / 116.9 |
| DyGFormer, smaller (earlier result) | 0.0020 | 0.0003 | 0.0103 | 0.895 | 0.353 | 0.71% | 3.42% | 0.009 | 5.3 / 905.8 |
| EdgeBank (earlier result) | 0.0008 | 0.0000 | 0.0047 | 0.560 | 0.480 | 0.64% | 11.93% | 0.012 | 17.3 / 2625.7 |
| Temporal Graph Network, smaller (earlier result) | 0.0007 | 0.0004 | 0.0121 | 0.895 | 0.729 | 0.89% | 1.09% | 0.006 | 1.6 / 348.4 |
| Temporal Graph Network at DyGLib size (new) | 0.0005 | 0.0003 | 0.0120 | 0.904 | 0.744 | 0.30% | 0.60% | 0.004 | 0.9 / 338.9 |

## DyGFormer at DyGLib size (new): no finished run yet
