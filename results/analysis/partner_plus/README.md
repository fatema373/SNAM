# Partner-choice graph model plus spectral embeddings, ensembles and pooled validation (26 November 2026)

**Question:** does adding spectral graph embeddings, ensembles and three-year pooled validation to the case-level partner-choice model raise combined any-pair F1 by 3–5×? This builds on `../case_partner_graph/`. The reference is the November Temporal Graph Neural Network: F1 0.0295, precision 5.41%, recall 2.03%, average precision 0.00464.

**Answer: no on F1. The ranking set a new high.**
- **F1 target missed.** Combined F1 stayed at **0.022–0.029 (0.76–0.97×)**.
- **Best average precision of any model in the project:** the partner-choice Temporal Graph Neural Network with a 10-year history, spectral embeddings and unnormalised scoring reached **0.0102 (2.2× the reference)**. At its frozen threshold it gave precision 5.34% (about equal to the reference) but recall only 1.88%.
- **The eight-model partner ensemble** reached average precision 0.0099.
- **Repeated pairs:** average precision reached **0.047**, the project's best, against 0.035 for Logistic Regression.

These results are exploratory, because the forecast years were reused.

## Protocol

- **Target, population, activity model and partner-choice score:** as in `../case_partner_graph/README.md`. Every model and seed scores all 204,627,573 eligible pair-years, with 345 first-time and 81 repeated positives.
- **Partner trainings:**
  - a feature-only encoder and a 10-year Temporal Graph Neural Network encoder;
  - each with and without the six basis-free spectral features from `../graph_boost/README.md`;
  - each scored partner-pool normalised and unnormalised, giving 8 configurations.
- **Extra member:** the Temporal Graph Neural Network pair model, 7-year history, average-precision loss.
- **Ensembles, fixed in advance:** the mean log-score of all eight partner configurations, and an equal blend of that ensemble with the 7-year temporal pair model.
- **Validation:** three years before each forecast, with seed 42.
  - Thresholds maximise F1 pooled over those years on a fixed 0.005-wide log-score grid from −60 to 60. Unnormalised partner scores can exceed 0, hence the wider range.
  - Selection uses pooled F1, with ties broken by mean validation average precision. A second rule uses mean validation average precision alone.
- **Test:** seeds 42–44 for 2015, 2020 and 2025.

## Combined results

| Model | Average precision (seed range) | Precision | Recall | F1 (seed range) | Correct / false alerts per seed |
|---|---:|---:|---:|---:|---:|
| November Temporal Graph Neural Network (reference) | 0.00464 | 5.41% | 2.03% | 0.0295 | 8.7 / 151.7 |
| Feature-only partner network, normalised | 0.00884 | 2.93% | 2.74% | 0.0283 (0.026–0.033) | 11.7 / 389.7 |
| Feature-only partner network, unnormalised | 0.00881 | 2.47% | 2.35% | 0.0235 | 10.0 / 430.0 |
| Feature-only partner network, spectral, normalised | 0.00857 | 3.38% | 2.50% | **0.0288** (0.025–0.032) | 10.7 / 304.0 |
| Feature-only partner network, spectral, unnormalised | 0.00830 | 2.67% | 2.43% | 0.0245 | 10.3 / 427.0 |
| Partner-choice Temporal GNN, 10-year, normalised | 0.00830 | 2.10% | 2.43% | 0.0224 | 10.3 / 506.7 |
| Partner-choice Temporal GNN, 10-year, unnormalised | 0.00952 | 2.51% | 3.05% | 0.0259 (0.020–0.032) | 13.0 / 589.7 |
| Partner-choice Temporal GNN, 10-year, spectral, normalised | 0.00866 | 3.57% | 2.19% | 0.0271 | 9.3 / 252.7 |
| **Partner-choice Temporal GNN, 10-year, spectral, unnormalised** | **0.01017** (0.0092–0.0108) | **5.34%** | 1.88% | 0.0248 (0.023–0.028) | 8.0 / 197.7 |
| Temporal GNN pair model, 7-year | 0.00618 | 2.51% | 2.27% | 0.0235 | 9.7 / 388.3 |
| Ensemble of all eight partner configurations | 0.00990 (0.0088–0.0119) | 3.18% | 2.58% | 0.0285 (0.026–0.032) | 11.0 / 336.0 |
| Partner ensemble blended with the 7-year temporal pair model | 0.00948 | 3.23% | 2.11% | 0.0254 | 9.0 / 270.7 |
| Validation-selected by F1 | 0.00877 | 2.65% | 2.35% | 0.0243 | 10.0 / 401.7 |
| Validation-selected by average precision | 0.00985 | 2.18% | 2.74% | 0.0236 | 11.7 / 560.0 |

- **Validation picks by F1:** the feature-only spectral unnormalised network for 2015, and the feature-only unnormalised network for 2020 and 2025.
- **Validation picks by average precision:** the blend for 2015, the 10-year graph unnormalised model for 2020, and the partner ensemble for 2025.
- **Best model's combined average precision by year:** 0.0008 in 2015, 0.0129 in 2020 and 0.0168 in 2025.

## Breakdown by relationship type (own pooled-validation threshold for each population)

| Model | First-time AP | First-time P / R | Repeated AP | Repeated P / R | Repeated F1 |
|---|---:|---:|---:|---:|---:|
| Partner-choice Temporal GNN, 10-year, spectral, unnormalised | **0.00245** | 17.1% / 0.48% † | **0.0471** | 14.2% / 7.00% | 0.0877 |
| Ensemble of all eight partner configurations | 0.00120 | 0.69% / 0.68% | 0.0456 | 7.28% / 7.00% | 0.0710 |
| Partner ensemble blended with the 7-year temporal pair model | 0.00059 | 0.42% / 1.84% | 0.0449 | 9.33% / 9.47% | 0.0936 |
| Temporal GNN pair model, 7-year | 0.00011 | 0.07% / 0.58% | 0.0306 | 12.99% / 8.23% | **0.0982** |
| Feature-only partner network, normalised | 0.00098 | 0.59% / 0.97% | 0.0420 | 7.56% / 7.00% | 0.0724 |

† About 1.7 correct out of 96 alerts per seed. The precision figure averages each seed's own precision and is driven by a seed with very few alerts, so it is not stable.

## What this shows

- **Partner choice remains the best ranking structure.** With the 10-year graph encoder and spectral features it is the first model to exceed 0.01 combined average precision. First-time average precision reached 0.0025, about 20× the temporal pair model, and repeated-pair average precision reached 0.047.
- **The graph's contribution is small but present.** That best graph model beats the matching feature-only partner network (0.0083) on average precision. On F1, the feature-only partner networks are as good or better.
- **Ensembling and pooled validation did not lift F1.** Thresholds still transfer poorly. In 2015 every model has about 0.0008 combined average precision and almost no correct alerts, and pooling 2015 with 2020 and 2025 drags precision down.
- **The 3× target was not met.**

## Limits

- The forecast years are reused, so these results are exploratory.
- Validation used one seed.
- The partner-pool normaliser is an approximation over 2,000 companies, covering 70–78% of activity mass.
- The first 2015 run stopped when the SVD solver failed to converge and was repeated from scratch; the failed log is kept as `run_2015_failed_arpack.log`. The fallback added for that case was never triggered.

## Files

- Code: `src/partner_plus_trial.py`. Verify and summarise with `python -m src.graph_boost_report partner_plus`.
- Results: `summary.csv`, `combined_vs_target.csv`, `yearly.csv`, `metrics_by_year_and_seed.csv` and `verification.json`. Per-year folders hold `validation.json`, `test.json` (rows and exact precision–recall curves), `checkpoints.json` and the checkpoints.
- Verification: every test row was checked against its saved curve and frozen threshold, together with the population partition.
