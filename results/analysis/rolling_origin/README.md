# Rolling-origin trials (run 2026-11-27)

Source: `src/rolling_trials.py` (runs), `src/rolling_report.py` (tables/figures). Data: EU merger cases from 1990.
Saved results: `<trial>/forecast_<year>/test_*.json`, `selection_*.json`; aggregates `summary.csv`, `all_metrics.csv`, `paired_differences.csv`, `selected_settings.csv`; figures `ap_by_origin_<trial>.png`, `summary_by_trial.png`.

## Protocol
- Origins 2010-2025 (one forecast per year). Origin Y uses only cases before 1 Jan Y (expanding history). Horizon-3 origins: 2010-2023.
- Target: any joint case in the next year (first-time + repeated pairs, one output). Horizon-3 trial: any joint case in the next three years (extra comparison, not a replacement target).
- Evaluation: all historically known unordered company pairs (first-time = unlinked pairs, repeat = previously linked pairs), batched; full-population average precision (AP) primary; one validation-selected threshold per model and origin (validation year = origin - horizon; horizon-3 training/validation labels embargoed from the test window).
- Graph windows 3/5/7/10 years, Logistic C in {.001,.01,.1}, repeat-score offset in {-6..9}: chosen on validation AP only, then frozen. 3 seeds (42-44) for learned models; memory baselines are deterministic (one run).
- Models: Memory baselines (ever linked; linked within 3 years; recency of last link; number of earlier joint cases), Joint Logistic Regression, Joint Feature-only Neural Network, Joint Temporal Graph Neural Network (one output), Shared Temporal Graph Neural Network (two outputs, shared encoder). Dynamic Graph Transformer and Graph Convolutional Network with text were NOT run here.
- Trials: base; weighted (co-occurrence weight 1/(participants-1)); sector (sector-overlap attributes); recency (extra recency features); horizon3.

## Combined pooled AP (origins weighted by positives; 16 origins, horizon3 14)
| Model | base | weighted | sector | recency | horizon3 |
|---|---|---|---|---|---|
| Memory: number of earlier joint cases | 0.00686 | | | | |
| Memory: recency of last link | 0.00586 | | | | |
| Memory: linked within 3 years | 0.00194 | | | | 0.00311 |
| Memory: ever linked | 0.00062 | | | | 0.00109 |
| Joint Logistic Regression | 0.00122 | 0.00140 | 0.00121 | 0.00315 | 0.00261 |
| Joint Feature-only Neural Network | 0.00172 | 0.00222 | 0.00198 | 0.00316 | 0.00325 |
| Joint Temporal GNN (one output) | 0.00235 | 0.00207 | 0.00155 | 0.00383 | 0.00347 |
| Shared Temporal GNN (two outputs) | 0.00504 | 0.00584 | 0.00413 | 0.00545 | 0.00808 |

Repeat-pair slice (base): memory number-of-joint-cases 0.0296, recency 0.0253, Shared Temporal GNN 0.0213, Joint Temporal GNN 0.0097, Feature NN 0.0071, Logistic 0.0051. First-time slice: all models about 0.00006-0.0001 (essentially at the floor).

## Paired differences in combined AP vs baselines (mean over origins, bootstrap 95% CI)
- Shared Temporal GNN vs Logistic: base +0.0030 [0.0013, 0.0050]; weighted +0.0031 [0.0010, 0.0057]; sector +0.0021 [0.0006, 0.0040]; horizon3 +0.0045 [0.0021, 0.0070]; recency +0.0015 [-0.0002, 0.0032] (not significant).
- Shared Temporal GNN vs Feature NN: positive and CI above zero in every trial (+0.0015 to +0.0041).
- Joint Temporal GNN (one output) vs Feature NN: no reliable gain (CIs include 0 in all trials; sector slightly negative). vs Logistic: base +0.0010 [0.0003, 0.0020], weighted +0.0004 [0.00002, 0.0010], others include 0.
- Feature NN vs Logistic: small, CIs include 0.
- Memory baselines: number of earlier joint cases and recency of last link beat Logistic and Feature NN (base, CIs above 0) and are above the Joint Temporal GNN (one output); they are comparable to or above the Shared Temporal GNN in the base trial (0.0069/0.0059 vs 0.0050 pooled).

## Limitations
- 2023-2025 (and all origins used for tuning of ideas) are reused: exploratory, not a fresh test.
- The recency trial was motivated by seeing memory-baseline results on these origins.
- Memory baselines were run only in base and (two of them) horizon3; recency/sector/weighted do not include them. Horizon3 uses 14 origins and a different label, so it is not comparable in level.
- Seeds vary (e.g. base Joint Temporal GNN seed-mean AP 0.0018-0.0026); AP is on ~2e-6 prevalence, so absolute values are tiny and lift over random is the useful scale (base: Logistic 447x, Shared Temporal GNN 1845x, number-of-joint-cases memory 2509x).
- Sector attributes come only from case sector codes; earlier company-type/EC-document features were negative.
- Thresholded precision/recall/F1 is in `summary.csv` (best pooled combined F1 about 0.035 for Shared Temporal GNN, horizon3).
