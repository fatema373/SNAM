# Case-level partner-choice graph model, any-pair prediction (26 November 2026)

**Question:** does modelling each forecast as "which companies are active, and which partner does each active company pick" raise combined F1 by 3–5× over the November Temporal Graph Neural Network, with both precision and recall improving? The bar is F1 0.0295, precision 5.41%, recall 2.03% and average precision 0.00464.

**Answer: no on F1, but ranking improved clearly.**
- **F1 target missed.** The best combined F1 was 0.0283 (0.96×), from the feature-only partner network. The validation-selected model reached 0.0251 (0.85×).
- **Ranking improved.** Every partner-choice model raised combined average precision to **0.0088–0.0094, or 1.9–2.0× the reference**. The previous all-graph trial reached at most 0.0065.
- **Repeated pairs set a new best.** Repeated-pair average precision reached **0.040–0.044**. That is above the earlier best of about 0.035, held by Logistic Regression and the expanded blend.
- **First-time ranking improved but stays very weak.** First-time average precision was 0.0008–0.0012, against 0.0001 for the 7-year temporal network.

These results are exploratory, because the forecast years had been examined in earlier experiments.

## Protocol

- **Target and eligibility:** both are unchanged from `../temporal_graph_anypair/README.md`.
  - The target is any joint EU merger case in the forecast year between two historically known companies, first-time or repeated.
  - Every model and seed scores all **204,627,573 eligible pair-years**, with 345 first-time and 81 repeated positives.
- **Score:** log p_A + log p_B + log(q_A·P(B | A) + q_B·P(A | B)).
  - **p** is the graph activity probability from `src/pmp_activity.py`, chosen on the validation year: Partitioned Message Passing for 2015 and 2020, the shared-weight graph network for 2025.
  - **q** is a learned probability that an active company joins a case with a known partner.
  - **P(B | A)** is a softmax over candidate partners of a compatibility score. That score comes from a temporal graph encoder over annual company–case–sector graphs (7 or 10 years) plus the 44 historical pair features. The feature-only control removes the encoder.
- **Training:** for each earlier year, a multi-positive listwise softmax over all active known companies, plus cross-entropy for q. No sampled negatives were used. Settings were fixed in advance: 32 hidden units, 30 epochs, learning rate 0.003.
- **Scoring variants:**
  - **Partner-pool normalised:** the softmax is normalised over the 2,000 companies with the highest predicted activity, weighted by that activity. The pool covered 70–78% of predicted activity mass.
  - **Unnormalised:** uses the compatibility score directly.
- **Selection and thresholds:** chosen on the year before each forecast with seed 42, by highest combined F1 with ties broken by average precision. A second rule picks the highest average precision. Two decision rules are frozen: a single F1-optimal threshold, and separate first-time/repeated thresholds.
- **Test:** seeds 42–44 for 2015, 2020 and 2025.

## Combined results (single validation-frozen threshold)

| Model | Average precision | Precision | Recall | F1 | F1 seed range | Correct / false alerts per seed |
|---|---:|---:|---:|---:|---:|---:|
| November Temporal Graph Neural Network (reference) | 0.00464 | 5.41% | 2.03% | 0.0295 | | 8.7 / 151.7 |
| Earlier best: Temporal GNN, 7-year, average-precision loss | 0.00612 | 6.14% | 2.19% | 0.0318 | 0.025–0.037 | 9.3 / 145.7 |
| Partner-choice Temporal GNN, 7-year, normalised | 0.00874 | 4.30% | 1.72% | 0.0245 | 0.017–0.029 | 7.3 / 162.7 |
| Partner-choice Temporal GNN, 7-year, unnormalised | 0.00931 | 2.95% | 2.27% | 0.0246 | 0.021–0.030 | 9.7 / 355.0 |
| Partner-choice Temporal GNN, 10-year, normalised | 0.00885 | 2.73% | 2.27% | 0.0248 | 0.018–0.032 | 9.7 / 346.0 |
| Partner-choice Temporal GNN, 10-year, unnormalised | **0.00943** | 2.74% | 1.96% | 0.0220 | 0.020–0.023 | 8.3 / 330.0 |
| Feature-only partner network, normalised | 0.00884 | 3.02% | 2.66% | **0.0283** | 0.027–0.031 | 11.3 / 366.3 |
| Feature-only partner network, unnormalised | 0.00881 | 2.88% | 2.35% | 0.0251 | 0.022–0.028 | 10.0 / 374.0 |
| Validation-selected by F1 (feature-only, unnormalised in all 3 years) | 0.00881 | 2.88% | 2.35% | 0.0251 | 0.022–0.028 | 10.0 / 374.0 |
| Validation-selected by average precision | 0.00907 | 3.36% | 1.72% | 0.0227 | 0.016–0.027 | 7.3 / 210.0 |

With separate first-time and repeated thresholds:
- The feature-only normalised network reached F1 0.0316 (precision 3.37%, recall 2.97%), still about 1.07× the reference.
- The unnormalised variants collapsed to F1 0.012–0.016. Their first-time thresholds from validation let through 1,800–2,800 false alerts per seed at test.

## Breakdown by relationship type (own validation threshold for each population)

| Model | First-time AP | First-time P / R | Repeated AP | Repeated P / R | Repeated F1 |
|---|---:|---:|---:|---:|---:|
| Earlier 7-year temporal GNN, average-precision loss | 0.00010 | 0.06% / 1.55% | 0.02982 | 7.34% / 9.47% | 0.0809 |
| Partner-choice Temporal GNN, 7-year, normalised | 0.00078 | 0.44% / 0.97% | 0.04199 | 8.44% / 6.17% | 0.0710 |
| Partner-choice Temporal GNN, 10-year, normalised | 0.00091 | 0.64% / 1.93% | 0.04248 | 16.39% / 4.94% | 0.0752 |
| Partner-choice Temporal GNN, 10-year, unnormalised | **0.00124** | 1.03% / 1.64% | **0.04399** | 8.57% / 7.00% | 0.0757 |
| Feature-only partner network, unnormalised | 0.00116 | 1.81% / 1.06% | 0.04007 | 5.92% / 9.47% | 0.0709 |

Combined average precision by year, for the 10-year unnormalised model: 0.0009 in 2015, 0.0108 in 2020 and 0.0166 in 2025. No partner-choice model made a correct combined alert in 2015 except the feature-only normalised network, which made one correct alert in one of its three seeds.

## What this shows

- **Partner choice is the better ranking structure.** Learning which partner an active company picks, with a softmax over all active companies, roughly doubled combined average precision. It raised repeated-pair average precision by about 40%. First-time ranking improved about tenfold, though from almost nothing.
- **The ranking gain did not reach the decision threshold.** Precision at the top of the ranking fell, and thresholds frozen on one validation year transferred poorly. That is especially true for first-time pairs, where a few validation positives decide the threshold. This is why F1 fell while average precision rose.
- **The graph encoder adds little here.** The feature-only partner network matches the graph versions on average precision and does slightly better on F1. The 10-year unnormalised graph model is best on average precision (0.0094 against 0.0088), a small margin within seed variation.
- **The 3× F1 target was not met** under either decision rule.

## Limits

- Forecast years 2015, 2020 and 2025 had been examined before, so these results are exploratory.
- Selection and thresholds use one validation year with one seed. The broader trial in `../graph_boost/` pools three validation years to test whether that noise is the cause.
- The normalised score uses a 2,000-company pool, an approximation covering 70–78% of activity mass.
- Settings were fixed in advance and not tuned.

## Files

- Code: `src/case_partner_graph.py` (trial) and `src/case_partner_graph_report.py` (verification and summary).
- Results: `summary.csv`, `combined_vs_target.csv`, `yearly.csv`, `metrics_by_year_and_seed.csv`, `policy_by_year_and_seed.csv` and `verification.json`. Per-year folders hold `validation.json`, `test.json` (rows and exact precision–recall curves), `checkpoints.json` and the model checkpoints.
- Verification: every test row was checked against its saved curve and frozen threshold (confusion counts and average precision), together with the first-time/repeated population partition.
- Re-run with `DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib python -m src.case_partner_graph`, then `python -m src.case_partner_graph_report`.
