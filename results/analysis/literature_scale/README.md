# Our results on the literature's evaluation scale (27 November 2026)

Script: `src/literature_scale.py` (no retraining; reads saved full-population curves and rank files).
Outputs: `per_year_seed.csv`, `summary_matched_2015_2020_2025.csv`, `summary_all_rolling_origins_2010_2025.csv`.

Method: from each saved full-population curve we recover how many true negatives outrank each positive (ties split half).
- ROC-AUC: exact over all negatives (equals the expected 1:1 random-negative ROC-AUC used by TGN/DyGFormer).
- AP with one random negative per positive: Monte Carlo, 500 draws (random scorer = 0.5).
- Historical negatives (Poursafaei et al. 2022): all positives vs previously linked pairs that do not link in the test year; rolling-origin models only (partner-choice runs did not save repeat-pair scores).

Same models, seeds, years and thresholds-free scores as the source experiments; reused years are exploratory.

## Hard test for the partner-choice models (added 27 Nov)
Script `src/literature_scale_partner_hard.py`, output `partner_hard_test_per_year_seed.csv` (from saved curves; all three curves share one score scale).
Historical-negative ROC-AUC, 2015/2020/2025 x 3 seeds: Partner-Choice Temporal GNN 10-year spectral 0.419 (AP 0.502); ensemble 0.404; feature-only partner control 0.415; 7-year Temporal GNN pair model 0.280; rolling-origin joint models 0.11-0.16.
Split by positive type: repeated positives vs quiet old pairs 0.81-0.83; first-time positives vs quiet old pairs 0.30-0.33 (the bottleneck).
