# New architecture without the legal-basis node: classical and quantum (6 December 2026)

**Model:** cases with at least two distinct companies, annual company-case-sector graph, no partner-tendency head.
Classical runs: `../filtered_partner_trial` (30 November, 9 runs). Quantum runs: `merger/quantum_nolegal_*` (9 runs).

**Start here:** [all_results/ALL_RESULTS.html](all_results/ALL_RESULTS.html) (every plot and table; CSV files beside it).

## Reading
- EU merger data, every eligible pair: mean average precision 0.00983 classical, 0.00936 quantum; classical ahead in
  4 of 9 paired runs. Pooled precision / recall / F1: 3.27% / 2.11% / 0.0254 classical, 3.45% / 2.50% / 0.0288 quantum.
- Against the earlier versions (all cases, with the partner-tendency head): ties (+0.00008 and +0.00011, 5 wins of 9 each).
- Against the earlier Feature-only Neural Network: +0.00074 (7 of 9) and +0.00027 (6 of 9), not matched in cases or head,
  and the feature-only network has higher recall. A gain from the temporal graph is not shown.
- Literature models on the merger data reach at most 0.00200; EdgeBank and DyGFormer have higher recall.
- Public event streams (3 seeds): neither model beats the best published value with random negatives (0 of 5);
  both do on 4 of 5 with historical and 2 of 5 with inductive negatives.
- OLD201k: 85.48 classical, 85.34 quantum macro average precision against 88.1 for the best published model.
  The edit does not change the public-dataset versions; those runs only add seeds 1 and 2.

## Not run or not finished
- DyGFormer at DyGLib size on the merger data and our DyGFormer rerun on LastFM never finished.
- Feature-only and legal-basis comparison runs were stopped on request; partial files in `stopped_legal_basis_runs/`.
- The updated paper copy has not been compiled (no LaTeX on this machine).

## Reproduce
`zsh results/analysis/proposed_architecture/launch_merger.sh`, `zsh .../launch_other_datasets.sh`, then
`python -m src.proposed_architecture_report`, `python -m src.all_results_report`, `python -m src.paper_update`
(with `uv run --extra temporal --with lightgbm==4.7.0 --with matplotlib`). Forecast years were reused: exploratory.
