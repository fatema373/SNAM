# Protocol: proposed architecture, classical and quantum (written 6 December 2026, before any result)

Requested by Ahmad: train the architecture on the right-hand side of the 30 November before-and-after diagram, classical
and quantum, benchmark it on the EU merger data and on the other datasets.

## Model
- Cases with at least two distinct companies only (9,974 of 10,169). Companies seen only in removed cases stay eligible.
- Annual company-case-sector-legal basis graph. The legal-basis node is the recorded merger regulation
  (Council Regulation 4064/89 or 139/2004). The export holds no filled legal-basis article field.
- Yearly company memory: Gated Recurrent Unit with 32 values (classical), six simulated qubits with two layers (quantum).
- Heads: company activity and pair compatibility. No partner-tendency head.
- Score: log(p_A) + log(p_B) + compatibility(A, B), one output for any next-year connection.

## Data and training (unchanged from the 30 November revised model)
- 20 pair features from history before the forecast year; historical activity inputs reused from the filtered-case run.
- Training target years 1998 to two years before the forecast; validation is the year before the forecast.
- Forecasts 2015, 2020, 2025; seeds 42, 43, 44; 5 epochs; historical-negative weight 0.5; full history.
- Training samples negatives; no setting is tuned in this trial.

## Evaluation
- Every unordered pair of historically known companies. Primary measure: full-population average precision.
- One threshold per run: highest combined F1 score on the validation year, frozen for the forecast year.

## Matched comparisons
- Classical with legal basis against classical without it (results/analysis/filtered_partner_trial).
- Quantum with legal basis against quantum without it (variant quantum_nolegal).
- Both against a feature-only network on the same filtered cases, features, seeds and losses (variant control).
- Literature models: earlier EU merger runs (EdgeBank, DyGFormer, Temporal Graph Network), not re-run on filtered cases.

## Other datasets
Wikipedia, Reddit, LastFM, UN Trade, UN Vote and OLD201k have no regulation field and no single-company cases, and their
models never had a partner-tendency head. The three changes therefore do not alter those models. The earlier 20-feature
quick screen (seed 0) is extended with seeds 1 and 2 for both classical and quantum models, with the same epochs,
batches and negatives. OLD201k is large; it is evaluated at its four date cut-offs with five sampled test draws each,
as before. These screens use sampled negatives and are not full-population evaluations.

## Limits known in advance
- The 2023-2025 years were used in earlier trials: results are exploratory.
- The regulation takes only two values, so the legal-basis node mostly marks the regulatory period.

## Change on 6 December 2026, after launch and before any result
Ahmad stopped the two added comparisons (the feature-only network and the quantum model without the legal-basis node,
9 runs each). None of those runs had started. This replaces the two comparison lines above that mention them: this trial
cannot show what the temporal graph adds over features alone, or what the legal-basis node adds to the quantum model.
The classical comparison with and without the legal-basis node remains, using the 30 November runs.

## Second change on 6 December 2026, before any run of this trial had finished
Ahmad removed the legal-basis node from the requested architecture. The runs with that node were stopped unfinished.
The requested models are now: cases with at least two distinct companies, annual company-case-sector graph, no
partner-tendency head. Classical: the 9 finished runs of 30 November (results/analysis/filtered_partner_trial, also
reproduced exactly by a second training). Quantum: 9 new runs, same data, features, splits, seeds, epochs and losses
(variant quantum_nolegal), full history. Evaluation and threshold rule are unchanged.
