# Any-connection replay with publication-dated activity

The positive label is any next-year joint EU merger case for a known-company pair. Both methods use the jointly trained Version 6 Gradient-Boosted Trees, with one score and one validation-selected cutoff for every pair in a forecast year.

Each seed scores all 204,627,573 eligible pair-years, including 426 positives. Average precision is averaged across 2015, 2020 and 2025 and seeds 42–44. Operating-point rates pool the three years within each seed before averaging.

| Joint model | Average precision | Correct | False alerts | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Version 6 Gradient-Boosted Trees | 0.007519 | 17.3 | 575.0 | 2.92% | 4.07% | 0.0340 |
| Version 6 Gradient-Boosted Trees with Publication-Dated Activity | 0.006772 | 17.7 | 635.7 | 2.70% | 4.15% | 0.0327 |

The tenfold target uses 20.3% joint recall at 5.41% precision. The historical partner-choice Temporal Graph Neural Network with spectral features reached 0.01017 average precision, 5.34% precision and 1.88% recall at its validation-F1 cutoff.

The newer activity score uses dated registry publication proxies and retains the archived pairing stage and initiation-based labels. The forecast years are reused and the results are exploratory.

[Protocol](PROTOCOL.md) · [Seed results](per_seed.csv) · [Yearly results](yearly.csv) · [Pair-type diagnostics at the joint cutoff](metrics.csv) · [Partner-choice comparison](../partner_plus/README.md) · [Verification](verification.json)

Run from the repository with `.venv/bin/python -m src.joint_activity_replay YEAR` for each forecast year, followed by `.venv/bin/python -m src.joint_activity_report`. The replay uses the Version 6 pairing checkpoints and the saved general activity head. Each year directory holds the combined and diagnostic precision–recall curves.
