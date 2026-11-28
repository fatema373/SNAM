# 20-feature merger comparison: quantum and classical Temporal Graph Neural Networks, three forecasts × three seeds

New results from 2026-11-28. They come from joint single-output training: one score covers any next-year connection, with first-time and repeated pairs trained together. The data is the EU merger case database, and the input data hash is `eef33f89…`. All four models use the same 20 pair features ([list](../../../docs/PARTNER_CHOICE_20_FEATURES.md#the-20-pair-features)).

## Protocol

| Forecast | Training target years | Cutoff validation year | Eligible pairs scored | Observed links (first-time / repeated) |
|---|---|---|---:|---:|
| 2015 | 1998–2013 | 2014 | 38,794,836 | 102 (88 / 14) |
| 2020 | 1998–2018 | 2019 | 65,912,421 | 140 (106 / 34) |
| 2025 | 1998–2023 | 2024 | 99,920,316 | 184 (151 / 33) |

- **Seeds:** 42, 43 and 44. Each model is retrained for each forecast and seed, and inputs use only records from before each target year.
- **Evaluation:** every unordered pair of historically known companies is scored. There is no shortlist, no prediction budget and no sampled negatives at evaluation. Training samples negatives.
- **Cutoff:** for each model, forecast and seed, the cutoff that maximizes combined F1 over all validation-year pairs is frozen for the forecast year. The first-time and repeated slices use the same cutoff.
- **Models:**
  - **Quantum Partner-Choice Temporal Graph Neural Network:** annual company–case–sector message passing, followed by six-qubit, two-layer statevector-simulated memory. Training uses activity, partner-tendency, listwise and pairwise losses, with historical-negative weight 0.5 and 5 epochs.
  - **Classical Partner-Choice Temporal Graph Neural Network:** the same pipeline with the classical temporal case encoder. Its message and memory widths differ from the quantum model's, so it does not isolate the quantum memory.
  - **Feature-only partner-choice network (matched control):** the same losses, negatives, features and epochs as the classical model, with no graph encoder.
  - **Joint Logistic Regression:** trained on the same 20 features and training sample design. C is chosen over {1, 0.1, 0.01, 0.001, 1e-4, …, 1e-8} by validation-year full-population average precision only. The grid was extended to 1e-7 and 1e-8 because 1e-6 was the best and smallest value. Validation average precision levels off around 1e-6 to 1e-7. Every C was also scored on the test year so the choice can be audited.
- **Hardware:** most runs used the CPU. Three quantum runs used the Apple M1 Max GPU (`QUANTUM_DEVICE=mps`), the same circuit with real and imaginary parts split: 2025 seed 43, 2020 seed 44 and 2025 seed 44. Floating-point results can differ slightly between the two.

## Primary results: all eligible pairs

Mean average precision weights each forecast equally and is then averaged over seeds, ± the standard deviation across seeds. Alert counts are summed over the three forecasts (426 observed links) and then averaged over seeds.

| Model | Mean average precision | Seed range | 2015 | 2020 | 2025 | Correct / false alerts | Pooled precision | Pooled recall | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical Partner-Choice Temporal Graph Neural Network | **0.00975 ± 0.00132** | 0.00860–0.01119 | 0.00178 | 0.01137 | 0.01611 | 10.7 / 353.7 | 2.95% | 2.50% | 0.0268 ± 0.0036 |
| Quantum Partner-Choice Temporal Graph Neural Network (six simulated qubits) | 0.00925 ± 0.00147 | 0.00789–0.01081 | 0.00177 | 0.01151 | 0.01446 | 11.0 / 318.3 | 3.35% | 2.58% | 0.0291 ± 0.0021 |
| Feature-only partner-choice network (matched control) | 0.00909 ± 0.00075 | 0.00843–0.00990 | 0.00158 | 0.01040 | 0.01528 | 11.0 / 345.7 | 3.07% | 2.58% | 0.0280 ± 0.0031 |
| Joint Logistic Regression (20 features, validation-selected C) | 0.00594 ± 0.00085 | 0.00543–0.00691 | 0.00088 | 0.00544 | 0.01149 | 6.0 / 236.0 | 2.54% | 1.41% | 0.0180 ± 0.0012 |

## Paired comparisons (same forecast and seed, 9 pairs each)

| Model | Compared with | Mean average precision difference | Wins / losses |
|---|---|---:|---:|
| Quantum | Joint Logistic Regression | +0.00331 | 9 / 0 |
| Classical | Joint Logistic Regression | +0.00381 | 9 / 0 |
| Quantum | Classical | −0.00050 | 2 / 7 |
| Quantum | Feature-only control | +0.00016 | 6 / 3 |
| Classical | Feature-only control | +0.00066 | 6 / 3 |

## Diagnostic slices: first-time and repeated pairs, at the same cutoff

| Model | First-time mean average precision | First-time correct / false alerts | Repeated mean average precision | Repeated correct / false alerts | Repeated recall |
|---|---:|---:|---:|---:|---:|
| Classical | 0.00309 | 0.7 / 47.0 | 0.04592 | 10.0 / 306.7 | 12.3% |
| Quantum | 0.00268 | 0.3 / 32.7 | 0.04335 | 10.7 / 285.7 | 13.2% |
| Feature-only control | 0.00268 | 0.0 / 48.0 | 0.04363 | 11.0 / 297.7 | 13.6% |
| Joint Logistic Regression | 0.00076 | 0.0 / 0.0 | 0.02886 | 6.0 / 236.0 | 7.4% |

## Findings

1. **The Temporal Graph Neural Networks beat Logistic Regression.** On the same 20 features, both graph models beat Joint Logistic Regression in all 9 forecast–seed pairs. Their mean average precision is about 1.6× higher, and they find nearly twice as many links at the validation cutoff.
2. **The quantum memory gives no gain.** The quantum model trails its classical twin by 0.0005 mean average precision, losing 7 of 9 pairs. That gap is smaller than the variation across seeds (±0.0013–0.0015). The quantum model's slightly higher pooled F1 comes from a cutoff that raises fewer false alerts, not from better ranking.
3. **The graph's contribution is small.** The classical graph model beats the feature-only control by 0.0007 (6 of 9 pairs), and the quantum model by 0.0002 (6 of 9). Both margins are within one seed standard deviation. Most of the gain over Logistic Regression comes from the partner-choice formulation and its training, not from the graph encoder.
4. **First-time links remain the bottleneck.** Every model finds 0–1 of 345 first-time links across the three forecasts. Almost all correct alerts are repeated pairs.

## Limitations

- **Reused years:** 2015–2025 were used in earlier trials, so these results are exploratory rather than a fresh untouched test.
- **Width mismatch:** the quantum and classical models differ in message and memory widths, not only in the memory type.
- **Mixed hardware:** three quantum runs used the GPU and the rest used the CPU.
- **Run-to-run drift:** reruns are not bit-identical under parallel CPU load. The seed-42 2025 average precision moved by about 0.0003 relative to the preliminary run.
- **Short training:** every model trains for 5 epochs only. No other hyperparameter tuning was done for the neural models.
- **Selected C on 2025, seed 43:** the validation rule chose C = 1e-4 for Logistic Regression. It was applied unchanged.

## Files

- `summary_over_forecasts_and_seeds.csv`: the tables above, with standard deviations across seeds.
- `by_seed_average_over_forecasts.csv`: three-forecast averages and pooled counts for each seed.
- `yearly.csv`: every model, year, seed and slice, with the cutoff, validation average precision, average precision, precision, recall, F1, confusion counts and the selected C.
- `paired_differences.csv`: the paired comparisons.
- `{year}/{quantum,classical}_seed{42,43,44}.{json,pt,log}` and `{year}/baselines/baselines[_ext]_seed*.{json,pt}`: full metrics, precision–recall curves and checkpoints.
- Reproduce:
  - `launch.sh` runs seed 42.
  - `launch_seeds_and_baselines.sh` runs seeds 43–44 and the baselines. `jobs_mps/` holds the three GPU jobs.
  - `jobs_ext/` holds the C extension pass.
  - Then run `.venv/bin/python -m src.quantum_three_forecast_report`.
- Code: `src/quantum_compact_merger_trial.py`, `src/matched20_baselines.py` and `src/quantum_three_forecast_report.py`.
- The earlier preliminary 2025 runs are unchanged in `../quantum_partner_choice_20_preliminary/`.
