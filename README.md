# SNAM | Forecasting company connections in EU merger cases

CSCE 5265 Social Network Analysis and Mining project by Ahmad Abdelaal and Fatema Hesham.

**Can we predict which two known companies will appear together in an EU merger case next year?** A connection means shared case participation. The company pair is unordered.

## Partner-Choice Temporal Graph Neural Network with 20 features

The model scores every pair by asking two questions. **How likely is each company to appear in a case? How plausible is this particular pairing?**

It builds a graph of companies, cases and sectors for each historical year. A neural network passes information through those graphs and updates each company's state as time moves forward. The model combines the two company states with 20 measurements of the pair, including previous cases, shared neighbours, sectors and company activity. It assigns one score to each pair. During training, it learns to rank real partners above alternative partners.

[Model architecture, the 20 features and reproduction steps](docs/PARTNER_CHOICE_20_FEATURES.md)

[Six-qubit quantum model with 20 features, architecture and preliminary 2025 results](docs/QUANTUM_PARTNER_CHOICE_20_FEATURES.md)

## Three-year comparison

All connections are evaluated together, with one score and one threshold per model and forecast seed. The test years were **2015, 2020 and 2025**, covering **204,627,573 eligible pair-years** and **426 observed connections**. The table weights each forecast year equally and averages three training seeds for fitted models. EdgeBank is deterministic.

| Model | Full-population average precision | Precision | Recall | F1 | Correct / false alerts per run |
|---|---:|---:|---:|---:|---:|
| **Partner-Choice Temporal Graph Neural Network, 20 features** | **0.00987** | **3.07%** | 2.23% | **0.0231** | 3.44 / **119.2** |
| DyGFormer, smaller implementation | 0.00200 | 0.71% | 3.42% | 0.0091 | 5.33 / 905.8 |
| Temporal Graph Network, smaller implementation | 0.00070 | 0.89% | 1.09% | 0.0064 | 1.56 / 348.4 |
| EdgeBank | 0.00080 | 0.64% | **11.93%** | 0.0121 | **17.33** / 2,625.7 |
| Temporal Graph Network at DyGLib size | 0.00054 | 0.30% | 0.60% | 0.0037 | 0.89 / 338.9 |

Average precision measures the ranking over all eligible pairs. Precision, recall, F1 and alert counts use the threshold that maximized joint F1 in the preceding validation year. Each method uses its own validation threshold.

The 20-feature model achieved **4.92 times the full-population average precision of DyGFormer**, the strongest literature rerun on that metric. DyGFormer and EdgeBank found more connections and raised more false alerts. The 20-feature model found no correct alerts in 2015, 6.33 per run in 2020 and 4.00 in 2025. These are exploratory results on reused forecasts. The literature methods were adapted to the annual merger forecast and evaluated on the same pairs.

[Three-year averages](results/analysis/partner_choice_20_features/all_connections_three_year_average.csv) · [Results by year](results/analysis/partner_choice_20_features/all_connections_by_year.csv) · [Per-seed metrics and thresholds](results/analysis/partner_choice_20_features/all_connections_by_year_and_seed.csv)

## Classical and quantum benchmarks

The 20-feature models were also tested on Wikipedia, Reddit, LastFM, UN Trade, UN Vote and OLD201k. The [benchmark guide and results](docs/BENCHMARKS_20_FEATURES.md) include the preliminary 2025 quantum merger forecast, published comparison values, raw run records and commands to reproduce the quick screens.

## Start working

Install the project environment and run the tests from the repository root.

```sh
uv sync --extra temporal
uv run --extra temporal python -m unittest discover -s tests
```

The [technical guide](docs/PARTNER_CHOICE_20_FEATURES.md#reproduce-the-companion-runs) shows how to create the local caches and train and evaluate a forecast. The [release results](results/analysis/partner_choice_20_features/) include nine checkpoints, fitted feature scalers and the combined validation and test precision–recall curves. The [preprocessing guide](docs/PREPROCESSING_AND_GRAPH.md) describes how the cleaned merger dataset is built. See the [project update](PROJECT_UPDATE.md) for the handoff.
