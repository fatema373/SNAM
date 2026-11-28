# SNAM | Project update

Updated 28 November 2026.

The current model is the **Partner-Choice Temporal Graph Neural Network with 20 pair features**. It uses annual company–case–sector graphs to represent each company's history, then combines both company states with the pair features to predict next-year shared merger case participation.

The three forecasts for 2015, 2020 and 2025 cover **204.6 million eligible pair-years**. The model achieved **0.00987 full-population average precision**, **3.07% precision**, **2.23% recall** and **0.0231 F1**. On average it issued **3.44 correct alerts** and **119.2 false alerts** per run at its validation-selected threshold. All connections were evaluated together.

- [Project overview and literature comparison](README.md)
- [Architecture, feature definitions and setup commands](docs/PARTNER_CHOICE_20_FEATURES.md)
- [Classical and quantum benchmarks, results and setup](docs/BENCHMARKS_20_FEATURES.md)
- [Results by year and seed](results/analysis/partner_choice_20_features/all_connections_by_year_and_seed.csv)
- [Checkpoints and evaluation records](results/analysis/partner_choice_20_features/)
- [Cleaned merger dataset and preparation workflow](docs/PREPROCESSING_AND_GRAPH.md)

Run the model from the repository root after building the activity and feature caches. The entry point is `python -m src.partner_feature_reduction`. Set the year, seed and output folder to match the experiment you are running.
