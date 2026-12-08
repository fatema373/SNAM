# Partner-Choice Temporal Graph Neural Network with 20 features

The task is to predict whether two companies already known at the start of a year will share at least one EU merger case during that year. The model scores each unordered company pair once.

## How a score is made

![Architecture of the 20-feature Partner-Choice Temporal Graph Neural Network, from annual merger graphs and company memory to a 2025 pair prediction](figures/partner-choice-20-features.svg)

1. **Read the history.** Build a company–case–sector graph for each year from 1990 through the year before prediction. Companies connect to the cases they appeared in, and cases connect to their sector divisions. Sparse mean aggregation passes messages along company → case → sector → case → company. A 32-dimensional gated recurrent unit carries a state for each company forward through the annual graphs.
2. **Estimate company activity.** A rolling activity model scores each known company's chance of appearing in a case. The activity head adds a learned correction from the company state. A second head estimates the company's tendency to have a partner.
3. **Score the pairing.** The decoder joins the 20 standardized pair inputs with the 32 elementwise products and 32 absolute differences of the company states. It maps the resulting 84 inputs through a 32-unit hidden layer with a rectified linear activation to get a compatibility score. Products, absolute differences and pair features are symmetric in the two companies.

If `p_A` and `p_B` are the sigmoid activity outputs, `q_A` and `q_B` are the sigmoid partner tendency outputs, and `compatibility` is the decoder output, the final ranking score is

```text
log(p_A) + log(p_B) + log(q_A + q_B) + compatibility(A, B)
```

The real-valued score is used for ranking and thresholding. The [main model runner](../src/partner_feature_reduction.py), [training and decoder code](../src/final_tuned_trial.py) and [annual graph encoder](../src/temporal_residual.py) implement these steps.

## The 20 pair features

Features use case histories before the forecast cutoff. Lower and higher refer to the two values in the pair. The scaler is fitted on training rows for each forecast and seed, then applied to validation and test pairs.

| Feature positions | Inputs | Count |
|---|---|---:|
| 1–2 | Lower and higher lifetime merger case counts, log-transformed | 2 |
| 3–4 | Lower and higher case counts in the preceding three calendar years, log-transformed | 2 |
| 5–6 | Lower and higher distinct historical partner counts, log-transformed | 2 |
| 7–8 | Shorter and longer time since the companies' last cases, log-transformed | 2 |
| 9–10 | Number of prior shared cases, log-transformed, and inverse time since the last shared case | 2 |
| 11–12 | Resource Allocation score from historical common neighbours, and recent common-neighbour count, log-transformed | 2 |
| 13–14 | Cosine similarity of full-history and recent sector-division profiles | 2 |
| 15–18 | Fund–asset pairing indicator, prior connection between brand groups, sector-section affinity, and shared brand group indicator | 4 |
| 19–20 | Lower and higher rolling activity logits | 2 |

Resource Allocation weights each common neighbour by the inverse of its historical degree. The recent common-neighbour and sector profiles use roughly three years of case history. Brand groups and fund or asset types are name-derived heuristics. Sector affinity uses observed co-occurrence between broad sector profiles.

## Training and comparison protocol

Training uses a listwise partner-choice objective. For a known company with a true partner in a training year, the compatibility score is trained to put its actual partners ahead of other active companies. Binary activity and partner-tendency losses supervise the two company heads. An additional pairwise softplus ranking loss compares positives with sampled negatives drawn from previously linked pairs that stayed quiet and randomly drawn pairs with no earlier joint case.

Training runs for 30 epochs with AdamW, learning rate 0.003 and weight decay 0.001. Seeds 42, 43 and 44 use separate fits. The 2015 and 2020 forecasts use a Partitioning Message Passing activity model and weight 0.5 for the extra pairwise loss. The 2025 forecast uses a single-layer message-passing activity model and weight 1.0. Both activity model variants use rolling training labels strictly before their prediction cutoff.

| Test forecast | Partner-model training target years | Threshold validation year | Eligible test pairs | Observed test connections |
|---|---|---|---:|---:|
| 2015 | 1998–2013 | 2014 | 38,794,836 | 102 |
| 2020 | 1998–2018 | 2019 | 65,912,421 | 140 |
| 2025 | 1998–2023 | 2024 | 99,920,316 | 184 |

Validation and test score **every unordered pair of companies known at the cutoff**. One cutoff per forecast and seed maximizes joint validation F1 and is then frozen for the test forecast. Full-population average precision is the main ranking metric. The three reported forecast averages give equal weight to each year. The [comparison data](../results/analysis/partner_choice_20_features/all_connections_by_year_and_seed.csv) include thresholds, confusion counts, ROC-AUC and the secondary sampled-negative metrics.

The comparative rows are annual merger-data adaptations of [the Temporal Graph Network](https://arxiv.org/abs/2006.10637), [DyGFormer](https://proceedings.neurips.cc/paper_files/paper/2023/file/d611019afba70d547bd595e8a4158f55-Paper-Conference.pdf) and [EdgeBank](https://proceedings.neurips.cc/paper_files/paper/2022/file/d49042a5d49818711c401d34172f9900-Paper-Datasets_and_Benchmarks.pdf). Full-size Temporal Graph Network results use validation-selected negative settings. Each row shares the forecast and evaluation population. Training architectures, inputs, objectives and tuning differ by method.

## Reproduce the companion runs

Run from the repository root. The scripts use the committed [cleaned case dataset](../data/processed/cases_clean.parquet). The feature cache and activity logits are built locally. The first stage uses LightGBM 4.7.0 to build the shared historical cache.

```sh
uv sync --extra temporal
export PYTHONHASHSEED=0
uv run --extra temporal --with lightgbm==4.7.0 python -m src.any_pair_loss_trial --prepare --threads 1
uv run --extra temporal --with lightgbm==4.7.0 python -m src.pmp_activity --prepare

for variant in pmp gnn; do
  for seed in 42 43 44; do
    uv run --extra temporal --with lightgbm==4.7.0 python -m src.pmp_activity \
      --variant "$variant" --seed "$seed"
  done
done
```

Run one forecast and seed as follows. Add `--smoke` for a one-epoch check with limited scoring batches. For the reported results, repeat the full command for years 2015, 2020 and 2025 and seeds 42, 43 and 44.

```sh
uv run --extra temporal --with lightgbm==4.7.0 python -m src.partner_feature_reduction \
  --year 2025 --seed 42 --out results/analysis/local_partner_choice_20_features/2025
```

The published [run artifacts](../results/analysis/partner_choice_20_features/) are grouped by forecast year. Each `fit_20_seed*.pt` stores the weights, feature means and feature scales together under key `20`. Each matching `results_20_seed*.json` contains the input hash, feature positions, training and validation years, frozen threshold, combined test metrics and precision–recall curves.

The evaluation years have been used previously. Participant identities are normalized heuristically, and the registry's initiation dates establish the case chronology. Historical availability of some registry fields remains unverified. The eligibility rule restricts the task to companies observed before the cutoff.
