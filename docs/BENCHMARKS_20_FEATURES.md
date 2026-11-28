# Classical and quantum benchmarks with 20 features

The benchmark release includes a full-population preliminary merger forecast, five public event-stream benchmarks and the OLD201k legal citation benchmark. The classical and quantum models share a partner-choice decoder and use a recurrent or six-qubit statevector memory, respectively. Each domain uses 20 pair inputs drawn from the history available in that dataset.

| Benchmark | Classical model | Quantum model |
|---|---:|---:|
| 2025 merger forecast, full-population average precision | 0.01706 | 0.01431 |
| 2025 merger forecast, F1 at the 2024 validation threshold | 0.0203 | 0.0324 |
| Five event-stream datasets, mean average precision across 15 settings | 84.78% | 84.88% |
| OLD201k, macro average precision | 85.08% | 84.85% |
| OLD201k, macro ROC-AUC | 85.30% | 85.11% |

All connections are evaluated together. The merger result is exploratory, with seed 42 and five epochs for both models. The quantum model found 5 correct links with 120 false alerts, and the classical model found 3 with 109 false alerts. Each scored all 99,920,316 eligible pairs. The two models share the input columns, splits, seed and historical-negative loss weight of 0.5. Their memory architectures and state dimensions differ. Quantum results use local simulation.

## Published results and run records

- [2025 merger metrics, weights and precision–recall curves](../results/analysis/compact_transfer_quick/merger/)
- [Average precision and ROC-AUC for all event streams and sampling settings](../results/analysis/compact_transfer_quick/public_event_stream_scores.csv)
- [OLD201k macro and pooled scores](../results/analysis/compact_transfer_quick/old201k_scores.csv)
- [OLD201k metrics by cutoff and draw](../results/analysis/compact_transfer_quick/old201k_scores_by_cutoff_and_draw.csv)
- [Raw run records, grouped by dataset](../results/analysis/compact_transfer_quick/)

The event-stream CSV includes our new quick runs, earlier local reruns and the published average precision and ROC-AUC figures for all nine methods in DyGLib's comparison. New-run source paths are relative to the [benchmark results directory](../results/analysis/compact_transfer_quick/). Earlier local run paths are relative to the repository root. For the paper results, see [Yu et al. Table 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/d611019afba70d547bd595e8a4158f55-Paper-Conference.pdf), their [Supplement Table 12](https://papers.nips.cc/paper_files/paper/2023/file/d611019afba70d547bd595e8a4158f55-Supplemental-Conference.pdf) and [Wendlinger et al. Table 2](https://arxiv.org/pdf/2506.22165).

## Run the merger comparison

Build the shared feature and activity caches using the [main model guide](PARTNER_CHOICE_20_FEATURES.md#reproduce-the-companion-runs). Run both models from the repository root. The command fits one model and scores every eligible validation and test pair. Each threshold maximizes F1 on 2024 validation and is frozen for 2025.

```sh
export PYTHONHASHSEED=0 QUANTUM_DEVICE=cpu
for model in classical quantum; do
  uv run --extra temporal --with lightgbm==4.7.0 python -m src.quantum_compact_merger_trial \
    --model "$model" --seed 42 --epochs 5 --out results/analysis/local_compact_benchmarks/merger
done
```

## Run Wikipedia, Reddit, LastFM, UN Trade and UN Vote

Download the processed ZIPs from [Zenodo record 7213796](https://zenodo.org/records/7213796). Store each ZIP under `data/benchmarks/<dataset>/` and unpack it into that folder's `extracted/` directory. For example, the Wikipedia event CSV should be `data/benchmarks/wikipedia/extracted/wikipedia/ml_wikipedia.csv`. The adjoining edge and node arrays are required.

```sh
uv sync --extra temporal
export PYTHONHASHSEED=0 QUANTUM_DEVICE=cpu
out=results/analysis/local_compact_benchmarks
for dataset in wikipedia reddit lastfm UNtrade UNvote; do
  uv run --extra temporal python -m src.compact_stream_benchmark \
    --dataset "$dataset" --prepare --out "$out"
  for model in classical quantum; do
    uv run --extra temporal python -m src.compact_stream_benchmark \
      --dataset "$dataset" --model "$model" --out "$out"
  done
done
```

The quick screen uses seed 0, three epochs, training batches of 1,600 and evaluation batches of 200. It uses DyGLib's chronological split at the 70% and 85% time quantiles and its random, historical and inductive negative samplers, with one sampled negative per test event. All positive test events are evaluated under each sampling strategy. Feature lookups use strictly earlier timestamps. The evaluation measures average precision and ROC-AUC over the sampled pairs and averages the batch scores. The default quantum statevector device is CPU. The published Reddit quick run used `QUANTUM_DEVICE=mps` on an Apple GPU.

## Run OLD201k

Download `2021-07-26.dump` from the [authors' data release](https://osf.io/8d2v4/) and use the [authors' repository](https://github.com/wendli01/missing_link) to load it into a local Neo4j instance. The dump used here has SHA-256 `972b988c2b7f2c3deda8f9feaaba087546c74757e95c6352285fecc242badbe1`. With the local container running and `cypher-shell` available in it, use the exporter below. Pass the container name if it differs from `old201k`. The exporter writes case, law, court and citation CSVs under `data/benchmarks/old201k/export/`.

```sh
scripts/export_old201k_benchmark.sh old201k
export PYTHONHASHSEED=0 QUANTUM_DEVICE=cpu
for cutoff in 0.2 0.4 0.6 0.8; do
  for model in classical quantum; do
    uv run --extra temporal python -m src.compact_legal_benchmark \
      --cutoff "$cutoff" --model "$model" --out results/analysis/local_compact_benchmarks/OLD201k
  done
done
```

The quick screen uses seed 0, two epochs and four training negatives per positive. It evaluates five test draws at each of four date cutoffs, with one same-type sampled test negative per positive. Our models use graph, date and court metadata. The published legal comparison also uses decision text. Data archives and generated caches are local inputs.
