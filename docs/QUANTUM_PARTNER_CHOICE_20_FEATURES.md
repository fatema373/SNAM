# Quantum Partner-Choice Temporal Graph Neural Network with 20 pair features

This is a preliminary comparison on the 2025 EU merger forecast. The model scores whether two companies already known before 2025 will appear in a case together that year. One score covers both first-time and repeated pairs.

![Quantum Partner-Choice Temporal Graph Neural Network with 20 pair features, from annual graphs and a six-qubit state to a 2025 pair prediction](figures/quantum-partner-choice-20-features.svg)

## From an annual graph to a pair score

1. **Message passing.** Each year's company–case–sector graph passes information from companies to cases to sectors, then back through cases to companies. This produces a 16-number summary for each company for that year.
2. **Quantum memory.** A learned projection turns the 16 numbers into 24 rotation angles. The two-layer circuit updates the company's six-qubit state using those angles, learned rotations, and a ring of controlled-NOT gates. Each company's qubits start in the zero state and carried through the years. This run uses exact statevector simulation.
3. **Readout and scoring.** After the last historical year, the model computes 24 expectation values per company. These are the X, Y, and Z expectations for each of the six qubits and six neighboring Z–Z correlations. The pair-fit network takes the [20 historical pair features](PARTNER_CHOICE_20_FEATURES.md#the-20-pair-features), 24 elementwise products, and 24 absolute differences. It maps the 68 inputs through 32 hidden units to one fit score. The company activity and partner tendency heads also use the readout. The final ranking score combines their outputs with pair fit.

## Evaluation

Both runs used seed 42, five epochs and the same 20 features. They trained on target years 1998–2023. They used the same one-layer company activity model and the same losses. Binary cross-entropy supervises activity and partner tendency. A listwise softmax loss ranks actual partners among companies active in the target year. A pairwise softplus loss, weighted by 0.5, ranks positives above sampled negatives drawn from earlier partners that stayed quiet and pairs with no previous joint case. Each forecast input uses records earlier than its target year.

Each run selected one cutoff by maximizing combined F1 over all 92,677,305 eligible pairs in 2024. The cutoff was held fixed for the 99,920,316 eligible pairs in 2025, including 184 observed links. There was no prediction budget.

| Model | Full-population average precision | Correct alerts | False alerts | Missed links | Precision | Recall | F1 | 2024 cutoff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical Partner-Choice Temporal Graph Neural Network | 0.01706 | 3 | 109 | 181 | 2.68% | 1.63% | 0.02027 | 3.01023 |
| Quantum Partner-Choice Temporal Graph Neural Network | 0.01431 | 5 | 120 | 179 | 4.00% | 2.72% | 0.03236 | 3.34822 |

The quantum run found two more links at its validation-selected cutoff. The classical run ranked the full population better by average precision. The two runs use different message and memory widths, so this comparison does not isolate the effect of quantum memory. It covers one seed, five epochs, and a reused forecast year.

Replaying the saved quantum checkpoint reproduced the full-population 2025 metrics. All five correct alerts were repeat pairs. At the same cutoff, the model identified 5 of 33 repeat links with 114 false alerts, and 0 of 151 first-time links with six false alerts. The diagram's Deutsche Bank and SAP example scored −3.88, below the 3.35 cutoff. No joint case was observed for that pair in 2025. [Replay results and diagnostic breakdown](../results/analysis/compact_transfer_quick/merger/quantum_seed42_replay.json)

[Saved checkpoints, precision–recall curves, and metric data](../results/analysis/compact_transfer_quick/merger/)

## Reproduce the runs

Prepare the merger feature cache and rolling company activity logits using the [20-feature guide](PARTNER_CHOICE_20_FEATURES.md#reproduce-the-companion-runs). From the repository root, run the following to write a fresh copy of both experiments.

```sh
export PYTHONHASHSEED=0
export QUANTUM_DEVICE=cpu
for model in classical quantum; do
  uv run --extra temporal --with lightgbm==4.7.0 python -m src.quantum_compact_merger_trial \
    --model "$model" --seed 42 --epochs 5 --threads 2 \
    --out results/analysis/local_quantum_partner_choice_20
done
```

Each checkpoint contains a state dictionary and the feature scaler fitted on training data. Each result file records the data hash, feature columns, model configuration, validation threshold, and full-population metrics. The runner uses the [shared training and scoring code](../src/final_tuned_trial.py) and the [statevector encoder](../src/quantum_temporal.py).
