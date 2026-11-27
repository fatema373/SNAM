"""Finite-shot noise test for the saved Quantum Temporal Graph Neural Networks.

Reloads the quantum checkpoints from ``quantum_temporal_anypair`` (no retraining) and scores every
eligible pair with the readout estimated from a limited number of measurement shots per company.
Thresholds are the noiseless validation-frozen ones, so average precision (threshold free) is the
primary measure; F1 at the frozen threshold is secondary because noise shifts the score scale.
The noise draw is seed-specific and fixed per company, as one measurement campaign would be.
"""
import argparse
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src import any_pair_loss_trial as apl, quantum_temporal as qt, quantum_temporal_anypair as qa
from src import temporal_graph_anypair as tg
from src.any_pair_loss_metrics import evaluate_scores

OUT = qa.OUT / 'shot_noise'
SHOTS = (100, 1000, 10000)
MODELS = ('quantum_3yr_ap', 'quantum_7yr_ap')


def load(path, seed, shots):
    blob = torch.load(path, weights_only=False)
    model = qt.HybridPairNet('quantum', tg.HIDDEN, qa.N_QUBITS, qa.LAYERS)
    model.load_state_dict(blob['state_dict'])
    model.eval()
    model.encoder.shots, model.encoder.noise_seed = shots, 1000 + seed
    return dict(model=model, mean=blob['mean'], scale=blob['scale'])


def run_year(data, year):
    OUT.mkdir(parents=True, exist_ok=True)
    folder = qa.OUT / str(year)
    spec = json.loads((folder / 'validation.json').read_text())
    thresholds = spec['thresholds']
    data.use_activity(spec['activity_source'], 42)
    rows = []
    for seed in tg.SEEDS:
        data.use_activity(spec['activity_source'], seed)
        entries, tags = {}, {}
        for name in MODELS:
            for shots in (None,) + SHOTS:
                tag = f'{name}_shots{shots}'
                entries[tag] = (load(folder / f'{name}_seed{seed}.pt', seed, shots), qa.CONFIGS[name][0])
                tags[tag] = (name, shots)
        chosen = {t: thresholds[tags[t][0]] for t in entries}
        _, metrics = evaluate_scores(data.examples[year], tg.scorer(data, year, entries), chosen,
                                     progress=lambda task, size: print(year, seed, task, size, flush=True))
        for tag, views in metrics.items():
            name, shots = tags[tag]
            rows += [dict(config=name, shots=shots or 0, seed=seed, year=year, population=p, **r)
                     for p, r in views.items()]
        (OUT / f'shot_noise_{year}.json').write_text(json.dumps(rows))
        print(year, 'seed complete', seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', type=int, nargs='+', choices=tg.YEARS, default=tg.YEARS)
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        data = tg.GraphData(apl.Data())
        for year in args.years:
            run_year(data, year)


if __name__ == '__main__':
    main()
