"""Quantum temporal graph model vs matched classical models, any-pair prediction.

Runs the *same* protocol as ``src.temporal_graph_anypair`` (same graph activity logits,
validation year, seeds 42-44, forecasts 2015/2020/2025, full-population scoring of all
eligible pairs, validation-frozen thresholds) and only swaps the model configurations:

- ``features_ap``          Feature-only Neural Network (no graph), reference control.
- ``graph_7yr_ap``         Temporal Graph Neural Network, 32-unit Gated Recurrent Unit memory (reference).
- ``classical_{3,7}yr_ap`` Hybrid encoder, classical recurrent memory of the SAME readout width as the quantum one.
- ``quantum_{3,7}yr_ap``   Hybrid encoder, 6-qubit statevector memory (exact simulation).

All use the average-precision loss, the loss that was best for the classical graph model.
Quantum-vs-classical differences are therefore attributable to the memory core, because
message passing, readout width, decoder, loss, data and thresholds are identical.
"""
import argparse

import torch
from threadpoolctl import threadpool_limits

from src import any_pair_loss_trial as apl, quantum_temporal as qt, temporal_graph_anypair as tg

OUT = tg.fp.ROOT / 'results/analysis/quantum_temporal_anypair'
AP = ('average_precision', 'activity', .5)
N_QUBITS, LAYERS = 6, 2
CONFIGS = {
    'features_ap': (None, AP, None),
    'graph_7yr_ap': (7, AP, 'reference'),
    'classical_3yr_ap': (3, AP, 'classical'),
    'classical_7yr_ap': (7, AP, 'classical'),
    'quantum_3yr_ap': (3, AP, 'quantum'),
    'quantum_7yr_ap': (7, AP, 'quantum'),
}
SEVEN_YEAR_ONLY = ('features_ap', 'graph_7yr_ap', 'classical_7yr_ap', 'quantum_7yr_ap')


def names():
    return {'classical': 'Classical-memory Temporal Graph Neural Network (matched)',
            'quantum': f'Quantum Temporal Graph Neural Network ({N_QUBITS} qubits)',
            'reference': 'Temporal Graph Neural Network (32-unit recurrent memory)'}


def label(name):
    window, _, core = CONFIGS[name]
    if window is None:
        return 'Feature-only Neural Network, average-precision loss'
    return f'{names()[core]}, {window}-year history, average-precision loss'


def fit(data, name, years, seed):
    window, spec, core = CONFIGS[name]
    rows = apl.make_rows(data, years, seed, spec[1])
    graphs = {t: data.graphs(t, window) for t in rows} if window else None
    factory = qt.factory(core, N_QUBITS, LAYERS) if core in ('quantum', 'classical') else None
    return apl.fit_neural(rows, spec, seed, tg.EPOCHS, graphs, hidden=tg.HIDDEN, model_factory=factory), window


def install():
    """Point the shared trial runner at this module's configurations (protocol stays identical)."""
    tg.OUT, tg.label, tg.fit = OUT, label, fit
    tg.CONFIGS = {name: (window, spec) for name, (window, spec, _) in CONFIGS.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', type=int, nargs='+', choices=tg.YEARS, default=tg.YEARS)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--qubits', type=int, default=6)
    args = parser.parse_args()
    global N_QUBITS, OUT, CONFIGS
    if args.qubits != 6:
        # Larger circuit: 7-year configurations only (cost), results in their own folder.
        N_QUBITS = args.qubits
        OUT = tg.fp.ROOT / f'results/analysis/quantum_temporal_anypair_{args.qubits}q'
        CONFIGS = {k: v for k, v in CONFIGS.items() if k in SEVEN_YEAR_ONLY}
    install()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        data = tg.GraphData(apl.Data())
        for year in args.years:
            tg.run_year(data, year)


if __name__ == '__main__':
    main()
