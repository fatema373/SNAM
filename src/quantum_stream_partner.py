"""Quantum Partner-Choice Temporal Graph Neural Network on the public event-stream benchmarks (DyGLib protocol).

Identical to ``src.stream_partner`` (same 14 pair features, activity head, partner-choice listwise loss, historical-
negative penalty, caches, negatives, early stopping and metrics) except for the graph memory: the Gated Recurrent
Unit that carries node states over the last 10 time slices is replaced by a per-node 6-qubit statevector memory
(data re-uploading circuit, 2 layers, CNOT ring) read out as 24 Pauli expectations. Nodes with no event in the window
get a zero state, as for companies without activity in the merger model. Exact simulation on CPU.

Run: python -m src.quantum_stream_partner --dataset wikipedia --seed 0 --hard 1
"""
import argparse
import json
import time

import torch
from torch import nn
from torch.nn import functional as F

from src import dyglib_benchmark as db, quantum_temporal as qt, stream_partner as sp

N_QUBITS, LAYERS = 6, 2
HIDDEN = sp.HIDDEN


class QuantumStreamNet(sp.StreamPartnerNet):
    def __init__(self, N, edge_dim, graph):
        nn.Module.__init__(self)
        self.N, self.graph = N, graph
        self.inp = nn.Linear(2 + edge_dim, HIDDEN)
        self.nb = nn.Linear(HIDDEN, HIDDEN)
        self.memory = qt.QuantumMemoryCore(N_QUBITS, LAYERS)
        self.to_angles = nn.Linear(HIDDEN, self.memory.angle_inputs)
        d = 4 * N_QUBITS
        self.fit = nn.Sequential(nn.Linear(len(sp.FEATURES) + 2 * d, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
        self.activity = nn.Sequential(nn.Linear(4 + d, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))

    def encode(self, graphs, k):
        steps = [graphs[s] for s in range(max(0, k - sp.WINDOW), k)]
        steps = [g for g in steps if g is not None]
        d = 4 * N_QUBITS
        if not steps:
            return torch.zeros(self.N, d)
        active = torch.unique(torch.cat([g['active'] for g in steps]))
        position = torch.full((self.N,), -1, dtype=torch.long)
        position[active] = torch.arange(len(active))
        re, im = self.memory.initial_real(len(active))
        for s in range(max(0, k - sp.WINDOW), k):
            g = graphs[s]
            m = torch.zeros(len(active), HIDDEN)
            if g is not None:
                z = torch.zeros(self.N, HIDDEN).index_copy(0, g['active'], F.relu(self.inp(g['x'])))
                m = F.relu(z + self.nb(torch.sparse.mm(g['A'], z)))[active]
            angles = torch.pi * torch.tanh(self.to_angles(m))
            re, im = self.memory.step_real(re, im, self.memory.gates(angles.reshape(-1, LAYERS, 2, N_QUBITS)))
        h = torch.zeros(self.N, d)
        return h.index_copy(0, active, self.memory.readout_real(re, im))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=db.DATASETS, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hard', type=float, default=1.)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    sp.StreamPartnerNet = QuantumStreamNet
    name = f"quantum_h{str(args.hard).replace('.', '')}"
    started = time.monotonic()
    log = lambda *a: print(args.dataset, name, args.seed, *a, round(time.monotonic() - started), flush=True)
    data = db.Data(args.dataset)
    result = sp.fit(data, args.seed, args.hard, True, args.epochs, args.patience, log)
    result.update(dataset=args.dataset, model=name, seed=args.seed, hard=args.hard, graph=True, quantum_qubits=N_QUBITS,
                  epochs=args.epochs, patience=args.patience)
    log('test', {s: (round(x['ap'], 2), round(x['auc'], 2)) for s, x in result['test'].items()})
    folder = db.OUT / args.dataset
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{name}_seed{args.seed}.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
