"""Quick 20-feature classical and quantum partner-choice screens on OLD201k."""

import argparse
import fcntl
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src import full_population as fp, legal_citation_benchmark as legal, quantum_temporal as quantum

N_QUBITS, LAYERS, TRAIN_NEGATIVES = 6, 2, 4
FEATURES = legal.FEATURES + ('target_outdegree', 'recent_citation_share', 'same_court_citation_share')


class CitationFeatures(legal.Features):
    def pairs(self, u, v):
        base = super().pairs(u, v)
        totals = np.maximum(self.indeg[v], 1)
        by_court = np.asarray(self.by_court[self.g.court[u], v]).ravel()
        return np.column_stack((
            base, np.log1p(self.outdeg[v]), self.recent[v] / totals, by_court / totals,
        )).astype(np.float32)


class CompactCitationNet(legal.CitationNet):
    def __init__(self, g, graph, n_in):
        super().__init__(g, graph, n_in)

    def encode(self, history):
        return self.gru(F.relu(self.inp(history)))[1][-1]

    def state(self, X, v):
        if X.ndim == 2:
            return X[v]
        nodes, index = torch.unique(v, return_inverse=True)
        history = X[nodes]
        has_citations = history.ne(0).any(dim=(1, 2))
        if has_citations.all():
            return self.encode(history)[index]
        # Inactive histories are identical, so evaluate their common state once.
        empty = torch.where(~has_citations)[0][:1]
        active = torch.where(has_citations)[0]
        unique = self.encode(history[torch.cat((empty, active))])
        position = torch.zeros(len(nodes), dtype=torch.long)
        position[active] = torch.arange(1, len(active) + 1)
        return unique[position[index]]


class QuantumCitationNet(CompactCitationNet):
    def __init__(self, g, graph, n_in):
        super().__init__(g, graph, n_in)
        del self.gru
        self.memory = quantum.QuantumMemoryCore(N_QUBITS, LAYERS)
        self.to_angles = nn.Linear(legal.HIDDEN, self.memory.angle_inputs)
        self.readout = nn.Linear(4 * N_QUBITS, legal.HIDDEN)

    def encode(self, history):
        angles = torch.pi * torch.tanh(self.to_angles(F.relu(self.inp(history))))
        real, imaginary = self.memory.initial_real(len(history))
        for step in range(history.shape[1]):
            gates = self.memory.gates(angles[:, step].reshape(-1, LAYERS, 2, N_QUBITS))
            real, imaginary = self.memory.step_real(real, imaginary, gates)
        return self.readout(self.memory.readout_real(real, imaginary))


def score_draw(g, model, scaler, draw, split_year):
    visible = ~draw['held']
    feats = CitationFeatures(g, visible, split_year)
    history = legal.yearly_inputs(g, visible, split_year)
    pos = draw['pos']
    u = np.r_[g.src[pos], g.src[pos]]
    v = np.r_[g.dst[pos], draw['neg_dst']]
    labels = np.r_[np.ones(len(pos)), np.zeros(len(pos))]
    kind = np.r_[g.is_cc[pos], g.is_cc[pos]]
    mean, scale = scaler
    with torch.no_grad():
        nodes = torch.from_numpy(np.unique(v))
        node_states = torch.zeros(g.N, legal.HIDDEN)
        for batch in nodes.split(4096):
            node_states[batch] = model.state(history, batch)
        scores = []
        for start in range(0, len(v), 200_000):
            sl = slice(start, start + 200_000)
            x = (feats.pairs(u[sl], v[sl]) - mean) / scale
            scores.append(model(torch.from_numpy(x), torch.from_numpy(g.court_type[u[sl]]),
                                torch.from_numpy(g.state[u[sl]]), torch.from_numpy(v[sl]), node_states).numpy())
    return legal.macro(kind, labels, np.concatenate(scores))


def run(args, destination):
    torch.set_num_threads(1)
    started = time.monotonic()
    def log(*values):
        print(args.model, args.cutoff, round(time.monotonic() - started, 1), *values, flush=True)

    legal.FEATURES = FEATURES
    legal.CitationNet = QuantumCitationNet if args.model == 'quantum' else CompactCitationNet
    legal.RANDOM_NEG = legal.HARD_NEG = TRAIN_NEGATIVES
    g = legal.Graph()
    split_year, test_cases, new = legal.split(g, args.cutoff)
    pseudo_year, visible, training, validation = legal.pseudo_task(g, ~test_cases, args.seed)
    log('training citations', int(training.sum()), 'validation citations', int(validation.sum()))
    feats = CitationFeatures(g, visible, pseudo_year)
    history = legal.yearly_inputs(g, visible, pseudo_year)
    model, scaler, picked, epochs = legal.train_model(
        g, feats, history, training, validation, True, 0., args.seed, log,
        epochs=args.epochs, patience=args.epochs,
    )
    rows = []
    for index, draw in enumerate(legal.draws(g, new, 42 + int(100 * args.cutoff), legal.DRAWS)):
        row = score_draw(g, model, scaler, draw, split_year)
        rows.append(dict(draw=index, held_out_citations=len(draw['pos']), **row))
        log('draw', index, row['macro_ap'], row['macro_auc'])
    fp.atomic_json(destination, dict(
        model=args.model, dataset='OLD201k', cutoff=args.cutoff, cutoff_year=float(split_year),
        seed=args.seed, pair_features=list(FEATURES), training_negatives_per_positive=TRAIN_NEGATIVES,
        max_epochs=args.epochs, best_validation=picked, epoch_history=epochs, test_draws=rows,
        qubits=N_QUBITS if args.model=='quantum' else None,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('classical', 'quantum'), required=True)
    parser.add_argument('--cutoff', choices=legal.CUTOFFS, type=float, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / f'{args.model}_cutoff{int(100 * args.cutoff)}_seed{args.seed}_epochs{args.epochs}.json'
    with destination.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not destination.exists():
            run(args, destination)


if __name__ == '__main__':
    main()
