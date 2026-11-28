"""Quick 20-feature classical and quantum partner-choice benchmarks on DyGLib event streams."""

import argparse
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from src import dyglib_benchmark as db, full_population as fp
from src import quantum_stream_partner as quantum, stream_partner as stream

TRAIN_BATCH = 1600
FEATURES = stream.FEATURES + (
    'u_recent_events', 'v_recent_events', 'u_recent_partners', 'v_recent_partners',
    'recent_common_neighbours', 'resource_allocation',
)
WEIGHT = {'UNtrade': .5, 'UNvote': 0., 'lastfm': 1., 'reddit': 0., 'wikipedia': 1.}


class CompactStreamState(stream.StreamState):
    """Historical stream features with three time slices of rolling neighbourhood statistics."""

    def __init__(self, data, scale, tau):
        super().__init__(data, scale, tau)
        self.window = 3 * scale
        self.queue = deque()
        self.recent_counts = {}
        self.recent_events = np.zeros(self.N, dtype=np.int64)
        self.recent_partners = np.zeros(self.N, dtype=np.int64)
        self.recent_adj = None if self.adj is None else np.zeros_like(self.adj)

    def update_recent(self, a, b, delta):
        self.recent_events[a] += delta
        if a != b:
            self.recent_events[b] += delta
        key = min(a, b) * self.N + max(a, b)
        before = self.recent_counts.get(key, 0)
        after = before + delta
        if after:
            self.recent_counts[key] = after
        else:
            del self.recent_counts[key]
        if bool(before) != bool(after):
            self.recent_partners[a] += delta
            if a != b:
                self.recent_partners[b] += delta
            if self.recent_adj is not None:
                self.recent_adj[a, b] = self.recent_adj[b, a] = bool(after)

    def until(self, src, dst, t, t0):
        start = self.added
        super().until(src, dst, t, t0)
        boundary = t0 - self.window
        while self.queue and self.queue[0][2] < boundary:
            a, b, _ = self.queue.popleft()
            self.update_recent(a, b, -1)
        start = max(start, int(np.searchsorted(t, boundary, 'left')))
        for a, b, timestamp in zip(src[start:self.added].tolist(), dst[start:self.added].tolist(),
                                   t[start:self.added].tolist()):
            self.update_recent(a, b, 1)
            self.queue.append((a, b, timestamp))

    def features(self, u, v, t):
        base = super().features(u, v, t)
        shared_recent = np.zeros(len(u))
        allocation = np.zeros(len(u))
        if self.adj is not None:
            weights = 1. / np.maximum(self.partners, 1.)
            # Bound temporary dense rows even when a training batch holds many negatives.
            for start in range(0, len(u), 2048):
                take = slice(start, start + 2048)
                a, b = u[take], v[take]
                shared_recent[take] = (self.recent_adj[a] & self.recent_adj[b]).sum(axis=1)
                allocation[take] = np.einsum('ij,j->i', self.adj[a] & self.adj[b], weights)
        extras = np.log1p(np.column_stack((
            self.recent_events[u], self.recent_events[v],
            self.recent_partners[u], self.recent_partners[v], shared_recent, allocation,
        ))).astype(np.float32)
        return np.column_stack((base, extras))


class BenchmarkData(db.Data):
    def batches(self, idx):
        size = TRAIN_BATCH if idx is self.train_idx else db.BATCH
        return [idx[i:i + size] for i in range(0, len(idx), size)]


def configure(dataset):
    # The evaluator shares the paper-protocol negatives. Only the feature caches are rebuilt.
    original = db.CACHE / dataset
    db.CACHE = db.CACHE.with_name('benchmarks_20_b1600')
    cache = db.CACHE / dataset
    cache.mkdir(parents=True, exist_ok=True)
    for path in original.glob('negatives_*.npz'):
        target = cache / path.name
        if not target.exists():
            target.symlink_to(path)
    stream.StreamState = CompactStreamState
    stream.FEATURES = FEATURES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=db.DATASETS, required=True)
    parser.add_argument('--model', choices=('classical', 'quantum'))
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.prepare and args.model is None:
        parser.error('--model is required for training')
    if args.epochs < 1:
        parser.error('epochs must be positive')

    torch.set_num_threads(1)
    started = time.monotonic()
    def log(*values):
        print(args.dataset, args.model or 'prepare', round(time.monotonic() - started, 1), *values, flush=True)

    configure(args.dataset)
    data = BenchmarkData(args.dataset)
    if args.prepare:
        stream.eval_cache(data, log)
        stream.train_cache(data, args.seed, log)
        return
    if args.model == 'quantum':
        stream.StreamPartnerNet = quantum.QuantumStreamNet
    result = stream.fit(data, args.seed, WEIGHT[args.dataset], True, args.epochs, args.epochs, log)
    result.update(dataset=args.dataset, model=args.model, seed=args.seed, epochs=args.epochs,
                  pair_features=list(FEATURES), historical_negative_weight=WEIGHT[args.dataset],
                  training_batch_size=TRAIN_BATCH, evaluation_batch_size=db.BATCH,
                  train_events=len(data.train_idx), validation_events=len(data.val_idx), test_events=len(data.test_idx),
                  validation_time=float(data.val_time), test_time=float(data.test_time),
                  simulator_device=os.environ.get('QUANTUM_DEVICE', 'cpu') if args.model == 'quantum' else None,
                  qubits=quantum.N_QUBITS if args.model == 'quantum' else None)
    folder = args.out / args.dataset
    folder.mkdir(parents=True, exist_ok=True)
    fp.atomic_json(folder / f'{args.model}_seed{args.seed}.json', result)
    log('test', result['test'])


if __name__ == '__main__':
    main()
