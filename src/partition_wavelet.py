"""Train two historical-graph adaptations and matched controls. Run one forecast per process."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, diags
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from src import full_population as fp
from src.any_pair_loss_metrics import counts_at_levels
from src.any_pair_loss_trial import CACHE, SOURCE, training_keys

OUT = fp.ROOT / 'results/analysis/partition_wavelet'
MODELS = ('Feature-only Neural Network', 'Unpartitioned Message Passing Neural Network',
          'Partitioning Message Passing', 'Beta Wavelet Graph Neural Network')
WIDTH = 8


def lookup(keys, values, query):
    idx = np.searchsorted(keys, query)
    values_out = np.zeros(len(query), dtype=np.float32)
    inside = np.flatnonzero(idx < len(keys))
    match = inside[keys[idx[inside]] == query[inside]]
    values_out[match] = values[idx[match]]
    return values_out


def normalized(keys, n, symmetric=False):
    a, b = keys // n, keys % n
    m = csr_matrix((np.ones(2 * len(keys)), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    degree = np.maximum(1, np.asarray(m.sum(axis=1)).ravel())
    if symmetric:
        scale = diags(degree ** -.5)
        m = scale @ m @ scale
    else:
        m = diags(1 / degree) @ m
    m = m.tocsr()
    return torch.sparse_csr_tensor(m.indptr, m.indices, m.data.astype(np.float32), size=m.shape)


class Snapshot:
    def __init__(self, e, activity):
        self.e, self.logp = e, -np.logaddexp(0., -activity)
        self.x = torch.cat((e['x'], torch.tensor(activity[:, None] / 5, dtype=torch.float32)), dim=1)
        n, linked = e['n'], e['linked']
        a, b = e['adj'].coalesce().indices().numpy()
        recent = a[a < b] * n + b[a < b]
        self.recent = normalized(recent, n)
        self.older = normalized(np.setdiff1d(linked, recent), n)
        self.mean = normalized(linked, n)
        self.symmetric = normalized(linked, n, symmetric=True)
        self.tables = [(linked, np.log1p(e['frequency'])), (linked, np.log1p(e['pair_recency'])),
                       (e['cnkeys'], np.log1p(e['cnvalues']))]

    def pair_features(self, keys):
        return np.column_stack([lookup(k, v, keys) for k, v in self.tables])


class PairModel(nn.Module):
    def __init__(self, name, n_features):
        super().__init__()
        self.name = name
        self.input = nn.Linear(n_features, WIDTH)
        if name == MODELS[1]:
            self.aggregate = nn.Linear(WIDTH, WIDTH, bias=False)
        if name == MODELS[2]:
            self.channels = nn.ModuleList(nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(2))
            self.gate = nn.Linear(WIDTH, 2 * WIDTH)
        if name == MODELS[3]:
            self.bands = nn.Linear(3 * WIDTH, WIDTH)
        self.node_bias = nn.Linear(WIDTH, 1)
        self.interaction = nn.Parameter(torch.ones(WIDTH) / WIDTH)
        self.history = nn.Parameter(torch.zeros(3))

    def encode(self, s):
        h = F.relu(self.input(s.x))
        if self.name == MODELS[1]:
            return torch.tanh(h + self.aggregate(s.mean @ h))
        if self.name == MODELS[2]:
            recent, older = self.gate(h).sigmoid().chunk(2, dim=1)
            return torch.tanh(h + recent * self.channels[0](s.recent @ h)
                                + older * self.channels[1](s.older @ h))
        if self.name == MODELS[3]:
            # L = I - S. The three order-two beta kernels, up to a common constant.
            one = s.symmetric @ h
            two = s.symmetric @ one
            bands = [(h + 2 * one + two) / 4, (h - two) / 2, (h - 2 * one + two) / 4]
            return torch.tanh(self.bands(torch.cat(bands, dim=1)))
        return torch.tanh(h)

    def raw(self, h, a, b, pair):
        base = self.node_bias(h).flatten()
        return base[a] + base[b] + ((h[a] * self.interaction) * h[b]).sum(1) + pair @ self.history


def rows(s, active, seed):
    keys, y = training_keys(s.e, active, seed, 'activity')
    n = s.e['n']
    return (torch.from_numpy(keys // n), torch.from_numpy(keys % n),
            torch.from_numpy(s.pair_features(keys)), torch.from_numpy(y))


def train(name, snapshots, batches, cutoff, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PairModel(name, snapshots[1998].x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.008, weight_decay=.001)
    for _ in range(12):
        for year in rng.permutation(np.arange(1998, cutoff)):
            a, b, pair, y = batches[year]
            pos, neg = np.flatnonzero(y.numpy()), np.flatnonzero(y.numpy() == 0)
            take = np.r_[pos, rng.choice(neg, min(len(neg), 1536), replace=False)]
            if len(take):
                h = model.encode(snapshots[year])
                loss = F.binary_cross_entropy_with_logits(model.raw(h, a[take], b[take], pair[take]), y[take])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    return model.eval()


def ordinal(keys, n):
    a, b = keys // n, keys % n
    return a * (2 * n - a - 1) // 2 + b - a - 1


@torch.no_grad()
def score(model, s):
    e, n = s.e, s.e['n']
    h = model.encode(s)
    bias = model.node_bias(h).flatten().double().numpy()
    vectors = h.double().numpy()
    left = vectors * model.interaction.double().numpy()
    history = model.history.double().numpy()
    scores = np.empty(n * (n - 1) // 2, dtype=np.float64)
    for a in range(0, n, 64):
        end = min(n, a + 64)
        block = left[a:end] @ vectors[a:].T + bias[a:end, None] + bias[None, a:]
        for (keys, values), weight in zip(s.tables, history):
            lo, hi = np.searchsorted(keys, [a * n, end * n])
            k = keys[lo:hi]
            block[k // n - a, k % n - a] += values[lo:hi] * weight
        for i in range(a, end):
            start = i * (2 * n - i - 1) // 2
            raw = block[i-a, i+1-a:]
            scores[start:start+len(raw)] = s.logp[i] + s.logp[i+1:] - np.log1p(np.exp(-raw))
    assert np.isfinite(scores).all()
    probe = e['linked'][::19]
    raw = model.raw(h, probe // n, probe % n, torch.from_numpy(s.pair_features(probe))).numpy()
    expected = s.logp[probe // n] + s.logp[probe % n] - np.logaddexp(0., -raw)
    np.testing.assert_allclose(scores[ordinal(probe, n)], expected, atol=2e-5, rtol=1e-6)
    return scores


def evaluate(model, snapshot, cutoffs, target, seed, phase, folder):
    e = snapshot.e
    scores = score(model, snapshot)
    r_idx = ordinal(e['linked'], e['n'])
    repeats = scores[r_idx].copy()
    result = []
    for task in ('repeat', 'first_time'):
        keys = fp.positives(e, task)
        pscore = scores[ordinal(keys, e['n'])]
        pool = repeats if task == 'repeat' else scores
        if task == 'first_time':
            scores[r_idx] = -np.inf
        threshold = cutoffs.get(task)
        levels = fp.score_levels(pscore, threshold)
        counts = sum((counts_at_levels(pool[i:i+262144], levels)
                      for i in range(0, len(pool), 262144)), np.zeros(len(levels), dtype=np.int64))
        size = fp.candidate_count(e, task)
        curve = fp.ranking_curve(pscore, levels, counts, size)
        if task == 'repeat':
            truth = np.isin(e['linked'], keys)
            np.testing.assert_allclose(curve['average_precision'], average_precision_score(truth, repeats))
        if threshold is None:
            threshold = fp.best_threshold(curve)['threshold']
        i = curve['levels'].index(threshold)
        observed = int((pool >= threshold).sum())
        assert observed == counts[i] and np.count_nonzero(np.isfinite(pool)) == size
        result.append(dict(model=model.name, year=target, seed=seed, phase=phase, task=task,
                           threshold=threshold, candidates=size, positives=len(keys),
                           average_precision=curve['average_precision'],
                           **fp.confusion_metrics(curve['true_positive'][i], observed, len(keys), size)))
        fp.atomic_json(folder / f'{phase}_{seed}_{model.name}_{task}_curve.json', curve)
    return result


def run(year):
    folder = OUT / str(year)
    folder.mkdir(exist_ok=True, parents=True)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == json.loads((CACHE / 'source.json').read_text())['sha256']
    with (CACHE / 'prepared.pkl').open('rb') as f:
        examples, extras, store, activity = pickle.load(f)
    del extras
    snapshots = {t: Snapshot(examples[t], activity[t]) for t in range(1998, year + 1)}
    torch.set_num_threads(1)
    metrics, thresholds = [], {}
    for seed in (42, 43, 44):
        batches = {t: rows(s, store[t]['y'], seed * 10000 + t) for t, s in snapshots.items() if t < year}
        for phase in (('validation', 'test') if seed == 42 else ('test',)):
            target = year - int(phase == 'validation')
            for name in MODELS:
                model = train(name, snapshots, batches, target, seed)
                path = folder / f'{phase}_{seed}_{name}.pt'
                torch.save(model.state_dict(), path)
                model.load_state_dict(torch.load(path, weights_only=True))
                result = evaluate(model, snapshots[target], thresholds.get(name, {}), target, seed, phase, folder)
                if phase == 'validation':
                    thresholds[name] = {row['task']: row['threshold'] for row in result}
                metrics.extend(result)
                pd.DataFrame(metrics).to_csv(folder / 'metrics.csv', index=False)
                print(year, phase, seed, name, [round(x['average_precision'], 7) for x in result], flush=True)
            if phase == 'validation':
                fp.atomic_json(folder / 'thresholds.json', thresholds)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('year', type=int, choices=(2015, 2020, 2025))
    with threadpool_limits(limits=1):
        run(parser.parse_args().year)
