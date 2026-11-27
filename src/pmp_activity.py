"""Stage-1 company-activity models for the PMP trial.

Each model predicts whether a known company appears in at least one EU merger
case during year t, using only cases dated before 1 January t. The graph is the
company co-occurrence graph before the cutoff, with log(1 + shared cases) edge
weights. Variants:

- ``mlp``: feature-only neural network (no message passing).
- ``gnn``: one message-passing layer with a single neighbour transform.
- ``pmp``: Partitioning Message Passing adaptation (Zhuo et al., 2024). A
  neighbour's "label" is whether it had a case in the calendar year before the
  cutoff, which is known at prediction time. Active and inactive neighbours get
  separate transforms whose output is gated per target company.

This is a compact adaptation of the PMP idea for activity prediction, not a
reproduction of the paper's fraud-detection model.
"""
import argparse
import pickle
import time

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from src import full_population as fp

CACHE = fp.ROOT / 'data/processed/pmp_activity_cache'
SOURCE_CACHE = fp.ROOT / 'data/processed/any_pair_loss_cache/prepared.pkl'
VARIANTS = ('mlp', 'gnn', 'pmp')
FIRST_LABEL_YEAR, FIRST_CUTOFF, LAST_CUTOFF = 1996, 1998, 2025
SETTINGS = dict(hidden=32, epochs=40, learning_rate=.003, weight_decay=.001, dropout=.1)


def last_year_active(store_year):
    """1 if the company had a case in the calendar year before the cutoff."""
    return (store_year['X2'][:, 0] > 0).astype(np.float32)


def graph_parts(example, active_last):
    """Row-normalised neighbour operators, split by the neighbour's last-year activity."""
    n, keys = example['n'], example['linked']
    a, b = keys // n, keys % n
    w = np.log1p(example['frequency']).astype(np.float32)
    rows, cols, vals = np.r_[a, b], np.r_[b, a], np.r_[w, w]
    degree = np.bincount(rows, weights=vals, minlength=n).astype(np.float32)
    norm = vals / (1. + degree[rows])

    def operator(mask):
        keep = mask[cols] if mask is not None else np.ones(len(cols), dtype=bool)
        index = torch.from_numpy(np.vstack([rows[keep], cols[keep]]).astype(np.int64))
        return torch.sparse_coo_tensor(index, torch.from_numpy(norm[keep]), (n, n)).coalesce()

    active = active_last > 0
    return dict(all=operator(None), active=operator(active), inactive=operator(~active))


class ActivityNet(nn.Module):
    def __init__(self, width, variant, hidden=32, dropout=.1):
        super().__init__()
        self.variant = variant
        self.encode = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout))
        if variant == 'gnn':
            self.neighbour = nn.Linear(hidden, hidden, bias=False)
        elif variant == 'pmp':
            self.active = nn.Linear(hidden, hidden, bias=False)
            self.inactive = nn.Linear(hidden, hidden, bias=False)
            # Node-specific weights: W_c,i = W_c scaled by a gate computed from h_i.
            self.gate_active = nn.Linear(hidden, hidden)
            self.gate_inactive = nn.Linear(hidden, hidden)
        if variant != 'mlp':
            self.self_loop = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden * (1 if variant == 'mlp' else 2), 1)

    def forward(self, x, graph=None):
        h = self.encode(x)
        if self.variant == 'mlp':
            return self.head(h).squeeze(1)
        if self.variant == 'gnn':
            message = self.neighbour(torch.sparse.mm(graph['all'], h))
        else:
            message = (self.active(torch.sparse.mm(graph['active'], h))
                       * 2 * torch.sigmoid(self.gate_active(h))
                       + self.inactive(torch.sparse.mm(graph['inactive'], h))
                       * 2 * torch.sigmoid(self.gate_inactive(h)))
        z = F.relu(self.self_loop(h) + message)
        return self.head(torch.cat((h, z), dim=1)).squeeze(1)


def inputs(store, examples, years, vocab):
    from src import v4_experiment as v4

    return {y: v4.company_matrix(store, examples, y, vocab) for y in years}


def fit_cutoff(store, examples, graphs, cutoff, variant, seed, settings=SETTINGS):
    """Fit on label years FIRST_LABEL_YEAR..cutoff-1 and return raw logits for the cutoff year."""
    vocab = store[cutoff - 1]['cx']['vocab']
    years = list(range(FIRST_LABEL_YEAR, cutoff))
    matrices = inputs(store, examples, years + [cutoff], vocab)
    scaler = StandardScaler().fit(np.vstack([matrices[y] for y in years]))
    scale = np.where(scaler.scale_ > 0, scaler.scale_, 1.)
    tensor = {y: torch.from_numpy(((m - scaler.mean_) / scale).astype(np.float32)) for y, m in matrices.items()}
    labels = {y: torch.from_numpy(store[y]['y'].astype(np.float32)) for y in years}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ActivityNet(tensor[cutoff].shape[1], variant, settings['hidden'], settings['dropout'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'],
                                  weight_decay=settings['weight_decay'])
    total = sum(len(labels[y]) for y in years)
    for _ in range(settings['epochs']):
        model.train()
        for y in rng.permutation(years):
            optimizer.zero_grad(set_to_none=True)
            raw = model(tensor[y], graphs.get(y))
            # Weight each year by its share of company-years, as pooled LightGBM training does.
            loss = F.binary_cross_entropy_with_logits(raw, labels[y]) * len(labels[y]) / total * len(years)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(tensor[cutoff], graphs.get(cutoff)).numpy().astype(np.float64)


def prepare_inputs():
    """Copy only what stage 1 needs from the shared any-pair cache."""
    with SOURCE_CACHE.open('rb') as f:
        examples, _, store, _ = pickle.load(f)
    small_examples = {y: {k: examples[y][k] for k in ('n', 'linked', 'frequency', 'names')}
                      for y in range(FIRST_LABEL_YEAR, LAST_CUTOFF + 1)}
    small_store = {y: {'X2': store[y]['X2'], 'y': store[y]['y'], 'cx': store[y]['cx']}
                   for y in range(FIRST_LABEL_YEAR, LAST_CUTOFF + 1)}
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / 'stage1_inputs.pkl').open('wb') as f:
        pickle.dump((small_examples, small_store), f, protocol=5)


def rolling(variant, seed):
    with (CACHE / 'stage1_inputs.pkl').open('rb') as f:
        examples, store = pickle.load(f)
    graphs = {}
    if variant != 'mlp':
        graphs = {y: graph_parts(examples[y], last_year_active(store[y]))
                  for y in range(FIRST_LABEL_YEAR, LAST_CUTOFF + 1)}
    logits, started = {}, time.monotonic()
    for cutoff in range(FIRST_CUTOFF, LAST_CUTOFF + 1):
        logits[cutoff] = fit_cutoff(store, examples, graphs, cutoff, variant, seed)
        print(variant, seed, cutoff, round(time.monotonic() - started), flush=True)
    for year in range(1991, FIRST_CUTOFF):
        logits[year] = None  # filled with zeros by the trial, matching the LightGBM reference
    path = CACHE / f'logits_{variant}_seed{seed}.pkl'
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as f:
        pickle.dump(dict(logits=logits, settings=SETTINGS, variant=variant, seed=seed), f)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.prepare:
        prepare_inputs()
    else:
        rolling(args.variant, args.seed)


if __name__ == '__main__':
    main()
