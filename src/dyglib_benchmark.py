"""DyGLib link-prediction protocol (Yu et al. 2023) on the public temporal-graph benchmarks.

Implements, from the DyGLib paper and code description (results/analysis/benchmarks/PROTOCOL.md):

- loading of the processed benchmark files (Zenodo 7213796) in data/benchmarks/<name>/extracted/<name>/;
- the chronological split (70% / 85% time quantiles) with 10% new nodes removed from training (random.seed(2020));
- DyGLib's NegativeEdgeSampler for random, historical and inductive negatives, with its seeds, so every model is
  scored against identical negatives (cached under data/processed/benchmarks/);
- per-batch average precision and ROC-AUC averaged over batches of 200;
- EdgeBank (Poursafaei et al. 2022) in its four memory modes, as a check that the protocol reproduces the published
  numbers exactly (EdgeBank has no training, so any gap is a protocol difference).

Run: uv run --extra temporal python -m src.dyglib_benchmark --dataset wikipedia
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'data/benchmarks'
CACHE = ROOT / 'data/processed/benchmarks'
OUT = ROOT / 'results/analysis/benchmarks'
DATASETS = ('wikipedia', 'reddit', 'lastfm', 'UNtrade', 'UNvote')
LABEL = {'wikipedia': 'Wikipedia', 'reddit': 'Reddit', 'lastfm': 'LastFM', 'UNtrade': 'UN Trade', 'UNvote': 'UN Vote'}
STRATEGIES = ('random', 'historical', 'inductive')
BATCH = 200
VAL_RATIO = TEST_RATIO = .15
SEED = {'val': 0, 'test': 2}  # DyGLib evaluation sampler seeds

# DyGLib Table 1 (transductive average precision x100) and Table 12 (ROC-AUC x100, random negatives).
PUBLISHED_AP = {
    'tgn': {'random': (98.45, 98.63, 77.07, 65.03, 65.72), 'historical': (86.86, 81.22, 76.87, 58.44, 69.37),
            'inductive': (85.62, 88.10, 65.95, 61.04, 67.63)},
    'dygformer': {'random': (99.03, 99.22, 93.00, 66.46, 55.55), 'historical': (82.23, 81.57, 81.57, 64.41, 60.84),
                  'inductive': (78.29, 91.11, 73.97, 55.79, 51.91)},
    'edgebank': {'random': (90.37, 94.86, 79.29, 60.41, 58.49), 'historical': (73.35, 73.59, 73.03, 81.32, 84.89),
                 'inductive': (80.63, 85.48, 75.49, 72.97, 66.30)},
}
PUBLISHED_AUC_RANDOM = {'tgn': (98.37, 98.60, 78.47, 69.10, 69.71), 'dygformer': (98.91, 99.15, 93.05, 70.20, 57.12),
                        'edgebank': (90.78, 95.37, 83.77, 66.75, 62.97)}
# EdgeBank memory mode DyGLib reports per dataset and negative type (load_link_prediction_best_configs).
EDGEBANK_REPORTED = {
    'random': {'wikipedia': 'unlimited', 'reddit': 'unlimited', 'lastfm': 'window_fixed', 'UNtrade': 'window_repeat',
               'UNvote': 'window_repeat'},
    'historical': {'wikipedia': 'repeat_threshold', 'reddit': 'repeat_threshold', 'lastfm': 'window_repeat',
                   'UNtrade': 'window_repeat', 'UNvote': 'window_repeat'},
    'inductive': {'wikipedia': 'repeat_threshold', 'reddit': 'repeat_threshold', 'lastfm': 'repeat_threshold',
                  'UNtrade': 'repeat_threshold', 'UNvote': 'window_repeat'},
}


def published(table, model, name):
    return table[model][DATASETS.index(name)] if isinstance(table[model], tuple) else None


class Data:
    """One benchmark: event arrays in time order, features, and the DyGLib split."""

    def __init__(self, name):
        folder = BENCH / name / 'extracted' / name
        df = pd.read_csv(folder / f'ml_{name}.csv')
        self.name = name
        self.src = df.u.values.astype(np.int64)
        self.dst = df.i.values.astype(np.int64)
        self.t = df.ts.values.astype(np.float64)
        self.eid = df.idx.values.astype(np.int64)
        if np.any(np.diff(self.t) < 0):
            raise ValueError('events are not in time order')
        edge = np.load(folder / f'ml_{name}.npy').astype(np.float32)
        node = np.load(folder / f'ml_{name}_node.npy').astype(np.float32)
        # DyGLib pads both to 172 columns with zeros; zero columns add nothing, so all-zero matrices are kept at width 0.
        self.edge_feat = edge if edge.any() else np.zeros((len(edge), 0), np.float32)
        self.node_feat = node if node.any() else np.zeros((len(node), 0), np.float32)
        self.num_nodes = len(node)
        self.bipartite = not (set(self.src.tolist()) & set(self.dst.tolist()))
        self._split()

    def _split(self):
        src, dst, t = self.src, self.dst, self.t
        self.val_time, self.test_time = np.quantile(t, [1 - VAL_RATIO - TEST_RATIO, 1 - TEST_RATIO])
        random.seed(2020)  # DyGLib: "the setting of seed follows previous works"
        node_set = set(src) | set(dst)
        test_nodes = set(src[t > self.val_time]).union(set(dst[t > self.val_time]))
        # DyGLib passes a set to random.sample; Python < 3.11 converted it with tuple(), which is reproduced here.
        new_test = set(random.sample(tuple(test_nodes), int(.1 * len(node_set))))
        new_src = np.fromiter((x in new_test for x in src), bool, len(src))
        new_dst = np.fromiter((x in new_test for x in dst), bool, len(dst))
        self.train_mask = (t <= self.val_time) & ~new_src & ~new_dst
        train_nodes = set(src[self.train_mask]) | set(dst[self.train_mask])
        assert not train_nodes & new_test
        self.new_node_set = node_set - train_nodes
        self.val_mask = (t > self.val_time) & (t <= self.test_time)
        self.test_mask = t > self.test_time
        idx = np.arange(len(t))
        self.train_idx, self.val_idx, self.test_idx = idx[self.train_mask], idx[self.val_mask], idx[self.test_mask]
        self.last_train_time = t[self.train_idx[-1]]
        self.last_val_time = t[self.val_idx[-1]]

    def batches(self, idx):
        return [idx[i:i + BATCH] for i in range(0, len(idx), BATCH)]


class NegativeSampler:
    """DyGLib's NegativeEdgeSampler (random / historical / inductive), reproduced with the same seeds and set logic.

    Historical edges up to a batch start form a prefix of the time-ordered events, so the set is grown incrementally
    by inserting the same edges in the same order as DyGLib's from-scratch construction (identical set layout, hence
    identical sampling).
    """

    def __init__(self, src, dst, t=None, last_observed_time=None, strategy='random', seed=None):
        self.src, self.dst, self.t, self.strategy, self.seed = src, dst, t, strategy, seed
        self.unique_src, self.unique_dst = np.unique(src), np.unique(dst)
        self._possible = None
        if strategy != 'random':
            self.earliest = float(np.min(np.unique(t)))
            if strategy == 'inductive':
                self.observed = self.edges_between(self.earliest, last_observed_time)
            self._hist, self._hist_n = set(), 0
        self.reset()

    def reset(self):
        self.rs = np.random.RandomState(self.seed) if self.seed is not None else np.random
        if self.strategy != 'random':
            self._hist, self._hist_n = set(), 0

    def edges_between(self, start, end):
        lo, hi = np.searchsorted(self.t, start, 'left'), np.searchsorted(self.t, end, 'right')
        return set(zip(self.src[lo:hi], self.dst[lo:hi]))

    def history_until(self, end):
        """Edges with earliest <= t <= end (a prefix), grown incrementally."""
        hi = int(np.searchsorted(self.t, end, 'right'))
        if hi < self._hist_n:
            raise ValueError('batches must arrive in time order')
        self._hist.update(zip(self.src[self._hist_n:hi], self.dst[self._hist_n:hi]))
        self._hist_n = hi
        return self._hist

    def possible_edges(self):
        if self._possible is None:
            self._possible = set((s, d) for s in self.unique_src for d in self.unique_dst)
        return self._possible

    def random_sample(self, size):
        s = self.rs.randint(0, len(self.unique_src), size)
        d = self.rs.randint(0, len(self.unique_dst), size)
        return self.unique_src[s], self.unique_dst[d]

    def random_with_collision_check(self, size, bsrc, bdst):
        candidates = list(self.possible_edges() - set(zip(bsrc, bdst)))
        assert candidates
        pick = self.rs.choice(len(candidates), size=size, replace=len(candidates) < size)
        return np.array([candidates[i][0] for i in pick]), np.array([candidates[i][1] for i in pick])

    def sample(self, size, bsrc, bdst, start, end):
        if self.strategy == 'random':
            return self.random_sample(size)
        history = self.history_until(start)
        current = self.edges_between(start, end)
        pool = (history - self.observed - current) if self.strategy == 'inductive' else (history - current)
        ps = np.array([e[0] for e in pool])
        pd_ = np.array([e[1] for e in pool])
        if size > len(pool):
            rs, rd = self.random_with_collision_check(size - len(pool), bsrc, bdst)
            ns, nd = np.concatenate([rs, ps]), np.concatenate([rd, pd_])
        else:
            pick = self.rs.choice(len(pool), size=size, replace=False)
            ns, nd = ps[pick], pd_[pick]
        return ns.astype(np.int64), nd.astype(np.int64)


def negatives(data, split, strategy):
    """Cached negatives (src, dst) aligned with every event of the validation or test split."""
    path = CACHE / data.name / f'negatives_{split}_{strategy}.npz'
    if path.exists():
        z = np.load(path)
        return z['src'], z['dst']
    # Inductive negatives are pairs not observed before: for validation, before the end of training; for test,
    # before the end of validation (checked against DyGLib's published EdgeBank scores: 73.00 vs 72.97 on UN Trade).
    observed_until = data.last_train_time if split == 'val' else data.last_val_time
    sampler = NegativeSampler(data.src, data.dst, data.t, observed_until, strategy, SEED[split])
    idx = np.flatnonzero(data.val_mask if split == 'val' else data.test_mask)  # full split, even in smoke tests
    out_s, out_d = np.empty(len(idx), np.int64), np.empty(len(idx), np.int64)
    pos = 0
    for b in data.batches(idx):
        bs, bd, bt = data.src[b], data.dst[b], data.t[b]
        ns, nd = sampler.sample(len(b), bs, bd, bt[0], bt[-1])
        out_s[pos:pos + len(b)] = bs if strategy == 'random' else ns
        out_d[pos:pos + len(b)] = nd
        pos += len(b)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{time.time_ns()}.tmp.npz')
    np.savez(tmp, src=out_s, dst=out_d)
    tmp.replace(path)  # atomic: parallel runs never read a half-written file
    return out_s, out_d


def batch_metrics(pos, neg, sizes):
    """Mean over batches of per-batch average precision and ROC-AUC (DyGLib), x100."""
    ap, auc, at = [], [], 0
    for n in sizes:
        p, q = pos[at:at + n], neg[at:at + n]
        y = np.r_[np.ones(n), np.zeros(n)]
        s = np.r_[p, q]
        ap.append(average_precision_score(y, s))
        auc.append(roc_auc_score(y, s))
        at += n
    return dict(ap=100 * float(np.mean(ap)), auc=100 * float(np.mean(auc)))


# ----------------------------------------------------------------------------- EdgeBank

class EdgeBank:
    """EdgeBank memory over train + validation + earlier test events (DyGLib evaluate_edge_bank_link_prediction).

    Modes: unlimited; window_fixed (last 15% of history time quantile); window_repeat (window = mean repeat gap,
    summed over repeated edges and divided by all distinct edges); repeat_threshold (edges seen at least the mean
    number of times). DyGLib's train data excludes the new-node edges, which is reproduced.
    """

    def __init__(self, data, mode):
        self.mode = mode
        hist = np.r_[data.train_idx, data.val_idx]
        self.src, self.dst, self.t = data.src[hist], data.dst[hist], data.t[hist]
        self.count, self.first, self.last = {}, {}, {}
        self.repeat_sum = 0.
        self.add(self.src, self.dst, self.t)

    def add(self, src, dst, t):
        count, first, last = self.count, self.first, self.last
        for e in zip(src.tolist(), dst.tolist(), t.tolist()):
            k, ti = (e[0], e[1]), e[2]
            c = count.get(k, 0)
            if c > 1:
                self.repeat_sum -= (last[k] - first[k]) / (c - 1)
            if c == 0:
                first[k] = ti
            last[k] = ti
            count[k] = c + 1
            if c + 1 > 1:
                self.repeat_sum += (last[k] - first[k]) / c

    def extend(self, src, dst, t):
        self.src, self.dst, self.t = np.r_[self.src, src], np.r_[self.dst, dst], np.r_[self.t, t]
        self.add(src, dst, t)

    def memory(self):
        if self.mode == 'unlimited':
            return self.count
        if self.mode == 'repeat_threshold':
            threshold = len(self.t) / len(self.count)
            return {k for k, c in self.count.items() if c >= threshold}
        end = self.t[-1]
        if self.mode == 'window_fixed':
            start = np.quantile(self.t, 1 - TEST_RATIO)
        else:
            start = end - self.repeat_sum / len(self.count)
        lo = np.searchsorted(self.t, start, 'left')
        return set(zip(self.src[lo:].tolist(), self.dst[lo:].tolist()))

    def predict(self, memory, src, dst):
        return np.fromiter(((s, d) in memory for s, d in zip(src.tolist(), dst.tolist())), float, len(src))


def run_edgebank(data, log=print):
    rows = []
    batches = data.batches(data.test_idx)
    sizes = [len(b) for b in batches]
    negs = {s: negatives(data, 'test', s) for s in STRATEGIES}
    for mode in ('unlimited', 'window_fixed', 'window_repeat', 'repeat_threshold'):
        bank = EdgeBank(data, mode)
        pos = {s: [] for s in STRATEGIES}
        neg = {s: [] for s in STRATEGIES}
        at = 0
        for b in batches:
            memory = bank.memory()
            p = bank.predict(memory, data.src[b], data.dst[b])
            for s in STRATEGIES:
                ns, nd = negs[s]
                pos[s].append(p)
                neg[s].append(bank.predict(memory, ns[at:at + len(b)], nd[at:at + len(b)]))
            bank.extend(data.src[b], data.dst[b], data.t[b])
            at += len(b)
        for s in STRATEGIES:
            m = batch_metrics(np.concatenate(pos[s]), np.concatenate(neg[s]), sizes)
            reported = EDGEBANK_REPORTED[s][data.name] == mode
            rows.append(dict(dataset=data.name, model='edgebank', setting=mode, negatives=s, seed=-1, **m,
                             published_ap=published(PUBLISHED_AP['edgebank'], s, data.name) if reported else None,
                             published_auc=(published(PUBLISHED_AUC_RANDOM, 'edgebank', data.name)
                                            if reported and s == 'random' else None),
                             reported_by_dyglib=reported))
        log(data.name, mode, {r['negatives']: round(r['ap'], 2) for r in rows[-3:]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    log = lambda *a: print(*a, round(time.monotonic() - started), flush=True)
    data = Data(args.dataset)
    log(args.dataset, 'events', len(data.t), 'train/val/test', len(data.train_idx), len(data.val_idx),
        len(data.test_idx), 'new nodes', len(data.new_node_set))
    for split in ('val', 'test'):
        for s in STRATEGIES:
            negatives(data, split, s)
            log('negatives', split, s)
    rows = run_edgebank(data, log)
    folder = OUT / args.dataset
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'edgebank.json').write_text(json.dumps(rows, indent=1))
    log('done')


if __name__ == '__main__':
    main()
