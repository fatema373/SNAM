"""Partner-Choice Temporal Graph Neural Network, event-stream version, on the public benchmarks (DyGLib protocol).

The EU merger model carried over to event streams (results/analysis/benchmarks/PROTOCOL.md):

    score(u, v) = log p(u) + log p(v) + fit(u, v)

- p: activity (popularity) head on the node's temporal graph state and its stream statistics.
- fit: pair network on 14 pair features (computed from events before the batch only) and the two graph states.
- Temporal graph encoder: the time line is cut into 100 equal-time slices; each slice's interaction graph is
  encoded with one graph layer and a GRU carries node states over the last 10 completed slices.
- Training: partner choice (listwise softmax of the true destination against 10 random destinations), an activity
  loss, and the historical-negative penalty softplus(s(historical pair) - s(true pair)) with weight 0, 0.5 or 1.
- Matched control (--control): the same model without the graph encoder.
- Visibility: pair features use only events with a strictly earlier time stamp than the batch start, the same view
  DyGFormer's neighbour sampler has. (Decided after a two-epoch smoke run on UN Trade scored far above every paper
  method: in yearly data, events earlier in the same year would otherwise reveal which pairs already traded that
  year. This choice can only lower our scores.)

Pair features are computed once per dataset (evaluation pass over all events, deterministic) and once per seed
(training pass over training events with that seed's sampled negatives), and cached under data/processed/benchmarks.

Run: uv run --extra temporal python -m src.stream_partner --dataset wikipedia --seed 0 --hard 1
"""
import argparse
import json
import math
import time
import warnings

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from src import dyglib_benchmark as db

warnings.filterwarnings('ignore', message='Sparse invariant checks')

SLICES, WINDOW, HIDDEN, RANDOM_NEG, HIST_NEG = 100, 10, 32, 10, 200
LR, WEIGHT_DECAY = 1e-3, 1e-3
FEATURES = ('pair_count_uv', 'pair_count_vu', 'pair_never', 'pair_log_gap', 'pair_decayed',
            'u_events', 'u_partners', 'u_log_gap', 'u_decayed', 'v_events', 'v_partners', 'v_log_gap', 'v_decayed',
            'common_neighbours')
U_COLS, V_COLS = slice(5, 9), slice(9, 13)


class StreamState:
    """Counts, last times and time-decayed counts for directed pairs and nodes, from events seen so far."""

    def until(self, src, dst, t, t0):
        """Add the not-yet-added events of (src, dst, t), a time-ordered sequence, whose time is < t0."""
        hi = int(np.searchsorted(t, t0, 'left'))
        if hi > self.added:
            self.add(src[self.added:hi], dst[self.added:hi], t[self.added:hi])
            self.added = hi

    def __init__(self, data, scale, tau):
        self.added = 0
        self.N, self.scale, self.tau = data.num_nodes, scale, tau
        self.slot, cap = {}, 1 << 16
        self.cnt, self.last, self.dec = np.zeros(cap), np.zeros(cap), np.zeros(cap)
        N = self.N
        self.deg, self.partners = np.zeros(N), np.zeros(N)
        self.nlast, self.ndec = np.full(N, np.nan), np.zeros(N)
        self.adj = None if data.bipartite else np.zeros((N, N), bool)
        self.span = (data.t[-1] - data.t[0]) / scale + 1

    def add(self, src, dst, t):
        slot, N, tau = self.slot, self.N, self.tau
        cnt, last, dec, deg, partners, nlast, ndec = (self.cnt, self.last, self.dec, self.deg, self.partners,
                                                      self.nlast, self.ndec)
        for s, d, ti in zip(src.tolist(), dst.tolist(), t.tolist()):
            key = s * N + d
            j = slot.get(key)
            if j is None:
                j = len(slot)
                if j >= len(cnt):
                    self.cnt, self.last, self.dec = (np.r_[a, np.zeros(len(a))] for a in (cnt, last, dec))
                    cnt, last, dec = self.cnt, self.last, self.dec
                slot[key] = j
                if d * N + s not in slot:
                    partners[s] += 1
                    partners[d] += s != d
                dec[j] = 1.
            else:
                dec[j] = dec[j] * math.exp(-(ti - last[j]) / tau) + 1
            cnt[j] += 1
            last[j] = ti
            for x in (s, d) if s != d else (s,):
                deg[x] += 1
                ndec[x] = 1. if np.isnan(nlast[x]) else ndec[x] * math.exp(-(ti - nlast[x]) / tau) + 1
                nlast[x] = ti
            if self.adj is not None:
                self.adj[s, d] = self.adj[d, s] = True

    def features(self, u, v, t):
        N, scale, tau = self.N, self.scale, self.tau
        get = self.slot.get
        j1 = np.fromiter((get(k, -1) for k in (u * N + v).tolist()), np.int64, len(u))
        j2 = np.fromiter((get(k, -1) for k in (v * N + u).tolist()), np.int64, len(u))
        h1, h2 = j1 >= 0, j2 >= 0
        c1, c2 = np.where(h1, self.cnt[j1], 0.), np.where(h2, self.cnt[j2], 0.)
        l1, l2 = np.where(h1, self.last[j1], -np.inf), np.where(h2, self.last[j2], -np.inf)
        never = ~(h1 | h2)
        gap = np.where(never, self.span, (t - np.maximum(l1, l2)) / scale)
        d1 = np.where(h1, self.dec[j1] * np.exp(-(t - np.where(h1, l1, t)) / tau), 0.)
        d2 = np.where(h2, self.dec[j2] * np.exp(-(t - np.where(h2, l2, t)) / tau), 0.)

        def node(x):
            seen = ~np.isnan(self.nlast[x])
            g = np.where(seen, (t - np.nan_to_num(self.nlast[x])) / scale, self.span)
            a = np.where(seen, self.ndec[x] * np.exp(-(t - np.nan_to_num(self.nlast[x])) / tau), 0.)
            return [np.log1p(self.deg[x]), np.log1p(self.partners[x]), np.log1p(np.maximum(g, 0)), np.log1p(a)]

        cn = (self.adj[u] & self.adj[v]).sum(1) if self.adj is not None else np.zeros(len(u))
        cols = [np.log1p(c1), np.log1p(c2), never.astype(float), np.log1p(np.maximum(gap, 0)), np.log1p(d1 + d2),
                *node(u), *node(v), np.log1p(cn)]
        return np.stack(cols, 1).astype(np.float32)


def save(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{time.time_ns()}.tmp.npz')
    np.savez(tmp, **arrays)
    tmp.replace(path)


def timing(data):
    width = (data.t[-1] - data.t[0]) / SLICES
    return width, 5 * width  # time unit for gaps, decay constant


def slice_of(data, t):
    width, _ = timing(data)
    return np.minimum(((np.asarray(t) - data.t[0]) / max(width, 1e-12)).astype(np.int64), SLICES - 1)


def eval_cache(data, log=print):
    """Pair features for every validation/test positive and every cached negative (all three types)."""
    path = db.CACHE / data.name / 'partner_eval.npz'
    if path.exists():
        return dict(np.load(path))
    scale, tau = timing(data)
    state = StreamState(data, scale, tau)  # history = every event (as DyGLib's full neighbour sampler)
    out = {}
    for split in ('val', 'test'):
        idx = np.flatnonzero(data.val_mask if split == 'val' else data.test_mask)
        negs = {s: db.negatives(data, split, s) for s in db.STRATEGIES}
        X = {k: [] for k in ('pos',) + db.STRATEGIES}
        at = 0
        for b in data.batches(idx):
            n, t0 = len(b), data.t[b][0]
            state.until(data.src, data.dst, data.t, t0)
            X['pos'].append(state.features(data.src[b], data.dst[b], t0))
            for s in db.STRATEGIES:
                X[s].append(state.features(negs[s][0][at:at + n], negs[s][1][at:at + n], t0))
            at += n
        for k, v in X.items():
            out[f'{split}_{k}'] = np.concatenate(v)
        log('eval features', split)
    save(path, out)
    return out


def train_cache(data, seed, log=print):
    """Per training batch: positives, 10 random destinations each, and up to 200 historical negative pairs."""
    path = db.CACHE / data.name / f'partner_train_seed{seed}.npz'
    if path.exists():
        return dict(np.load(path))
    scale, tau = timing(data)
    state = StreamState(data, scale, tau)
    rng = np.random.RandomState(1000 + seed)
    unique_dst = np.unique(data.dst[data.train_idx])
    ts, td, tt = data.src[data.train_idx], data.dst[data.train_idx], data.t[data.train_idx]
    pos, rand, rand_dst, hist, hist_uv, hist_batch = [], [], [], [], [], []
    seen_keys, seen_u, seen_v = {}, [], []
    for bi, b in enumerate(data.batches(data.train_idx)):
        n, t0 = len(b), data.t[b][0]
        u, v = data.src[b], data.dst[b]
        state.until(ts, td, tt, t0)
        pos.append(state.features(u, v, t0))
        rd = unique_dst[rng.randint(0, len(unique_dst), (n, RANDOM_NEG))]
        rand.append(state.features(np.repeat(u, RANDOM_NEG), rd.ravel(), t0).reshape(n, RANDOM_NEG, -1))
        rand_dst.append(rd)
        if seen_u:
            current = set((u * data.num_nodes + v).tolist())
            pick = rng.randint(0, len(seen_u), 2 * HIST_NEG)
            hu, hv = np.asarray(seen_u)[pick], np.asarray(seen_v)[pick]
            keep = np.fromiter((k not in current for k in (hu * data.num_nodes + hv).tolist()), bool, len(hu))
            hu, hv = hu[keep][:HIST_NEG], hv[keep][:HIST_NEG]
            hist.append(state.features(hu, hv, t0))
            hist_uv.append(np.stack([hu, hv], 1))
            hist_batch.append(np.full(len(hu), bi))
        for k, a, c in zip((u * data.num_nodes + v).tolist(), u.tolist(), v.tolist()):
            if k not in seen_keys:
                seen_keys[k] = len(seen_u)
                seen_u.append(a)
                seen_v.append(c)
    out = dict(pos=np.concatenate(pos), rand=np.concatenate(rand), rand_dst=np.concatenate(rand_dst),
               hist=np.concatenate(hist), hist_uv=np.concatenate(hist_uv), hist_batch=np.concatenate(hist_batch))
    save(path, out)
    log('train features', seed)
    return out


def edge_inputs(data):
    """Signed log, then standardised with training-event statistics (our preprocessing, not the papers')."""
    x = data.edge_feat
    if x.shape[1] == 0:
        return x
    x = np.sign(x) * np.log1p(np.abs(x))
    tr = x[data.eid[data.train_idx]]
    return ((x - tr.mean(0)) / (tr.std(0) + 1e-6)).astype(np.float32)


def slice_graphs(data, idx, edge_x):
    """Per slice: active nodes, their inputs (log events, log partners, mean edge inputs), mean-adjacency."""
    N = data.num_nodes
    s_of = slice_of(data, data.t[idx])
    graphs = []
    for s in range(SLICES):
        e = idx[s_of == s]
        if not len(e):
            graphs.append(None)
            continue
        src, dst = data.src[e], data.dst[e]
        events_idx = np.arange(len(e))
        inc = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[src, dst], np.r_[events_idx, events_idx])), shape=(N, len(e)))
        events = np.asarray(inc.sum(1)).ravel()
        active = np.flatnonzero(events)
        adj = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[src, dst], np.r_[dst, src])), shape=(N, N))
        partners = np.asarray((adj > 0).sum(1)).ravel()
        cols = [np.log1p(events[active])[:, None], np.log1p(partners[active])[:, None]]
        if edge_x.shape[1]:
            cols.append((inc[active] @ edge_x[data.eid[e]]) / events[active][:, None])
        x = torch.from_numpy(np.hstack(cols).astype(np.float32))
        norm = sp.diags(1 / np.maximum(np.asarray(adj.sum(1)).ravel(), 1)) @ adj
        coo = norm.tocoo()
        A = torch.sparse_coo_tensor(np.vstack([coo.row, coo.col]), coo.data.astype(np.float32), (N, N)).coalesce()
        graphs.append(dict(active=torch.from_numpy(active), x=x, A=A))
    return graphs


class StreamPartnerNet(nn.Module):
    def __init__(self, N, edge_dim, graph):
        super().__init__()
        self.N, self.graph = N, graph
        if graph:
            self.inp = nn.Linear(2 + edge_dim, HIDDEN)
            self.nb = nn.Linear(HIDDEN, HIDDEN)
            self.gru = nn.GRUCell(HIDDEN, HIDDEN)
        extra = 2 * HIDDEN if graph else 0
        self.fit = nn.Sequential(nn.Linear(len(FEATURES) + extra, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
        self.activity = nn.Sequential(nn.Linear(4 + (HIDDEN if graph else 0), HIDDEN), nn.ReLU(),
                                      nn.Linear(HIDDEN, 1))

    def encode(self, graphs, k):
        if not self.graph:
            return None
        h = torch.zeros(self.N, HIDDEN)
        for s in range(max(0, k - WINDOW), k):
            g = graphs[s]
            z = torch.zeros(self.N, HIDDEN)
            if g is not None:
                z = z.index_copy(0, g['active'], F.relu(self.inp(g['x'])))
                m = F.relu(z + self.nb(torch.sparse.mm(g['A'], z)))
            else:
                m = z
            h = self.gru(m, h)
        return h

    def act(self, h, nodes, node_x):
        x = node_x if h is None else torch.cat([node_x, h[nodes]], -1)
        return F.logsigmoid(self.activity(x).squeeze(-1))

    def score(self, h, u, v, X):
        """X: standardised pair features (raw node columns are inside X before scaling: passed separately)."""
        x = X['z']
        if h is not None:
            hu, hv = h[u], h[v]
            x = torch.cat([x, hu * hv, (hu - hv).abs()], -1)
        return self.act(h, u, X['u']) + self.act(h, v, X['v']) + self.fit(x).squeeze(-1)


class Scaler:
    def __init__(self, X):
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6

    def __call__(self, X):
        X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        z = (X - torch.from_numpy(self.mean)) / torch.from_numpy(self.std)
        return dict(z=z, u=z[..., U_COLS], v=z[..., V_COLS])


def score_split(model, data, split, ev, graphs, scaler):
    idx = np.flatnonzero(data.val_mask if split == 'val' else data.test_mask)
    negs = {s: db.negatives(data, split, s) for s in db.STRATEGIES}
    starts = np.array([b[0] for b in data.batches(idx)])
    k_batch = slice_of(data, data.t[starts])
    pos_score, neg_score = np.empty(len(idx)), {s: np.empty(len(idx)) for s in db.STRATEGIES}
    sizes = [len(b) for b in data.batches(idx)]
    bounds = np.r_[0, np.cumsum(sizes)]
    model.eval()
    with torch.no_grad():
        for k in np.unique(k_batch):
            h = model.encode(graphs, int(k))
            rows = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in np.flatnonzero(k_batch == k)])
            ev_idx = idx[rows]
            u, v = torch.from_numpy(data.src[ev_idx]), torch.from_numpy(data.dst[ev_idx])
            pos_score[rows] = model.score(h, u, v, scaler(ev[f'{split}_pos'][rows])).numpy()
            for s in db.STRATEGIES:
                nu, nv = torch.from_numpy(negs[s][0][rows]), torch.from_numpy(negs[s][1][rows])
                neg_score[s][rows] = model.score(h, nu, nv, scaler(ev[f'{split}_{s}'][rows])).numpy()
    return {s: db.batch_metrics(pos_score, neg_score[s], sizes) for s in db.STRATEGIES}


def fit(data, seed, hard, graph, epochs, patience, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, ev = train_cache(data, seed, log), eval_cache(data, log)
    edge_x = edge_inputs(data)
    train_graphs = slice_graphs(data, data.train_idx, edge_x) if graph else None
    full_graphs = slice_graphs(data, np.arange(len(data.t)), edge_x) if graph else None
    scaler = Scaler(tr['pos'])
    model = StreamPartnerNet(data.num_nodes, edge_x.shape[1], graph)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    batches = data.batches(data.train_idx)
    bounds = np.r_[0, np.cumsum([len(b) for b in batches])]
    k_batch = slice_of(data, data.t[[b[0] for b in batches]])
    hist_at = np.searchsorted(tr['hist_batch'], np.arange(len(batches) + 1))
    best, best_state, counter, history = None, None, 0, []
    for epoch in range(epochs):
        model.train()
        started, total = time.monotonic(), 0.
        for bi in rng.permutation(len(batches)):
            b, lo, hi = batches[bi], bounds[bi], bounds[bi + 1]
            h = model.encode(train_graphs, int(k_batch[bi])) if graph else None
            u, v = torch.from_numpy(data.src[b]), torch.from_numpy(data.dst[b])
            rd = torch.from_numpy(tr['rand_dst'][lo:hi])
            n = len(b)
            xp, xr = scaler(tr['pos'][lo:hi]), scaler(tr['rand'][lo:hi].reshape(n * RANDOM_NEG, -1))
            s_pos = model.score(h, u, v, xp)
            s_rand = model.score(h, u.repeat_interleave(RANDOM_NEG), rd.reshape(-1), xr).view(n, RANDOM_NEG)
            s_rand = s_rand.masked_fill(rd == v[:, None], float('-inf'))
            logits = torch.cat([s_pos[:, None], s_rand], 1)
            loss = F.cross_entropy(logits, torch.zeros(n, dtype=torch.long))
            # activity: nodes of this batch are active; random destinations are active only if they are in the batch
            active = set(np.r_[data.src[b], data.dst[b]].tolist())
            cand = torch.cat([u, v, rd.reshape(-1)])
            label = torch.tensor([float(x in active) for x in cand.tolist()])
            node_x = torch.cat([xp['u'], xp['v'], xr['v']])
            x = node_x if h is None else torch.cat([node_x, h[cand]], -1)
            loss = loss + F.binary_cross_entropy_with_logits(model.activity(x).squeeze(-1), label)
            a, c = hist_at[bi], hist_at[bi + 1]
            if hard and c > a:
                hu, hv = (torch.from_numpy(tr['hist_uv'][a:c, i]) for i in (0, 1))
                s_hist = model.score(h, hu, hv, scaler(tr['hist'][a:c]))
                loss = loss + hard * F.softplus(s_hist[None, :] - s_pos[:, None]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item()
        val = score_split(model, data, 'val', ev, full_graphs, scaler)
        r = val['random']
        improved = best is None or (r['ap'] >= best['ap'] and r['auc'] >= best['auc'])
        history.append(dict(epoch=epoch, loss=total / len(batches), seconds=round(time.monotonic() - started),
                            improved=improved, **{f'val_{s}_{m}': x for s, d in val.items() for m, x in d.items()}))
        log('epoch', epoch, 'loss', round(total / len(batches), 4), 'val',
            {s: round(d['ap'], 2) for s, d in val.items()}, 'improved' if improved else '')
        if improved:
            best, counter = dict(r, epoch=epoch, val=val), 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            counter += 1
            if counter >= patience:
                break
    model.load_state_dict(best_state)
    test = score_split(model, data, 'test', ev, full_graphs, scaler)
    return dict(best_epoch=best['epoch'], validation=best['val'], test=test, history=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=db.DATASETS, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hard', type=float, default=1.)
    parser.add_argument('--control', action='store_true', help='feature-only control (no graph encoder)')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--prepare', action='store_true', help='only build the feature caches')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    name = f"{'control' if args.control else 'partner'}_h{str(args.hard).replace('.', '')}"
    started = time.monotonic()
    log = lambda *a: print(args.dataset, name, args.seed, *a, round(time.monotonic() - started), flush=True)
    data = db.Data(args.dataset)
    if args.prepare:
        eval_cache(data, log)
        train_cache(data, args.seed, log)
        return
    result = fit(data, args.seed, args.hard, not args.control, args.epochs, args.patience, log)
    result.update(dataset=args.dataset, model=name, seed=args.seed, hard=args.hard, graph=not args.control,
                  epochs=args.epochs, patience=args.patience)
    log('test', {s: (round(x['ap'], 2), round(x['auc'], 2)) for s, x in result['test'].items()})
    folder = db.OUT / args.dataset
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{name}_seed{args.seed}.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
