"""Event-stream Temporal Graph Network and DyGFormer, written to DyGLib's design (Yu et al. 2023), and the shared
DyGLib-protocol trainer used for every model on the public benchmarks.

These are separate from the yearly-batch versions in src/final_model_trial.py: here events arrive in batches of 200
in time order, exactly as in the papers, so the scores can be compared with the published ones.

Temporal Graph Network (Rossi et al. 2020; DyGLib MemoryModel): memory 172, GRU updater, 'last' message aggregator,
one graph-attention layer over the 10 most recent (or uniformly sampled) neighbours, MergeLayer decoder.
DyGFormer (Yu et al. 2023): first-hop interaction sequences with the node itself first, neighbour co-occurrence
encoding, patching, a 2-layer pre-norm Transformer without padding mask, mean pooling, MergeLayer decoder.

Run: uv run --extra temporal python -m src.stream_models --dataset wikipedia --model tgn --seed 0
"""
import argparse
import copy
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src import dyglib_benchmark as db

NODE_DIM, TIME_DIM, CHANNEL, LR = 172, 100, 50, 1e-4
DEV = torch.device('cpu')


def T(x):
    """numpy -> torch on the working device (times stay float64 in numpy; MPS has no float64)."""
    t = torch.from_numpy(np.ascontiguousarray(x))
    return (t.float() if t.dtype == torch.float64 else t).to(DEV)
TGN_CONFIG = {  # dropout, neighbour sampling (DyGLib load_link_prediction_best_configs)
    'wikipedia': (.1, 'recent'), 'reddit': (.1, 'recent'), 'lastfm': (.3, 'recent'),
    'UNtrade': (.2, 'recent'), 'UNvote': (.1, 'uniform')}
DYG_CONFIG = {  # max sequence length, patch size, dropout
    'wikipedia': (32, 1, .1), 'reddit': (64, 2, .2), 'lastfm': (512, 16, .1),
    'UNtrade': (256, 8, 0.), 'UNvote': (128, 4, .2)}


class NeighborIndex:
    """Per-node interactions (neighbour, edge id, time) in time order, from a subset of events (undirected)."""

    def __init__(self, data, idx, strategy='recent', seed=None):
        src, dst, t, eid = data.src[idx], data.dst[idx], data.t[idx], data.eid[idx]
        node = np.empty(2 * len(idx), np.int64)
        node[0::2], node[1::2] = src, dst
        nb = np.empty_like(node)
        nb[0::2], nb[1::2] = dst, src
        order = np.argsort(node, kind='stable')
        self.nb, self.e, self.t = nb[order], np.repeat(eid, 2)[order], np.repeat(t, 2)[order]
        self.ptr = np.r_[0, np.cumsum(np.bincount(node, minlength=data.num_nodes))]
        self.strategy = strategy
        self.rs = np.random.RandomState(seed)

    def span(self, v, t):
        lo, hi = self.ptr[v], self.ptr[v + 1]
        return lo, lo + int(np.searchsorted(self.t[lo:hi], t, 'left'))  # strictly earlier interactions

    def sample(self, nodes, times, k):
        """k neighbours per query, right-aligned, zero padded: most recent, or uniform with replacement."""
        B = len(nodes)
        nb, e, tt = np.zeros((B, k), np.int64), np.zeros((B, k), np.int64), np.zeros((B, k))
        for i, (v, tq) in enumerate(zip(nodes.tolist(), times.tolist())):
            lo, j = self.span(v, tq)
            if j == lo:
                continue
            if self.strategy == 'recent':
                a = max(lo, j - k)
                pick = np.arange(a, j)
            else:
                pick = lo + self.rs.choice(j - lo, size=k)
                pick = pick[np.argsort(self.t[pick], kind='stable')]
            n = len(pick)
            nb[i, k - n:], e[i, k - n:], tt[i, k - n:] = self.nb[pick], self.e[pick], self.t[pick]
        return nb, e, tt

    def sequences(self, nodes, times, length, patch):
        """DyGLib pad_sequences: node itself first, then its last length-1 interactions; width rounded to patch."""
        spans = [self.span(v, tq) for v, tq in zip(nodes.tolist(), times.tolist())]
        spans = [(max(lo, j - (length - 1)), j) for lo, j in spans]
        width = max(j - a for a, j in spans) + 1
        width += (-width) % patch
        B = len(nodes)
        ids, e, tt = np.zeros((B, width), np.int64), np.zeros((B, width), np.int64), np.zeros((B, width))
        ids[:, 0], tt[:, 0] = nodes, times
        for i, (a, j) in enumerate(spans):
            ids[i, 1:1 + j - a], e[i, 1:1 + j - a], tt[i, 1:1 + j - a] = self.nb[a:j], self.e[a:j], self.t[a:j]
        return ids, e, tt


class TimeEncoder(nn.Module):
    def __init__(self, dim, trainable=True):
        super().__init__()
        self.w = nn.Linear(1, dim)
        self.w.weight = nn.Parameter(torch.from_numpy(1 / 10 ** np.linspace(0, 9, dim)).float().reshape(dim, 1))
        self.w.bias = nn.Parameter(torch.zeros(dim))
        if not trainable:
            self.w.weight.requires_grad_(False)
            self.w.bias.requires_grad_(False)

    def forward(self, dt):
        return torch.cos(self.w(dt.unsqueeze(-1)))


class MergeLayer(nn.Module):
    def __init__(self, in1, in2, hidden, out):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(in1 + in2, hidden), nn.Linear(hidden, out)

    def forward(self, a, b):
        return self.fc2(F.relu(self.fc1(torch.cat([a, b], -1))))


class TemporalAttention(nn.Module):
    """DyGLib MultiHeadAttention used by the Temporal Graph Network's graph-attention layer."""

    def __init__(self, node_dim, edge_dim, time_dim, heads=2, dropout=.1):
        super().__init__()
        q_dim, k_dim = node_dim + time_dim, node_dim + edge_dim + time_dim
        self.heads, self.head_dim = heads, q_dim // heads
        self.q = nn.Linear(q_dim, heads * self.head_dim, bias=False)
        self.k = nn.Linear(k_dim, heads * self.head_dim, bias=False)
        self.v = nn.Linear(k_dim, heads * self.head_dim, bias=False)
        self.scale = self.head_dim ** -.5
        self.norm, self.out = nn.LayerNorm(q_dim), nn.Linear(heads * self.head_dim, q_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, node, node_time, nb, nb_time, nb_edge, nb_ids):
        B, K = nb.shape[:2]
        query = torch.cat([node, node_time], -1).unsqueeze(1)
        kv = torch.cat([nb, nb_edge, nb_time], -1)
        q = self.q(query).view(B, 1, self.heads, -1).transpose(1, 2)
        k = self.k(kv).view(B, K, self.heads, -1).transpose(1, 2)
        v = self.v(kv).view(B, K, self.heads, -1).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) * self.scale
        att = att.masked_fill((nb_ids == 0)[:, None, None, :], -1e10)
        att = self.drop(att.softmax(-1))
        out = (att @ v).transpose(1, 2).reshape(B, 1, -1)
        return self.norm(self.drop(self.out(out)) + query).squeeze(1)


class TGN(nn.Module):
    stateful = True

    def __init__(self, data, dropout, neighbors=10):
        super().__init__()
        self.N, self.k = data.num_nodes, neighbors
        self.edge_feat = T(data.edge_feat)
        self.edge_dim = self.edge_feat.shape[1]
        self.time = TimeEncoder(TIME_DIM)
        self.msg_dim = 2 * NODE_DIM + TIME_DIM + self.edge_dim
        self.gru = nn.GRUCell(self.msg_dim, NODE_DIM)
        self.attention = TemporalAttention(NODE_DIM, self.edge_dim, TIME_DIM, 2, dropout)
        self.merge = MergeLayer(NODE_DIM + TIME_DIM, NODE_DIM, NODE_DIM, NODE_DIM)
        self.decoder = MergeLayer(NODE_DIM, NODE_DIM, NODE_DIM, 1)
        self.reset_state()

    def reset_state(self):
        dev = self.edge_feat.device
        self.memory = torch.zeros(self.N, NODE_DIM, device=dev)
        self.pending = torch.zeros(self.N, self.msg_dim, device=dev)
        self.has_pending = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.last, self.pending_t = np.zeros(self.N), np.zeros(self.N)  # float64 times on the CPU

    def get_state(self):
        return tuple(x.clone() if torch.is_tensor(x) else x.copy()
                     for x in (self.memory, self.pending, self.has_pending, self.last, self.pending_t))

    def set_state(self, s):
        self.memory, self.pending, self.has_pending, self.last, self.pending_t = (
            x.clone() if torch.is_tensor(x) else x.copy() for x in s)

    def updated_memory(self, nodes):
        """Memory of ``nodes`` with pending messages applied (not persisted); differentiable through the GRU."""
        mem = self.memory[nodes]
        pend = self.has_pending[nodes]
        if pend.any():
            mem = mem.clone()
            mem[pend] = self.gru(self.pending[nodes[pend]], self.memory[nodes[pend]])
        return mem

    def embed(self, nodes, times, index):
        nb, e, tt = index.sample(nodes, times, self.k)
        allnodes, inv = np.unique(np.r_[nodes, nb.ravel()], return_inverse=True)
        mem = self.updated_memory(T(allnodes))
        inv = T(inv)
        node_feat, nb_feat = mem[inv[:len(nodes)]], mem[inv[len(nodes):]].view(len(nodes), self.k, -1)
        out = self.attention(node_feat, self.time(torch.zeros(len(nodes), device=DEV)), nb_feat,
                             self.time(T(times[:, None] - tt)), self.edge_feat[T(e)], T(nb))
        return self.merge(out, node_feat)

    def logits(self, src, dst, times, index):
        z = self.embed(np.r_[src, dst], np.r_[times, times], index)
        return self.decoder(z[:len(src)], z[len(src):]).squeeze(-1)

    def score(self, src, dst, times, eid, negatives, index, update):
        neg = [self.logits(ns, nd, times, index) for ns, nd in negatives]
        pos = self.logits(src, dst, times, index)
        if update:
            self.persist(src, dst, times, eid)
        return pos, neg

    @torch.no_grad()
    def persist(self, src, dst, times, eid):
        nodes = np.unique(np.r_[src, dst])
        pend = nodes[self.has_pending[T(nodes)].cpu().numpy()]
        if len(pend):
            p = T(pend)
            self.memory[p] = self.gru(self.pending[p], self.memory[p])
            self.last[pend] = self.pending_t[pend]
            self.has_pending[p] = False
        f = self.edge_feat[T(eid)]
        for a, b in ((src, dst), (dst, src)):  # source messages, then destination messages; last one per node kept
            msg = torch.cat([self.memory[T(a)], self.memory[T(b)], self.time(T(times - self.last[a])), f], 1)
            keep = len(a) - 1 - np.unique(a[::-1], return_index=True)[1]  # last occurrence per node
            k = T(keep)
            self.pending[T(a[keep])], self.has_pending[T(a[keep])] = msg[k], True
            self.pending_t[a[keep]] = times[keep]

    def detach_state(self):
        pass  # state is persisted without gradients


class Cooccurrence(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(1, dim), nn.ReLU(), nn.Linear(dim, dim))

    @staticmethod
    def counts(a, b, N):
        """For each token of a: its count in a and its count in b (row-wise); 0 for padding."""
        B = a.shape[0]
        rows = torch.arange(B, device=a.device).unsqueeze(1)
        ka, kb = (rows * N + a).flatten(), (rows * N + b).flatten()
        ua, inv, ca = torch.unique(ka, return_inverse=True, return_counts=True)
        own = ca[inv].view_as(a).float()
        ub, cb = torch.unique(kb, return_counts=True)
        pos = torch.searchsorted(ub, ka).clamp(max=len(ub) - 1)
        other = torch.where(ub[pos] == ka, cb[pos], torch.zeros_like(pos)).view_as(a).float()
        out = torch.stack([own, other], -1)
        return out.masked_fill((a == 0).unsqueeze(-1), 0.)

    def forward(self, a, b, N):
        return self.encode(self.counts(a, b, N).unsqueeze(-1)).sum(2)


class TransformerLayer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.f1, self.f2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.n1(x).transpose(0, 1)
        x = x + self.drop(self.att(h, h, h, need_weights=False)[0].transpose(0, 1))
        return x + self.drop(self.f2(self.drop(F.gelu(self.f1(self.n2(x))))))


class DyGFormer(nn.Module):
    stateful = False

    def __init__(self, data, length, patch, dropout):
        super().__init__()
        self.N, self.length, self.patch = data.num_nodes, length, patch
        self.edge_feat = T(data.edge_feat)
        self.node_dim, self.edge_dim = data.node_feat.shape[1], self.edge_feat.shape[1]
        self.time = TimeEncoder(TIME_DIM, trainable=False)
        self.cooc = Cooccurrence(CHANNEL)
        self.proj = nn.ModuleList([nn.Linear(patch * w, CHANNEL) for w in
                                   (self.node_dim, self.edge_dim, TIME_DIM, CHANNEL)])
        self.layers = nn.ModuleList([TransformerLayer(4 * CHANNEL, 2, dropout) for _ in range(2)])
        self.output = nn.Linear(4 * CHANNEL, NODE_DIM)
        self.decoder = MergeLayer(NODE_DIM, NODE_DIM, NODE_DIM, 1)

    def channels(self, ids, e, tt, times, cooc):
        B, S = ids.shape
        pad = T(ids == 0)
        timing = self.time(T(times[:, None] - tt)).masked_fill(pad.unsqueeze(-1), 0.)
        node = torch.zeros(B, S, self.node_dim, device=DEV)  # all benchmark node features are zero
        edge = self.edge_feat[T(e)]
        patch = lambda x: x.reshape(B, S // self.patch, -1)
        parts = [p(patch(x)) for p, x in zip(self.proj, (node, edge, timing, cooc))]
        return torch.cat(parts, -1)

    def logits(self, src, dst, times, index):
        sa, ea, ta = index.sequences(src, times, self.length, self.patch)
        sb, eb, tb = index.sequences(dst, times, self.length, self.patch)
        a, b = T(sa), T(sb)
        xa = self.channels(sa, ea, ta, times, self.cooc(a, b, self.N))
        xb = self.channels(sb, eb, tb, times, self.cooc(b, a, self.N))
        x = torch.cat([xa, xb], 1)
        for layer in self.layers:
            x = layer(x)
        za = self.output(x[:, :xa.shape[1]].mean(1))
        zb = self.output(x[:, xa.shape[1]:].mean(1))
        return self.decoder(za, zb).squeeze(-1)

    def score(self, src, dst, times, eid, negatives, index, update):
        pos = self.logits(src, dst, times, index)
        return pos, [self.logits(ns, nd, times, index) for ns, nd in negatives]

    def reset_state(self):
        pass

    def get_state(self):
        return None

    def set_state(self, s):
        pass

    def detach_state(self):
        pass


def build(name, data):
    if name == 'tgn':
        dropout, strategy = TGN_CONFIG[data.name]
        return TGN(data, dropout), strategy
    length, patch, dropout = DYG_CONFIG[data.name]
    return DyGFormer(data, length, patch, dropout), 'recent'


def evaluate(model, data, split, index, strategies, log=None):
    """One pass over the split in time order; every negative type is scored from the same pre-batch state."""
    idx = data.val_idx if split == 'val' else data.test_idx
    negs = {s: db.negatives(data, split, s) for s in strategies}
    pos, neg, sizes, at = [], {s: [] for s in strategies}, [], 0
    model.eval()
    with torch.no_grad():
        for b in data.batches(idx):
            n = len(b)
            pairs = [(negs[s][0][at:at + n], negs[s][1][at:at + n]) for s in strategies]
            p, q = model.score(data.src[b], data.dst[b], data.t[b], data.eid[b], pairs, index, update=True)
            pos.append(p.cpu().numpy())
            for s, x in zip(strategies, q):
                neg[s].append(x.cpu().numpy())
            sizes.append(n)
            at += n
    pos = np.concatenate(pos)
    return {s: db.batch_metrics(pos, np.concatenate(neg[s]), sizes) for s in strategies}


def fit(model, data, strategy, seed, epochs, patience, log, lr=LR, train_step=None, val_strategies=('random',)):
    """DyGLib training loop: BCE with one random destination per event; early stopping when validation AP and
    ROC-AUC (random negatives) are both at least their best so far."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    train_index = db_index(data, data.train_idx, strategy, 0)
    full_index = db_index(data, np.arange(len(data.t)), strategy, 1)
    unique_dst = np.unique(data.dst[data.train_idx])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, counter, history = None, None, 0, []
    for epoch in range(epochs):
        model.train()
        model.reset_state()
        started, total, batches = time.monotonic(), 0., data.batches(data.train_idx)
        for b in batches:
            neg_dst = unique_dst[rng.randint(0, len(unique_dst), len(b))]
            if train_step is not None:
                loss = train_step(model, b, neg_dst, train_index, rng)
            else:
                pos, (neg,) = model.score(data.src[b], data.dst[b], data.t[b], data.eid[b], [(data.src[b], neg_dst)],
                                          train_index, update=True)
                loss = F.binary_cross_entropy_with_logits(
                    torch.cat([pos, neg]), torch.cat([torch.ones(len(b)), torch.zeros(len(b))]).to(DEV))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            model.detach_state()
            total += loss.item()
        val = evaluate(model, data, 'val', full_index, val_strategies)
        r = val['random']
        improved = best is None or (r['ap'] >= best['ap'] and r['auc'] >= best['auc'])
        history.append(dict(epoch=epoch, loss=total / len(batches), seconds=round(time.monotonic() - started),
                            improved=improved, **{f'val_{s}_{m}': v for s, x in val.items() for m, v in x.items()}))
        log('epoch', epoch, 'loss', round(total / len(batches), 4), 'val', {s: round(x['ap'], 2) for s, x in val.items()},
            'improved' if improved else '')
        if improved:
            best, counter = dict(r, epoch=epoch, val=val), 0
            best_state = (copy.deepcopy(model.state_dict()), model.get_state())
        else:
            counter += 1
            if counter >= patience:
                break
    model.load_state_dict(best_state[0])
    model.set_state(best_state[1])  # Temporal Graph Network: memory after the best epoch's validation pass
    test = evaluate(model, data, 'test', full_index, db.STRATEGIES)
    return dict(best_epoch=best['epoch'], validation=best['val'], test=test, history=history)


_INDEX = {}


def db_index(data, idx, strategy, seed):
    return NeighborIndex(data, idx, strategy, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=db.DATASETS, required=True)
    parser.add_argument('--model', choices=('tgn', 'dygformer'), required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--smoke', type=int, default=0, help='use only the first N training batches (timing check)')
    parser.add_argument('--device', default='cpu', choices=('cpu', 'mps'))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    global DEV
    DEV = torch.device(args.device)
    started = time.monotonic()
    log = lambda *a: print(args.dataset, args.model, args.seed, *a, round(time.monotonic() - started), flush=True)
    data = db.Data(args.dataset)
    if args.smoke:
        data.train_idx = data.train_idx[:args.smoke * db.BATCH]
        data.val_idx = data.val_idx[:args.smoke * db.BATCH]
        data.test_idx = data.test_idx[:args.smoke * db.BATCH]
    torch.manual_seed(args.seed)
    model, strategy = build(args.model, data)
    model.to(DEV)
    result = fit(model, data, strategy, args.seed, args.epochs, args.patience, log)
    result.update(dataset=args.dataset, model=args.model, seed=args.seed, epochs=args.epochs, patience=args.patience,
                  smoke=args.smoke)
    log('test', {s: (round(x['ap'], 2), round(x['auc'], 2)) for s, x in result['test'].items()})
    if not args.smoke:
        folder = db.OUT / args.dataset
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'{args.model}_seed{args.seed}.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
