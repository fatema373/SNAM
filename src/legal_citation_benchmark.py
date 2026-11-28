"""German legal citations (OLD201k, Wendlinger et al. 2025): their evaluation protocol, our model, and simple
baselines. See results/analysis/benchmarks/PROTOCOL.md.

Protocol (from the authors' code, src/util.py date_score_lp):
- Cases are ordered by date; cut-offs at 20/40/60/80% of cases. Training graph = cases dated before the cut-off plus
  all laws. Later ("test") cases keep 10% of their citation edges visible; 90% (random draw, five draws per cut-off)
  are held out as positives.
- One negative per positive: same citing case, a uniformly random node of the cited type (Case or Law).
- Average precision and ROC-AUC per edge type (Case->Case, Case->Law), macro-averaged; mean over 4 x 5 = 20 runs.

Our model (citation version of the Partner-Choice Temporal Graph Neural Network): for a citing case u,
    score(u, v) = a(v) + fit(u, v)
a = popularity (activity) of the cited node; fit = pair network on 17 features of the visible graph (conditional
popularity by court, court type and state, date gap and same-court flags, two-hop citation chains and co-citation
through u's visible citations). Graph variant: a temporal encoder over the last 10 yearly citation graphs gives each
cited node a state (citations per year, citing court types), carried by a GRU; it enters a(v) and fit via an
interaction with the citing court's embedding. Trained by partner choice: for each citing case, a listwise softmax
of its held-out citations against 20 random nodes of the same type, plus the historical-negative penalty (nodes cited
by the same court before, but not by this case) with weight 0, 0.5 or 1. Training uses only the training graph, on a
pseudo split that mimics the test conditions (latest 20% of training cases, 10% of their edges visible).

Run: uv run --extra temporal python -m src.legal_citation_benchmark --cutoff 0.2 --seed 0
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / 'data/benchmarks/old201k/export'
OUT = ROOT / 'results/analysis/benchmarks/legal'
CUTOFFS, DRAWS, HELD_OUT, YEARS_BACK = (.2, .4, .6, .8), 5, .9, 10
RANDOM_NEG, HARD_NEG, HIDDEN = 20, 20, 32
PUBLISHED = {  # Wendlinger et al. 2025, Table 2, OLD201k, macro AP / AUC (x100)
    'Text-only SGD': (72.1, 72.6), 'Graph Attention Network': (79.6, 81.2), 'Graph Convolutional Network': (80.4, 81.7),
    'Variational Graph Autoencoder': (82.9, 82.7), 'Relational Graph Convolutional Network': (85.9, 82.8),
    'Heterogeneous Graph Enrichment': (88.1, 85.9)}
PUBLISHED_TYPE = {'Heterogeneous Graph Enrichment': dict(CC_ap=78.2, CL_ap=98.0, CC_auc=73.8, CL_auc=98.0)}
FEATURES = ('pop', 'pop_type', 'pop_court', 'pop_state', 'pop_recent', 'book_type', 'gap', 'after', 'same_court',
            'same_type', 'same_state', 'u_out', 'u_in', 'chain', 'cocite', 'u_visible', 'is_case')


class Graph:
    """Exported OLD201k graph: one index for cases then laws; citation edges Case->Case and Case->Law."""

    def __init__(self):
        cases = pd.read_csv(EXPORT / 'cases.csv')
        laws = pd.read_csv(EXPORT / 'laws.csv')
        courts = pd.read_csv(EXPORT / 'courts.csv')
        self.n_case, self.n_law = len(cases), len(laws)
        self.N = self.n_case + self.n_law
        case_ix = pd.Series(np.arange(len(cases)), index=cases.node)
        law_ix = pd.Series(len(cases) + np.arange(len(laws)), index=laws.node)
        self.date = pd.to_datetime(cases.date, errors='coerce')
        if self.date.isna().any():
            raise ValueError(f'{int(self.date.isna().sum())} cases without a date')
        self.year = (self.date.dt.year + self.date.dt.dayofyear / 366).values
        court = courts.set_index('node')
        cc = cases.court.map(lambda c: c if c in court.index else np.nan)
        code = lambda col: pd.factorize(cc.map(court[col]).fillna('unknown'))[0]
        self.court = pd.factorize(cc.fillna(-1))[0]
        self.court_type, self.state = code('type'), code('state')
        self.book = np.r_[np.full(len(cases), -1), pd.factorize(laws.book.fillna('unknown'))[0]]
        edges = []
        for name, target in (('cc', case_ix), ('cl', law_ix)):
            e = pd.read_csv(EXPORT / f'{name}.csv')
            e = e[e.src.isin(case_ix.index) & e.dst.isin(target.index)].drop_duplicates()
            edges.append(np.c_[case_ix[e.src].values, target[e.dst].values, np.full(len(e), name == 'cc')])
        e = np.vstack(edges)
        self.src, self.dst, self.is_cc = e[:, 0].astype(np.int64), e[:, 1].astype(np.int64), e[:, 2].astype(bool)
        self.n_type, self.n_state, self.n_court = (int(x.max()) + 1 for x in (self.court_type, self.state, self.court))


def split(g, cutoff):
    """Wendlinger: cases dated before the date where the cumulative count reaches cutoff x N are training cases."""
    order = np.sort(g.year)
    split_year = order[int(cutoff * g.n_case)]
    test_case = g.year >= split_year
    is_test = np.r_[test_case, np.zeros(g.n_law, bool)]
    new = is_test[g.src] | is_test[g.dst]
    return split_year, test_case, new


def draws(g, new, seed, count):
    """Held-out positives (90% of new edges, per type) and one uniform negative each, for ``count`` draws."""
    out = []
    for d in range(count):
        rng = np.random.default_rng([seed, d])
        held = np.zeros(len(g.src), bool)
        for t in (True, False):
            idx = np.flatnonzero(new & (g.is_cc == t))
            held[rng.choice(idx, int(HELD_OUT * len(idx)), replace=False)] = True
        pos = np.flatnonzero(held)
        neg_dst = np.where(g.is_cc[pos], rng.integers(0, g.n_case, len(pos)),
                           g.n_case + rng.integers(0, g.n_law, len(pos)))
        out.append(dict(held=held, pos=pos, neg_dst=neg_dst))
    return out


class Features:
    """Pair features from a visible edge set (no held-out edge is ever visible)."""

    def __init__(self, g, visible, ref_year):
        self.g = g
        s, d = g.src[visible], g.dst[visible]
        N = g.N
        A = sp.csr_matrix((np.ones(len(s)), (s, d)), shape=(N, N))
        A.data[:] = 1.
        self.A, self.At = A, A.T.tocsr()
        self.indeg = np.asarray(A.sum(0)).ravel()
        self.outdeg = np.asarray(A.sum(1)).ravel()
        onehot = lambda x, k: sp.csr_matrix((np.ones(g.n_case), (np.arange(g.n_case), x)), shape=(g.n_case, k))
        Ac = A[:g.n_case]
        self.by_type = (onehot(g.court_type, g.n_type).T @ Ac).tocsr()
        self.by_court = (onehot(g.court, g.n_court).T @ Ac).tocsr()
        self.by_state = (onehot(g.state, g.n_state).T @ Ac).tocsr()
        self.type_size = np.bincount(g.court_type, minlength=g.n_type)
        recent = np.r_[g.year >= ref_year - 3, np.zeros(g.n_law, bool)]
        self.recent = np.asarray(A[recent].sum(0)).ravel()
        books = g.book[g.n_case:]
        B = sp.csr_matrix((np.ones(g.n_law), (np.arange(g.n_law) + g.n_case, books)), shape=(N, books.max() + 1))
        self.type_book = (self.by_type @ B).tocsr()
        self.type_total = np.asarray(self.by_type.sum(1)).ravel()
        # co-citation: C[w, v] = share of the cases citing w that also cite v (an estimate of P(v | w))
        self.C = (sp.diags(1 / np.maximum(self.indeg, 1)) @ self.At @ A).tocsr()

    def pairs(self, u, v):
        g, N = self.g, self.g.N
        is_case = v < g.n_case
        lookup = lambda M, row, col: np.asarray(M[row, col]).ravel()
        pop_type = lookup(self.by_type, g.court_type[u], v) / np.maximum(self.type_size[g.court_type[u]], 1)
        vb = np.where(is_case, 0, g.book[np.minimum(v, N - 1)])
        book_type = np.where(is_case, 0., lookup(self.type_book, g.court_type[u], np.maximum(vb, 0))
                             / np.maximum(self.type_total[g.court_type[u]], 1))
        vc = np.minimum(v, g.n_case - 1)
        gap = np.where(is_case, g.year[u] - g.year[vc], 0.)
        same = lambda x: np.where(is_case, (x[u] == x[vc]).astype(float), 0.)
        chain, cocite = self.paths(u, v)
        cols = [np.log1p(self.indeg[v]), np.log1p(1e3 * pop_type), np.log1p(lookup(self.by_court, g.court[u], v)),
                np.log1p(lookup(self.by_state, g.state[u], v)), np.log1p(self.recent[v]), np.log1p(1e3 * book_type),
                np.sign(gap) * np.log1p(np.abs(gap)), (gap < 0).astype(float), same(g.court), same(g.court_type),
                same(g.state), np.log1p(self.outdeg[u]), np.log1p(self.indeg[u]), np.log1p(chain), np.log1p(cocite),
                (self.outdeg[u] > 0).astype(float), is_case.astype(float)]
        return np.stack(cols, 1).astype(np.float32)

    def paths(self, u, v, chunk=2_000_000):
        """Through each visible citation w of u: chain counts the w that cite v; cocite sums P(v | w)."""
        A = self.A
        cnt = np.diff(A.indptr)[u]
        chain, cocite = np.zeros(len(u)), np.zeros(len(u))
        p = np.repeat(np.arange(len(u)), cnt)
        offset = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        w = A.indices[np.repeat(A.indptr[u], cnt) + offset]
        for lo in range(0, len(p), chunk):
            pp, ww = p[lo:lo + chunk], w[lo:lo + chunk]
            chain += np.bincount(pp, np.asarray(A[ww, v[pp]]).ravel(), len(u))
            cocite += np.bincount(pp, np.asarray(self.C[ww, v[pp]]).ravel(), len(u))
        return chain, cocite


def yearly_inputs(g, visible, ref_year):
    """Per cited node and year (last 10 before ref_year): log citations and the mix of citing court types."""
    s, d = g.src[visible], g.dst[visible]
    yr = np.floor(g.year[s]).astype(int)
    first = int(np.floor(ref_year)) - YEARS_BACK
    ok = (yr >= first) & (yr < first + YEARS_BACK)
    s, d, yr = s[ok], d[ok], yr[ok] - first
    K = min(g.n_type, 16)
    t = np.minimum(g.court_type[s], K - 1)
    X = np.zeros((g.N, YEARS_BACK, K + 1), np.float32)
    np.add.at(X, (d, yr, K), 1.)
    np.add.at(X, (d, yr, t), 1.)
    X[..., :K] /= np.maximum(X[..., K:], 1)
    X[..., K] = np.log1p(X[..., K])
    return torch.from_numpy(X)


class CitationNet(nn.Module):
    def __init__(self, g, graph, n_in):
        super().__init__()
        self.graph = graph
        self.type_emb, self.state_emb = nn.Embedding(g.n_type, HIDDEN), nn.Embedding(g.n_state, HIDDEN)
        extra = 2 * HIDDEN if graph else 0
        if graph:
            self.inp = nn.Linear(n_in, HIDDEN)
            self.gru = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
        self.fit = nn.Sequential(nn.Linear(len(FEATURES) + extra, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
        self.pop = nn.Sequential(nn.Linear(3 + (HIDDEN if graph else 0), HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))

    def state(self, X, v):
        uniq, inv = torch.unique(v, return_inverse=True)
        return self.gru(F.relu(self.inp(X[uniq])))[1][-1][inv]

    def forward(self, x, u_type, u_state, v, X=None):
        pop_in = x[:, [0, 4, 16]]
        if self.graph:
            h = self.state(X, v)
            e = self.type_emb(u_type) + self.state_emb(u_state)
            x = torch.cat([x, h * e, h], 1)
            pop_in = torch.cat([pop_in, h], 1)
        return self.pop(pop_in).squeeze(1) + self.fit(x).squeeze(1)


def macro(y_type, y, s):
    out = {}
    for name, t in (('CC', True), ('CL', False)):
        m = y_type == t
        out[f'{name}_ap'], out[f'{name}_auc'] = (100 * average_precision_score(y[m], s[m]),
                                                 100 * roc_auc_score(y[m], s[m]))
    out['macro_ap'] = (out['CC_ap'] + out['CL_ap']) / 2
    out['macro_auc'] = (out['CC_auc'] + out['CL_auc']) / 2
    out['micro_ap'], out['micro_auc'] = 100 * average_precision_score(y, s), 100 * roc_auc_score(y, s)
    return out


def pseudo_task(g, train_case, seed):
    """Inside the training graph: latest 20% of training cases act as 'test' cases with 10% of their edges visible."""
    years = np.sort(g.year[train_case])
    pseudo_year = years[int(.8 * len(years))]
    in_train = np.r_[train_case, np.ones(g.n_law, bool)]
    edge_train = in_train[g.src] & in_train[g.dst]
    pseudo = np.r_[train_case & (g.year >= pseudo_year), np.zeros(g.n_law, bool)]
    new = edge_train & (pseudo[g.src] | pseudo[g.dst])
    rng = np.random.default_rng([seed, 99])
    held = np.zeros(len(g.src), bool)
    for t in (True, False):
        idx = np.flatnonzero(new & (g.is_cc == t))
        held[rng.choice(idx, int(HELD_OUT * len(idx)), replace=False)] = True
    visible = edge_train & ~held
    # validation: one fifth of the pseudo-test citing cases
    cases = np.unique(g.src[held])
    val_cases = rng.choice(cases, len(cases) // 5, replace=False)
    is_val = np.isin(g.src, val_cases)
    return pseudo_year, visible, held & ~is_val, held & is_val


def candidates(g, src, is_cc, rng, k):
    return np.where(is_cc[:, None], rng.integers(0, g.n_case, (len(src), k)),
                    g.n_case + rng.integers(0, g.n_law, (len(src), k)))


def train_model(g, feats, X, train_held, val_held, graph, hard, seed, log, epochs=15, patience=3):
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 7])
    pos = np.flatnonzero(train_held)
    u, v, cc = g.src[pos], g.dst[pos], g.is_cc[pos]
    neg = candidates(g, u, cc, rng, RANDOM_NEG)
    # hard negatives: nodes of the same type cited by the same court in the visible graph, not by this case
    hv = neg[:, :HARD_NEG].copy()
    bc = feats.by_court
    for c in np.unique(g.court[u]):
        row = bc.indices[bc.indptr[c]:bc.indptr[c + 1]]
        for t in (True, False):
            m = np.flatnonzero((g.court[u] == c) & (cc == t))
            pool = row[(row < g.n_case) == t]
            if len(m) and len(pool):
                hv[m] = rng.choice(pool, (len(m), HARD_NEG))
    own = np.isin(np.repeat(u, HARD_NEG) * g.N + hv.ravel(), u * g.N + v).reshape(hv.shape)
    hv[own] = neg[:, :HARD_NEG][own]
    Xp = feats.pairs(u, v)
    Xn = feats.pairs(np.repeat(u, RANDOM_NEG), neg.ravel()).reshape(len(u), RANDOM_NEG, -1)
    Xh = feats.pairs(np.repeat(u, HARD_NEG), hv.ravel()).reshape(len(u), HARD_NEG, -1)
    # standardise on true and candidate citations together (some columns are constant among true citations)
    both = np.concatenate([Xp, Xn.reshape(-1, Xn.shape[2])[::RANDOM_NEG]])
    mean, std = both.mean(0), np.maximum(both.std(0), 1e-2)
    norm = lambda a: torch.from_numpy((a - mean) / std)
    Xp, Xn, Xh = norm(Xp), norm(Xn), norm(Xh)
    vpos = np.flatnonzero(val_held)
    vu, vv = g.src[vpos], g.dst[vpos]
    vneg = candidates(g, vu, g.is_cc[vpos], np.random.default_rng([seed, 8]), 1)[:, 0]
    Xv = norm(feats.pairs(np.r_[vu, vu], np.r_[vv, vneg]))
    yv, tv = np.r_[np.ones(len(vu)), np.zeros(len(vu))], np.r_[g.is_cc[vpos], g.is_cc[vpos]]
    model = CitationNet(g, graph, X.shape[2] if X is not None else 0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    ut, us = torch.from_numpy(g.court_type[u]), torch.from_numpy(g.state[u])
    best, best_state, bad, history = None, None, 0, []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(u))
        total = 0.
        for lo in range(0, len(u), 2048):
            b = order[lo:lo + 2048]
            n = len(b)
            sp_ = model(Xp[b], ut[b], us[b], torch.from_numpy(v[b]), X)
            sn = model(Xn[b].reshape(n * RANDOM_NEG, -1), ut[b].repeat_interleave(RANDOM_NEG),
                       us[b].repeat_interleave(RANDOM_NEG), torch.from_numpy(neg[b].ravel()), X).view(n, RANDOM_NEG)
            loss = F.cross_entropy(torch.cat([sp_[:, None], sn], 1), torch.zeros(n, dtype=torch.long))
            if hard:
                sh = model(Xh[b].reshape(n * HARD_NEG, -1), ut[b].repeat_interleave(HARD_NEG),
                           us[b].repeat_interleave(HARD_NEG), torch.from_numpy(hv[b].ravel()), X).view(n, HARD_NEG)
                loss = loss + hard * F.softplus(sh - sp_[:, None]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * n
        model.eval()
        with torch.no_grad():
            sv = model(Xv, torch.from_numpy(g.court_type[np.r_[vu, vu]]), torch.from_numpy(g.state[np.r_[vu, vu]]),
                       torch.from_numpy(np.r_[vv, vneg]), X).numpy()
        m = macro(tv, yv, sv)
        history.append(dict(epoch=epoch, loss=total / len(u), **{f'val_{k}': x for k, x in m.items()}))
        log('epoch', epoch, 'loss', round(total / len(u), 4), 'val macro AP', round(m['macro_ap'], 2))
        if best is None or m['macro_ap'] > best['macro_ap']:
            best, best_state, bad = dict(m, epoch=epoch), {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), (mean, std), best, history


def heuristic_scores(feats, u, v):
    """Two untrained baselines: visible popularity (preferential attachment) and court-conditional popularity."""
    x = feats.pairs(u, v)
    return {'popularity': x[:, 0], 'court_popularity': x[:, 1] + 1e-3 * x[:, 0]}


def run_cutoff(g, cutoff, seed, log):
    split_year, test_case, new = split(g, cutoff)
    train_case = ~test_case
    pseudo_year, p_visible, p_train, p_val = pseudo_task(g, train_case, seed)
    p_feats = Features(g, p_visible, pseudo_year)
    log('pseudo task', int(p_train.sum()), 'training citations', int(p_val.sum()), 'validation')
    p_X = yearly_inputs(g, p_visible, pseudo_year)
    models = {}
    for graph in (True, False):
        for hard in (0., .5, 1.):
            name = f"{'partner' if graph else 'control'}_h{str(hard).replace('.', '')}"
            models[name] = train_model(g, p_feats, p_X if graph else None, p_train, p_val, graph, hard, seed,
                                       lambda *a: log(name, *a))
    rows = []
    for d, draw in enumerate(draws(g, new, 42 + int(100 * cutoff), DRAWS)):
        visible = ~draw['held']
        feats = Features(g, visible, split_year)
        X = yearly_inputs(g, visible, split_year)
        pos = draw['pos']
        u = np.r_[g.src[pos], g.src[pos]]
        v = np.r_[g.dst[pos], draw['neg_dst']]
        y, t = np.r_[np.ones(len(pos)), np.zeros(len(pos))], np.r_[g.is_cc[pos], g.is_cc[pos]]
        x = feats.pairs(u, v)
        for name, sc in heuristic_scores(feats, u, v).items():
            rows.append(dict(cutoff=cutoff, draw=d, seed=seed, model=name, **macro(t, y, sc)))
        ut, us = torch.from_numpy(g.court_type[u]), torch.from_numpy(g.state[u])
        for name, (model, (mean, std), best, _) in models.items():
            with torch.no_grad():
                s = np.concatenate([model(torch.from_numpy((x[i:i + 200000] - mean) / std), ut[i:i + 200000],
                                          us[i:i + 200000], torch.from_numpy(v[i:i + 200000]),
                                          X if model.graph else None).numpy() for i in range(0, len(u), 200000)])
            rows.append(dict(cutoff=cutoff, draw=d, seed=seed, model=name, val_macro_ap=best['macro_ap'],
                             val_macro_auc=best['macro_auc'], best_epoch=best['epoch'], **macro(t, y, s)))
        log('draw', d, {r['model']: round(r['macro_ap'], 2) for r in rows[-8:]})
    return rows, {k: m[3] for k, m in models.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cutoff', type=float, choices=CUTOFFS, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    log = lambda *a: print(args.cutoff, args.seed, *a, round(time.monotonic() - started), flush=True)
    g = Graph()
    log('graph', g.n_case, 'cases', g.n_law, 'laws', int(g.is_cc.sum()), 'case->case', int((~g.is_cc).sum()),
        'case->law')
    rows, histories = run_cutoff(g, args.cutoff, args.seed, log)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'cutoff{int(100 * args.cutoff)}_seed{args.seed}.json').write_text(
        json.dumps(dict(rows=rows, histories=histories), indent=1))


if __name__ == '__main__':
    main()
