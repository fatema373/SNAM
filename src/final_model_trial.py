"""Final trial: Full-History Partner-Choice Temporal Graph Network against the paper methods, on our data.

Every model below is trained and scored under one protocol, so the comparison is matched:

- Forecasts 2015, 2020 and 2025; seeds 42, 43 and 44.
- Training targets 1998 .. T-2. Inputs for each target year use only cases dated before 1 January of that year.
- The same fitted model scores every eligible pair of the validation year T-1 and of the test year T
  (chronological train / validation / test, as in the Temporal Graph Network and DyGFormer papers).
- One combined-F1 threshold per model, seed and forecast is chosen on validation and frozen for test.
  The first-time and repeated slices use that same threshold.
- Literature-scale metrics (ROC-AUC, AP with one random negative per positive, and historical-negative
  ROC-AUC / AP from Poursafaei et al. 2022) come from the same test scores.

Models (one output each; first-time and repeated pairs trained together):

- final: Full-History Partner-Choice Temporal Graph Network. A company-case-sector temporal graph encoder over
  every year since 1990 (no window), a joint company-activity head, partner-choice listwise training, and a
  historical-negative ranking term on the final pair score.
- final_no_hard: the same without the historical-negative term (ablation).
- final_features: the same heads and losses without the graph encoder (matched feature-only control).
- partner_10yr: the earlier best model (10-year partner-choice, spectral, unnormalised) re-run here.
- logistic: Joint Logistic Regression on the same 50 pair features.
- tgn / tgn_mixed: Temporal Graph Network (Rossi et al. 2020), memory + graph attention, trained with random
  negatives (paper) or with historical and random negatives.
- dygformer: DyGFormer (Yu et al. 2023), last 32 interactions, neighbour co-occurrence encoding, patching,
  Transformer, random negatives.
- edgebank_inf / edgebank_3yr / count: EdgeBank (unlimited memory, 3-year window) and earlier-joint-case count.
"""
import argparse
import pickle
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from src import any_pair_loss_trial as apl, case_partner_graph as cp, full_population as fp
from src import graph_boost_trial as gb, partner_plus_trial as pp, pmp_activity_trial as pt
from src.any_pair_loss_metrics import TASKS, counts_at_levels
from src.literature_scale import sampled_ap
from src.temporal_graph_anypair import choose_activity

OUT = fp.ROOT / 'results/analysis/final_model'
YEARS, SEEDS = (2015, 2020, 2025), (42, 43, 44)
FIRST_TARGET, ORIGIN = 1998, 1990
HIDDEN, PARTNER_EPOCHS, PARTNER_LR = cp.HIDDEN, cp.EPOCHS, cp.LEARNING_RATE
NEURAL_EPOCHS, NEURAL_LR, DIM, TIME_DIM = 40, 1e-3, 64, 16
K_TGN, K_DYG, PATCH, CHANNEL = 10, 32, 4, 16
HARD_NEGATIVES = 1024
PARTNER = {  # graph window, joint activity head, historical-negative weight
    'final': ('full', True, 1.),
    'final_no_hard': ('full', True, 0.),
    'final_features': (None, False, 1.),
    'partner_10yr': (10, False, 0.),
}
LABELS = {
    'final': 'Full-History Partner-Choice Temporal Graph Network (proposed)',
    'final_no_hard': 'Full-History Partner-Choice Temporal Graph Network without historical-negative training (ablation)',
    'final_features': 'Feature-only partner-choice network with historical-negative training (matched control)',
    'partner_10yr': 'Partner-Choice Temporal Graph Neural Network, 10-year, spectral (earlier best, re-run)',
    'logistic': 'Joint Logistic Regression',
    'tgn': 'Temporal Graph Network (Rossi et al. 2020), random negatives',
    'tgn_mixed': 'Temporal Graph Network, historical and random negatives',
    'dygformer': 'DyGFormer (Yu et al. 2023), random negatives',
    'edgebank_inf': 'EdgeBank, unlimited memory (Poursafaei et al. 2022)',
    'edgebank_3yr': 'EdgeBank, 3-year window',
    'count': 'Memory baseline: number of earlier joint cases',
}
SEEDLESS = ('edgebank_inf', 'edgebank_3yr', 'count')


def window_for(year, window):
    return year - ORIGIN if window == 'full' else window


# ----------------------------------------------------------------------------- event stream

class Stream:
    """Global, time-ordered case events and per-cutoff recent-interaction tables (for TGN and DyGFormer)."""

    def __init__(self, cases, names):
        self.names = np.asarray(names)
        index = {c: i for i, c in enumerate(names)}
        self.N = len(names)
        rows = cases[cases.date < pd.Timestamp(2025, 1, 1)].sort_values(['date', 'case_id'])
        sections = sorted({str(c)[0] for cs in rows.sectors for c in cs if str(c)[:1].isalpha()})
        section = {s: i for i, s in enumerate(sections)}
        self.edge_dim = len(sections) + 1
        times, feats, years, members = [], [], [], []
        for r in rows.itertuples():
            m = sorted({index[c] for c in r.companies if c in index})
            if not m:
                continue
            f = np.zeros(self.edge_dim, dtype=np.float32)
            for code in r.sectors:
                if str(code)[:1] in section:
                    f[section[str(code)[:1]]] = 1.
            f[-1] = np.log1p(len(m)) / 5
            times.append((r.date - pd.Timestamp('1990-01-01')).days / 365.25 + 1990)
            feats.append(f)
            years.append(r.date.year)
            members.append(m)
        self.case_t = torch.tensor(times, dtype=torch.float32)
        self.case_f = torch.from_numpy(np.stack(feats))
        years = np.asarray(years)
        self.case_members, self.case_year = members, years
        self.events = {}
        for y in range(ORIGIN, 2025):
            ids = np.flatnonzero(years == y)
            if not len(ids):
                continue
            flat = [(i, local) for local, k in enumerate(ids) for i in members[k]]
            self.events[y] = dict(
                members=torch.tensor([a for a, _ in flat]), case_of=torch.tensor([b for _, b in flat]),
                t=self.case_t[ids], f=self.case_f[ids],
                size=torch.tensor([len(members[k]) for k in ids], dtype=torch.float32))
        # Recent-interaction snapshots at each cutoff (most recent first, -1 padded).
        history = [[] for _ in range(self.N)]
        cases_seen, partners = np.zeros(self.N), [set() for _ in range(self.N)]
        last = np.full(self.N, np.nan)
        self.snap, k = {}, 0
        for cutoff in range(ORIGIN + 1, 2026):
            while k < len(years) and years[k] < cutoff:
                t = times[k]
                for i in members[k]:
                    cases_seen[i] += 1
                    last[i] = t
                    for j in members[k]:
                        if j != i:
                            history[i].append((j, t, k))
                            partners[i].add(j)
                k += 1
            if cutoff < FIRST_TARGET:
                continue
            nb = np.full((self.N, K_DYG), -1, dtype=np.int64)
            nt = np.zeros((self.N, K_DYG), dtype=np.float32)
            nc = np.full((self.N, K_DYG), -1, dtype=np.int64)
            for i, h in enumerate(history):
                if h:
                    recent = h[-K_DYG:][::-1]
                    nb[i, :len(recent)] = [r[0] for r in recent]
                    nt[i, :len(recent)] = [r[1] for r in recent]
                    nc[i, :len(recent)] = [r[2] for r in recent]
            gap = np.where(np.isnan(last), 0., np.minimum(cutoff - np.nan_to_num(last, nan=cutoff), 35.) / 10)
            attr = np.column_stack([np.log1p(cases_seen) / 5, np.log1p([len(p) for p in partners]) / 5, gap])
            self.snap[cutoff] = dict(nb=torch.from_numpy(nb), nt=torch.from_numpy(nt), nc=torch.from_numpy(nc),
                                     attr=torch.from_numpy(attr.astype(np.float32)))

    def to_global(self, e):
        g = np.searchsorted(self.names, np.asarray(e['names']))
        if not np.array_equal(self.names[g], np.asarray(e['names'])):
            raise ValueError('Company names are not a subset of the global index')
        return g


def target_pairs(stream, e):
    g = stream.to_global(e)
    n = e['n']
    positive = np.array(sorted(e['positive_all']), dtype=np.int64)
    historical = np.setdiff1d(e['linked'], positive)
    return dict(n=n, g=g, positive=positive, historical=historical,
                pa=torch.from_numpy(g[positive // n]), pb=torch.from_numpy(g[positive % n]))


def random_pairs(n, count, rng, exclude):
    ab = np.sort(rng.integers(n, size=(2 * count + 64, 2)), axis=1)
    ab = ab[ab[:, 0] != ab[:, 1]]
    keys = np.unique(ab[:, 0].astype(np.int64) * n + ab[:, 1])
    keys = keys[~np.isin(keys, exclude)]
    return rng.permutation(keys)[:count]


def sample_negatives(target, rng, mixed):
    """One negative per positive: uniformly random known pairs, or half historical and half random."""
    p = len(target['positive'])
    exclude = np.union1d(target['positive'], target['historical'])
    if mixed and len(target['historical']):
        h = rng.choice(target['historical'], min(len(target['historical']), p - p // 2), replace=False)
        keys = np.r_[h, random_pairs(target['n'], p - len(h), rng, exclude)]
    else:
        keys = random_pairs(target['n'], p, rng, np.r_[target['positive']])
    n, g = target['n'], target['g']
    return torch.from_numpy(g[keys // n]), torch.from_numpy(g[keys % n])


class TimeEncoder(nn.Module):
    def __init__(self, dim, trainable=True):
        super().__init__()
        w = torch.from_numpy(1 / 10 ** np.linspace(-1, 2, dim)).float()
        if trainable:
            self.w, self.b = nn.Parameter(w), nn.Parameter(torch.zeros(dim))
        else:
            self.register_buffer('w', w)
            self.register_buffer('b', torch.zeros(dim))

    def forward(self, dt):
        return torch.cos(dt.unsqueeze(-1) * self.w + self.b)


# ----------------------------------------------------------------------------- Temporal Graph Network

class TGN(nn.Module):
    """Memory (GRU on case messages) + one-layer temporal graph attention + pair decoder (Rossi et al. 2020).

    Events arrive in yearly batches: at each target year the memory is updated with the previous year's cases,
    then pairs of the target year are scored, as TGN updates memory with the previous batch before predicting.
    """

    def __init__(self, edge_dim, d=DIM):
        super().__init__()
        self.d = d
        self.time = TimeEncoder(TIME_DIM)
        self.gru = nn.GRUCell(2 * d + TIME_DIM + edge_dim, d)
        kv = d + edge_dim + TIME_DIM
        self.query = nn.Linear(d + TIME_DIM, d)
        self.attention = nn.MultiheadAttention(d, 2, kdim=kv, vdim=kv, batch_first=True)
        self.merge = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, d))
        self.decoder = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def update(self, S, last, ev):
        if ev is None:
            return S, last
        m, c = ev['members'], ev['case_of']
        Sm = S[m]
        total = S.new_zeros((len(ev['t']), self.d)).index_add(0, c, Sm)
        others = (total[c] - Sm) / (ev['size'][c] - 1).clamp(min=1).unsqueeze(1)
        dt = torch.where(last[m] < 0, torch.zeros_like(last[m]), ev['t'][c] - last[m])
        message = torch.cat([Sm, others, self.time(dt), ev['f'][c]], 1)
        unique, inverse = torch.unique(m, return_inverse=True)
        count = torch.zeros(len(unique)).index_add(0, inverse, torch.ones(len(m)))
        mean = message.new_zeros((len(unique), message.shape[1])).index_add(0, inverse, message) / count[:, None]
        S = S.index_copy(0, unique, self.gru(mean, S[unique]))
        newest = torch.full((len(unique),), -1.).scatter_reduce(0, inverse, ev['t'][c], 'amax')
        return S, last.index_copy(0, unique, newest)

    def embed(self, S, nodes, snap, tau, case_f):
        nb, nt, nc = (snap[k][nodes, :K_TGN] for k in ('nb', 'nt', 'nc'))
        pad = nb < 0
        kv = torch.cat([S[nb.clamp(min=0)], case_f[nc.clamp(min=0)], self.time(tau - nt)], 2)
        kv = kv.masked_fill(pad.unsqueeze(2), 0.)
        kv = torch.cat([kv.new_zeros((len(nodes), 1, kv.shape[2])), kv], 1)  # null neighbour
        pad = torch.cat([pad.new_zeros((len(nodes), 1)), pad], 1)
        q = self.query(torch.cat([S[nodes], self.time(torch.zeros(len(nodes)))], 1)).unsqueeze(1)
        out, _ = self.attention(q, kv, kv, key_padding_mask=pad)
        return self.merge(torch.cat([S[nodes], out.squeeze(1)], 1))

    def pair(self, za, zb):
        return .5 * (self.decoder(torch.cat([za, zb], 1)) + self.decoder(torch.cat([zb, za], 1))).squeeze(1)

    def memory(self, stream, year):
        """Memory after every case dated before ``year``."""
        S, last = torch.zeros((stream.N, self.d)), torch.full((stream.N,), -1.)
        for y in range(ORIGIN, year):
            S, last = self.update(S, last, stream.events.get(y))
        return S


def fit_tgn(stream, targets, seed, mixed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TGN(stream.edge_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=NEURAL_LR)
    last_target, history = max(targets), []
    for _ in range(epochs):
        model.train()
        S, last, total = torch.zeros((stream.N, model.d)), torch.full((stream.N,), -1.), 0.
        for y in range(ORIGIN + 1, last_target + 1):
            if y not in targets:
                with torch.no_grad():
                    S, last = model.update(S, last, stream.events.get(y - 1))
                continue
            S_new, last_new = model.update(S, last, stream.events.get(y - 1))
            t = targets[y]
            na, nb = sample_negatives(t, rng, mixed)
            a, b = torch.cat([t['pa'], na]), torch.cat([t['pb'], nb])
            labels = torch.cat([torch.ones(len(t['pa'])), torch.zeros(len(na))])
            nodes, inverse = torch.unique(torch.cat([a, b]), return_inverse=True)
            z = model.embed(S_new, nodes, stream.snap[y], float(y), stream.case_f)
            logit = model.pair(z[inverse[:len(a)]], z[inverse[len(a):]])
            loss = F.binary_cross_entropy_with_logits(logit, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            S, last, total = S_new.detach(), last_new, total + loss.item()
        history.append(total / len(targets))
    return dict(model=model.eval(), loss=history)


# ----------------------------------------------------------------------------- DyGFormer

class DyGFormer(nn.Module):
    """Last-K interaction sequences, neighbour co-occurrence encoding, patching and a Transformer (Yu et al. 2023).

    The node part (neighbour, interaction and time channels) depends on one company only and is precomputed;
    the co-occurrence channel and the Transformer run for every scored pair.
    """

    def __init__(self, edge_dim, node_dim=3, c=CHANNEL):
        super().__init__()
        self.time = TimeEncoder(TIME_DIM, trainable=False)
        self.node_proj, self.edge_proj = nn.Linear(PATCH * node_dim, c), nn.Linear(PATCH * edge_dim, c)
        self.time_proj, self.co_proj = nn.Linear(PATCH * TIME_DIM, c), nn.Linear(PATCH * c, c)
        self.co = nn.Sequential(nn.Linear(1, c), nn.ReLU(), nn.Linear(c, c))
        d = 4 * c
        layer = nn.TransformerEncoderLayer(d, 2, 4 * d, dropout=.1, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Linear(d, d)
        self.decoder = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def node_part(self, nodes, snap, tau, case_f):
        B = len(nodes)
        seq = torch.cat([nodes[:, None], snap['nb'][nodes, :K_DYG - 1]], 1)
        pad = seq < 0
        dt = torch.cat([torch.zeros((B, 1), device=seq.device), tau - snap['nt'][nodes, :K_DYG - 1]], 1)
        edge = torch.cat([case_f.new_zeros((B, 1, case_f.shape[1])),
                          case_f[snap['nc'][nodes, :K_DYG - 1].clamp(min=0)]], 1)
        node = snap['attr'][seq.clamp(min=0)]
        timing = self.time(dt)
        patch = lambda x: x.masked_fill(pad.unsqueeze(2), 0.).reshape(B, K_DYG // PATCH, -1)
        tokens = torch.cat([self.node_proj(patch(node)), self.edge_proj(patch(edge)), self.time_proj(patch(timing))], 2)
        return seq, tokens

    def cooccurrence(self, su, sv):
        valid_u, valid_v = su >= 0, sv >= 0
        own = ((su[:, :, None] == su[:, None, :]) & valid_u[:, None, :]).sum(2)
        other = ((su[:, :, None] == sv[:, None, :]) & valid_v[:, None, :]).sum(2)
        counts = torch.stack([own, other], 2).float()
        encoded = self.co(counts.unsqueeze(3)).sum(2).masked_fill(~valid_u.unsqueeze(2), 0.)
        return self.co_proj(encoded.reshape(len(su), K_DYG // PATCH, -1))

    def forward(self, su, tu, sv, tv):
        xu = torch.cat([tu, self.cooccurrence(su, sv)], 2)
        xv = torch.cat([tv, self.cooccurrence(sv, su)], 2)
        h = self.transformer(torch.cat([xu, xv], 1))
        L = xu.shape[1]
        hu, hv = self.output(h[:, :L].mean(1)), self.output(h[:, L:].mean(1))
        return .5 * (self.decoder(torch.cat([hu, hv], 1)) + self.decoder(torch.cat([hv, hu], 1))).squeeze(1)


def fit_dygformer(stream, targets, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DyGFormer(stream.edge_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=NEURAL_LR)
    history = []
    for _ in range(epochs):
        model.train()
        total = 0.
        for y in rng.permutation(list(targets)):
            t = targets[y]
            na, nb = sample_negatives(t, rng, False)
            a, b = torch.cat([t['pa'], na]), torch.cat([t['pb'], nb])
            labels = torch.cat([torch.ones(len(t['pa'])), torch.zeros(len(na))])
            nodes, inverse = torch.unique(torch.cat([a, b]), return_inverse=True)
            seq, tokens = model.node_part(nodes, stream.snap[y], float(y), stream.case_f)
            ia, ib = inverse[:len(a)], inverse[len(a):]
            loss = F.binary_cross_entropy_with_logits(model(seq[ia], tokens[ia], seq[ib], tokens[ib]), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item()
        history.append(total / len(targets))
    return dict(model=model.eval(), loss=history)


# ----------------------------------------------------------------------------- partner-choice family

class FinalNet(cp.PartnerNet):
    """Partner-choice network with an optional joint activity head on the graph state."""

    def __init__(self, width, window, activity_head):
        super().__init__(width, window)
        self.activity = None
        if activity_head and window:
            self.activity = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
            nn.init.zeros_(self.activity[-1].weight)  # starts from the graph activity model's logits
            nn.init.zeros_(self.activity[-1].bias)

    def activity_logit(self, base, h):
        return base if self.activity is None else base + self.activity(h).squeeze(1)

    def full_score(self, x, a, b, h, logp, logq):
        return logp[a] + logp[b] + torch.logaddexp(logq[a], logq[b]) + self.compatibility(x, a, b, h)


def hard_pool(data, view, year, seed):
    e, v, store, logits = data.year(year)
    rng = np.random.default_rng(seed * 100003 + year)
    positive = np.array(sorted(e['positive_all']), dtype=np.int64)
    historical = np.setdiff1d(e['linked'], positive)
    if len(historical):
        historical = rng.choice(historical, min(len(historical), 4 * HARD_NEGATIVES), replace=False)
    rand = random_pairs(e['n'], 4 * HARD_NEGATIVES, rng, np.r_[e['linked'], positive])
    keys = np.r_[positive, historical, rand]
    return keys, len(positive), view.features(e, v, store, logits, keys)


def fit_partner(data, view, config, years, seed, epochs):
    window, head, hard = PARTNER[config]
    rows = {t: cp.year_rows(view, t) for t in years}
    rows = {t: r for t, r in rows.items() if r['y'].any()}
    scaler = StandardScaler().fit(np.concatenate([r['x'] for r in rows.values()]))
    mean, scale = (torch.tensor(a, dtype=torch.float32) for a in (scaler.mean_, scaler.scale_))
    z = {t: (torch.from_numpy(r['x']) - mean) / scale for t, r in rows.items()}
    graphs = {t: data.graphs(t, window_for(t, window)) for t in rows} if window else {}
    labels = {t: torch.from_numpy(data.store[t]['y'].astype(np.float32)) for t in rows}
    pools = {}
    if hard:
        for t in rows:
            keys, p, x = hard_pool(data, view, t, seed)
            n = data.examples[t]['n']
            pools[t] = (torch.from_numpy(keys // n), torch.from_numpy(keys % n), p, (torch.from_numpy(x) - mean) / scale)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FinalNet(z[next(iter(z))].shape[1], window, head)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PARTNER_LR, weight_decay=.001)
    history = []
    for _ in range(epochs):
        model.train()
        total = 0.
        for t in rng.permutation(list(rows)):
            optimizer.zero_grad(set_to_none=True)
            h = model.encoder(graphs[t]) if window else None
            loss = cp.listwise_loss(model, rows[t], z[t], h)
            base = rows[t]['activity']
            activity = model.activity_logit(base, h)
            if model.activity is not None:
                loss = loss + F.binary_cross_entropy_with_logits(activity, labels[t])
            if hard and pools[t][2]:
                a, b, p, x = pools[t]
                negative = rng.choice(np.arange(p, len(a)), min(2 * HARD_NEGATIVES, len(a) - p), replace=False)
                take = torch.from_numpy(np.r_[np.arange(p), negative])
                n = len(base)
                logp = F.logsigmoid(activity)
                logq = F.logsigmoid(model.partner_logit(torch.arange(n), h, base))
                s = model.full_score(x[take], a[take], b[take], h, logp, logq)
                loss = loss + hard * F.softplus(s[p:][None, :] - s[:p][:, None]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item()
        history.append(total / len(rows))
    return dict(model=model.eval(), mean=mean, scale=scale, window=window, loss=history)


def fit_logistic(data, view, years, seed):
    xs, ys = [], []
    for t in years:
        e, v, store, logits = data.year(t)
        keys, y = apl.training_keys(e, store['y'], seed * 10000 + t, 'mixed')
        if y.any():
            xs.append(view.features(e, v, store, logits, keys))
            ys.append(y)
    x, y = np.concatenate(xs), np.concatenate(ys)
    scaler = StandardScaler().fit(x)
    return dict(scaler=scaler, model=LogisticRegression(C=1., max_iter=5000).fit(scaler.transform(x), y))


# ----------------------------------------------------------------------------- scoring and evaluation

def make_scorer(data, stream, year, fitted, logits, device, log):
    e, v, store = data.examples[year], data.extras[year], data.store[year]
    n, g = e['n'], stream.to_global(e)
    seeds = sorted(logits)
    partner = {}
    with torch.no_grad():
        for (config, seed), entry in fitted['partner'].items():
            model = entry['model']
            h = model.encoder(data.graphs(year, window_for(year, entry['window']))) if entry['window'] else None
            base = torch.from_numpy(logits[seed][year].astype(np.float32))
            logp = F.logsigmoid(model.activity_logit(base, h)).double().numpy()
            logq = F.logsigmoid(model.partner_logit(torch.arange(n), h, base)).double().numpy()
            partner[(config, seed)] = (entry, h, logp, logq)
        tgn = {}
        for (config, seed), entry in fitted['tgn'].items():
            model = entry['model']
            nodes = torch.from_numpy(g)
            tgn[(config, seed)] = (model, model.embed(model.memory(stream, year), nodes, stream.snap[year], float(year),
                                                      stream.case_f))
        dyg = {}
        snap = {k: v.to(device) for k, v in stream.snap[year].items()}
        case_f = stream.case_f.to(device)
        for seed, entry in fitted['dyg'].items():
            model = entry['model'].to(device)
            parts = [model.node_part(torch.from_numpy(g[i:i + 4096]).to(device), snap, float(year), case_f)
                     for i in range(0, n, 4096)]
            dyg[seed] = (model, torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]))
    log('scorer ready', year)
    linked, frequency, recency = e['linked'], e['frequency'], e['pair_recency']

    @torch.no_grad()
    def score(keys):
        a, b = keys // n, keys % n
        base = data.features(e, v, store, logits[seeds[0]][year], keys)
        spectral = data.spectral_features(year, keys)
        xs = {}
        for s in seeds:
            la, lb = logits[s][year][a], logits[s][year][b]
            x = base.copy()
            x[:, -3], x[:, -2], x[:, -1] = np.minimum(la, lb), np.maximum(la, lb), la + lb
            xs[s] = np.hstack([x, spectral]).astype(np.float32)
        ai, bi = torch.from_numpy(a), torch.from_numpy(b)
        out = {}
        for (config, s), (entry, h, logp, logq) in partner.items():
            x = (torch.from_numpy(xs[s]) - entry['mean']) / entry['scale']
            compat = entry['model'].compatibility(x, ai, bi, h).double().numpy()
            out[f'{config}_seed{s}'] = logp[a] + logp[b] + np.logaddexp(logq[a], logq[b]) + compat
        for s, entry in fitted['logistic'].items():
            out[f'logistic_seed{s}'] = entry['model'].decision_function(entry['scaler'].transform(xs[s]))
        for (config, s), (model, z) in tgn.items():
            out[f'{config}_seed{s}'] = model.pair(z[ai], z[bi]).double().numpy()
        for s, (model, seq, tokens) in dyg.items():
            parts = []
            for i in range(0, len(a), 32768):
                da, db = ai[i:i + 32768].to(device), bi[i:i + 32768].to(device)
                parts.append(model(seq[da], tokens[da], seq[db], tokens[db]).cpu().double())
            out[f'dygformer_seed{s}'] = torch.cat(parts).numpy()
        i = np.minimum(np.searchsorted(linked, keys), len(linked) - 1)
        hit = linked[i] == keys
        out['edgebank_inf'] = hit.astype(np.float64)
        out['edgebank_3yr'] = (hit & (recency[i] >= 1 / 3 - 1e-9)).astype(np.float64)
        out['count'] = np.where(hit, frequency[i], 0.)
        return out

    return score


def evaluate(e, score, thresholds=None, limit=None, log=print):
    """Exact full-population curves. Positives are scored directly; full-pass positive scores are checked against
    them (tolerance 1e-4) and replaced by them so curves are consistent. Also returns literature-scale metrics."""
    thresholds = thresholds or {}
    pos = {t: fp.positives(e, t) for t in TASKS}
    pos_scores = {}
    for task, keys in pos.items():
        for name, s in score(keys).items():
            pos_scores.setdefault(name, {})[task] = np.asarray(s, dtype=np.float64)
    levels, ge, gt = {}, {}, {}
    for name, views in pos_scores.items():
        views['any'] = np.r_[views['first_time'], views['repeat']]
        levels[name] = {t: fp.score_levels(s, thresholds.get(name, {}).get(t)) for t, s in views.items()}
        ge[name] = {t: np.zeros(len(l), dtype=np.int64) for t, l in levels[name].items()}
        gt[name] = {t: np.zeros(len(l), dtype=np.int64) for t, l in levels[name].items()}
    sizes, repeat_scores, drift = dict.fromkeys(TASKS, 0), {name: [] for name in pos_scores}, 0.
    seen = {t: np.zeros(len(k), dtype=bool) for t, k in pos.items()}
    for task in TASKS:
        keys_pos = pos[task]
        for index, batch in enumerate(fp.candidate_batches(e, task)):
            if limit and index >= limit:
                break
            sizes[task] += len(batch)
            j = np.minimum(np.searchsorted(keys_pos, batch), max(len(keys_pos) - 1, 0))
            hit = keys_pos[j] == batch if len(keys_pos) else np.zeros(len(batch), dtype=bool)
            seen[task][j[hit]] = True
            for name, s in score(batch).items():
                s = np.array(s, dtype=np.float64)
                if not np.isfinite(s).all():
                    raise ValueError(f'Nonfinite scores from {name}')
                if hit.any():
                    drift = max(drift, float(np.abs(s[hit] - pos_scores[name][task][j[hit]]).max()))
                    s[hit] = pos_scores[name][task][j[hit]]
                for t in (task, 'any'):
                    ge[name][t] += counts_at_levels(s, levels[name][t])
                    gt[name][t] += counts_at_levels(s, np.nextafter(levels[name][t], np.inf))
                if task == 'repeat':
                    repeat_scores[name].append(s)
            if (index + 1) % 100 == 0:
                log('scored', task, sizes[task])
    if drift > 1e-4:
        raise ValueError(f'Positive scores differ between direct and batch scoring by {drift}')
    if limit:  # smoke test only: count positives outside the scanned batches so curves stay consistent
        for task in TASKS:
            sizes[task] += int((~seen[task]).sum())
            for name in pos_scores:
                s = pos_scores[name][task][~seen[task]]
                for t in (task, 'any'):
                    ge[name][t] += counts_at_levels(s, levels[name][t])
                    gt[name][t] += counts_at_levels(s, np.nextafter(levels[name][t], np.inf))
    elif not seen['first_time'].all() or not seen['repeat'].all():
        raise ValueError('Some positives were not found in the population')
    if not limit:
        for task in TASKS:
            if sizes[task] != fp.candidate_count(e, task):
                raise ValueError(f'Incomplete {task} population')
    sizes['any'] = sizes['first_time'] + sizes['repeat']
    curves, metrics, literature = {}, {}, {}
    repeat_negative = ~np.isin(e['linked'], pos['repeat'])
    for name, views in pos_scores.items():
        curves[name], metrics[name] = {}, {}
        for task, positives in views.items():
            curve = fp.ranking_curve(positives, levels[name][task], ge[name][task], sizes[task])
            curves[name][task] = curve
            threshold = thresholds.get(name, {}).get(task)
            if threshold is None:
                threshold = fp.best_threshold(curve)['threshold']
            i = int(np.flatnonzero(levels[name][task] == threshold)[0])
            metrics[name][task] = dict(threshold=float(threshold), average_precision=curve['average_precision'],
                                       candidates=sizes[task], positives=len(positives),
                                       **fp.confusion_metrics(curve['true_positive'][i], curve['predicted_counts'][i],
                                                              len(positives), sizes[task]))
        literature[name] = literature_metrics(levels[name]['any'], ge[name]['any'], gt[name]['any'], views,
                                              sizes['any'], np.concatenate(repeat_scores[name]) if not limit else None,
                                              repeat_negative)
    return curves, metrics, literature, dict(drift=drift, positive_scores=pos_scores, repeat_scores=repeat_scores)


def literature_metrics(levels, ge, gt, views, total, repeat_all, repeat_negative):
    positives = views['any']
    P, n_neg = len(positives), total - len(positives)
    ordered = np.sort(positives)
    pos_ge = P - np.searchsorted(ordered, levels, 'left')
    pos_gt = P - np.searchsorted(ordered, levels, 'right')
    neg_ge, neg_gt = ge - pos_ge, gt - pos_gt
    where = np.searchsorted(-levels, -positives)
    q = (neg_gt[where] + .5 * (neg_ge[where] - neg_gt[where])) / n_neg
    out = dict(roc_auc=float(1 - q.mean()), ap_1to1_random=sampled_ap(q))
    if repeat_all is not None:
        negative = np.sort(repeat_all[repeat_negative])

        def quantile(x):
            right, left = np.searchsorted(negative, x, 'right'), np.searchsorted(negative, x, 'left')
            return (len(negative) - right + .5 * (right - left)) / len(negative)

        qa = quantile(positives)
        out.update(hist_roc_auc=float(1 - qa.mean()), hist_ap_1to1=sampled_ap(qa),
                   hist_roc_first_time=float(1 - quantile(views['first_time']).mean()),
                   hist_roc_repeat=float(1 - quantile(views['repeat']).mean()))
    return out


# ----------------------------------------------------------------------------- driver

def split_name(name):
    if name in SEEDLESS:
        return name, None
    config, seed = name.rsplit('_seed', 1)
    return config, int(seed)


def run_year(data, stream, year, seeds, epochs, limit, device, out):
    folder = out / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    tag = 'seed' + '_'.join(map(str, seeds))
    started = time.monotonic()
    log = lambda *a: print(year, *a, round(time.monotonic() - started), flush=True)
    validation = year - 1
    years = list(range(FIRST_TARGET, validation))
    activity, activity_scores = choose_activity(data, validation)
    logits = {s: pt.load_logits(data.base, activity, s) for s in seeds}
    log('activity source', activity, activity_scores)
    view = pp.SpectralView(data)
    targets = {t: target_pairs(stream, data.examples[t]) for t in years}
    fitted, losses = dict(partner={}, logistic={}, tgn={}, dyg={}), {}
    for s in seeds:
        data.use_activity(activity, s)
        for config in PARTNER:
            entry = fitted['partner'][(config, s)] = fit_partner(data, view, config, years, s, epochs['partner'])
            losses[f'{config}_seed{s}'] = entry['loss']
            log('fitted', config, s, round(entry['loss'][-1], 4))
        fitted['logistic'][s] = fit_logistic(data, view, years, s)
        log('fitted logistic', s)
        for config, mixed in (('tgn', False), ('tgn_mixed', True)):
            entry = fitted['tgn'][(config, s)] = fit_tgn(stream, targets, s, mixed, epochs['neural'])
            losses[f'{config}_seed{s}'] = entry['loss']
            log('fitted', config, s, round(entry['loss'][-1], 4))
        entry = fitted['dyg'][s] = fit_dygformer(stream, targets, s, epochs['neural'])
        losses[f'dygformer_seed{s}'] = entry['loss']
        log('fitted dygformer', s, round(entry['loss'][-1], 4))
    if not limit:
        torch.save({k: {key: (m['model'].state_dict() if 'model' in m and isinstance(m['model'], nn.Module) else None)
                        for key, m in group.items()} for k, group in fitted.items() if k != 'logistic'},
                   folder / f'checkpoints_{tag}.pt')
        with (folder / f'logistic_{tag}.pkl').open('wb') as f:
            pickle.dump(fitted['logistic'], f)

    score = make_scorer(data, stream, validation, fitted, logits, device, log)
    vcurves, vmetrics, vlit, vextra = evaluate(data.examples[validation], score, limit=limit, log=log)
    thresholds = {name: float(fp.best_threshold(c['any'])['threshold']) for name, c in vcurves.items()}
    fp.atomic_json(folder / f'validation_{tag}.json', dict(
        validation_year=validation, training_target_years=[years[0], years[-1]], activity_source=activity,
        activity_validation_ap=activity_scores, thresholds=thresholds, metrics=vmetrics, literature=vlit,
        curves={k: {'any': c['any']} for k, c in vcurves.items()}, drift=vextra['drift'], losses=losses,
        settings=dict(partner=PARTNER, hidden=HIDDEN, partner_epochs=epochs['partner'], neural_epochs=epochs['neural'],
                      neural_lr=NEURAL_LR, dim=DIM, k_tgn=K_TGN, k_dyg=K_DYG, patch=PATCH, channel=CHANNEL,
                      hard_negatives=HARD_NEGATIVES, limit=limit),
        input_sha256=data.base.source_sha256))
    log('validation complete')

    score = make_scorer(data, stream, year, fitted, logits, device, log)
    frozen = {name: {t: th for t in ('any',) + TASKS} for name, th in thresholds.items()}
    curves, metrics, lit, extra = evaluate(data.examples[year], score, frozen, limit=limit, log=log)
    rows = []
    for name, views in metrics.items():
        config, seed = split_name(name)
        for population, r in views.items():
            rows.append(dict(model=LABELS[config], config=config, seed=seed, year=year, population=population,
                             validation_average_precision=vmetrics[name]['any']['average_precision'],
                             validation_f1=vmetrics[name]['any']['f1'], **r,
                             **(lit[name] if population == 'any' else {})))
    fp.atomic_json(folder / f'test_{tag}.json', dict(rows=rows, curves=curves, drift=extra['drift']))
    np.savez_compressed(folder / f'test_scores_{tag}.npz', linked=data.examples[year]['linked'],
                        **{f'{k}__{t}': v for k, views in extra['positive_scores'].items() for t, v in views.items()},
                        **{f'{k}__repeat_all': np.concatenate(v) for k, v in extra['repeat_scores'].items() if v})
    log('test complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', type=int, nargs='+', choices=YEARS, default=YEARS)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--smoke', action='store_true', help='2 epochs, 3 batches per population, separate folder')
    args = parser.parse_args()
    out = OUT / 'smoke' if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    epochs = dict(partner=2, neural=2) if args.smoke else dict(partner=PARTNER_EPOCHS, neural=NEURAL_EPOCHS)
    with threadpool_limits(limits=args.threads):
        data = gb.BoostData(apl.Data())
        stream = Stream(data.cases, data.examples[2025]['names'])
        for year in args.years:
            run_year(data, stream, year, args.seeds, epochs, 3 if args.smoke else None, device, out)


if __name__ == '__main__':
    main()
