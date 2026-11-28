"""Per-forecast tuned comparison: both proposed models, the merged model and the paper methods, on our data.

Protocol (per forecast T in 2015, 2020, 2025; seeds 42-44; one process per forecast and seed):
- Every candidate configuration is trained once on target years 1998 .. T-2 (inputs strictly before each
  target year), scored on every eligible pair of the validation year T-1 and of the test year T.
- Each configuration's combined-F1 threshold comes from its own validation scores and is frozen for test.
- Hyperparameters are chosen separately for each forecast and model family by a rule fixed in advance:
  lowest mean rank over validation full-population AP, validation ROC-AUC and validation historical-negative
  ROC-AUC (each averaged over seeds); ties go to validation AP. Test results are only looked up afterwards.
- One output for any next-year connection; first-time and repeated pairs are trained together.

Families and grids:
- proposal1  Activity-Gated Partner-Choice Temporal Graph Neural Network: joint activity tower, "ready for a new
             partner" company features, 7- and 10-year partner towers, activity-gated pair-history tower,
             historical-negative training; candidate = ensemble of the 7- and 10-year models,
             historical-negative weight in {0.5, 1}.
- proposal2  Case-Level Partner-Choice Temporal Graph Neural Network with dated company evidence: 10-year
             company-case-sector encoder, symmetric pair decoder with activity, time-decayed shared neighbours,
             case-size-weighted and time-decayed joint history; hidden size in {32, 48}.
- merged     Full-History Partner-Choice Temporal Graph Network (all years since 1990, joint activity head,
             historical-negative training); weight in {0.5, 1}.
- control    feature-only partner-choice network with historical-negative training; weight in {0.5, 1}.
- ablation   merged model without historical-negative training (fixed).
- earlier    earlier best: 10-year partner-choice, spectral, unnormalised (fixed).
- logistic   Joint Logistic Regression, C in {0.1, 1}.
- tgn        Temporal Graph Network, memory size {64, 128} x negatives {random, historical+random}.
- dygformer  DyGFormer, negatives {random, historical+random}.
- edgebank   EdgeBank unlimited memory or 3-year window; count = number of earlier joint cases (fixed).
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

from src import any_pair_loss_trial as apl, full_population as fp, graph_boost_trial as gb
from src import final_model_trial as fm, pmp_activity_trial as pt
from src.any_pair_loss_metrics import TASKS
from src.temporal_graph_anypair import choose_activity

OUT = fp.ROOT / 'results/analysis/final_tuned'
YEARS, SEEDS = fm.YEARS, fm.SEEDS
READY = 5
EVIDENCE = 4

PARTNER = {}
for h in (.5, 1.):
    tag = 'h05' if h == .5 else 'h1'
    for w in (7, 10):
        PARTNER[f'p1_w{w}_{tag}'] = dict(family='proposal1', window=w, head=True, hard=h, hidden=32, ready=True,
                                         gated=True, evidence=False)
    PARTNER[f'merged_{tag}'] = dict(family='merged', window='full', head=True, hard=h, hidden=32, ready=False,
                                    gated=False, evidence=False)
    PARTNER[f'control_{tag}'] = dict(family='control', window=None, head=False, hard=h, hidden=32, ready=False,
                                     gated=False, evidence=False)
for d in (32, 48):
    PARTNER[f'p2_d{d}'] = dict(family='proposal2', window=10, head=False, hard=0., hidden=d, ready=False,
                               gated=False, evidence=True)
PARTNER['ablation'] = dict(family='ablation', window='full', head=True, hard=0., hidden=32, ready=False,
                           gated=False, evidence=False)
PARTNER['earlier'] = dict(family='earlier', window=10, head=False, hard=0., hidden=32, ready=False,
                          gated=False, evidence=False)
ENSEMBLES = {'p1_ens_h05': ('p1_w7_h05', 'p1_w10_h05'), 'p1_ens_h1': ('p1_w7_h1', 'p1_w10_h1')}
LOGISTIC = {'logistic_c01': .1, 'logistic_c1': 1.}
TGN = {f'tgn_d{d}_{n}': (d, n == 'mixed') for d in (64, 128) for n in ('random', 'mixed')}
DYG = {'dyg_random': False, 'dyg_mixed': True}
SEEDLESS = {'edgebank_inf': 'edgebank', 'edgebank_3yr': 'edgebank', 'count': 'count'}

FAMILY_LABEL = {
    'proposal1': 'Activity-Gated Partner-Choice Temporal Graph Neural Network (proposal 1)',
    'proposal2': 'Case-Level Partner-Choice Temporal Graph Neural Network with dated company evidence (proposal 2)',
    'merged': 'Full-History Partner-Choice Temporal Graph Network (merged proposal)',
    'control': 'Feature-only partner-choice network with historical-negative training (matched control)',
    'ablation': 'Full-History Partner-Choice Temporal Graph Network without historical-negative training (ablation)',
    'earlier': 'Partner-Choice Temporal Graph Neural Network, 10-year, spectral (earlier best, re-run)',
    'logistic': 'Joint Logistic Regression',
    'tgn': 'Temporal Graph Network (Rossi et al. 2020)',
    'dygformer': 'DyGFormer (Yu et al. 2023)',
    'edgebank': 'EdgeBank (Poursafaei et al. 2022)',
    'count': 'Memory baseline: number of earlier joint cases',
    'proposal1_member': 'Proposal 1 single-window member (diagnostic)',
}


def family_of(config):
    if config in PARTNER:
        return PARTNER[config]['family'] if PARTNER[config]['family'] != 'proposal1' else 'proposal1_member'
    if config in ENSEMBLES:
        return 'proposal1'
    if config in LOGISTIC:
        return 'logistic'
    if config in TGN:
        return 'tgn'
    if config in DYG:
        return 'dygformer'
    return SEEDLESS[config]


# ----------------------------------------------------------------------------- extra company and pair evidence

class Evidence:
    """'Ready for a new partner' company features and dated joint-history pair features, cutoff-safe."""

    def __init__(self, data, stream):
        self.data, self.stream = data, stream
        self.ready = self._ready()
        self.pair_cache = {}

    def _ready(self):
        s = self.stream
        events = [[] for _ in range(s.N)]  # (t, new partners met, repeat partners met)
        partners = [set() for _ in range(s.N)]
        rows = s.case_members
        out, k = {}, 0
        for cutoff in range(fm.ORIGIN + 1, 2026):
            while k < len(rows) and s.case_year[k] < cutoff:
                t, members = float(s.case_t[k]), rows[k]
                for i in members:
                    others = [j for j in members if j != i]
                    new = sum(j not in partners[i] for j in others)
                    events[i].append((t, new, len(others) - new))
                    partners[i].update(others)
                k += 1
            if cutoff < fm.FIRST_TARGET:
                continue
            x = np.zeros((s.N, READY), dtype=np.float32)
            for i, ev in enumerate(events):
                if not ev:
                    x[i, 3:] = 1.
                    continue
                arr = np.asarray(ev, dtype=np.float64)
                meets = arr[:, 1].sum() + arr[:, 2].sum()
                recent = arr[:, 0] >= cutoff - 3
                last_new = arr[arr[:, 1] > 0, 0]
                last_rep = arr[arr[:, 2] > 0, 0]
                x[i] = [arr[:, 1].sum() / meets if meets else 0., np.log1p(arr[recent, 1].sum()) / 3,
                        np.log1p(arr[recent, 2].sum()) / 3,
                        min(cutoff - last_new.max(), 10.) / 10 if len(last_new) else 1.,
                        min(cutoff - last_rep.max(), 10.) / 10 if len(last_rep) else 1.]
            out[cutoff] = x
        return out

    def company(self, year):
        return self.ready[year][self.stream.to_global(self.data.examples[year])]

    def pair_history(self, year):
        """[log count, recency, log case-size-weighted count, log time-decayed count] aligned with e['linked']."""
        if year not in self.pair_cache:
            e = self.data.examples[year]
            n, index = e['n'], {c: i for i, c in enumerate(e['names'])}
            cases = self.data.cases[self.data.cases.date < pd.Timestamp(year, 1, 1)]
            acc = {}
            for companies, date in zip(cases.companies, cases.date):
                m = sorted({index[c] for c in companies if c in index})
                if len(m) < 2:
                    continue
                t = (date - pd.Timestamp('1990-01-01')).days / 365.25 + 1990
                w, decay = 1 / (len(m) - 1), np.exp(-(year - t) / 5)
                for x in range(len(m)):
                    for y in range(x + 1, len(m)):
                        r = acc.setdefault(m[x] * n + m[y], [0., -1e9, 0., 0.])
                        r[0] += 1; r[1] = max(r[1], t); r[2] += w; r[3] += decay
            linked = e['linked']
            table = np.array([acc[int(k)] for k in linked], dtype=np.float64).reshape(-1, 4)
            self.pair_cache[year] = np.column_stack([np.log1p(table[:, 0]), 1 / np.maximum(.5, year - table[:, 1]),
                                                     np.log1p(table[:, 2]), np.log1p(table[:, 3])]).astype(np.float32)
        return self.pair_cache[year]

    def pair(self, year, keys):
        linked = self.data.examples[year]['linked']
        table = self.pair_history(year)
        i = np.minimum(np.searchsorted(linked, keys), max(len(linked) - 1, 0))
        hit = (linked[i] == keys) if len(linked) else np.zeros(len(keys), dtype=bool)
        out = np.zeros((len(keys), EVIDENCE), dtype=np.float32)
        out[hit] = table[i[hit]]
        return out

    def ready_pair(self, year, keys, company=None):
        company = self.company(year) if company is None else company
        n = self.data.examples[year]['n']
        ra, rb = company[keys // n], company[keys % n]
        return np.hstack([ra + rb, np.abs(ra - rb)]).astype(np.float32)


class View:
    """Pair features = 44 historical + 6 spectral (+ 10 readiness) (+ 4 dated joint-history)."""

    def __init__(self, data, evidence, ready, dated):
        self.data, self.evidence, self.ready, self.dated = data, evidence, ready, dated

    def year(self, year):
        return self.data.year(year)

    def features(self, e, v, store, logits, keys):
        parts = [self.data.features(e, v, store, logits, keys), self.data.spectral_features(e['year'], keys)]
        if self.ready:
            parts.append(self.evidence.ready_pair(e['year'], keys))
        if self.dated:
            parts.append(self.evidence.pair(e['year'], keys))
        return np.hstack(parts).astype(np.float32)


# ----------------------------------------------------------------------------- partner-choice family

class PartnerModel(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        from src.temporal_residual import TemporalCaseEncoder

        hidden, window = cfg['hidden'], cfg['window']
        self.ready_dim = READY if cfg['ready'] else 0
        self.encoder = TemporalCaseEncoder(hidden, True) if window else None
        self.pair = nn.Sequential(nn.Linear(width + (2 * hidden if window else 0), hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))
        base = (hidden if window else 1) + self.ready_dim
        self.propensity = nn.Sequential(nn.Linear(base, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.activity = None
        if cfg['head'] and window:
            self.activity = nn.Sequential(nn.Linear(hidden + self.ready_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.activity[-1].weight)
            nn.init.zeros_(self.activity[-1].bias)
        self.history = None
        if cfg['gated']:
            self.history = nn.Sequential(nn.Linear(EVIDENCE, 16), nn.ReLU(), nn.Linear(16, 1))
            self.gate = nn.Parameter(torch.tensor([1., 0.]))

    def company(self, h, base, ready):
        z = h if h is not None else base[:, None]
        return torch.cat([z, ready], 1) if self.ready_dim else z

    def activity_logit(self, base, h, ready):
        if self.activity is None:
            return base
        return base + self.activity(self.company(h, base, ready)).squeeze(1)

    def partner_logit(self, h, base, ready):
        return self.propensity(self.company(h, base, ready)).squeeze(1)

    def compatibility(self, x, a, b, h, hist=None, act=None):
        if h is not None:
            x = torch.cat((x, h[a] * h[b], (h[a] - h[b]).abs()), dim=1)
        s = self.pair(x).squeeze(1)
        if self.history is not None:
            gate = torch.sigmoid(self.gate[0] * torch.minimum(act[a], act[b]) + self.gate[1])
            zero = self.history(hist.new_zeros((1, EVIDENCE))).squeeze()
            s = s + gate * (self.history(hist).squeeze(1) - zero)
        return s


def listwise(model, rows, z, h, hist, act, base, ready):
    m = len(rows['act'])
    ii, jj = torch.from_numpy(rows['i']), torch.from_numpy(rows['j'])
    a, b = torch.from_numpy(rows['act'][rows['i']]), torch.from_numpy(rows['act'][rows['j']])
    s = model.compatibility(z, a, b, h, hist, act)
    S = s.new_full((m, m), float('-inf')).index_put((ii, jj), s).index_put((jj, ii), s)
    positive = torch.zeros((m, m), dtype=torch.bool)
    yy = torch.from_numpy(rows['y'])
    positive[ii[yy], jj[yy]] = True
    positive[jj[yy], ii[yy]] = True
    has = positive.any(1)
    loss = s.new_zeros(())
    if has.any():
        loss = (torch.logsumexp(S[has], 1) - torch.logsumexp(S[has].masked_fill(~positive[has], float('-inf')), 1)).mean()
    q = model.partner_logit(h, base, ready)[torch.from_numpy(rows['act'])]
    return loss + F.binary_cross_entropy_with_logits(q, torch.from_numpy(rows['has_partner']))


def fit_partner(data, evidence, config, years, seed, epochs, *, view=None, log_epoch=None,
                model_class=None):
    from src import case_partner_graph as cp

    cfg = PARTNER[config]
    if view is None:
        view = View(data, evidence, cfg['ready'], cfg['evidence'])
    rows = {t: cp.year_rows(view, t) for t in years}
    rows = {t: r for t, r in rows.items() if r['y'].any()}
    scaler = StandardScaler().fit(np.concatenate([r['x'] for r in rows.values()]))
    mean, scale = (torch.tensor(a, dtype=torch.float32) for a in (scaler.mean_, scaler.scale_))
    z = {t: (torch.from_numpy(r['x']) - mean) / scale for t, r in rows.items()}
    window = cfg['window']
    graphs = {t: data.graphs(t, fm.window_for(t, window)) for t in rows} if window else {}
    labels = {t: torch.from_numpy(data.store[t]['y'].astype(np.float32)) for t in rows}
    ready = {t: torch.from_numpy(evidence.company(t)) for t in rows}
    hist = {}
    if cfg['gated']:
        for t, r in rows.items():
            n = r['n']
            keys = r['act'][r['i']].astype(np.int64) * n + r['act'][r['j']]
            hist[t] = torch.from_numpy(evidence.pair(t, keys))
    pools = {}
    if cfg['hard']:
        for t in rows:
            keys, p, x = fm.hard_pool(data, view, t, seed)
            n = data.examples[t]['n']
            pools[t] = (torch.from_numpy(keys // n), torch.from_numpy(keys % n), p,
                        (torch.from_numpy(x) - mean) / scale, torch.from_numpy(evidence.pair(t, keys)))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model_type = PartnerModel if model_class is None else model_class
    model = model_type(z[next(iter(z))].shape[1], cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=fm.PARTNER_LR, weight_decay=.001)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.
        for t in rng.permutation(list(rows)):
            optimizer.zero_grad(set_to_none=True)
            h = model.encoder(graphs[t]) if window else None
            base = rows[t]['activity']
            act = model.activity_logit(base, h, ready[t])
            loss = listwise(model, rows[t], z[t], h, hist.get(t), act, base, ready[t])
            if model.activity is not None:
                loss = loss + F.binary_cross_entropy_with_logits(act, labels[t])
            if cfg['hard'] and pools[t][2]:
                a, b, p, x, ph = pools[t]
                negative = rng.choice(np.arange(p, len(a)), min(2 * fm.HARD_NEGATIVES, len(a) - p), replace=False)
                take = torch.from_numpy(np.r_[np.arange(p), negative])
                logp = F.logsigmoid(act)
                logq = F.logsigmoid(model.partner_logit(h, base, ready[t]))
                at, bt = a[take], b[take]
                s = logp[at] + logp[bt] + torch.logaddexp(logq[at], logq[bt]) + \
                    model.compatibility(x[take], at, bt, h, ph[take], act)
                loss = loss + cfg['hard'] * F.softplus(s[p:][None, :] - s[:p][:, None]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item()
        history.append(total / len(rows))
        if log_epoch is not None:
            log_epoch(epoch + 1, history[-1])
    return dict(model=model.eval(), mean=mean, scale=scale, cfg=cfg, loss=history)


# ----------------------------------------------------------------------------- paper baselines with options

def fit_tgn(stream, targets, seed, d, mixed, epochs):
    saved = fm.TGN.__init__.__defaults__
    model_entry = None
    fm.TGN.__init__.__defaults__ = (d,)
    try:
        model_entry = fm.fit_tgn(stream, targets, seed, mixed, epochs)
    finally:
        fm.TGN.__init__.__defaults__ = saved
    return model_entry


class DyGFormer(fm.DyGFormer):
    """DyGFormer with padding patches masked out of attention and pooling.

    Training uses the padded sequences with a key-padding mask. Scoring groups pairs by their numbers of real
    patches and drops the padding, which gives the same outputs at a fraction of the cost, so every eligible pair
    can still be scored exactly.
    """

    def node_part(self, nodes, snap, tau, case_f):
        seq, tokens = super().node_part(nodes, snap, tau, case_f)
        npatch = ((seq >= 0).sum(1) + fm.PATCH - 1) // fm.PATCH
        return seq, tokens, npatch

    def cooccur(self, su, sv, patches):
        """Neighbour co-occurrence channel for sequences truncated to ``patches`` patches."""
        valid_u, valid_v = su >= 0, sv >= 0
        own = ((su[:, :, None] == su[:, None, :]) & valid_u[:, None, :]).sum(2)
        other = ((su[:, :, None] == sv[:, None, :]) & valid_v[:, None, :]).sum(2)
        encoded = self.co(torch.stack([own, other], 2).float().unsqueeze(3)).sum(2)
        encoded = encoded.masked_fill(~valid_u.unsqueeze(2), 0.)
        return self.co_proj(encoded.reshape(len(su), patches, -1))

    def pool(self, h, valid):
        w = valid.float().unsqueeze(2)
        return self.output((h * w).sum(1) / w.sum(1))

    def decode(self, hu, hv):
        return .5 * (self.decoder(torch.cat([hu, hv], 1)) + self.decoder(torch.cat([hv, hu], 1))).squeeze(1)

    def forward(self, su, tu, nu, sv, tv, nv):
        P = tu.shape[1]
        xu = torch.cat([tu, self.cooccur(su, sv, P)], 2)
        xv = torch.cat([tv, self.cooccur(sv, su, P)], 2)
        ar = torch.arange(P, device=su.device)
        valid_u, valid_v = ar[None] < nu[:, None], ar[None] < nv[:, None]
        h = self.transformer(torch.cat([xu, xv], 1), src_key_padding_mask=~torch.cat([valid_u, valid_v], 1))
        return self.decode(self.pool(h[:, :P], valid_u), self.pool(h[:, P:], valid_v))

    @torch.no_grad()
    def score_packed(self, seq, tokens, npatch, a, b):
        nu, nv = npatch[a], npatch[b]
        key = nu * 64 + nv
        out = torch.empty(len(a), device=a.device)
        for k in torch.unique(key).tolist():
            idx = torch.nonzero(key == k).squeeze(1)
            pu, pv = k // 64, k % 64
            ua, vb = a[idx], b[idx]
            su, sv = seq[ua, :pu * fm.PATCH], seq[vb, :pv * fm.PATCH]
            xu = torch.cat([tokens[ua, :pu], self.cooccur(su, sv, pu)], 2)
            xv = torch.cat([tokens[vb, :pv], self.cooccur(sv, su, pv)], 2)
            h = self.transformer(torch.cat([xu, xv], 1))
            out[idx] = self.decode(self.output(h[:, :pu].mean(1)), self.output(h[:, pu:].mean(1)))
        return out


def fit_dygformer(stream, targets, seed, mixed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DyGFormer(stream.edge_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=fm.NEURAL_LR)
    history = []
    for _ in range(epochs):
        model.train()
        total = 0.
        for y in rng.permutation(list(targets)):
            t = targets[y]
            na, nb = fm.sample_negatives(t, rng, mixed)
            a, b = torch.cat([t['pa'], na]), torch.cat([t['pb'], nb])
            labels = torch.cat([torch.ones(len(t['pa'])), torch.zeros(len(na))])
            nodes, inverse = torch.unique(torch.cat([a, b]), return_inverse=True)
            seq, tokens, npatch = model.node_part(nodes, stream.snap[y], float(y), stream.case_f)
            ia, ib = inverse[:len(a)], inverse[len(a):]
            logit = model(seq[ia], tokens[ia], npatch[ia], seq[ib], tokens[ib], npatch[ib])
            loss = F.binary_cross_entropy_with_logits(logit, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item()
        history.append(total / len(targets))
    return dict(model=model.eval(), loss=history)


def fit_logistic(data, evidence, years, seed, C):
    view = View(data, evidence, False, False)
    xs, ys = [], []
    for t in years:
        e, v, store, logits = data.year(t)
        keys, y = apl.training_keys(e, store['y'], seed * 10000 + t, 'mixed')
        if y.any():
            xs.append(view.features(e, v, store, logits, keys))
            ys.append(y)
    x, y = np.concatenate(xs), np.concatenate(ys)
    scaler = StandardScaler().fit(x)
    return dict(scaler=scaler, model=LogisticRegression(C=C, max_iter=5000).fit(scaler.transform(x), y))


# ----------------------------------------------------------------------------- scoring

def make_scorer(data, evidence, stream, year, fitted, logits, device, log):
    e, v, store = data.examples[year], data.extras[year], data.store[year]
    n, g = e['n'], stream.to_global(e)
    ready_company = evidence.company(year)
    ready_t = torch.from_numpy(ready_company)
    base = torch.from_numpy(logits[year].astype(np.float32))
    partner = {}
    with torch.no_grad():
        for config, entry in fitted['partner'].items():
            model, cfg = entry['model'], entry['cfg']
            h = model.encoder(data.graphs(year, fm.window_for(year, cfg['window']))) if cfg['window'] else None
            act = model.activity_logit(base, h, ready_t)
            logp = F.logsigmoid(act).double().numpy()
            logq = F.logsigmoid(model.partner_logit(h, base, ready_t)).double().numpy()
            partner[config] = (entry, h, act, logp, logq)
        tgn = {}
        for config, entry in fitted['tgn'].items():
            model = entry['model']
            tgn[config] = (model, model.embed(model.memory(stream, year), torch.from_numpy(g), stream.snap[year],
                                              float(year), stream.case_f))
        dyg = {}
        snap = {k: x.to(device) for k, x in stream.snap[year].items()}
        case_f = stream.case_f.to(device)
        for config, entry in fitted['dyg'].items():
            model = entry['model'].to(device)
            parts = [model.node_part(torch.from_numpy(g[i:i + 4096]).to(device), snap, float(year), case_f)
                     for i in range(0, n, 4096)]
            dyg[config] = (model,) + tuple(torch.cat([p[i] for p in parts]) for i in range(3))
    log('scorer ready', year)
    linked, frequency, recency = e['linked'], e['frequency'], e['pair_recency']

    @torch.no_grad()
    def score(keys):
        a, b = keys // n, keys % n
        blocks = dict(base=data.features(e, v, store, logits[year], keys), spectral=data.spectral_features(year, keys))
        blocks['ready'] = evidence.ready_pair(year, keys, ready_company)
        blocks['dated'] = evidence.pair(year, keys)
        ai, bi = torch.from_numpy(a), torch.from_numpy(b)
        hist = torch.from_numpy(blocks['dated'])
        out = {}
        for config, (entry, h, act, logp, logq) in partner.items():
            cfg = entry['cfg']
            parts = [blocks['base'], blocks['spectral']] + ([blocks['ready']] if cfg['ready'] else []) + \
                    ([blocks['dated']] if cfg['evidence'] else [])
            x = (torch.from_numpy(np.hstack(parts).astype(np.float32)) - entry['mean']) / entry['scale']
            compat = entry['model'].compatibility(x, ai, bi, h, hist, act).double().numpy()
            out[config] = logp[a] + logp[b] + np.logaddexp(logq[a], logq[b]) + compat
        for name, members in ENSEMBLES.items():
            if all(m in out for m in members):
                out[name] = np.mean([out[m] for m in members], axis=0)
        x50 = np.hstack([blocks['base'], blocks['spectral']])
        for config, entry in fitted['logistic'].items():
            out[config] = entry['model'].decision_function(entry['scaler'].transform(x50))
        for config, (model, z) in tgn.items():
            out[config] = model.pair(z[ai], z[bi]).double().numpy()
        if dyg:
            da, db = ai.to(device), bi.to(device)
        for config, (model, seq, tokens, npatch) in dyg.items():
            out[config] = model.score_packed(seq, tokens, npatch, da, db).cpu().double().numpy()
        i = np.minimum(np.searchsorted(linked, keys), len(linked) - 1)
        hit = linked[i] == keys
        out['edgebank_inf'] = hit.astype(np.float64)
        out['edgebank_3yr'] = (hit & (recency[i] >= 1 / 3 - 1e-9)).astype(np.float64)
        out['count'] = np.where(hit, frequency[i], 0.)
        return out

    return score


# ----------------------------------------------------------------------------- driver

def run(data, stream, evidence, year, seed, epochs, limit, device, out):
    folder = out / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log = lambda *a: print(year, seed, *a, round(time.monotonic() - started), flush=True)
    validation = year - 1
    years = list(range(fm.FIRST_TARGET, validation))
    activity, activity_scores = choose_activity(data, validation)
    data.use_activity(activity, seed)
    logits = pt.load_logits(data.base, activity, seed)
    targets = {t: fm.target_pairs(stream, data.examples[t]) for t in years}
    fitted, losses = dict(partner={}, logistic={}, tgn={}, dyg={}), {}
    for config in PARTNER:
        entry = fitted['partner'][config] = fit_partner(data, evidence, config, years, seed, epochs['partner'])
        losses[config] = entry['loss']
        log('fitted', config, round(entry['loss'][-1], 4))
    for config, C in LOGISTIC.items():
        fitted['logistic'][config] = fit_logistic(data, evidence, years, seed, C)
    log('fitted logistic')
    for config, (d, mixed) in TGN.items():
        entry = fitted['tgn'][config] = fit_tgn(stream, targets, seed, d, mixed, epochs['neural'])
        losses[config] = entry['loss']
        log('fitted', config, round(entry['loss'][-1], 4))
    for config, mixed in DYG.items():
        entry = fitted['dyg'][config] = fit_dygformer(stream, targets, seed, mixed, epochs['neural'])
        losses[config] = entry['loss']
        log('fitted', config, round(entry['loss'][-1], 4))
    if not limit:
        torch.save({k: {c: m['model'].state_dict() for c, m in group.items()} for k, group in fitted.items()
                    if k != 'logistic'}, folder / f'checkpoints_seed{seed}.pt')
        with (folder / f'logistic_seed{seed}.pkl').open('wb') as f:
            pickle.dump(fitted['logistic'], f)

    score = make_scorer(data, evidence, stream, validation, fitted, logits, device, log)
    vcurves, vmetrics, vlit, vextra = fm.evaluate(data.examples[validation], score, limit=limit, log=log)
    thresholds = {name: float(fp.best_threshold(c['any'])['threshold']) for name, c in vcurves.items()}
    vrows = [dict(config=name, family=family_of(name), seed=seed, year=year, validation_year=validation,
                  **vmetrics[name]['any'], **vlit[name]) for name in vmetrics]
    fp.atomic_json(folder / f'validation_seed{seed}.json', dict(
        rows=vrows, thresholds=thresholds, activity_source=activity, activity_validation_ap=activity_scores,
        training_target_years=[years[0], years[-1]], drift=vextra['drift'], losses=losses,
        settings=dict(partner=PARTNER, ensembles=ENSEMBLES, logistic=LOGISTIC, tgn=TGN, dyg=DYG,
                      epochs=epochs, limit=limit), input_sha256=data.base.source_sha256))
    log('validation complete')

    score = make_scorer(data, evidence, stream, year, fitted, logits, device, log)
    frozen = {name: {t: th for t in ('any',) + TASKS} for name, th in thresholds.items()}
    curves, metrics, lit, extra = fm.evaluate(data.examples[year], score, frozen, limit=limit, log=log)
    rows = []
    for name, views in metrics.items():
        for population, r in views.items():
            rows.append(dict(config=name, family=family_of(name), seed=seed, year=year, population=population, **r,
                             **(lit[name] if population == 'any' else {})))
    fp.atomic_json(folder / f'test_seed{seed}.json', dict(rows=rows, curves={k: {'any': c['any']} for k, c in curves.items()},
                                                         drift=extra['drift']))
    log('test complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, choices=YEARS, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', default='cpu', choices=('cpu', 'mps'))
    args = parser.parse_args()
    out = OUT / 'smoke' if args.smoke else OUT
    torch.set_num_threads(args.threads)
    # CPU: nine single-thread processes run side by side; sharing one GPU among them was slower.
    device = args.device
    epochs = dict(partner=2, neural=2) if args.smoke else dict(partner=fm.PARTNER_EPOCHS, neural=fm.NEURAL_EPOCHS)
    with threadpool_limits(limits=args.threads):
        data = gb.BoostData(apl.Data())
        stream = fm.Stream(data.cases, data.examples[2025]['names'])
        evidence = Evidence(data, stream)
        run(data, stream, evidence, args.year, args.seed, epochs, 3 if args.smoke else None, device, out)


if __name__ == '__main__':
    main()
