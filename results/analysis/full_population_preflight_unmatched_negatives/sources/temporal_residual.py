"""Shared inputs and models for the controlled first-time temporal comparison."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import os
import re
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
from src.literature_winners import sparse_tensor, candidate_keys, pair_features, pairs_tensor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/analysis/temporal_residual'
NAMES = dict(logistic='Logistic Regression', feature='Feature-only Neural Network',
             graph='Temporal Graph Neural Network with pair features',
             feature_correction='Logistic Regression plus feature-only correction',
             node_correction='Logistic Regression plus company-history correction',
             graph_correction='Logistic Regression plus temporal graph correction')
NODE_INPUTS = 12


def division(code):
    match = re.match(r'^([A-U]\.\d{2})', str(code))
    return match.group(1) if match else None


def mean_sparse(matrix):
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    return sparse_tensor(diags(np.divide(1., totals, out=np.zeros_like(totals), where=totals > 0)) @ matrix)


def annual_graph(cases, names, year):
    rows = cases[(cases.date >= pd.Timestamp(year, 1, 1)) &
                 (cases.date < pd.Timestamp(year + 1, 1, 1))].sort_values(['date', 'case_id'])
    index = {name: i for i, name in enumerate(names)}
    sectors = sorted({d for codes in rows.sectors for code in codes if (d := division(code))})
    sector_index = {s: i for i, s in enumerate(sectors)}
    n, m, s = len(names), len(rows), len(sectors)
    ci, cj, si, sj = [], [], [], []
    count = np.zeros(n, dtype=np.float32)
    recent = np.ones(n, dtype=np.float32)
    partners = [set() for _ in names]
    text = HashingVectorizer(n_features=8, alternate_sign=False, ngram_range=(1, 2), norm='l2')
    case_text = (text.transform([' '.join(str(x) for x in r.sector_labels_raw) for r in rows.itertuples()])
                 .toarray().astype(np.float32)) if m else np.zeros((0, 8), dtype=np.float32)
    company_text = np.zeros((n, 8), dtype=np.float32)
    case_x = np.zeros((m, NODE_INPUTS), dtype=np.float32)
    start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
    for j, row in enumerate(rows.itertuples()):
        members = sorted({index[c] for c in row.companies if c in index})
        ds = sorted({d for code in row.sectors if (d := division(code))})
        for a in members:
            ci.append(a); cj.append(j)
            count[a] += 1
            recent[a] = (end - row.date).days / 366
            partners[a].update(b for b in members if b != a)
            company_text[a] += case_text[j]
        for d in ds:
            si.append(j); sj.append(sector_index[d])
        case_x[j] = np.r_[case_text[j], math.log1p(len(members)) / 5,
                            math.log1p(len(ds)) / 5, (row.date - start).days / 366, 1.]
    c = csr_matrix((np.ones(len(ci)), (np.array(ci, dtype=int), np.array(cj, dtype=int))), shape=(n, m))
    b = csr_matrix((np.ones(len(si)), (np.array(si, dtype=int), np.array(sj, dtype=int))), shape=(m, s))
    company_text /= np.maximum(count, 1)[:, None]
    company_x = np.column_stack([company_text, np.log1p(count) / 5,
        np.log1p(np.array([len(p) for p in partners])) / 5, recent, count > 0]).astype(np.float32)
    sector_x = np.zeros((s, NODE_INPUTS), dtype=np.float32)
    if s:
        sector_x[:, :8] = text.transform(sectors).toarray()
        sector_x[:, 8] = np.log1p(np.asarray(b.sum(axis=0)).ravel()) / 5
        sector_x[:, 9] = 1
    return dict(year=year, company_x=torch.from_numpy(company_x), case_x=torch.from_numpy(case_x),
                sector_x=torch.from_numpy(sector_x), company_case=mean_sparse(c),
                case_company=mean_sparse(c.T.tocsr()), case_sector=mean_sparse(b),
                sector_case=mean_sparse(b.T.tocsr()), case_ids=rows.case_id.tolist(), sectors=sectors)


def graph_sequence(cases, names, year, window):
    return [annual_graph(cases, names, y) for y in range(year - window, year)]


def first_time_pool(e):
    pool = candidate_keys(e)
    return pool[~np.isin(pool, e['linked'])]


def hard_candidates(cases, e, pool=None):
    """Historically same-division or shared-neighbor pairs, never future labels."""
    pool = first_time_pool(e) if pool is None else pool
    history = cases[(cases.date >= pd.Timestamp(e['year'] - 3, 1, 1)) &
                    (cases.date < pd.Timestamp(e['year'], 1, 1))]
    index = {name: i for i, name in enumerate(e['names'])}
    members = defaultdict(set)
    for row in history.itertuples():
        for d in {division(code) for code in row.sectors} - {None}:
            members[d].update(index[c] for c in row.companies if c in index)
    parts = [e['cnkeys']]
    for nodes in members.values():
        ns = np.array(sorted(nodes), dtype=np.int64)
        parts.extend(a * e['n'] + ns[i + 1:] for i, a in enumerate(ns[:-1]))
    hard = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
    return np.intersect1d(hard, pool, assume_unique=True)


def sample_pairs(e, hard, seed, pool=None):
    pool = first_time_pool(e) if pool is None else pool
    positive = np.array(sorted(e['positive_first']), dtype=np.int64)
    pos = np.intersect1d(positive, pool, assume_unique=True)
    negative = pool[~np.isin(pool, positive)]
    hard_negative = np.intersect1d(hard, negative, assume_unique=True)
    rng = np.random.default_rng(seed)
    uniform = rng.choice(negative, size=min(len(negative), 5 * len(pos)), replace=False)
    remaining_hard = hard_negative[~np.isin(hard_negative, uniform)]
    difficult = rng.choice(remaining_hard, size=min(len(remaining_hard), 5 * len(pos)), replace=False)
    neg = np.r_[uniform, difficult]
    wanted = min(10 * len(pos), len(negative))
    if len(neg) < wanted:
        fallback = negative[~np.isin(negative, neg)]
        neg = np.r_[neg, rng.choice(fallback, wanted - len(neg), replace=False)]
    return (np.r_[pos, neg], np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.float32),
            dict(positives=len(pos), negatives=len(neg), hard_candidates=len(hard_negative),
                 deliberate_hard_negatives=len(difficult), uniform_negatives=len(uniform)))


def logistic_fit(x, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=2000, random_state=42))
    return model.fit(x, y)


def prequential_offsets(samples):
    """Every training offset comes from labels strictly earlier than its year."""
    xs, ys, offsets, audit = [], [], {}, []
    previous_year = None
    for year, sample in sorted(samples.items()):
        if len(sample['y']) == 0:
            offsets[year] = np.empty(0, dtype=np.float32)
            continue
        if ys and len(np.unique(np.concatenate(ys))) == 2:
            model = logistic_fit(np.vstack(xs), np.concatenate(ys))
            offset = model.decision_function(sample['x'])
            fitted_through = previous_year
        else:
            offset = np.full(len(sample['y']), -math.log(10.))
            fitted_through = None
        offsets[year] = offset.astype(np.float32)
        audit.append(dict(target_year=year, fitted_through=fitted_through,
                          previous_training_rows=sum(len(v) for v in ys)))
        xs.append(sample['x']); ys.append(sample['y']); previous_year = year
    return offsets, audit


class TemporalCaseEncoder(nn.Module):
    def __init__(self, hidden=32, graph=True):
        super().__init__()
        self.hidden, self.graph = hidden, graph
        self.company_input = nn.Linear(NODE_INPUTS, hidden)
        if graph:
            self.case_input, self.sector_input = nn.Linear(NODE_INPUTS, hidden), nn.Linear(NODE_INPUTS, hidden)
            self.company_to_case, self.case_to_sector = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
            self.sector_to_case, self.case_to_company = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.recurrent = nn.GRUCell(hidden, hidden)

    def forward(self, graphs):
        n = len(graphs[0]['company_x'])
        active = torch.where(torch.stack([g['company_x'][:, -1] > 0 for g in graphs]).any(0))[0]
        state = graphs[0]['company_x'].new_zeros((len(active), self.hidden))
        for g in graphs:
            company = F.relu(self.company_input(g['company_x'][active]))
            if self.graph:
                all_company = company.new_zeros((n, self.hidden))
                all_company[active] = company
                case = F.relu(self.case_input(g['case_x']) + self.company_to_case(torch.sparse.mm(g['case_company'], all_company)))
                sector = F.relu(self.sector_input(g['sector_x']) + self.case_to_sector(torch.sparse.mm(g['sector_case'], case)))
                case = F.relu(case + self.sector_to_case(torch.sparse.mm(g['case_sector'], sector)))
                company = F.relu(company + self.case_to_company(torch.sparse.mm(g['company_case'], case)[active]))
            state = self.recurrent(company, state)
        result = state.new_zeros((n, self.hidden))
        result[active] = state
        return result


class PairPredictor(nn.Module):
    def __init__(self, kind, hidden=32):
        super().__init__()
        self.kind, self.hidden = kind, hidden
        self.correction = kind.endswith('_correction')
        self.uses_history = kind in ['graph', 'graph_correction', 'node_correction']
        if self.uses_history:
            self.encoder = TemporalCaseEncoder(hidden, graph=kind != 'node_correction')
        self.decoder = nn.Sequential(nn.Linear(11 + (2 * hidden if self.uses_history else 0), hidden),
                                     nn.ReLU(), nn.Dropout(.1), nn.Linear(hidden, 1))
        if self.correction:
            nn.init.zeros_(self.decoder[-1].weight)
            nn.init.zeros_(self.decoder[-1].bias)

    def encode(self, graphs):
        return self.encoder(graphs) if self.uses_history else None

    def raw(self, h, pairs, x):
        parts = [x]
        if self.uses_history:
            a, b = h[pairs[:, 0]], h[pairs[:, 1]]
            parts += [a * b, (a - b).abs()]
        raw = self.decoder(torch.cat(parts, -1)).squeeze(-1)
        return 2 * torch.tanh(raw) if self.correction else raw

    def score(self, h, pairs, x, baseline=None, alpha=1.):
        delta = self.raw(h, pairs, x)
        return baseline + alpha * delta if self.correction else delta


def fit_neural(kind, samples, graphs, baseline_offsets, seed, window=3, epochs=50, hidden=32):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PairPredictor(kind, hidden)
    nonempty = [y for y in sorted(samples) if len(samples[y]['y']) and samples[y]['y'].sum()]
    scaler = StandardScaler().fit(np.vstack([samples[y]['x'] for y in nonempty]))
    batches = {}
    for year in nonempty:
        s = samples[year]
        batches[year] = (s['pairs'], torch.tensor(scaler.transform(s['x']), dtype=torch.float32),
                         torch.from_numpy(s['y']), torch.from_numpy(baseline_offsets[year]))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.001)
    losses = []
    gradient = 0.
    for epoch in range(epochs):
        model.train(); total = count = 0
        for year in rng.permutation(nonempty):
            pairs, x, y, offset = batches[year]
            optimizer.zero_grad()
            h = model.encode(graphs[year][-window:]) if model.uses_history else None
            raw = model.raw(h, pairs, x)
            logits = offset + raw if model.correction else raw
            loss = F.binary_cross_entropy_with_logits(logits, y)
            if model.correction:
                loss = loss + .01 * raw.square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite neural training loss')
            loss.backward()
            if model.uses_history and epoch == 1:
                gradient += sum(p.grad.abs().sum().item() for p in model.encoder.parameters() if p.grad is not None)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item() * len(y); count += len(y)
        losses.append(total / count)
    if model.uses_history and epochs > 1 and gradient <= 0:
        raise RuntimeError('History encoder did not receive gradients')
    return dict(model=model.eval(), mean=scaler.mean_, scale=scaler.scale_,
                losses=losses, encoder_gradient=gradient, hidden=hidden, kind=kind, window=window, seed=seed)


def save_neural(entry, path):
    torch.save(dict(state_dict=entry['model'].state_dict(), mean=torch.tensor(entry['mean']),
                    scale=torch.tensor(entry['scale']), hidden=entry['hidden'], kind=entry['kind'],
                    window=entry['window'], seed=entry['seed'], losses=entry['losses'],
                    encoder_gradient=entry['encoder_gradient']), path)


def load_neural(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    model = PairPredictor(saved['kind'], saved['hidden']).eval()
    model.load_state_dict(saved.pop('state_dict'))
    saved.update(model=model, mean=saved['mean'].numpy(), scale=saved['scale'].numpy())
    return saved


def save_bundle(path, bundle):
    if any(len(bundle['predictions']) != min(100, int(r['scored_candidates'])) for r in bundle['metrics']):
        # Each per-year bundle has one metric row and one matching prediction list.
        raise ValueError('Incomplete evaluation bundle')
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(bundle, allow_nan=False))
    os.replace(temporary, path)


def load_bundle(path, digest):
    bundle = json.loads(path.read_text())
    if bundle['config_digest'] != digest:
        raise ValueError('Incompatible saved configuration')
    if len(bundle['metrics']) != 1 or len(bundle['predictions']) != min(100, bundle['metrics'][0]['scored_candidates']):
        raise ValueError('Incomplete saved evaluation')
    return bundle


def digest_config(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
