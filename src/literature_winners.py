"""Two paper-informed graph models on a shared, cutoff-safe annual task.

Run from SNAM: .venv/bin/python -u -m src.literature_winners
These are compact adaptations, not exact reproductions of the source papers.
"""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import argparse
import hashlib
import json
import math
import pickle
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, eye
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
from src.sector_pruning import keep_top

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/analysis/literature_winners'
SEQUENCE, PATCH, CHANNEL, TEXT_DIM = 32, 8, 8, 64
ACTIVE_YEARS, NEGATIVES = 3, 5
FIRST_YEAR = 2005
MODEL_NAMES = {
    'graph': 'Graph Convolutional Network with historical sector text',
    'transformer': 'Dynamic Graph Transformer with patching',
    'logistic': 'Logistic Regression with historical pair features',
}


def sparse_tensor(matrix):
    m = matrix.tocoo()
    return torch.sparse_coo_tensor(np.array([m.row, m.col]), m.data.astype(np.float32), m.shape,
                                   check_invariants=True).coalesce()


def make_example(cases, year, known_cases=None):
    """Inputs use only dates strictly before January 1 of the target year.

    Labels are separate from inputs. Unknown target-year companies are excluded
    from the known-company target, and their number is disclosed separately.
    No text vocabulary or identity embedding is fitted on later information.
    """
    cutoff = pd.Timestamp(year, 1, 1)
    history = cases[cases.date < cutoff].sort_values(['date', 'case_id'])
    identity_history = history if known_cases is None else known_cases[known_cases.date < cutoff]
    names = sorted({c for cs in identity_history.companies for c in cs})
    index = {c: i for i, c in enumerate(names)}
    n = len(names)
    freq, last_pair = Counter(), {}
    totals, recent = np.zeros(n), np.zeros(n)
    last = np.full(n, 1990., dtype=np.float32)
    documents = [[] for _ in names]
    events = [[] for _ in names]
    recent_pairs = set()
    for row in history.itertuples():
        members = sorted({index[c] for c in row.companies})
        t = (row.date - pd.Timestamp('1990-01-01')).days / 365.25 + 1990
        descriptions = ' '.join(str(s) for s in row.sector_labels_raw)
        for i in members:
            totals[i] += 1
            recent[i] += int(row.date >= pd.Timestamp(year - ACTIVE_YEARS, 1, 1))
            last[i] = max(last[i], t)
            if descriptions:
                documents[i].append(descriptions)
        for a, b in combinations(members, 2):
            key = a * n + b
            freq[key] += 1
            last_pair[key] = t
            if row.date >= pd.Timestamp(year - ACTIVE_YEARS, 1, 1):
                recent_pairs.add(key)
            size = math.log1p(len(members)) / 5
            events[a].append((b, t, size))
            events[b].append((a, t, size))
    linked = np.array(sorted(freq), dtype=np.int64)
    a, b = linked // max(n, 1), linked % max(n, 1)
    historical_adj = csr_matrix((np.ones(2 * len(linked)), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    degree = np.asarray(historical_adj.sum(axis=1)).ravel()
    graph_keys = np.array(sorted(recent_pairs), dtype=np.int64)
    a, b = graph_keys // max(n, 1), graph_keys % max(n, 1)
    adj = csr_matrix((np.ones(2 * len(graph_keys)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)) + eye(n)
    d = np.asarray(adj.sum(axis=1)).ravel() ** -.5
    adj = diags(d) @ adj @ diags(d)
    text = HashingVectorizer(n_features=TEXT_DIM, alternate_sign=False, norm='l2',
                             ngram_range=(1, 2)).transform([' '.join(ds) for ds in documents]).toarray()
    gaps = np.maximum(0., year - last)
    attributes = np.log1p(np.column_stack([totals, recent, degree, gaps])) / 5
    x = torch.tensor(np.column_stack([text, attributes]), dtype=torch.float32)
    sequence = np.full((n, SEQUENCE), -1, dtype=np.int64)
    time_gaps = np.zeros((n, SEQUENCE), dtype=np.float32)
    event_features = np.zeros((n, SEQUENCE, 1), dtype=np.float32)
    for i, es in enumerate(events):
        seq = [(i, float(year), 0.)] + es[-(SEQUENCE - 1):]
        for j, (other, t, size) in enumerate(seq):
            sequence[i, j] = other
            time_gaps[i, j] = max(0., year - t) / 10
            event_features[i, j, 0] = size
    positive, target_cases, all_target_pairs = set(), defaultdict(list), set()
    targets = cases[(cases.date >= cutoff) & (cases.date < pd.Timestamp(year + 1, 1, 1))]
    for row in targets.itertuples():
        for ca, cb in combinations(sorted(set(row.companies)), 2):
            all_target_pairs.add((ca, cb))
            if ca in index and cb in index:
                key = index[ca] * n + index[cb]
                positive.add(key)
                target_cases[key].append(row.case_id)
    cn = (historical_adj @ historical_adj).tocoo()
    upper = cn.row < cn.col
    cnkeys = cn.row[upper].astype(np.int64) * n + cn.col[upper]
    order = np.argsort(cnkeys)
    return dict(year=year, n=n, names=names, x=x, adj=sparse_tensor(adj),
                sequence=torch.from_numpy(sequence), gaps=torch.from_numpy(time_gaps),
                event_features=torch.from_numpy(event_features), active=recent > 0,
                linked=linked, positive_all=positive, positive_first=positive - set(linked),
                target_cases=dict(target_cases), all_target_pairs=len(all_target_pairs),
                totals=totals, recent=recent, degree=degree, recency=gaps,
                frequency=np.array([freq[k] for k in linked], dtype=float),
                pair_recency=np.array([1 / max(.001, year - last_pair[k]) for k in linked]),
                cnkeys=cnkeys[order], cnvalues=cn.data[upper][order])


def candidate_keys(e):
    """Every active-active unordered pair, union every historical unordered pair."""
    active = np.flatnonzero(e['active'])
    parts = [a * e['n'] + active[i + 1:] for i, a in enumerate(active[:-1])]
    if len(e['linked']):
        parts.append(e['linked'])
    return np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)


def training_sample(e, seed, ratio=NEGATIVES):
    # Conditional uniform sampling within the declared pool, without duplicates.
    pool = candidate_keys(e)
    positive = np.array(sorted(e['positive_all']), dtype=np.int64)
    pos = positive[np.isin(positive, pool)]
    negatives = pool[~np.isin(pool, positive)]
    rng = np.random.default_rng(seed)
    neg = rng.choice(negatives, size=min(len(negatives), ratio * len(pos)), replace=False)
    return np.r_[pos, neg], np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.float32)


def lookup(keys, values, query):
    out = np.zeros(len(query))
    if len(keys):
        loc = np.searchsorted(keys, query)
        good = loc < len(keys)
        good[good] &= keys[loc[good]] == query[good]
        out[good] = values[loc[good]]
    return out


def pair_features(e, keys):
    a, b = keys // e['n'], keys % e['n']
    columns = []
    for field in ['totals', 'recent', 'degree', 'recency']:
        v, w = e[field][a], e[field][b]
        columns.extend([np.log1p(np.minimum(v, w)), np.log1p(np.maximum(v, w))])
    columns += [np.log1p(lookup(e['cnkeys'], e['cnvalues'], keys)),
                np.log1p(lookup(e['linked'], e['frequency'], keys)),
                lookup(e['linked'], e['pair_recency'], keys)]
    return np.column_stack(columns)


class TextGraphConvolution(nn.Module):
    """Two symmetric-normalized graph convolutions with an unordered decoder."""
    def __init__(self, inputs, hidden=32):
        super().__init__()
        self.conv1, self.conv2 = nn.Linear(inputs, hidden), nn.Linear(hidden, hidden)
        self.decoder = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                     nn.Dropout(.1), nn.Linear(hidden, 1))

    def encode(self, e):
        h = F.relu(self.conv1(torch.sparse.mm(e['adj'], e['x'])))
        h = F.dropout(h, .1, self.training)
        return self.conv2(torch.sparse.mm(e['adj'], h))

    def score(self, embeddings, pairs):
        a, b = embeddings[pairs[:, 0]], embeddings[pairs[:, 1]]
        return self.decoder(torch.cat([a * b, (a - b).abs()], -1)).squeeze(-1)

    def forward(self, e, pairs):
        return self.score(self.encode(e), pairs)


def cooccurrence_counts(own, other):
    valid = own >= 0
    same = ((own[:, :, None] == own[:, None, :]) & valid[:, :, None] & valid[:, None, :]).sum(-1)
    cross = ((own[:, :, None] == other[:, None, :]) & valid[:, :, None] & (other[:, None, :] >= 0)).sum(-1)
    return torch.stack([same, cross], -1).float()


class PatchedDynamicGraphTransformer(nn.Module):
    """Four-channel, pair-conditioned, patched first-hop temporal transformer.

    Follows Yu et al.'s co-occurrence/patching design. Adaptations: frozen annual
    histories, historical company text, small widths, symmetric pair decoder.
    Padding counts are zero; no identity embeddings or future event information.
    """
    def __init__(self, inputs):
        super().__init__()
        self.frequency = nn.Parameter(torch.logspace(0, -3, 8))
        self.phase = nn.Parameter(torch.zeros(8))
        self.cooccurrence = nn.Sequential(nn.Linear(1, CHANNEL), nn.ReLU(), nn.Linear(CHANNEL, CHANNEL))
        self.project = nn.ModuleDict({
            'node': nn.Linear(PATCH * inputs, CHANNEL),
            'edge': nn.Linear(PATCH, CHANNEL),
            'time': nn.Linear(PATCH * 8, CHANNEL),
            'cooccurrence': nn.Linear(PATCH * CHANNEL, CHANNEL),
        })
        layer = nn.TransformerEncoderLayer(4 * CHANNEL, 2, 4 * 4 * CHANNEL,
                                          dropout=.1, activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Linear(4 * CHANNEL, 32)
        self.decoder = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.1), nn.Linear(32, 1))

    def tokens(self, e, nodes, other_ids):
        own = e['sequence'][nodes]
        valid = (own >= 0)[..., None]
        counts = cooccurrence_counts(own, other_ids)
        # The same scalar encoder is applied to within- and cross-history counts,
        # then summed as in the authors' implementation (padding masked after).
        co = self.cooccurrence(counts[..., None]).sum(-2) * valid
        channels = dict(node=e['x'][own.clamp(min=0)] * valid,
                        edge=e['event_features'][nodes] * valid,
                        time=torch.cos(e['gaps'][nodes, :, None] * self.frequency + self.phase) * valid,
                        cooccurrence=co)
        return torch.cat([self.project[name](v.reshape(len(nodes), SEQUENCE // PATCH, -1))
                          for name, v in channels.items()], -1)

    def forward(self, e, pairs):
        a, b = pairs[:, 0], pairs[:, 1]
        left = self.tokens(e, a, e['sequence'][b])
        right = self.tokens(e, b, e['sequence'][a])
        out = self.transformer(torch.cat([left, right], 1))
        patches = SEQUENCE // PATCH
        a = self.output(out[:, :patches].mean(1))
        b = self.output(out[:, patches:].mean(1))
        return self.decoder(torch.cat([a * b, (a - b).abs()], -1)).squeeze(-1)


def pairs_tensor(e, keys):
    return torch.from_numpy(np.column_stack([keys // e['n'], keys % e['n']]))


def fit_model(kind, examples, seed, last_year, destination=OUT, epochs=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    training = []
    for year in range(FIRST_YEAR, last_year + 1):
        e = examples[year]
        keys, labels = training_sample(e, seed * 10_000 + year)
        if labels.sum() and (labels == 0).any():
            training.append((e, keys, labels))
    stem = f'{kind}_through{last_year}_seed{seed}'
    if kind == 'logistic':
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=2000, random_state=seed))
        model.fit(np.vstack([pair_features(e, keys) for e, keys, y in training]),
                  np.concatenate([y for e, keys, y in training]))
        with (destination / f'{stem}.pkl').open('wb') as f:
            pickle.dump(model, f)
        return model
    model = (TextGraphConvolution if kind == 'graph' else PatchedDynamicGraphTransformer)(TEXT_DIM + 4)
    epochs = epochs or (25 if kind == 'graph' else 10)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    losses = []
    start = time.time()
    for epoch in range(epochs):
        model.train()
        total, count = 0., 0
        for which in rng.permutation(len(training)):
            e, keys, labels = training[which]
            order = rng.permutation(len(keys))
            batch = len(order) if kind == 'graph' else 512
            for first in range(0, len(order), batch):
                take = order[first:first + batch]
                optimizer.zero_grad()
                logits = model(e, pairs_tensor(e, keys[take]))
                loss = F.binary_cross_entropy_with_logits(logits, torch.from_numpy(labels[take]))
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                total += loss.item() * len(take)
                count += len(take)
        losses.append(dict(epoch=epoch + 1, loss=total / count))
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f'{stem} epoch {epoch + 1}/{epochs}: loss {total / count:.5f}; {time.time()-start:.1f}s', flush=True)
    model.eval()
    torch.save(dict(state_dict=model.state_dict(), kind=kind, seed=seed, last_year=last_year,
                    epochs=epochs, inputs=TEXT_DIM + 4), destination / f'{stem}.pt')
    pd.DataFrame(losses).to_csv(destination / f'{stem}_loss.csv', index=False)
    return model


@torch.no_grad()
def evaluate(kind, model, e, seed, phase, destination=OUT):
    start = time.time()
    keys = candidate_keys(e)
    scores = np.empty(len(keys), dtype=np.float32)
    embedding = model.encode(e) if kind == 'graph' else None
    batch = 8192 if kind == 'transformer' else 131072
    for first in range(0, len(keys), batch):
        kk = keys[first:first + batch]
        if kind == 'logistic':
            # Positive probability is monotone in the decision function; avoid
            # saturation/ties from converting logits to probabilities.
            values = model.decision_function(pair_features(e, kk))
        elif kind == 'graph':
            values = model.score(embedding, pairs_tensor(e, kk)).numpy()
        else:
            values = model(e, pairs_tensor(e, kk)).numpy()
        if not np.isfinite(values).all():
            raise RuntimeError('Nonfinite evaluation scores')
        scores[first:first + len(kk)] = values
    metrics, predictions = [], []
    for task in ['any_pair', 'first_time']:
        mask = np.ones(len(keys), dtype=bool) if task == 'any_pair' else ~np.isin(keys, e['linked'])
        kk, ss = keys[mask], scores[mask]
        positives = e['positive_all'] if task == 'any_pair' else e['positive_first']
        positive_array = np.array(sorted(positives), dtype=np.int64)
        in_scope = np.isin(kk, positive_array)
        topkeys, topscores = keep_top(kk, ss, 1000)
        observed = np.isin(topkeys, positive_array)
        full = e['n'] * (e['n'] - 1) // 2 - (len(e['linked']) if task == 'first_time' else 0)
        row = dict(phase=phase, year=e['year'], model=MODEL_NAMES[kind], kind=kind, seed=seed,
                   task=task, full_candidates=full, scored_candidates=len(kk),
                   positives=len(positives), positives_in_scope=int(in_scope.sum()),
                   all_target_pairs=e['all_target_pairs'], known_companies=e['n'])
        for k in [100, 500, 1000]:
            hits = int(observed[:k].sum())
            row.update({f'hits{k}': hits, f'precision{k}': hits / min(k, len(kk)) if len(kk) else 0.,
                        f'recall{k}': hits / len(positives) if positives else 0.})
        # Exact average precision on the declared scored pool, with tie groups.
        # Coverage-adjusted value gives excluded positives zero contribution.
        if in_scope.any():
            from sklearn.metrics import average_precision_score, roc_auc_score
            row['average_precision_in_scope'] = float(average_precision_score(in_scope, ss))
            row['coverage_adjusted_average_precision'] = row['average_precision_in_scope'] * in_scope.sum() / max(1, len(positives))
            row['receiver_operating_characteristic_area_in_scope'] = float(roc_auc_score(in_scope, ss))
        else:
            row['average_precision_in_scope'] = 0.
            row['coverage_adjusted_average_precision'] = 0.
            row['receiver_operating_characteristic_area_in_scope'] = float('nan')
        metrics.append(row)
        for rank, (key, score, hit) in enumerate(zip(topkeys[:100], topscores[:100], observed[:100]), 1):
            predictions.append(dict(phase=phase, year=e['year'], model=MODEL_NAMES[kind], kind=kind,
                                    seed=seed, task=task, rank=rank,
                                    company_a=e['names'][key // e['n']], company_b=e['names'][key % e['n']],
                                    score=float(score), observed=bool(hit),
                                    repeat=bool(np.isin(key, e['linked'])),
                                    case_ids=';'.join(e['target_cases'].get(int(key), []))))
    print(f'{phase} {e["year"]} {kind} seed{seed}: {len(keys):,} pairs, '
          f'any {metrics[0]["hits100"]}/100; first {metrics[1]["hits100"]}/100; {time.time()-start:.1f}s', flush=True)
    return metrics, predictions


def aggregate_results(metrics):
    rows = []
    for (phase, task, model, kind, seed), group in metrics.groupby(['phase', 'task', 'model', 'kind', 'seed']):
        row = dict(phase=phase, task=task, model=model, kind=kind, seed=seed,
                   predictions=100 * len(group), positives=int(group.positives.sum()),
                   scored_candidates=int(group.scored_candidates.sum()),
                   positives_in_scope=int(group.positives_in_scope.sum()))
        for k in [100, 500, 1000]:
            row[f'hits{k}'] = int(group[f'hits{k}'].sum())
            row[f'precision{k}'] = row[f'hits{k}'] / (k * len(group))
            row[f'recall{k}'] = row[f'hits{k}'] / max(1, row['positives'])
        row['mean_average_precision_in_scope'] = group.average_precision_in_scope.mean()
        row['mean_coverage_adjusted_average_precision'] = group.coverage_adjusted_average_precision.mean()
        rows.append(row)
    per_seed = pd.DataFrame(rows)
    summary = per_seed.groupby(['phase', 'task', 'model', 'kind']).agg(
        seeds=('seed', 'nunique'), correct_top100_mean=('hits100', 'mean'),
        correct_top100_min=('hits100', 'min'), correct_top100_max=('hits100', 'max'),
        precision_top100=('precision100', 'mean'), recall_top100=('recall100', 'mean'),
        correct_top500_mean=('hits500', 'mean'), correct_top1000_mean=('hits1000', 'mean'),
        positives=('positives', 'first'), positives_in_scope=('positives_in_scope', 'first'),
        scored_candidates=('scored_candidates', 'first'),
        average_precision_in_scope=('mean_average_precision_in_scope', 'mean'),
        coverage_adjusted_average_precision=('mean_coverage_adjusted_average_precision', 'mean')).reset_index()
    return per_seed, summary


def write_manifest_safely(path, config):
    """Reject changed inputs/settings rather than mixing cached experiments."""
    config = dict(config)
    if path.exists():
        old = json.loads(path.read_text())
        old_settings = {k: v for k, v in old.items() if k != 'seeds'}
        new_settings = {k: v for k, v in config.items() if k != 'seeds'}
        if old_settings != new_settings:
            raise ValueError('Existing experiment has different data or settings; use a new output directory.')
        config['seeds'] = sorted(set(old['seeds']) | set(config['seeds']))
    path.write_text(json.dumps(config, indent=2))
    return config


def complete_results_only(metrics, predictions):
    """Discard partial model/year units so interrupted writes are recomputed."""
    identity = lambda r: (r['phase'], int(r['seed']), r['kind'], int(r['year']))
    grouped, found = defaultdict(list), defaultdict(list)
    for row in metrics:
        grouped[identity(row)].append(row)
    for row in predictions:
        found[identity(row)].append(row)
    complete = set()
    for key, rows in grouped.items():
        if len(rows) != 2 or {r['task'] for r in rows} != {'any_pair', 'first_time'}:
            continue
        if all(len([p for p in found[key] if p['task'] == r['task']]) == min(100, int(r['scored_candidates']))
               for r in rows):
            complete.add(key)
    return ([r for r in metrics if identity(r) in complete],
            [r for r in predictions if identity(r) in complete])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', default='42,43,44')
    parser.add_argument('--phases', default='validation,test')
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    cases_file = ROOT / 'data/processed/cases_clean.parquet'
    cases = pd.read_parquet(cases_file)
    data_hash = hashlib.sha256(cases_file.read_bytes()).hexdigest()
    config = dict(models=MODEL_NAMES, input_sha256=data_hash, sequence=SEQUENCE, patch=PATCH,
                  channel=CHANNEL, text_dimensions=TEXT_DIM, active_years=ACTIVE_YEARS,
                  first_training_year=FIRST_YEAR, negative_ratio=NEGATIVES,
                  training_targets_development=[FIRST_YEAR, 2019], training_targets_final=[FIRST_YEAR, 2022],
                  validation=[2020, 2021, 2022], test=[2023, 2024, 2025], seeds=seeds,
                  epochs=dict(graph=25, transformer=10), learning_rate=.001,
                  source_papers=['https://doi.org/10.1007/s10506-022-09336-5', 'https://arxiv.org/abs/2303.13047'],
                  source_implementation='https://github.com/yule-BUAA/DyGLib/blob/master/models/DyGFormer.py',
                  limitations=['Compact independent adaptations; no legal full text available.',
                               'Same test years already used in previous experiments; exploratory.',
                               'Candidate pool uses recent activity, excluded positives count as misses.',
                               'Annual frozen-origin training differs from event-time benchmarks.',
                               'No tuning or benchmark-scale architecture search.'])
    config = write_manifest_safely(OUT / 'manifest.json', config)
    started = time.time()
    examples = {}
    for year in range(FIRST_YEAR, 2026):
        examples[year] = make_example(cases, year)
    print(f'Built {len(examples)} annual historical examples in {time.time()-started:.1f}s', flush=True)
    metrics_path, pred_path = OUT / 'metrics.csv', OUT / 'top100_predictions.csv'
    metrics = pd.read_csv(metrics_path).to_dict('records') if metrics_path.exists() else []
    predictions = pd.read_csv(pred_path).to_dict('records') if pred_path.exists() else []
    metrics, predictions = complete_results_only(metrics, predictions)
    with threadpool_limits(limits=2):
        for phase in args.phases.split(','):
            years = config[phase]
            last_year = 2019 if phase == 'validation' else 2022
            if phase == 'test':
                frozen = dict(config=config, frozen_before_test=True,
                              validation_completed=(OUT / 'validation_selection.csv').exists())
                (OUT / 'selection_frozen.json').write_text(json.dumps(frozen, indent=2))
            for seed in ([seeds[0]] if phase == 'validation' else seeds):
                for kind in MODEL_NAMES:
                    # Resume completed models without changing any fitted setting.
                    done = [r for r in metrics if r['phase'] == phase and int(r['seed']) == seed and r['kind'] == kind]
                    if len(done) == 2 * len(years):
                        continue
                    model = fit_model(kind, examples, seed, last_year)
                    for year in years:
                        if any(int(r['year']) == year for r in done):
                            continue
                        mm, pp = evaluate(kind, model, examples[year], seed, phase)
                        metrics += mm
                        predictions += pp
                        pd.DataFrame(metrics).to_csv(metrics_path, index=False)
                        pd.DataFrame(predictions).to_csv(pred_path, index=False)
                        pd.DataFrame(mm).to_csv(OUT / f'progress_{phase}_{kind}_{seed}_{year}.csv', index=False)
                    del model
            all_metrics = pd.DataFrame(metrics)
            per_seed, summary = aggregate_results(all_metrics)
            per_seed.to_csv(OUT / 'aggregate_by_seed.csv', index=False)
            summary.to_csv(OUT / 'summary.csv', index=False)
            if phase == 'validation':
                selected = summary[summary.phase == 'validation'].sort_values(
                    ['correct_top100_mean', 'coverage_adjusted_average_precision'], ascending=False).groupby('task').head(1)
                selected.to_csv(OUT / 'validation_selection.csv', index=False)
    if hashlib.sha256(cases_file.read_bytes()).hexdigest() != data_hash:
        raise RuntimeError('Source data changed during experiment')
    print(summary.to_string(index=False), flush=True)
    (OUT / 'run_complete.json').write_text(json.dumps(dict(seconds=time.time()-started,
        metric_rows=len(metrics), prediction_rows=len(predictions), input_sha256=data_hash), indent=2))


if __name__ == '__main__':
    main()
