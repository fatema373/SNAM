"""Rolling yearly-origin trials with full-population evaluation.

Every forecast origin Y uses only cases dated before 1 January Y (expanding history).
Labels are joint case participation in the next ``horizon`` calendar years (default 1).
Validation and training labels never reach into the test window (embargo of ``horizon`` years).
Variants: case-size weighting, sector-overlap attributes, memory (EdgeBank-style) baselines.
Existing joint-model modules are reused unchanged; variant hooks are patched at run time.
"""
import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, diags, eye
from sklearn.feature_extraction.text import HashingVectorizer
from threadpoolctl import threadpool_limits
from torch import nn

from src import full_population as fp
from src import joint_experiment as je
from src import joint_models as jm
from src import literature_winners as lw
from src import temporal_residual as tr

ROOT = fp.ROOT
OUT = ROOT / 'results/analysis/rolling_origin'
WINDOWS = [3, 5, 7, 10]
EB = {'eb_inf': 'Memory baseline: ever linked', 'eb_win3': 'Memory baseline: linked within 3 years',
      'eb_recent': 'Memory baseline: recency of last link', 'eb_freq': 'Memory baseline: number of earlier joint cases'}
NAMES = dict(jm.NAMES, **EB)
TRIALS = dict(
    base=dict(horizon=1, weighted=False, sector=False,
              models=['eb_inf', 'eb_win3', 'eb_recent', 'eb_freq', 'logistic', 'feature', 'temporal', 'temporal_two']),
    weighted=dict(horizon=1, weighted=True, sector=False, models=['logistic', 'feature', 'temporal', 'temporal_two']),
    sector=dict(horizon=1, weighted=False, sector=True, models=['logistic', 'feature', 'temporal', 'temporal_two']),
    recency=dict(horizon=1, weighted=False, sector=False, recency=True,
                 models=['logistic', 'feature', 'temporal', 'temporal_two']),
    horizon3=dict(horizon=3, weighted=False, sector=False,
                  models=['eb_inf', 'eb_win3', 'eb_recent', 'eb_freq', 'logistic', 'feature', 'temporal', 'temporal_two']),
)
EXTRA = [0]


def fold(origin, horizon):
    v = origin - horizon
    return dict(test_year=origin, validation_year=v, development_last=v - horizon, final_last=v)


def make_example_v(cases, year, horizon=1, weighted=False, sector=False, recency=False):
    """Same inputs as literature_winners.make_example; optional weighting, sector sets and horizon."""
    cutoff = pd.Timestamp(year, 1, 1)
    history = cases[cases.date < cutoff].sort_values(['date', 'case_id'])
    names = sorted({c for cs in history.companies for c in cs})
    index = {c: i for i, c in enumerate(names)}
    n = len(names)
    freq, last_pair = Counter(), {}
    first_pair, decayed = {}, Counter()
    totals, recent = np.zeros(n), np.zeros(n)
    last = np.full(n, 1990., dtype=np.float32)
    documents = [[] for _ in names]
    events = [[] for _ in names]
    recent_pairs = set()
    divisions = [set() for _ in names]
    for row in history.itertuples():
        members = sorted({index[c] for c in row.companies})
        t = (row.date - pd.Timestamp('1990-01-01')).days / 365.25 + 1990
        descriptions = ' '.join(str(s) for s in row.sector_labels_raw)
        row_divisions = {d for code in row.sectors if (d := tr.division(code))}
        weight = 1. / (len(members) - 1) if weighted and len(members) > 1 else 1.
        for i in members:
            totals[i] += 1
            recent[i] += int(row.date >= pd.Timestamp(year - lw.ACTIVE_YEARS, 1, 1))
            last[i] = max(last[i], t)
            if descriptions:
                documents[i].append(descriptions)
            divisions[i] |= row_divisions
        for a, b in combinations(members, 2):
            key = a * n + b
            freq[key] += weight
            last_pair[key] = t
            first_pair.setdefault(key, t)
            decayed[key] += math.exp(-(year - t) / 2)
            if row.date >= pd.Timestamp(year - lw.ACTIVE_YEARS, 1, 1):
                recent_pairs.add(key)
            size = math.log1p(len(members)) / 5
            events[a].append((b, t, size))
            events[b].append((a, t, size))
    linked = np.array(sorted(freq), dtype=np.int64)
    a, b = linked // max(n, 1), linked % max(n, 1)
    values = np.array([freq[k] for k in linked], dtype=float)
    link_weight = values if weighted else np.ones_like(values)
    historical_adj = csr_matrix((np.r_[link_weight, link_weight], (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    degree = np.asarray(historical_adj.sum(axis=1)).ravel()
    graph_keys = np.array(sorted(recent_pairs), dtype=np.int64)
    a, b = graph_keys // max(n, 1), graph_keys % max(n, 1)
    adj = csr_matrix((np.ones(2 * len(graph_keys)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)) + eye(n)
    d = np.asarray(adj.sum(axis=1)).ravel() ** -.5
    adj = diags(d) @ adj @ diags(d)
    text = HashingVectorizer(n_features=lw.TEXT_DIM, alternate_sign=False, norm='l2',
                             ngram_range=(1, 2)).transform([' '.join(ds) for ds in documents]).toarray()
    gaps = np.maximum(0., year - last)
    attributes = np.log1p(np.column_stack([totals, recent, degree, gaps])) / 5
    x = torch.tensor(np.column_stack([text, attributes]), dtype=torch.float32)
    sequence = np.full((n, lw.SEQUENCE), -1, dtype=np.int64)
    time_gaps = np.zeros((n, lw.SEQUENCE), dtype=np.float32)
    event_features = np.zeros((n, lw.SEQUENCE, 1), dtype=np.float32)
    for i, es in enumerate(events):
        seq = [(i, float(year), 0.)] + es[-(lw.SEQUENCE - 1):]
        for j, (other, t, size) in enumerate(seq):
            sequence[i, j] = other
            time_gaps[i, j] = max(0., year - t) / 10
            event_features[i, j, 0] = size
    positive, target_cases, all_target_pairs = set(), defaultdict(list), set()
    targets = cases[(cases.date >= cutoff) & (cases.date < pd.Timestamp(year + horizon, 1, 1))]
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
    e = dict(year=year, n=n, names=names, x=x, adj=lw.sparse_tensor(adj),
             sequence=torch.from_numpy(sequence), gaps=torch.from_numpy(time_gaps),
             event_features=torch.from_numpy(event_features), active=recent > 0,
             linked=linked, positive_all=positive, positive_first=positive - set(linked),
             target_cases=dict(target_cases), all_target_pairs=len(all_target_pairs),
             totals=totals, recent=recent, degree=degree, recency=gaps,
             frequency=values,
             pair_recency=np.array([1 / max(.001, year - last_pair[k]) for k in linked]),
             cnkeys=cnkeys[order], cnvalues=cn.data[upper][order])
    if recency:
        gap = np.array([year - last_pair[k] for k in linked])
        age = np.array([year - first_pair[k] for k in linked])
        e['pair_extra'] = np.column_stack([-np.log(np.maximum(gap, .05)), np.log1p(age),
                                           np.log1p(np.array([decayed[k] for k in linked]))])
    if sector:
        names_d = sorted({d for s in divisions for d in s})
        position = {d: i for i, d in enumerate(names_d)}
        matrix = np.zeros((n, max(1, len(names_d))), dtype=np.uint8)
        for i, s in enumerate(divisions):
            for d in s:
                matrix[i, position[d]] = 1
        e['sector'] = matrix
    return e


def pair_features_v(e, keys):
    base = lw.pair_features(e, keys)
    if 'pair_extra' in e:
        extra = np.zeros((len(keys), e['pair_extra'].shape[1]))
        if len(e['linked']):
            loc = np.minimum(np.searchsorted(e['linked'], keys), len(e['linked']) - 1)
            valid = e['linked'][loc] == keys
            extra[valid] = e['pair_extra'][loc[valid]]
        return np.column_stack([base, extra])
    if 'sector' not in e:
        return base
    a, b = keys // e['n'], keys % e['n']
    s = e['sector']
    shared = (s[a] & s[b]).sum(1).astype(np.float64)
    union = s[a].sum(1) + s[b].sum(1) - shared
    return np.column_stack([base, np.log1p(shared), shared / np.maximum(union, 1)])


class Predictor(jm.JointPredictor):
    """JointPredictor with extra pair-feature inputs for the sector variant."""

    def __init__(self, kind, hidden=32):
        super().__init__(kind, hidden)
        if EXTRA[0]:
            width = 11 + EXTRA[0] + (0 if kind == 'feature' else 2 * hidden)
            self.heads = nn.ModuleList([nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(.1),
                                                      nn.Linear(hidden, 1)) for _ in range(len(self.heads))])



def memory_score(kind, raw):
    if kind == 'eb_inf':
        return (raw[:, 9] > 0).astype(np.float64)
    if kind == 'eb_win3':
        return (raw[:, 10] >= 1 / 3).astype(np.float64)
    if kind == 'eb_recent':
        return raw[:, 10].astype(np.float64)
    return raw[:, 9].astype(np.float64)


_ORIGINAL_SCORE = je.score


def score(entry, e, keys, h, is_repeat):
    if entry['kind'] in EB:
        return memory_score(entry['kind'], lw.pair_features(e, keys))
    return _ORIGINAL_SCORE(entry, e, keys, h, is_repeat)


def install(variant):
    EXTRA[0] = 3 if variant.get('recency') else 2 if variant['sector'] else 0
    jm.pair_features = pair_features_v
    je.pair_features = pair_features_v
    jm.JointPredictor = Predictor
    je.score = score


def prepare(cases, seeds, last_origin, variant):
    examples, graphs, samples = {}, {}, {s: {} for s in seeds}
    start = time.time()
    h = variant['horizon']
    for year in range(1991, last_origin + 1):
        e = make_example_v(cases, year, h, variant['weighted'], variant['sector'], variant.get('recency', False))
        examples[year] = e
        graphs[year] = tr.graph_sequence(cases, e['names'], year, max(WINDOWS))
        if year <= min(last_origin - h, 2026 - h):
            hard = tr.hard_candidates(cases, e)
            for seed in seeds:
                samples[seed][year] = jm.joint_sample(cases, e, seed * 10000 + year, hard)
        if year % 5 == 0:
            print(f'Prepared histories through {year}: {time.time() - start:.1f}s', flush=True)
    return examples, graphs, samples


def memory_entry(kind):
    return dict(kind=kind, window=0)


def run(trial, origins, models, seeds, validation_seed=42):
    variant = TRIALS[trial]
    install(variant)
    h = variant['horizon']
    folder_root = OUT / trial
    folder_root.mkdir(parents=True, exist_ok=True)
    jm.OUT = folder_root
    cases = pd.read_parquet(ROOT / 'data/processed/cases_clean.parquet')
    cfg = dict(trial=trial, variant=variant, origins=[int(o) for o in origins], windows=WINDOWS, seeds=seeds,
               regularization=[.001, .01, .1], epochs=50, hidden=32, input_sha256=hashlib.sha256(
                   (ROOT / 'data/processed/cases_clean.parquet').read_bytes()).hexdigest(),
               source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                              ['src/rolling_trials.py', 'src/joint_models.py', 'src/joint_experiment.py',
                               'src/full_population.py', 'src/temporal_residual.py', 'src/literature_winners.py']})
    digest = tr.digest_config({k: v for k, v in cfg.items() if k not in ('origins', 'source_sha256')})
    stamp = folder_root / f'manifest_{origins[0]}_{origins[-1]}.json'
    je.atomic_json(stamp, dict(cfg, config_digest=digest))
    examples, graphs, samples = prepare(cases, seeds, max(origins), variant)
    start = time.time()
    for origin in origins:
        f = fold(origin, h)
        folder = folder_root / f'forecast_{origin}'
        folder.mkdir(exist_ok=True)
        for kind in models:
            memory = kind in EB
            choices = ([(0, c) for c in cfg['regularization']] if kind == 'logistic' else
                       [(w, .01) for w in WINDOWS] if kind in ('temporal', 'temporal_two') else [(0, .01)])
            validation = []
            for window, c in choices:
                stem = f'validation_{kind}_w{window}_c{c}'
                if memory:
                    entry = memory_entry(kind)
                else:
                    subset = {y: s for y, s in samples[validation_seed].items() if y <= f['development_last']}
                    entry = je.fit(kind, subset, examples, graphs, validation_seed, window, c,
                                   folder / (stem + ('.pkl' if kind == 'logistic' else '.pt')), cfg['epochs'])
                meta = dict(phase='validation', forecast_year=origin, kind=kind, model=NAMES[kind], seed=validation_seed,
                            window=window, regularization=c, trained_through=f['development_last'])
                validation.append(je.evaluate(entry, examples[f['validation_year']], graphs[f['validation_year']], meta,
                                              folder / (stem + '.json'), digest))
            best = max(validation, key=lambda r: (r['metrics']['combined']['average_precision'],
                                                  -r['metrics']['combined']['window'],
                                                  -r['metrics']['combined']['regularization']))
            m = best['metrics']['combined']
            choice = dict(window=m['window'], regularization=m['regularization'], repeat_offset=best['repeat_offset'],
                          thresholds=best['thresholds'])
            frozen = dict(config_digest=digest, fold=f, kind=kind, choice=choice, frozen_before_test=True,
                          validation_combined_average_precision=m['average_precision'])
            freeze = folder / f'selection_{kind}.json'
            if freeze.exists() and json.loads(freeze.read_text()) != frozen:
                raise ValueError('Frozen choice changed')
            je.atomic_json(freeze, frozen)
            for seed in ([seeds[0]] if memory else seeds):
                stem = f'test_{kind}_seed{seed}'
                if memory:
                    entry = memory_entry(kind)
                else:
                    subset = {y: s for y, s in samples[seed].items() if y <= f['final_last']}
                    entry = je.fit(kind, subset, examples, graphs, seed, choice['window'], choice['regularization'],
                                   folder / (stem + ('.pkl' if kind == 'logistic' else '.pt')), cfg['epochs'])
                meta = dict(phase='test', forecast_year=origin, kind=kind, model=NAMES[kind], seed=seed,
                            window=choice['window'], regularization=choice['regularization'],
                            trained_through=f['final_last'])
                je.evaluate(entry, examples[origin], graphs[origin], meta, folder / (stem + '.json'), digest, choice)
        je.atomic_json(folder_root / f'progress_{origin}.json', dict(config_digest=digest, complete=True,
                                                                    seconds=time.time() - start))
        print(f'=== {trial} origin {origin} complete: {time.time() - start:.0f}s', flush=True)


def parse_origins(text):
    if '-' in text:
        a, b = text.split('-')
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in text.split(',')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trial', required=True, choices=list(TRIALS))
    parser.add_argument('--origins', required=True)
    parser.add_argument('--models', default=None)
    parser.add_argument('--seeds', default='42,43,44')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    models = args.models.split(',') if args.models else TRIALS[args.trial]['models']
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args.trial, parse_origins(args.origins), models, [int(s) for s in args.seeds.split(',')])


if __name__ == '__main__':
    main()
