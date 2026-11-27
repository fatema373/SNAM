"""Diagnostics on saved version-2 models. Secondary analyses -- they never replace the full-population result.

For each forecast year and first-time task:
  A. activity oracle: AP when only pairs whose two companies are both active in the target year are ranked
     (uses target-year labels to define the set, so it measures how much error is 'who becomes active').
  B. partner ranking given the first company is active: for each positive pair (a, b), rank the true partner b
     among all other target-year-active known companies (and symmetric), excluding historical partners.
  C. random-negative benchmark (TGB-style, 99 sampled negatives per positive, endpoint-corrupted): MRR and Hits@10.
"""
import argparse
import json
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from src import full_population as fp
from src import literature_winners as lw
from src import v2_features as vf
from src.v2_experiment import OUT, MODELS, Scorer, SEEDS


def load_scorers(folder):
    names = list(MODELS)
    out = {}
    for i, n in enumerate(names):
        family, cols = MODELS[n]
        for seed in SEEDS:
            if family == 'lr':
                out[(n, seed)] = pickle.load((folder / f'lr_{i}_seed{seed}.pkl').open('rb'))
            else:
                out[(n, seed)] = Scorer('gbdt', cols, None, lgb.Booster(model_file=str(folder / f'gbdt_{i}_seed{seed}.txt')))
    return out


def ap_from_scores(scores, labels):
    order = np.argsort(-scores, kind='stable')
    y = labels[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / max(y.sum(), 1))


def run(year):
    cases = pd.read_parquet(fp.ROOT / 'data/processed/cases_clean.parquet')
    e = lw.make_example(cases, year)
    v = vf.build(cases, e)
    n = e['n']
    index = {c: i for i, c in enumerate(e['names'])}
    cutoff, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
    target = cases[(cases.date >= cutoff) & (cases.date < end)]
    active = np.array(sorted({index[c] for cs in target.companies for c in cs if c in index}), dtype=np.int64)
    pos = fp.positives(e, 'first_time')
    linked = set(e['linked'].tolist())
    # A. activity-oracle population: all first-time pairs among active companies
    ia, ib = np.triu_indices(len(active), 1)
    keys = active[ia] * n + active[ib]
    keys = keys[~np.isin(keys, e['linked'])]
    y = np.isin(keys, pos).astype(float)
    X = vf.features(e, v, keys)
    rng = np.random.default_rng(0)
    rows = []
    scorers = load_scorers(OUT / f'first_time_{year}')
    pa, pb = pos // n, pos % n
    # C. sampled negatives
    known = np.arange(n)
    for (name, seed), sc in scorers.items():
        s = sc.score(X)
        rows.append(dict(year=year, model=name, seed=seed, metric='AP, both-active population',
                         value=ap_from_scores(s, y), population=len(keys), positives=int(y.sum()),
                         chance=float(y.mean())))
        # B. partner ranking among active companies
        ranks = []
        for a, b in zip(pa, pb):
            for src_, dst_ in ((a, b), (b, a)):
                cand = active[active != src_]
                kk = np.minimum(src_, cand) * n + np.maximum(src_, cand)
                keep = ~np.isin(kk, e['linked']) | (cand == dst_)
                cand, kk = cand[keep], kk[keep]
                sc_ = sc.score(vf.features(e, v, kk))
                true = sc_[np.flatnonzero(cand == dst_)[0]]
                ranks.append(1 + int((sc_ > true).sum()) + 0.5 * int((sc_ == true).sum() - 1))
        ranks = np.array(ranks)
        rows.append(dict(year=year, model=name, seed=seed, metric='MRR, partner among active companies',
                         value=float((1 / ranks).mean()), population=int(np.mean([len(active)])), positives=len(pos),
                         chance=float(np.mean(1 / ((len(active) + 1) / 2)))))
        rows.append(dict(year=year, model=name, seed=seed, metric='Hits@10, partner among active companies',
                         value=float((ranks <= 10).mean()), population=len(active), positives=len(pos),
                         chance=10 / len(active)))
        r2 = np.random.default_rng(1)
        rr = []
        for a, b in zip(pa, pb):
            neg = r2.choice(known, size=99, replace=False)
            for src_, dst_ in ((a, b), (b, a)):
                cand = np.r_[dst_, neg[neg != src_][:99]]
                kk = np.minimum(src_, cand) * n + np.maximum(src_, cand)
                s_ = sc.score(vf.features(e, v, kk))
                rr.append(1 + int((s_[1:] > s_[0]).sum()) + 0.5 * int((s_[1:] == s_[0]).sum()))
        rr = np.array(rr)
        rows.append(dict(year=year, model=name, seed=seed, metric='MRR, 99 random negatives',
                         value=float((1 / rr).mean()), population=100, positives=len(pos), chance=float(np.mean(1 / np.arange(1, 101)))))
        rows.append(dict(year=year, model=name, seed=seed, metric='Hits@10, 99 random negatives',
                         value=float((rr <= 10).mean()), population=100, positives=len(pos), chance=.1))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f'first_time_diagnostics_{year}.csv', index=False)
    print(out.groupby(['metric', 'model']).value.mean().unstack(0).round(4).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--year', type=int, required=True)
    run(ap.parse_args().year)
