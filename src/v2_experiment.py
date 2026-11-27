"""Version-2 full-population experiment: richer leakage-free features and gradient-boosted trees.

Protocol is identical to src/full_population_experiment.py (same folds, same shared training samples,
validation-year selection by full-population average precision, validation-F1 frozen threshold, final
seeds 42/43/44, exhaustive scoring of every eligible pair). Only the feature set and model family change,
and each change is isolated by a matched control:

    Logistic Regression  + 11 baseline features   (baseline reproduced)
    Logistic Regression  + 34 version-2 features  (feature gain, same model)
    Gradient-boosted trees + 11 baseline features (model gain, same features)
    Gradient-boosted trees + 34 version-2 features
"""
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src import full_population as fp
from src import temporal_residual as tr
from src import literature_winners as lw
from src import v2_features as vf

OUT = fp.ROOT / 'results/analysis/v2_full_population'
FOLDS = [2015, 2020, 2025]
SEEDS = [42, 43, 44]
BASE_COLS = list(range(11))
MODELS = {  # name -> (family, feature columns)
    'Logistic Regression, 11 baseline features': ('lr', BASE_COLS),
    'Logistic Regression, 34 version-2 features': ('lr', list(range(34))),
    'Boosted Trees, 11 baseline features': ('gbdt', BASE_COLS),
    'Boosted Trees, 34 version-2 features': ('gbdt', list(range(34))),
}
LR_GRID = [dict(C=c) for c in (.001, .01, .1)]
GBDT_GRID = [dict(num_leaves=4, min_child_samples=100), dict(num_leaves=8, min_child_samples=50)]
N_TREES = 100


class Scorer:
    def __init__(self, family, cols, params, model):
        self.family, self.cols, self.params, self.model = family, cols, params, model

    def score(self, X):
        X = X[:, self.cols]
        if self.family == 'lr':
            out = self.model.decision_function(X)
        else:
            out = self.model.predict(X, raw_score=True, num_threads=2)
        out = np.asarray(out, dtype=np.float64)
        if not np.isfinite(out).all():
            raise RuntimeError('Nonfinite score')
        return out


def fit_scorer(family, cols, params, subset, seed):
    X = np.vstack([s['X'][:, cols] for s in subset.values() if len(s['y'])])
    y = np.concatenate([s['y'] for s in subset.values() if len(s['y'])])
    if family == 'lr':
        m = make_pipeline(StandardScaler(), LogisticRegression(C=params['C'], max_iter=3000, random_state=seed))
        m.fit(X, y)
    else:
        m = lgb.LGBMClassifier(n_estimators=N_TREES, learning_rate=.07, subsample=.8, subsample_freq=1,
                               colsample_bytree=.8, reg_lambda=5., random_state=seed, n_jobs=2, verbose=-1,
                               **params)
        m.fit(X, y)
        m = m.booster_
    return Scorer(family, cols, params, m)


def prepare(cases, task, years):
    cache = OUT / f'prepared_{task}.pkl'
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    examples, extras, samples = {}, {}, {s: {} for s in SEEDS}
    audits = []
    t0 = time.time()
    for year in range(1991, max(years) + 1):
        e = lw.make_example(cases, year)
        v = vf.build(cases, e)
        examples[year], extras[year] = e, v
        if year < max(years):
            hard = tr.hard_candidates(cases, e) if task == 'first_time' else np.empty(0, dtype=np.int64)
            for seed in SEEDS:
                keys, y, audit = fp.training_sample(e, task, hard, seed * 10000 + year)
                samples[seed][year] = dict(keys=keys, X=vf.features(e, v, keys), y=y)
                audits.append(dict(task=task, year=year, seed=seed,
                                   sample_sha256=hashlib.sha256(keys.tobytes() + y.tobytes()).hexdigest(), **audit))
        if year % 5 == 0:
            print(f'{task}: prepared through {year}; {time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(audits).to_csv(OUT / f'{task}_training_sample_audit.csv', index=False)
    out = (examples, extras, samples)
    cache.write_bytes(pickle.dumps(out))
    return out


def evaluate_many(e, v, task, scorers, thresholds, tag):
    """One exhaustive pass; every scorer sees identical batches. Exact tie-aware average precision."""
    t0 = time.time()
    pos = fp.positives(e, task)
    ordinals = fp.candidate_ordinals(e, task, pos)
    bs = fp.BATCH_SIZE
    wanted = set((ordinals // bs).tolist())
    positive_scores = {k: np.empty(len(pos)) for k in scorers}
    for ib, keys in enumerate(fp.candidate_batches(e, task, bs)):
        if ib not in wanted:
            continue
        X = vf.features(e, v, keys)
        take = np.flatnonzero(ordinals // bs == ib)
        for k, s in scorers.items():
            positive_scores[k][take] = (s.score(X, keys) if getattr(s, 'needs_keys', False) else s.score(X))[ordinals[take] % bs]
    levels = {k: fp.score_levels(positive_scores[k], thresholds.get(k)) for k in scorers}
    counts = {k: np.zeros(len(levels[k]), dtype=np.int64) for k in scorers}
    total = 0
    for ib, keys in enumerate(fp.candidate_batches(e, task, bs)):
        X = vf.features(e, v, keys)
        for k, s in scorers.items():
            values = s.score(X, keys) if getattr(s, 'needs_keys', False) else s.score(X)
            if ib in wanted:
                take = np.flatnonzero(ordinals // bs == ib)
                if not np.array_equal(values[ordinals[take] % bs], positive_scores[k][take]):
                    raise RuntimeError('Positive prepass differs from full pass')
            counts[k] += fp.count_at_levels(values, levels[k])
        total += len(keys)
        if (ib + 1) % 200 == 0:
            print(f'  {tag}: {total:,}/{fp.candidate_count(e, task):,} {time.time() - t0:.0f}s', flush=True)
    if total != fp.candidate_count(e, task):
        raise RuntimeError('Incomplete enumeration')
    results = {}
    for k in scorers:
        curve = fp.ranking_curve(positive_scores[k], levels[k], counts[k], total)
        row = dict(task=task, year=e['year'], model=k, candidates=total, positives=len(pos),
                   average_precision=curve['average_precision'], prevalence=len(pos) / total)
        th = thresholds.get(k)
        if th is None:
            d = fp.best_threshold(curve)
            row.update(validation_threshold=d['threshold'], validation_f1=d['f1'])
        else:
            ix = int(np.flatnonzero(levels[k] == th)[0])
            row.update(threshold=float(th), **fp.confusion_metrics(
                int((positive_scores[k] >= th).sum()), int(counts[k][ix]), len(pos), total))
        results[k] = (row, curve)
    print(f'  {tag}: done {total:,} pairs in {time.time() - t0:.0f}s', flush=True)
    return results


def grid(family):
    return LR_GRID if family == 'lr' else GBDT_GRID


def run(task, folds):
    OUT.mkdir(parents=True, exist_ok=True)
    cases = pd.read_parquet(fp.ROOT / 'data/processed/cases_clean.parquet')
    examples, extras, samples = prepare(cases, task, FOLDS)
    all_rows, curves = [], {}
    for year in folds:
        f = fp.fold(year)
        folder = OUT / f'{task}_{year}'; folder.mkdir(exist_ok=True)
        done = folder / 'test_rows.json'
        if done.exists():
            all_rows += json.loads(done.read_text()); continue
        # ---- validation: every (model, setting) scored on the full validation-year population
        dev = {y: s for y, s in samples[42].items() if y <= f['development_last']}
        candidates = {}
        for name, (family, cols) in MODELS.items():
            for p in grid(family):
                candidates[(name, json.dumps(p, sort_keys=True))] = fit_scorer(family, cols, p, dev, 42)
        keyed = {f'{n}|{p}': s for (n, p), s in candidates.items()}
        val = evaluate_many(examples[f['validation_year']], extras[f['validation_year']], task, keyed, {},
                            f'{task} {year} validation')
        chosen = {}
        for name in MODELS:
            options = [(val[f'{n}|{p}'][0]['average_precision'], -i, (n, p))
                       for i, ((n, p), _) in enumerate(candidates.items()) if n == name]
            best = max(options)
            n, p = best[2]
            chosen[name] = dict(params=json.loads(p), validation_ap=best[0],
                                validation_threshold=val[f'{n}|{p}'][0]['validation_threshold'])
        (folder / 'selection_frozen.json').write_text(json.dumps(chosen, indent=2))
        # ---- final refits on targets <= forecast-1; frozen validation thresholds; ONE exhaustive pass for all seeds
        scorers, thresholds = {}, {}
        for seed in SEEDS:
            final = {y: s for y, s in samples[seed].items() if y <= f['final_last']}
            for n, c in chosen.items():
                key = f'{n}#seed{seed}'
                scorers[key] = fit_scorer(MODELS[n][0], MODELS[n][1], c['params'], final, seed)
                thresholds[key] = c['validation_threshold']
        res = evaluate_many(examples[year], extras[year], task, scorers, thresholds, f'{task} {year} test')
        rows = []
        for key, (row, curve) in res.items():
            n, seed = key.split('#seed')
            row.update(model=n, seed=int(seed), params=json.dumps(chosen[n]['params']), forecast_year=year)
            rows.append(row)
            (folder / f'curve_{list(MODELS).index(n)}_seed{seed}.json').write_text(json.dumps(curve))
        for key, sc in scorers.items():
            n, seed = key.split('#seed')
            if sc.family == 'gbdt':
                sc.model.save_model(str(folder / f'gbdt_{list(MODELS).index(n)}_seed{seed}.txt'))
            else:
                pickle.dump(sc, (folder / f'lr_{list(MODELS).index(n)}_seed{seed}.pkl').open('wb'))
        done.write_text(json.dumps(rows))
        all_rows += rows
    pd.DataFrame(all_rows).to_csv(OUT / f'{task}_test_results.csv', index=False)
    return all_rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['first_time', 'repeat'], required=True)
    ap.add_argument('--folds', type=int, nargs='*', default=FOLDS)
    a = ap.parse_args()
    with threadpool_limits(limits=2):
        t = time.time()
        run(a.task, a.folds)
        print(f'COMPLETE {a.task} {time.time() - t:.0f}s')
