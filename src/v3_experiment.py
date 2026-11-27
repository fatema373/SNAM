"""Version-3 first-time model: P(A active) x P(B active) x P(pair | both active).

Stage 1 -- company activity, learned from every known company in every earlier year (rolling, no label >= forecast year).
Stage 2 -- conditional pairing model, trained only on first-time pairs whose two companies were both active in a
           training year (positives: they shared a case; negatives: both active but did not).
Score  -- log p_A + log p_B + log sigmoid(stage-2 logit); evaluated on the FULL first-time population (every
          historically known, never-linked pair) with exact tie-aware average precision.
Selection uses only years before the forecast: stage-1 by mean exact pair AP over the three preceding years,
stage-2 by mean oracle (both-active) AP over the same years.
"""
import argparse, json, pickle, time
import numpy as np, pandas as pd, lightgbm as lgb
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src import full_population as fp, v3_activity as va, v2_features as vf
from src.v2_experiment import OUT, evaluate_many

SEEDS = [42, 43, 44]
STAGE1 = {
    'LR, 42 company features': dict(x='X2', kind='lr', C=.1),
    'Trees(7 leaves), 42 company features': dict(x='X2', kind='gb', leaves=7, trees=200),
    'Trees(15 leaves), 42 company features': dict(x='X2', kind='gb', leaves=15, trees=250),
    'Trees, 11 company features': dict(x='X1', kind='gb', leaves=15, trees=250),
    'LR, 11 company features': dict(x='X1', kind='lr', C=.1),
}
STAGE2 = {'8 leaves': dict(num_leaves=8, min_child_samples=100), '16 leaves': dict(num_leaves=16, min_child_samples=50)}
NEG_RATE = .25


def load_all():
    cases = pd.read_parquet(fp.ROOT / 'data/processed/cases_clean.parquet')
    examples, extras, _ = pickle.loads((OUT / 'prepared_first_time.pkl').read_bytes())
    store = {}
    for y in range(1996, 2026):
        e = examples[y]
        store[y] = dict(X1=va.company_matrix(e, extras[y]), X2=va.rich_company_features(cases, e), y=va.active_labels(cases, e))
    return examples, extras, store


def fit_stage1(spec, years, store, seed):
    X = np.vstack([store[y][spec['x']] for y in years]); y = np.concatenate([store[y]['y'] for y in years])
    if spec['kind'] == 'lr':
        m = make_pipeline(StandardScaler(), LogisticRegression(C=spec['C'], max_iter=3000)).fit(X, y)
        return lambda Z: m.decision_function(Z)
    m = lgb.LGBMClassifier(n_estimators=spec['trees'], learning_rate=.05, num_leaves=spec['leaves'], min_child_samples=100,
                           subsample=.8, subsample_freq=1, colsample_bytree=.7, reg_lambda=5., random_state=seed,
                           n_jobs=2, verbose=-1).fit(X, y)
    return lambda Z: m.predict(Z, raw_score=True)


def select_stage1(Y, examples, store):
    scores = {}
    for name, spec in STAGE1.items():
        vals = []
        for v in (Y - 3, Y - 2, Y - 1):
            f = fit_stage1(spec, list(range(1996, v)), store, 0)
            ap, _, _ = va.additive_ap(va.to_logp(f(store[v][spec['x']])), examples[v],
                                      fp.positives(examples[v], 'first_time'), examples[v]['linked'])
            vals.append(ap)
        scores[name] = float(np.mean(vals))
    best = max(scores, key=scores.get)
    return best, scores


def pair_rows(t, examples, extras, store, rng, rate):
    e, v = examples[t], extras[t]
    act = np.flatnonzero(store[t]['y'] > 0)
    ia, ib = np.triu_indices(len(act), 1)
    keys = act[ia].astype(np.int64) * e['n'] + act[ib]
    keys = keys[~np.isin(keys, e['linked'])]
    y = np.isin(keys, fp.positives(e, 'first_time'))
    keep = y | (rng.random(len(keys)) < rate)
    keys, y = keys[keep], y[keep]
    return vf.features(e, v, keys), y.astype(np.float32), keys, e


def fit_stage2(params, years, examples, extras, store, seed):
    rng = np.random.default_rng(seed)
    parts = [pair_rows(t, examples, extras, store, rng, NEG_RATE) for t in years]
    X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    m = lgb.LGBMClassifier(n_estimators=120, learning_rate=.05, subsample=.8, subsample_freq=1, colsample_bytree=.8,
                           reg_lambda=5., random_state=seed, n_jobs=2, verbose=-1, **params).fit(X, y)
    return m.booster_, int(y.sum()), len(y)


def oracle_ap(booster, v, examples, extras, store):
    X, y, _, _ = pair_rows(v, examples, extras, store, np.random.default_rng(0), 1.0)
    s = booster.predict(X, raw_score=True, num_threads=2)
    order = np.argsort(-s, kind='stable'); yy = y[order]; tp = np.cumsum(yy)
    return float((tp / np.arange(1, len(yy) + 1) * yy).sum() / max(yy.sum(), 1)), len(y), int(y.sum())


def select_stage2(Y, examples, extras, store):
    out = {}
    for name, params in STAGE2.items():
        aps = []
        for v in (Y - 3, Y - 2, Y - 1):
            b, _, _ = fit_stage2(params, list(range(1996, v)), examples, extras, store, 0)
            aps.append(oracle_ap(b, v, examples, extras, store)[0])
        out[name] = float(np.mean(aps))
    return max(out, key=out.get), out


class ProductScorer:
    needs_keys = True

    def __init__(self, logp, booster, n):
        self.logp, self.booster, self.n = logp, booster, n

    def score(self, X, keys):
        raw = self.booster.predict(X, raw_score=True, num_threads=2)
        la = self.logp[keys // self.n] + self.logp[keys % self.n]
        return la + (-np.logaddexp(0, -raw))


class ActivityOnlyScorer:  # used only for a matched in-pass sanity check of the additive evaluator
    needs_keys = True

    def __init__(self, logp, n):
        self.logp, self.n = logp, n

    def score(self, X, keys):
        return self.logp[keys // self.n] + self.logp[keys % self.n]


def run(Y, examples, extras, store):
    folder = OUT / f'first_time_v3_{Y}'; folder.mkdir(exist_ok=True)
    t0 = time.time()
    best1, s1 = select_stage1(Y, examples, store)
    best2, s2 = select_stage2(Y, examples, extras, store)
    frozen = dict(forecast_year=Y, stage1=best1, stage1_validation_pair_ap=s1, stage2=best2, stage2_validation_oracle_ap=s2)
    (folder / 'selection_frozen.json').write_text(json.dumps(frozen, indent=2)); print(frozen, flush=True)
    e, v = examples[Y], extras[Y]
    scorers, rows = {}, []
    for seed in SEEDS:
        f1 = fit_stage1(STAGE1[best1], list(range(1996, Y)), store, seed)
        logp = va.to_logp(f1(store[Y][STAGE1[best1]['x']]))
        ap, curve, total = va.additive_ap(logp, e, fp.positives(e, 'first_time'), e['linked'])
        rows.append(dict(forecast_year=Y, model='Activity-only factorized (no pair information)', seed=seed,
                         average_precision=ap, positives=len(fp.positives(e, 'first_time')), candidates=total,
                         prevalence=len(fp.positives(e, 'first_time')) / total))
        b, npos, nrows = fit_stage2(STAGE2[best2], list(range(1996, Y)), examples, extras, store, seed)
        scorers[f'Activity x pairing product#seed{seed}'] = ProductScorer(logp, b, e['n'])
        b.save_model(str(folder / f'stage2_seed{seed}.txt'))
        print(f'  seed {seed}: stage-2 trained on {npos} positives / {nrows} rows; {time.time() - t0:.0f}s', flush=True)
    res = evaluate_many(e, v, 'first_time', scorers, {}, f'first_time {Y} v3')
    for key, (row, curve) in res.items():
        name, seed = key.split('#seed')
        row.update(model=name, seed=int(seed), forecast_year=Y)
        rows.append(row)
    pd.DataFrame(rows).to_json(folder / 'test_rows.json', orient='records', indent=1)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--years', type=int, nargs='*', default=[2025, 2020, 2015])
    a = ap.parse_args()
    with threadpool_limits(limits=2):
        examples, extras, store = load_all()
        allrows = []
        for Y in a.years:
            allrows += run(Y, examples, extras, store)
            pd.DataFrame(allrows).to_csv(OUT / 'first_time_v3_results.csv', index=False)
    print('COMPLETE v3')
