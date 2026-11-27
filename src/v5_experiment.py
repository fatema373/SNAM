"""v5 product model: v4 rolling company activity (stage 1) x v4 conditional pairing (stage 2, 400 trees, chosen on
validation years 2012-14/2017-19/2022-24 by oracle both-active AP). Score = log p_A + log p_B + log sigmoid(stage 2).
Exact full-population AP + the fixed literature benchmark suite. Three stage-2 seeds."""
import pickle, time
import numpy as np, pandas as pd, lightgbm as lgb
from threadpoolctl import threadpool_limits
from src import full_population as fp, v2_features as vf, v3_activity as va, v4_experiment as v4, v4_features as f4
from src.v2_experiment import OUT, evaluate_many

PARAMS = dict(n_estimators=400, num_leaves=15, min_child_samples=50, learning_rate=.02, subsample=.8, subsample_freq=1,
              colsample_bytree=.8, reg_lambda=5., n_jobs=2, verbose=-1)


def both_active_rows(t, examples, extras, store, logit, rng, rate=.25):
    e, v, s = examples[t], extras[t], store[t]
    act = np.flatnonzero(s['y'] > 0); ia, ib = np.triu_indices(len(act), 1)
    keys = act[ia].astype(np.int64) * e['n'] + act[ib]; keys = keys[~np.isin(keys, e['linked'])]
    y = np.isin(keys, fp.positives(e, 'first_time')); keep = y | (rng.random(len(keys)) < rate)
    return v4.features(e, v, s, logit[t], keys[keep]), y[keep].astype(np.float32)


class Product:
    needs_keys = True
    def __init__(self, b, e, s, logit):
        self.b, self.e, self.s, self.logit, self.logp = b, e, s, logit, va.to_logp(logit)
    def full(self, X, keys):
        n = self.e['n']; la, lb = self.logit[keys // n], self.logit[keys % n]
        Z = np.column_stack([X, f4.pair_extra(self.e, self.s['cx'], self.s['P'], self.s['aff'], self.s['lb'], keys),
                             np.minimum(la, lb), np.maximum(la, lb), la + lb]).astype(np.float32)
        return self.logp[keys // n] + self.logp[keys % n] - np.logaddexp(0, -self.b.predict(Z, raw_score=True, num_threads=2))
    def score(self, X, keys): return self.full(X, keys)


def main():
    t0 = time.time()
    cases, examples, extras, store, samples = v4.load()
    logit = pickle.load(open(OUT / 'v4_rolling_activity_logits.pkl', 'rb'))
    import sys
    years = [int(a) for a in sys.argv[1:]] or [2025, 2020, 2015]
    bp, rp = OUT / 'first_time_v5_benchmark.csv', OUT / 'first_time_v5_results.csv'
    bench = [r for r in pd.read_csv(bp).to_dict('records') if r['year'] not in years] if bp.exists() else []
    fprows = [r for r in pd.read_csv(rp).to_dict('records') if r['forecast_year'] not in years] if rp.exists() else []
    for Y in years:
        folder = OUT / f'first_time_v5_{Y}'; folder.mkdir(exist_ok=True)
        e, v, s = examples[Y], extras[Y], store[Y]
        sets = v4.benchmark_sets(cases, e, Y)
        scorers = {}
        for seed in (42, 43, 44):
            rng = np.random.default_rng(seed)
            parts = [both_active_rows(t, examples, extras, store, logit, rng) for t in range(1998, Y)]
            X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
            b = lgb.LGBMClassifier(random_state=seed, **PARAMS).fit(X, y).booster_
            b.save_model(str(folder / f'stage2_seed{seed}.txt'))
            sc = Product(b, e, s, logit[Y]); scorers[f'v5 product#seed{seed}'] = sc
            bm = v4.benchmark(lambda K: sc.full(vf.features(e, v, K), K), sets)
            bench.append(dict(year=Y, seed=seed, model='v5 activity x pairing product', **bm))
            print(Y, seed, {k: round(x, 3) for k, x in bm.items()}, f'{time.time() - t0:.0f}s', flush=True)
        pd.DataFrame(bench).to_csv(OUT / 'first_time_v5_benchmark.csv', index=False)
        res = evaluate_many(e, v, 'first_time', scorers, {}, f'first_time {Y} v5')
        for key, (row, curve) in res.items():
            row.update(model='v5 activity x pairing product', seed=int(key.split('#seed')[1]), forecast_year=Y)
            fprows.append(row)
        pd.DataFrame(fprows).to_csv(OUT / 'first_time_v5_results.csv', index=False)
        print(Y, 'full-population AP', [round(r['average_precision'], 6) for r in fprows if r['forecast_year'] == Y], flush=True)
    print(f'COMPLETE v5 {time.time() - t0:.0f}s')


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
