"""v6: ONE model for any pair (first-time and repeat together).
Score = log p_A + log p_B + log sigmoid(stage 2). Stage 1 = v4 rolling activity (labels < forecast year).
Stage 2 = boosted trees trained on ALL pairs of companies both active in a training year (previously linked pairs
included): positive if they shared a case that year. Same 44 features (incl. pair frequency/recency), same settings
as v5. Evaluation on the exact full population of known pairs: any-pair AP, first-time AP, repeat AP, top-100 hits."""
import pickle, time, sys
import numpy as np, pandas as pd, lightgbm as lgb
from threadpoolctl import threadpool_limits
from src import full_population as fp, v2_features as vf, v4_experiment as v4, v5_experiment as v5
from src.v5_top100 import pairs_above  # noqa: E402  (pure helper)
from src.v2_experiment import OUT

def rows_any(t, examples, extras, store, logit, rng, rate=.25):
    e, v, s = examples[t], extras[t], store[t]
    act = np.flatnonzero(s['y'] > 0); ia, ib = np.triu_indices(len(act), 1)
    keys = act[ia].astype(np.int64) * e['n'] + act[ib]
    pos = np.array(sorted(e['positive_all']), dtype=np.int64)
    y = np.isin(keys, pos); keep = y | (rng.random(len(keys)) < rate)
    return v4.features(e, v, s, logit[t], keys[keep]), y[keep].astype(np.float32)

def evaluate(e, v, scorers):
    """Exact AP for any / first_time / repeat populations; identical batch contexts; returns rows."""
    pos_all = np.array(sorted(e['positive_all']), dtype=np.int64)
    pos_first = fp.positives(e, 'first_time'); pos_rep = fp.positives(e, 'repeat')
    out = []
    for name, sc in scorers.items():
        ps = {}
        for task, P in (('first_time', pos_first), ('repeat', pos_rep)):
            ps[task] = sc.full(vf.features(e, v, P), P) if len(P) else np.empty(0)
        lv = {'any': fp.score_levels(np.r_[ps['first_time'], ps['repeat']]),
              'first_time': fp.score_levels(ps['first_time']), 'repeat': fp.score_levels(ps['repeat'])}
        cnt = {k: np.zeros(len(x), dtype=np.int64) for k, x in lv.items()}; tot = {'first_time': 0, 'repeat': 0}
        for task in ('first_time', 'repeat'):
            for keys in fp.candidate_batches(e, task):
                s = sc.full(vf.features(e, v, keys), keys)
                cnt[task] += fp.count_at_levels(s, lv[task]); cnt['any'] += fp.count_at_levels(s, lv['any']); tot[task] += len(keys)
        for k, P in (('any', np.r_[ps['first_time'], ps['repeat']]), ('first_time', ps['first_time']), ('repeat', ps['repeat'])):
            T = tot['first_time'] + tot['repeat'] if k == 'any' else tot[k]
            c = fp.ranking_curve(P, lv[k], cnt[k], T)
            out.append(dict(population=k, model=name, average_precision=c['average_precision'], positives=len(P),
                            candidates=T, prevalence=len(P) / T))
    return out

def top100(e, v, sc, K=100):
    n = e['n']; lp = sc.logp; q = np.sort(lp)[::-1]; T = q[0] + q[min(400, n - 1)]
    rep = e['linked']; rs = sc.full(vf.features(e, v, rep), rep)
    while True:
        k = pairs_above(lp, T, e['linked'], n)
        s = np.concatenate([sc.full(vf.features(e, v, k[i:i + 131072]), k[i:i + 131072]) for i in range(0, len(k), 131072)]) if len(k) else np.empty(0)
        allk, alls = np.r_[k, rep], np.r_[s, rs]
        if len(s) >= K and np.sort(alls)[-K] >= T:
            return allk[np.argsort(-alls, kind='stable')[:K]]
        T -= 1.0

def main(years):
    t0 = time.time()
    cases, examples, extras, store, samples = v4.load()
    logit = pickle.load(open(OUT / 'v4_rolling_activity_logits.pkl', 'rb'))
    path = OUT / 'anypair_v6_results.csv'
    res = [r for r in pd.read_csv(path).to_dict('records') if r['forecast_year'] not in years] if path.exists() else []
    for Y in years:
        folder = OUT / f'anypair_v6_{Y}'; folder.mkdir(exist_ok=True)
        e, v, s = examples[Y], extras[Y], store[Y]
        pos_all = set(e['positive_all']); pos_rep = set(fp.positives(e, 'repeat').tolist())
        for seed in (42, 43, 44):
            rng = np.random.default_rng(seed)
            parts = [rows_any(t, examples, extras, store, logit, rng) for t in range(1998, Y)]
            X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
            b = lgb.LGBMClassifier(random_state=seed, **v5.PARAMS).fit(X, y).booster_
            b.save_model(str(folder / f'stage2_seed{seed}.txt'))
            sc = v5.Product(b, e, s, logit[Y])
            top = top100(e, v, sc)
            hit_any = int(np.isin(top, list(pos_all)).sum()); hit_rep = int(np.isin(top, list(pos_rep)).sum())
            rows = evaluate(e, v, {'v6 one model, any pair': sc})
            for r in rows:
                r.update(forecast_year=Y, seed=seed, top100_hits=hit_any, top100_hits_repeat=hit_rep,
                         top100_hits_first_time=hit_any - hit_rep, train_positives=int(y.sum()))
            res += rows
            pd.DataFrame(res).to_csv(path, index=False)
            print(Y, seed, {r['population']: round(r['average_precision'], 6) for r in rows},
                  f'top100 {hit_any} ({hit_rep} repeat)', f'{time.time() - t0:.0f}s', flush=True)
    print('COMPLETE v6')

if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main([int(a) for a in sys.argv[1:]] or [2025, 2020, 2015])
