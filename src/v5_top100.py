"""Exact top-K (K=100) hits over the FULL first-time population.
Product scores satisfy score <= log p_A + log p_B, so only pairs whose additive bound reaches the K-th best exact
score can enter the top K; the bound is raised until it provably contains the true top K."""
import json, pickle, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src import full_population as fp, v2_features as vf, v3_activity as va, v3_experiment as ve, v4_experiment as v4, v5_experiment as v5
from src.v2_experiment import OUT
K = 100

def pairs_above(logp, T, linked, n):
    order = np.argsort(-logp); s = logp[order]; out = []
    for i in range(n):
        j = np.searchsorted(-s, -(T - s[i]), side='right')  # s[k] >= T - s[i]
        if j <= i + 1: 
            if s[i] + s[i] < T: break
            continue
        a = order[i]; b = order[i + 1:j]
        out.append(np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b))
    k = np.unique(np.concatenate(out)) if out else np.empty(0, dtype=np.int64)
    return k[~np.isin(k, linked)]

def topk_product(e, v, logp, score):
    n = e['n']; q = np.sort(logp)[::-1]
    T = q[0] + q[min(400, n - 1)]
    while True:
        k = pairs_above(logp, T, e['linked'], n)
        s = np.concatenate([score(vf.features(e, v, k[i:i + 131072]), k[i:i + 131072]) for i in range(0, len(k), 131072)])
        if len(s) >= K and np.sort(s)[-K] >= T:
            top = k[np.argsort(-s, kind='stable')[:K]]; return top
        T -= 1.0

def topk_linear(e, v, f):
    best_s, best_k = np.empty(0), np.empty(0, dtype=np.int64)
    for keys in fp.candidate_batches(e, 'first_time'):
        s = f(vf.features(e, v, keys)); idx = np.argpartition(-s, K)[:K] if len(s) > K else np.arange(len(s))
        best_s = np.r_[best_s, s[idx]]; best_k = np.r_[best_k, keys[idx]]
        keep = np.argsort(-best_s, kind='stable')[:K]; best_s, best_k = best_s[keep], best_k[keep]
    return best_k

if __name__ == "__main__":
    cases, examples, extras, store, samples = v4.load()
    logit4 = pickle.load(open(OUT / 'v4_rolling_activity_logits.pkl', 'rb'))
    rows = []
    for Y in (2015, 2020, 2025):
        e, v, s = examples[Y], extras[Y], store[Y]; n = e['n']; pos = set(fp.positives(e, 'first_time').tolist())
        fr = json.loads((OUT / f'first_time_v3_{Y}/selection_frozen.json').read_text()); spec = ve.STAGE1[fr['stage1']]
        for seed in (42, 43, 44):
            logp3 = va.to_logp(ve.fit_stage1(spec, list(range(1996, Y)), store, seed)(store[Y][spec['x']]))
            b3 = lgb.Booster(model_file=str(OUT / f'first_time_v3_{Y}/stage2_seed{seed}.txt'))
            top = topk_product(e, v, logp3, lambda X, k: logp3[k // n] + logp3[k % n] - np.logaddexp(0, -b3.predict(X, raw_score=True)))
            rows.append(dict(year=Y, seed=seed, model='v3 activity x pairing product', hits=int(np.isin(top, list(pos)).sum())))
            p5 = v5.Product(lgb.Booster(model_file=str(OUT / f'first_time_v5_{Y}/stage2_seed{seed}.txt')), e, s, logit4[Y])
            top = topk_product(e, v, p5.logp, p5.full)
            hit = np.isin(top, list(pos)); rows.append(dict(year=Y, seed=seed, model='v5 activity x pairing product', hits=int(hit.sum())))
            if seed == 42:
                pd.DataFrame(dict(company_a=[e['names'][k // n] for k in top], company_b=[e['names'][k % n] for k in top],
                                  correct=hit, cases=[';'.join(e['target_cases'].get(int(k), [])) for k in top])).to_csv(
                    OUT / f'first_time_v5_top100_{Y}_seed42.csv', index=False)
            tr = [x for t, x in samples[seed].items() if t <= Y - 1 and len(x['y'])]
            m = make_pipeline(StandardScaler(), LogisticRegression(C=.001, max_iter=3000)).fit(
                np.vstack([x['X'][:, :11] for x in tr]), np.concatenate([x['y'] for x in tr]))
            top = topk_linear(e, v, lambda X: m.decision_function(X[:, :11]))
            rows.append(dict(year=Y, seed=seed, model='Logistic Regression, 11 features (baseline)', hits=int(np.isin(top, list(pos)).sum())))
            print(rows[-3:], flush=True)
    d = pd.DataFrame(rows); d.to_csv(OUT / 'first_time_top100_hits.csv', index=False)
    print(d.groupby(['model', 'year']).hits.mean().unstack().assign(total_of_300=lambda x: x.sum(axis=1)).round(2).to_string())
