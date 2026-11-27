"""Benchmark-only product-of-experts blend: v5 product score + w * v4 unified logit (w fixed a priori to 1)."""
import pickle, numpy as np, pandas as pd, lightgbm as lgb
from src import v2_features as vf, v4_experiment as v4, v5_experiment as v5
from src.v2_experiment import OUT
cases, examples, extras, store, samples = v4.load()
logit = pickle.load(open(OUT / 'v4_rolling_activity_logits.pkl', 'rb'))
rows = []
for Y in (2015, 2020, 2025):
    e, v, s = examples[Y], extras[Y], store[Y]; sets = v4.benchmark_sets(cases, e, Y)
    for seed in (42, 43, 44):
        p2 = OUT / f'first_time_v5_{Y}/stage2_seed{seed}.txt'
        if not p2.exists(): continue
        prod = v5.Product(lgb.Booster(model_file=str(p2)), e, s, logit[Y])
        uni = lgb.Booster(model_file=str(OUT / f'first_time_v4_{Y}/unified_seed{seed}.txt'))
        def f(K, w):
            X = vf.features(e, v, K)
            return prod.full(X, K) + w * uni.predict(v4.features(e, v, s, logit[Y], K), raw_score=True)
        for w in (0.0, 1.0):
            name = 'v5 product' if w == 0 else 'v5 product x v4 unified (product of experts)'
            rows.append(dict(year=Y, seed=seed, model=name, **v4.benchmark(lambda K: f(K, w), sets)))
d = pd.DataFrame(rows); d.to_csv(OUT / 'first_time_v5_blend_benchmark.csv', index=False)
print(d.groupby(['model', 'year'])[['AP random 1:1', 'AP hard 1:1', 'MRR (99 random)', 'Hits@10 (99 random)']].mean().round(3).to_string())
