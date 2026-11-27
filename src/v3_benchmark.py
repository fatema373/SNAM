"""Literature-style (TGB / DyGLib) sampled-negative evaluation, for comparison with published numbers only.
Each test positive is paired with sampled negatives; AP/AUC on that balanced set (chance AP = 0.5),
plus MRR with 100 endpoint-corrupted random negatives (chance ~0.05). Never replaces the full-population result."""
import json, pickle
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from src import full_population as fp, v3_activity as va, v2_features as vf, v3_experiment as ve, temporal_residual as tr
from src.v2_experiment import OUT, Scorer
import __main__; __main__.Scorer = Scorer

def sample_random(e, k, rng, forbid):
    n = e['n']; out = set()
    while len(out) < k:
        ab = np.sort(rng.integers(n, size=(4 * k, 2)), axis=1); ab = ab[ab[:, 0] != ab[:, 1]]
        keys = ab[:, 0] * n + ab[:, 1]; keys = keys[~np.isin(keys, forbid)]
        out.update(keys[:k - len(out)].tolist())
    return np.array(sorted(out), dtype=np.int64)

def main():
    cases = pd.read_parquet(fp.ROOT / 'data/processed/cases_clean.parquet')
    examples, extras, store = ve.load_all()
    rows = []
    for Y in (2015, 2020, 2025):
        e, v = examples[Y], extras[Y]; n = e['n']
        pos = fp.positives(e, 'first_time'); forbid = np.union1d(e['linked'], pos)
        rng = np.random.default_rng(7)
        rand = sample_random(e, len(pos), rng, forbid)
        hard_pool = tr.hard_candidates(cases, e); hard_pool = hard_pool[~np.isin(hard_pool, forbid)]
        hard = rng.choice(hard_pool, size=min(len(pos), len(hard_pool)), replace=False)
        fr = json.loads((OUT / f'first_time_v3_{Y}/selection_frozen.json').read_text()); spec = ve.STAGE1[fr['stage1']]
        models = {}
        for seed in ve.SEEDS:
            logp = va.to_logp(ve.fit_stage1(spec, list(range(1996, Y)), store, seed)(store[Y][spec['x']]))
            b = lgb.Booster(model_file=str(OUT / f'first_time_v3_{Y}/stage2_seed{seed}.txt'))
            models[('Activity x pairing product (new)', seed)] = (lambda K, logp=logp, b=b:
                logp[K // n] + logp[K % n] - np.logaddexp(0, -b.predict(vf.features(e, v, K), raw_score=True)))
            p = OUT / f'first_time_{Y}/lr_0_seed{seed}.pkl'
            if p.exists():
                sc = pickle.load(p.open('rb'))
                models[('Logistic Regression, 11 features (earlier baseline)', seed)] = (lambda K, sc=sc: sc.score(vf.features(e, v, K)))
        for (name, seed), f in models.items():
            sp = f(pos)
            for neg_name, neg in (('random 1:1', rand), ('hard 1:1 (same sector / shared neighbour)', hard)):
                s = np.r_[sp, f(neg)]; y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
                rows.append(dict(year=Y, model=name, seed=seed, negatives=neg_name,
                                 AP=average_precision_score(y, s), AUC=roc_auc_score(y, s)))
            r2 = np.random.default_rng(1); ranks = []
            for k in pos:
                a, bb = k // n, k % n
                for src, dst in ((a, bb), (bb, a)):
                    cand = r2.choice(n, size=120, replace=False); cand = cand[(cand != src) & (cand != dst)][:99]
                    K = np.minimum(src, np.r_[dst, cand]) * n + np.maximum(src, np.r_[dst, cand])
                    s = f(K); ranks.append(1 + (s[1:] > s[0]).sum() + .5 * (s[1:] == s[0]).sum())
            ranks = np.array(ranks)
            rows.append(dict(year=Y, model=name, seed=seed, negatives='MRR, 99 random negatives',
                             AP=np.nan, AUC=np.nan, MRR=(1 / ranks).mean(), Hits10=(ranks <= 10).mean()))
    d = pd.DataFrame(rows); d.to_csv(OUT / 'first_time_literature_style_benchmark.csv', index=False)
    print(d.groupby(['negatives', 'model'])[['AP', 'AUC', 'MRR', 'Hits10']].mean().round(3).to_string())
    print(d.groupby(['negatives', 'model', 'year'])[['AP', 'AUC', 'MRR']].mean().round(3).to_string())

if __name__ == '__main__':
    main()
