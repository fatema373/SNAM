"""Version-4 unified first-time pair model + a fixed literature-style benchmark suite.

Model: gradient-boosted trees on 34 pair features + 7 type/brand/blockmodel pair features + rolling company-activity
logits (min/max/sum). Training rows per year t < forecast: every first-time positive, the shared protocol negatives
(5 uniform + 5 hard), plus 10 both-active negatives. Activity logits for year t come from a model fit on years < t only.
Hyper-parameters fixed in advance (no test tuning). Three seeds.
Evaluation: (1) literature suite on fixed sampled sets (random 1:1, hard 1:1, MRR with 99 random negatives),
(2) exact full-population average precision (primary)."""
import json, pickle, time, sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from src import full_population as fp, v3_activity as va, v2_features as vf, v3_experiment as ve, v4_features as f4
from src import temporal_residual as tr
from src.v2_experiment import OUT, evaluate_many

YEARS = [2015, 2020, 2025]
SEEDS = [42, 43, 44]


def load():
    cases = pd.read_parquet(fp.ROOT / 'data/processed/cases_clean.parquet')
    examples, extras, store = ve.load_all()
    _, _, samples = pickle.loads((OUT / 'prepared_first_time.pkl').read_bytes())
    for y in range(1996, 2026):
        e = examples[y]; cx = f4.company_extra(cases, e)
        P = f4.section_profile(cases, e)
        store[y].update(cx=cx, P=P, aff=f4.section_affinity(P, e['linked'], e['n']), lb=f4.linked_brands(e, cx))
    return cases, examples, extras, store, samples


def company_matrix(store, examples, y, vocab):
    cx = store[y]['cx']; vi = {t: i for i, t in enumerate(cx['vocab'])}
    T = np.zeros((examples[y]['n'], len(vocab)), dtype=np.float32)
    for j, t in enumerate(vocab):
        if t in vi: T[:, j] = cx['tok'][:, vi[t]]
    return np.column_stack([store[y]['X2'], cx['fund'], cx['asset'], cx['brand'], T])


def rolling_activity(store, examples):
    """logit[t] = activity model fit on label years 1996..t-1, applied at cutoff t."""
    out = {}
    for t in range(1998, 2026):
        vocab = store[t - 1]['cx']['vocab']
        X = np.vstack([company_matrix(store, examples, y, vocab) for y in range(1996, t)])
        yy = np.concatenate([store[y]['y'] for y in range(1996, t)])
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=.04, num_leaves=15, min_child_samples=80, subsample=.8,
                               subsample_freq=1, colsample_bytree=.6, reg_lambda=5., random_state=0, n_jobs=2,
                               verbose=-1).fit(X, yy)
        out[t] = m.predict(company_matrix(store, examples, t, vocab), raw_score=True)
    for t in range(1991, 1998):
        out[t] = np.zeros(examples[t]['n'])
    return out


def features(e, v, s, logit, keys):
    n = e['n']; la, lb = logit[keys // n], logit[keys % n]
    return np.column_stack([vf.features(e, v, keys), f4.pair_extra(e, s['cx'], s['P'], s['aff'], s['lb'], keys),
                            np.minimum(la, lb), np.maximum(la, lb), la + lb]).astype(np.float32)


def training_rows(t, seed, examples, extras, store, samples, logit):
    e, v, s = examples[t], extras[t], store[t]
    smp = samples[seed][t]
    keys, y = smp['keys'], smp['y']
    if y.sum() == 0:
        return None
    rng = np.random.default_rng(seed * 1000 + t)
    act = np.flatnonzero(s['y'] > 0)
    want = int(10 * y.sum())
    ab = act[rng.integers(len(act), size=(4 * want + 100, 2))]; ab.sort(1); ab = ab[ab[:, 0] != ab[:, 1]]
    k = np.unique(ab[:, 0].astype(np.int64) * e['n'] + ab[:, 1])
    k = k[~np.isin(k, np.r_[e['linked'], keys])][:want]
    allk = np.r_[keys, k]; ally = np.r_[y, np.zeros(len(k), dtype=np.float32)]
    return features(e, v, s, logit[t], allk), ally


def fit(Y, seed, data):
    examples, extras, store, samples, logit = data
    parts = [training_rows(t, seed, examples, extras, store, samples, logit) for t in range(1996, Y)]
    parts = [p for p in parts if p is not None]
    X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=.03, num_leaves=15, min_child_samples=50, subsample=.8,
                           subsample_freq=1, colsample_bytree=.6, reg_lambda=5., random_state=seed, n_jobs=2,
                           verbose=-1).fit(X, y)
    return m.booster_, int(y.sum()), len(y)


def benchmark_sets(cases, e, Y):
    path = OUT / f'benchmark_sets_first_time_{Y}.npz'
    if path.exists():
        z = np.load(path); return z['pos'], z['rand'], z['hard'], z['mrr']
    n = e['n']; pos = fp.positives(e, 'first_time'); forbid = np.union1d(e['linked'], pos)
    rng = np.random.default_rng(7)
    rand = set()
    while len(rand) < len(pos):
        ab = np.sort(rng.integers(n, size=(4 * len(pos), 2)), 1); ab = ab[ab[:, 0] != ab[:, 1]]
        kk = ab[:, 0] * n + ab[:, 1]; kk = kk[~np.isin(kk, forbid)]; rand.update(kk[:len(pos) - len(rand)].tolist())
    rand = np.array(sorted(rand), dtype=np.int64)
    hp = tr.hard_candidates(cases, e); hp = hp[~np.isin(hp, forbid)]
    hard = rng.choice(hp, size=min(len(pos), len(hp)), replace=False)
    r2 = np.random.default_rng(1); mrr = []
    for k in pos:
        a, b = k // n, k % n
        for src, dst in ((a, b), (b, a)):
            cand = r2.choice(n, size=120, replace=False); cand = cand[(cand != src) & (cand != dst)][:99]
            c = np.r_[dst, cand]; mrr.append(np.minimum(src, c) * n + np.maximum(src, c))
    mrr = np.array(mrr, dtype=np.int64)
    np.savez(path, pos=pos, rand=rand, hard=hard, mrr=mrr)
    return pos, rand, hard, mrr


def benchmark(f, sets):
    pos, rand, hard, mrr = sets
    sp = f(pos); out = {}
    for name, neg in (('random', rand), ('hard', hard)):
        s = np.r_[sp, f(neg)]; y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        out[f'AP {name} 1:1'] = average_precision_score(y, s); out[f'AUC {name} 1:1'] = roc_auc_score(y, s)
    S = f(mrr.ravel()).reshape(mrr.shape)
    ranks = 1 + (S[:, 1:] > S[:, :1]).sum(1) + .5 * (S[:, 1:] == S[:, :1]).sum(1)
    out['MRR (99 random)'] = float((1 / ranks).mean()); out['Hits@10 (99 random)'] = float((ranks <= 10).mean())
    return out


class Unified:
    needs_keys = True
    def __init__(self, b, e, s, logit): self.b, self.e, self.s, self.logit = b, e, s, logit
    def score(self, X, keys):
        n = self.e['n']; la, lb = self.logit[keys // n], self.logit[keys % n]
        Z = np.column_stack([X, f4.pair_extra(self.e, self.s['cx'], self.s['P'], self.s['aff'], self.s['lb'], keys),
                             np.minimum(la, lb), np.maximum(la, lb), la + lb]).astype(np.float32)
        return self.b.predict(Z, raw_score=True, num_threads=2)


def main(full_population=True):
    t0 = time.time()
    cases, examples, extras, store, samples = load()
    logit = rolling_activity(store, examples)
    print(f'rolling activity done {time.time() - t0:.0f}s', flush=True)
    data = (examples, extras, store, samples, logit)
    rows = []
    for Y in YEARS:
        folder = OUT / f'first_time_v4_{Y}'; folder.mkdir(exist_ok=True)
        e, v, s = examples[Y], extras[Y], store[Y]
        sets = benchmark_sets(cases, e, Y)
        scorers = {}
        for seed in SEEDS:
            b, npos, nrows = fit(Y, seed, data); b.save_model(str(folder / f'unified_seed{seed}.txt'))
            f = lambda K, b=b: b.predict(features(e, v, s, logit[Y], K), raw_score=True, num_threads=2)
            bm = benchmark(f, sets)
            rows.append(dict(year=Y, seed=seed, model='Unified boosted pair model (v4)', train_positives=npos,
                             train_rows=nrows, **bm))
            print(Y, seed, {k: round(x, 3) for k, x in bm.items()}, flush=True)
            scorers[f'Unified boosted pair model (v4)#seed{seed}'] = Unified(b, e, s, logit[Y])
        pd.DataFrame(rows).to_csv(OUT / 'first_time_v4_benchmark.csv', index=False)
        if full_population:
            res = evaluate_many(e, v, 'first_time', scorers, {}, f'first_time {Y} v4')
            fp_rows = []
            for key, (row, curve) in res.items():
                name, seed = key.split('#seed'); row.update(model=name, seed=int(seed), forecast_year=Y); fp_rows.append(row)
            pd.DataFrame(fp_rows).to_json(folder / 'test_rows.json', orient='records', indent=1)
            print(Y, 'full-population AP', [round(r['average_precision'], 6) for r in fp_rows], flush=True)
    pickle.dump(logit, open(OUT / 'v4_rolling_activity_logits.pkl', 'wb'))
    print(f'COMPLETE v4 {time.time() - t0:.0f}s')


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main(full_population='--no-full' not in sys.argv)
