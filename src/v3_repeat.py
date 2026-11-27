"""Repeat-pair task with learned company activity (rolling stage 1) added to the version-2 pair features.

Same folds, shared training samples (every historical link), validation-year selection and frozen validation
threshold as the baseline protocol. The stage-1 activity logits for year t use only labels from years < t.
"""
import json, pickle, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src import full_population as fp, v3_activity as va
from src.v2_experiment import OUT, evaluate_many, Scorer, fit_scorer, FOLDS, SEEDS, LR_GRID, GBDT_GRID

NAMES = {
    'Logistic Regression, 11 baseline features': ('lr', list(range(11))),
    'Logistic Regression, 34 pair features': ('lr', list(range(34))),
    'Logistic Regression, 34 pair + 3 activity features': ('lr', list(range(37))),
    'Boosted Trees, 34 pair + 3 activity features': ('gbdt', list(range(37))),
}
ACTIVITY_ONLY = 'Activity-only factorized score (no fitted pair parameters)'


def rolling_activity(examples, store):
    out = {}
    for t in range(1996, 2026):
        if t - 1996 < 2:
            out[t] = np.zeros(examples[t]['n']); continue
        X = np.vstack([store[y]['X2'] for y in range(1996, t)]); y = np.concatenate([store[y]['y'] for y in range(1996, t)])
        m = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=3000)).fit(X, y)
        out[t] = m.decision_function(store[t]['X2'])
    return out


def add_activity(X, keys, n, logits):
    la, lb = logits[keys // n], logits[keys % n]
    return np.column_stack([X, np.minimum(la, lb), np.maximum(la, lb), la + lb]).astype(np.float32)


class Wrapped:
    needs_keys = True
    def __init__(self, scorer, n, logits):
        self.s, self.n, self.logits = scorer, n, logits
        self.family, self.cols = scorer.family, scorer.cols
    def score(self, X, keys):
        return self.s.score(add_activity(X, keys, self.n, self.logits)) if len(self.cols) == 37 else self.s.score(X)


class ActivityOnly:
    needs_keys = True
    family = 'none'
    def __init__(self, n, logits): self.n, self.logits = n, logits
    def score(self, X, keys): return self.logits[keys // self.n] + self.logits[keys % self.n]


def run():
    from src.v3_experiment import load_all
    examples, extras, store = load_all()
    act = rolling_activity(examples, store)
    prep = pickle.loads((OUT / 'prepared_repeat.pkl').read_bytes())
    samples = prep[2]
    # attach activity columns to the shared training samples (per year; activity for year t uses labels < t)
    for seed in SEEDS:
        for t, s in samples[seed].items():
            if len(s['y']) and t >= 1996:
                s['X37'] = add_activity(s['X'], s['keys'], examples[t]['n'], act[t])
            elif len(s['y']):
                s['X37'] = add_activity(s['X'], s['keys'], examples[t]['n'], np.zeros(examples[t]['n']))
    rows = []
    for Y in FOLDS:
        f = fp.fold(Y); folder = OUT / f'repeat_v3_{Y}'; folder.mkdir(exist_ok=True)
        def subset(seed, last, width):
            return {y: dict(X=(s['X37'] if width == 37 else s['X']), y=s['y']) for y, s in samples[seed].items() if y <= last}
        cands = {}
        for name, (fam, cols) in NAMES.items():
            width = 37 if len(cols) == 37 else 34
            grid = LR_GRID if fam == 'lr' else GBDT_GRID
            for p in grid:
                sc = fit_scorer(fam, cols, p, subset(42, f['development_last'], width), 42)
                cands[(name, json.dumps(p, sort_keys=True))] = Wrapped(sc, examples[f['validation_year']]['n'], act[f['validation_year']])
        keyed = {f'{n}|{p}': s for (n, p), s in cands.items()}
        keyed[ACTIVITY_ONLY + '|{}'] = ActivityOnly(examples[f['validation_year']]['n'], act[f['validation_year']])
        val = evaluate_many(examples[f['validation_year']], extras[f['validation_year']], 'repeat', keyed, {}, f'repeat {Y} val')
        chosen = {}
        for name in list(NAMES) + [ACTIVITY_ONLY]:
            opts = [(val[k][0]['average_precision'], -i, k) for i, k in enumerate(keyed) if k.split('|')[0] == name]
            best = max(opts); k = best[2]
            chosen[name] = dict(params=json.loads(k.split('|', 1)[1]), validation_threshold=val[k][0]['validation_threshold'],
                                validation_ap=best[0])
        scorers, thr = {}, {}
        for seed in SEEDS:
            for name, c in chosen.items():
                key = f'{name}#seed{seed}'
                if name == ACTIVITY_ONLY:
                    scorers[key] = ActivityOnly(examples[Y]['n'], act[Y])
                else:
                    fam, cols = NAMES[name]; width = 37 if len(cols) == 37 else 34
                    scorers[key] = Wrapped(fit_scorer(fam, cols, c['params'], subset(seed, f['final_last'], width), seed),
                                           examples[Y]['n'], act[Y])
                thr[key] = c['validation_threshold']
        res = evaluate_many(examples[Y], extras[Y], 'repeat', scorers, thr, f'repeat {Y} test')
        for key, (row, curve) in res.items():
            n, seed = key.split('#seed'); row.update(model=n, seed=int(seed), forecast_year=Y,
                                                     params=json.dumps(chosen[n]['params']))
            rows.append(row)
        (folder / 'selection_frozen.json').write_text(json.dumps(chosen, indent=2))
    pd.DataFrame(rows).to_csv(OUT / 'repeat_v3_results.csv', index=False)
    return rows


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
    print('COMPLETE repeat v3')
