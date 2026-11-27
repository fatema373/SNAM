"""Predictability ceiling for first-time pairs under full-population scoring.
Oracle A: perfectly known activity (which companies appear in a case in the target year), pairs among them ranked
          at random -> AP = prevalence inside the both-active set.
Oracle B: perfectly known activity + our stage-2 pairing model ranking the both-active pairs.
Uses target-year labels on purpose: these are upper bounds, never predictions."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from src import full_population as fp, v2_features as vf, v3_experiment as ve
from src.v2_experiment import OUT
examples, extras, store = ve.load_all()
rows = []
for Y in (2015, 2020, 2025):
    e, v = examples[Y], extras[Y]; n = e['n']
    act = np.flatnonzero(store[Y]['y'] > 0)
    ia, ib = np.triu_indices(len(act), 1); keys = act[ia].astype(np.int64) * n + act[ib]
    keys = keys[~np.isin(keys, e['linked'])]
    pos = fp.positives(e, 'first_time'); y = np.isin(keys, pos)
    X = vf.features(e, v, keys)
    aps = []
    for seed in ve.SEEDS:
        b = lgb.Booster(model_file=str(OUT / f'first_time_v3_{Y}/stage2_seed{seed}.txt'))
        s = b.predict(X, raw_score=True); o = np.argsort(-s, kind='stable'); yy = y[o]; tp = np.cumsum(yy)
        aps.append(float((tp / np.arange(1, len(yy) + 1) * yy).sum() / yy.sum()))
    total = fp.candidate_count(e, 'first_time')
    rows.append(dict(year=Y, active_companies=len(act), both_active_pairs=len(keys), positives=int(y.sum()),
                     chance_full_population=len(pos) / total, oracle_activity_random_pairing=y.mean(),
                     oracle_activity_plus_our_pairing=np.mean(aps)))
d = pd.DataFrame(rows); d.to_csv(OUT / 'first_time_predictability_ceiling.csv', index=False)
print(d.to_string())
