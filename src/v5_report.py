"""Publication tables: (A) literature-style benchmark, identical fixed sets for every model; (B) full population;
(C) predictability ceiling. Adds a matched Logistic Regression (11 features) on the same benchmark sets."""
import pickle, json
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src import v2_features as vf, v4_experiment as v4, v3_experiment as ve, v3_activity as va
from src.v2_experiment import OUT
cases, examples, extras, store, samples = v4.load()
rows = []
for Y in (2015, 2020, 2025):
    e, v = examples[Y], extras[Y]; sets = v4.benchmark_sets(cases, e, Y); n = e['n']
    for seed in (42, 43, 44):
        tr = [s for t, s in samples[seed].items() if t <= Y - 1 and len(s['y'])]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=.001, max_iter=3000)).fit(
            np.vstack([s['X'][:, :11] for s in tr]), np.concatenate([s['y'] for s in tr]))
        rows.append(dict(year=Y, seed=seed, model='Logistic Regression, 11 features (earlier baseline)',
                         **v4.benchmark(lambda K: m.decision_function(vf.features(e, v, K)[:, :11]), sets)))
        fr = json.loads((OUT / f'first_time_v3_{Y}/selection_frozen.json').read_text()); spec = ve.STAGE1[fr['stage1']]
        logp = va.to_logp(ve.fit_stage1(spec, list(range(1996, Y)), store, seed)(store[Y][spec['x']]))
        b = lgb.Booster(model_file=str(OUT / f'first_time_v3_{Y}/stage2_seed{seed}.txt'))
        rows.append(dict(year=Y, seed=seed, model='v3 activity x pairing product', **v4.benchmark(
            lambda K: logp[K // n] + logp[K % n] - np.logaddexp(0, -b.predict(vf.features(e, v, K), raw_score=True)), sets)))
bench = pd.concat([pd.DataFrame(rows), pd.read_csv(OUT / 'first_time_literature_models_benchmark.csv'),
                   pd.read_csv(OUT / 'first_time_v4_benchmark.csv').assign(model='v4 unified boosted pair model'),
                   pd.read_csv(OUT / 'first_time_v5_blend_benchmark.csv')], ignore_index=True)
bench.to_csv(OUT / 'PAPER_table_benchmark_all_rows.csv', index=False)
cols = ['AP random 1:1', 'AUC random 1:1', 'AP hard 1:1', 'AUC hard 1:1', 'MRR (99 random)', 'Hits@10 (99 random)']
A = bench.groupby('model')[cols].mean().sort_values('MRR (99 random)', ascending=False)
A['years x seeds'] = bench.groupby('model').size()
A.to_csv(OUT / 'PAPER_table_A_benchmark.csv'); print(A.round(3).to_string())
B = {'Logistic Regression, 11 features (baseline)': [.000102, .000118, .000128],
     'Temporal Graph Neural Network (baseline)': [.000041, .000102, .000059],
     'Feature-only Neural Network (baseline)': [.000046, .000083, .000055]}
v3r = pd.read_csv(OUT / 'first_time_v3_results.csv'); v5r = pd.read_csv(OUT / 'first_time_v5_results.csv')
B['v3 activity x pairing product'] = [v3r[(v3r.model == 'Activity x pairing product') & (v3r.forecast_year == y)].average_precision.mean() for y in (2015, 2020, 2025)]
B['v5 activity x pairing product'] = [v5r[v5r.forecast_year == y].average_precision.mean() if (v5r.forecast_year == y).any() else np.nan for y in (2015, 2020, 2025)]
C = pd.read_csv(OUT / 'first_time_predictability_ceiling.csv')
B['Ceiling: perfect activity + v3 pairing'] = list(C.oracle_activity_plus_our_pairing)
B['Chance'] = list(C.chance_full_population)
Bt = pd.DataFrame(B, index=[2015, 2020, 2025]).T; Bt['mean'] = Bt.mean(axis=1)
Bt.to_csv(OUT / 'PAPER_table_B_full_population.csv'); print(Bt.to_string(float_format=lambda x: f'{x:.6f}'))
