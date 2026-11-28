import hashlib
import json
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.simple_gnn_pruning_losses import OUT, load_simple_helpers, load_model, prepare_example
from src.build_sector_graph import sector_path, sector_level

def check():
    torch.set_num_threads(2)
    manifest = json.loads((OUT/'manifest.json').read_text())
    metrics = pd.read_csv(OUT/'metrics_by_year.csv')
    predictions = pd.read_csv(OUT/'top1000_predictions.csv')
    learning = pd.read_csv(OUT/'learning_checks.csv')
    assert len(metrics) == 72 and len(learning) == 24 and len(predictions) == 72000
    assert not metrics.duplicated(['phase','year','window','loss']).any()
    assert set(metrics.phase) == {'validation','test'}
    for key, group in learning.groupby(['last_year','window']):
        assert len(group) == 3
        assert group.initial_sha256.nunique() == group.samples_sha256.nunique() == 1
    assert (learning.graph_gradient_l1 > 0).all() and (learning.parameter_change_l1 > 0).all()
    for name, digest in manifest['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
    cases = pd.read_parquet(ROOT/'data/processed/cases_clean.parquet').query('year<=2025')
    helpers = load_simple_helpers()
    models = {}
    audited = 0
    max_error = 0.
    for (phase, year, window), group in metrics.groupby(['phase','year','window']):
        past = cases[cases.year < year]
        names = sorted({n for row in past.companies for n in row})
        nameset = set(names)
        index = {n:i for i,n in enumerate(names)}
        history = past[past.date >= pd.Timestamp(year-window,1,1)]
        profiles = {name:set() for name in names}
        inverse = {}
        for row in history.itertuples():
            divisions = {s for code in row.sectors for s in sector_path(code) if sector_level(s)=='division'}
            for name in set(row.companies):
                profiles[name].update(divisions)
                for division in divisions:
                    inverse.setdefault(division,set()).add(name)
        known = [n for n in names if profiles[n]]
        full = len(names)*(len(names)-1)//2
        candidates = full - len(known)*(len(known)-1)//2
        for name in known:
            neighbors = set().union(*(inverse[d] for d in profiles[name]))
            candidates += sum(other > name for other in neighbors)
        positive = {pair for row in cases[cases.year==year].companies
                    for pair in combinations(sorted(set(row)&nameset),2)}
        repeated = {pair for row in past.companies for pair in combinations(sorted(set(row)),2)}
        retained = {pair for pair in positive if not profiles[pair[0]] or not profiles[pair[1]]
                    or profiles[pair[0]] & profiles[pair[1]]}
        example = prepare_example(cases, int(year), int(window), helpers)
        for row in group.itertuples():
            assert row.full_candidates == full and row.candidates == candidates
            assert row.positives == len(positive) and row.retained_positives == len(retained)
            assert row.first_positives == len(positive-repeated)
            assert row.first_retained == len(retained-repeated)
            assert np.isclose(row.filter_recall,len(retained)/len(positive))
            pp = predictions[(predictions.phase==phase)&(predictions.year==year)&
                             (predictions.window==window)&(predictions.loss==row.loss)].sort_values('rank')
            assert len(pp) == 1000 and pp['rank'].tolist() == list(range(1,1001))
            pairs = list(zip(pp.company_a,pp.company_b))
            assert len(set(pairs)) == 1000
            ranked = sorted(zip(pairs, pp.score), key=lambda item:(-item[1],item[0]))
            assert pairs == [p for p, score in ranked]
            for p, observed, repeat in zip(pairs,pp.observed,pp.repeated):
                assert p[0]<p[1] and p[0] in nameset and p[1] in nameset
                assert not profiles[p[0]] or not profiles[p[1]] or profiles[p[0]]&profiles[p[1]]
                assert observed == (p in positive) and repeat == (p in repeated)
            for k in [100,500,1000]:
                hit = sum(p in positive for p in pairs[:k])
                first = sum(p in positive and p not in repeated for p in pairs[:k])
                assert getattr(row,f'hits{k}') == hit
                assert getattr(row,f'first_hits{k}') == first
                assert np.isclose(getattr(row,f'precision{k}'),hit/k)
                assert np.isclose(getattr(row,f'recall{k}'),hit/len(positive))
            last_year = 2019 if phase=='validation' else 2022
            key = (last_year, window, row.loss)
            if key not in models:
                models[key] = load_model(OUT/f'model_through{last_year}_{window}yr_{row.loss}.pt',helpers)
            model = models[key]
            sample = pp.iloc[[0,1,2,9,99,100,499,500,998,999]]
            tensor = torch.tensor([[index[p.company_a],index[p.company_b]] for p in sample.itertuples()])
            with torch.no_grad():
                actual = model.score(model.encode(example['graphs'],len(names)),tensor).numpy()
            error = np.max(np.abs(actual-sample.score.to_numpy()))
            max_error = max(max_error,float(error))
            np.testing.assert_allclose(actual,sample.score.to_numpy(),rtol=1e-5,atol=2e-6)
            audited += len(sample)
    frozen = json.loads((OUT/'selection_before_test.json').read_text())
    validated = metrics[metrics.phase=='validation']
    selected = validated.groupby(['window','loss'],as_index=False)[['hits100','hits1000']].sum().sort_values(
        ['hits100','hits1000','window','loss'],ascending=[False,False,True,True]).iloc[0]
    assert frozen['selection']['window'] == selected.window and frozen['selection']['loss'] == selected.loss
    # Reconstruct the exact CSV bytes whose digest was frozen before test rows existed.
    csv_lines = (OUT/'metrics_by_year.csv').read_bytes().splitlines(keepends=True)
    assert hashlib.sha256(b''.join(csv_lines[:len(validated)+1])).hexdigest() == frozen['validation_sha256']
    record = dict(metric_rows=72,prediction_rows=72000,checkpoints_loaded=len(models),
                  independently_reloaded_scores=audited,max_score_absolute_error=max_error,
                  checks=['historical known-endpoint identities and targets','independent set-based division filtering and exact candidate population',
                          'all exported labels/repeat flags and top100/500/1000 metrics',
                          'all24 checkpoint reloads and720 scores','matched initialization/training sample hashes',
                          'source/data hashes','frozen validation selection and pre-test validation CSV digest'],
                  limitation='Global top1000 completeness not independently rescored; production evaluator exhaustively streams retained populations.')
    (OUT/'verification.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))

with threadpool_limits(limits=2):
    check()
