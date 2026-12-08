"""Recover the repeated-pair ranking from the original frozen all-pair classifier."""
from collections import Counter
from itertools import combinations
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, triu
from sklearn.metrics import average_precision_score

root = Path(__file__).resolve().parents[3]
out = Path(__file__).resolve().parent
initial = out.parent / 'initial_temporal_model'
notebook = json.loads((root / 'notebooks/initial_temporal_model.ipynb').read_text())
wanted = {'snapshot', 'lookup', 'features', 'scores_for'}
for cell in notebook['cells']:
    source = ''.join(cell['source'])
    if cell['cell_type'] != 'code' or not any('def ' + name + '(' in source for name in wanted):
        continue
    tree = ast.parse(source)
    tree.body = [stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef) and stmt.name in wanted]
    exec(compile(tree, '<initial notebook definitions>', 'exec'), globals())

manifest = json.loads((initial / 'experiment_manifest.json').read_text())
source = root / 'data/processed/case_company_edges_clean.parquet'
assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest['input_sha256']
edges = pd.read_parquet(source)
saved = manifest['fitted']['any_occurrence']
model = dict(coef=saved['coefficients'], intercept=saved['intercept'])
predictions = pd.read_csv(initial / 'top100_predictions.csv')
rows = []
for year in [2023, 2024, 2025]:
    s = snapshot(edges, year)
    keys = s['keys']
    x, linked = features(s, keys)
    assert linked.all()
    scores = scores_for(x, model, 'logistic')
    truth = np.isin(keys, list(s['positive_all']))
    archive = predictions.query('year == @year and task == "any_occurrence" and method == "logistic"')
    assert len(archive) == 100 and archive.previously_linked.all()
    ix = {name:i for i,name in enumerate(s['names'])}
    archive_keys = np.array([ix[a]*s['n']+ix[b] for a,b in zip(archive.company_a,archive.company_b)])
    np.testing.assert_allclose(archive.score, scores[np.searchsorted(keys, archive_keys)], rtol=1e-12)
    rows.append(dict(year=year,candidates=len(keys),positives=truth.sum(),
                     average_precision=average_precision_score(truth, scores)))
pd.DataFrame(rows).to_csv(out / 'initial_repeated_replay.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
