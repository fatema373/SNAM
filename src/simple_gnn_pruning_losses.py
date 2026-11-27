"""Minimal GCN–GRU with historical logical pruning and three matched losses.

Run: .venv/bin/python -u -m src.simple_gnn_pruning_losses
The original notebooks and earlier results are read-only inputs.
"""
import ast
from collections import OrderedDict
from itertools import combinations
from pathlib import Path
import gc
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from src.sector_pruning import (
    ROOT, WINDOWS, sector_snapshot, filter_masks, candidate_pool, keep_top, ranking_metrics,
)

OUT = ROOT / 'results/analysis/simple_gnn_pruning_losses'
POLICY = 'division_or_unknown'
LOSSES = OrderedDict(bce={'pos_weight': 1.}, weighted_bce={'pos_weight': 5.},
                     focal={'alpha': .25, 'gamma': 1.})
SEED = 42
EPOCHS = 20
ARCHITECTURE = 'simple_2layer_GCN_GRUCell_symmetric_MLP'
SOURCE_NOTEBOOK = ROOT / 'notebooks/temporal_graph_full_history.ipynb'


def load_simple_helpers():
    """Compile only the original graph/model definitions, never experiment cells."""
    notebook = json.loads(SOURCE_NOTEBOOK.read_text())
    wanted = {'pairs_in', 'year_graph', 'make_example', 'TemporalGraphModel'}
    nodes = []
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(''.join(cell['source']))
        nodes.extend(node for node in tree.body
                     if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted)
    if {node.name for node in nodes} != wanted or len(nodes) != len(wanted):
        raise ValueError('Original simple GNN definitions missing or duplicated')
    ns = dict(np=np, pd=pd, torch=torch, nn=nn, F=F, combinations=combinations)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE_NOTEBOOK), 'exec'), ns)
    return ns


def binary_loss(logits, labels, name):
    if name not in LOSSES:
        raise ValueError(f'Unknown loss: {name}')
    ce = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    spec = LOSSES[name]
    if name == 'focal':
        alpha = torch.where(labels == 1, spec['alpha'], 1-spec['alpha'])
        return (alpha * (-torch.expm1(-ce)).pow(spec['gamma']) * ce).mean()
    return (torch.where(labels == 1, spec['pos_weight'], 1.) * ce).mean()


def prepare_example(cases, year, window, helpers):
    if window not in WINDOWS:
        raise ValueError('History window must be 1, 3, 5 or 10 years')
    example = helpers['make_example'](cases, year, window)
    first = max(int(cases.year.min()), year-window)
    example.update(window=window, graph_years=list(range(first, year)),
                   profile=sector_snapshot(cases, example['names'], year, window))
    return example


def sample_filtered(example, ratio=20, seed=SEED):
    """Uniform unique negatives conditional on the fixed logical filter."""
    n = len(example['names'])
    positives = np.array(sorted(example['positives']), dtype=np.int64)
    historical = np.array(sorted(example['previous']), dtype=np.int64)
    profile = example['profile']
    retained = positives[filter_masks(profile, positives, historical)[POLICY]]
    if not len(retained):
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    rng = np.random.default_rng(seed)
    wanted = ratio * len(retained)
    if n*(n-1)//2 <= 100_000:
        pool = candidate_pool(profile, POLICY, historical)
        pool = pool[~np.isin(pool, positives)]
        negative = rng.choice(pool, size=min(wanted, len(pool)), replace=False)
    else:
        negative = set()
        for _ in range(20):
            if len(negative) >= wanted:
                break
            ab = rng.integers(n, size=(max(10000, min(200000, (wanted-len(negative))*20)), 2))
            ab.sort(axis=1)
            ab = ab[ab[:, 0] != ab[:, 1]]
            pool = ab[:, 0]*n + ab[:, 1]
            pool = pool[~np.isin(pool, positives)]
            accepted = filter_masks(profile, pool, historical)[POLICY]
            for key in pool[accepted]:
                negative.add(int(key))
                if len(negative) == wanted:
                    break
        if len(negative) < wanted:
            pool = candidate_pool(profile, POLICY, historical)
            pool = pool[~np.isin(pool, np.r_[positives, np.array(sorted(negative), dtype=np.int64)])]
            negative.update(rng.choice(pool, size=min(wanted-len(negative), len(pool)), replace=False).tolist())
        negative = np.array(sorted(negative), dtype=np.int64)
    negative = np.sort(negative)
    return (np.r_[retained, negative],
            np.r_[np.ones(len(retained), dtype=np.float32), np.zeros(len(negative), dtype=np.float32)])


def tensor_hash(state):
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fit_model(examples, helpers, last_year, window, loss_name, destination, epochs=EPOCHS):
    if any(e['year'] > last_year or e['window'] != window for e, _, _ in examples):
        raise ValueError('Training targets/window exceed the requested fitting scope')
    if loss_name not in LOSSES:
        raise ValueError('Unknown loss')
    batches = []
    samples = hashlib.sha256()
    for e, keys, labels in examples:
        if not len(labels) or not labels.sum():
            continue
        samples.update(np.array([e['year'], window], dtype=np.int64).tobytes())
        samples.update(keys.astype(np.int64).tobytes())
        samples.update(labels.astype(np.float32).tobytes())
        n = len(e['names'])
        pairs = torch.from_numpy(np.column_stack([keys//n, keys % n]))
        batches.append((e, pairs, torch.as_tensor(labels, dtype=torch.float32)))
    if not batches:
        raise ValueError('No retained positive training examples')
    torch.manual_seed(SEED)
    model = helpers['TemporalGraphModel'](hidden=16)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    initial_sha256 = tensor_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=1e-4)
    losses = []
    graph_gradient = 0.
    for epoch in range(epochs):
        total = 0.
        model.train()
        for e, pairs, labels in batches:
            optimizer.zero_grad()
            h = model.encode(e['graphs'], len(e['names']))
            loss = binary_loss(model.score(h, pairs), labels, loss_name)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            if epoch == 0:
                graph_gradient += sum(p.grad.abs().sum().item() for name, p in model.named_parameters()
                                      if not name.startswith('decoder.') and p.grad is not None)
            optimizer.step()
            total += loss.item()
        losses.append(total/len(batches))
    parameter_change = sum((p.detach()-initial[name]).abs().sum().item()
                           for name, p in model.named_parameters())
    if graph_gradient <= 0 or parameter_change <= 0:
        raise RuntimeError('No learning through graph/GRU parameters')
    model.eval()
    destination.mkdir(parents=True, exist_ok=True)
    stem = f'through{last_year}_{window}yr_{loss_name}'
    checkpoint = destination / f'model_{stem}.pt'
    torch.save(dict(state_dict=model.state_dict(), architecture=ARCHITECTURE, hidden=16,
                    pair_features=0, policy=POLICY, window=window, last_year=last_year,
                    loss_name=loss_name, loss_spec=LOSSES[loss_name], epochs=epochs, seed=SEED,
                    initial_sha256=initial_sha256, samples_sha256=samples.hexdigest()), checkpoint)
    pd.DataFrame(dict(epoch=range(1, epochs+1), loss=losses)).to_csv(destination/f'loss_{stem}.csv', index=False)
    return dict(model=model, checkpoint=checkpoint, initial_sha256=initial_sha256,
                samples_sha256=samples.hexdigest(), graph_gradient_l1=graph_gradient,
                parameter_change_l1=parameter_change, initial_loss=losses[0], final_loss=losses[-1])


def load_model(checkpoint, helpers):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (saved['architecture'] != ARCHITECTURE or saved['policy'] != POLICY or
            saved['pair_features'] != 0 or saved['loss_spec'] != LOSSES[saved['loss_name']]):
        raise ValueError('Checkpoint does not match minimal-model experiment')
    model = helpers['TemporalGraphModel'](hidden=saved['hidden'])
    model.load_state_dict(saved['state_dict'])
    return model.eval()


@torch.no_grad()
def evaluate_models(example, models, phase):
    n = len(example['names'])
    positives = np.array(sorted(example['positives']), dtype=np.int64)
    historical = np.array(sorted(example['previous']), dtype=np.int64)
    retained = positives[filter_masks(example['profile'], positives, historical)[POLICY]]
    states = {name: model.encode(example['graphs'], n) for name, model in models.items()}
    tops = {name: (np.array([], dtype=np.int64), np.array([], dtype=float)) for name in models}
    count = 0
    for start in range(0, n-1, 32):
        keys = np.concatenate([a*n+np.arange(a+1, n, dtype=np.int64)
                               for a in range(start, min(start+32, n-1))])
        keys = keys[filter_masks(example['profile'], keys, historical)[POLICY]]
        count += len(keys)
        if not len(keys):
            continue
        pairs = torch.from_numpy(np.column_stack([keys//n, keys % n]))
        for name, model in models.items():
            scores = model.score(states[name], pairs).numpy().astype(float)
            if not np.isfinite(scores).all():
                raise RuntimeError('Nonfinite evaluation scores')
            kk, ss = keep_top(keys, scores)
            tops[name] = keep_top(np.r_[tops[name][0], kk], np.r_[tops[name][1], ss])
    metrics, predictions = [], []
    full = n*(n-1)//2
    for name, (keys, scores) in tops.items():
        row = ranking_metrics(keys, scores, example['positives'], historical, full)
        row.update(phase=phase, year=example['year'], window=example['window'], loss=name, policy=POLICY,
                   candidates=count, candidate_reduction=1-count/full if full else 0.,
                   retained_positives=len(retained), filter_recall=len(retained)/len(positives) if len(positives) else 0.,
                   first_positives=len(example['positives']-example['previous']),
                   first_retained=len(set(map(int, retained))-example['previous']))
        metrics.append(row)
        for rank, (key, score) in enumerate(zip(keys, scores), 1):
            a, b = divmod(int(key), n)
            predictions.append(dict(phase=phase, year=example['year'], window=example['window'], loss=name,
                                    rank=rank, company_a=example['names'][a], company_b=example['names'][b],
                                    score=float(score), observed=int(key) in example['positives'],
                                    repeated=int(key) in example['previous']))
    return metrics, predictions


def aggregate_metrics(metrics):
    columns = ['candidates', 'full_candidates', 'positives', 'retained_positives',
               'first_positives', 'first_retained']
    columns += [f'{prefix}{k}' for k in [100, 500, 1000]
                for prefix in ['hits', 'predictions', 'first_hits', 'repeat_hits']]
    result = metrics.groupby(['phase', 'window', 'loss'], as_index=False)[columns].sum()
    for k in [100, 500, 1000]:
        result[f'precision{k}'] = result[f'hits{k}']/result[f'predictions{k}'].replace(0, np.nan)
        result[f'recall{k}'] = result[f'hits{k}']/result.positives.replace(0, np.nan)
    result['filter_recall'] = result.retained_positives/result.positives.replace(0, np.nan)
    result['candidate_reduction'] = 1-result.candidates/result.full_candidates.replace(0, np.nan)
    return result


def select_validation(metrics):
    validation = aggregate_metrics(metrics[metrics.phase == 'validation'])
    if validation.empty:
        raise ValueError('Validation metrics required before selection')
    row = validation.sort_values(['hits100', 'hits1000', 'window', 'loss'],
                                 ascending=[False, False, True, True]).iloc[0]
    return dict(window=int(row.window), loss=row.loss, policy=POLICY,
                hits100=int(row.hits100), hits1000=int(row.hits1000),
                rule='pooled validation hits100, hits1000, smaller window, alphabetical loss')


def run_experiment(destination=OUT):
    destination.mkdir(parents=True, exist_ok=True)
    if (destination/'manifest.json').exists():
        raise FileExistsError('Completed experiment exists; use a new output directory')
    started = time.time()
    inputs = [ROOT/'data/processed/cases_clean.parquet', SOURCE_NOTEBOOK,
              Path(__file__), ROOT/'src/sector_pruning.py', ROOT/'src/build_sector_graph.py']
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    cases = pd.read_parquet(inputs[0]).query('year <= 2025').copy()
    if not cases.case_id.is_unique or not (cases.date.dt.year == cases.year).all():
        raise ValueError('Inconsistent case dates or duplicate case IDs')
    helpers = load_simple_helpers()
    metrics, predictions, learning, sample_counts, graph_counts = [], [], [], [], []

    def progress(stage, **detail):
        record = dict(stage=stage, elapsed_seconds=round(time.time()-started, 1), **detail)
        (destination/'progress.json').write_text(json.dumps(record, indent=2)+'\n')
        print(json.dumps(record), flush=True)

    def examples_for(window, years):
        examples = []
        for year in years:
            e = prepare_example(cases, year, window, helpers)
            keys, labels = sample_filtered(e, seed=SEED+year)
            examples.append((e, keys, labels))
            sample_counts.append(dict(window=window, year=year, positives=int(labels.sum()),
                                      negatives=int((labels == 0).sum()),
                                      samples_sha256=hashlib.sha256(keys.tobytes()+labels.tobytes()).hexdigest()))
            graph_counts.append(dict(window=window, year=year, annual_graphs=len(e['graphs']),
                                     graph_years='|'.join(map(str, e['graph_years'])), known_companies=len(e['names'])))
        return examples

    def fit_all(examples, last_year, window):
        models = {}
        records = []
        for loss_name in LOSSES:
            progress('training', window=window, loss=loss_name, last_year=last_year)
            start = time.time()
            entry = fit_model(examples, helpers, last_year, window, loss_name, destination)
            models[loss_name] = entry['model']
            record = {k: v for k, v in entry.items() if k not in ['model', 'checkpoint']}
            record.update(window=window, loss=loss_name, last_year=last_year, seconds=time.time()-start)
            records.append(record)
            learning.append(record)
            pd.DataFrame(learning).to_csv(destination/'learning_checks.csv', index=False)
            progress('fit_complete', window=window, loss=loss_name, last_year=last_year,
                     fit_seconds=round(time.time()-start, 1))
        if len({r['initial_sha256'] for r in records}) != 1 or len({r['samples_sha256'] for r in records}) != 1:
            raise RuntimeError('Losses did not receive matched initialization and training samples')
        return models

    def score_years(window, years, models, phase):
        for year in years:
            progress('scoring', phase=phase, window=window, year=year)
            e = prepare_example(cases, year, window, helpers)
            rr, pp = evaluate_models(e, models, phase)
            metrics.extend(rr)
            predictions.extend(pp)
            pd.DataFrame(rr).to_csv(destination/f'metrics_{phase}_{year}_{window}yr.csv', index=False)
            pd.DataFrame(pp).to_csv(destination/f'predictions_{phase}_{year}_{window}yr.csv', index=False)
            pd.DataFrame(metrics).to_csv(destination/'metrics_by_year.csv', index=False)
            progress('scoring_complete', phase=phase, window=window, year=year,
                     hits100={r['loss']: r['hits100'] for r in rr})

    for window in WINDOWS:
        progress('preparing_development', window=window)
        examples = examples_for(window, range(1991, 2020))
        models = fit_all(examples, 2019, window)
        del examples
        gc.collect()
        score_years(window, [2020, 2021, 2022], models, 'validation')
        del models
        gc.collect()
    selected = select_validation(pd.DataFrame(metrics))
    frozen = dict(selection=selected, validation_sha256=hashlib.sha256(
        (destination/'metrics_by_year.csv').read_bytes()).hexdigest(),
        test_scoring_started=False, frozen_at_utc=pd.Timestamp.now(tz='UTC').isoformat())
    (destination/'selection_before_test.json').write_text(json.dumps(frozen, indent=2)+'\n')
    progress('validation_selection_frozen', selection=selected)
    for window in WINDOWS:
        progress('preparing_final', window=window)
        examples = examples_for(window, range(1991, 2023))
        models = fit_all(examples, 2022, window)
        del examples
        gc.collect()
        score_years(window, [2023, 2024, 2025], models, 'test')
        del models
        gc.collect()
    table = pd.DataFrame(metrics)
    aggregate_metrics(table).to_csv(destination/'aggregate_metrics.csv', index=False)
    pd.DataFrame(predictions).to_csv(destination/'top1000_predictions.csv', index=False)
    pd.DataFrame(sample_counts).drop_duplicates(['window', 'year']).to_csv(destination/'training_samples.csv', index=False)
    pd.DataFrame(graph_counts).drop_duplicates(['window', 'year']).to_csv(destination/'graph_counts.csv', index=False)
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != hashes[str(p.relative_to(ROOT))] for p in inputs):
        raise RuntimeError('Source/data changed during experiment')
    manifest = dict(architecture=ARCHITECTURE, pair_features=0, windows=WINDOWS, losses=LOSSES,
                    policy=POLICY, seed=SEED, epochs=EPOCHS, hidden=16, optimizer='Adam',
                    learning_rate=.01, weight_decay=.0001, negatives_per_retained_positive=20,
                    development_targets=[1991, 2019], validation_years=[2020, 2021, 2022],
                    final_targets=[1991, 2022], test_years=[2023, 2024, 2025],
                    final_refit='fixed through2022 for all test years',
                    graph_history='available annual graphs in [Y-W,Y), starting1990; no padding',
                    identity_history='all cases before Y; unseen target companies excluded',
                    selection=selected, sha256=hashes, seconds=time.time()-started,
                    torch_version=str(torch.__version__), numpy_version=str(np.__version__),
                    limitations=['Single seed, fixed hyperparameters', 'Reused evaluation years: exploratory',
                                 'Case sectors are not verified company industries',
                                 'Mixed NACE revisions not harmonized', 'Unknown future endpoints excluded',
                                 'No calibrated probabilities or2026 forecast'])
    (destination/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    progress('complete', selection=selected)
    return table, pd.DataFrame(predictions), manifest


if __name__ == '__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run_experiment()
