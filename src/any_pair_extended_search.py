"""Expanded validation search for the existing any-pair prediction task."""
import argparse
import hashlib
import json
import time

import lightgbm as lgb
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src import full_population as fp
from src.any_pair_loss_metrics import evaluate_scores
from src.any_pair_loss_trial import Data, fit_neural, fit_tree, make_rows, save_neural, scorer, V6

OUT = fp.ROOT / 'results/analysis/any_pair_extended'
PRIOR = fp.ROOT / 'results/analysis/any_pair_losses'
CONFIGS = {
    'cross_entropy_48': dict(specification=('cross_entropy', 'activity', 1.), epochs=48, hidden=24),
    'cross_entropy_96': dict(specification=('cross_entropy', 'activity', 1.), epochs=96, hidden=64, learning_rate=.001),
    'weighted_48': dict(specification=('cross_entropy', 'activity', 4.), epochs=48, hidden=64, learning_rate=.001),
    'focal_48': dict(specification=('focal', 'activity', 4.), epochs=48, hidden=64, learning_rate=.001),
    'pairwise_48': dict(specification=('pairwise', 'activity', 1.), epochs=48, hidden=24, learning_rate=.001),
    'pairwise_96': dict(specification=('pairwise', 'activity', 1.), epochs=96, hidden=64, learning_rate=.001),
    'ap_48': dict(specification=('average_precision', 'activity', .2), epochs=48, hidden=24, learning_rate=.001),
    'ap_96': dict(specification=('average_precision', 'activity', 1.), epochs=96, hidden=64, learning_rate=.001),
}
VARIANTS = ('plain', 'blend', 'activity_half', 'activity_extra')


def combine(raw, activity):
    result = {V6: raw[V6]}
    for name, score in raw.items():
        if name == V6:
            continue
        result[name + '/plain'] = score
        result[name + '/blend'] = .5 * score + .5 * raw[V6]
        result[name + '/activity_half'] = score - .5 * activity
        result[name + '/activity_extra'] = score + .5 * activity
    return result


def make_scorer(data, year, entries, tree, keep=None):
    base = scorer(data, year, entries, [(V6, tree)])
    e, _, _, logits = data.year(year)
    logp = -np.logaddexp(0., -logits)

    def scores(keys):
        raw = base(keys)
        values = combine(raw, logp[keys // e['n']] + logp[keys % e['n']])
        return values if keep is None else {name: values[name] for name in keep}
    return scores


def run_fingerprint(year, source_sha256):
    source_files = ['any_pair_extended_search.py', 'any_pair_loss_trial.py',
                    'any_pair_loss_metrics.py', 'any_pair_tree_scores.py',
                    'v4_experiment.py', 'v4_features.py', 'v5_experiment.py', 'v6_anypair.py']
    paths = [fp.ROOT / 'src' / name for name in source_files]
    paths += [PRIOR / str(year) / f'trees_{tag}_seed{seed}.txt'
              for tag, seed in ((1, 42), (3, 43), (5, 44))]
    payload = dict(source_sha256=source_sha256, configs=CONFIGS, negative_batch=4096,
                   source_and_checkpoints={str(p.relative_to(fp.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                           for p in paths})
    return json.loads(json.dumps(payload))


def run(year):
    folder = OUT / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    data = Data()
    fingerprint = run_fingerprint(year, data.source_sha256)
    manifest = folder / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != fingerprint:
            raise ValueError('Experiment provenance changed. Use a fresh output folder.')
    elif (folder / 'validation.json').exists():
        raise ValueError('Existing experiment lacks a provenance manifest')
    else:
        fp.atomic_json(manifest, fingerprint)
    start = time.monotonic()
    validation = year - 1
    path = folder / 'validation.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['source_sha256'] != data.source_sha256 or saved['configs'] != json.loads(json.dumps(CONFIGS)):
            raise ValueError('Validation cache does not match the experiment')
        selections = saved['selections']
        metrics = saved['metrics']
    else:
        rows = make_rows(data, range(1998, validation), 42, 'activity')
        entries = {}
        for name, config in CONFIGS.items():
            entries[name] = fit_neural(rows, seed=42, negative_batch=4096, **config)
            save_neural(entries[name], folder / ('validation_' + name + '.pt'))
            print(year, 'validation fitted', name, round(time.monotonic() - start), flush=True)
        tree = fit_tree(data, validation, 42, False)
        tree.save_model(str(folder / 'validation_version6.txt'))
        curves, metrics = evaluate_scores(
            data.examples[validation], make_scorer(data, validation, entries, tree),
            progress=lambda task, n: print(year, 'validation scored', task, n, flush=True),
        )
        selections = {
            'Validation F1 selection': max(metrics, key=lambda k: (metrics[k]['any']['f1'], metrics[k]['any']['average_precision'])),
            'Validation average precision selection': max(metrics, key=lambda k: metrics[k]['any']['average_precision']),
        }
        fp.atomic_json(path, dict(source_sha256=data.source_sha256, configs=CONFIGS, metrics=metrics,
                                 curves=curves, selections=selections, validation_year=validation))
        del entries, rows, tree
    keep = sorted(set(selections.values()) | {V6})
    required = sorted({name.split('/')[0] for name in keep if name != V6})
    results = []
    for seed in (42, 43, 44):
        done = folder / f'test_seed{seed}.json'
        if done.exists():
            saved = json.loads(done.read_text())
            results.extend(saved['rows'])
            continue
        rows = make_rows(data, range(1998, year), seed, 'activity')
        entries = {}
        for name in required:
            entries[name] = fit_neural(rows, seed=seed, negative_batch=4096, **CONFIGS[name])
            save_neural(entries[name], folder / f'{name}_seed{seed}.pt')
        # Exact same replay checkpoint from the first experiment set.
        tag = {42: 1, 43: 3, 44: 5}[seed]
        tree = lgb.Booster(model_file=str(PRIOR / str(year) / f'trees_{tag}_seed{seed}.txt'))
        thresholds = {name: {task: row['threshold'] for task, row in metrics[name].items()} for name in keep}
        curves, test = evaluate_scores(
            data.examples[year], make_scorer(data, year, entries, tree, keep), thresholds,
            progress=lambda task, n: print(year, seed, 'test scored', task, n, flush=True),
        )
        output = []
        for label, name in dict(selections, **{'Version 6 reference': V6}).items():
            for task, row in test[name].items():
                output.append(dict(model=label, selected=name, year=year, seed=seed, population=task, **row))
        fp.atomic_json(done, dict(rows=output, curves=curves))
        results.extend(output)
        print(year, seed, 'finished', round(time.monotonic() - start), flush=True)
    fp.atomic_json(folder / 'results.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', type=int, required=True, choices=(2015, 2020, 2025))
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args.year)
