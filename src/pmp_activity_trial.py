"""Swap the stage-1 company-activity model inside Version 5 and Version 6.

Everything except stage 1 matches the November any-pair replay
(``src.any_pair_loss_trial``): pairing-tree settings, 44 pair features, 25%
both-active negative subsample, seeds, forecast years and full-population
evaluation. Stage-1 variants: the LightGBM reference, a feature-only neural
network, a shared-weight graph network and the PMP-style partitioned network
(``src.pmp_activity``).

Per forecast year Y: validation fits use cutoff Y-1 and seed 42; F1-maximising
thresholds are frozen on year Y-1 for every model and population. Final fits
use cutoff Y with seeds 42-44 (neural stage 1 paired with the same seed).
"""
import argparse
import json
import pickle
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from src import any_pair_loss_trial as apl, full_population as fp, pmp_activity as pa
from src import v2_features as vf, v4_features as f4
from src.any_pair_loss_metrics import evaluate_scores
from src.any_pair_tree_scores import compile_references

OUT = fp.ROOT / 'results/analysis/pmp_activity'
YEARS, SEEDS = (2015, 2020, 2025), (42, 43, 44)
STAGE1 = {
    'lightgbm': 'LightGBM activity (reference)',
    'mlp': 'Feature-only Neural Network activity',
    'gnn': 'Graph Neural Network activity, shared neighbour weights',
    'pmp': 'Partitioned Message Passing activity',
}
PAIRING = {apl.V5: True, apl.V6: False}  # name -> first-time only


class VariantData:
    """The shared cache with one stage-1 logit table swapped in."""

    def __init__(self, base, logits):
        self.examples, self.extras, self.store = base.examples, base.extras, base.store
        self.logits = logits


def load_logits(base, variant, seed):
    if variant == 'lightgbm':
        return base.logits
    with (pa.CACHE / f'logits_{variant}_seed{seed}.pkl').open('rb') as f:
        saved = pickle.load(f)
    if saved['settings'] != pa.SETTINGS:
        raise ValueError('Stage-1 cache used different settings')
    logits = dict(saved['logits'])
    for year, value in logits.items():
        if value is None:
            logits[year] = np.zeros(base.examples[year]['n'])
        elif len(value) != base.examples[year]['n']:
            raise ValueError(f'Stage-1 logits misaligned for {variant} {seed} {year}')
    return logits


def multi_scorer(base, year, entries, cache):
    """entries: tag -> (logits table, booster). One feature pass per batch serves every model."""
    e, v, s = base.examples[year], base.extras[year], base.store[year]
    trees = compile_references([(tag, booster) for tag, (_, booster) in entries.items()], cache)
    tables = {tag: (logits[year], -np.logaddexp(0., -logits[year])) for tag, (logits, _) in entries.items()}

    def score(keys):
        n = e['n']
        a, b = keys // n, keys % n
        shared = [vf.features(e, v, keys), f4.pair_extra(e, s['cx'], s['P'], s['aff'], s['lb'], keys)]
        output, built = {}, {}
        for tag, (logit, logp) in tables.items():
            marker = id(logit)
            if marker not in built:
                la, lb = logit[a], logit[b]
                # Same column order and cast as src.v4_experiment.features.
                built[marker] = np.column_stack(shared + [np.minimum(la, lb), np.maximum(la, lb), la + lb]
                                                ).astype(np.float32)
            output[tag] = logp[a] + logp[b] - np.logaddexp(0., -trees[tag](built[marker]))
        return output

    return score


def stage1_rows(base, variant, seed, logits, years):
    rows = []
    for year in years:
        y = base.store[year]['y']
        rows.append(dict(stage1=STAGE1[variant], seed=seed, year=year, companies=len(y), active=int(y.sum()),
                         auc=float(roc_auc_score(y, logits[year])),
                         average_precision=float(average_precision_score(y, logits[year]))))
    return rows


def run_year(base, year, variants):
    folder = OUT / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log = lambda *a: print(year, *a, round(time.monotonic() - started), flush=True)
    validation = year - 1
    entries, names = {}, {}
    for variant in variants:
        vdata = VariantData(base, load_logits(base, variant, 42))
        for pairing, first_only in PAIRING.items():
            tag = f'{variant}_{"v5" if first_only else "v6"}_val'
            entries[tag] = (vdata.logits, apl.fit_tree(vdata, validation, 42, first_only))
            names[tag] = (variant, pairing, 42)
            log('validation fit', tag)
    first_only = [t for t, (_, p, _) in names.items() if PAIRING[p]]
    progress = lambda task, size: log('validation', task, size)
    vcurves, vmetrics = evaluate_scores(base.examples[validation],
                                        multi_scorer(base, validation, entries, apl.CACHE / 'compiled'),
                                        first_only=first_only, progress=progress)
    thresholds = {f'{v}|{p}': {pop: row['threshold'] for pop, row in vmetrics[t].items()}
                  for t, (v, p, _) in names.items()}
    vrows = [dict(stage1=STAGE1[v], pairing=p, year=validation, population=pop, **row)
             for t, (v, p, _) in names.items() for pop, row in vmetrics[t].items()]
    selected = max(variants, key=lambda v: vmetrics[f'{v}_v6_val']['any']['average_precision'])
    fp.atomic_json(folder / 'validation.json', dict(
        validation_year=validation, rows=vrows, thresholds=thresholds, selected_stage1=selected,
        selection_rule='highest Version 6 combined validation average precision, seed 42',
        curves={t: c for t, c in vcurves.items()}, settings=pa.SETTINGS))
    del entries
    log('validation complete; selected', selected)

    entries, names, s1 = {}, {}, []
    for seed in SEEDS:
        for variant in variants:
            vdata = VariantData(base, load_logits(base, variant, seed))
            s1 += stage1_rows(base, variant, seed, vdata.logits, (validation, year))
            for pairing, first in PAIRING.items():
                tag = f'{variant}_{"v5" if first else "v6"}_seed{seed}'
                booster = apl.fit_tree(vdata, year, seed, first)
                booster.save_model(str(folder / f'{tag}.txt'))
                entries[tag] = (vdata.logits, booster)
                names[tag] = (variant, pairing, seed)
                log('test fit', tag)
    fp.atomic_json(folder / 'checkpoints.json', names)
    chosen = {t: thresholds[f'{v}|{p}'] for t, (v, p, _) in names.items()}
    first_only = [t for t, (_, p, _) in names.items() if PAIRING[p]]
    progress = lambda task, size: log('test', task, size)
    curves, metrics = evaluate_scores(base.examples[year], multi_scorer(base, year, entries, apl.CACHE / 'compiled'),
                                      chosen, first_only=first_only, progress=progress)
    rows = [dict(stage1=STAGE1[v], pairing=p, seed=sd, year=year, population=pop, **row)
            for t, (v, p, sd) in names.items() for pop, row in metrics[t].items()]
    fp.atomic_json(folder / 'test.json', dict(rows=rows, curves=curves, stage1=s1))
    log('test complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', type=int, nargs='+', choices=YEARS, default=YEARS)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        base = apl.Data()
        for year in args.years:
            run_year(base, year, tuple(STAGE1))


if __name__ == '__main__':
    main()
