"""Matched 20-feature baselines for the quantum/classical partner-choice merger trial.

For one forecast year and seed, fits on the same 20 pair features, training target years, activity logits and
full-population scoring as src/quantum_compact_merger_trial.py:
- Feature-only partner-choice network (control_h05: no graph encoder, same losses and historical-negative weight
  0.5 as the classical twin, 5 epochs).
- Joint Logistic Regression over C in {1, 0.1, 0.01, 0.001, 1e-4, 1e-5, 1e-6}. C is chosen by validation-year
  full-population average precision only; the test year is scored for every C so the choice can be audited.
Each model's combined-F1 cutoff is chosen on the validation year and frozen for the forecast year.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from src import partner_feature_reduction as compact

ft, fm, fp, apl = compact.ft, compact.fm, compact.fp, compact.apl
WIDTH, EPOCHS = 20, 5
YEARS = (2015, 2020, 2025)
GRID = {'logistic_c1': 1., 'logistic_c01': .1, 'logistic_c001': .01, 'logistic_c0001': 1e-3,
        'logistic_c1e4': 1e-4, 'logistic_c1e5': 1e-5, 'logistic_c1e6': 1e-6}
CONTROL = 'control_h05'
# Extension pass: C = 1e-6 was the smallest and best validated value, so continue the grid until validation AP
# stops rising. Written to baselines_ext_seed*.json; the report picks C over the union by validation AP only.
EXTENSION = {'logistic_c1e7': 1e-7, 'logistic_c1e8': 1e-8}


def fit_logistic(data, view, years, seed, C):
    xs, ys = [], []
    for t in years:
        e, v, store, logits = data.year(t)
        keys, y = apl.training_keys(e, store['y'], seed * 10000 + t, 'mixed')
        if y.any():
            xs.append(view.features(e, v, store, logits, keys))
            ys.append(y)
    x, y = np.concatenate(xs), np.concatenate(ys)
    scaler = StandardScaler().fit(x)
    return dict(scaler=scaler, model=LogisticRegression(C=C, max_iter=5000).fit(scaler.transform(x), y))


def make_scorer(data, control, logistic, year):
    e, v, store, logits = data.year(year)
    n = e['n']
    base_activity = torch.from_numpy(logits.astype(np.float32))
    ready = torch.zeros((n, 0))
    if control is not None:
        model = control['model']
        with torch.no_grad():
            logp = F.logsigmoid(model.activity_logit(base_activity, None, ready)).double().numpy()
            logq = F.logsigmoid(model.partner_logit(None, base_activity, ready)).double().numpy()

    @torch.no_grad()
    def score(keys):
        a, b = keys // n, keys % n
        x20 = compact.select_features(WIDTH, data.features(e, v, store, logits, keys))
        out = {}
        if control is not None:
            x = (torch.from_numpy(x20) - control['mean']) / control['scale']
            compat = model.compatibility(x, torch.from_numpy(a), torch.from_numpy(b), None).double().numpy()
            out[CONTROL] = logp[a] + logp[b] + np.logaddexp(logq[a], logq[b]) + compat
        for name, entry in logistic.items():
            out[name] = entry['model'].decision_function(entry['scaler'].transform(x20))
        return out

    return score


def run(year, seed, out, extension=False):
    started = time.monotonic()
    log = lambda *a: print(year, seed, f'{time.monotonic() - started:.1f}s', *a, flush=True)
    validation_year = year - 1
    data = compact.gb.BoostData(apl.Data())
    activity, activity_validation = compact.choose_activity(data, validation_year)
    data.use_activity(activity, seed)
    stream = fm.Stream(data.cases, data.examples[compact.YEAR]['names'])
    evidence = ft.Evidence(data, stream)
    years = tuple(range(fm.FIRST_TARGET, validation_year))
    view = compact.FeatureView(data, evidence, WIDTH)
    grid, tag = (EXTENSION, 'baselines_ext') if extension else (GRID, 'baselines')
    control = None
    if not extension:
        control = ft.fit_partner(data, evidence, CONTROL, years, seed, EPOCHS, view=view,
                                 log_epoch=lambda *a: log('control epoch', *a))
        log('control fitted', control['loss'][-1])
    logistic = {name: fit_logistic(data, view, years, seed, C) for name, C in grid.items()}
    log('logistic fitted')
    torch.save(dict(control=control and dict(weights=control['model'].state_dict(), mean=control['mean'],
                                             scale=control['scale']), logistic=logistic), out / f'{tag}_seed{seed}.pt')

    vcurves, vrows, vlit, _ = fm.evaluate(data.examples[validation_year], make_scorer(data, control, logistic,
                                                                                      validation_year), log=log)
    thresholds = {name: float(fp.best_threshold(c['any'])['threshold']) for name, c in vcurves.items()}
    chosen_c = max(grid, key=lambda name: vcurves[name]['any']['average_precision'])
    log('validation complete; chosen', chosen_c)
    frozen = {name: dict.fromkeys(('any',) + compact.TASKS, th) for name, th in thresholds.items()}
    tcurves, trows, tlit, _ = fm.evaluate(data.examples[year], make_scorer(data, control, logistic, year), frozen,
                                          log=log)
    fp.atomic_json(out / f'{tag}_seed{seed}.json', dict(
        year=year, validation_year=validation_year, seed=seed, epochs=EPOCHS,
        training_target_years=[years[0], years[-1]], input_sha256=data.base.source_sha256,
        pair_feature_columns=[c + 1 for c in compact.FEATURES[WIDTH]], activity=activity,
        activity_validation_ap=activity_validation, control_config=None if extension else ft.PARTNER[CONTROL],
        control_loss=None if extension else control['loss'], logistic_grid=grid, logistic_selected=chosen_c,
        selection_rule='C with the highest validation-year full-population average precision',
        threshold_rule='maximum combined validation F1, frozen for the forecast year',
        validation={name: vrows[name]['any'] | vlit[name] for name in vrows},
        test={name: trows[name]['any'] | tlit[name] for name in trows},
        test_diagnostics={name: {t: trows[name][t] for t in compact.TASKS} for name in trows},
        validation_precision_recall={name: c['any'] for name, c in vcurves.items()},
        test_precision_recall={name: c['any'] for name, c in tcurves.items()},
    ))
    log('done', {k: round(trows[k]['any']['average_precision'], 5) for k in trows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, choices=YEARS, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--extension', action='store_true', help='run the C = 1e-7, 1e-8 extension only')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args.year, args.seed, args.out, args.extension)


if __name__ == '__main__':
    main()
