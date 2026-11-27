"""Supplement to final_tuned_trial: Joint Logistic Regression with stronger regularisation (C = 0.001, 0.01).

Added after the first validation results showed that the original grid C in {0.1, 1} fell well below the joint
Logistic Regression of the earlier rolling-origin trial, whose grid reached C = 0.001. The extra settings use the
same features (44 historical + 6 spectral), training sample, activity logits, full-population scoring and
validation-only thresholds as the main run, so that the baseline is not weakened. Test results are written to
separate files (validation_logistic_seed*.json, test_logistic_seed*.json) and merged by final_tuned_report.
"""
import argparse
import time

from threadpoolctl import threadpool_limits
import torch

from src import any_pair_loss_trial as apl, full_population as fp, graph_boost_trial as gb
from src import final_model_trial as fm, final_tuned_trial as ft, pmp_activity_trial as pt
from src.any_pair_loss_metrics import TASKS
from src.temporal_graph_anypair import choose_activity

EXTRA = {'logistic_c0001': .001, 'logistic_c001': .01}
# Second pass, run because C = 0.001 was the best and smallest validated value: extend the grid one step.
STRONGER = {'logistic_c00001': .0001}
# Third pass: C = 0.0001 was again the best and smallest value, so continue until validation AP stops rising.
STRONGEST = {'logistic_c1e5': 1e-5, 'logistic_c1e6': 1e-6}


def run(data, stream, evidence, year, seed, limit, out, grid=EXTRA, suffix='_logistic'):
    folder = out / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log = lambda *a: print(year, seed, *a, round(time.monotonic() - started), flush=True)
    validation = year - 1
    years = list(range(fm.FIRST_TARGET, validation))
    activity, _ = choose_activity(data, validation)
    data.use_activity(activity, seed)
    logits = pt.load_logits(data.base, activity, seed)
    fitted = dict(partner={}, tgn={}, dyg={}, logistic={c: ft.fit_logistic(data, evidence, years, seed, C)
                                                         for c, C in grid.items()})
    log('fitted logistic')

    def scorer(y):
        full = ft.make_scorer(data, evidence, stream, y, fitted, logits, 'cpu', log)
        return lambda keys: {k: v for k, v in full(keys).items() if k in grid}

    vcurves, vmetrics, vlit, vextra = fm.evaluate(data.examples[validation], scorer(validation), limit=limit, log=log)
    thresholds = {name: float(fp.best_threshold(c['any'])['threshold']) for name, c in vcurves.items()}
    vrows = [dict(config=name, family='logistic', seed=seed, year=year, validation_year=validation,
                  **vmetrics[name]['any'], **vlit[name]) for name in vmetrics]
    fp.atomic_json(folder / f'validation{suffix}_seed{seed}.json', dict(
        rows=vrows, thresholds=thresholds, activity_source=activity, training_target_years=[years[0], years[-1]],
        drift=vextra['drift'], settings=dict(logistic=grid, limit=limit), input_sha256=data.base.source_sha256))
    log('validation complete')

    frozen = {name: {t: th for t in ('any',) + TASKS} for name, th in thresholds.items()}
    curves, metrics, lit, extra = fm.evaluate(data.examples[year], scorer(year), frozen, limit=limit, log=log)
    rows = [dict(config=name, family='logistic', seed=seed, year=year, population=population, **r,
                 **(lit[name] if population == 'any' else {}))
            for name, views in metrics.items() for population, r in views.items()]
    fp.atomic_json(folder / f'test{suffix}_seed{seed}.json', dict(
        rows=rows, curves={k: {'any': c['any']} for k, c in curves.items()}, drift=extra['drift']))
    log('test complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, choices=ft.YEARS, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--stronger', action='store_true', help='run the C = 0.0001 extension')
    parser.add_argument('--strongest', action='store_true', help='run the C = 1e-5, 1e-6 extension')
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        data = gb.BoostData(apl.Data())
        stream = fm.Stream(data.cases, data.examples[2025]['names'])
        evidence = ft.Evidence(data, stream)
        run(data, stream, evidence, args.year, args.seed, 3 if args.smoke else None,
            ft.OUT / 'smoke' if args.smoke else ft.OUT,
            *((STRONGEST, '_logistic_strongest') if args.strongest else
              (STRONGER, '_logistic_stronger') if args.stronger else (EXTRA, '_logistic')))


if __name__ == '__main__':
    main()
