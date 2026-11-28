"""Short, matched classical and six-qubit partner-choice trials on the annual merger forecasts."""

import argparse
import time
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits
from torch import nn

from src import partner_feature_reduction as compact, quantum_temporal as quantum

YEAR, WIDTH = 2025, 20
YEARS = (2015, 2020, 2025)
N_QUBITS, LAYERS = 6, 2


class QuantumMergerModel(compact.ft.PartnerModel):
    def __init__(self, width, config):
        nn.Module.__init__(self)
        hidden = config['hidden']
        self.ready_dim, self.history = 0, None
        self.encoder = quantum.HybridCaseEncoder('quantum', 16, N_QUBITS, LAYERS)
        state_width = self.encoder.out_dim
        self.pair = nn.Sequential(nn.Linear(width + 2 * state_width, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.propensity = nn.Sequential(nn.Linear(state_width, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.activity = nn.Sequential(nn.Linear(state_width, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.activity[-1].weight)
        nn.init.zeros_(self.activity[-1].bias)


def run(model, seed, epochs, out, year=YEAR):
    VALIDATION = year - 1
    started = time.monotonic()
    def log(*values):
        print(model, f'{time.monotonic() - started:.1f}s', *values, flush=True)

    ft, fm, fp = compact.ft, compact.fm, compact.fp
    config = 'merged_h05'
    model_class = QuantumMergerModel if model == 'quantum' else None
    data = compact.gb.BoostData(compact.apl.Data())
    activity, activity_validation = compact.choose_activity(data, VALIDATION)
    data.use_activity(activity, seed)
    stream = fm.Stream(data.cases, data.examples[YEAR]['names'])
    evidence = ft.Evidence(data, stream)
    years = tuple(range(fm.FIRST_TARGET, VALIDATION))
    view = compact.FeatureView(data, evidence, WIDTH)
    fit = ft.fit_partner(
        data, evidence, config, years, seed, epochs, view=view, log_epoch=log, model_class=model_class,
    )
    model_config = fit['cfg']
    if model == 'quantum':
        model_config = model_config | dict(family='qmerged', core='quantum')
    checkpoint = out / f'{model}_seed{seed}.pt'
    torch.save(dict(weights=fit['model'].state_dict(), mean=fit['mean'], scale=fit['scale']),
               checkpoint.with_suffix('.tmp'))
    checkpoint.with_suffix('.tmp').replace(checkpoint)

    def evaluate(year, thresholds=None):
        log('scoring', year)
        scorer = compact.make_scorer(data, evidence, {WIDTH: fit}, year)
        curves, rows, extra, _ = fm.evaluate(data.examples[year], scorer, thresholds, log=log)
        return curves[WIDTH]['any'], rows[WIDTH], extra[WIDTH]

    validation_curve, validation, validation_extra = evaluate(VALIDATION)
    threshold = fp.best_threshold(validation_curve)['threshold']
    assert validation['any']['threshold'] == threshold
    log('frozen validation threshold', threshold)
    test_curve, test, test_extra = evaluate(year, {WIDTH: dict.fromkeys(('any',) + compact.TASKS, threshold)})
    fp.atomic_json(out / f'{model}_seed{seed}.json', dict(
        model=model, n_qubits=N_QUBITS if model == 'quantum' else None,
        layers=LAYERS if model == 'quantum' else None, seed=seed, epochs=epochs,
        input_sha256=data.base.source_sha256, pair_feature_columns=[col + 1 for col in compact.FEATURES[WIDTH]],
        test_year=year, validation_year=VALIDATION, training_target_years=[years[0], years[-1]],
        activity=activity, activity_validation_ap=activity_validation, config=model_config, training_loss=fit['loss'],
        validation=validation['any'] | validation_extra, test=test['any'] | test_extra,
        test_diagnostics={task: test[task] for task in compact.TASKS},
        validation_precision_recall=validation_curve, test_precision_recall=test_curve,
    ))
    log('done', test['any'] | test_extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('quantum', 'classical'), required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--year', type=int, choices=YEARS, default=YEAR)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error('epochs and threads must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args.model, args.seed, args.epochs, args.out, args.year)


if __name__ == '__main__':
    main()
