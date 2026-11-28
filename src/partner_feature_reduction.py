"""Matched partner-choice feature ablation for the annual merger forecasts."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from src import any_pair_loss_trial as apl, final_model_trial as fm, final_tuned_trial as ft
from src import full_population as fp, graph_boost_trial as gb
from src.any_pair_loss_metrics import TASKS
from src.temporal_graph_anypair import choose_activity

YEAR = 2025
CONFIG_BY_YEAR = {2015: 'merged_h05', 2020: 'merged_h05', 2025: 'merged_h1'}
FEATURES = {12: (2, 3, 6, 7, 9, 10, 26, 30, 37, 38, 39, 40)}
FEATURES[20] = tuple(sorted(FEATURES[12] + (0, 1, 4, 5, 29, 31, 41, 42)))


def select_features(width, base):
    return base[:, FEATURES[width]]


class FeatureView(ft.View):
    def __init__(self, data, evidence, width):
        super().__init__(data, evidence, False, False)
        self.width = width

    def features(self, e, v, store, logits, keys):
        base = self.data.features(e, v, store, logits, keys)
        return select_features(self.width, base)


def make_scorer(data, evidence, fitted, year):
    e, v, store, logits = data.year(year)
    n = e['n']
    base_activity = torch.from_numpy(logits.astype(np.float32))
    ready = torch.from_numpy(evidence.company(year))
    window = fm.window_for(year, 'full')
    graphs = data.graphs(year, window)
    companies = {}
    with torch.no_grad():
        for width, entry in fitted.items():
            model = entry['model']
            h = model.encoder(graphs)
            act = model.activity_logit(base_activity, h, ready)
            logp = F.logsigmoid(act).double().numpy()
            logq = F.logsigmoid(model.partner_logit(h, base_activity, ready)).double().numpy()
            companies[width] = (h, logp, logq)

    @torch.no_grad()
    def score(keys):
        a, b = keys // n, keys % n
        ai, bi = torch.from_numpy(a), torch.from_numpy(b)
        base = data.features(e, v, store, logits, keys)
        scores = {}
        for width, entry in fitted.items():
            h, logp, logq = companies[width]
            x = (torch.from_numpy(select_features(width, base)) - entry['mean']) / entry['scale']
            compat = entry['model'].compatibility(x, ai, bi, h).double().numpy()
            scores[width] = logp[a] + logp[b] + np.logaddexp(logq[a], logq[b]) + compat
        return scores

    return score


def run(data, evidence, out, widths, seed, smoke, year):
    started = time.monotonic()
    def log(*values):
        print(f'{year}, seed {seed}, elapsed {time.monotonic() - started:.1f}s', *values, flush=True)

    validation_year = year - 1
    training_years = tuple(range(fm.FIRST_TARGET, validation_year))
    config = CONFIG_BY_YEAR[year]
    activity, activity_scores = choose_activity(data, validation_year)
    data.use_activity(activity, seed)
    fits = {}
    epochs = 1 if smoke else fm.PARTNER_EPOCHS
    limit = 3 if smoke else None
    for width in widths:
        view = FeatureView(data, evidence, width)
        fits[width] = ft.fit_partner(data, evidence, config, training_years, seed, epochs, view=view)
        log(f'{width} features fitted', fits[width]['loss'][-1])

    tag = '_'.join(str(width) for width in widths) + f'_seed{seed}'
    checkpoint = {width: dict(weights=entry['model'].state_dict(), mean=entry['mean'],
                              scale=entry['scale']) for width, entry in fits.items()}
    if not smoke:
        path = out / f'fit_{tag}.pt'
        torch.save(checkpoint, path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)

    scorer = make_scorer(data, evidence, fits, validation_year)
    log('validation scoring started', validation_year)
    curves, _, _, val_info = fm.evaluate(data.examples[validation_year], scorer, limit=limit, log=log)
    thresholds = {width: float(fp.best_threshold(curve['any'])['threshold']) for width, curve in curves.items()}
    validation = {width: dict(average_precision=curve['any']['average_precision'],
                              candidates=curve['any']['total'], positives=curve['any']['positives'],
                              **fp.best_threshold(curve['any'])) for width, curve in curves.items()}
    log('validation complete', validation)
    frozen = {width: dict.fromkeys(('any',) + TASKS, value) for width, value in thresholds.items()}
    scorer = make_scorer(data, evidence, fits, year)
    log('test scoring started', year)
    test_curves, test, literature, test_info = fm.evaluate(data.examples[year], scorer, frozen, limit=limit, log=log)
    fp.atomic_json(out / f'results_{tag}.json', dict(
        input_sha256=data.base.source_sha256, year=year, validation_year=validation_year,
        training_target_years=[training_years[0], training_years[-1]], seed=seed, epochs=epochs, smoke=smoke,
        features={width: [col + 1 for col in FEATURES[width]] for width in widths},
        partner_config=ft.PARTNER[config], activity=activity, activity_validation_ap=activity_scores,
        threshold_rule='maximum joint validation F1', validation=validation, test=test,
        literature_metrics=literature,
        training_losses={width: entry['loss'] for width, entry in fits.items()},
        validation_curves=curves, test_curves=test_curves,
        validation_positive_score_drift=val_info['drift'], test_positive_score_drift=test_info['drift'],
    ))
    log('test complete', {width: metrics['any'] for width, metrics in test.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--year', type=int, choices=sorted(CONFIG_BY_YEAR), default=YEAR)
    parser.add_argument('--widths', nargs='+', type=int, choices=sorted(FEATURES), default=[20])
    parser.add_argument('--seed', type=int, choices=fm.SEEDS, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if len(set(args.widths)) != len(args.widths):
        parser.error('--widths must be unique')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        data = gb.BoostData(apl.Data())
        stream = fm.Stream(data.cases, data.examples[YEAR]['names'])
        evidence = ft.Evidence(data, stream)
        out = args.out / 'smoke' if args.smoke else args.out
        out.mkdir(exist_ok=True)
        run(data, evidence, out, args.widths, args.seed, args.smoke, args.year)


if __name__ == '__main__':
    main()
