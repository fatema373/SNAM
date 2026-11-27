"""Partner-choice graph model with spectral graph embeddings, ensembles and pooled validation.

Builds on ``src.case_partner_graph`` (best combined average precision so far) and
``src.graph_boost_trial``:

- Partner trainings: feature-only and 10-year Temporal Graph Neural Network encoders, each with
  and without the six spectral graph-embedding features; each scored partner-pool normalised and
  unnormalised (8 configurations).
- Temporal Graph Neural Network pair model, 7-year history, average-precision loss (as a
  different-structure member for the ensemble).
- Ensembles fixed in advance: the mean log-score of all 8 partner configurations, and an equal
  blend of that partner ensemble with the 7-year temporal pair model.
- Validation over the three years before each forecast (seed 42); thresholds maximise F1
  pooled over those years on the fixed log-score grid; selection by pooled F1 (ties: mean
  validation average precision) and, separately, by mean validation average precision.
- Test: seeds 42-44, every eligible pair, frozen thresholds.
"""
import argparse
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src import any_pair_loss_trial as apl, case_partner_graph as cp, full_population as fp
from src import graph_boost_trial as gb
from src.any_pair_loss_metrics import TASKS, evaluate_scores
from src.temporal_graph_anypair import choose_activity

OUT = fp.ROOT / 'results/analysis/partner_plus'
YEARS, SEEDS = (2015, 2020, 2025), (42, 43, 44)
VALIDATION_YEARS = 3
TRAININGS = {'features': (None, False), 'features_spectral': (None, True),
             'graph_10yr': (10, False), 'graph_10yr_spectral': (10, True)}
PARTNER_CONFIGS = [f'{t}_{s}' for t in TRAININGS for s in cp.SCORINGS]
TEMPORAL = 'temporal_7yr_ap'
# Unnormalised partner scores are not bounded by 0, so the grid is wider.
GRID = np.round(np.arange(-60., 60., .005), 3)[::-1].copy()
ENSEMBLES = {'ensemble_partner': None, 'ensemble_partner_temporal': None}
CONFIGS = PARTNER_CONFIGS + [TEMPORAL] + list(ENSEMBLES)


def label(config):
    if config == TEMPORAL:
        return 'Temporal Graph Neural Network pair model, 7-year history, average-precision loss'
    if config == 'ensemble_partner':
        return 'Ensemble of all eight partner-choice configurations'
    if config == 'ensemble_partner_temporal':
        return 'Partner-choice ensemble blended equally with the 7-year Temporal Graph Neural Network'
    training, scoring = config.rsplit('_', 1)
    window, spectral = TRAININGS[training]
    norm = 'partner-pool normalised' if scoring == 'normalized' else 'unnormalised'
    extra = ', spectral graph embeddings' if spectral else ''
    if window is None:
        return f'Feature-only partner-choice network{extra}, {norm}'
    return f'Case-level partner-choice Temporal Graph Neural Network, {window}-year history{extra}, {norm}'


class SpectralView:
    """Data view whose pair features include the spectral columns."""

    def __init__(self, data):
        self.data = data

    def year(self, year):
        return self.data.year(year)

    def graphs(self, year, window):
        return self.data.graphs(year, window)

    def features(self, e, v, store, logits, keys):
        return np.hstack([self.data.features(e, v, store, logits, keys),
                          self.data.spectral_features(e['year'], keys)])


def fit_partner(data, training, years, seed):
    window, spectral = TRAININGS[training]
    cp.TRAININGS[training] = window  # cp.fit looks the window up by name
    return cp.fit(SpectralView(data) if spectral else data, training, years, seed)


def fit_all(data, years, seed):
    partner = {t: fit_partner(data, t, years, seed) for t in TRAININGS}
    temporal = gb.fit(data, 'graph_7yr_ap', years, seed)
    return partner, temporal


def scorer(data, year, partner, temporal, log, names=None):
    """Return a batch scorer emitting every configuration; ``names`` maps config -> output tag."""
    plain = {t: e for t, e in partner.items() if not TRAININGS[t][1]}
    spectral = {t: e for t, e in partner.items() if TRAININGS[t][1]}
    s_plain, coverage = cp.scorer(data, year, plain, log)
    s_spectral, _ = cp.scorer(SpectralView(data), year, spectral, log)
    s_temporal = gb.scorer(data, year, {TEMPORAL: temporal}, {})
    names = names or {c: c for c in CONFIGS}

    def score(keys):
        out = {**s_plain(keys), **s_spectral(keys), **s_temporal(keys)}
        out['ensemble_partner'] = np.mean([out[c] for c in PARTNER_CONFIGS], axis=0)
        out['ensemble_partner_temporal'] = .5 * (out['ensemble_partner'] + out[TEMPORAL])
        return {names[c]: out[c] for c in CONFIGS}

    return score, coverage


def run_year(data, year):
    folder = OUT / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log = lambda *a: print(year, *a, round(time.monotonic() - started), flush=True)
    activity, activity_scores = choose_activity(data, year - 1)
    data.use_activity(activity, 42)
    log('activity source', activity, activity_scores)
    validation_years = list(range(year - VALIDATION_YEARS, year))
    grid = {t: GRID for t in ('any',) + TASKS}
    curves_by, ap_by, coverage_by = {c: [] for c in CONFIGS}, {c: [] for c in CONFIGS}, {}
    for vy in validation_years:
        partner, temporal = fit_all(data, range(1998, vy), 42)
        log('validation fits', vy)
        score, coverage_by[vy] = scorer(data, vy, partner, temporal, log)
        curves, metrics = evaluate_scores(data.examples[vy], score,
                                          additional_thresholds={c: grid for c in CONFIGS})
        for c in CONFIGS:
            curves_by[c].append(curves[c])
            ap_by[c].append({p: r['average_precision'] for p, r in metrics[c].items()})
        log('validation scored', vy)
    choice = {c: gb.pooled_choice(curves_by[c], GRID) for c in CONFIGS}
    mean_ap = {c: float(np.mean([a['any'] for a in ap_by[c]])) for c in CONFIGS}
    f1_pick = max(CONFIGS, key=lambda c: (choice[c]['any']['f1'], mean_ap[c]))
    ap_pick = max(CONFIGS, key=mean_ap.get)
    thresholds = {c: {p: choice[c][p]['threshold'] for p in choice[c]} for c in CONFIGS}
    fp.atomic_json(folder / 'validation.json', dict(
        validation_years=validation_years, activity_source=activity, activity_validation_ap=activity_scores,
        selected_by_f1=f1_pick, selected_by_average_precision=ap_pick, pooled_validation=choice,
        validation_average_precision=ap_by, mean_validation_average_precision=mean_ap, thresholds=thresholds,
        partner_pool_coverage=coverage_by, grid=dict(start=float(GRID[-1]), stop=float(GRID[0]), step=.005),
        settings=dict(hidden=cp.HIDDEN, epochs=cp.EPOCHS, pool=cp.POOL, trainings=TRAININGS,
                      temporal=dict(window=7, hidden=32, epochs=24, loss='average_precision')),
        input_sha256=data.base.source_sha256))
    log('validation complete; F1 pick', f1_pick, 'AP pick', ap_pick)

    rows, curves_out, names, coverages = [], {}, {}, {}
    for seed in SEEDS:
        data.use_activity(activity, seed)
        partner, temporal = fit_all(data, range(1998, year), seed)
        for t, entry in partner.items():
            torch.save({k: v for k, v in entry.items() if k != 'model'} | {'state_dict': entry['model'].state_dict()},
                       folder / f'{t}_seed{seed}.pt')
        apl.save_neural(temporal[0], folder / f'{TEMPORAL}_seed{seed}.pt')
        log('test fits', seed)
        tags = {c: f'{c}_seed{seed}' for c in CONFIGS}
        names.update({t: (c, seed) for c, t in tags.items()})
        score, coverages[seed] = scorer(data, year, partner, temporal, log, tags)
        c, m = evaluate_scores(data.examples[year], score, {tags[k]: thresholds[k] for k in CONFIGS})
        curves_out.update(c)
        for tag, views in m.items():
            config, sd = names[tag]
            rows += [dict(model=label(config), config=config, seed=sd, year=year, population=p, **r)
                     for p, r in views.items()]
        fp.atomic_json(folder / 'checkpoints.json', names)
        fp.atomic_json(folder / 'test.json', dict(rows=rows, joint_policy_rows=[], curves=curves_out,
                                                  partner_pool_coverage=coverages))
        log('test seed complete', seed)
    log('test complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', type=int, nargs='+', choices=YEARS, default=YEARS)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        data = gb.BoostData(apl.Data())
        for year in args.years:
            run_year(data, year)


if __name__ == '__main__':
    main()
