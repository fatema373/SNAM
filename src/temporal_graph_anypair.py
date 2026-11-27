"""All-graph temporal model for any next-year company co-participation.

No tree or logistic models are used anywhere:

- Company activity comes from the graph activity networks in ``src.pmp_activity``
  (PMP-partitioned or shared-weight message passing, chosen per forecast by
  validation company-level average precision).
- Pairing is a temporal graph network: annual company-case-sector graphs over the
  last 3, 7 or 10 years, a GRU memory across years, and a pair decoder over the
  two company states plus 44 historical pair features.
- Score = log P(A active) + log P(B active) + log P(pair | both active), trained
  jointly on first-time and repeated pairs.

Feature-only neural controls use the same features without the graph encoder.
Selection, thresholds and the two-threshold policy are frozen on the year before
each forecast (seed 42). Final fits use seeds 42-44 and score every eligible pair.
"""
import argparse
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from src import any_pair_loss_trial as apl, full_population as fp, pmp_activity_trial as pt
from src.any_pair_loss_metrics import decision_policy, evaluate_scores, joint_f1_thresholds

OUT = fp.ROOT / 'results/analysis/temporal_graph_anypair'
YEARS, SEEDS = (2015, 2020, 2025), (42, 43, 44)
HIDDEN, EPOCHS = 32, 24
CONFIGS = {}
for window in (3, 7, 10):
    CONFIGS[f'graph_{window}yr_ap'] = (window, ('average_precision', 'activity', .5))
    CONFIGS[f'graph_{window}yr_pairwise'] = (window, ('pairwise', 'activity', 1.))
CONFIGS['features_ap'] = (None, ('average_precision', 'activity', .5))
CONFIGS['features_pairwise'] = (None, ('pairwise', 'activity', 1.))
ACTIVITY = ('pmp', 'gnn')


def label(name):
    window, (objective, _, _) = CONFIGS[name]
    loss = 'average-precision loss' if objective == 'average_precision' else 'pairwise ranking loss'
    if window is None:
        return f'Feature-only Neural Network, {loss}'
    return f'Temporal Graph Neural Network, {window}-year history, {loss}'


class GraphData:
    """Shared historical cache with graph activity logits and window-aware graph sequences."""

    def __init__(self, base):
        self.base = base
        self.examples, self.extras, self.store = base.examples, base.extras, base.store
        self.features, self.cases = base.features, base.cases
        self.logits, self.cache = None, {}

    def use_activity(self, variant, seed):
        self.logits = pt.load_logits(self.base, variant, seed)
        return self

    def year(self, year):
        return self.examples[year], self.extras[year], self.store[year], self.logits[year]

    def graphs(self, year, window):
        key = (year, window)
        if key not in self.cache:
            from src.temporal_residual import graph_sequence

            with torch.inference_mode(False):
                self.cache[key] = graph_sequence(self.cases, self.examples[year]['names'], year, window)
        return self.cache[key]


def fit(data, name, years, seed):
    window, spec = CONFIGS[name]
    rows = apl.make_rows(data, years, seed, spec[1])
    graphs = {t: data.graphs(t, window) for t in rows} if window else None
    return apl.fit_neural(rows, spec, seed, EPOCHS, graphs, hidden=HIDDEN), window


def scorer(data, year, entries):
    """entries: tag -> (fitted entry, window). One feature pass per batch."""
    e, v, store, logits = data.year(year)
    logp = -np.logaddexp(0., -logits)
    states = {}
    with torch.no_grad():
        for tag, (entry, window) in entries.items():
            if window:
                states[tag] = entry['model'].encoder(data.graphs(year, window))

    @torch.no_grad()
    def score(keys):
        a, b = keys // e['n'], keys % e['n']
        z = torch.from_numpy(data.features(e, v, store, logits, keys))
        ai, bi = torch.from_numpy(a), torch.from_numpy(b)
        activity = logp[a] + logp[b]
        out = {}
        for tag, (entry, _) in entries.items():
            raw = entry['model']((z - entry['mean']) / entry['scale'], ai, bi, states.get(tag))
            out[tag] = activity + F.logsigmoid(raw).numpy().astype(np.float64)
        return out

    return score


def choose_activity(data, validation):
    y = data.store[validation]['y']
    scores = {v: float(average_precision_score(y, pt.load_logits(data.base, v, 42)[validation])) for v in ACTIVITY}
    return max(scores, key=scores.get), scores


def run_year(data, year):
    folder = OUT / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log = lambda *a: print(year, *a, round(time.monotonic() - started), flush=True)
    validation = year - 1
    activity, activity_scores = choose_activity(data, validation)
    log('activity source', activity, activity_scores)
    data.use_activity(activity, 42)
    dev = range(1998, validation)
    entries = {}
    for name in CONFIGS:
        entries[name] = fit(data, name, dev, 42)
        log('validation fit', name)
    progress = lambda task, size: log('validation', task, size)
    vcurves, vmetrics = evaluate_scores(data.examples[validation], scorer(data, validation, entries),
                                        progress=progress)
    f1_pick = max(CONFIGS, key=lambda n: (vmetrics[n]['any']['f1'], vmetrics[n]['any']['average_precision']))
    ap_pick = max(CONFIGS, key=lambda n: vmetrics[n]['any']['average_precision'])
    thresholds = {n: {pop: row['threshold'] for pop, row in vmetrics[n].items()} for n in CONFIGS}
    policy = {n: joint_f1_thresholds(vcurves[n]) for n in CONFIGS}
    fp.atomic_json(folder / 'validation.json', dict(
        validation_year=validation, activity_source=activity, activity_validation_ap=activity_scores,
        selected_by_f1=f1_pick, selected_by_average_precision=ap_pick,
        rows=[dict(model=label(n), config=n, population=p, **r) for n, views in vmetrics.items()
              for p, r in views.items()],
        thresholds=thresholds, joint_f1_policy=policy, curves=vcurves,
        settings=dict(hidden=HIDDEN, epochs=EPOCHS, configs={n: [c[0], list(c[1])] for n, c in CONFIGS.items()}),
        input_sha256=data.base.source_sha256))
    log('validation complete; F1 pick', f1_pick, 'AP pick', ap_pick)
    del entries

    entries, names = {}, {}
    for seed in SEEDS:
        data.use_activity(activity, seed)
        fitted = {}
        for name in CONFIGS:
            entry, window = fit(data, name, range(1998, year), seed)
            tag = f'{name}_seed{seed}'
            apl.save_neural(entry, folder / f'{tag}.pt')
            fitted[tag] = (entry, window)
            names[tag] = (name, seed)
            log('test fit', tag)
        entries[seed] = fitted
    fp.atomic_json(folder / 'checkpoints.json', names)
    rows, policy_rows, curves = [], [], {}
    for seed, fitted in entries.items():
        # Activity logits are seed-specific, so each seed is scored in its own pass.
        data.use_activity(activity, seed)
        chosen = {t: thresholds[names[t][0]] for t in fitted}
        joint = {t: policy[names[t][0]] for t in fitted}
        progress = lambda task, size, seed=seed: log('test', seed, task, size)
        c, m = evaluate_scores(data.examples[year], scorer(data, year, fitted), chosen,
                               progress=progress, additional_thresholds=joint)
        curves.update(c)
        for tag, views in m.items():
            name, sd = names[tag]
            rows += [dict(model=label(name), config=name, seed=sd, year=year, population=p, **r)
                     for p, r in views.items()]
            policy_rows += [dict(model=label(name), config=name, seed=sd, year=year, population=p, **r)
                            for p, r in decision_policy(c[tag], joint[tag]).items()]
        fp.atomic_json(folder / 'test.json', dict(rows=rows, joint_policy_rows=policy_rows, curves=curves))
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
        data = GraphData(apl.Data())
        for year in args.years:
            run_year(data, year)


if __name__ == '__main__':
    main()
