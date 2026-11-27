"""Verify and summarise the all-graph temporal any-pair trial."""
import json

import numpy as np
import pandas as pd

from src import full_population as fp
from src.temporal_graph_anypair import OUT, SEEDS, YEARS

REFERENCE = dict(model='November Temporal Graph Neural Network (reference)', average_precision=0.004635948806581595,
                 precision=0.05408935719374392, recall=0.02034428794992175, f1=0.029544745528329256)
TARGET_MULTIPLE = 3


def verify(year, raw, spec, names):
    for tag, views in raw['curves'].items():
        name, seed = names[tag]
        for pop, curve in views.items():
            row = next(r for r in raw['rows'] if (r['config'], r['seed'], r['population']) == (name, seed, pop))
            if row['threshold'] != spec['thresholds'][name][pop]:
                raise ValueError(f'Unfrozen threshold {year} {tag} {pop}')
            i = curve['levels'].index(row['threshold'])
            confusion = fp.confusion_metrics(curve['true_positive'][i], curve['predicted_counts'][i],
                                             curve['positives'], curve['total'])
            if any(row[k] != v for k, v in confusion.items()):
                raise ValueError(f'Confusion mismatch {year} {tag} {pop}')
            ap = np.dot(np.diff(np.r_[0., curve['recall']]), curve['precision'])
            if not np.isclose(row['average_precision'], ap, rtol=1e-12, atol=1e-15):
                raise ValueError(f'AP mismatch {year} {tag} {pop}')
        if views['any']['total'] != views['first_time']['total'] + views['repeat']['total']:
            raise ValueError(f'Population partition mismatch {year} {tag}')


def load():
    tests, policies, picks = [], [], {}
    for year in YEARS:
        folder = OUT / str(year)
        spec = json.loads((folder / 'validation.json').read_text())
        raw = json.loads((folder / 'test.json').read_text())
        names = {k: tuple(v) for k, v in json.loads((folder / 'checkpoints.json').read_text()).items()}
        verify(year, raw, spec, names)
        tests += raw['rows']
        policies += raw['joint_policy_rows']
        picks[year] = dict(f1=spec['selected_by_f1'], ap=spec['selected_by_average_precision'],
                           activity=spec['activity_source'])
    return pd.DataFrame(tests), pd.DataFrame(policies), picks


def pooled(frame, rule):
    out = []
    for (model, pop), g in frame.groupby(['model', 'population'], sort=False):
        seeds = []
        for _, h in g.groupby('seed'):
            tp, pred, pos = h.true_positive.sum(), h.predicted_positive.sum(), h.positives.sum()
            p = tp / pred if pred else 0.
            r = tp / pos
            seeds.append(dict(ap=h.average_precision.mean() if 'average_precision' in h else np.nan,
                              p=p, r=r, f1=2 * p * r / (p + r) if tp else 0., tp=tp, fp=pred - tp))
        s = pd.DataFrame(seeds)
        out.append(dict(model=model, population=pop, decision_rule=rule, average_precision=s.ap.mean(),
                        ap_min=s.ap.min(), ap_max=s.ap.max(), precision=s.p.mean(), recall=s.r.mean(),
                        f1=s.f1.mean(), f1_min=s.f1.min(), f1_max=s.f1.max(),
                        correct_alerts=s.tp.mean(), false_alerts=s.fp.mean()))
    return pd.DataFrame(out)


def selected(frame, picks, key, label):
    parts = [frame[(frame.year == y) & (frame.config == p[key])] for y, p in picks.items()]
    return pd.concat(parts).assign(model=label)


def main():
    tests, policies, picks = load()
    ap_lookup = tests.set_index(['config', 'seed', 'year', 'population']).average_precision
    policies['average_precision'] = [ap_lookup.get((c, s, y, p), np.nan) for c, s, y, p in
                                     zip(policies.config, policies.seed, policies.year, policies.population)]
    rows = [pooled(tests, 'single F1 threshold'), pooled(policies, 'separate first-time/repeat thresholds')]
    for key, label in (('f1', 'Validation-selected by F1'), ('ap', 'Validation-selected by average precision')):
        rows.append(pooled(selected(tests, picks, key, label), 'single F1 threshold'))
        rows.append(pooled(selected(policies, picks, key, label), 'separate first-time/repeat thresholds'))
    summary = pd.concat(rows, ignore_index=True)
    combined = summary[summary.population == 'any'].copy()
    for metric in ('average_precision', 'precision', 'recall', 'f1'):
        combined[f'{metric}_vs_reference'] = combined[metric] / REFERENCE[metric]
    combined['meets_3x_f1_with_higher_p_and_r'] = ((combined.f1 >= TARGET_MULTIPLE * REFERENCE['f1'])
                                                   & (combined.precision > REFERENCE['precision'])
                                                   & (combined.recall > REFERENCE['recall']))
    yearly = tests.groupby(['model', 'population', 'year']).agg(
        average_precision=('average_precision', 'mean'), f1=('f1', 'mean'), precision=('precision', 'mean'),
        recall=('recall', 'mean'), correct=('true_positive', 'mean'), alerts=('predicted_positive', 'mean')
    ).reset_index()
    for name, frame in (('summary', summary), ('combined_vs_target', combined), ('yearly', yearly),
                        ('metrics_by_year_and_seed', tests), ('policy_by_year_and_seed', policies)):
        frame.to_csv(OUT / f'{name}.csv', index=False)
    fp.atomic_json(OUT / 'verification.json', dict(
        evaluated_rows=len(tests), policy_rows=len(policies), selections=picks, seeds=list(SEEDS),
        reference=REFERENCE, candidates_per_seed=int(tests[(tests.population == 'any') & (tests.seed == 42)
                                                           ].groupby('config').candidates.sum().iloc[0])))
    pd.set_option('display.width', 260, 'display.max_columns', 30, 'display.max_colwidth', 70)
    cols = ['model', 'decision_rule', 'average_precision', 'precision', 'recall', 'f1', 'f1_min', 'f1_max',
            'correct_alerts', 'false_alerts', 'f1_vs_reference', 'meets_3x_f1_with_higher_p_and_r']
    print(combined[cols].round(5).to_string())
    print(picks)


if __name__ == '__main__':
    main()
