"""Verify and summarise the case-level partner-choice trial."""
import json

import pandas as pd

from src import full_population as fp
from src.case_partner_graph import OUT, SEEDS, YEARS
from src.temporal_graph_anypair_report import REFERENCE, TARGET_MULTIPLE, pooled, selected, verify

PREVIOUS = fp.ROOT / 'results/analysis/temporal_graph_anypair/combined_vs_target.csv'


def load():
    tests, policies, picks, coverage = [], [], {}, {}
    for year in YEARS:
        folder = OUT / str(year)
        spec = json.loads((folder / 'validation.json').read_text())
        raw = json.loads((folder / 'test.json').read_text())
        names = {k: tuple(v) for k, v in json.loads((folder / 'checkpoints.json').read_text()).items()}
        verify(year, raw, spec, names)
        if {s for _, s in names.values()} != set(SEEDS):
            raise ValueError(f'Missing seeds for {year}')
        tests += raw['rows']
        policies += raw['joint_policy_rows']
        picks[year] = dict(f1=spec['selected_by_f1'], ap=spec['selected_by_average_precision'],
                           activity=spec['activity_source'])
        coverage[year] = dict(validation=spec['partner_pool_coverage'], test=raw['partner_pool_coverage'])
    return pd.DataFrame(tests), pd.DataFrame(policies), picks, coverage


def main():
    tests, policies, picks, coverage = load()
    ap = tests.set_index(['config', 'seed', 'year', 'population']).average_precision
    policies['average_precision'] = [ap.get(k, float('nan')) for k in
                                     zip(policies.config, policies.seed, policies.year, policies.population)]
    rows = [pooled(tests, 'single F1 threshold'), pooled(policies, 'separate first-time/repeat thresholds')]
    for key, name in (('f1', 'Validation-selected by F1'), ('ap', 'Validation-selected by average precision')):
        rows.append(pooled(selected(tests, picks, key, name), 'single F1 threshold'))
        rows.append(pooled(selected(policies, picks, key, name), 'separate first-time/repeat thresholds'))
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
    fp.atomic_json(OUT / 'verification.json', dict(evaluated_rows=len(tests), policy_rows=len(policies),
                                                   selections=picks, partner_pool_coverage=coverage,
                                                   reference=REFERENCE))
    pd.set_option('display.width', 260, 'display.max_columns', 30, 'display.max_colwidth', 90)
    cols = ['model', 'decision_rule', 'average_precision', 'precision', 'recall', 'f1', 'f1_min', 'f1_max',
            'correct_alerts', 'false_alerts', 'f1_vs_reference', 'meets_3x_f1_with_higher_p_and_r']
    print(combined[cols].round(5).to_string())
    previous = pd.read_csv(PREVIOUS)
    print(previous[previous.decision_rule == 'single F1 threshold'][cols[:6]].round(5).to_string())
    print(picks, coverage)


if __name__ == '__main__':
    main()
