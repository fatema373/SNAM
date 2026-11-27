"""Verify and summarise the trials that use pooled three-year validation:
``graph_boost`` (spectral features, wide networks, ensembles) and ``partner_plus``.

Usage: python -m src.graph_boost_report [graph_boost|partner_plus]
"""
import json
import sys

import pandas as pd

from src import full_population as fp
from src.graph_boost_trial import SEEDS, YEARS
from src.temporal_graph_anypair_report import REFERENCE, TARGET_MULTIPLE, pooled, selected, verify


def load(OUT):
    tests, picks, ensembles = [], {}, {}
    for year in YEARS:
        folder = OUT / str(year)
        spec = json.loads((folder / 'validation.json').read_text())
        raw = json.loads((folder / 'test.json').read_text())
        names = {k: tuple(v) for k, v in json.loads((folder / 'checkpoints.json').read_text()).items()}
        verify(year, raw, spec, names)
        if {s for _, s in names.values()} != set(SEEDS):
            raise ValueError(f'Missing seeds for {year}')
        tests += raw['rows']
        picks[year] = dict(f1=spec['selected_by_f1'], ap=spec['selected_by_average_precision'],
                           activity=spec['activity_source'])
        ensembles[year] = spec.get('ensembles', {}).get('ensemble_top3')
    return pd.DataFrame(tests), picks, ensembles


def main(trial='graph_boost'):
    OUT = fp.ROOT / 'results/analysis' / trial
    tests, picks, ensembles = load(OUT)
    # Top-3 membership differs by year, so give the ensemble one stable display name.
    tests.loc[tests.config == 'ensemble_top3', 'model'] = 'Ensemble of the three best validation members'
    rule = 'single F1 threshold (pooled 3-year validation)'
    rows = [pooled(tests, rule)]
    for key, name in (('f1', 'Validation-selected by F1'), ('ap', 'Validation-selected by average precision')):
        rows.append(pooled(selected(tests, picks, key, name), rule))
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
                        ('metrics_by_year_and_seed', tests)):
        frame.to_csv(OUT / f'{name}.csv', index=False)
    fp.atomic_json(OUT / 'verification.json', dict(evaluated_rows=len(tests), selections=picks,
                                                   top3_members=ensembles, seeds=list(SEEDS),
                                                   reference=REFERENCE))
    pd.set_option('display.width', 280, 'display.max_columns', 30, 'display.max_colwidth', 110)
    cols = ['model', 'average_precision', 'precision', 'recall', 'f1', 'f1_min', 'f1_max',
            'correct_alerts', 'false_alerts', 'f1_vs_reference', 'meets_3x_f1_with_higher_p_and_r']
    print(combined[cols].round(5).to_string())
    print(summary[summary.population != 'any'][['model', 'population', 'average_precision', 'precision',
                                                 'recall', 'f1', 'correct_alerts', 'false_alerts']]
          .round(5).to_string())
    print(picks, ensembles)


if __name__ == '__main__':
    main(*sys.argv[1:])
