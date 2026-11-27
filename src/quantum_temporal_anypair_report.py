"""Verify and summarise the quantum temporal any-pair trial, with paired quantum-vs-classical differences."""
import pandas as pd

from src import quantum_temporal_anypair as qa, temporal_graph_anypair_report as base

PAIRS = [('quantum_7yr_ap', 'classical_7yr_ap'), ('quantum_3yr_ap', 'classical_3yr_ap'),
         ('quantum_7yr_ap', 'graph_7yr_ap'), ('quantum_7yr_ap', 'features_ap'),
         ('quantum_3yr_ap', 'features_ap')]
POPULATIONS = {'any': 'Combined (any pair)', 'first_time': 'First-time', 'repeat': 'Repeated'}


def paired(tests):
    """Per (year, seed) difference in average precision and F1 at the validation-frozen threshold."""
    key = ['year', 'seed', 'population']
    wide = tests.pivot_table(index=key, columns='config', values=['average_precision', 'f1'])
    rows = []
    for left, right in PAIRS:
        for population in POPULATIONS:
            part = wide.xs(population, level='population')
            for metric in ('average_precision', 'f1'):
                d = part[(metric, left)] - part[(metric, right)]
                rows.append(dict(model=qa.label(left), versus=qa.label(right), population=POPULATIONS[population],
                                 metric=metric, mean_difference=d.mean(), std_across_runs=d.std(),
                                 wins=int((d > 0).sum()), ties=int((d == 0).sum()), runs=len(d)))
    return pd.DataFrame(rows)


def main():
    qa.install()
    base.OUT = qa.OUT
    base.main()
    tests, _, _ = base.load()
    comparison = paired(tests)
    comparison.to_csv(qa.OUT / 'paired_differences.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_colwidth', 80)
    print(comparison.round(5).to_string())


if __name__ == '__main__':
    main()
