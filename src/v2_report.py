"""Aggregate version-2 results into tables (markdown + csv). Reads only saved result files."""
import json
import numpy as np
import pandas as pd
from src import full_population as fp
from src.v2_experiment import OUT

BASELINE = {'first_time': 0.000116, 'repeat': 0.034735}  # reported in results/analysis/full_population/README.md


def load(task):
    path = OUT / f'{task}_test_results.csv'
    return pd.read_csv(path) if path.exists() else None


def summarize(task):
    d = load(task)
    if d is None:
        return None
    d = d.copy()
    d['lift'] = d.average_precision / d.prevalence
    by_seed = d.groupby(['model', 'seed']).agg(
        ap=('average_precision', 'mean'), lift=('lift', 'mean'),
        tp=('true_positive', 'sum'), fp_=('false_positive', 'sum'), fn=('false_negative', 'sum')).reset_index()
    by_seed['precision'] = by_seed.tp / (by_seed.tp + by_seed.fp_).clip(lower=1)
    by_seed['recall'] = by_seed.tp / (by_seed.tp + by_seed.fn).clip(lower=1)
    by_seed['f1'] = 2 * by_seed.tp / (2 * by_seed.tp + by_seed.fp_ + by_seed.fn).clip(lower=1)
    g = by_seed.groupby('model')
    out = pd.DataFrame({
        'average_precision': g.ap.mean(), 'ap_min': g.ap.min(), 'ap_max': g.ap.max(),
        'lift_over_chance': g.lift.mean(), 'precision': g.precision.mean(), 'recall': g.recall.mean(),
        'f1': g.f1.mean(), 'true_positives_per_seed': g.tp.mean()})
    yearly = d.groupby(['forecast_year', 'model']).agg(
        average_precision=('average_precision', 'mean'), ap_min=('average_precision', 'min'),
        ap_max=('average_precision', 'max'), lift=('lift', 'mean'), positives=('positives', 'first'),
        candidates=('candidates', 'first')).reset_index()
    return out, yearly


def md(df, fmt):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(['model'] + cols) + ' |', '|' + '---|' * (len(cols) + 1)]
    for name, row in df.iterrows():
        lines.append('| ' + ' | '.join([str(name)] + [fmt.get(c, '{:.4g}').format(row[c]) for c in cols]) + ' |')
    return '\n'.join(lines)


if __name__ == '__main__':
    for task in ('first_time', 'repeat'):
        s = summarize(task)
        if s is None:
            continue
        out, yearly = s
        out.to_csv(OUT / f'{task}_summary.csv'); yearly.to_csv(OUT / f'{task}_yearly.csv', index=False)
        print(task); print(md(out, {'average_precision': '{:.6f}', 'ap_min': '{:.6f}', 'ap_max': '{:.6f}',
                                    'lift_over_chance': '{:.1f}', 'precision': '{:.3%}', 'recall': '{:.2%}',
                                    'f1': '{:.5f}', 'true_positives_per_seed': '{:.1f}'}))
        print(yearly.round(6).to_string())
