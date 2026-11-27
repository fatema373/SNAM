"""Aggregate rolling-origin trial results into tables, figures and a README."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import full_population as fp

OUT = fp.ROOT / 'results/analysis/rolling_origin'
VIEWS = ['combined', 'first_time', 'repeat']
ORDER = ['Memory baseline: ever linked', 'Memory baseline: linked within 3 years',
         'Memory baseline: recency of last link', 'Memory baseline: number of earlier joint cases',
         'Joint Logistic Regression', 'Joint Feature-only Neural Network',
         'Joint Temporal Graph Neural Network — one output', 'Shared Temporal Graph Neural Network — two outputs']
LOGISTIC, FEATURE = ORDER[4], ORDER[5]
HORIZON = dict(recency='next calendar year', base='next calendar year', weighted='next calendar year', sector='next calendar year',
               horizon3='any of the next three calendar years')
TITLE = dict(recency='Recency-aware pair features (-log gap since last joint case, age of link, decayed count)',
             base='Base rolling origins (history through the previous year; next-year label)',
             weighted='Case-size-weighted pair features (weight 1/(participants-1))',
             sector='Sector-overlap company attributes added to pair features',
             horizon3='Three-year horizon (embargoed training and validation labels)')


def load():
    rows, selections = [], []
    for path in sorted(OUT.glob('*/forecast_*/test_*.json')):
        if '.training' in path.name:
            continue
        trial = path.parts[-3]
        data = json.loads(path.read_text())
        for view, m in data['metrics'].items():
            rows.append(dict(trial=trial, **{k: m[k] for k in ['kind', 'model', 'seed', 'window', 'regularization', 'year',
                                                              'view', 'candidates', 'positives', 'average_precision',
                                                              'threshold', 'true_positive', 'false_positive',
                                                              'false_negative', 'predicted_positive', 'precision',
                                                              'recall', 'f1', 'repeat_offset', 'trained_through']}))
    for path in sorted(OUT.glob('*/forecast_*/selection_*.json')):
        d = json.loads(path.read_text())
        selections.append(dict(trial=path.parts[-3], origin=d['fold']['test_year'], kind=d['kind'],
                               window=d['choice']['window'], regularization=d['choice']['regularization'],
                               repeat_offset=d['choice']['repeat_offset'],
                               validation_ap=d['validation_combined_average_precision']))
    return pd.DataFrame(rows), pd.DataFrame(selections)


def pooled(group):
    tp, fp_, fn = group.true_positive.sum(), group.false_positive.sum(), group.false_negative.sum()
    precision = tp / (tp + fp_) if tp + fp_ else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    f1 = 2 * tp / (2 * tp + fp_ + fn) if 2 * tp + fp_ + fn else 0.
    return pd.Series(dict(precision=precision, recall=recall, f1=f1, tp=int(tp), fp=int(fp_), fn=int(fn)))


def summarize(frame):
    out = []
    for (trial, model, view), g in frame.groupby(['trial', 'model', 'view']):
        by_origin = g.groupby('year').agg(ap=('average_precision', 'mean'), f1=('f1', 'mean'), pos=('positives', 'first'),
                                          cand=('candidates', 'first'))
        seed_means = g.groupby('seed').average_precision.mean()
        # pooled counts: average across seeds within each origin, then sum across origins
        counts = g.groupby('year')[['true_positive', 'false_positive', 'false_negative']].mean().sum()
        tp, fp_, fn = counts.true_positive, counts.false_positive, counts.false_negative
        prevalence = by_origin.pos.sum() / by_origin.cand.sum()
        row = dict(trial=trial, model=model, view=view, origins=len(by_origin), seeds=g.seed.nunique(),
                   mean_average_precision=by_origin.ap.mean(), pooled_average_precision=np.average(by_origin.ap, weights=by_origin.pos),
                   lift_over_random=np.average(by_origin.ap, weights=by_origin.pos) / prevalence,
                   seed_min=seed_means.min(), seed_max=seed_means.max(),
                   pooled_precision=tp / (tp + fp_) if tp + fp_ else 0., pooled_recall=tp / (tp + fn) if tp + fn else 0.,
                   pooled_f1=2 * tp / (2 * tp + fp_ + fn) if 2 * tp + fp_ + fn else 0., mean_origin_f1=by_origin.f1.mean(),
                   true_positives=tp, false_positives=fp_, false_negatives=fn, positives=by_origin.pos.sum())
        out.append(row)
    return pd.DataFrame(out)


def paired(frame, trial, model, reference, view='combined', n_boot=4000, seed=0):
    a = frame[(frame.trial == trial) & (frame.model == model) & (frame.view == view)].groupby('year').average_precision.mean()
    b = frame[(frame.trial == trial) & (frame.model == reference) & (frame.view == view)].groupby('year').average_precision.mean()
    years = a.index.intersection(b.index)
    if not len(years):
        return None
    d = (a[years] - b[years]).values
    rng = np.random.default_rng(seed)
    boot = [rng.choice(d, len(d)).mean() for _ in range(n_boot)]
    return dict(trial=trial, model=model, reference=reference, view=view, origins=len(years), mean_difference=d.mean(),
                ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5), origins_won=int((d > 0).sum()),
                origins_tied=int((d == 0).sum()))


def md(frame, columns, formats):
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + '|'.join(['---'] + ['---:'] * (len(columns) - 1)) + '|']
    for _, r in frame.iterrows():
        cells = [str(r[columns[0]])]
        for c in columns[1:]:
            v = r[c]
            cells.append(formats.get(c, '{}').format(v) if not (isinstance(v, float) and np.isnan(v)) else '')
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def figures(frame, summary):
    for trial in frame.trial.unique():
        fig, ax = plt.subplots(figsize=(9, 4.8))
        sub = frame[(frame.trial == trial) & (frame.view == 'combined')]
        for model in [m for m in ORDER if m in set(sub.model)]:
            s = sub[sub.model == model].groupby('year').average_precision.mean()
            style = '--' if model.startswith('Memory') else '-'
            ax.plot(s.index, s.values, style, marker='o', ms=3, label=model, lw=1.4)
        ax.set_yscale('log')
        ax.set_xlabel('Forecast origin year')
        ax.set_ylabel('Combined full-population average precision (log scale)')
        ax.set_title(TITLE[trial], fontsize=10)
        ax.legend(fontsize=7, loc='lower left')
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(OUT / f'ap_by_origin_{trial}.png', dpi=150)
        plt.close(fig)
    sub = summary[summary.view == 'combined']
    fig, ax = plt.subplots(figsize=(10, 4.8))
    trials = list(sub.trial.unique())
    models = [m for m in ORDER if m in set(sub.model) and not m.startswith('Memory: ')]
    width = .8 / len(models)
    for i, model in enumerate(models):
        values = [sub[(sub.trial == t) & (sub.model == model)].pooled_average_precision.mean() for t in trials]
        ax.bar(np.arange(len(trials)) + i * width, values, width, label=model)
    ax.set_xticks(np.arange(len(trials)) + .4 - width / 2)
    ax.set_xticklabels([f'{t}\n({HORIZON[t]})' for t in trials], fontsize=8)
    ax.set_ylabel('Combined average precision (positives-weighted over origins)')
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / 'summary_by_trial.png', dpi=150)
    plt.close(fig)


def main():
    frame, selections = load()
    frame.to_csv(OUT / 'all_metrics.csv', index=False)
    selections.to_csv(OUT / 'selected_settings.csv', index=False)
    summary = summarize(frame)
    summary['order'] = summary.model.map({m: i for i, m in enumerate(ORDER)})
    summary = summary.sort_values(['trial', 'view', 'order']).drop(columns='order')
    summary.to_csv(OUT / 'summary.csv', index=False)
    comparisons = []
    for trial in frame.trial.unique():
        for model in [m for m in ORDER if m in set(frame[frame.trial == trial].model)]:
            for reference in [LOGISTIC, FEATURE]:
                for view in VIEWS:
                    if model != reference and reference in set(frame[frame.trial == trial].model):
                        c = paired(frame, trial, model, reference, view)
                        if c:
                            comparisons.append(c)
    pd.DataFrame(comparisons).to_csv(OUT / 'paired_differences.csv', index=False)
    figures(frame, summary)
    print(summary[summary.view == 'combined'][['trial', 'model', 'origins', 'pooled_average_precision', 'pooled_f1']].to_string())


if __name__ == '__main__':
    main()
