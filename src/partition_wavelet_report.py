"""Replay saved graph checkpoints and compare against the existing forecasting trials."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from src import partition_wavelet as trial
from src import full_population as fp
from src.any_pair_loss_metrics import counts_at_levels

BASE = trial.OUT.parent
YEARS = (2015, 2020, 2025)
COUNTS = ['true_positive', 'false_positive', 'false_negative', 'true_negative']


def replay():
    with (trial.CACHE / 'prepared.pkl').open('rb') as f:
        examples, extra, store, activity = pickle.load(f)
    del extra, store
    rows = []
    for year in YEARS:
        folder = trial.OUT / str(year)
        metrics = pd.read_csv(folder / 'metrics.csv', float_precision='round_trip')
        assert len(metrics) == 32
        thresholds = {}
        for (phase, target, seed), group in metrics.groupby(['phase', 'year', 'seed'], sort=False):
            snapshot = trial.Snapshot(examples[target], activity[target])
            e = snapshot.e
            positive = np.array(sorted(e['positive_all']))
            for name, by_task in group.groupby('model'):
                model = trial.PairModel(name, snapshot.x.shape[1])
                model.load_state_dict(torch.load(folder / f'{phase}_{seed}_{name}.pt', weights_only=True))
                scores = trial.score(model.eval(), snapshot)
                pscore = scores[trial.ordinal(positive, e['n'])]
                levels = fp.score_levels(pscore, thresholds.get(name) if phase == 'test' else None)
                counts = sum((counts_at_levels(scores[i:i+262144], levels)
                              for i in range(0, len(scores), 262144)), np.zeros(len(levels), dtype=np.int64))
                curve = fp.ranking_curve(pscore, levels, counts, len(scores))
                if phase == 'validation':
                    thresholds[name] = fp.best_threshold(curve)['threshold']
                threshold = thresholds[name]
                i = curve['levels'].index(threshold)
                rows.append(dict(year=target, model=name, seed=seed, phase=phase, task='combined',
                                 threshold=threshold, candidates=len(scores), positives=len(positive),
                                 average_precision=curve['average_precision'],
                                 **fp.confusion_metrics(curve['true_positive'][i], counts[i],
                                                        len(positive), len(scores))))
                fp.atomic_json(folder / f'{phase}_{seed}_{name}_combined_curve.json', curve)
                repeat_scores = scores[trial.ordinal(e['linked'], e['n'])]
                for row in by_task.itertuples():
                    path = folder / f'{phase}_{seed}_{name}_{row.task}_curve.json'
                    c = json.loads(path.read_text())
                    expected = sum(np.diff(np.r_[0., c['recall']]) * np.asarray(c['precision']))
                    np.testing.assert_allclose(expected, row.average_precision)
                    rp = int((repeat_scores >= row.threshold).sum())
                    pred = rp if row.task == 'repeat' else int((scores >= row.threshold).sum()) - rp
                    pos_keys = fp.positives(e, row.task)
                    tp = int((scores[trial.ordinal(pos_keys, e['n'])] >= row.threshold).sum())
                    assert pred == row.predicted_positive and tp == row.true_positive
                    if row.phase == 'test':
                        assert row.threshold == json.loads((folder / 'thresholds.json').read_text())[name][row.task]
                if phase == 'test' and seed == 42 and year == 2015:
                    # Independent rank computation for this complete first-time population.
                    positive_values = scores[trial.ordinal(fp.positives(e, 'first_time'), e['n'])]
                    scores[trial.ordinal(e['linked'], e['n'])] = -np.inf
                    scores.sort()
                    ranks = len(scores) - np.searchsorted(scores, positive_values, side='left')
                    pos_ranks = len(positive_values) - np.searchsorted(np.sort(positive_values),
                                                                       positive_values, side='left')
                    np.testing.assert_allclose(np.mean(pos_ranks / ranks),
                                               by_task.query("task == 'first_time'").average_precision.iloc[0])
        print('Replayed', year, flush=True)
    frames = [pd.read_csv(trial.OUT / str(y) / 'metrics.csv', float_precision='round_trip') for y in YEARS]
    metrics = pd.concat([*frames, pd.DataFrame(rows)], ignore_index=True)
    metrics.to_csv(trial.OUT / 'metrics.csv', index=False)
    return metrics


def summarize(metrics):
    test = metrics.query("phase == 'test'")
    assert len(test) == 108 and not test.duplicated(['year', 'seed', 'task', 'model']).any()
    grouped = test.groupby(['model', 'task', 'seed'])
    per_seed = grouped[COUNTS + ['candidates', 'positives']].sum()
    per_seed['average_precision'] = grouped.average_precision.mean()
    for rec in per_seed.itertuples():
        assert sum(getattr(rec, k) for k in COUNTS) == rec.candidates
        assert rec.candidates == {'first_time':204576459, 'repeat':51114, 'combined':204627573}[rec.Index[1]]
    tp = per_seed.true_positive
    per_seed['precision'] = tp / (tp + per_seed.false_positive).clip(lower=1)
    per_seed['recall'] = tp / per_seed.positives
    per_seed['f1'] = 2*tp / (2*tp + per_seed.false_positive + per_seed.false_negative)
    per_seed.to_csv(trial.OUT / 'per_seed.csv')
    summary = per_seed.groupby(['model','task']).mean()
    summary['seed_min'] = per_seed.groupby(['model','task']).average_precision.min()
    summary['seed_max'] = per_seed.groupby(['model','task']).average_precision.max()
    summary.to_csv(trial.OUT / 'summary.csv')
    test.groupby(['model','task','year']).mean(numeric_only=True).drop(columns=['seed','threshold']).to_csv(trial.OUT / 'yearly.csv')
    print(summary[['average_precision','seed_min','seed_max','precision','recall','f1','true_positive']].to_string())


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for ax, (task, year) in zip(axes.flat, ((t,y) for t in ('first_time','repeat') for y in YEARS)):
        for name in trial.MODELS:
            c = json.loads((trial.OUT / str(year) / f'test_42_{name}_{task}_curve.json').read_text())
            ax.step(c['recall'], c['precision'], where='pre', label=name)
        ax.set(title=f'{"First-time" if task == "first_time" else "Repeated"} · {year}',
               yscale='log', xlabel='Recall', ylabel='Precision')
        ax.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2)
    fig.tight_layout(rect=[0,.09,1,1])
    fig.savefig(trial.OUT / 'precision_recall.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        summarize(replay())
        plot()
