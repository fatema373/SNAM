"""Exact ranking and decision metrics over every eligible pair."""
import numpy as np

from src import full_population as fp

TASKS = ('first_time', 'repeat')


def counts_at_levels(scores, levels):
    """Count all scores at or above each descending threshold, including ties."""
    if not len(levels):
        return np.zeros(0, dtype=np.int64)
    relevant = scores[scores >= levels[-1]]
    rank = np.searchsorted(levels[::-1], relevant, side='right')
    bins = np.bincount(rank, minlength=len(levels) + 1)
    return np.cumsum(bins[:0:-1])


def evaluate_scores(e, score_batch, thresholds=None, batch_size=fp.BATCH_SIZE,
                    first_only=(), progress=None, additional_thresholds=None):
    """Score canonical batches once after a positive prepass in the same batches."""
    thresholds = thresholds or {}
    additional_thresholds = additional_thresholds or {}
    positive_keys = {t: fp.positives(e, t) for t in TASKS}
    positive_scores = {}
    contexts = {}
    for task, keys in positive_keys.items():
        ordinal = fp.candidate_ordinals(e, task, keys)
        by_batch = {}
        for index in np.unique(ordinal // batch_size):
            indices = np.flatnonzero(ordinal // batch_size == index)
            by_batch[index] = (indices, ordinal[indices] % batch_size)
        contexts[task] = by_batch
        for index, batch in enumerate(fp.candidate_batches(e, task, batch_size)):
            if not by_batch or index > max(by_batch):
                break
            if index not in by_batch:
                continue
            where, positions = by_batch[index]
            for name, scores in score_batch(batch).items():
                by_task = positive_scores.setdefault(name, {
                    t: np.empty(len(k)) for t, k in positive_keys.items()
                })
                by_task[task][where] = scores[positions]
    levels, counts = {}, {}
    if not positive_scores:
        raise ValueError('Expected at least one positive across the annual population')
    for name, views in positive_scores.items():
        if name in first_only:
            views.pop('repeat')
        else:
            views['any'] = np.r_[views['first_time'], views['repeat']]
        levels[name] = {t: fp.score_levels(s, thresholds.get(name, {}).get(t))
                        for t, s in views.items()}
        for task, value in additional_thresholds.get(name, {}).items():
            levels[name][task] = np.union1d(levels[name][task], value)[::-1].copy()
        counts[name] = {t: np.zeros(len(v), dtype=np.int64) for t, v in levels[name].items()}
    sizes = dict.fromkeys(TASKS, 0)
    for task in TASKS:
        for index, batch in enumerate(fp.candidate_batches(e, task, batch_size)):
            sizes[task] += len(batch)
            for name, scores in score_batch(batch).items():
                scores = np.asarray(scores, dtype=np.float64)
                if not np.isfinite(scores).all():
                    raise ValueError(f'Nonfinite scores from {name}')
                if task not in levels[name]:
                    continue
                if index in contexts[task]:
                    where, positions = contexts[task][index]
                    if not np.array_equal(scores[positions], positive_scores[name][task][where]):
                        raise ValueError(f'Positive scores changed between passes for {name}')
                counts[name][task] += counts_at_levels(scores, levels[name][task])
                if 'any' in levels[name]:
                    counts[name]['any'] += counts_at_levels(scores, levels[name]['any'])
            if progress and (index + 1) % 100 == 0:
                progress(task, sizes[task])
        if sizes[task] != fp.candidate_count(e, task):
            raise ValueError(f'Incomplete {task} population')
    sizes['any'] = sum(sizes.values())
    curves, metrics = {}, {}
    for name, views in positive_scores.items():
        curves[name], metrics[name] = {}, {}
        for task, positives in views.items():
            curve = fp.ranking_curve(positives, levels[name][task], counts[name][task], sizes[task])
            curves[name][task] = curve
            threshold = thresholds.get(name, {}).get(task)
            if threshold is None:
                threshold = fp.best_threshold(curve)['threshold']
            i = int(np.flatnonzero(levels[name][task] == threshold)[0])
            metrics[name][task] = dict(
                threshold=float(threshold), average_precision=curve['average_precision'],
                candidates=sizes[task], positives=len(positives),
                **fp.confusion_metrics(curve['true_positive'][i], curve['predicted_counts'][i],
                                       len(positives), sizes[task]),
            )
    return curves, metrics


def joint_f1_thresholds(curves):
    """Select a decision threshold for each relationship type to maximize joint F1.

    All experiment scores are log products and at most zero. A cutoff of 1
    explicitly permits abstaining on either population.
    """
    first, repeat = (curves[t] for t in TASKS)
    f_pred, r_pred = (np.r_[0, r['predicted_counts']] for r in (first, repeat))
    f_hit, r_hit = (np.r_[0, r['true_positive']] for r in (first, repeat))
    total_pos = first['positives'] + repeat['positives']
    f1 = 2 * (f_hit[:, None] + r_hit[None, :]) / (f_pred[:, None] + r_pred[None, :] + total_pos)
    i, j = np.unravel_index(np.argmax(f1), f1.shape)
    return {'first_time': float(np.r_[1., first['levels']][i]),
            'repeat': float(np.r_[1., repeat['levels']][j])}


def decision_policy(curves, thresholds):
    result = {}
    for task, threshold in thresholds.items():
        curve = curves[task]
        i = curve['levels'].index(threshold)
        result[task] = dict(
            threshold=threshold, candidates=curve['total'], positives=curve['positives'],
            **fp.confusion_metrics(curve['true_positive'][i], curve['predicted_counts'][i],
                                   curve['positives'], curve['total']),
        )
    keys = ('true_positive', 'predicted_positive', 'positives', 'candidates')
    tp, predicted, positive, candidates = (sum(row[k] for row in result.values()) for k in keys)
    result['any'] = dict(candidates=candidates, positives=positive,
                         **fp.confusion_metrics(tp, predicted, positive, candidates))
    return result
