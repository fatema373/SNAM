"""Replay frozen reference models at validation-selected precision floors."""
import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import full_population as fp
from src.any_pair_loss_metrics import evaluate_scores
from src.any_pair_loss_trial import Data, OUT as ARCHIVE, SEEDS, V5, V6, scorer

OUT = fp.ROOT / 'results/analysis/recall_research'
TASKS = {V5: ('first_time', .0086), V6: ('repeat', .05085)}


def select_threshold(curve, floor):
    eligible = [
        (recall, precision, threshold, tp, count)
        for recall, precision, threshold, tp, count in zip(
            curve['recall'], curve['precision'], curve['levels'],
            curve['true_positive'], curve['predicted_counts'])
        if precision >= floor
    ]
    return max(eligible, default=(0., 0., 1., 0, 0))


def replay_fold(year):
    import lightgbm as lgb

    data = Data()
    folder = ARCHIVE / str(year)
    validation = json.loads((folder / 'validation.json').read_text())
    test = json.loads((folder / 'test.json').read_text())
    names = json.loads((folder / 'checkpoints.json').read_text())
    assert validation['input_sha256'] == data.source_sha256
    matches = {tag: (model, seed) for tag, (model, seed) in names.items() if model in TASKS}
    validation_metrics, thresholds = {}, {}
    for model, (task, floor) in TASKS.items():
        curve = validation['curves'][model][task]
        recall, precision, threshold, hits, alerts = select_threshold(curve, floor)
        thresholds[model] = threshold
        validation_metrics[model] = dict(validation_recall=recall, validation_precision=precision,
                                         validation_cutoff=threshold, precision_floor=floor,
                                         validation_correct=hits, validation_alerts=alerts)
    fp.atomic_json(OUT / f'{year}_thresholds.json', validation_metrics)
    output = []
    for model, (task, floor) in TASKS.items():
        trees = [(tag, lgb.Booster(model_file=str(folder / f'{tag}.txt')))
                 for tag, (name, _) in matches.items() if name == model]
        assert {matches[tag][1] for tag, _ in trees} == set(SEEDS)
        score = scorer(data, year, {}, trees)
        e = data.examples[year]
        cut = thresholds[model]
        if task == 'first_time':
            _, metrics = evaluate_scores(
                e, score, {tag: {task: cut} for tag, _ in trees},
                first_only=[tag for tag, _ in trees],
                progress=lambda population, size: print(year, population, size, flush=True))
        else:
            keys = e['linked']
            positives = fp.positives(e, task)
            actual = np.isin(keys, positives)
            metrics = {}
            for tag, scores in score(keys).items():
                pred = scores >= cut
                levels = fp.score_levels(scores[actual], cut)
                counts = fp.count_at_levels(scores, levels)
                curve = fp.ranking_curve(scores[actual], levels, counts, len(keys))
                metrics[tag] = {task: dict(threshold=cut, average_precision=curve['average_precision'],
                                           candidates=len(keys), positives=len(positives),
                                           **fp.confusion_metrics((pred & actual).sum(), pred.sum(),
                                                                  len(positives), len(keys)))}
        for tag, views in metrics.items():
            got = views[task]
            _, seed = matches[tag]
            archived = next(r for r in test['rows'] if r['model'] == model and r['seed'] == seed
                            and r['population'] == task)
            np.testing.assert_allclose(got['average_precision'], archived['average_precision'], rtol=1e-9)
            output.append(dict(year=year, model=model, task=task, seed=seed,
                               **validation_metrics[model], **got,
                               archived_recall=archived['recall'], archived_precision=archived['precision'],
                               archived_correct=archived['true_positive']))
    pd.DataFrame(output).to_csv(OUT / f'{year}_reference_replay.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('year', type=int, choices=(2015, 2020, 2025))
    with threadpool_limits(limits=1):
        replay_fold(parser.parse_args().year)
