"""Evaluate one any-connection score using the archived joint pairing model."""
import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from src import any_pair_loss_trial as apl, full_population as fp
from src.any_pair_loss_metrics import evaluate_scores
from src.recall_reference import select_threshold
from src.task_activity_trial import OUT as ACTIVITY, fit_archived_tree

OUT = fp.ROOT / 'results/analysis/joint_activity'
FLOOR = .0541
VARIANTS = ('reference', 'publication_activity')


def combined_scorer(data, year, fold, seeds, validation=False):
    trees = [
        (seed, fit_archived_tree(data, fold, seed, apl.V6, validation=validation))
        for seed in seeds
    ]
    original = apl.scorer(data, year, {}, trees)
    n = data.examples[year]['n']
    archived = -np.logaddexp(0., -data.logits[year])
    adjustment = {}
    for seed in seeds:
        saved = np.load(ACTIVITY/str(fold)/f'activity_{year}_{seed}.npy', allow_pickle=False)
        if saved.shape != (7, n) or not np.isfinite(saved[0]).all():
            raise ValueError('General activity scores do not match the forecast companies')
        adjustment[seed] = .5*(saved[0]-archived)

    def score(keys):
        result = {}
        a, b = keys//n, keys%n
        for seed, scores in original(keys).items():
            result[f'{seed}_reference'] = scores
            result[f'{seed}_publication_activity'] = scores+adjustment[seed][a]+adjustment[seed][b]
        return result

    return score


def run(year):
    data = apl.Data()
    target = OUT/str(year)
    target.mkdir(parents=True, exist_ok=True)
    validation = year-1
    curves, _ = evaluate_scores(data.examples[validation],
        combined_scorer(data, validation, year, (42,), True),
        progress=lambda task,num: print(year, 'validation', task, num, flush=True))
    thresholds = {variant: select_threshold(curves[f'42_{variant}']['any'], FLOOR)[2]
                  for variant in VARIANTS}
    fp.atomic_json(target/'validation.json', dict(year=validation, precision_floor=FLOOR,
                                                  thresholds=thresholds, curves=curves))
    frozen = {f'{seed}_{variant}': dict.fromkeys(('any','first_time','repeat'), cutoff)
              for seed in apl.SEEDS for variant, cutoff in thresholds.items()}
    curves, metrics = evaluate_scores(data.examples[year],
        combined_scorer(data, year, year, apl.SEEDS), thresholds=frozen,
        progress=lambda task,num: print(year, 'test', task, num, flush=True))
    archive = json.loads((apl.OUT/str(year)/'test.json').read_text())
    rows = []
    for tag, records in metrics.items():
        seed, variant = tag.split('_',1)
        for task, row in records.items():
            if variant == 'reference':
                expected = next(r for r in archive['rows'] if r['model'] == apl.V6
                                and r['seed'] == int(seed) and r['population'] == task)
                np.testing.assert_allclose(row['average_precision'], expected['average_precision'], rtol=1e-12)
            rows.append(dict(year=year, seed=int(seed), model=variant, population=task, **row))
        for field in ('candidates','positives','true_positive','false_positive','false_negative','true_negative'):
            assert records['any'][field] == records['first_time'][field]+records['repeat'][field]
    fp.atomic_json(target/'test.json', dict(rows=rows, curves=curves, source_sha256=data.source_sha256))
    print(year, 'full-population joint replay complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('year', choices=apl.YEARS, type=int)
    with threadpool_limits(limits=1):
        run(parser.parse_args().year)
