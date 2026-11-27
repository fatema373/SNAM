"""Replay the separate repeated-pair Logistic Regression at its validation precision floor."""
import json
import pickle

import numpy as np
import pandas as pd

from src import full_population as fp
from src.any_pair_loss_trial import SOURCE, SEEDS
from src.full_population_experiment import score_batch
from src.literature_winners import make_example
from src.recall_reference import OUT, select_threshold


def run():
    cases = pd.read_parquet(SOURCE)
    rows = []
    for year in (2015, 2020, 2025):
        folder = fp.OUT / f'repeat_{year}'
        selection = json.loads((folder / 'selection_frozen.json').read_text())['selections']['logistic']
        regularization = selection['regularization']
        validation = json.loads((folder / f'validation_logistic_w0_c{regularization}.json').read_text())
        recall, precision, cutoff, _, _ = select_threshold(validation['curve'], .05085)
        example = make_example(cases, year)
        keys = example['linked']
        actual = np.isin(keys, fp.positives(example, 'repeat'))
        for seed in SEEDS:
            prefix = folder / f'test_logistic_seed{seed}'
            with prefix.with_suffix('.pkl').open('rb') as stream:
                baseline = pickle.load(stream)
            scores = score_batch(dict(kind='logistic', baseline=baseline), example, keys, None)
            archived = json.loads(prefix.with_suffix('.json').read_text())['metrics']
            levels = fp.score_levels(scores[actual], cutoff)
            curve = fp.ranking_curve(scores[actual], levels, fp.count_at_levels(scores, levels), len(keys))
            np.testing.assert_allclose(curve['average_precision'], archived['average_precision'], rtol=1e-9)
            predicted = scores >= cutoff
            rows.append(dict(year=year, seed=seed, model='Logistic Regression', task='repeat',
                             precision_floor=.05085, validation_recall=recall, validation_precision=precision,
                             validation_cutoff=cutoff, average_precision=curve['average_precision'],
                             candidates=len(keys), positives=int(actual.sum()),
                             **fp.confusion_metrics((predicted & actual).sum(), predicted.sum(),
                                                    actual.sum(), len(keys))))
    pd.DataFrame(rows).to_csv(OUT / 'repeat_logistic_replay.csv', index=False)
    print(pd.DataFrame(rows).groupby('year')[['validation_recall','precision','recall']].mean())


if __name__ == '__main__':
    run()
