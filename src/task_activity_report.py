"""Verify task activity forecasts and write yearly and pooled metrics."""
import hashlib
import json

import numpy as np
import pandas as pd

from src import any_pair_loss_trial as apl, full_population as fp
from src.task_activity_trial import MODES, OUT, PUBLIC_DATES, TASKS
from src.recall_reference import select_threshold

COUNTS = ['true_positive', 'false_positive', 'false_negative', 'true_negative']


def report():
    cases_hash = hashlib.sha256(apl.SOURCE.read_bytes()).hexdigest()
    publication_hash = hashlib.sha256(PUBLIC_DATES.read_bytes()).hexdigest()
    archive = pd.read_csv(OUT.parent/'recall_research'/'reference_replay.csv')
    results = []
    for year in apl.YEARS:
        for task, (_, floor) in TASKS.items():
            folder = OUT/f'{year}_{task}'
            validation = json.loads((folder/'validation.json').read_text())
            assert validation['year'] == year-1 and validation['task'] == task
            assert validation['precision_floor'] == floor
            test = json.loads((folder/'test.json').read_text())
            assert test['case_sha256'] == cases_hash
            assert test['publication_sha256'] == publication_hash
            assert {(r['seed'],r['variant']) for r in test['rows']} == {
                (s,v) for s in apl.SEEDS for v in MODES}
            assert len(test['rows']) == len(apl.SEEDS)*len(MODES)
            for row in test['rows']:
                seed, variant = row['seed'], row['variant']
                assert row['task'] == task and row['year'] == year
                c = test['curves'][f'{seed}_{variant}']
                vc = validation['curves'][variant]
                val_recall, val_precision, threshold, _, _ = select_threshold(vc, floor)
                assert threshold == row['threshold'] == validation['thresholds'][variant]
                j = c['levels'].index(threshold)
                assert (c['total'], c['positives']) == (row['candidates'],row['positives'])
                for name, value in fp.confusion_metrics(
                        c['true_positive'][j], c['predicted_counts'][j], c['positives'], c['total']).items():
                    assert row[name] == value
                np.testing.assert_allclose(
                    row['average_precision'], np.diff([0.,*c['recall']]) @ c['precision'],
                    rtol=1e-12)
                earlier = archive[(archive.year == year) & (archive.task == task)
                                  & (archive.seed == seed) & (archive.model.str.startswith('Version'))].iloc[0]
                assert (row['candidates'], row['positives']) == (earlier.candidates, earlier.positives)
                if variant == 'reference':
                    np.testing.assert_allclose(row['average_precision'], earlier.average_precision, rtol=1e-12)
                    np.testing.assert_allclose(row['threshold'], earlier.threshold, rtol=1e-12)
                    assert all(row[k] == earlier[k] for k in COUNTS)
                results.append({**row, 'validation_precision': val_precision,
                                'validation_recall': val_recall, 'precision_floor': floor})
        head_files = list((OUT/str(year)).glob('activity_*.txt'))
        assert len(head_files) == 7*(len(apl.SEEDS)+1)
        assert all(f.stat().st_size > 0 for f in head_files)
        for target, seeds in ((year-1,(42,)), (year,apl.SEEDS)):
            for seed in seeds:
                scores = np.load(OUT/str(year)/f'activity_{target}_{seed}.npy', allow_pickle=False)
                assert scores.shape[0] == 7 and np.isfinite(scores).all()
    metrics = pd.DataFrame(results)
    metrics.to_csv(OUT/'metrics_by_year_and_seed.csv', index=False)
    groups = ['task','variant','model']
    metrics.groupby(groups+['year'])[
        ['average_precision','precision','recall','f1',*COUNTS]].mean().reset_index().to_csv(
            OUT/'yearly.csv', index=False)

    per_seed = metrics.groupby(groups+['seed'])[
        ['candidates','positives','average_precision',*COUNTS]].agg(
            {**dict.fromkeys(['candidates','positives',*COUNTS],'sum'), 'average_precision':'mean'}).reset_index()
    correct, false = per_seed.true_positive, per_seed.false_positive
    per_seed['precision'] = correct/(correct+false).clip(lower=1)
    per_seed['recall'] = correct/per_seed.positives
    per_seed['f1'] = 2*correct/(correct+false+per_seed.positives)
    per_seed.to_csv(OUT/'per_seed.csv', index=False)
    scalar = ['average_precision','precision','recall','f1',*COUNTS]
    per_seed.groupby(groups)[scalar].agg(['mean','min','max']).to_csv(OUT/'summary.csv')
    fp.atomic_json(OUT/'verification.json', dict(
        test_rows=len(metrics), reference_rows=int((metrics.variant=='reference').sum()),
        forecast_years=list(apl.YEARS), seeds=list(apl.SEEDS), activity_checkpoints=84,
        case_sha256=cases_hash, publication_sha256=publication_hash))
    print(per_seed.groupby(groups)[scalar[:5]].mean().to_string())


if __name__ == '__main__':
    report()
