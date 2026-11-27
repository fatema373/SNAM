"""Verify the joint activity replay and pool its validation-frozen results."""
import hashlib
import json

import numpy as np
import pandas as pd

from src import any_pair_loss_trial as apl, full_population as fp
from src.joint_activity_replay import FLOOR, OUT, VARIANTS
from src.recall_reference import select_threshold

NAMES = {
    'reference': 'Version 6 Gradient-Boosted Trees',
    'publication_activity': 'Version 6 Gradient-Boosted Trees with Publication-Dated Activity',
}
POPULATIONS = ('any', 'first_time', 'repeat')
COUNTS = ['true_positive', 'false_positive', 'false_negative', 'true_negative']


def write_readme(summary):
    text = [
        '# Any-connection replay with publication-dated activity',
        '',
        'The positive label is any next-year joint EU merger case for a known-company pair. '
        'Both methods use the jointly trained Version 6 Gradient-Boosted Trees, with one score '
        'and one validation-selected cutoff for every pair in a forecast year.',
        '',
        'Each seed scores all 204,627,573 eligible pair-years, including 426 positives. '
        'Average precision is averaged across 2015, 2020 and 2025 and seeds 42–44. '
        'Operating-point rates pool the three years within each seed before averaging.',
        '',
        '| Joint model | Average precision | Correct | False alerts | Precision | Recall | F1 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name, row in summary.loc['any'].iterrows():
        text.append(
            f'| {name} | {row.average_precision:.6f} | {row.true_positive:.1f} | '
            f'{row.false_positive:.1f} | {row.precision:.2%} | {row.recall:.2%} | {row.f1:.4f} |'
        )
    text += [
        '',
        'The tenfold target uses 20.3% joint recall at 5.41% precision. The historical '
        'partner-choice Temporal Graph Neural Network with spectral features reached '
        '0.01017 average precision, 5.34% precision and 1.88% recall at its validation-F1 cutoff.',
        '',
        'The newer activity score uses dated registry publication proxies and retains the '
        'archived pairing stage and initiation-based labels. The forecast years are reused '
        'and the results are exploratory.',
        '',
        '[Protocol](PROTOCOL.md) · [Seed results](per_seed.csv) · [Yearly results](yearly.csv) · '
        '[Pair-type diagnostics at the joint cutoff](metrics.csv) · '
        '[Partner-choice comparison](../partner_plus/README.md) · [Verification](verification.json)',
        '',
        'Run from the repository with `.venv/bin/python -m src.joint_activity_replay YEAR` '
        'for each forecast year, followed by `.venv/bin/python -m src.joint_activity_report`. '
        'The replay uses the Version 6 pairing checkpoints and the saved general activity head. '
        'Each year directory holds the combined and diagnostic precision–recall curves.',
    ]
    (OUT/'README.md').write_text('\n'.join(text) + '\n')


def report():
    source_hash = hashlib.sha256(apl.SOURCE.read_bytes()).hexdigest()
    scored = []
    for year in apl.YEARS:
        directory = OUT/str(year)
        validation = json.loads((directory/'validation.json').read_text())
        test = json.loads((directory/'test.json').read_text())
        assert validation['year'] == year-1 and validation['precision_floor'] == FLOOR
        assert test['source_sha256'] == source_hash
        assert len(test['rows']) == len(apl.SEEDS)*len(VARIANTS)*len(POPULATIONS)
        fold = pd.DataFrame(test['rows'])
        assert set(fold.year) == {year}
        assert set(fold.seed) == set(apl.SEEDS)
        assert set(fold.model) == set(VARIANTS)
        assert set(fold.population) == set(POPULATIONS)
        assert not fold[['model','seed','population']].duplicated().any()
        for row in test['rows']:
            seed, variant, pop = row['seed'], row['model'], row['population']
            val = validation['curves'][f'42_{variant}']['any']
            expected = select_threshold(val, FLOOR)
            assert row['threshold'] == validation['thresholds'][variant] == expected[2]
            curve = test['curves'][f'{seed}_{variant}'][pop]
            i = curve['levels'].index(row['threshold'])
            assert (row['candidates'], row['positives']) == (curve['total'], curve['positives'])
            np.testing.assert_allclose(row['average_precision'],
                                       np.diff([0.,*curve['recall']])@curve['precision'], rtol=1e-12)
            actual = fp.confusion_metrics(curve['true_positive'][i], curve['predicted_counts'][i],
                                          curve['positives'], curve['total'])
            assert all(row[k] == v for k,v in actual.items())
            scored.append({**row, 'model':NAMES[variant], 'variant':variant,
                           'validation_recall':expected[0], 'validation_precision':expected[1]})
        fields = ['candidates','positives',*COUNTS]
        totals = fold[fold.population == 'any'].set_index(['seed','model'])[fields]
        slices = fold[fold.population != 'any'].groupby(['seed','model'])[fields].sum()
        pd.testing.assert_frame_equal(totals.sort_index(), slices.sort_index())
    rows = pd.DataFrame(scored)
    rows.to_csv(OUT/'metrics.csv', index=False)
    columns = ['average_precision','precision','recall','f1',*COUNTS]
    rows.groupby(['population','model','year'])[columns].mean().to_csv(OUT/'yearly.csv')
    totals = rows.groupby(['population','model','seed']).agg(
        {**dict.fromkeys(['candidates','positives',*COUNTS],'sum'), 'average_precision':'mean'})
    tp, fp_ = totals.true_positive, totals.false_positive
    totals['precision'] = tp/(tp+fp_).clip(lower=1)
    totals['recall'] = tp/totals.positives
    totals['f1'] = 2*tp/(tp+fp_+totals.positives)
    for pop, (candidates, positives) in {
            'any':(204627573,426), 'first_time':(204576459,345), 'repeat':(51114,81)}.items():
        assert (totals.loc[pop].candidates == candidates).all()
        assert (totals.loc[pop].positives == positives).all()
    totals.to_csv(OUT/'per_seed.csv')
    summary = totals.groupby(['population','model'])[columns].mean()
    summary.to_csv(OUT/'summary.csv')
    fp.atomic_json(OUT/'verification.json', dict(rows=len(rows), source_sha256=source_hash,
                   validation_policy='maximize combined recall at precision ≥ 5.41%'))
    write_readme(summary)
    print(summary.round(6).to_string())


if __name__ == '__main__':
    report()
