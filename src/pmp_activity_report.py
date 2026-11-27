"""Verify and summarise the PMP stage-1 trial."""
import json

import numpy as np
import pandas as pd

from src import full_population as fp
from src.pmp_activity_trial import OUT, SEEDS, STAGE1, YEARS

ARCHIVE = fp.ROOT / 'results/analysis/any_pair_losses'


def load():
    tests, vals, stage1, selected = [], [], [], {}
    for year in YEARS:
        spec = json.loads((OUT / str(year) / 'validation.json').read_text())
        raw = json.loads((OUT / str(year) / 'test.json').read_text())
        names = json.loads((OUT / str(year) / 'checkpoints.json').read_text())
        for tag, views in raw['curves'].items():
            variant, pairing, seed = names[tag]
            for pop, curve in views.items():
                row = next(r for r in raw['rows'] if (r['stage1'], r['pairing'], r['seed'], r['population'])
                           == (STAGE1[variant], pairing, seed, pop))
                expected = spec['thresholds'][f'{variant}|{pairing}'][pop]
                if row['threshold'] != expected:
                    raise ValueError(f'Unfrozen threshold {year} {tag} {pop}')
                i = curve['levels'].index(expected)
                confusion = fp.confusion_metrics(curve['true_positive'][i], curve['predicted_counts'][i],
                                                 curve['positives'], curve['total'])
                if any(row[k] != v for k, v in confusion.items()):
                    raise ValueError(f'Confusion mismatch {year} {tag} {pop}')
                ap = np.dot(np.diff(np.r_[0., curve['recall']]), curve['precision'])
                if not np.isclose(row['average_precision'], ap, rtol=1e-12, atol=1e-15):
                    raise ValueError(f'AP mismatch {year} {tag} {pop}')
            if 'any' in views and views['any']['total'] != views['first_time']['total'] + views['repeat']['total']:
                raise ValueError(f'Population partition mismatch {year} {tag}')
        tests += raw['rows']
        vals += spec['rows']
        stage1 += raw['stage1']
        selected[year] = spec['selected_stage1']
    return pd.DataFrame(tests), pd.DataFrame(vals), pd.DataFrame(stage1), selected


def pooled(frame):
    """AP averaged over years and seeds; decision metrics pooled over years within seed, then averaged."""
    out = []
    for (stage1, pairing, pop), g in frame.groupby(['stage1', 'pairing', 'population'], sort=False):
        per_seed = []
        for seed, h in g.groupby('seed'):
            tp, pred, pos = h.true_positive.sum(), h.predicted_positive.sum(), h.positives.sum()
            precision = tp / pred if pred else 0.
            recall = tp / pos
            f1 = 2 * precision * recall / (precision + recall) if tp else 0.
            per_seed.append(dict(ap=h.average_precision.mean(), precision=precision, recall=recall, f1=f1,
                                 tp=tp, fp=pred - tp))
        s = pd.DataFrame(per_seed)
        out.append(dict(stage1=stage1, pairing=pairing, population=pop,
                        average_precision=g.average_precision.mean(),
                        ap_seed_min=s.ap.min(), ap_seed_max=s.ap.max(),
                        precision=s.precision.mean(), recall=s.recall.mean(), f1=s.f1.mean(),
                        correct_alerts=s.tp.mean(), false_alerts=s.fp.mean()))
    return pd.DataFrame(out)


def paired_differences(frame, reference='lightgbm'):
    rows = []
    key = ['pairing', 'population', 'year', 'seed']
    ref = frame[frame.stage1 == STAGE1[reference]].set_index(key).average_precision
    for variant, label in STAGE1.items():
        if variant == reference:
            continue
        d = frame[frame.stage1 == label].set_index(key).average_precision - ref
        for (pairing, pop), g in d.groupby(level=['pairing', 'population']):
            rows.append(dict(stage1=label, pairing=pairing, population=pop, mean_difference=g.mean(),
                             min_difference=g.min(), max_difference=g.max(), wins=int((g > 0).sum()),
                             comparisons=len(g), relative=g.mean() / ref.loc[(pairing, pop)].mean()))
    return pd.DataFrame(rows)


def archive_check(frame):
    """The LightGBM reference must reproduce the archived November replay."""
    rows = []
    for year in YEARS:
        raw = json.loads((ARCHIVE / str(year) / 'test.json').read_text())
        for r in raw['rows']:
            if r['model'] not in ('Version 5 activity × pairing', 'Version 6 activity × pairing'):
                continue
            mine = frame[(frame.stage1 == STAGE1['lightgbm']) & (frame.pairing == r['model'])
                         & (frame.year == year) & (frame.seed == r['seed']) & (frame.population == r['population'])]
            rows.append(dict(year=year, seed=r['seed'], pairing=r['model'], population=r['population'],
                             archived=r['average_precision'], reproduced=float(mine.average_precision.iloc[0]),
                             same_threshold=bool(np.isclose(r['threshold'], mine.threshold.iloc[0]))))
    out = pd.DataFrame(rows)
    out['match'] = np.isclose(out.archived, out.reproduced, rtol=1e-9, atol=0)
    return out


def main():
    tests, vals, stage1, selected = load()
    summary = pooled(tests)
    sel = pd.concat([tests[(tests.year == y) & (tests.stage1 == STAGE1[v])] for y, v in selected.items()])
    sel = pooled(sel.assign(stage1='Validation-selected stage 1'))
    summary = pd.concat([summary, sel], ignore_index=True)
    yearly = tests.groupby(['stage1', 'pairing', 'population', 'year']).average_precision.agg(
        ['mean', 'min', 'max']).reset_index()
    diffs = paired_differences(tests)
    s1 = stage1.groupby(['stage1', 'year']).agg(auc=('auc', 'mean'), auc_min=('auc', 'min'), auc_max=('auc', 'max'),
                                                 average_precision=('average_precision', 'mean'),
                                                 active=('active', 'first'), companies=('companies', 'first')
                                                 ).reset_index()
    check = archive_check(tests)
    for name, frame in (('summary', summary), ('yearly', yearly), ('paired_differences', diffs),
                        ('stage1_company_metrics', s1), ('metrics_by_year_and_seed', tests),
                        ('validation_metrics', vals), ('archive_reproduction', check)):
        frame.to_csv(OUT / f'{name}.csv', index=False)
    fp.atomic_json(OUT / 'verification.json', dict(
        evaluated_rows=len(tests), seeds=sorted(tests.seed.unique().tolist()), selected_stage1=selected,
        archive_rows=len(check), archive_matches=int(check.match.sum()),
        archive_thresholds_match=int(check.same_threshold.sum()),
        candidates_per_seed_any=int(tests[(tests.population == 'any') & (tests.seed == SEEDS[0])
                                          & (tests.stage1 == STAGE1['lightgbm'])].candidates.sum())))
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(summary.round(6).to_string())
    print(diffs.round(6).to_string())
    print(s1.round(4).to_string())
    print('archive reproduction', int(check.match.sum()), '/', len(check), 'selected', selected)


if __name__ == '__main__':
    main()
