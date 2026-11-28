"""Aggregate the quantum partner-choice runs: validation-only setting choice per forecast, combined-first tables.

Selection rule (identical to ``src.final_tuned_report``): per forecast and model family, average each setting's
validation AP, ROC-AUC and historical-negative ROC-AUC over seeds, rank them, keep the lowest mean rank (ties: higher
validation AP). Test rows are read only after the choice. Reference rows are the saved ``final_tuned`` results of the
settings that run chose (not retrained here).
"""
import json

import pandas as pd

from src import full_population as fp

OUT = fp.ROOT / 'results/analysis/quantum_partner_choice'
REF = fp.ROOT / 'results/analysis/final_tuned'
YEARS, SEEDS = (2015, 2020, 2025), (42, 43, 44)
SELECT = ['average_precision', 'roc_auc', 'hist_roc_auc']
NEW = ('qmerged', 'cmatch')
NAMES = {'qmerged': 'Quantum Full-History Partner-Choice Temporal Graph Network (6 qubits)',
         'cmatch': 'Classical-memory Full-History Partner-Choice Temporal Graph Network (matched control)',
         'merged': 'Full-History Partner-Choice Temporal Graph Network (merged, reference)',
         'control': 'Feature-only partner-choice network (reference control)',
         'earlier': 'Partner-Choice Temporal GNN, 10-year, spectral (reference)',
         'logistic': 'Joint Logistic Regression (reference)',
         'count': 'Number of earlier joint cases (reference)'}


def load(kind):
    rows = []
    for year in YEARS:
        for seed in SEEDS:
            rows += json.loads((OUT / str(year) / f'{kind}_seed{seed}.json').read_text())['rows']
    return pd.DataFrame(rows)


def choose(validation):
    keep, table = {}, []
    for (year, family), g in validation[validation.family.isin(NEW)].groupby(['year', 'family']):
        m = g.groupby('config')[SELECT].mean()
        for c in SELECT:
            m[f'rank_{c}'] = m[c].rank(ascending=False)
        m['mean_rank'] = m[[f'rank_{c}' for c in SELECT]].mean(axis=1)
        best = m.sort_values(['mean_rank', 'average_precision'], ascending=[True, False]).index[0]
        keep[(year, family)] = best
        table.append(m.assign(year=year, family=family, selected=m.index == best).reset_index())
    return keep, pd.concat(table)


def summarise(frame, label):
    """Per run -> average over the 9 forecast x seed runs; AP range over seeds (AP averaged over forecasts)."""
    mean = frame[['average_precision', 'precision', 'recall', 'f1', 'true_positive', 'false_positive',
                  'hist_roc_auc', 'roc_auc']].mean()
    per_seed = frame.groupby('seed').average_precision.mean()
    return dict(model=label, ap=mean.average_precision, ap_min=per_seed.min(), ap_max=per_seed.max(),
                precision=mean.precision, recall=mean.recall, f1=mean.f1, correct=mean.true_positive,
                false_alerts=mean.false_positive, roc_auc=mean.roc_auc, hist_roc_auc=mean.hist_roc_auc)


def main():
    validation, test = load('validation'), load('test')
    choice, selection = choose(validation)
    selection.to_csv(OUT / 'selection_validation_only.csv', index=False)
    ref = pd.read_csv(REF / 'metrics_by_year_and_seed_all_configs.csv')
    chosen_ref = pd.read_csv(REF / 'selected_by_year.csv')
    pieces = {}
    for family in NEW:
        pieces[family] = pd.concat([test[(test.year == y) & (test.config == choice[(y, family)])] for y in YEARS])
    for family in ('merged', 'control', 'earlier', 'logistic', 'count'):
        configs = chosen_ref[chosen_ref.family == family].set_index('year').config
        pieces[family] = pd.concat([ref[(ref.year == y) & (ref.config == configs[y])] for y in YEARS])
    combined = pd.DataFrame([summarise(p[p.population == 'any'], NAMES[f]) for f, p in pieces.items()])
    combined.to_csv(OUT / 'summary_any.csv', index=False)
    by_year = pd.concat([p[p.population == 'any'].assign(family=f, chosen=p.config) for f, p in pieces.items()])
    by_year.to_csv(OUT / 'metrics_by_year_and_seed_selected.csv', index=False)
    slices = pd.DataFrame([dict(model=NAMES[f], population=pop, ap=g.average_precision.mean(), precision=g.precision.mean(),
                                recall=g.recall.mean(), correct=g.true_positive.mean(), false_alerts=g.false_positive.mean())
                           for f, p in pieces.items() for pop, g in p.groupby('population') if pop != 'any'])
    slices.to_csv(OUT / 'summary_first_time_repeated.csv', index=False)
    yearly = by_year.groupby(['family', 'year']).agg(ap=('average_precision', 'mean'), ap_min=('average_precision', 'min'),
                                                      ap_max=('average_precision', 'max'), chosen=('chosen', 'first'),
                                                      correct=('true_positive', 'mean'),
                                                      false_alerts=('false_positive', 'mean')).reset_index()
    yearly.to_csv(OUT / 'yearly.csv', index=False)
    # paired quantum - matched classical over the 9 runs (same chosen-setting rule per family)
    q, c = pieces['qmerged'], pieces['cmatch']
    paired = []
    for other, name in (('cmatch', 'matched classical memory'), ('merged', 'merged reference (GRU)'),
                        ('control', 'feature-only control'), ('logistic', 'Logistic Regression')):
        o = pieces[other]
        for pop in ('any', 'first_time', 'repeat'):
            a = q[q.population == pop].set_index(['year', 'seed']).average_precision
            b = o[o.population == pop].set_index(['year', 'seed']).average_precision
            d =(a - b.reindex(a.index)).dropna()
            paired.append(dict(versus=name, population=pop, mean_difference=d.mean(), sd=d.std(), quantum_better=int((d > 0).sum()),
                               runs=len(d)))
    pd.DataFrame(paired).to_csv(OUT / 'paired_differences.csv', index=False)
    pd.options.display.float_format = '{:.5f}'.format
    print(combined.to_string(index=False))
    print(slices.to_string(index=False))
    print(yearly.to_string(index=False))
    print(pd.DataFrame(paired).to_string(index=False))
    print(selection[selection.selected].to_string(index=False))


if __name__ == '__main__':
    main()
