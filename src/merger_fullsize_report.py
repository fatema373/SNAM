"""Matched report for the full-size paper-model reruns on the EU merger data, usable while runs are still finishing.

Each finished forecast-seed run of the full-size Temporal Graph Network (results/analysis/final_tgn_fullsize) and
DyGFormer (results/analysis/final_dygformer_fullsize) is final: it scores every eligible pair. When only some of the
nine runs exist, every model is compared on exactly the same forecast years and seeds, using the earlier tuned
results (results/analysis/final_tuned) for the other models, so the comparison stays matched. The table says how many
of the nine runs it covers; a partial table is an interim result, not an estimate of the nine-run average.

For each full-size model the negative-sampling setting (random, or historical and random) is chosen per forecast on
validation full-population average precision only, as in the tuned comparison.

Run: uv run python -m src.merger_fullsize_report
"""
import json

import pandas as pd

from src import full_population as fp

ROOT = fp.ROOT / 'results/analysis'
TUNED = ROOT / 'final_tuned'
OUT = ROOT / 'final_fullsize_report'
FULL = {'tgn_full': ('final_tgn_fullsize', 'Temporal Graph Network at DyGLib size (new)'),
        'dyg_full': ('final_dygformer_fullsize', 'DyGFormer at DyGLib size (new)')}
EARLIER = {'selected': 'Selected proposed model (earlier result)',
           'control': 'Feature-only partner-choice network (earlier result)',
           'earlier': 'Partner-Choice Temporal Graph Neural Network, 10-year (earlier result)',
           'logistic': 'Joint Logistic Regression (earlier result)',
           'tgn': 'Temporal Graph Network, smaller (earlier result)',
           'dygformer': 'DyGFormer, smaller (earlier result)',
           'edgebank': 'EdgeBank (earlier result)', 'count': 'Number of earlier joint cases (earlier result)'}
COLS = ['average_precision', 'roc_auc', 'hist_roc_auc', 'precision', 'recall', 'f1', 'true_positive',
        'false_positive']


def full_runs():
    rows = []
    for family, (folder, label) in FULL.items():
        for path in sorted((ROOT / folder).glob('[0-9]*/test_seed*.json')):
            for r in json.loads(path.read_text())['rows']:
                rows.append(dict(r, family=family, label=label))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # validation-only choice between the two negative settings, per family and forecast
    val = df[df.population == 'any'].groupby(['family', 'year', 'config']).validation_average_precision.mean()
    best = val.groupby(['family', 'year']).idxmax().map(lambda k: k[2])
    keep = df.apply(lambda r: best.get((r.family, r.year)) == r.config, axis=1)
    return df[keep]


def earlier_runs():
    runs = pd.read_csv(TUNED / 'metrics_by_year_and_seed_all_configs.csv')
    chosen = pd.read_csv(TUNED / 'selected_by_year.csv')[['family', 'year', 'config']]
    chosen = chosen[chosen.family.isin(EARLIER)]
    out = runs.drop(columns='family').merge(chosen, on=['year', 'config'])
    out['label'] = out.family.map(EARLIER)
    return out


def table(df, subset):
    sub = df.merge(subset, on=['year', 'seed'])
    # untrained baselines are stored once per forecast (seed -1): repeat them for each finished seed of that year
    seedless = df[df.seed < 0].drop(columns='seed').merge(subset, on='year')
    sub = pd.concat([sub, seedless])
    g = sub[sub.population == 'any'].groupby('label')
    out = g[COLS].mean()
    out['runs'] = g.size()
    for pop in ('first_time', 'repeat'):
        out[f'{pop}_ap'] = sub[sub.population == pop].groupby('label').average_precision.mean()
    return out.sort_values('average_precision', ascending=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    full, earlier = full_runs(), earlier_runs()
    lines = []
    for family, (_, label) in FULL.items():
        mine = full[full.family == family] if not full.empty else full
        if mine.empty:
            lines += [f'## {label}: no finished run yet', '']
            continue
        subset = mine[['year', 'seed']].drop_duplicates()
        done = ', '.join(f'{y} seed {s}' for y, s in subset.sort_values(['year', 'seed']).itertuples(index=False))
        t = table(pd.concat([mine, earlier]), subset)
        t.to_csv(OUT / f'{family}_matched.csv')
        lines += [f'## {label}: {len(subset)} of 9 forecast-seed runs finished ({done})', '',
                  'Every model below is scored on exactly these forecasts and seeds (all eligible pairs each).', '',
                  '| Model | Full-population AP | First-time AP | Repeated AP | ROC-AUC | ROC-AUC, historical negatives '
                  '| Precision | Recall | F1 | Correct / false alerts per run |', '|---|' + '---:|' * 9]
        for name, r in t.iterrows():
            lines.append(f'| {name} | {r.average_precision:.4f} | {r.first_time_ap:.4f} | {r.repeat_ap:.4f} | '
                         f'{r.roc_auc:.3f} | {r.hist_roc_auc:.3f} | {100 * r.precision:.2f}% | {100 * r.recall:.2f}% '
                         f'| {r.f1:.3f} | {r.true_positive:.1f} / {r.false_positive:.1f} |')
        lines.append('')
    (OUT / 'README.md').write_text('# Full-size paper models on the merger data: matched results so far\n\n'
                                   + '\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
