"""Summarise results/analysis/final_model: matched comparison of the proposed model and the paper methods."""
import json

import numpy as np
import pandas as pd

from src import full_population as fp
from src.final_model_trial import LABELS, OUT, SEEDLESS, YEARS

ORDER = ['final', 'final_no_hard', 'final_features', 'partner_10yr', 'logistic', 'tgn', 'tgn_mixed', 'dygformer',
         'edgebank_inf', 'edgebank_3yr', 'count']
COLUMNS = ['average_precision', 'roc_auc', 'ap_1to1_random', 'hist_roc_auc', 'hist_ap_1to1', 'hist_roc_first_time',
           'hist_roc_repeat', 'precision', 'recall', 'f1', 'true_positive', 'false_positive', 'predicted_positive']


def load():
    rows = []
    for year in YEARS:
        for path in sorted((OUT / str(year)).glob('test_seed*.json')):
            for r in json.loads(path.read_text())['rows']:
                if r['config'] in SEEDLESS and not path.name.startswith('test_seed42'):
                    continue
                rows.append(r)
    frame = pd.DataFrame(rows)
    frame['order'] = frame.config.map(ORDER.index)
    return frame.sort_values(['order', 'year', 'seed'])


def main():
    frame = load()
    anyp = frame[frame.population == 'any']
    runs = anyp.groupby('config').size()
    summary = anyp.groupby('config')[COLUMNS].mean()
    per_seed = anyp.groupby(['config', 'seed'], dropna=False).average_precision.mean().groupby('config')
    summary['ap_seed_min'], summary['ap_seed_max'] = per_seed.min(), per_seed.max()
    summary['runs'] = runs
    for year in YEARS:
        summary[f'ap_{year}'] = anyp[anyp.year == year].groupby('config').average_precision.mean()
    summary = summary.loc[[c for c in ORDER if c in summary.index]]
    summary.insert(0, 'model', [LABELS[c] for c in summary.index])
    summary.to_csv(OUT / 'summary_any.csv')

    slices = frame[frame.population.isin(['first_time', 'repeat'])].groupby(['config', 'population'])[
        ['average_precision', 'true_positive', 'predicted_positive', 'positives', 'precision', 'recall']].mean()
    slices.to_csv(OUT / 'summary_first_time_repeat.csv')

    # Head-to-head: proposed model vs every other model on the same year and seed.
    final = anyp[anyp.config == 'final'].set_index(['year', 'seed'])
    wins = []
    for config in ORDER[1:]:
        other = anyp[anyp.config == config]
        for metric in ('average_precision', 'roc_auc', 'hist_roc_auc', 'f1'):
            a, b = [], []
            for _, r in other.iterrows():
                for (year, seed), f in final.iterrows():
                    if year == r.year and (config in SEEDLESS or seed == r.seed):
                        a.append(f[metric]); b.append(r[metric])
            a, b = np.asarray(a), np.asarray(b)
            wins.append(dict(opponent=LABELS[config], metric=metric, comparisons=len(a), proposed_wins=int((a > b).sum()),
                             ties=int((a == b).sum()), proposed_mean=a.mean(), opponent_mean=b.mean()))
    wins = pd.DataFrame(wins)
    wins.to_csv(OUT / 'head_to_head.csv', index=False)
    frame.drop(columns='order').to_csv(OUT / 'metrics_by_year_and_seed.csv', index=False)

    verification = dict(runs={c: int(n) for c, n in runs.items()},
                        populations={int(y): int(anyp[anyp.year == y].candidates.iloc[0]) for y in YEARS},
                        positives={int(y): int(anyp[anyp.year == y].positives.iloc[0]) for y in YEARS})
    for year in YEARS:
        for path in sorted((OUT / str(year)).glob('test_seed*.json')):
            d = json.loads(path.read_text())
            for name, views in d['curves'].items():
                c = views['any']
                if c['total'] != verification['populations'][year]:
                    raise ValueError(f'{path.name} {name}: population mismatch')
            verification.setdefault('max_positive_score_drift', 0.)
            verification['max_positive_score_drift'] = max(verification['max_positive_score_drift'], d['drift'])
    fp.atomic_json(OUT / 'verification.json', verification)

    pd.set_option('display.width', 250)
    show = summary[['average_precision', 'ap_seed_min', 'ap_seed_max', 'roc_auc', 'ap_1to1_random', 'hist_roc_auc',
                    'hist_ap_1to1', 'precision', 'recall', 'f1', 'true_positive', 'false_positive']]
    print(show.round(4).to_string())
    print(summary[['ap_2015', 'ap_2020', 'ap_2025', 'hist_roc_first_time', 'hist_roc_repeat']].round(4).to_string())
    print(slices.round(4).to_string())
    print(wins.round(4).to_string())
    print(json.dumps(verification, indent=1))


if __name__ == '__main__':
    main()
