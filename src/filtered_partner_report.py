"""Compare the multi-company-only, no-partner-head classical model with the earlier 20-feature models."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / 'results/analysis/filtered_partner_trial'
OLD = ROOT / 'results/analysis/quantum_partner_choice_20_three_forecasts/yearly.csv'
NAME = 'Revised classical Partner-Choice Temporal Graph Neural Network (multi-company cases, no partner-tendency head)'
OLD_NAME = 'Classical Partner-Choice Temporal Graph Neural Network'
YEARS, SEEDS = (2015, 2020, 2025), (42, 43, 44)
COLUMNS = ['average_precision', 'precision', 'recall', 'f1', 'true_positive', 'false_positive', 'false_negative']


def new_rows():
    rows = []
    for year in YEARS:
        for seed in SEEDS:
            path = NEW / str(year) / f'filtered_seed{seed}.json'
            if not path.exists():
                continue
            d = json.load(open(path))
            t = d['test']
            rows.append(dict(model=NAME, year=year, seed=seed, population='any',
                             validation_average_precision=d['validation']['average_precision'],
                             hist_roc_auc=t.get('hist_roc_auc'), roc_auc=t.get('roc_auc'),
                             candidates=t['candidates'], positives=t['positives'],
                             **{c: t[c] for c in COLUMNS}))
    return pd.DataFrame(rows)


def summarise(frame):
    out = []
    for (model, population), g in frame.groupby(['model', 'population'], sort=False):
        per_seed = g.groupby('seed').average_precision.mean()
        pooled = g.groupby('seed')[['true_positive', 'false_positive', 'false_negative']].sum()
        precision = pooled.true_positive / (pooled.true_positive + pooled.false_positive).replace(0, np.nan)
        recall = pooled.true_positive / (pooled.true_positive + pooled.false_negative)
        f1 = 2 * precision * recall / (precision + recall)
        out.append(dict(
            model=model, population=population, runs=len(g),
            mean_average_precision=per_seed.mean(), seed_sd=per_seed.std(ddof=1) if len(per_seed) > 1 else np.nan,
            ap_2015=g[g.year == 2015].average_precision.mean(), ap_2020=g[g.year == 2020].average_precision.mean(),
            ap_2025=g[g.year == 2025].average_precision.mean(),
            pooled_precision=precision.mean(), pooled_recall=recall.mean(), pooled_f1=f1.fillna(0).mean(),
            correct=pooled.true_positive.mean(), false_alerts=pooled.false_positive.mean()))
    return pd.DataFrame(out)


def paired(new, old, population='any'):
    a = new[new.population == population].set_index(['year', 'seed']).average_precision
    b = old[old.population == population].set_index(['year', 'seed']).average_precision
    joined = pd.concat([a.rename('new'), b.rename('old')], axis=1).dropna()
    diff = joined.new - joined.old
    return joined.assign(difference=diff), dict(pairs=len(diff), mean_difference=diff.mean(),
                                                wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                                                ties=int((diff == 0).sum()))


def main():
    new = new_rows()
    old = pd.read_csv(OLD)
    old = old[old.model.str.contains('Classical|Feature-only', regex=True)]
    old = old[~old.model.str.contains('Quantum') & (old.population == 'any')]
    both = pd.concat([new, old], ignore_index=True)
    summary = summarise(both)
    summary.to_csv(NEW / 'summary_vs_earlier.csv', index=False)
    new.to_csv(NEW / 'yearly.csv', index=False)
    comparison = {}
    for model in old.model.unique():
        table, stats = paired(new, old[old.model == model])
        comparison[model] = stats
        table.to_csv(NEW / f'paired_vs_{model.split()[0].lower()}.csv')
    json.dump(comparison, open(NEW / 'paired_differences.json', 'w'), indent=1)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(summary.round(5).to_string())
    print(json.dumps(comparison, indent=1))


if __name__ == '__main__':
    main()
