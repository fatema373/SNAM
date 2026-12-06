"""Tables and precision-recall figure for the proposed architecture. Reports only what has finished, with run counts."""
import csv
import json
from pathlib import Path

import numpy as np

from src import filtered_partner_full_metrics as full, filtered_partner_merger_benchmark as paper

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/analysis/proposed_architecture'
FILTERED = ROOT / 'results/analysis/filtered_partner_trial'
QUICK = ROOT / 'results/analysis/compact_transfer_quick'
YEARS, SEEDS = (2015, 2020, 2025), (42, 43, 44)
CLASSICAL = 'Classical model (new architecture)'
QUANTUM = 'Quantum model (new architecture)'
EARLIER_CLASSICAL = 'Earlier classical model'
EARLIER_QUANTUM = 'Earlier quantum model'
EARLIER_CONTROL = 'Earlier Feature-only Neural Network'
EARLIER = ROOT / 'results/analysis/quantum_partner_choice_20_three_forecasts'
FILES = {
    CLASSICAL: lambda y, s: FILTERED / str(y) / f'filtered_seed{s}.json',
    QUANTUM: lambda y, s: OUT / 'merger' / f'quantum_nolegal_{y}_seed{s}.json',
    EARLIER_CLASSICAL: lambda y, s: EARLIER / str(y) / f'classical_seed{s}.json',
    EARLIER_QUANTUM: lambda y, s: EARLIER / str(y) / f'quantum_seed{s}.json',
    EARLIER_CONTROL: lambda y, s: EARLIER / str(y) / 'baselines' / f'baselines_seed{s}.json',
}
HEADER = ['Model', 'Average precision', 'ROC-AUC (all pairs)', 'ROC-AUC (historical negatives)', 'AP 1:1 random',
          'AP 1:1 historical', 'Precision', 'Recall', 'F1', 'Correct', 'False alerts', 'Missed']
BEST = [None, 'max', 'max', 'max', 'max', 'max', 'max', 'max', 'max', 'max', 'min', 'min']


def load(model):
    runs = {(y, s): FILES[model](y, s) for y in YEARS for s in SEEDS}
    loaded = {k: json.loads(p.read_text()) for k, p in runs.items() if p.exists()}
    if model == EARLIER_CONTROL:
        loaded = {k: {'test': r['test']['control_h05']} for k, r in loaded.items()}
    return loaded


def pooled(tests):
    tp, fp, fn = (sum(t[k] for t in tests) for k in ('true_positive', 'false_positive', 'false_negative'))
    p = tp / (tp + fp) if tp + fp else 0.
    r = tp / (tp + fn) if tp + fn else 0.
    return [p, r, 2 * p * r / (p + r) if p + r else 0., tp, fp, fn]


def summary(model, runs):
    keys = ('average_precision', 'roc_auc', 'hist_roc_auc', 'ap_1to1_random', 'hist_ap_1to1')
    ranking = [float(np.mean([r['test'][k] for r in runs.values()])) for k in keys]
    seeds = [pooled([runs[y, s]['test'] for y in YEARS]) for s in SEEDS]
    return [model, *ranking, *(float(v) for v in np.mean(seeds, axis=0))]


def seed_ap(runs):
    return [float(np.mean([runs[y, s]['test']['average_precision'] for y in YEARS])) for s in SEEDS]


def write_csv(path, header, rows):
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def merger():
    all_runs = {m: load(m) for m in FILES}
    complete = {m: r for m, r in all_runs.items() if len(r) == 9}
    missing = {m: 9 - len(r) for m, r in all_runs.items() if len(r) < 9}
    ours = [summary(m, r) for m, r in complete.items()]
    literature = paper.paper_rows()
    rows = sorted(ours + literature, key=lambda r: -r[1])
    write_csv(OUT / 'merger_summary.csv', HEADER, rows)
    parts = ['## EU merger data: any next-year connection, every eligible pair', '',
             'Forecasts 2015, 2020 and 2025, seeds 42-44. Counts are totals over the three forecasts (426 real '
             'connections), averaged over seeds. Best value in each column in bold. The new architecture uses only cases '
             'with at least two companies and no partner-tendency head. Earlier and literature models come from earlier '
             'runs on all cases.', '',
             full.table(HEADER, rows, paper.FORMATS, best=BEST), '']
    if missing:
        parts += [f'Not finished (runs missing): {missing}', '']
    parts += ['## Variation across seeds (mean average precision over the three forecasts)', '',
              full.table(['Model', 'Seed 42', 'Seed 43', 'Seed 44', 'Standard deviation'],
                         [[m, *seed_ap(r), float(np.std(seed_ap(r), ddof=1))] for m, r in complete.items()],
                         ['{}', '{:.5f}', '{:.5f}', '{:.5f}', '{:.5f}']), '']
    comparisons = [(CLASSICAL, QUANTUM), (CLASSICAL, EARLIER_CLASSICAL), (QUANTUM, EARLIER_QUANTUM),
                   (CLASSICAL, EARLIER_CONTROL), (QUANTUM, EARLIER_CONTROL)]
    paired = []
    for a, b in comparisons:
        if a in complete and b in complete:
            d = [complete[a][k]['test']['average_precision'] - complete[b][k]['test']['average_precision']
                 for k in complete[a]]
            paired.append([f'{a} minus {b}', float(np.mean(d)), sum(x > 0 for x in d), sum(x < 0 for x in d)])
    write_csv(OUT / 'paired_differences.csv', ['Comparison', 'Mean difference in AP', 'Wins', 'Losses'], paired)
    parts += ['## Paired differences (same forecast and seed, 9 pairs)', '',
              full.table(['Comparison', 'Mean difference in average precision', 'Wins', 'Losses'], paired,
                         ['{}', '{:+.5f}', '{}', '{}']), '']
    yearly = []
    for y in YEARS:
        for m, r in complete.items():
            tests = [r[y, s]['test'] for s in SEEDS]
            mean = lambda k: float(np.mean([t[k] for t in tests]))
            yearly.append([y, m, mean('average_precision'), mean('precision'), mean('recall'), mean('f1'),
                           mean('true_positive'), mean('false_positive'), int(tests[0]['positives']),
                           int(tests[0]['candidates'])])
    header = ['Forecast', 'Model', 'Average precision', 'Precision', 'Recall', 'F1', 'Correct', 'False alerts',
              'Real connections', 'Eligible pairs']
    write_csv(OUT / 'yearly.csv', header, yearly)
    parts += ['## By forecast year (mean over seeds, counts per forecast)', '',
              full.table(header, yearly, ['{}', '{}', '{:.5f}', '{:.2%}', '{:.2%}', '{:.4f}', '{:.1f}', '{:.1f}',
                                          '{}', '{:,}']), '']
    thresholds = []
    for m, r in complete.items():
        if m == EARLIER_CONTROL:
            continue
        row = [m]
        for y in YEARS:
            t = [r[y, s]['test']['threshold'] for s in SEEDS]
            row.append(f'{min(t):.3f} to {max(t):.3f}')
        thresholds.append(row)
    parts += ['## Validation-selected thresholds', '',
              'Rule: highest combined F1 on the preceding year, frozen for the forecast year.', '',
              full.table(['Model', '2015', '2020', '2025'], thresholds, ['{}'] * 4), '']
    (OUT / 'merger_tables.md').write_text('\n'.join(parts))
    figure(complete)
    print('\n'.join(parts))


def figure(complete):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    shown = [(CLASSICAL, '#1f5f99', '-'), (QUANTUM, '#c2571a', '--')]
    if not all(m in complete for m, _, _ in shown):
        return
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, y in zip(axes, YEARS):
        for m, colour, style in shown:
            c = complete[m][y, 42]['test_precision_recall']
            recall, precision = np.array(c['recall']), np.array(c['precision'])
            keep = recall > 0
            ax.step(recall[keep], precision[keep], where='pre', color=colour, linestyle=style, linewidth=1.2, label=m)
        c = complete[CLASSICAL][y, 42]['test_precision_recall']
        ax.axhline(c['positives'] / c['total'], color='black', linewidth=.7, alpha=.5, label='Positive share')
        ax.set(title=str(y), xlabel='Recall', yscale='log', xlim=(0, 1))
    axes[0].set_ylabel('Precision')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(OUT / 'merger_precision_recall.pdf')
    fig.savefig(OUT / 'merger_precision_recall.png', dpi=160)


DATASETS = dict(wikipedia='Wikipedia', reddit='Reddit', lastfm='LastFM', UNtrade='UN Trade', UNvote='UN Vote')
SAMPLING = ('random', 'historical', 'inductive')
MODEL_LABEL = dict(classical='Classical, ours', quantum='Quantum, ours')


def seed_file(folder, name, seed):
    return (QUICK if seed == 0 else OUT / 'other_datasets') / folder / name


def other_datasets():
    published = {}
    for r in csv.DictReader(open(QUICK / 'public_event_stream_scores.csv')):
        if r['result_source'] == 'Published':
            published.setdefault((r['dataset'], r['negative_sampling']), []).append(
                (float(r['average_precision_pct']), r['model']))
    rows = []
    for folder, name in DATASETS.items():
        for sampling in SAMPLING:
            row = [name, sampling]
            for model in ('classical', 'quantum'):
                paths = [seed_file(folder, f'{model}_seed{s}.json', s) for s in (0, 1, 2)]
                tests = [json.loads(p.read_text())['test'][sampling] for p in paths if p.exists()]
                for key in ('ap', 'auc'):
                    v = [t[key] for t in tests]
                    row.append(f'{np.mean(v):.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f} ({len(v)})')
            best = max(published[name, sampling])
            row.append(f'{best[0]:.2f} ({best[1]})')
            rows.append(row)
    header = ['Dataset', 'Negatives', 'Classical AP', 'Classical ROC-AUC', 'Quantum AP', 'Quantum ROC-AUC',
              'Best published AP']
    write_csv(OUT / 'event_stream_summary.csv', header, rows)
    parts = ['## Event-stream datasets (sampled negatives, one per test event)', '',
             'Mean ± standard deviation over seeds, in percent; number of seeds in brackets. Seed 0 is the earlier '
             'quick screen. Published values are the best of the nine methods in Yu et al. (2023).', '',
             full.table(header, rows, ['{}'] * len(header)), '']

    legal = []
    for model in ('classical', 'quantum'):
        per_seed = {}
        for s in (0, 1, 2):
            paths = [seed_file('OLD201k', f'{model}_cutoff{c}_seed{s}_epochs2.json', s) for c in (20, 40, 60, 80)]
            if all(p.exists() for p in paths):
                runs = [json.loads(p.read_text()) for p in paths]
                per_seed[s] = {k: float(np.mean([d[k] for r in runs for d in r['test_draws']]))
                               for k in ('macro_ap', 'macro_auc')} | {
                    f'cut{c}': float(np.mean([d['macro_ap'] for d in r['test_draws']]))
                    for c, r in zip((20, 40, 60, 80), runs)}
        if not per_seed:
            continue
        stat = lambda k: [v[k] for v in per_seed.values()]
        show = lambda k: f'{np.mean(stat(k)):.2f} ± {np.std(stat(k), ddof=1) if len(per_seed) > 1 else 0:.2f}'
        legal.append([MODEL_LABEL[model], len(per_seed), show('macro_ap'), show('macro_auc'),
                      *(show(f'cut{c}') for c in (20, 40, 60, 80))])
    for r in csv.DictReader(open(QUICK / 'old201k_scores.csv')):
        if r['result_source'] == 'Published':
            legal.append([r['model'] + ' (published)', '-', r['macro_average_precision_pct'], r['macro_roc_auc_pct'],
                          '-', '-', '-', '-'])
    header = ['Model', 'Seeds', 'Macro AP', 'Macro ROC-AUC', 'AP at 20%', 'AP at 40%', 'AP at 60%', 'AP at 80%']
    write_csv(OUT / 'old201k_summary.csv', header, legal)
    parts += ['## OLD201k German legal citations (four date cut-offs, five sampled test draws each)', '',
              full.table(header, legal, ['{}'] * len(header)), '']
    (OUT / 'other_datasets_tables.md').write_text('\n'.join(parts))
    print('\n'.join(parts))


if __name__ == '__main__':
    merger()
    other_datasets()
