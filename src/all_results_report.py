"""Every saved number for every reported model and dataset, as plots, CSV files and one HTML page.

Reads finished runs only and says how many each row has. Nothing is trained or re-scored here.
"""
import base64
import csv
import html
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src import filtered_partner_merger_benchmark as paper
from src import proposed_architecture_report as pr

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'results/analysis'
OUT = A / 'proposed_architecture/all_results'
BLUE, ORANGE, GREY, INK, MUTED = '#2a78d6', '#eb6834', '#a9a79f', '#1f1f1d', '#6b6a64'
CLASSICAL = 'Classical Partner-Choice Temporal Graph Neural Network (new)'
QUANTUM = 'Quantum Partner-Choice Temporal Graph Neural Network (new)'
MERGER_NAMES = {
    pr.CLASSICAL: CLASSICAL, pr.QUANTUM: QUANTUM,
    pr.EARLIER_CLASSICAL: 'Classical Partner-Choice Temporal Graph Neural Network (earlier)',
    pr.EARLIER_QUANTUM: 'Quantum Partner-Choice Temporal Graph Neural Network (earlier)',
    pr.EARLIER_CONTROL: 'Feature-only Neural Network (earlier)',
}
LITERATURE_YEARLY = {'EdgeBank': 'EdgeBank', 'DyGFormer, smaller implementation': 'DyGFormer (smaller implementation)',
                     'Temporal Graph Network, smaller implementation': 'Temporal Graph Network (smaller implementation)',
                     'Temporal Graph Network at DyGLib size': 'Temporal Graph Network (DyGLib size)'}
STREAMS = dict(wikipedia='Wikipedia', reddit='Reddit', lastfm='LastFM', UNtrade='UN Trade', UNvote='UN Vote')
SAMPLING = ('random', 'historical', 'inductive')
RERUN = dict(edgebank='EdgeBank (our rerun)', tgn='Temporal Graph Network (our rerun)',
             dygformer='DyGFormer (our rerun)', partner='Earlier event-stream version of our model (14 pair features)',
             control='Earlier event-stream version without the graph (14 pair features)')
CUTS = (20, 40, 60, 80)
# Combined measures only: no breakdown by kind of link.
LEGAL_KEYS = ('macro_ap', 'macro_auc', 'micro_ap', 'micro_auc')
LEGAL_HEADERS = ['Macro average precision', 'Macro ROC-AUC', 'Pooled average precision', 'Pooled ROC-AUC']
LEGAL_EARLIER = dict(control='Earlier citation version without the temporal graph',
                     partner='Earlier citation version with the temporal graph',
                     selected='Earlier citation version, setting chosen on validation',
                     popularity='Visible popularity count (untrained)',
                     court_popularity='Court-type popularity count (untrained)')
MERGER_METRICS = ['Average precision', 'ROC-AUC (all pairs)', 'ROC-AUC (historical negatives)',
                  'Average precision, 1:1 random', 'Average precision, 1:1 historical', 'Precision', 'Recall', 'F1',
                  'Correct', 'False alerts', 'Missed']
FORMATS = ['{:.5f}', '{:.3f}', '{:.3f}', '{:.3f}', '{:.3f}', '{:.2%}', '{:.2%}', '{:.4f}', '{:.1f}', '{:,.1f}', '{:.1f}']


def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def write_csv(name, header, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def spread(values, digits=2):
    sd = np.std(values, ddof=1) if len(values) > 1 else 0.
    return f'{np.mean(values):.{digits}f} ± {sd:.{digits}f}'


def colour(name):
    if name.startswith('Classical') and '(new)' in name:
        return BLUE
    if name.startswith('Quantum') and '(new)' in name:
        return ORANGE
    return GREY


# ---------------------------------------------------------------- EU merger data

def merger_data():
    runs = {MERGER_NAMES[m]: pr.load(m) for m in pr.FILES}
    complete = {m: r for m, r in runs.items() if len(r) == 9}
    overall, counts = {}, {}
    for m, r in complete.items():
        overall[m] = pr.summary(m, r)[1:]
        counts[m] = 9
    for row in paper.paper_rows():
        name, n = row[0].rsplit(' (', 1)
        overall[name], counts[name] = row[1:], int(n.split()[0])
    yearly = {}
    for m, r in complete.items():
        for y in pr.YEARS:
            tests = [r[y, s]['test'] for s in pr.SEEDS]
            mean = lambda k: float(np.mean([t[k] for t in tests]))
            yearly[m, y] = [mean(k) for k in ('average_precision', 'roc_auc', 'hist_roc_auc', 'ap_1to1_random',
                                             'hist_ap_1to1', 'precision', 'recall', 'f1', 'true_positive',
                                             'false_positive', 'false_negative')]
    for r in read_csv(A / 'partner_choice_20_features/all_connections_by_year.csv'):
        if r['model'] in LITERATURE_YEARLY:
            yearly[LITERATURE_YEARLY[r['model']], int(r['year'])] = [float(r[k]) for k in (
                'average_precision', 'roc_auc', 'hist_roc_auc', 'ap_1to1_random', 'hist_ap_1to1', 'precision', 'recall',
                'f1', 'true_positive', 'false_positive', 'false_negative')]
    per_run = []
    for m, r in complete.items():
        for (y, s), run in sorted(r.items()):
            t = run['test']
            per_run.append([m, y, s, *(t.get(k, '') for k in (
                'average_precision', 'roc_auc', 'hist_roc_auc', 'ap_1to1_random', 'hist_ap_1to1', 'precision', 'recall',
                'f1', 'true_positive', 'false_positive', 'false_negative', 'true_negative', 'threshold', 'positives',
                'candidates'))])
    missing = {m: 9 - len(r) for m, r in runs.items() if len(r) < 9}
    return complete, overall, counts, yearly, per_run, missing


def fmt(row):
    return [f.format(v) for f, v in zip(FORMATS, row)]


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=170, bbox_inches='tight')
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    return name


def style(ax):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#cfcdc6')
    ax.tick_params(length=0, labelsize=8, colors=INK)
    ax.grid(axis='x', color='#eceae4', linewidth=.7)
    ax.set_axisbelow(True)


def merger_figure(overall):
    names = sorted(overall, key=lambda m: -overall[m][0])
    fig, axes = plt.subplots(4, 3, figsize=(17, 17))
    for k, (ax, metric) in enumerate(zip(axes.flat, MERGER_METRICS)):
        values = [overall[m][k] for m in names]
        ax.barh(range(len(names)), values, color=[colour(m) for m in names], height=.68)
        for i, v in enumerate(values):
            ax.text(v, i, ' ' + FORMATS[k].format(v), va='center', fontsize=8, color=INK)
        ax.set_yticks(range(len(names)), names if k % 3 == 0 else [''] * len(names))
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.28)
        ax.set_xticks([])
        note = ' (lower is better)' if metric in ('False alerts', 'Missed') else ''
        ax.set_title(metric + note, fontsize=10, loc='left', color=INK)
        style(ax)
    axes.flat[-1].axis('off')
    fig.suptitle('EU merger data: every eligible pair, mean over forecasts and seeds (counts are three-forecast totals)',
                 fontsize=12, x=.01, ha='left', color=INK)
    fig.tight_layout(rect=(0, 0, 1, .975))
    return save(fig, 'merger_all_metrics')


def merger_year_figure(overall, yearly):
    names = sorted(overall, key=lambda m: -overall[m][0])
    shown = [(0, 'Average precision'), (5, 'Precision'), (6, 'Recall'), (7, 'F1'), (1, 'ROC-AUC (all pairs)'),
             (2, 'ROC-AUC (historical negatives)'), (8, 'Correct'), (9, 'False alerts (lower is better)')]
    fig, axes = plt.subplots(len(shown), 3, figsize=(17, 24))
    for row, (k, metric) in enumerate(shown):
        top = max(yearly[m, y][k] for m in names for y in pr.YEARS if (m, y) in yearly)
        for col, y in enumerate(pr.YEARS):
            ax = axes[row, col]
            present = [(i, m) for i, m in enumerate(names) if (m, y) in yearly]
            for i, m in present:
                v = yearly[m, y][k]
                ax.barh(i, v, color=colour(m), height=.68)
                ax.text(v, i, ' ' + FORMATS[k].format(v), va='center', fontsize=7.5, color=INK)
            ax.set_yticks(range(len(names)), names if col == 0 else [''] * len(names))
            ax.set_ylim(len(names) - .4, -.6)
            ax.set_xlim(0, (top or 1) * 1.3)
            ax.set_xticks([])
            ax.set_title(f'{metric}, {y}', fontsize=9.5, loc='left', color=INK)
            style(ax)
    fig.suptitle('EU merger data by forecast year (mean over seeds, counts per forecast)', fontsize=12, x=.01,
                 ha='left', color=INK)
    fig.tight_layout(rect=(0, 0, 1, .985))
    return save(fig, 'merger_by_year')


def curve_figure(complete):
    if not (CLASSICAL in complete and QUANTUM in complete):
        return None
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, y in zip(axes, pr.YEARS):
        for m, c, line in ((CLASSICAL, BLUE, '-'), (QUANTUM, ORANGE, '--')):
            curve = complete[m][y, 42]['test_precision_recall']
            recall, precision = np.array(curve['recall']), np.array(curve['precision'])
            keep = recall > 0
            ax.step(recall[keep], precision[keep], where='pre', color=c, linestyle=line, linewidth=1.6,
                    label=m.replace(' Partner-Choice Temporal Graph Neural Network (new)', ' model (new)'))
        curve = complete[CLASSICAL][y, 42]['test_precision_recall']
        ax.axhline(curve['positives'] / curve['total'], color=MUTED, linewidth=.8, linestyle=':', label='Positive share')
        ax.set(yscale='log', xlim=(0, 1), xlabel='Recall')
        ax.set_title(str(y), fontsize=10, loc='left')
        style(ax)
        ax.grid(axis='y', color='#eceae4', linewidth=.7)
    axes[0].set_ylabel('Precision (log scale)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, .1, 1, 1))
    return save(fig, 'merger_precision_recall')


# ---------------------------------------------------------------- event streams

def stream_data():
    """(dataset, sampling) -> list of (model, ap, ap_sd, auc, auc_sd, runs, source)."""
    table = {(d, n): [] for d in STREAMS.values() for n in SAMPLING}
    per_run = []
    for folder, dataset in STREAMS.items():
        for model, name in (('classical', CLASSICAL), ('quantum', QUANTUM)):
            tests = []
            for s in (0, 1, 2):
                path = pr.seed_file(folder, f'{model}_seed{s}.json', s)
                if path.exists():
                    test = json.loads(path.read_text())['test']
                    tests.append(test)
                    per_run += [[dataset, n, name, s, test[n]['ap'], test[n]['auc']] for n in SAMPLING]
            for n in SAMPLING:
                ap, auc = ([t[n][k] for t in tests] for k in ('ap', 'auc'))
                sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.
                table[dataset, n].append((name, float(np.mean(ap)), sd(ap), float(np.mean(auc)), sd(auc), len(tests),
                                          'Our runs'))
    number = lambda text: float(text) if text else 0.
    for r in read_csv(pr.QUICK / 'public_event_stream_scores.csv'):
        if r['result_source'] == 'Published':
            table[r['dataset'], r['negative_sampling']].append((
                r['model'], number(r['average_precision_pct']), number(r['average_precision_sd']),
                number(r['roc_auc_pct']), number(r['roc_auc_sd']), None, 'Published'))
    for r in read_csv(A / 'benchmarks/summary.csv'):
        if r['family'] in RERUN and r['dataset'] in STREAMS:
            table[STREAMS[r['dataset']], r['negatives']].append((
                RERUN[r['family']], number(r['ap']), number(r['ap_sd']), number(r['auc']), None, int(r['runs']),
                'Earlier reruns'))
    return table, per_run


def stream_figure(table, index, metric, name):
    fig, axes = plt.subplots(5, 3, figsize=(17, 22))
    for row, dataset in enumerate(STREAMS.values()):
        for col, sampling in enumerate(SAMPLING):
            ax = axes[row, col]
            # New models and published methods only; reruns and earlier versions are in the tables.
            entries = sorted((e for e in table[dataset, sampling] if e[6] != 'Earlier reruns'), key=lambda e: -e[index])
            values = [e[index] for e in entries]
            low, high = min(values), max(values)
            pad = max(high - low, 1)
            for i, e in enumerate(entries):
                mine = e[6] == 'Our runs'
                ax.plot(e[index], i, 'o', markersize=8 if mine else 6, color=colour(e[0]))
                ax.text(e[index] + pad * .035, i, f'{e[index]:.2f}', va='center', fontsize=7.5, color=INK,
                        fontweight='bold' if mine else 'normal')
            labels = [e[0].replace(' Partner-Choice Temporal Graph Neural Network (new)', ' model, ours (new)')
                      for e in entries]
            ax.set_yticks(range(len(entries)), labels, fontsize=7.5)
            for tick, e in zip(ax.get_yticklabels(), entries):
                tick.set_fontweight('bold' if e[6] == 'Our runs' else 'normal')
            ax.set_ylim(len(entries) - .4, -.6)
            ax.set_xlim(low - pad * .08, high + pad * .22)
            ax.set_title(f'{dataset}: {sampling} negatives', fontsize=10, loc='left', color=INK)
            style(ax)
            ax.grid(axis='y', color='#f1efe9', linewidth=.7)
    fig.suptitle(f'Public event-stream datasets: {metric} in percent (sampled negatives). Axes do not start at zero.',
                 fontsize=12, x=.01, ha='left', color=INK)
    fig.tight_layout(rect=(0, 0, 1, .982))
    return save(fig, name)


# ---------------------------------------------------------------- OLD201k

def legal_data():
    rows, per_cut, per_run = [], {}, []
    for model, name in (('classical', CLASSICAL), ('quantum', QUANTUM)):
        seeds = {}
        for s in (0, 1, 2):
            paths = [pr.seed_file('OLD201k', f'{model}_cutoff{c}_seed{s}_epochs2.json', s) for c in CUTS]
            if all(p.exists() for p in paths):
                cuts = [json.loads(p.read_text())['test_draws'] for p in paths]
                seeds[s] = {c: {k: float(np.mean([d[k] for d in draws])) for k in LEGAL_KEYS}
                            for c, draws in zip(CUTS, cuts)}
                per_run += [[name, c, s, d['draw'], *(d[k] for k in LEGAL_KEYS)]
                            for c, draws in zip(CUTS, cuts) for d in draws]
        if seeds:
            rows.append((name, [[float(np.mean([v[c][k] for c in CUTS])) for v in seeds.values()] for k in LEGAL_KEYS],
                         len(seeds)))
            per_cut[name] = {c: [[v[c][k] for v in seeds.values()] for k in LEGAL_KEYS] for c in CUTS}
    published = [(r['model'], float(r['macro_average_precision_pct']), float(r['macro_roc_auc_pct']))
                 for r in read_csv(pr.QUICK / 'old201k_scores.csv') if r['result_source'] == 'Published']
    earlier = read_csv(A / 'benchmarks/legal/summary.csv')
    return rows, per_cut, published, earlier, per_run


def legal_figure(rows, per_cut, published):
    fig = plt.figure(figsize=(15, 8.5))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    for col, (k, metric) in enumerate(((0, 'Macro average precision'), (1, 'Macro ROC-AUC'))):
        ax = fig.add_subplot(grid[0, col])
        entries = [(m, float(np.mean(v[k])), True) for m, v, _ in rows] + [(p[0] + ' (published)', p[k + 1], False)
                                                                          for p in published]
        entries.sort(key=lambda e: -e[1])
        for i, (m, v, mine) in enumerate(entries):
            ax.barh(i, v, color=colour(m), height=.68)
            ax.text(v, i, f' {v:.2f}', va='center', fontsize=8, color=INK, fontweight='bold' if mine else 'normal')
        ax.set_yticks(range(len(entries)),
                      [e[0].replace(' Partner-Choice Temporal Graph Neural Network (new)', ' model, ours (new)')
                       for e in entries], fontsize=8)
        ax.set_ylim(len(entries) - .4, -.6)
        ax.set_xlim(0, 108)
        ax.set_xticks([])
        ax.set_title(f'{metric} (percent)', fontsize=10, loc='left')
        style(ax)
    for col, (k, metric) in enumerate(((0, 'Macro average precision'), (1, 'Macro ROC-AUC'))):
        ax = fig.add_subplot(grid[1, col])
        for m, v in per_cut.items():
            values = [np.mean(v[c][k]) for c in CUTS]
            ax.plot(CUTS, values, color=colour(m), linewidth=2, marker='o', markersize=7,
                    linestyle='--' if m == QUANTUM else '-',
                    label=m.replace(' Partner-Choice Temporal Graph Neural Network (new)', ' model (new)'))
            for c, value in zip(CUTS, values):
                # The higher of the two values is labelled above its point, the other below.
                others = [np.mean(o[c][k]) for n, o in per_cut.items() if n != m]
                above = not others or value > others[0] or (value == others[0] and m == CLASSICAL)
                ax.annotate(f'{value:.2f}', (c, value), textcoords='offset points', xytext=(0, 9 if above else -16),
                            ha='center', fontsize=8, color=colour(m), fontweight='bold')
        ax.set_xticks(CUTS, [f'{c}%' for c in CUTS])
        ax.set_xlabel('Share of cases in the training graph')
        ax.set_title(f'{metric} by date cut-off', fontsize=10, loc='left')
        ax.margins(x=.08, y=.2)
        style(ax)
        ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.suptitle('OLD201k German legal citations (four date cut-offs, five sampled test draws each)', fontsize=12,
                 x=.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, .96))
    return save(fig, 'old201k')


# ---------------------------------------------------------------- page

def html_table(header, rows, best=None):
    """``best`` maps column index to max or min; the best cell of that column is bold."""
    winners = {}
    for i, pick in (best or {}).items():
        numbers = []
        for r in rows:
            try:
                numbers.append(float(str(r[i]).split(' ±')[0].replace(',', '').rstrip('%')))
            except ValueError:
                numbers.append(None)
        valid = [n for n in numbers if n is not None]
        if valid:
            winners[i] = {j for j, n in enumerate(numbers) if n == pick(valid)}
    out = ['<div class="wrap"><table><thead><tr>', *(f'<th>{html.escape(str(h))}</th>' for h in header),
           '</tr></thead><tbody>']
    for j, row in enumerate(rows):
        mine = '(new)' in str(row[0]) or (len(row) > 1 and '(new)' in str(row[1]))
        out.append('<tr class="mine">' if mine else '<tr>')
        for i, cell in enumerate(row):
            text = html.escape(str(cell))
            out.append(f'<td><b>{text}</b></td>' if j in winners.get(i, ()) else f'<td>{text}</td>')
        out.append('</tr>')
    out.append('</tbody></table></div>')
    return ''.join(out)


def image(name):
    data = base64.b64encode((OUT / f'{name}.png').read_bytes()).decode()
    return f'<img alt="{name.replace("_", " ")}" src="data:image/png;base64,{data}">'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.edgecolor': '#cfcdc6'})
    parts = ['<h1>All results: new classical and quantum models</h1>',
             '<p>New architecture: on the EU merger data, only cases with at least two companies, an annual company, '
             'case and sector graph, and no partner-tendency head. The public datasets use the event-stream and citation '
             'versions, which never had that head and have no single-company records. Bold marks the best value in a '
             'column; blue and orange mark the new classical and quantum models in plots. Forecast years were reused '
             'from earlier trials, so results are exploratory.</p>']

    complete, overall, counts, yearly, per_run, missing = merger_data()
    parts.append('<h2>1. EU merger data (every eligible pair)</h2>')
    if missing:
        parts.append(f'<p class="warn">Incomplete, left out until all nine runs finish: {html.escape(str(missing))}</p>')
    parts.append(image(merger_figure(overall)))
    names = sorted(overall, key=lambda m: -overall[m][0])
    best = {i + 2: (min if m in ('False alerts', 'Missed') else max) for i, m in enumerate(MERGER_METRICS)}
    rows = [[m, counts[m], *fmt(overall[m])] for m in names]
    write_csv('merger_overall.csv', ['Model', 'Runs', *MERGER_METRICS], rows)
    parts.append(html_table(['Model', 'Runs', *MERGER_METRICS], rows, best))
    parts.append('<p>426 real connections over the three forecasts. Literature models are earlier runs on all cases.</p>')
    parts.append('<h3>By forecast year</h3>' + image(merger_year_figure(overall, yearly)))
    all_year = []
    for y in pr.YEARS:
        rows = [[y, m, *fmt(yearly[m, y])] for m in names if (m, y) in yearly]
        all_year += rows
        parts.append(f'<h4>{y}</h4>' + html_table(['Forecast', 'Model', *MERGER_METRICS], rows, best))
    write_csv('merger_by_year.csv', ['Forecast', 'Model', *MERGER_METRICS], all_year)
    figure = curve_figure(complete)
    if figure:
        parts.append('<h3>Precision-recall curves, seed 42</h3>' + image(figure))
    header = ['Model', 'Forecast', 'Seed', 'Average precision', 'ROC-AUC', 'ROC-AUC (historical negatives)',
              'Average precision, 1:1 random', 'Average precision, 1:1 historical', 'Precision', 'Recall', 'F1',
              'Correct', 'False alerts', 'Missed', 'True negatives', 'Threshold', 'Real connections', 'Eligible pairs']
    write_csv('merger_every_run.csv', header, per_run)
    shown = [[r[0], r[1], r[2], *(f'{v:.5f}' for v in r[3:4]), *(f'{v:.3f}' for v in r[4:8]), f'{r[8]:.2%}',
              f'{r[9]:.2%}', f'{r[10]:.4f}', r[11], f'{r[12]:,}', r[13], f'{r[14]:,}', f'{r[15]:.3f}', r[16],
              f'{r[17]:,}'] for r in per_run]
    parts.append('<h3>Every run</h3><details><summary>Show every forecast and seed</summary>' +
                 html_table(header, shown) + '</details>')
    parts.append('<p>Threshold rule: highest combined F1 on the year before the forecast, frozen for the forecast year.</p>')

    table, stream_runs = stream_data()
    parts.append('<h2>2. Public event-stream datasets (one sampled negative per positive)</h2>')
    parts.append(image(stream_figure(table, 1, 'average precision', 'streams_average_precision')))
    parts.append(image(stream_figure(table, 3, 'ROC-AUC', 'streams_roc_auc')))
    flat = []
    for (dataset, sampling), entries in table.items():
        rows = []
        for m, ap, ap_sd, auc, auc_sd, n, source in sorted(entries, key=lambda e: -e[1]):
            rows.append([m, source, n or 'as published', f'{ap:.2f} ± {ap_sd:.2f}',
                         f'{auc:.2f}' + (f' ± {auc_sd:.2f}' if auc_sd is not None else '')])
        flat += [[dataset, sampling, *r] for r in rows]
        parts.append(f'<h4>{dataset}: {sampling} negatives</h4>' +
                     html_table(['Model', 'Source', 'Runs', 'Average precision (%)', 'ROC-AUC (%)'], rows,
                                {3: max, 4: max}))
    write_csv('event_streams.csv', ['Dataset', 'Negatives', 'Model', 'Source', 'Runs', 'Average precision (%)',
                                    'ROC-AUC (%)'], flat)
    write_csv('event_streams_every_run.csv', ['Dataset', 'Negatives', 'Model', 'Seed', 'Average precision (%)',
                                              'ROC-AUC (%)'], stream_runs)
    parts.append('<p>New models: at most three epochs per run. Published values: Yu et al. (2023), nine methods. '
                 'Earlier reruns are our own runs of three of those methods under longer training; the DyGFormer rerun '
                 'on LastFM never finished.</p>')

    legal_rows, per_cut, published, earlier, legal_runs = legal_data()
    parts.append('<h2>3. OLD201k German legal citations</h2>' + image(legal_figure(legal_rows, per_cut, published)))
    rows = [[m, 'Our runs', n, *(spread(v) for v in values)] for m, values, n in legal_rows]
    rows += [[p[0], 'Published', 'as published', f'{p[1]:.2f}', f'{p[2]:.2f}', *['not reported'] * 2]
             for p in published]
    for r in earlier:
        rows.append([LEGAL_EARLIER[r['family']], 'Earlier runs', r['size'],
                     *(f'{float(r[k]):.2f}' for k in LEGAL_KEYS)])
    rows.sort(key=lambda r: -float(r[3].split(' ±')[0]))
    header = ['Model', 'Source', 'Runs', *(h + ' (%)' for h in LEGAL_HEADERS)]
    write_csv('old201k.csv', header, rows)
    parts.append(html_table(header, rows, {i: max for i in range(3, 7)}))
    cut_rows = [[m, f'{c}%', *(spread(v) for v in per_cut[m][c])] for m in per_cut for c in CUTS]
    write_csv('old201k_by_cutoff.csv', ['Model', 'Cut-off', *(h + ' (%)' for h in LEGAL_HEADERS)], cut_rows)
    parts.append('<h3>New models by date cut-off</h3>' +
                 html_table(['Model', 'Cut-off', *(h + ' (%)' for h in LEGAL_HEADERS)], cut_rows))
    write_csv('old201k_every_draw.csv', ['Model', 'Cut-off', 'Seed', 'Draw', *LEGAL_HEADERS], legal_runs)
    parts.append('<p>Published models also use the decision texts; ours do not.</p>')

    css = ('body{font:14px/1.5 -apple-system,sans-serif;color:#1f1f1d;background:#fcfcfb;margin:24px auto;'
           'max-width:1200px;padding:0 20px}img{max-width:100%;height:auto;background:#fff}.wrap{overflow-x:auto;'
           'margin:8px 0 18px}table{border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}'
           'th,td{border-bottom:1px solid #e6e4dd;padding:4px 8px;text-align:right;white-space:nowrap}'
           'th{vertical-align:bottom;white-space:normal;min-width:64px}th:first-child,td:first-child{text-align:left}'
           'tr.mine{background:#eef4fc}.warn{background:#fff3d6;padding:8px}')
    page = f'<!doctype html><meta charset="utf-8"><title>All results</title><style>{css}</style>{"".join(parts)}'
    (OUT / 'ALL_RESULTS.html').write_text(page)
    print('written', OUT / 'ALL_RESULTS.html', 'missing', missing)


if __name__ == '__main__':
    main()
