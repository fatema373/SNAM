"""EU merger benchmark: revised model, earlier models and the paper models, every eligible pair, all metrics."""
import csv
from pathlib import Path
from src import filtered_partner_full_metrics as fm

ROOT = fm.ROOT
PAPER = ROOT / 'results/analysis/partner_choice_20_features/all_connections_three_year_average.csv'
KEEP = {'EdgeBank': 'EdgeBank', 'DyGFormer, smaller implementation': 'DyGFormer (smaller implementation)',
        'Temporal Graph Network, smaller implementation': 'Temporal Graph Network (smaller implementation)',
        'Temporal Graph Network at DyGLib size': 'Temporal Graph Network (DyGLib size)'}
FORMATS = ['{}', '{:.5f}', '{:.3f}', '{:.3f}', '{:.3f}', '{:.3f}', '{:.2%}', '{:.2%}', '{:.4f}', '{:.1f}', '{:.1f}', '{:.1f}']


def paper_rows():
    rows = []
    for r in csv.DictReader(open(PAPER)):
        if r['model'] not in KEEP:
            continue
        tp, fp, fn = (float(r[k]) * 3 for k in ('true_positive', 'false_positive', 'false_negative'))  # per forecast -> 3 forecasts
        p, rec = tp / (tp + fp), tp / (tp + fn)
        rows.append([KEEP[r['model']] + f" ({r['runs']} runs)", float(r['average_precision']), float(r['roc_auc']),
                     float(r['hist_roc_auc']), float(r['ap_1to1_random']), float(r['hist_ap_1to1']),
                     p, rec, 2 * p * rec / (p + rec), tp, fp, fn])
    return rows


def ensemble_row(kind, label):
    import json
    runs = [json.load(open(fm.ROOT / 'results/analysis/seed_ensemble' / kind / str(y) / 'ensemble.json'))['test'] for y in fm.YEARS]
    mean = lambda k: sum(r[k] for r in runs) / 3
    tp, fp, fn = (sum(r[k] for r in runs) for k in ('true_positive', 'false_positive', 'false_negative'))
    p, rec = tp / (tp + fp), tp / (tp + fn)
    return [label, mean('average_precision'), mean('roc_auc'), mean('hist_roc_auc'), mean('ap_1to1_random'),
            mean('hist_ap_1to1'), p, rec, 2 * p * rec / (p + rec), float(tp), float(fp), float(fn)]


def main():
    """Headline table: the main model, the presented models, the feature-only control and the literature models."""
    ours = [fm.full_row(m) for m in [fm.MODELS[0], fm.MODELS[1], fm.QUANTUM, fm.MODELS[2]]]
    rows = ours + paper_rows()
    rows.sort(key=lambda r: -r[1])
    text = ('## EU merger benchmark: any next-year connection, every eligible pair\n\n'
            'Mean over forecasts 2015, 2020, 2025 and seeds 42-44 (9 runs unless stated). Counts are totals over the three forecasts '
            '(426 real connections), averaged over seeds. Sorted by average precision. One-off trials (seed ensembles, case attributes) '
            'are in their own folders.\n\n' +
            fm.table(['Model', 'Average precision', 'ROC-AUC (all pairs)', 'ROC-AUC (historical negatives)', 'AP 1:1 random',
                      'AP 1:1 historical', 'Precision', 'Recall', 'F1', 'Correct', 'False alerts', 'Missed'], rows, FORMATS,
                     best=[None, 'max', 'max', 'max', 'max', 'max', 'max', 'max', 'max', 'max', 'min', 'min']) + '\n\n'
            'Bold = best value in the column (lower is better for false alerts and missed).\n')
    (fm.NEW / 'merger_benchmark.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
