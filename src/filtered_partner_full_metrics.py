"""Full metric tables (not only average precision) for the revised model against earlier 20-feature models."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / 'results/analysis/filtered_partner_trial'
OLD = ROOT / 'results/analysis/quantum_partner_choice_20_three_forecasts'
ATTRIBUTES = ROOT / 'results/analysis/case_attributes'
YEARS, SEEDS = (2015, 2020, 2025), (42, 43, 44)
MODELS = ['Revised classical (multi-company cases, no partner-tendency head)', 'Earlier classical',
          'Feature-only control']
WITH_ATTRIBUTES = 'Revised classical + case attributes'
QUANTUM = 'Quantum Partner-Choice (six simulated qubits)'
FINAL = 'Selected classical model (10-year history window)'
QUANTUM_NEW = 'Quantum Partner-Choice, retried with the improvements'
PUBLICATION = ROOT / 'results/analysis'


def load(model, year, seed):
    """Return the test metrics (all eligible pairs) for one run."""
    if model == FINAL:
        return json.load(open(PUBLICATION / 'publication_final' / f'final_w10_{year}_seed{seed}.json'))['test']
    if model == QUANTUM_NEW:
        return json.load(open(PUBLICATION / 'publication_quantum' / f'quantum_w10_{year}_seed{seed}.json'))['test']
    if model == QUANTUM:
        return json.load(open(OLD / str(year) / f'quantum_seed{seed}.json'))['test']
    if model == WITH_ATTRIBUTES:
        return json.load(open(ATTRIBUTES / str(year) / f'filtered_seed{seed}.json'))['test']
    if model == MODELS[0]:
        return json.load(open(NEW / str(year) / f'filtered_seed{seed}.json'))['test']
    if model == MODELS[1]:
        return json.load(open(OLD / str(year) / f'classical_seed{seed}.json'))['test']
    base = json.load(open(OLD / str(year) / 'baselines' / f'baselines_seed{seed}.json'))
    return base['test']['control_h05']


def rate(num, den):
    return num / den if den else 0.


def pooled(runs):
    tp, fp, fn = (sum(r[k] for r in runs) for k in ('true_positive', 'false_positive', 'false_negative'))
    p, r = rate(tp, tp + fp), rate(tp, tp + fn)
    return p, r, (2 * p * r / (p + r) if p + r else 0.), tp, fp, fn


def seed_mean(model, getter):
    return float(np.mean([getter([load(model, y, s) for y in YEARS]) for s in SEEDS]))


def full_row(model):
    def metric(key):
        return seed_mean(model, lambda runs: np.mean([r[key] for r in runs]))
    def counts(i):
        return seed_mean(model, lambda runs: pooled(runs)[i])
    return [model, metric('average_precision'), metric('roc_auc'), metric('hist_roc_auc'),
            metric('ap_1to1_random'), metric('hist_ap_1to1'), counts(0), counts(1), counts(2),
            counts(3), counts(4), counts(5)]


def per_year(model):
    rows = []
    for y in YEARS:
        runs = [load(model, y, s) for s in SEEDS]
        mean = lambda k: float(np.mean([r[k] for r in runs]))
        rows.append([y, mean('average_precision'), mean('roc_auc'), mean('hist_roc_auc'), mean('precision'),
                     mean('recall'), mean('f1'), mean('true_positive'), mean('false_positive'), mean('false_negative')])
    return rows


def table(header, rows, formats, best=None):
    """Markdown table. ``best`` gives 'max', 'min' or None per column; the best value of each such column is bolded."""
    winners = {}
    for i, direction in enumerate(best or []):
        if direction and i:
            values = [r[i] for r in rows]
            winners[i] = max(values) if direction == 'max' else min(values)
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] + ['---:'] * (len(header) - 1)) + '|']
    for row in rows:
        cells = []
        for i, (f, v) in enumerate(zip(formats, row)):
            text = f.format(v)
            cells.append(f'**{text}**' if i in winners and v == winners[i] else text)
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def main():
    parts = ['## 1. All eligible pairs, mean over seeds 42-44 (alert counts pooled over the three forecasts, 426 real connections)', '',
             table(['Model', 'Average precision', 'ROC-AUC (all pairs)', 'ROC-AUC (historical negatives)', 'AP 1:1 random',
                    'AP 1:1 historical', 'Precision', 'Recall', 'F1', 'Correct', 'False alerts', 'Missed'],
                   [full_row(m) for m in MODELS],
                   ['{}', '{:.5f}', '{:.3f}', '{:.3f}', '{:.3f}', '{:.3f}', '{:.2%}', '{:.2%}', '{:.4f}', '{:.1f}', '{:.1f}', '{:.1f}'])]
    parts += ['', '## 2. By forecast year, mean over seeds (counts per forecast)']
    for model in MODELS:
        parts += ['', f'**{model}**', '',
                  table(['Forecast', 'Average precision', 'ROC-AUC', 'ROC-AUC (hist. neg.)', 'Precision', 'Recall', 'F1', 'Correct', 'False alerts', 'Missed'],
                        per_year(model), ['{}', '{:.5f}', '{:.3f}', '{:.3f}', '{:.2%}', '{:.2%}', '{:.4f}', '{:.1f}', '{:.1f}', '{:.1f}'])]
    text = '\n'.join(parts) + '\n'
    (NEW / 'full_metrics.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
