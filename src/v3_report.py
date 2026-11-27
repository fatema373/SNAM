"""Assemble the version-2/3 comparison tables and chart from saved result files."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.v2_experiment import OUT

# Earlier published full-population results (results/analysis/full_population/README.md, 31 Oct 2026), per forecast year.
BASE = {'Baseline: Logistic Regression (11 features)': {2015: .000102, 2020: .000118, 2025: .000128},
        'Baseline: Temporal Graph Neural Network': {2015: .000041, 2020: .000102, 2025: .000059},
        'Baseline: Feature-only Neural Network': {2015: .000046, 2020: .000083, 2025: .000055}}
rows = {}
for k, v in BASE.items():
    rows[k] = v
v3 = pd.read_csv(OUT / 'first_time_v3_results.csv')
for m, label in [('Activity-only factorized (no pair information)', 'NEW: activity-only (P(A active) x P(B active))'),
                 ('Activity x pairing product', 'NEW: activity x pairing product')]:
    rows[label] = v3[v3.model == m].groupby('forecast_year').average_precision.mean().to_dict()
v2 = {}
for y in (2020, 2025):
    d = pd.DataFrame(json.load(open(OUT / f'first_time_{y}/test_rows.json')))
    for m, g in d.groupby('model'):
        v2.setdefault(m, {})[y] = g.average_precision.mean()
for m in ('Logistic Regression, 34 version-2 features', 'Boosted Trees, 11 baseline features', 'Boosted Trees, 34 version-2 features'):
    rows[f'Control: {m}'] = v2[m]
tab = pd.DataFrame(rows).T[[2015, 2020, 2025]]
tab['mean (years available)'] = tab.mean(axis=1, skipna=True)
base = tab.loc['Baseline: Logistic Regression (11 features)']
tab['x baseline LR (mean)'] = tab['mean (years available)'] / base['mean (years available)']
tab.to_csv(OUT / 'first_time_comparison.csv')
print(tab.round(6).to_string())
# thresholds
th = pd.concat([pd.read_csv(OUT / f'first_time_v3_{y}/threshold_metrics.csv') for y in (2015, 2020, 2025)])
g = th.groupby('seed')[['true_positive', 'false_positive', 'false_negative']].sum()
g['precision'] = g.true_positive / (g.true_positive + g.false_positive); g['recall'] = g.true_positive / (g.true_positive + g.false_negative)
g['f1'] = 2 * g.true_positive / (2 * g.true_positive + g.false_positive + g.false_negative)
print(g.round(5)); g.to_csv(OUT / 'first_time_v3_pooled_threshold_metrics.csv'); print(g.mean().round(5))
print(th.groupby('forecast_year')[['true_positive', 'false_positive', 'precision', 'recall', 'f1']].mean().round(4))
# chart
fig, ax = plt.subplots(figsize=(8, 4.2))
labels = list(tab.index)
order = [0, 1, 2, 5, 6, 3, 4] if len(labels) >= 7 else range(len(labels))
means = tab['mean (years available)'].values
colors = ['#9aa5b1'] * 3 + ['#e07a1f', '#1f6feb'] + ['#c8cdd3'] * 3
ax.barh(range(len(labels)), means, color=colors[:len(labels)])
ax.set_yticks(range(len(labels))); ax.set_yticklabels([l[:52] for l in labels], fontsize=8)
ax.invert_yaxis(); ax.set_xscale('log'); ax.set_xlabel('Full-population average precision, first-time pairs (log scale)')
ax.set_title('First-time pairs: exact average precision over every eligible pair')
plt.tight_layout(); plt.savefig(OUT / 'first_time_comparison.png', dpi=150)
