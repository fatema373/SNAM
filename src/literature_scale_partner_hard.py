"""Hard-test (historical-negative) metrics for saved partner-choice runs, from their saved curves.

All three saved curves (first_time, repeat, any) share one score scale and store the cumulative candidate
count at every positive's score. For a positive with score s:
  repeat candidates >= s = repeat_curve(s) if s is a repeat-positive level, else any_curve(s) - first_curve(s).
Subtracting repeat positives >= s gives the historical negatives that outrank it.
"""
import json
import numpy as np
import pandas as pd
from src.literature_scale import ROOT, OUT, sampled_ap

NAMES = {'graph_10yr_spectral_raw': 'Partner-Choice Temporal Graph Neural Network, 10-year, spectral (best saved)',
         'graph_10yr_raw': 'Partner-Choice Temporal Graph Neural Network, 10-year',
         'features_spectral_raw': 'Feature-only partner-choice network, spectral (control)',
         'ensemble_partner': 'Ensemble of eight partner-choice configurations',
         'temporal_7yr_ap': 'Temporal Graph Neural Network pair model, 7-year'}


def level_map(curve):
    return {round(l, 9): (p, t) for l, p, t in zip(curve['levels'], curve['predicted_counts'], curve['true_positive'])}


def positive_scores(curve):
    tp, out, prev = curve['true_positive'], [], 0
    for l, t in zip(curve['levels'], tp):
        out += [l] * (t - prev); prev = t
    return np.array(out)


rows = []
for year in [2015, 2020, 2025]:
    d = json.loads((ROOT / f'results/analysis/partner_plus/{year}/test.json').read_text())
    for key, c in d['curves'].items():
        config, seed = key.rsplit('_seed', 1)
        if config not in NAMES:
            continue
        fm, rm, am = level_map(c['first_time']), level_map(c['repeat']), level_map(c['any'])
        rep_pos = np.sort(positive_scores(c['repeat']))
        first_pos = positive_scores(c['first_time'])
        n_rep_neg = c['repeat']['total'] - c['repeat']['positives']
        q = []
        for s in np.r_[first_pos, rep_pos]:
            k = round(s, 9)
            rep_ge = rm[k][0] if k in rm else am[k][0] - fm[k][0]
            rep_pos_ge = len(rep_pos) - np.searchsorted(rep_pos, s, 'left')
            q.append(max(rep_ge - rep_pos_ge, 0) / n_rep_neg)
        q = np.array(q)
        rows.append(dict(model=NAMES[config], year=year, seed=int(seed), hist_roc_auc=1 - q.mean(), hist_ap_1to1=sampled_ap(q),
                         first_time_hist_roc=1 - q[:len(first_pos)].mean(), repeat_hist_roc=1 - q[len(first_pos):].mean()))
f = pd.DataFrame(rows)
f.to_csv(OUT / 'partner_hard_test_per_year_seed.csv', index=False)
print(f.groupby('model')[['hist_roc_auc', 'hist_ap_1to1', 'first_time_hist_roc', 'repeat_hist_roc']].mean().round(3).to_string())
print(f.groupby(['model', 'year']).hist_roc_auc.mean().unstack().round(3).to_string())
