"""Re-express saved full-population results on the literature's evaluation scale.

Papers (TGN, DyGFormer, Poursafaei et al.) sample one negative pair per positive and report
ROC-AUC and average precision (random score = 0.5). We recover, from the saved full-population
curves, how many true negatives outrank each positive, then:
  * ROC-AUC (exact over all negatives; equals the expected 1:1 random-negative ROC-AUC);
  * 1:1 random-negative AP (Monte Carlo: draw one random negative per positive, 500 draws);
  * historical-negative ROC-AUC and AP (negatives drawn only from previously linked pairs that do
    not link in the test year, as in Poursafaei et al. 2022) - rolling-origin models only.
No model is retrained; inputs are the saved curves and rank files.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/analysis/literature_scale'
RNG = np.random.default_rng(0)
DRAWS = 500


def ranks_from_curve(curve):
    """Negatives scoring above each positive (ties split half), from a cumulative curve."""
    pred = np.asarray(curve['predicted_counts'], float)
    tp = np.asarray(curve['true_positive'], float)
    neg = pred - tp
    n_neg = curve['total'] - curve['positives']
    ranks, prev_tp, prev_neg = [], 0., 0.
    for k in range(len(tp)):
        new = int(round(tp[k] - prev_tp))
        if new > 0:
            ranks += [prev_neg + .5 * (neg[k] - prev_neg)] * new
        prev_tp, prev_neg = tp[k], neg[k]
    missing = curve['positives'] - len(ranks)
    ranks += [prev_neg + .5 * (n_neg - prev_neg)] * missing  # below the last stored level
    return np.asarray(ranks), n_neg


def sampled_ap(pos_quantile, draws=DRAWS):
    """AP with one random negative per positive. pos_quantile = share of negatives above each positive."""
    p = len(pos_quantile)
    out = []
    for _ in range(draws):
        negq = RNG.random(p)  # a random negative sits at a uniform quantile of the negative ranking
        # a negative at quantile q is above a positive with quantile r when q < r
        scores = np.r_[-pos_quantile, -negq]
        labels = np.r_[np.ones(p), np.zeros(p)]
        order = np.argsort(-scores, kind='stable')
        hits = labels[order]
        cum = np.cumsum(hits)
        out.append((cum[hits == 1] / (np.flatnonzero(hits) + 1)).mean())
    return float(np.mean(out))


def literature_metrics(ranks, n_neg):
    q = ranks / n_neg
    return dict(roc_auc=float(1 - q.mean()), ap_1to1_random=sampled_ap(q))


def historical(npz, offset):
    """All positives against previously linked pairs that do not link (historical negatives)."""
    z = np.load(npz)
    rep = z['repeat_scores'] + offset
    pos_rep = z['repeat_positive'] + offset
    # repeat negatives = repeat candidates minus repeat positives (remove one copy per positive score)
    neg = np.sort(rep)
    for s in pos_rep:
        i = np.searchsorted(neg, s)
        if i < len(neg) and np.isclose(neg[i], s):
            neg = np.delete(neg, i)
    pos = np.r_[z['first_positive'], pos_rep]
    above = len(neg) - np.searchsorted(neg, pos, 'right')
    ties = np.searchsorted(neg, pos, 'right') - np.searchsorted(neg, pos, 'left')
    q = (above + .5 * ties) / len(neg)
    return dict(hist_roc_auc=float(1 - q.mean()), hist_ap_1to1=sampled_ap(q))


def rolling_rows():
    rows = []
    names = dict(eb_inf='Memory baseline: ever linked (EdgeBank)', eb_win3='Memory baseline: linked within 3 years (EdgeBank window)',
                 eb_recent='Memory baseline: recency of last link', eb_freq='Memory baseline: number of earlier joint cases',
                 logistic='Joint Logistic Regression', feature='Joint Feature-only Neural Network',
                 temporal='Joint Temporal Graph Neural Network - one output',
                 temporal_two='Shared Temporal Graph Neural Network - two outputs')
    for path in sorted((ROOT / 'results/analysis/rolling_origin/base').glob('forecast_*/test_*.json')):
        if '.training' in path.name:
            continue
        kind, seed = path.stem.replace('test_', '').rsplit('_seed', 1)
        d = json.loads(path.read_text())
        year = int(path.parent.name.split('_')[1])
        ranks, n_neg = ranks_from_curve(d['curves']['combined'])
        row = dict(source='rolling_origin/base', model=names[kind], year=year, seed=int(seed), positives=len(ranks),
                   full_population_ap=d['curves']['combined']['average_precision'], **literature_metrics(ranks, n_neg))
        row.update(historical(path.with_suffix('.rank_counts.npz'), d['repeat_offset']))
        rows.append(row)
    return rows


def partner_rows():
    rows = []
    names = {'graph_10yr_spectral_raw': 'Partner-Choice Temporal Graph Neural Network, 10-year, spectral (best saved)',
             'features_spectral_raw': 'Feature-only partner-choice network, spectral (matched control)',
             'ensemble_partner': 'Ensemble of eight partner-choice configurations'}
    for year in [2015, 2020, 2025]:
        d = json.loads((ROOT / f'results/analysis/partner_plus/{year}/test.json').read_text())
        for key, curves in d['curves'].items():
            config, seed = key.rsplit('_seed', 1)
            if config not in names:
                continue
            ranks, n_neg = ranks_from_curve(curves['any'])
            rows.append(dict(source='partner_plus', model=names[config], year=year, seed=int(seed), positives=len(ranks),
                             full_population_ap=curves['any']['average_precision'], **literature_metrics(ranks, n_neg)))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rolling_rows() + partner_rows())
    frame.to_csv(OUT / 'per_year_seed.csv', index=False)
    cols = ['full_population_ap', 'roc_auc', 'ap_1to1_random', 'hist_roc_auc', 'hist_ap_1to1']
    for label, sub in [('all_rolling_origins_2010_2025', frame[frame.source == 'rolling_origin/base']),
                       ('matched_2015_2020_2025', frame[frame.year.isin([2015, 2020, 2025])])]:
        s = sub.groupby(['source', 'model'])[cols].mean().round(4).sort_values('roc_auc', ascending=False)
        s.to_csv(OUT / f'summary_{label}.csv')
        print('\n==', label); print(s.to_string())


if __name__ == '__main__':
    main()
