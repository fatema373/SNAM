"""Exact validation-frozen thresholds and test confusion counts for the product model, with exact pruning.

score(pair) = q_a + q_b + log sigmoid(raw_stage2). raw_stage2 <= UB (sum of each tree's largest leaf), so a pair can
reach a score >= tau only if q_a + q_b + log sigmoid(UB) >= tau; all other pairs are skipped without computing
features, which does not change any count. F1-optimal thresholds are searched over positive-score levels, expanding the
searched region until a rigorous bound shows no lower level can beat the best F1 found (F1 <= 2P / (count + P)).
"""
import json, pickle, time
import numpy as np, pandas as pd, lightgbm as lgb
from threadpoolctl import threadpool_limits
from src import full_population as fp, v3_activity as va, v2_features as vf
from src import v3_experiment as ve
from src.v2_experiment import OUT


def upper_bound(booster):
    df = booster.trees_to_dataframe()
    leaves = df[df.split_feature.isna()]
    return float(leaves.groupby('tree_index').value.max().sum())


def counts_above(e, v, logp, booster, tau, levels, ub):
    """Exact number of first-time candidates with score >= each level in `levels` (levels >= tau, descending)."""
    n = e['n']; counts = np.zeros(len(levels), dtype=np.int64); total = 0
    lsig_ub = -np.logaddexp(0, -ub)
    for keys in fp.candidate_batches(e, 'first_time'):
        total += len(keys)
        s0 = logp[keys // n] + logp[keys % n]
        sel = s0 + lsig_ub >= tau
        if not sel.any():
            continue
        k = keys[sel]
        raw = booster.predict(vf.features(e, v, k), raw_score=True, num_threads=2)
        s = logp[k // n] + logp[k % n] - np.logaddexp(0, -raw)
        counts += fp.count_at_levels(s, levels)
    assert total == fp.candidate_count(e, 'first_time')
    return counts


def positive_scores(e, v, logp, booster):
    pos = fp.positives(e, 'first_time'); n = e['n']
    raw = booster.predict(vf.features(e, v, pos), raw_score=True, num_threads=2)
    return pos, logp[pos // n] + logp[pos % n] - np.logaddexp(0, -raw)


def best_f1_threshold(e, v, logp, booster):
    pos, ps = positive_scores(e, v, logp, booster)
    ub = upper_bound(booster)
    levels_all = np.unique(ps)[::-1]
    P = len(ps)
    m = max(3, len(levels_all) // 8)
    while True:
        m = min(m, len(levels_all))
        levels = levels_all[:m]
        c = counts_above(e, v, logp, booster, levels[-1], levels, ub)
        tp = fp.count_at_levels(ps, levels)
        f1 = 2 * tp / (c + P)
        j = int(np.argmax(f1))
        bound = 2 * P / (c[-1] + P)
        if m == len(levels_all) or f1[j] >= bound:
            return dict(threshold=float(levels[j]), f1=float(f1[j]), predicted=int(c[j]), tp=int(tp[j]),
                        searched_levels=m, total_levels=len(levels_all))
        m = min(len(levels_all), m * 2)


def test_confusion(e, v, logp, booster, tau):
    pos, ps = positive_scores(e, v, logp, booster)
    levels = np.array([tau])
    c = counts_above(e, v, logp, booster, tau, levels, upper_bound(booster))
    total = fp.candidate_count(e, 'first_time')
    return fp.confusion_metrics(int((ps >= tau).sum()), int(c[0]), len(pos), total)


def run(Y, examples, extras, store):
    folder = OUT / f'first_time_v3_{Y}'
    frozen = json.loads((folder / 'selection_frozen.json').read_text())
    spec1, params2 = ve.STAGE1[frozen['stage1']], ve.STAGE2[frozen['stage2']]
    Vy = Y - 1
    # development-trained models (seed 42) -> validation threshold on the full validation-year population
    f1 = ve.fit_stage1(spec1, list(range(1996, Y - 1)), store, 42)
    logp_v = va.to_logp(f1(store[Vy][spec1['x']]))
    b_dev, _, _ = ve.fit_stage2(params2, list(range(1996, Y - 1)), examples, extras, store, 42)
    th = best_f1_threshold(examples[Vy], extras[Vy], logp_v, b_dev)
    rows = []
    for seed in ve.SEEDS:
        f1s = ve.fit_stage1(spec1, list(range(1996, Y)), store, seed)
        logp = va.to_logp(f1s(store[Y][spec1['x']]))
        b = lgb.Booster(model_file=str(folder / f'stage2_seed{seed}.txt'))
        row = test_confusion(examples[Y], extras[Y], logp, b, th['threshold'])
        row.update(forecast_year=Y, seed=seed, threshold=th['threshold'], validation_f1=th['f1'],
                   validation_predicted=th['predicted'], validation_tp=th['tp'])
        rows.append(row)
        print(Y, seed, {k: row[k] for k in ('true_positive', 'false_positive', 'precision', 'recall', 'f1')}, flush=True)
    pd.DataFrame(rows).to_csv(folder / 'threshold_metrics.csv', index=False)
    return rows


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--years', type=int, nargs='*', default=[2025, 2020, 2015])
    a = ap.parse_args()
    with threadpool_limits(limits=2):
        examples, extras, store = ve.load_all()
        allrows = []
        for Y in a.years:
            allrows += run(Y, examples, extras, store)
        pd.DataFrame(allrows).to_csv(OUT / 'first_time_v3_threshold_metrics.csv', index=False)
