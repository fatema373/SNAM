"""Factorized first-time model: P(pair) ~ P(A active) * P(B active), activity learned on all company-years.

Stage 1 (company activity): for forecast year Y, learn from every known company in every year t < Y (features use
only cases before t, label = appears in a case during t). Rolling: the model for year Y never sees labels >= Y.
Stage 2 (pair score): log p_A + log p_B, evaluated on the FULL first-time population exactly. Because the score is
additive, exact counts above each threshold come from sorted arrays (no pair enumeration, no sampling).
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src import full_population as fp

Q = 2 ** 22  # fixed-point scale so tied scores are exactly tied


def company_matrix(e, v):
    c = v['company']
    cols = [np.log1p(e['totals']), np.log1p(e['recent']), np.log1p(e['degree']), np.minimum(e['recency'], 40.),
            np.log1p(c['r1']), np.log1p(c['r5']), c['tenure'], c['size'], c['acquirer_share'],
            np.log1p(c['n_div']), c['heat']]
    return np.column_stack(cols).astype(np.float32)


def active_labels(cases, e):
    year, index = e['year'], {c: i for i, c in enumerate(e['names'])}
    t = cases[(cases.date >= pd.Timestamp(year, 1, 1)) & (cases.date < pd.Timestamp(year + 1, 1, 1))]
    y = np.zeros(e['n'])
    for cs in t.companies:
        for c in cs:
            if c in index: y[index[c]] = 1
    return y


def fit_activity(train_years, store, kind, seed=0):
    X = np.vstack([store[y]['X'] for y in train_years]); y = np.concatenate([store[y]['y'] for y in train_years])
    if kind == 'logistic':
        m = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=2000)); m.fit(X, y)
        return lambda Z: m.decision_function(Z)
    m = lgb.LGBMClassifier(n_estimators=250, learning_rate=.05, num_leaves=15, min_child_samples=100,
                           subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=5.,
                           random_state=seed, n_jobs=1, verbose=-1).fit(X, y)
    return lambda Z: m.predict(Z, raw_score=True)


def to_logp(raw):
    # log of calibrated-ish probability: log sigmoid(raw)
    return -np.logaddexp(0, -raw)


def additive_ap(logp, e, task_positive_keys, linked):
    """Exact full-population AP of score(i,j)=q_i+q_j over all unordered non-linked pairs."""
    n = len(logp)
    q = np.round(logp * Q).astype(np.int64)
    s = np.sort(q)
    a, b = task_positive_keys // n, task_positive_keys % n
    pos_scores = q[a] + q[b]
    levels = np.unique(pos_scores)[::-1]
    la, lb = linked // n, linked % n
    linked_scores = np.sort(q[la] + q[lb])
    counts = []
    for tau in levels:
        c_all = (n - np.searchsorted(s, tau - q, side='left')).sum()
        c_all -= int((2 * q >= tau).sum())  # remove i == j
        c_all //= 2
        c_link = len(linked_scores) - np.searchsorted(linked_scores, tau, side='left')
        counts.append(int(c_all - c_link))
    counts = np.array(counts, dtype=np.int64)
    total = n * (n - 1) // 2 - len(linked)
    curve = fp.ranking_curve(pos_scores.astype(np.float64), levels.astype(np.float64), counts, total)
    return curve['average_precision'], curve, total


SECTIONS = list('ABCDEFGHIJKLMNOPQRSTU')


def rich_company_features(cases, e):
    """Leakage-free company descriptors at the 1 January cutoff of e['year'] (history strictly earlier)."""
    from scipy.sparse import csr_matrix
    year, n = e['year'], e['n']
    idx = {c: i for i, c in enumerate(e['names'])}
    cutoff = pd.Timestamp(year, 1, 1)
    h = cases[cases.date < cutoff].sort_values(['date', 'case_id'])
    windows = (1, 2, 3, 5, 10)
    cnt = np.zeros((len(windows), n)); total = np.zeros(n); last_age = np.full(n, 40.); first_age = np.zeros(n)
    acq = np.zeros(n); acq3 = np.zeros(n); size_sum = np.zeros(n); big = np.zeros(n); heavy = np.zeros(n)
    simple = np.zeros(n); gap_sum = np.zeros(n); gap_n = np.zeros(n); last_t = np.full(n, np.nan)
    sec = np.zeros((n, len(SECTIONS))); sec_recent = np.zeros((n, len(SECTIONS)))
    market_recent = np.zeros(len(SECTIONS))
    for row in h.itertuples():
        members = [idx[c] for c in row.companies if c in idx]
        if not members:
            continue
        age = (cutoff - row.date).days / 365.25
        letters = sorted({str(s)[0] for s in row.sectors if str(s)[:1] in SECTIONS})
        li = [SECTIONS.index(x) for x in letters]
        if age <= 3:
            for j in li: market_recent[j] += 1
        uniq = sorted(set(members))
        for i in uniq:
            total[i] += 1
            for w, W in enumerate(windows):
                if age <= W: cnt[w, i] += 1
            last_age[i] = min(last_age[i], age); first_age[i] = max(first_age[i], age)
            size_sum[i] += len(uniq); big[i] += len(uniq) >= 3
            heavy[i] += bool(row.phase2) or bool(row.remedies)
            simple[i] += str(row.simplified).lower() == 'true'
            if not np.isnan(last_t[i]):
                gap_sum[i] += last_t[i] - age; gap_n[i] += 1
            last_t[i] = age
            for j in li:
                sec[i, j] += 1
                if age <= 3: sec_recent[i, j] += 1
        acq[members[0]] += 1
        if age <= 3: acq3[members[0]] += 1
    t = np.maximum(total, 1)
    share = sec / np.maximum(sec.sum(1, keepdims=True), 1)
    share_r = sec_recent / np.maximum(sec_recent.sum(1, keepdims=True), 1)
    heat = share @ np.log1p(market_recent)
    keys = e['linked']; a, b = keys // n, keys % n
    A = csr_matrix((np.ones(2 * len(keys)), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    nb_recent = np.asarray(A @ cnt[2]).ravel(); nb_total = np.asarray(A @ total).ravel()
    deg = np.asarray(A.sum(1)).ravel()
    cols = [np.log1p(cnt[w]) for w in range(len(windows))] + [
        np.log1p(total), np.minimum(last_age, 40.), first_age, gap_sum / np.maximum(gap_n, 1),
        acq / t, acq3 / np.maximum(cnt[2], 1), size_sum / t, big / t, heavy / t, simple / t,
        np.log1p(deg), np.log1p(nb_recent), np.log1p(nb_total), heat, share_r @ np.log1p(market_recent),
        (cnt[0] + 1) / (cnt[3] + 1)]
    return np.column_stack(cols + [share[:, j] for j in range(len(SECTIONS))]).astype(np.float32)
