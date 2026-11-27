"""Version-2 pair features. Every input uses only cases dated before 1 January of the target year.

Adds, on top of the eleven baseline features in literature_winners.pair_features:
  * company level: recent-1y / recent-5y activity, tenure, mean case size, share of appearances listed first
    in the case title (EC titles normally name the acquirer first -- a heuristic role proxy), distinct divisions,
    sector 'heat' (recent activity of the company's divisions);
  * pair level: Adamic-Adar, Resource Allocation, Jaccard, three-hop path count, 3-year common neighbours,
    division-profile cosine (all history / last 3 years), same dominant division, same leading name token.
"""
from collections import defaultdict
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from src import literature_winners as lw

RECENT = 3


def division(code):
    parts = str(code).split('.')
    return '.'.join(parts[:2])


def _upper_table(matrix, n):
    m = matrix.tocoo()
    keep = m.row < m.col
    keys = m.row[keep].astype(np.int64) * n + m.col[keep]
    order = np.argsort(keys)
    return keys[order], m.data[keep][order].astype(np.float64)


def build(cases, e):
    year, n, names = e['year'], e['n'], e['names']
    index = {c: i for i, c in enumerate(names)}
    cutoff = pd.Timestamp(year, 1, 1)
    h = cases[cases.date < cutoff].sort_values(['date', 'case_id'])
    div_vocab = sorted({division(s) for ss in h.sectors for s in ss})
    dix = {d: i for i, d in enumerate(div_vocab)}
    D = max(1, len(div_vocab))
    first_listed = np.zeros(n); size_sum = np.zeros(n)
    first_year = np.full(n, float(year)); r1 = np.zeros(n); r5 = np.zeros(n)
    prof_all = np.zeros((n, D), dtype=np.float32); prof_rec = np.zeros((n, D), dtype=np.float32)
    market_recent = np.zeros(D)
    recent_pairs = defaultdict(float)
    for row in h.itertuples():
        members = [index[c] for c in row.companies if c in index]
        if not members:
            continue
        uniq = sorted(set(members))
        divs = sorted({dix[division(s)] for s in row.sectors})
        age = (cutoff - row.date).days / 365.25
        for i in uniq:
            size_sum[i] += len(uniq)
            first_year[i] = min(first_year[i], row.date.year + (row.date.dayofyear - 1) / 366)
            if age <= 1: r1[i] += 1
            if age <= 5: r5[i] += 1
            for d in divs:
                prof_all[i, d] += 1
                if age <= RECENT: prof_rec[i, d] += 1
        first_listed[members[0]] += 1
        if age <= RECENT:
            for d in divs: market_recent[d] += 1
            for a, b in combinations(uniq, 2): recent_pairs[a * n + b] += 1
    total = np.maximum(e['totals'], 1)
    tenure = np.maximum(0., year - first_year)
    # Division-profile cosines and sector heat.
    def unit(p):
        norm = np.linalg.norm(p, axis=1, keepdims=True)
        return (p / np.maximum(norm, 1e-9)).astype(np.float32)
    unit_all, unit_rec = unit(prof_all), unit(prof_rec)
    share_all = prof_all / np.maximum(prof_all.sum(1, keepdims=True), 1)
    heat = share_all @ np.log1p(market_recent)
    top_div = np.where(prof_all.sum(1) > 0, prof_all.argmax(1), -1)
    # Leading name token (shared brand, e.g. SIEMENS / SIEMENS ENERGY).
    tokens = [nm.split()[0] if nm.split() else nm for nm in names]
    token_id = pd.factorize(pd.Series(tokens))[0].astype(np.int64)
    token_len_ok = np.array([len(t) >= 4 for t in tokens])
    # Graph-neighbourhood scores from history only.
    keys = e['linked']
    a, b = keys // n, keys % n
    A = csr_matrix((np.ones(2 * len(keys)), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    deg = np.asarray(A.sum(1)).ravel()
    inv_log = 1.0 / np.log(np.maximum(deg, 2.0))
    inv_deg = 1.0 / np.maximum(deg, 1.0)
    A2 = A @ A
    aa_k, aa_v = _upper_table(csr_matrix(A.multiply(inv_log[None, :])) @ A, n)
    ra_k, ra_v = _upper_table(csr_matrix(A.multiply(inv_deg[None, :])) @ A, n)
    a3_k, a3_v = _upper_table(A2 @ A, n)
    if len(recent_pairs):
        rk = np.fromiter(recent_pairs.keys(), dtype=np.int64)
        ra_, rb_ = rk // n, rk % n
        R = csr_matrix((np.ones(2 * len(rk)), (np.r_[ra_, rb_], np.r_[rb_, ra_])), shape=(n, n))
        rc_k, rc_v = _upper_table(R @ R, n)
    else:
        rc_k, rc_v = np.empty(0, dtype=np.int64), np.empty(0)
    return dict(
        company=dict(r1=r1, r5=r5, tenure=tenure, size=size_sum / total, acquirer_share=first_listed / total,
                     n_div=(prof_all > 0).sum(1).astype(float), heat=heat),
        unit_all=unit_all, unit_rec=unit_rec, top_div=top_div, token_id=token_id, token_ok=token_len_ok,
        deg=deg, tables=dict(aa=(aa_k, aa_v), ra=(ra_k, ra_v), a3=(a3_k, a3_v), rc=(rc_k, rc_v)))


EXTRA_NAMES = (['r1_min', 'r1_max', 'r5_min', 'r5_max', 'tenure_min', 'tenure_max', 'size_min', 'size_max',
                'acq_min', 'acq_max', 'ndiv_min', 'ndiv_max', 'heat_min', 'heat_max',
                'aa', 'ra', 'jaccard', 'a3', 'cn_recent', 'cos_all', 'cos_recent', 'same_top_div', 'same_token'])
BASE_NAMES = ['totals_min', 'totals_max', 'recent_min', 'recent_max', 'degree_min', 'degree_max',
              'recency_min', 'recency_max', 'cn', 'pair_freq', 'pair_recency']
ALL_NAMES = BASE_NAMES + EXTRA_NAMES


def features(e, v, keys):
    """34 columns: eleven baseline features followed by the version-2 additions."""
    base = lw.pair_features(e, keys)
    n = e['n']
    a, b = keys // n, keys % n
    cols = []
    for field, transform in [('r1', np.log1p), ('r5', np.log1p), ('tenure', np.log1p), ('size', lambda z: z),
                             ('acquirer_share', lambda z: z), ('n_div', np.log1p), ('heat', lambda z: z)]:
        x, y = transform(v['company'][field][a]), transform(v['company'][field][b])
        cols += [np.minimum(x, y), np.maximum(x, y)]
    aa = lw.lookup(*v['tables']['aa'], keys)
    ra = lw.lookup(*v['tables']['ra'], keys)
    a3 = lw.lookup(*v['tables']['a3'], keys)
    cn = lw.lookup(e['cnkeys'], e['cnvalues'], keys)
    deg = v['deg']
    jac = cn / np.maximum(deg[a] + deg[b] - cn, 1.0)
    cols += [aa, ra, jac, np.log1p(a3), np.log1p(lw.lookup(*v['tables']['rc'], keys))]
    cols.append((v['unit_all'][a] * v['unit_all'][b]).sum(1))
    cols.append((v['unit_rec'][a] * v['unit_rec'][b]).sum(1))
    cols.append(((v['top_div'][a] == v['top_div'][b]) & (v['top_div'][a] >= 0)).astype(float))
    cols.append(((v['token_id'][a] == v['token_id'][b]) & v['token_ok'][a]).astype(float))
    return np.column_stack([base] + [np.asarray(c, dtype=np.float64) for c in cols]).astype(np.float32)
