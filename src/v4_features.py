"""Version-4 company and pair features (history strictly before each cutoff).
Company: name-token indicators (vocabulary from names known at the cutoff), fund/asset type flags,
parent-brand aggregates (activity summed over names sharing a leading brand token).
Pair: fund/asset type combinations, brand-pair previously linked, section-pair affinity (blockmodel log-odds)."""
import re
from collections import Counter, defaultdict
import numpy as np, pandas as pd

SPLIT = r'[\s\-\.,/()&]+'
STOP = {'THE', 'GROUP', 'HOLDING', 'HOLDINGS', 'INTERNATIONAL', 'CAPITAL', 'PARTNERS', 'FUND', 'INVESTMENT',
        'INVESTMENTS', 'COMPANY', 'DE', 'LA', 'AND', 'OF', 'ET', 'EUROPE', 'EUROPEAN', 'GLOBAL', 'INDUSTRIES',
        'SERVICES', 'MANAGEMENT', 'PRIVATE', 'EQUITY', 'GROUPE', 'NEW', 'SA', 'AG'}
FUND = {'PARTNERS', 'CAPITAL', 'FUND', 'FUNDS', 'INVESTMENT', 'INVESTMENTS', 'EQUITY', 'INFRASTRUCTURE', 'PENSION',
        'VENTURES', 'INVESTORS', 'ADVISORS', 'ASSET', 'PRIVATE'}
ASSET = {'PROJECT', 'ASSETS', 'BUSINESS', 'PORTFOLIO', 'PLANT', 'SITE', 'PROPERTIES', 'PROPERTY', 'STATION',
         'ROAD', 'DIVISION', 'ACTIVITIES', 'JV', 'JOINT', 'VENTURE', 'NEWCO'}
SECTIONS = list('ABCDEFGHIJKLMNOPQRSTU')


def tokens(nm):
    return [t for t in re.split(SPLIT, nm) if len(t) >= 2]


def brand(nm):
    t = [w for w in tokens(nm) if w not in STOP]
    return t[0] if t else nm


def company_extra(cases, e, vocab_size=150):
    names, n = e['names'], e['n']
    toks = [set(tokens(x)) for x in names]
    cnt = Counter(t for ts in toks for t in ts)
    vocab = [t for t, c in cnt.most_common() if c >= 20][:vocab_size]
    tok_mat = np.zeros((n, len(vocab)), dtype=np.float32)
    vi = {t: i for i, t in enumerate(vocab)}
    for i, ts in enumerate(toks):
        for t in ts:
            if t in vi: tok_mat[i, vi[t]] = 1
    is_fund = np.array([len(ts & FUND) > 0 for ts in toks], dtype=np.float32)
    is_asset = np.array([len(ts & ASSET) > 0 for ts in toks], dtype=np.float32)
    br = [brand(x) for x in names]
    bid = pd.factorize(pd.Series(br))[0]
    nb = bid.max() + 1
    b_tot = np.bincount(bid, weights=e['totals'], minlength=nb)
    b_rec = np.bincount(bid, weights=e['recent'], minlength=nb)
    b_names = np.bincount(bid, minlength=nb)
    brand_feats = np.column_stack([np.log1p(b_tot[bid]), np.log1p(b_rec[bid]), np.log1p(b_names[bid]),
                                   np.log1p(b_tot[bid] - e['totals']), np.log1p(b_rec[bid] - e['recent'])])
    return dict(tok=tok_mat, vocab=vocab, fund=is_fund, asset=is_asset, brand_id=bid, brand=brand_feats)


def section_profile(cases, e):
    idx = {c: i for i, c in enumerate(e['names'])}
    h = cases[cases.date < pd.Timestamp(e['year'], 1, 1)]
    P = np.zeros((e['n'], len(SECTIONS)), dtype=np.float32)
    for row in h.itertuples():
        letters = {str(s)[0] for s in row.sectors if str(s)[:1] in SECTIONS}
        for c in set(row.companies):
            if c in idx:
                for L in letters: P[idx[c], SECTIONS.index(L)] += 1
    return P / np.maximum(P.sum(1, keepdims=True), 1)


def section_affinity(P, linked, n):
    a, b = linked // n, linked % n
    N = P[a].T @ P[b]; N = N + N.T
    m = P.sum(0); E = np.outer(m, m); E = E / E.sum() * N.sum()
    return np.log((N + 1) / (E + 1)).astype(np.float32)


def pair_extra(e, cx, P, aff, linked_brand_pairs, keys):
    n = e['n']; a, b = keys // n, keys % n
    fa, fb, sa, sb = cx['fund'][a], cx['fund'][b], cx['asset'][a], cx['asset'][b]
    ba, bb = cx['brand_id'][a], cx['brand_id'][b]
    lo, hi = np.minimum(ba, bb).astype(np.int64), np.maximum(ba, bb).astype(np.int64)
    bkey = lo * (cx['brand_id'].max() + 1) + hi
    blink = np.isin(bkey, linked_brand_pairs).astype(np.float32)
    affs = ((P[a] @ aff) * P[b]).sum(1)
    return np.column_stack([fa + fb, fa * fb, sa + sb, np.maximum(fa * sb, fb * sa), blink, affs,
                            (ba == bb).astype(np.float32)]).astype(np.float32)


def linked_brands(e, cx):
    n = e['n']; a, b = e['linked'] // n, e['linked'] % n
    ba, bb = cx['brand_id'][a], cx['brand_id'][b]
    lo, hi = np.minimum(ba, bb).astype(np.int64), np.maximum(ba, bb).astype(np.int64)
    k = lo * (cx['brand_id'].max() + 1) + hi
    return np.unique(k[lo != hi])
