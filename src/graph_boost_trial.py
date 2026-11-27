"""Broader all-graph any-pair trial: spectral graph embeddings, wider temporal networks,
pre-specified ensembles, and three-year pooled validation.

Every model is a graph or neural model; no tree or logistic model is used.

- Company activity: graph activity networks from ``src.pmp_activity`` (PMP or shared-weight
  message passing, chosen per forecast on the year before it, exactly as in
  ``src.temporal_graph_anypair``).
- Members (pair models, each trained on first-time and repeated pairs together):
    * Temporal Graph Neural Network, 7- and 10-year history, average-precision loss (as before).
    * The 7-year network with 64 hidden units and 40 epochs ("wide").
    * The 7-year network with spectral graph-embedding features ("spectral"), and its wide form.
    * Feature-only Neural Network controls with and without the spectral features.
  Spectral features come from a truncated SVD (rank 16) of the time-decayed company-company and
  company-sector matrix built only from cases before each cutoff. Only six basis-free pair
  quantities are used (two- and four-hop low-rank proximity, cosine, same dominant component,
  and the two companies' embedding norms), because SVD bases differ between cutoff years. They
  give first-time pairs a multi-hop proximity signal that common-neighbour counts lack.
- Ensembles: equal-weight means of member log-scores, fixed in advance as (a) all members and
  (b) the three members with the highest mean validation average precision.
- Validation: three years before each forecast (y-3, y-2, y-1), seed 42, each fitted only on
  earlier years. Decision thresholds maximise F1 pooled over the three validation years on a
  fixed 0.005-wide log-score grid. Selection uses pooled validation F1, ties broken by mean
  validation average precision; a second rule uses mean validation average precision.
- Test: seeds 42-44 for 2015, 2020 and 2025, every eligible pair scored, thresholds frozen.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, diags, hstack
from scipy.sparse.linalg import ArpackNoConvergence, svds
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from src import any_pair_loss_trial as apl, full_population as fp
from src.any_pair_loss_metrics import TASKS, evaluate_scores
from src.temporal_graph_anypair import GraphData, choose_activity
from src.v2_features import division

OUT = fp.ROOT / 'results/analysis/graph_boost'
YEARS, SEEDS = (2015, 2020, 2025), (42, 43, 44)
VALIDATION_YEARS = 3
RANK, DECAY = 16, 5.
SPECTRAL_DIM = 6
GRID = np.round(np.arange(-45., 0., .005), 3)[::-1].copy()
AP_SPEC = ('average_precision', 'activity', .5)
PAIRWISE_SPEC = ('pairwise', 'activity', 1.)
# name -> window, loss specification, hidden units, epochs, spectral features
MEMBERS = {
    'graph_7yr_ap': (7, AP_SPEC, 32, 24, False),
    'graph_10yr_ap': (10, AP_SPEC, 32, 24, False),
    'graph_7yr_ap_wide': (7, AP_SPEC, 64, 40, False),
    'graph_7yr_ap_spectral': (7, AP_SPEC, 32, 24, True),
    'graph_7yr_ap_spectral_wide': (7, AP_SPEC, 64, 40, True),
    'features_pairwise': (None, PAIRWISE_SPEC, 32, 24, False),
    'features_pairwise_spectral': (None, PAIRWISE_SPEC, 32, 24, True),
}
ENSEMBLES = ('ensemble_all', 'ensemble_top3')


def label(name, top3=None):
    if name == 'ensemble_all':
        return 'Ensemble of all seven graph and neural members'
    if name == 'ensemble_top3':
        return 'Ensemble of the three best validation members' + (f" ({', '.join(top3)})" if top3 else '')
    window, spec, hidden, epochs, spectral = MEMBERS[name]
    loss = 'average-precision loss' if spec[0] == 'average_precision' else 'pairwise ranking loss'
    extra = (', spectral graph embeddings' if spectral else '') + (f', {hidden} hidden units, {epochs} epochs'
                                                                  if hidden != 32 else '')
    if window is None:
        return f'Feature-only Neural Network, {loss}{extra}'
    return f'Temporal Graph Neural Network, {window}-year history, {loss}{extra}'


class FlexPairNet(apl.PairNet):
    def __init__(self, graph, hidden, inputs):
        super().__init__(graph=graph, hidden=hidden)
        self.pair = nn.Sequential(nn.Linear(inputs + (2 * hidden if graph else 0), hidden),
                                  nn.ReLU(), nn.Linear(hidden, 1))


class BoostData(GraphData):
    def __init__(self, base):
        super().__init__(base)
        self.spectral_cache = {}

    def spectral(self, year):
        """Rows U * sigma of a degree-normalised [company-company | company-division] SVD."""
        if year in self.spectral_cache:
            return self.spectral_cache[year]
        e = self.examples[year]
        n, index = e['n'], {c: i for i, c in enumerate(e['names'])}
        cutoff = pd.Timestamp(year, 1, 1)
        history = self.cases[self.cases.date < cutoff]
        rows, cols, weights, srows, scols, sweights, vocab = [], [], [], [], [], [], {}
        for companies, sectors, date in zip(history.companies, history.sectors, history.date):
            members = sorted({index[c] for c in companies if c in index})
            if not members:
                continue
            w = float(np.exp(-(cutoff - date).days / 365.25 / DECAY))
            for i in members:
                for j in members:
                    if i != j:
                        rows.append(i); cols.append(j); weights.append(w)
                for d in {division(s) for s in sectors}:
                    srows.append(i); scols.append(vocab.setdefault(d, len(vocab))); sweights.append(w)
        W = csr_matrix((weights, (rows, cols)), shape=(n, n))
        S = csr_matrix((sweights, (srows, scols)), shape=(n, max(1, len(vocab))))
        M = hstack([W, S]).tocsr()
        r = np.asarray(M.sum(1)).ravel()
        c = np.asarray(M.sum(0)).ravel()
        M = diags(1 / np.sqrt(np.maximum(r, 1e-9))) @ M @ diags(1 / np.sqrt(np.maximum(c, 1e-9)))
        try:
            u, s, _ = svds(M, k=RANK, random_state=0)
        except ArpackNoConvergence:
            # Rare with many repeated singular values of 1 (one per connected component);
            # fall back to a deterministic randomized SVD and say so in the log.
            from sklearn.utils.extmath import randomized_svd

            u, s, _ = randomized_svd(M, RANK, n_iter=20, random_state=0)
            print(f'spectral cutoff {year}: ARPACK did not converge; used randomized SVD', flush=True)
        order = np.argsort(s)[::-1]
        u, s = u[:, order], s[order]
        u *= np.sign(u.sum(0) + 1e-12)  # deterministic sign
        self.spectral_cache[year] = ((u * s).astype(np.float32), (s ** 2).astype(np.float32))
        return self.spectral_cache[year]

    def spectral_features(self, year, keys):
        """Basis-free pair proximities only: SVD bases are not comparable across cutoff years,
        so per-dimension products are never used as inputs."""
        U, s2 = self.spectral(year)
        n = self.examples[year]['n']
        a, b = keys // n, keys % n
        ua, ub = U[a], U[b]
        product = ua * ub
        signed_log = lambda x: np.sign(x) * np.log1p(np.abs(x) * n)
        norm = np.linalg.norm(U, axis=1)
        community = np.abs(U).argmax(1)
        two_hop = product.sum(1)
        return np.column_stack([
            signed_log(two_hop), signed_log((product * s2).sum(1)),
            two_hop / (norm[a] * norm[b] + 1e-9), (community[a] == community[b]) & (norm[a] > 0),
            np.log1p(np.minimum(norm[a], norm[b]) * np.sqrt(n)), np.log1p(np.maximum(norm[a], norm[b]) * np.sqrt(n)),
        ]).astype(np.float32)


class FeatureView:
    """What ``apl.make_rows`` needs, with optional spectral columns."""

    def __init__(self, data, spectral):
        self.data, self.spectral = data, spectral

    def year(self, year):
        return self.data.year(year)

    def features(self, e, v, store, logits, keys):
        x = self.data.features(e, v, store, logits, keys)
        return np.hstack([x, self.data.spectral_features(e['year'], keys)]) if self.spectral else x


def fit(data, name, years, seed):
    window, spec, hidden, epochs, spectral = MEMBERS[name]
    rows = apl.make_rows(FeatureView(data, spectral), years, seed, spec[1])
    graphs = {t: data.graphs(t, window) for t in rows} if window else None
    inputs = 44 + (SPECTRAL_DIM if spectral else 0)
    entry = apl.fit_neural(rows, spec, seed, epochs, graphs, hidden=hidden,
                           model_factory=lambda graph, width: FlexPairNet(graph, width, inputs))
    return entry, window, spectral


def scorer(data, year, members, ensembles, emit_members=True):
    """members: tag -> (entry, window, spectral); ensembles: tag -> list of member tags."""
    e, v, store, logits = data.year(year)
    logp = -np.logaddexp(0., -logits)
    states = {}
    with torch.no_grad():
        for tag, (entry, window, _) in members.items():
            if window:
                states[tag] = entry['model'].encoder(data.graphs(year, window))
    need_spectral = any(s for _, _, s in members.values())

    @torch.no_grad()
    def score(keys):
        a, b = keys // e['n'], keys % e['n']
        base = torch.from_numpy(data.features(e, v, store, logits, keys))
        full = torch.cat((base, torch.from_numpy(data.spectral_features(year, keys))), 1) if need_spectral else None
        ai, bi = torch.from_numpy(a), torch.from_numpy(b)
        activity = logp[a] + logp[b]
        member = {}
        for tag, (entry, _, spectral) in members.items():
            z = full if spectral else base
            raw = entry['model']((z - entry['mean']) / entry['scale'], ai, bi, states.get(tag))
            member[tag] = activity + F.logsigmoid(raw).numpy().astype(np.float64)
        out = dict(member) if emit_members else {}
        for tag, parts in ensembles.items():
            out[tag] = np.mean([member[p] for p in parts], axis=0)
        return out

    return score


def pooled_choice(curves_by_year, grid=GRID):
    """Per population: the grid threshold maximising F1 pooled over validation years."""
    result = {}
    for task in ('any',) + TASKS:
        tp = pred = 0
        positives = 0
        for curves in curves_by_year:
            c = curves[task]
            where = {level: i for i, level in enumerate(c['levels'])}
            idx = np.array([where[g] for g in grid])
            tp = tp + np.asarray(c['true_positive'])[idx]
            pred = pred + np.asarray(c['predicted_counts'])[idx]
            positives += c['positives']
        f1 = 2 * tp / (pred + positives)
        i = int(np.argmax(f1))
        result[task] = dict(threshold=float(grid[i]), f1=float(f1[i]), true_positive=int(tp[i]),
                            predicted_positive=int(pred[i]), positives=int(positives),
                            precision=float(tp[i] / pred[i]) if pred[i] else 0., recall=float(tp[i] / positives))
    return result


def run_year(data, year, smoke=False):
    folder = OUT / ('smoke' if smoke else str(year))
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log = lambda *a: print(year, *a, round(time.monotonic() - started), flush=True)
    activity, activity_scores = choose_activity(data, year - 1)
    log('activity source', activity, activity_scores)
    data.use_activity(activity, 42)
    validation_years = list(range(year - VALIDATION_YEARS, year))
    grid = {t: GRID for t in ('any',) + TASKS}
    fitted, member_curves, member_ap = {}, {n: [] for n in MEMBERS}, {n: [] for n in MEMBERS}
    for vy in validation_years:
        fitted[vy] = {n: fit(data, n, range(1998, vy), 42) for n in MEMBERS}
        log('validation fits', vy)
        curves, metrics = evaluate_scores(data.examples[vy], scorer(data, vy, fitted[vy], {}),
                                          additional_thresholds={n: grid for n in MEMBERS})
        for n in MEMBERS:
            member_curves[n].append(curves[n])
            member_ap[n].append({p: r['average_precision'] for p, r in metrics[n].items()})
        log('validation members scored', vy)
    mean_ap = {n: float(np.mean([a['any'] for a in member_ap[n]])) for n in MEMBERS}
    top3 = sorted(MEMBERS, key=mean_ap.get, reverse=True)[:3]
    ensembles = {'ensemble_all': list(MEMBERS), 'ensemble_top3': top3}
    curves_all, ap_all = dict(member_curves), dict(member_ap)
    for name in ENSEMBLES:
        curves_all[name], ap_all[name] = [], []
    for vy in validation_years:
        curves, metrics = evaluate_scores(data.examples[vy], scorer(data, vy, fitted[vy], ensembles, False),
                                          additional_thresholds={n: grid for n in ENSEMBLES})
        for n in ENSEMBLES:
            curves_all[n].append(curves[n])
            ap_all[n].append({p: r['average_precision'] for p, r in metrics[n].items()})
        log('validation ensembles scored', vy)
    del fitted
    configs = list(MEMBERS) + list(ENSEMBLES)
    choice = {n: pooled_choice(curves_all[n]) for n in configs}
    mean_any_ap = {n: float(np.mean([a['any'] for a in ap_all[n]])) for n in configs}
    f1_pick = max(configs, key=lambda n: (choice[n]['any']['f1'], mean_any_ap[n]))
    ap_pick = max(configs, key=mean_any_ap.get)
    thresholds = {n: {p: choice[n][p]['threshold'] for p in choice[n]} for n in configs}
    fp.atomic_json(folder / 'validation.json', dict(
        validation_years=validation_years, activity_source=activity, activity_validation_ap=activity_scores,
        selected_by_f1=f1_pick, selected_by_average_precision=ap_pick, ensembles=ensembles,
        pooled_validation=choice, validation_average_precision=ap_all, mean_validation_average_precision=mean_any_ap,
        thresholds=thresholds, grid=dict(start=float(GRID[-1]), stop=float(GRID[0]), step=.005),
        settings=dict(members={n: [m[0], list(m[1]), m[2], m[3], m[4]] for n, m in MEMBERS.items()},
                      rank=RANK, decay_years=DECAY), input_sha256=data.base.source_sha256))
    log('validation complete; F1 pick', f1_pick, 'AP pick', ap_pick, 'top3', top3)
    if smoke:
        return

    rows, curves_out, names = [], {}, {}
    for seed in SEEDS:
        data.use_activity(activity, seed)
        members = {}
        for name in MEMBERS:
            entry, window, spectral = fit(data, name, range(1998, year), seed)
            tag = f'{name}_seed{seed}'
            apl.save_neural(entry, folder / f'{tag}.pt')
            members[tag] = (entry, window, spectral)
            names[tag] = (name, seed)
        tagged = {f'{name}_seed{seed}': [f'{p}_seed{seed}' for p in parts] for name, parts in ensembles.items()}
        for name in ensembles:
            names[f'{name}_seed{seed}'] = (name, seed)
        log('test fits', seed)
        chosen = {t: thresholds[names[t][0]] for t in list(members) + list(tagged)}
        c, m = evaluate_scores(data.examples[year], scorer(data, year, members, tagged), chosen)
        curves_out.update(c)
        for tag, views in m.items():
            name, sd = names[tag]
            rows += [dict(model=label(name, top3), config=name, seed=sd, year=year, population=p, **r)
                     for p, r in views.items()]
        fp.atomic_json(folder / 'checkpoints.json', names)
        fp.atomic_json(folder / 'test.json', dict(rows=rows, joint_policy_rows=[], curves=curves_out))
        log('test seed complete', seed)
    log('test complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', type=int, nargs='+', choices=YEARS, default=YEARS)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--smoke', action='store_true', help='Quick check: 2 epochs, validation only')
    args = parser.parse_args()
    if args.smoke:
        global VALIDATION_YEARS
        VALIDATION_YEARS = 1
        for k, (w, s, h, _, sp) in list(MEMBERS.items()):
            MEMBERS[k] = (w, s, h, 2, sp)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        data = BoostData(apl.Data())
        for year in args.years:
            run_year(data, year, args.smoke)


if __name__ == '__main__':
    main()
