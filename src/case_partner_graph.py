"""Case-level partner-choice graph model for any next-year co-participation.

Each year, about 350 known companies are active and about 60% of them share a
case with another known company. The model treats a forecast as: which
companies will be active, which of them will join a case with a known partner,
and which partner each one picks.

    score(A, B) = log p_A + log p_B + log(q_A P(B | A) + q_B P(A | B))

- p: graph activity probability (``src.pmp_activity``), chosen per forecast on
  validation, as in ``src.temporal_graph_anypair``.
- q: learned probability that an active company has at least one known partner.
- P(B | A): softmax over partners of the compatibility s(A, B). s comes from a
  temporal graph encoder over annual company-case-sector graphs (7 or 10
  years) plus 44 historical pair features; the feature-only control omits the
  encoder.

Training: for every training year, a multi-positive listwise softmax over all
other active companies (no sampled negatives), plus cross-entropy for q.
Forecast scoring: ``normalized`` divides by a partner pool weighted by
predicted activity (top 2,000 companies); ``raw`` uses s directly.
Validation selects among them by combined F1; every eligible pair is scored.
"""
import argparse
import time

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from src import any_pair_loss_trial as apl, full_population as fp
from src import temporal_graph_anypair as tg
from src.any_pair_loss_metrics import decision_policy, evaluate_scores, joint_f1_thresholds

OUT = fp.ROOT / 'results/analysis/case_partner_graph'
YEARS, SEEDS = (2015, 2020, 2025), (42, 43, 44)
HIDDEN, EPOCHS, LEARNING_RATE, POOL = 32, 30, .003, 2000
TRAININGS = {'graph_7yr': 7, 'graph_10yr': 10, 'features': None}
SCORINGS = ('normalized', 'raw')
CONFIGS = [f'{t}_{s}' for t in TRAININGS for s in SCORINGS]


def label(config):
    training, scoring = config.rsplit('_', 1)
    window = TRAININGS[training]
    norm = 'partner-pool normalised' if scoring == 'normalized' else 'unnormalised'
    if window is None:
        return f'Feature-only partner-choice network, {norm}'
    return f'Case-level partner-choice Temporal Graph Neural Network, {window}-year history, {norm}'


class PartnerNet(nn.Module):
    def __init__(self, width, window, hidden=HIDDEN):
        super().__init__()
        from src.temporal_residual import TemporalCaseEncoder

        self.encoder = TemporalCaseEncoder(hidden, True) if window else None
        extra = 2 * hidden if window else 0
        self.pair = nn.Sequential(nn.Linear(width + extra, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.propensity = nn.Sequential(nn.Linear(hidden if window else 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def compatibility(self, x, a, b, h=None):
        if h is not None:
            x = torch.cat((x, h[a] * h[b], (h[a] - h[b]).abs()), dim=1)
        return self.pair(x).squeeze(1)

    def partner_logit(self, companies, h, activity_logit):
        z = h[companies] if h is not None else activity_logit[companies, None]
        return self.propensity(z).squeeze(1)


def year_rows(data, year):
    """All pairs among companies active in a training year, with features and labels."""
    e, v, store, logits = data.year(year)
    act = np.flatnonzero(store['y'] > 0)
    i, j = np.triu_indices(len(act), 1)
    keys = act[i].astype(np.int64) * e['n'] + act[j]
    y = np.isin(keys, np.array(sorted(e['positive_all']), dtype=np.int64))
    x = data.features(e, v, store, logits, keys)
    has_partner = np.zeros(len(act), dtype=np.float32)
    np.maximum.at(has_partner, i[y], 1.)
    np.maximum.at(has_partner, j[y], 1.)
    return dict(act=act, i=i, j=j, x=x, y=y, has_partner=has_partner, n=e['n'],
                activity=torch.from_numpy(logits.astype(np.float32)))


def listwise_loss(model, rows, z, h):
    m = len(rows['act'])
    a = torch.from_numpy(rows['act'][rows['i']])
    b = torch.from_numpy(rows['act'][rows['j']])
    s = model.compatibility(z, a, b, h)
    S = s.new_full((m, m), float('-inf'))
    ii, jj = torch.from_numpy(rows['i']), torch.from_numpy(rows['j'])
    S = S.index_put((ii, jj), s).index_put((jj, ii), s)
    positive = torch.zeros((m, m), dtype=torch.bool)
    yy = torch.from_numpy(rows['y'])
    positive[ii[yy], jj[yy]] = True
    positive[jj[yy], ii[yy]] = True
    has = positive.any(1)
    loss = s.new_zeros(())
    if has.any():
        numerator = torch.logsumexp(S[has].masked_fill(~positive[has], float('-inf')), dim=1)
        loss = (torch.logsumexp(S[has], dim=1) - numerator).mean()
    q = model.partner_logit(torch.from_numpy(rows['act']), h, rows['activity'])
    return loss + F.binary_cross_entropy_with_logits(q, torch.from_numpy(rows['has_partner']))


def fit(data, training, years, seed):
    window = TRAININGS[training]
    rows = {t: year_rows(data, t) for t in years}
    rows = {t: r for t, r in rows.items() if r['y'].any()}
    scaler = StandardScaler().fit(np.concatenate([r['x'] for r in rows.values()]))
    mean, scale = (torch.tensor(a, dtype=torch.float32) for a in (scaler.mean_, scaler.scale_))
    z = {t: (torch.from_numpy(r['x']) - mean) / scale for t, r in rows.items()}
    graphs = {t: data.graphs(t, window) for t in rows} if window else {}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PartnerNet(z[next(iter(z))].shape[1], window)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=.001)
    history = []
    for _ in range(EPOCHS):
        model.train()
        total = 0.
        for t in rng.permutation(list(rows)):
            optimizer.zero_grad(set_to_none=True)
            h = model.encoder(graphs[t]) if window else None
            loss = listwise_loss(model, rows[t], z[t], h)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item()
        history.append(total / len(rows))
    return dict(model=model.eval(), mean=mean, scale=scale, window=window, loss=history, seed=seed,
                training=training)


def scorer(data, year, entries, log=print):
    """entries: training tag -> fitted entry. Each returns 'normalized' and 'raw' scores."""
    e, v, store, logits = data.year(year)
    n = e['n']
    logp = -np.logaddexp(0., -logits)
    activity = torch.from_numpy(logits.astype(np.float32))
    pool = np.argsort(-logits, kind='stable')[:POOL]
    coverage = float(np.exp(logp[pool]).sum() / np.exp(logp).sum())
    states, normalizer, logq = {}, {}, {}
    with torch.no_grad():
        for tag, entry in entries.items():
            model = entry['model']
            h = model.encoder(data.graphs(year, entry['window'])) if entry['window'] else None
            states[tag] = h
            logq[tag] = F.logsigmoid(model.partner_logit(torch.arange(n), h, activity)).numpy().astype(np.float64)
            normalizer[tag] = np.full(n, -np.inf)
        # Partner pool: log sum_B p_B exp(s(A, B)) over the most likely active companies.
        companies = np.arange(n)
        for start in range(0, n, max(1, fp.BATCH_SIZE // POOL)):
            block = companies[start:start + max(1, fp.BATCH_SIZE // POOL)]
            a = np.repeat(block, POOL)
            b = np.tile(pool, len(block))
            keep = a != b
            a, b = a[keep], b[keep]
            keys = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
            x = torch.from_numpy(data.features(e, v, store, logits, keys))
            for tag, entry in entries.items():
                s = entry['model'].compatibility((x - entry['mean']) / entry['scale'], torch.from_numpy(a),
                                                 torch.from_numpy(b), states[tag]).numpy().astype(np.float64)
                values = s + logp[b]
                order = np.argsort(a, kind='stable')
                starts = np.r_[0, np.flatnonzero(np.diff(a[order])) + 1]
                rows = a[order][starts]
                block_max = np.maximum.reduceat(values[order], starts)
                sums = np.add.reduceat(np.exp(values[order] - np.repeat(block_max, np.diff(np.r_[starts, len(a)]))),
                                       starts)
                normalizer[tag][rows] = np.logaddexp(normalizer[tag][rows], block_max + np.log(sums))
    log('partner pool activity coverage', round(coverage, 4))

    @torch.no_grad()
    def score(keys):
        a, b = keys // n, keys % n
        x = torch.from_numpy(data.features(e, v, store, logits, keys))
        ai, bi = torch.from_numpy(a), torch.from_numpy(b)
        base = logp[a] + logp[b]
        out = {}
        for tag, entry in entries.items():
            s = entry['model'].compatibility((x - entry['mean']) / entry['scale'], ai, bi,
                                             states[tag]).numpy().astype(np.float64)
            out[f'{tag}_normalized'] = base + np.logaddexp(logq[tag][a] + s - normalizer[tag][a],
                                                           logq[tag][b] + s - normalizer[tag][b])
            out[f'{tag}_raw'] = base + np.logaddexp(logq[tag][a], logq[tag][b]) + s
        return out

    return score, coverage


def run_year(data, year):
    folder = OUT / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log = lambda *a: print(year, *a, round(time.monotonic() - started), flush=True)
    validation = year - 1
    activity, activity_scores = tg.choose_activity(data, validation)
    data.use_activity(activity, 42)
    entries = {t: fit(data, t, range(1998, validation), 42) for t in TRAININGS}
    log('validation fits', {t: round(e['loss'][-1], 4) for t, e in entries.items()})
    score, coverage = scorer(data, validation, entries, log)
    vcurves, vmetrics = evaluate_scores(data.examples[validation], score,
                                        progress=lambda task, size: log('validation', task, size))
    f1_pick = max(CONFIGS, key=lambda c: (vmetrics[c]['any']['f1'], vmetrics[c]['any']['average_precision']))
    ap_pick = max(CONFIGS, key=lambda c: vmetrics[c]['any']['average_precision'])
    thresholds = {c: {p: r['threshold'] for p, r in vmetrics[c].items()} for c in CONFIGS}
    policy = {c: joint_f1_thresholds(vcurves[c]) for c in CONFIGS}
    fp.atomic_json(folder / 'validation.json', dict(
        validation_year=validation, activity_source=activity, activity_validation_ap=activity_scores,
        partner_pool_coverage=coverage, selected_by_f1=f1_pick, selected_by_average_precision=ap_pick,
        rows=[dict(model=label(c), config=c, population=p, **r) for c, views in vmetrics.items()
              for p, r in views.items()],
        thresholds=thresholds, joint_f1_policy=policy, curves=vcurves,
        settings=dict(hidden=HIDDEN, epochs=EPOCHS, learning_rate=LEARNING_RATE, pool=POOL,
                      trainings={k: v for k, v in TRAININGS.items()}),
        input_sha256=data.base.source_sha256))
    log('validation complete; F1 pick', f1_pick, 'AP pick', ap_pick)

    rows, policy_rows, curves, names, coverages = [], [], {}, {}, {}
    for seed in SEEDS:
        data.use_activity(activity, seed)
        entries = {}
        for training in TRAININGS:
            entries[training] = fit(data, training, range(1998, year), seed)
            torch.save({k: v for k, v in entries[training].items() if k != 'model'}
                       | {'state_dict': entries[training]['model'].state_dict()},
                       folder / f'{training}_seed{seed}.pt')
        log('test fits', seed)
        score, coverages[seed] = scorer(data, year, entries, log)
        tags = {f'{c}_seed{seed}': c for c in CONFIGS}
        renamed = lambda keys: {f'{c}_seed{seed}': s for c, s in score(keys).items()}
        chosen = {t: thresholds[c] for t, c in tags.items()}
        joint = {t: policy[c] for t, c in tags.items()}
        c, m = evaluate_scores(data.examples[year], renamed, chosen, additional_thresholds=joint,
                               progress=lambda task, size, seed=seed: log('test', seed, task, size))
        curves.update(c)
        for tag, views in m.items():
            config = tags[tag]
            names[tag] = (config, seed)
            rows += [dict(model=label(config), config=config, seed=seed, year=year, population=p, **r)
                     for p, r in views.items()]
            policy_rows += [dict(model=label(config), config=config, seed=seed, year=year, population=p, **r)
                            for p, r in decision_policy(c[tag], joint[tag]).items()]
        fp.atomic_json(folder / 'test.json', dict(rows=rows, joint_policy_rows=policy_rows, curves=curves,
                                                  partner_pool_coverage=coverages))
        fp.atomic_json(folder / 'checkpoints.json', names)
        log('test seed complete', seed)
    log('test complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', type=int, nargs='+', choices=YEARS, default=YEARS)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        data = tg.GraphData(apl.Data())
        for year in args.years:
            run_year(data, year)


if __name__ == '__main__':
    main()
