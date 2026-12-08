"""Classical partner-choice trial with single-company cases excluded."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.nn import functional as F
from src import partner_feature_reduction as compact, pmp_activity as pa
from src import filtered_partner_prepare as preparation

ft, fm, fp = compact.ft, compact.fm, compact.fp
MODEL_NAME = 'Classical Partner-Choice Temporal Graph Neural Network without partner-tendency head'

class NoPartnerModel(ft.PartnerModel):
    def __init__(self, width, cfg):
        super().__init__(width, cfg)
        del self.propensity


def listwise_without_partner(model, rows, z, h, hist, act):
    m = len(rows['act'])
    ii, jj = torch.from_numpy(rows['i']), torch.from_numpy(rows['j'])
    a = torch.from_numpy(rows['act'][rows['i']])
    b = torch.from_numpy(rows['act'][rows['j']])
    scores = model.compatibility(z, a, b, h, hist, act)
    matrix = scores.new_full((m, m), float('-inf')).index_put((ii, jj), scores).index_put((jj, ii), scores)
    positive = torch.zeros((m, m), dtype=torch.bool)
    labels = torch.from_numpy(rows['y'])
    positive[ii[labels], jj[labels]] = True
    positive[jj[labels], ii[labels]] = True
    valid = positive.any(1)
    if not valid.any():
        return scores.new_zeros(())
    return (torch.logsumexp(matrix[valid], 1) - torch.logsumexp(matrix[valid].masked_fill(~positive[valid], float('-inf')), 1)).mean()

def fit_without_partner_head(data, evidence, config, years, seed, epochs, *, view=None, log_epoch=None,
                model_class=None):
    from src import case_partner_graph as cp

    cfg = ft.PARTNER[config]
    if view is None:
        view = ft.View(data, evidence, cfg['ready'], cfg['evidence'])
    rows = {t: cp.year_rows(view, t) for t in years}
    rows = {t: r for t, r in rows.items() if r['y'].any()}
    scaler = StandardScaler().fit(np.concatenate([r['x'] for r in rows.values()]))
    mean, scale = (torch.tensor(a, dtype=torch.float32) for a in (scaler.mean_, scaler.scale_))
    z = {t: (torch.from_numpy(r['x']) - mean) / scale for t, r in rows.items()}
    window = cfg['window']
    graphs = {t: data.graphs(t, fm.window_for(t, window)) for t in rows} if window else {}
    labels = {t: torch.from_numpy(data.store[t]['y'].astype(np.float32)) for t in rows}
    ready = {t: torch.from_numpy(evidence.company(t)) for t in rows}
    hist = {}
    if cfg['gated']:
        for t, r in rows.items():
            n = r['n']
            keys = r['act'][r['i']].astype(np.int64) * n + r['act'][r['j']]
            hist[t] = torch.from_numpy(evidence.pair(t, keys))
    pools = {}
    if cfg['hard']:
        for t in rows:
            keys, p, x = fm.hard_pool(data, view, t, seed)
            n = data.examples[t]['n']
            pools[t] = (torch.from_numpy(keys // n), torch.from_numpy(keys % n), p,
                        (torch.from_numpy(x) - mean) / scale, torch.from_numpy(evidence.pair(t, keys)))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model_type = NoPartnerModel if model_class is None else model_class
    model = model_type(z[next(iter(z))].shape[1], cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=fm.PARTNER_LR, weight_decay=.001)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.
        for t in rng.permutation(list(rows)):
            optimizer.zero_grad(set_to_none=True)
            h = model.encoder(graphs[t]) if window else None
            base = rows[t]['activity']
            act = model.activity_logit(base, h, ready[t])
            loss = listwise_without_partner(model, rows[t], z[t], h, hist.get(t), act)
            if model.activity is not None:
                loss = loss + F.binary_cross_entropy_with_logits(act, labels[t])
            if cfg['hard'] and pools[t][2]:
                a, b, p, x, ph = pools[t]
                negative = rng.choice(np.arange(p, len(a)), min(2 * fm.HARD_NEGATIVES, len(a) - p), replace=False)
                take = torch.from_numpy(np.r_[np.arange(p), negative])
                logp = F.logsigmoid(act)
                at, bt = a[take], b[take]
                s = logp[at] + logp[bt] + \
                    model.compatibility(x[take], at, bt, h, ph[take], act)
                loss = loss + cfg['hard'] * F.softplus(s[p:][None, :] - s[:p][:, None]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item()
        history.append(total / len(rows))
        if log_epoch is not None:
            log_epoch(epoch + 1, history[-1])
    return dict(model=model.eval(), mean=mean, scale=scale, cfg=cfg, loss=history)



def make_scorer(data, evidence, fitted, year):
    e, v, store, logits = data.year(year)
    n = e['n']
    base = torch.from_numpy(logits.astype(np.float32))
    ready = torch.from_numpy(evidence.company(year))
    model = fitted['model']
    with torch.no_grad():
        h = model.encoder(data.graphs(year, fm.window_for(year, 'full')))
        logp = F.logsigmoid(model.activity_logit(base, h, ready)).double().numpy()

    @torch.no_grad()
    def score(keys):
        a, b = keys // n, keys % n
        features = compact.select_features(20, data.features(e, v, store, logits, keys))
        features = (torch.from_numpy(features) - fitted['mean']) / fitted['scale']
        compatibility = model.compatibility(features, torch.from_numpy(a), torch.from_numpy(b), h).double().numpy()
        return {20: logp[a] + logp[b] + compatibility}
    return score


def run(year, seed, out):
    started = time.monotonic()
    def log(*args):
        print(year, seed, round(time.monotonic() - started, 1), *args, flush=True)
    compact.apl.SOURCE = preparation.FILTERED
    compact.apl.CACHE = preparation.WORK / 'features'
    pa.CACHE = preparation.WORK / 'activity'
    data = compact.gb.BoostData(compact.apl.Data())
    validation_year = year - 1
    activity, activity_validation = compact.choose_activity(data, validation_year)
    data.use_activity(activity, seed)
    stream = fm.Stream(data.cases, data.examples[2025]['names'])
    evidence = ft.Evidence(data, stream)
    years = tuple(range(fm.FIRST_TARGET, validation_year))
    fit = fit_without_partner_head(data, evidence, 'merged_h05', years, seed, 5,
                                   view=compact.FeatureView(data, evidence, 20), log_epoch=log)
    torch.save(dict(weights=fit['model'].state_dict(), mean=fit['mean'], scale=fit['scale']),
               out / f'filtered_seed{seed}.pt')
    log('validation scoring', validation_year)
    curves, validation, extra, _ = fm.evaluate(data.examples[validation_year], make_scorer(data, evidence, fit, validation_year), log=log)
    validation_curve = curves[20]['any']
    threshold = fp.best_threshold(validation_curve)['threshold']
    log('validation threshold', threshold)
    thresholds = {20: dict.fromkeys(('any',) + compact.TASKS, threshold)}
    curves_test, test, extra_test, _ = fm.evaluate(data.examples[year], make_scorer(data, evidence, fit, year), thresholds, log=log)
    fp.atomic_json(out / f'filtered_seed{seed}.json', dict(
        model=MODEL_NAME,
        seed=seed, epochs=5, input_sha256=data.base.source_sha256,
        test_year=year, validation_year=validation_year, training_target_years=[years[0], years[-1]],
        activity=activity, activity_validation_ap=activity_validation, training_loss=fit['loss'],
        validation=validation[20]['any'] | extra[20], test=test[20]['any'] | extra_test[20],
        test_diagnostics={task: test[20][task] for task in compact.TASKS},
        validation_precision_recall=validation_curve, test_precision_recall=curves_test[20]['any']))
    log('complete', test[20]['any'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', type=int, choices=(2015, 2020, 2025), required=True)
    parser.add_argument('--seed', type=int, choices=(42, 43, 44), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.year, args.seed, args.out)


if __name__ == '__main__':
    main()
