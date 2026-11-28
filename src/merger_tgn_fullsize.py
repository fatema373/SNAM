"""Temporal Graph Network on the EU merger data at the size that reproduced DyGLib's published scores.

The merger comparison (src/final_model_trial.py, results/analysis/final_tuned) used a smaller Temporal Graph Network
(memory 64, time encoding 16, learning rate 0.001, 40 fixed epochs). On the public benchmarks
(results/analysis/benchmarks) our streaming implementation at DyGLib's settings reproduced the published scores. This
script re-runs the merger forecast with those settings, so the merger result cannot be blamed on a shrunken baseline:

- memory 172, time encoding 100, 10 recent neighbours, one attention layer (DyGLib's Temporal Graph Network);
- Adam, learning rate 0.0001, binary cross-entropy with one negative per positive (random, as in the paper; and the
  historical-and-random mix used in the merger trial);
- early stopping as in DyGLib: at most 100 epochs, patience 20, on validation-year average precision with one
  random negative per positive (validation year only);
- everything else as in the merger trial: training target years 1998 .. T-2, validation T-1, test T, forecasts 2015,
  2020 and 2025, seeds 42-44, every eligible pair scored, one combined-F1 threshold chosen on validation and frozen.

Material difference from DyGLib: no dropout (the merger implementation has none) and yearly event batches.

Run: uv run --extra temporal python -m src.merger_tgn_fullsize --years 2020 --seeds 42
"""
import argparse
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from src import any_pair_loss_trial as apl, final_model_trial as fm, full_population as fp, graph_boost_trial as gb
from src.any_pair_loss_metrics import TASKS

OUT = fp.ROOT / 'results/analysis/final_tgn_fullsize'
DIM, TIME_DIM, LR, MAX_EPOCHS, PATIENCE = 172, 100, 1e-4, 100, 20
LABELS = {'tgn_full': 'Temporal Graph Network at DyGLib size, random negatives',
          'tgn_full_mixed': 'Temporal Graph Network at DyGLib size, historical and random negatives'}


def build():
    fm.TIME_DIM = TIME_DIM  # read by fm.TGN when it builds its time encoder
    return fm.TGN


def sampled_validation_ap(model, stream, target, year, rng):
    """DyGLib-style validation: average precision of the validation year's pairs against one random pair each."""
    with torch.no_grad():
        na, nb = fm.sample_negatives(target, rng, False)
        a, b = torch.cat([target['pa'], na]), torch.cat([target['pb'], nb])
        nodes, inverse = torch.unique(torch.cat([a, b]), return_inverse=True)
        z = model.embed(model.memory(stream, year), nodes, stream.snap[year], float(year), stream.case_f)
        s = model.pair(z[inverse[:len(a)]], z[inverse[len(a):]]).numpy()
    y = np.r_[np.ones(len(target['pa'])), np.zeros(len(na))]
    return float(average_precision_score(y, s))


def fit(stream, targets, val_target, val_year, seed, mixed, log, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build()(stream.edge_dim, d=DIM)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    last_target, history, best, best_state, bad = max(targets), [], -1., None, 0
    for epoch in range(max_epochs):
        model.train()
        S, last, total = torch.zeros((stream.N, model.d)), torch.full((stream.N,), -1.), 0.
        for y in range(fm.ORIGIN + 1, last_target + 1):
            if y not in targets:
                with torch.no_grad():
                    S, last = model.update(S, last, stream.events.get(y - 1))
                continue
            S_new, last_new = model.update(S, last, stream.events.get(y - 1))
            t = targets[y]
            na, nb = fm.sample_negatives(t, rng, mixed)
            a, b = torch.cat([t['pa'], na]), torch.cat([t['pb'], nb])
            labels = torch.cat([torch.ones(len(t['pa'])), torch.zeros(len(na))])
            nodes, inverse = torch.unique(torch.cat([a, b]), return_inverse=True)
            z = model.embed(S_new, nodes, stream.snap[y], float(y), stream.case_f)
            loss = F.binary_cross_entropy_with_logits(model.pair(z[inverse[:len(a)]], z[inverse[len(a):]]), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            S, last, total = S_new.detach(), last_new, total + loss.item()
        model.eval()
        ap = sampled_validation_ap(model, stream, val_target, val_year, np.random.default_rng([seed, epoch]))
        history.append(dict(epoch=epoch, loss=total / len(targets), val_sampled_ap=ap))
        if ap > best:
            best, best_state, bad = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
        log('epoch', epoch, 'loss', round(total / len(targets), 4), 'validation sampled AP', round(ap, 4))
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    return dict(model=model.eval(), history=history, best_epoch=int(np.argmax([h['val_sampled_ap'] for h in history])))


def scorer(stream, e, year, fitted):
    g = torch.from_numpy(stream.to_global(e))
    with torch.no_grad():
        z = {name: (m['model'], m['model'].embed(m['model'].memory(stream, year), g, stream.snap[year], float(year),
                                                 stream.case_f)) for name, m in fitted.items()}
    n = e['n']

    @torch.no_grad()
    def score(keys):
        a, b = torch.from_numpy(keys // n), torch.from_numpy(keys % n)
        return {name: model.pair(za[a], za[b]).double().numpy() for name, (model, za) in z.items()}

    return score


def run(data, stream, year, seed, limit, out):
    folder = out / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log = lambda *a: print(year, seed, *a, round(time.monotonic() - started), flush=True)
    validation = year - 1
    years = list(range(fm.FIRST_TARGET, validation))
    targets = {t: fm.target_pairs(stream, data.examples[t]) for t in years}
    val_target = fm.target_pairs(stream, data.examples[validation])
    fitted = {}
    for config, mixed in (('tgn_full', False), ('tgn_full_mixed', True)):
        fitted[f'{config}_seed{seed}'] = fit(stream, targets, val_target, validation, seed, mixed,
                                             lambda *a: log(config, *a), max_epochs=2 if limit else MAX_EPOCHS)
    vcurves, vmetrics, vlit, _ = fm.evaluate(data.examples[validation], scorer(stream, data.examples[validation],
                                                                              validation, fitted), limit=limit, log=log)
    thresholds = {name: float(fp.best_threshold(c['any'])['threshold']) for name, c in vcurves.items()}
    log('validation complete', {k: round(v['any']['average_precision'], 5) for k, v in vmetrics.items()})
    frozen = {name: {t: th for t in ('any',) + TASKS} for name, th in thresholds.items()}
    curves, metrics, lit, extra = fm.evaluate(data.examples[year], scorer(stream, data.examples[year], year, fitted),
                                              frozen, limit=limit, log=log)
    rows = []
    for name, views in metrics.items():
        config, s = fm.split_name(name)
        for population, r in views.items():
            rows.append(dict(model=LABELS[config], config=config, seed=s, year=year, population=population,
                             validation_average_precision=vmetrics[name]['any']['average_precision'],
                             validation_f1=vmetrics[name]['any']['f1'], **r,
                             **(lit[name] if population == 'any' else {})))
    fp.atomic_json(folder / f'test_seed{seed}.json', dict(
        rows=rows, curves=curves, drift=extra['drift'], thresholds=thresholds,
        validation=dict(metrics=vmetrics, literature=vlit),
        training={k: dict(history=m['history'], best_epoch=m['best_epoch']) for k, m in fitted.items()},
        settings=dict(dim=DIM, time_dim=TIME_DIM, lr=LR, max_epochs=MAX_EPOCHS, patience=PATIENCE, k=fm.K_TGN,
                      training_target_years=[years[0], years[-1]], validation_year=validation, limit=limit),
        input_sha256=data.base.source_sha256))
    log('test complete', {k: round(v['any']['average_precision'], 5) for k, v in metrics.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', type=int, nargs='+', choices=fm.YEARS, default=fm.YEARS)
    parser.add_argument('--seeds', type=int, nargs='+', default=fm.SEEDS)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--smoke', action='store_true', help='2 epochs, 3 batches per population, separate folder')
    args = parser.parse_args()
    out = OUT / 'smoke' if args.smoke else OUT
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        data = gb.BoostData(apl.Data())
        stream = fm.Stream(data.cases, data.examples[2025]['names'])
        for year in args.years:
            for seed in args.seeds:
                run(data, stream, year, seed, 3 if args.smoke else None, out)


if __name__ == '__main__':
    main()
