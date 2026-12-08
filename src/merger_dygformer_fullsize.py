"""DyGFormer on the EU merger data at DyGLib's size, run forecast by forecast so finished runs can be reported early.

The merger comparison (results/analysis/final_tuned) used a smaller DyGFormer (channel 16, patch 4, time encoding 16,
learning rate 0.001, 40 fixed epochs). This script re-runs it at the size DyGLib uses (channel 50, patch 1, last 32
interactions, time encoding 100, two Transformer layers, learning rate 0.0001) with DyGLib's early stopping (at most
100 epochs, patience 20, on validation-year average precision with one random negative per positive).

It keeps the merger trial's improvement over DyGLib: padding is masked out of attention and pooling, and pairs are
scored packed by their real sequence lengths (same outputs, far less work), so every eligible pair is still scored.
(Padding pairs into a few length bins gives the same scores but was 4x slower on the Apple GPU, so it is not used.)

Everything else is the merger protocol: training target years 1998 .. T-2, validation T-1, test T; every eligible
pair scored; one combined-F1 threshold per run chosen on validation and frozen for test; first-time and repeated
slices use that same threshold.

Runs go one at a time in the order given (default: one seed per forecast first), each saved as soon as it finishes,
with its trained weights saved before scoring so an interrupted run resumes without retraining.

Run: uv run --extra temporal python -m src.merger_dygformer_fullsize --device mps
"""
import argparse
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from src import any_pair_loss_trial as apl, final_model_trial as fm, final_tuned_trial as ft
from src import full_population as fp, graph_boost_trial as gb
from src.any_pair_loss_metrics import TASKS

OUT = fp.ROOT / 'results/analysis/final_dygformer_fullsize'
CHANNEL, PATCH, TIME_DIM, LR, MAX_EPOCHS, PATIENCE = 50, 1, 100, 1e-4, 100, 20
ORDER = ('2020:42', '2025:42', '2015:42', '2020:43', '2025:43', '2015:43', '2020:44', '2025:44', '2015:44')
CONFIGS = {'dyg_full': False, 'dyg_full_mixed': True}  # negatives: random (paper) / historical and random
LABELS = {'dyg_full': 'DyGFormer at DyGLib size, random negatives',
          'dyg_full_mixed': 'DyGFormer at DyGLib size, historical and random negatives'}


def new_model(edge_dim):
    fm.PATCH, fm.TIME_DIM = PATCH, TIME_DIM  # read by the DyGFormer layers when they are built
    return ft.DyGFormer(edge_dim, c=CHANNEL)


def pair_logits(model, stream, target, year, na, nb):
    a, b = torch.cat([target['pa'], na]), torch.cat([target['pb'], nb])
    nodes, inverse = torch.unique(torch.cat([a, b]), return_inverse=True)
    seq, tokens, npatch = model.node_part(nodes, stream.snap[year], float(year), stream.case_f)
    ia, ib = inverse[:len(a)], inverse[len(a):]
    return model(seq[ia], tokens[ia], npatch[ia], seq[ib], tokens[ib], npatch[ib])


def fit(stream, targets, val_target, val_year, seed, mixed, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = new_model(stream.edge_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history, best, best_state, bad = [], -1., None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        total = 0.
        for y in rng.permutation(list(targets)):
            t = targets[y]
            na, nb = fm.sample_negatives(t, rng, mixed)
            labels = torch.cat([torch.ones(len(t['pa'])), torch.zeros(len(na))])
            loss = F.binary_cross_entropy_with_logits(pair_logits(model, stream, t, y, na, nb), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            na, nb = fm.sample_negatives(val_target, np.random.default_rng([seed, epoch]), False)
            s = pair_logits(model, stream, val_target, val_year, na, nb).numpy()
        ap = float(average_precision_score(np.r_[np.ones(len(val_target['pa'])), np.zeros(len(na))], s))
        history.append(dict(epoch=epoch, loss=total / len(targets), val_sampled_ap=ap))
        if ap > best:
            best, best_state, bad = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
        log('epoch', epoch, 'loss', round(total / len(targets), 4), 'validation sampled AP', round(ap, 4))
        if bad >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model.eval(), history


def scorer(stream, e, year, models, device, chunk=1 << 17):
    g = stream.to_global(e)
    snap = {k: x.to(device) for k, x in stream.snap[year].items()}
    case_f = stream.case_f.to(device)
    parts = {}
    with torch.no_grad():
        for name, model in models.items():
            model.to(device)
            p = [model.node_part(torch.from_numpy(g[i:i + 4096]).to(device), snap, float(year), case_f)
                 for i in range(0, len(g), 4096)]
            parts[name] = tuple(torch.cat([x[k] for x in p]) for k in range(3))
    n = e['n']

    @torch.no_grad()
    def score(keys):
        a, b = torch.from_numpy(keys // n).to(device), torch.from_numpy(keys % n).to(device)
        return {name: torch.cat([models[name].score_packed(*parts[name], a[i:i + chunk], b[i:i + chunk]).cpu()
                                 for i in range(0, len(a), chunk)]).double().numpy() for name in models}

    return score


def run(data, stream, year, seed, device, limit, out):
    folder = out / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    result, weights = folder / f'test_seed{seed}.json', folder / f'weights_seed{seed}.pt'
    started = time.monotonic()
    log = lambda *a: print(year, seed, *a, round(time.monotonic() - started), flush=True)
    if result.exists():
        log('already finished')
        return
    validation = year - 1
    years = list(range(fm.FIRST_TARGET, validation))
    targets = {t: fm.target_pairs(stream, data.examples[t]) for t in years}
    val_target = fm.target_pairs(stream, data.examples[validation])
    models, training = {}, {}
    if weights.exists():
        saved = torch.load(weights)
        for name, entry in saved.items():
            models[name] = new_model(stream.edge_dim)
            models[name].load_state_dict(entry['state'])
            models[name].eval()
            training[name] = entry['training']
        log('loaded trained weights', list(models))
    else:
        for config, mixed in CONFIGS.items():
            name = f'{config}_seed{seed}'
            model, history = fit(stream, targets, val_target, validation, seed, mixed, lambda *a: log(config, *a))
            models[name] = model
            training[name] = dict(history=history,
                                  best_epoch=int(np.argmax([h['val_sampled_ap'] for h in history])))
        torch.save({k: dict(state=m.state_dict(), training=training[k]) for k, m in models.items()}, weights)
        log('trained and saved weights')
    vcurves, vmetrics, vlit, _ = fm.evaluate(data.examples[validation],
                                             scorer(stream, data.examples[validation], validation, models, device),
                                             limit=limit, log=log)
    thresholds = {name: float(fp.best_threshold(c['any'])['threshold']) for name, c in vcurves.items()}
    log('validation complete', {k: round(v['any']['average_precision'], 5) for k, v in vmetrics.items()})
    frozen = {name: {t: th for t in ('any',) + TASKS} for name, th in thresholds.items()}
    curves, metrics, lit, extra = fm.evaluate(data.examples[year], scorer(stream, data.examples[year], year, models,
                                                                          device), frozen, limit=limit, log=log)
    rows = []
    for name, views in metrics.items():
        config, s = fm.split_name(name)
        for population, r in views.items():
            rows.append(dict(model=LABELS[config], config=config, seed=s, year=year, population=population,
                             validation_average_precision=vmetrics[name]['any']['average_precision'],
                             validation_f1=vmetrics[name]['any']['f1'], **r,
                             **(lit[name] if population == 'any' else {})))
    fp.atomic_json(result, dict(
        rows=rows, curves=curves, drift=extra['drift'], thresholds=thresholds,
        validation=dict(metrics=vmetrics, literature=vlit), training=training,
        settings=dict(channel=CHANNEL, patch=PATCH, time_dim=TIME_DIM, k=fm.K_DYG, lr=LR, max_epochs=MAX_EPOCHS,
                      patience=PATIENCE, padding_masked=True, training_target_years=[years[0], years[-1]],
                      validation_year=validation, device=device, limit=limit),
        input_sha256=data.base.source_sha256))
    log('test complete', {k: round(v['any']['average_precision'], 5) for k, v in metrics.items()})


def main():
    global MAX_EPOCHS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', default=list(ORDER), help='year:seed, in the order to run')
    parser.add_argument('--device', default='mps', choices=('cpu', 'mps', 'cuda'))
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--smoke', action='store_true', help='2 epochs, 3 batches per population, separate folder')
    args = parser.parse_args()
    out = OUT / 'smoke' if args.smoke else OUT
    if args.smoke:
        MAX_EPOCHS = 2
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        data = gb.BoostData(apl.Data())
        stream = fm.Stream(data.cases, data.examples[2025]['names'])
        for item in args.runs:
            year, seed = map(int, item.split(':'))
            run(data, stream, year, seed, args.device, 3 if args.smoke else None, out)


if __name__ == '__main__':
    main()
