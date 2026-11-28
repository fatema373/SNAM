"""Quantum partner-choice Temporal Graph Neural Network (merged-model recipe), any-pair prediction.

Reuses, unchanged, everything in ``src.final_tuned_trial`` that made the merged partner-choice model strong:

1. Activity / partner split: score(A, B) = log p_A + log p_B + log(q_A or q_B has a partner) + s(A, B),
   with a learned joint activity head on top of the graph activity logit.
2. Listwise ranking loss: each company that really linked must rank its true partner above every other active company.
3. Historical negatives: pairwise penalty whenever an old pair that did not link again outscores a real link.
4. 50 pair features (44 history + 6 spectral), standardised.
5. Same protocol: train 1998..T-2, validate (thresholds, settings) on T-1, test on T, all eligible pairs scored.

Only the graph encoder changes. ``HybridCaseEncoder`` gives each company a statevector memory (quantum core) or a
matched Gated Recurrent Unit (classical core of identical readout width), evolved over every yearly graph since 1990.
Configurations (historical-negative weight 0.5 or 1, as for the merged model):

- ``qmerged_h05`` / ``qmerged_h1``  quantum memory, 6 qubits
- ``cmatch_h05``  / ``cmatch_h1``   classical recurrent memory, same message passing and readout width (control)
"""
import argparse
import time

import torch
from threadpoolctl import threadpool_limits
from torch import nn

from src import any_pair_loss_trial as apl, final_model_trial as fm, final_tuned_trial as ft, full_population as fp
from src import graph_boost_trial as gb, pmp_activity_trial as pt, quantum_temporal as qt
from src.any_pair_loss_metrics import TASKS
from src.temporal_graph_anypair import choose_activity

OUT = fp.ROOT / 'results/analysis/quantum_partner_choice'
N_QUBITS, LAYERS = 6, 2
CONFIGS = {}
for tag, weight in (('h05', .5), ('h1', 1.)):
    for prefix, core in (('qmerged', 'quantum'), ('cmatch', 'classical')):
        CONFIGS[f'{prefix}_{tag}'] = dict(family=prefix, window='full', head=True, hard=weight, hidden=32,
                                         ready=False, gated=False, evidence=False, core=core)
LABEL = {'qmerged': 'Quantum Full-History Partner-Choice Temporal Graph Network (6 qubits)',
         'cmatch': 'Classical-memory Full-History Partner-Choice Temporal Graph Network (matched control)'}


class QuantumPartnerModel(ft.PartnerModel):
    """PartnerModel whose encoder is the hybrid (quantum or matched classical) temporal graph encoder."""

    def __init__(self, width, cfg):
        core = cfg.get('core')
        if core is None:
            super().__init__(width, cfg)
            return
        nn.Module.__init__(self)
        hidden = cfg['hidden']
        self.ready_dim, self.history = 0, None
        self.encoder = qt.HybridCaseEncoder(core, 16, N_QUBITS, LAYERS)
        d = self.encoder.out_dim
        self.pair = nn.Sequential(nn.Linear(width + 2 * d, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.propensity = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.activity = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.activity[-1].weight)
        nn.init.zeros_(self.activity[-1].bias)


def install():
    ft.PartnerModel = QuantumPartnerModel
    ft.PARTNER.clear()
    ft.PARTNER.update(CONFIGS)
    ft.ENSEMBLES.clear()
    for name, cfg in CONFIGS.items():
        ft.FAMILY_LABEL[cfg['family']] = LABEL[cfg['family']]


def run(data, stream, evidence, year, seed, epochs, limit, out):
    folder = out / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log = lambda *a: print(year, seed, *a, round(time.monotonic() - started), flush=True)
    validation = year - 1
    years = list(range(fm.FIRST_TARGET, validation))
    activity, activity_scores = choose_activity(data, validation)
    data.use_activity(activity, seed)
    logits = pt.load_logits(data.base, activity, seed)
    fitted, losses = dict(partner={}, logistic={}, tgn={}, dyg={}), {}
    for config in CONFIGS:
        entry = fitted['partner'][config] = ft.fit_partner(data, evidence, config, years, seed, epochs)
        losses[config] = entry['loss']
        log('fitted', config, round(entry['loss'][-1], 4))
    if not limit:
        torch.save({c: m['model'].state_dict() for c, m in fitted['partner'].items()},
                   folder / f'checkpoints_seed{seed}.pt')
    score = ft.make_scorer(data, evidence, stream, validation, fitted, logits, 'cpu', log)
    vcurves, vmetrics, vlit, vextra = fm.evaluate(data.examples[validation], score, limit=limit, log=log)
    thresholds = {name: float(fp.best_threshold(c['any'])['threshold']) for name, c in vcurves.items()}
    vrows = [dict(config=name, family=ft.family_of(name), seed=seed, year=year, validation_year=validation,
                  **vmetrics[name]['any'], **vlit[name]) for name in vmetrics]
    fp.atomic_json(folder / f'validation_seed{seed}.json', dict(
        rows=vrows, thresholds=thresholds, activity_source=activity, activity_validation_ap=activity_scores,
        training_target_years=[years[0], years[-1]], drift=vextra['drift'], losses=losses,
        settings=dict(partner=CONFIGS, epochs=epochs, limit=limit, n_qubits=N_QUBITS, layers=LAYERS),
        input_sha256=data.base.source_sha256))
    log('validation complete')

    score = ft.make_scorer(data, evidence, stream, year, fitted, logits, 'cpu', log)
    frozen = {name: {t: th for t in ('any',) + TASKS} for name, th in thresholds.items()}
    curves, metrics, lit, extra = fm.evaluate(data.examples[year], score, frozen, limit=limit, log=log)
    rows = []
    for name, views in metrics.items():
        for population, r in views.items():
            rows.append(dict(config=name, family=ft.family_of(name), seed=seed, year=year, population=population, **r,
                             **(lit[name] if population == 'any' else {})))
    fp.atomic_json(folder / f'test_seed{seed}.json', dict(
        rows=rows, curves={k: {'any': c['any']} for k, c in curves.items()}, drift=extra['drift']))
    log('test complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, choices=fm.YEARS, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=fm.PARTNER_EPOCHS)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    install()
    out = OUT / 'smoke' if args.smoke else OUT
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        data = gb.BoostData(apl.Data())
        stream = fm.Stream(data.cases, data.examples[2025]['names'])
        evidence = ft.Evidence(data, stream)
        run(data, stream, evidence, args.year, args.seed, 2 if args.smoke else args.epochs, 3 if args.smoke else None, out)


if __name__ == '__main__':
    main()
