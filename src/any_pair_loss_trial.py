"""Rolling experiments for any next-year company co-participation."""
import argparse
import hashlib
import json
import pickle
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from src import full_population as fp
from src.any_pair_loss_metrics import decision_policy, evaluate_scores, joint_f1_thresholds

OUT = fp.ROOT / 'results/analysis/any_pair_losses'
CACHE = fp.ROOT / 'data/processed/any_pair_loss_cache'
SOURCE = fp.ROOT / 'data/processed/cases_clean.parquet'
YEARS = (2015, 2020, 2025)
SEEDS = (42, 43, 44)
VALIDATION_SPECS = {
    'cross_entropy': ('cross_entropy', 'activity', 1.),
    'weighted_cross_entropy_4': ('cross_entropy', 'activity', 4.),
    'weighted_cross_entropy_12': ('cross_entropy', 'activity', 12.),
    'focal': ('focal', 'activity', 4.),
    'pairwise': ('pairwise', 'activity', 1.),
    'ap': ('average_precision', 'activity', .5),
    'mixed_cross_entropy': ('cross_entropy', 'mixed', 1.),
    'mixed_pairwise': ('pairwise', 'mixed', 1.),
    'mixed_ap': ('average_precision', 'mixed', .5),
}
GROUPS = {
    'Cross-entropy': ('cross_entropy',),
    'Weighted cross-entropy': ('weighted_cross_entropy_4', 'weighted_cross_entropy_12'),
    'Focal loss': ('focal',),
    'Pairwise logistic ranking': ('pairwise',),
    'Average-precision surrogate': ('ap',),
    'Mixed negatives, cross-entropy': ('mixed_cross_entropy',),
    'Mixed negatives, pairwise ranking': ('mixed_pairwise',),
    'Mixed negatives, average-precision surrogate': ('mixed_ap',),
}
V5 = 'Version 5 activity × pairing'
V6 = 'Version 6 activity × pairing'


def active_keys(n, activity):
    a = np.flatnonzero(activity)
    i, j = np.triu_indices(len(a), 1)
    return a[i] * n + a[j]


def training_keys(e, activity, seed, mixture):
    rng = np.random.default_rng(seed)
    positives = np.array(sorted(e['positive_all']), dtype=np.int64)
    keys = active_keys(e['n'], activity)
    is_positive = np.isin(keys, positives)
    # Mirrors the order and random draws used by Version 6.
    keep = is_positive | (rng.random(len(keys)) < .25)
    selected = keys[keep]
    if mixture == 'mixed':
        other_repeats = np.setdiff1d(e['linked'], np.union1d(selected, positives))
        historical = rng.choice(other_repeats, min(len(other_repeats), 10 * len(positives)),
                                replace=False)
        n = e['n']
        pairs = np.sort(rng.integers(n, size=(max(512, 40 * len(positives)), 2)), axis=1)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        random_keys = np.setdiff1d(np.unique(pairs[:, 0] * n + pairs[:, 1]),
                                   np.r_[selected, historical, positives, e['linked']])
        random_keys = rng.choice(random_keys, min(len(random_keys), 10 * len(positives)),
                                 replace=False)
        selected = np.union1d(np.union1d(selected, historical), random_keys)
    selected = np.union1d(selected, positives)
    return selected, np.isin(selected, positives).astype(np.float32)


def ranking_loss(name, positive, negative, temperature=.5):
    difference = negative[None, :] - positive[:, None]
    if name == 'pairwise':
        return F.softplus(difference).mean()
    # Smooth ranks over the candidate set, with each positive counting itself
    # exactly once. Compare only company pairs from the same target year.
    higher_negative = torch.sigmoid(difference / temperature).sum(dim=1)
    higher_positive = torch.sigmoid((positive[None, :] - positive[:, None]) / temperature)
    rank_positive = .5 + higher_positive.sum(dim=1)
    return 1. - (rank_positive / (rank_positive + higher_negative)).mean()


class PairNet(nn.Module):
    def __init__(self, graph=False, hidden=24):
        super().__init__()
        if graph:
            from src.temporal_residual import TemporalCaseEncoder

            self.encoder = TemporalCaseEncoder(hidden, True)
        else:
            self.encoder = None
        self.pair = nn.Sequential(nn.Linear(44 + (2 * hidden if graph else 0), hidden),
                                  nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, a, b, embeddings=None):
        if embeddings is not None:
            left, right = embeddings[a], embeddings[b]
            x = torch.cat((x, left * right, (left - right).abs()), dim=1)
        return self.pair(x).squeeze(1)


def make_rows(data, years, seed, mixture):
    result = {}
    for year in years:
        e, v, store, logits = data.year(year)
        keys, labels = training_keys(e, store['y'], seed * 10000 + year, mixture)
        if not len(keys):
            continue
        a, b = keys // e['n'], keys % e['n']
        x = data.features(e, v, store, logits, keys)
        logp = -np.logaddexp(0., -logits)
        result[year] = (x, labels, a, b, (logp[a] + logp[b]).astype(np.float32))
    return result


def fit_neural(rows, specification, seed, epochs, graphs=None, hidden=24, learning_rate=.003,
               negative_batch=1536, auxiliary_weight=.2, model_factory=None):
    objective, _, strength = specification
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = (model_factory or (lambda graph, width: PairNet(graph=graph, hidden=width)))(graphs is not None, hidden)
    scaler = StandardScaler().fit(np.concatenate([row[0] for row in rows.values()]))
    mean = torch.tensor(scaler.mean_, dtype=torch.float32)
    scale = torch.tensor(scaler.scale_, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.001)
    batches = {}
    for year, (x, y, a, b, activity) in rows.items():
        y = torch.from_numpy(y)
        batches[year] = ((torch.from_numpy(x) - mean) / scale, y, torch.from_numpy(a),
                         torch.from_numpy(b), torch.from_numpy(activity),
                         np.flatnonzero(y.numpy()), np.flatnonzero(1 - y.numpy()))
    history = []
    for epoch in range(epochs):
        name = 'warmup' if epoch < min(4, epochs // 2) else objective
        total = 0.
        for year in rng.permutation(list(batches)):
            x, y, a, b, activity, positive, negative = batches[year]
            take = np.r_[positive, rng.choice(negative, min(len(negative), negative_batch), replace=False)]
            if not len(take):
                continue
            optimizer.zero_grad(set_to_none=True)
            embeddings = model.encoder(graphs[year]) if graphs is not None else None
            raw = model(x[take], a[take], b[take], embeddings)
            labels = y[take]
            bce = F.binary_cross_entropy_with_logits(raw, labels, reduction='none')
            if name == 'warmup':
                loss = bce.mean()
            elif name == 'cross_entropy':
                loss = (bce * (1. + (strength - 1.) * labels)).mean()
            elif name == 'focal':
                loss = (bce * (-torch.expm1(-bce)).square() * (1. + (strength - 1.) * labels)).mean()
            else:
                loss = bce.mean()
                if len(positive) and len(take) > len(positive):
                    final = activity[take] + F.logsigmoid(raw)
                    rank = ranking_loss(name, final[:len(positive)], final[len(positive):],
                                        temperature=strength)
                    # Keep the conditional head anchored while optimizing ranking.
                    loss = rank + auxiliary_weight * bce.mean()
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite training loss for {name}')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item()
        history.append(total / len(batches))
    return dict(model=model.eval(), mean=mean, scale=scale, loss=history, seed=seed,
                years=list(batches), objective=specification, hidden=hidden,
                learning_rate=learning_rate, negative_batch=negative_batch, auxiliary_weight=auxiliary_weight)


def prepare():
    from src import literature_winners as lw, v2_features as vf, v3_activity as va
    from src import v4_experiment as v4, v4_features as f4

    CACHE.mkdir(parents=True, exist_ok=True)
    cases = pd.read_parquet(SOURCE)
    examples, extras, store = {}, {}, {}
    for year in range(1991, 2026):
        e = examples[year] = lw.make_example(cases, year)
        if year < 1996:
            continue
        extras[year] = vf.build(cases, e)
        cx = f4.company_extra(cases, e)
        profile = f4.section_profile(cases, e)
        store[year] = dict(
            X2=va.rich_company_features(cases, e), y=va.active_labels(cases, e),
            cx=cx, P=profile, aff=f4.section_affinity(profile, e['linked'], e['n']),
            lb=f4.linked_brands(e, cx),
        )
        print('Prepared historical features', year, e['n'], flush=True)
    logits = v4.rolling_activity(store, examples)
    path = CACHE / 'prepared.pkl'
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as output:
        pickle.dump((examples, extras, store, logits), output, protocol=5)
    temporary.replace(path)
    fp.atomic_json(CACHE / 'source.json', dict(sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest()))


class Data:
    def __init__(self):
        from src.v4_experiment import features
        from src.temporal_residual import graph_sequence

        self.features = features
        self.graph_sequence = graph_sequence
        self.source_sha256 = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        cache_source = json.loads((CACHE / 'source.json').read_text())
        if cache_source['sha256'] != self.source_sha256:
            raise ValueError('Prepared features use a different dataset. Run --prepare again.')
        self.cases = pd.read_parquet(SOURCE)
        with (CACHE / 'prepared.pkl').open('rb') as f:
            self.examples, self.extras, self.store, self.logits = pickle.load(f)
        self.graphs = {}

    def year(self, year):
        return self.examples[year], self.extras[year], self.store[year], self.logits[year]

    def graph(self, year):
        if year not in self.graphs:
            with torch.inference_mode(False):
                self.graphs[year] = self.graph_sequence(
                    self.cases, self.examples[year]['names'], year, 3,
                )
        return self.graphs[year]


def fit_tree(data, cutoff, seed, first_only):
    import lightgbm as lgb

    from src.v5_experiment import PARAMS, both_active_rows
    from src.v6_anypair import rows_any

    make = both_active_rows if first_only else rows_any
    rng = np.random.default_rng(seed)
    parts = [make(year, data.examples, data.extras, data.store, data.logits, rng)
             for year in range(1998, cutoff)]
    x, y = (np.concatenate(a) for a in zip(*parts))
    return lgb.LGBMClassifier(random_state=seed, **PARAMS).fit(x, y).booster_


def scorer(data, year, entries, trees=(), oracle=False):
    e, v, store, logits = data.year(year)
    logp = -np.logaddexp(0., -logits)
    from src.any_pair_tree_scores import compile_references

    tree_predictors = compile_references(trees, CACHE / 'compiled')
    graph_states = {}
    with torch.inference_mode():
        for name, entry in entries.items():
            encoder = entry['model'].encoder
            if encoder is not None:
                graph_states[name] = encoder(data.graph(year))

    @torch.inference_mode()
    def score(keys):
        a, b = keys // e['n'], keys % e['n']
        activity = 0. if oracle else logp[a] + logp[b]
        x = data.features(e, v, store, logits, keys)
        z = torch.from_numpy(x)
        ai, bi = torch.from_numpy(a), torch.from_numpy(b)
        output = {}
        for name, entry in entries.items():
            model = entry['model']
            raw = model((z - entry['mean']) / entry['scale'], ai, bi, graph_states.get(name))
            output[name] = activity + F.logsigmoid(raw).numpy().astype(np.float64)
        for name, predict in tree_predictors.items():
            output[name] = activity - np.logaddexp(0., -predict(x))
        return output

    return score


def oracle_metrics(data, year, score, first_only=()):
    from sklearn.metrics import average_precision_score

    e, _, store, _ = data.year(year)
    keys = active_keys(e['n'], store['y'])
    repeat = np.isin(keys, e['linked'])
    positive = np.isin(keys, np.array(sorted(e['positive_all'])))
    rows = []
    for model, values in score(keys).items():
        for task, mask in (('any', np.ones(len(keys), dtype=bool)),
                           ('first_time', ~repeat), ('repeat', repeat)):
            if model in first_only and task != 'first_time':
                continue
            rows.append(dict(model=model, population=task, candidates=int(mask.sum()),
                             positives=int(positive[mask].sum()),
                             average_precision=float(average_precision_score(positive[mask], values[mask]))))
    return rows


def save_neural(entry, path):
    torch.save({**{k: v for k, v in entry.items() if k != 'model'},
                'graph': entry['model'].encoder is not None,
                'state_dict': entry['model'].state_dict()}, path)


def validate_fold(data, year, epochs, references, graph, folder, started):
    validation = year - 1
    dev = range(1998, validation)
    keys = {m: make_rows(data, dev, 42, m) for m in ('activity', 'mixed')}
    entries = {}
    for name, spec in VALIDATION_SPECS.items():
        entries[name] = fit_neural(keys[spec[1]], spec, 42, epochs)
        print(year, 'fit validation', name, round(time.monotonic() - started), flush=True)
    del keys
    baseline = [(name, fit_tree(data, validation, 42, name == V5))
                for name in references]
    e = data.examples[validation]
    progress = lambda task, size: print(year, 'validation', task, size,
                                        round(time.monotonic() - started), flush=True)
    vcurves, vrows = evaluate_scores(e, scorer(data, validation, entries, baseline),
                                    first_only=(V5,), progress=progress)
    selected = {group: max(names, key=lambda name: vrows[name]['any']['average_precision'])
                for group, names in GROUPS.items()}
    ranking_groups = [name for name in selected if 'ranking' in name or 'surrogate' in name]
    winner = max(ranking_groups, key=lambda name: vrows[selected[name]]['any']['average_precision'])
    settings = {group: VALIDATION_SPECS[name] for group, name in selected.items()}
    vnames = {group: vrows[name] for group, name in selected.items()}
    vnames.update({name: vrows[name] for name in references})
    diag = oracle_metrics(data, validation, scorer(data, validation, entries, baseline, oracle=True),
                          first_only=(V5,))
    named_curves = {group: vcurves[name] for group, name in selected.items()}
    named_curves.update({name: vcurves[name] for name in references})
    if graph:
        spec = settings[winner]
        graph_name = 'Temporal Graph Neural Network, validation-selected ranking loss'
        graphs = {t: data.graph(t) for t in dev}
        sample = make_rows(data, dev, 42, spec[1])
        gentry = {graph_name: fit_neural(sample, spec, 42, epochs, graphs)}
        gc, gm = evaluate_scores(e, scorer(data, validation, gentry), progress=progress)
        vcurves.update(gc)
        named_curves.update(gc)
        vnames.update(gm)
        diag.extend(oracle_metrics(data, validation, scorer(data, validation, gentry, oracle=True)))
        settings[graph_name] = spec
    final_choice = max(settings, key=lambda name: vnames[name]['any']['average_precision'])
    f1_choice = max(settings, key=lambda name: (vnames[name]['any']['f1'],
                                                 vnames[name]['any']['average_precision']))
    thresholds = {name: {t: row['threshold'] for t, row in views.items()}
                  for name, views in vnames.items()}
    policy = {name: joint_f1_thresholds(curves) for name, curves in named_curves.items()
              if 'any' in curves}
    result = dict(year=validation, settings=settings, validation_selected_models=selected,
                  best_ranking=winner, candidate=final_choice, candidate_f1=f1_choice, all_results=vrows,
                  selected_results=vnames, thresholds=thresholds, joint_f1_policy=policy, curves=vcurves,
                  oracle=diag, training_targets_from=1998, development_through=validation - 1,
                  final_training_through=validation, epochs=epochs,
                  input_sha256=data.source_sha256)
    fp.atomic_json(folder / 'validation.json', result)
    return result


def run_fold(data, year, seeds, epochs, references, graph, resume=False):
    folder = OUT / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    path = folder / 'validation.json'
    if resume:
        result = json.loads(path.read_text())
        if (result['year'] != year - 1 or result['epochs'] != epochs
                or result['input_sha256'] != data.source_sha256
                or (V6 in result['thresholds']) != bool(references)
                or any(m.startswith('Temporal Graph Neural Network') for m in result['settings']) != graph):
            raise ValueError('Saved validation does not match this experiment')
        print(year, 'resuming from frozen validation', flush=True)
    else:
        result = validate_fold(data, year, epochs, references, graph, folder, started)
    settings, thresholds, policy = (result[name] for name in ('settings', 'thresholds', 'joint_f1_policy'))
    fits, trees, reverse = {}, [], {}
    for seed in seeds:
        sample = {m: make_rows(data, range(1998, year), seed, m) for m in ('activity', 'mixed')}
        for name, spec in settings.items():
            is_graph = name.startswith('Temporal Graph Neural Network')
            graphs = {t: data.graph(t) for t in sample[spec[1]]} if is_graph else None
            tag = f'model_{len(fits)}_seed{seed}'
            fits[tag] = fit_neural(sample[spec[1]], spec, seed, epochs, graphs)
            save_neural(fits[tag], folder / (tag + '.pt'))
            reverse[tag] = (name, seed)
            print(year, 'fit test', name, seed, round(time.monotonic() - started), flush=True)
        for name in references:
            tag = f'trees_{len(trees)}_seed{seed}'
            tree = fit_tree(data, year, seed, name == V5)
            tree.save_model(str(folder / (tag + '.txt')))
            trees.append((tag, tree))
            reverse[tag] = (name, seed)
        del sample
    fp.atomic_json(folder / 'checkpoints.json', reverse)
    chosen = {tag: thresholds[name] for tag, (name, _) in reverse.items()}
    first_only = [tag for tag, (name, _) in reverse.items() if name == V5]
    progress = lambda task, size: print(year, 'test', task, size,
                                       round(time.monotonic() - started), flush=True)
    joint = {tag: policy[name] for tag, (name, _) in reverse.items() if name in policy}
    curves, metrics = evaluate_scores(data.examples[year], scorer(data, year, fits, trees),
                                      chosen, first_only=first_only, progress=progress,
                                      additional_thresholds=joint)
    out, policy_out = [], []
    for tag, views in metrics.items():
        name, seed = reverse[tag]
        out.extend(dict(model=name, seed=seed, year=year, population=t, **row)
                   for t, row in views.items())
        if tag in joint:
            policy_out.extend(dict(model=name, seed=seed, year=year, population=t, **row)
                              for t, row in decision_policy(curves[tag], joint[tag]).items())
    fp.atomic_json(folder / 'test.json', dict(rows=out, curves=curves, joint_policy_rows=policy_out))
    print(year, 'completed all candidate scores', round(time.monotonic() - started), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', type=int, nargs='+', choices=YEARS, default=YEARS)
    parser.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=SEEDS)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--graph', action='store_true')
    parser.add_argument('--references', action='store_true')
    parser.add_argument('--resume', action='store_true', help='reuse saved validation selections')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        if args.prepare:
            prepare()
            return
        data = Data()
        for year in args.years:
            run_fold(data, year, args.seeds, args.epochs,
                     (V5, V6) if args.references else (), args.graph, args.resume)


if __name__ == '__main__':
    main()
