"""Replay pairing trees with activity estimated from dated, task-specific case histories."""
import argparse
import hashlib
from itertools import combinations
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import any_pair_loss_trial as apl, full_population as fp
from src.any_pair_loss_metrics import counts_at_levels
from src.any_pair_tree_scores import compile_references
from src.recall_reference import select_threshold

OUT = fp.ROOT / 'results/analysis/task_activity'
PUBLIC_DATES = OUT.parent / 'recall_research/case_publication_dates.csv'
TASKS = {'first_time': (apl.V5, .0086), 'repeat': (apl.V6, .05085)}
MODES = ('reference', 'publication_activity', 'task_activity', 'role_activity')
MODEL_NAMES = {'reference': 'Frozen Gradient-Boosted Trees',
               'publication_activity': 'Gradient-Boosted Trees with Publication-Dated Activity',
               'task_activity': 'Gradient-Boosted Trees with Task-Specific Activity',
               'role_activity': 'Gradient-Boosted Trees with Task-Specific Role Activity'}
FIRST_YEAR = 1998


def observed_history(cases, year):
    cutoff = pd.Timestamp(year, 1, 1)
    return cases[(cases.date < cutoff) & (cases.available < cutoff)]


def target_records(cases, example):
    """Attach role and task indicator to each observable case-company target."""
    year, n = example['year'], example['n']
    idx = {c: i for i, c in enumerate(example['names'])}
    linked = set(example['linked'])
    records = []
    for row in cases[cases.date.dt.year == year].itertuples():
        if pd.isna(row.available):
            continue
        members = [idx[name] for name in dict.fromkeys(row.companies) if name in idx]
        lead = idx.get(row.companies[0])
        for a in members:
            records.append((row.available, 0, a))
        for a, b in combinations(sorted(members), 2):
            label = 4 if a * n + b in linked else 1
            for node in (a, b):
                records.append((row.available, label, node))
                records.append((row.available, label + (1 if node == lead else 2), node))
    return records


class ActivityInputs:
    def __init__(self, data, years):
        from src.v3_activity import rich_company_features

        cases = data.cases.merge(
            pd.read_csv(PUBLIC_DATES, usecols=['case_id', 'earliest_dated_publication'],
                        parse_dates=['earliest_dated_publication']),
            on='case_id', validate='one_to_one')
        assert len(cases) == len(data.cases)
        # Missing publication dates contribute neither activity features nor historical fitted labels.
        cases['available'] = cases.date.where(cases.date > cases.earliest_dated_publication,
                                              cases.earliest_dated_publication)
        cases[['phase2', 'remedies']] = False
        self.x, self.records, self.visible = {}, {}, {}
        for year in years:
            history = observed_history(cases, year)
            e = data.examples[year]
            n = e['n']
            index = {name: i for i, name in enumerate(e['names'])}
            visible = {index[name] for cs in history.companies for name in cs}
            # Rich descriptors use e['linked'] for neighbour aggregates. Restrict that input to
            # observed cases while retaining the canonical company indexing.
            keys = {a*n+b for cs in history.companies
                    for a,b in combinations(sorted({index[name] for name in cs}), 2)}
            dated = {**e, 'linked': np.array(sorted(keys), dtype=np.int64)}
            self.x[year] = rich_company_features(history, dated)
            self.visible[year] = np.isin(np.arange(n), list(visible))
            self.records[year] = target_records(cases, e)

    def fit(self, year, seed, workdir):
        from lightgbm import LGBMClassifier

        cutoff = pd.Timestamp(year, 1, 1)
        training_years = range(FIRST_YEAR, year)
        x = np.concatenate([self.x[y][self.visible[y]] for y in training_years])
        ys = []
        for t in training_years:
            labels = np.zeros((len(self.x[t]), 7), dtype=np.uint8)
            for available, label, node in self.records[t]:
                if available < cutoff:
                    labels[node, label] = 1
            ys.append(labels[self.visible[t]])
        labels = np.concatenate(ys)
        predictions = []
        for i, y in enumerate(labels.T):
            if len(np.unique(y)) != 2:
                raise ValueError(f'Missing classes for activity target {i} in {year}')
            learner = LGBMClassifier(n_estimators=150, num_leaves=12, learning_rate=.06,
                                     min_child_samples=50, subsample=.8, subsample_freq=1,
                                     colsample_bytree=.8, reg_lambda=5, n_jobs=2,
                                     random_state=seed, verbosity=-1)
            model = learner.fit(x, y).booster_
            model.save_model(str(workdir/f'activity_{year}_{seed}_{i}.txt'))
            logp = -np.logaddexp(0., -model.predict(self.x[year], raw_score=True))
            # Unpublished identities remain in the legacy evaluation denominator with a common
            # unseen-company score from the fitting labels. No company attributes used for them.
            logp[~self.visible[year]] = np.log(y.mean())
            predictions.append(logp)
        result = np.asarray(predictions)
        np.save(workdir/f'activity_{year}_{seed}.npy', result)
        return result


def scoring_function(data, year, task, heads, trees):
    example, extra, store, original_logit = data.year(year)
    reference = -np.logaddexp(0., -original_logit)
    predictors = compile_references(trees, apl.CACHE/'compiled')
    n = example['n']
    first = 1 if task == 'first_time' else 4
    tagged = {'publication_activity': 0, 'task_activity': first}

    def predict(keys):
        a, b = keys // n, keys % n
        x = data.features(example, extra, store, original_logit, keys)
        original = reference[a] + reference[b]
        output = {}
        for seed, tables in heads.items():
            conditional = -np.logaddexp(0., -predictors[seed](x))
            output[(seed, 'reference')] = conditional + original
            # Average log-scores with the original activity term, holding pairing fixed.
            for variant, index in tagged.items():
                term = tables[index, a] + tables[index, b]
                output[(seed, variant)] = conditional + (original + term) / 2
            lead, other = tables[first+1], tables[first+2]
            roles = np.logaddexp(np.logaddexp(lead[a]+other[b], other[a]+lead[b]),
                                 other[a]+other[b]) - np.log(3.)
            output[(seed, 'role_activity')] = conditional + (original + roles) / 2
        return output
    return predict


def evaluate(example, task, scorer, thresholds=None):
    positives = fp.positives(example, task)
    positive_scores = scorer(positives)
    levels = {k: fp.score_levels(s, None if thresholds is None else thresholds[k])
              for k, s in positive_scores.items()}
    counts = {k: np.zeros(len(v), dtype=np.int64) for k, v in levels.items()}
    seen = 0
    ordinals = fp.candidate_ordinals(example, task, positives)
    for i, keys in enumerate(fp.candidate_batches(example, task), 1):
        local = (ordinals >= seen) & (ordinals < seen + len(keys))
        for k, scores in scorer(keys).items():
            if not np.isfinite(scores).all():
                raise ValueError('Nonfinite scores')
            if local.any() and not np.array_equal(
                    scores[ordinals[local] - seen], positive_scores[k][local]):
                raise ValueError('Positive scores differ between the prepass and the full pass')
            counts[k] += counts_at_levels(scores, levels[k])
        seen += len(keys)
        if i % 100 == 0:
            print(example['year'], task, f'{seen:,} pairs scored', flush=True)
    assert seen == fp.candidate_count(example, task)
    return {k: fp.ranking_curve(positive_scores[k], levels[k], counts[k], seen)
            for k in levels}


def fit_archived_tree(data, year, seed, model, validation):
    from lightgbm import Booster

    if validation:
        return apl.fit_tree(data, year-1, seed, model == apl.V5)
    folder = apl.OUT / str(year)
    checkpoints = json.loads((folder/'checkpoints.json').read_text())
    tag = next(name for name, value in checkpoints.items() if value == [model, seed])
    return Booster(model_file=str(folder/f'{tag}.txt'))


def replay(data, year, task, validation_activity, test_activity):
    out = OUT/f'{year}_{task}'
    out.mkdir(parents=True, exist_ok=True)
    frozen = out/'validation.json'
    if frozen.exists():
        validation = json.loads(frozen.read_text())
        choice = validation['thresholds']
    else:
        trees = [(42, fit_archived_tree(data, year, 42, TASKS[task][0], validation=True))]
        eval_val = evaluate(data.examples[year-1], task, scoring_function(data, year-1, task, validation_activity, trees))
        floor = TASKS[task][1]
        choice = {k[1]: select_threshold(c, floor)[2] for k,c in eval_val.items()}
        fp.atomic_json(frozen, dict(year=year-1, task=task, precision_floor=floor,
                                    thresholds=choice, curves={k[1]:c for k,c in eval_val.items()}))
        print(year, task, 'thresholds saved', flush=True)
    trees = [(seed, fit_archived_tree(data, year, seed, TASKS[task][0], validation=False)) for seed in apl.SEEDS]
    chosen = {(seed, variant): choice[variant] for seed in apl.SEEDS for variant in MODES}
    curves = evaluate(data.examples[year], task, scoring_function(data, year, task, test_activity, trees), chosen)
    rows = []
    for (seed, variant), c in curves.items():
        threshold = choice[variant]
        j = c['levels'].index(threshold)
        metrics = fp.confusion_metrics(c['true_positive'][j], c['predicted_counts'][j], c['positives'], c['total'])
        rows.append(dict(year=year, seed=seed, task=task, variant=variant, model=MODEL_NAMES[variant],
                         threshold=threshold, average_precision=c['average_precision'],
                         candidates=c['total'], positives=c['positives'], **metrics))
    fp.atomic_json(out/'test.json', dict(
        rows=rows, curves={f'{seed}_{variant}':c for (seed,variant),c in curves.items()},
        case_sha256=data.source_sha256,
        publication_sha256=hashlib.sha256(PUBLIC_DATES.read_bytes()).hexdigest()))
    print(year, task, 'test complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('year', type=int, choices=apl.YEARS)
    parser.add_argument('--task', choices=TASKS)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        base = apl.Data()
        folder = OUT / str(args.year)
        folder.mkdir(parents=True, exist_ok=True)
        inputs = ActivityInputs(base, range(FIRST_YEAR, args.year+1))
        validation_activity = {42: inputs.fit(args.year-1, 42, folder)}
        test_activity = {seed: inputs.fit(args.year, seed, folder) for seed in apl.SEEDS}
        for task in ('repeat', 'first_time') if args.task is None else (args.task,):
            replay(base, args.year, task, validation_activity, test_activity)
