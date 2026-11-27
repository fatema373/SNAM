"""Verify and summarize completed any-pair loss runs."""
import json

import numpy as np
import pandas as pd

from src import full_population as fp
from src.any_pair_loss_metrics import decision_policy
from src.any_pair_loss_trial import OUT, SEEDS, V5, V6, YEARS

OLD = fp.ROOT / 'results/analysis/v2_full_population'
METRICS = ['average_precision', 'precision', 'recall', 'f1', 'true_positive',
           'false_positive', 'false_negative', 'true_negative', 'predicted_positive']


def load_results(out):
    tests, validation, diagnostic, policies, recommendations = [], [], [], [], {}
    for year in YEARS:
        folder = out / str(year)
        spec = json.loads((folder / 'validation.json').read_text())
        raw = json.loads((folder / 'test.json').read_text())
        names = json.loads((folder / 'checkpoints.json').read_text())
        for tag, views in raw['curves'].items():
            model, seed = names[tag]
            for population, curve in views.items():
                row = next(r for r in raw['rows'] if
                           (r['model'], r['seed'], r['population']) == (model, seed, population))
                expected = spec['thresholds'][model][population]
                if row['threshold'] != expected:
                    raise ValueError(f'Unfrozen threshold for {year} {tag} {population}')
                threshold_index = curve['levels'].index(expected)
                confusion = fp.confusion_metrics(
                    curve['true_positive'][threshold_index], curve['predicted_counts'][threshold_index],
                    curve['positives'], curve['total'],
                )
                if any(row[k] != v for k, v in confusion.items()):
                    raise ValueError(f'Confusion counts do not match curve for {year} {tag} {population}')
                ap = np.dot(np.diff(np.r_[0., curve['recall']]), curve['precision'])
                if not np.isclose(row['average_precision'], ap, rtol=1e-12, atol=1e-15):
                    raise ValueError(f'Average precision does not match curve for {year} {tag} {population}')
            if 'any' in views:
                for key in ('total', 'positives'):
                    if views['any'][key] != views['repeat'][key] + views['first_time'][key]:
                        raise ValueError(f'Population partition does not match for {year} {tag}')
        for tag, views in raw['curves'].items():
            model, seed = names[tag]
            if model not in spec['joint_f1_policy']:
                continue
            expected = decision_policy(views, spec['joint_f1_policy'][model])
            for view, metrics in expected.items():
                actual = next(r for r in raw['joint_policy_rows'] if
                              (r['model'], r['seed'], r['population']) == (model, seed, view))
                if any(actual[k] != v for k, v in metrics.items()):
                    raise ValueError(f'Combined decision policy mismatch for {year} {tag} {view}')
        rows = raw['rows']
        policies.extend(raw['joint_policy_rows'])
        for model in sorted({r['model'] for r in rows}):
            if {r['seed'] for r in rows if r['model'] == model} != set(SEEDS):
                raise ValueError(f'Missing final seeds for {year} {model}')
        tests.extend(rows)
        options = [m for m in spec['selected_results'] if m != V5]
        selected_all = max(options,
                           key=lambda name: spec['selected_results'][name]['any']['average_precision'])
        selected_f1_all = max(options, key=lambda name: (spec['selected_results'][name]['any']['f1'],
                                                        spec['selected_results'][name]['any']['average_precision']))
        recommendations[year] = {
            criterion: dict(model=model, thresholds=spec['thresholds'][model],
                            joint_f1_policy=spec['joint_f1_policy'][model],
                            checkpoints={
                                str(seed): str(folder / (tag + ('.txt' if tag.startswith('trees_') else '.pt')))
                                for tag, (name, seed) in names.items() if name == model
                            })
            for criterion, model in (('combined_average_precision', selected_all),
                                     ('combined_validation_f1', selected_f1_all))
        }
        for label, selection in (
            ('Validation-selected any-pair model, including Version 6', selected_all),
            ('Validation-F1-selected any-pair model, including Version 6', selected_f1_all),
            ('Validation-selected new pairing model', spec['candidate']),
            ('Validation-F1-selected new pairing model', spec['candidate_f1']),
            ('Feature-only Neural Network, matched ranking loss', spec['best_ranking']),
        ):
            tests.extend(dict(r, model=label, fold_model=r['model']) for r in rows if r['model'] == selection)
            policies.extend(dict(r, model=label, fold_model=r['model'])
                            for r in raw['joint_policy_rows'] if r['model'] == selection)
        validation.extend(dict(year=year - 1, forecast_year=year, model=model, population=task,
                               selected=model == spec['candidate'], **r)
                          for model, views in spec['selected_results'].items() for task, r in views.items())
        for r in spec['oracle']:
            model = next((m for m, key in spec['validation_selected_models'].items()
                          if key == r['model']), r['model'])
            diagnostic.append(dict(r, model=model, year=year - 1, forecast_year=year))
    frames = tuple(pd.DataFrame(rows) for rows in (tests, validation, diagnostic, policies))
    return (*frames, recommendations)


def historical_references():
    data = pd.read_csv(fp.ROOT / 'results/analysis/joint_all_models/all_metrics.csv')
    data = data[(data.phase == 'test') & (data.kind == 'logistic')].copy()
    data['population'] = data['view'].replace({'combined': 'any'})
    data['model'] = 'Joint Logistic Regression, October reference'
    return data[['model', 'year', 'seed', 'population', 'threshold', 'candidates',
                 'positives', *METRICS]]


def verify_earlier_versions(rows):
    old5 = pd.read_csv(OLD / 'first_time_v5_results.csv').rename(columns={'forecast_year': 'test_year'})
    old5['population'] = 'first_time'
    old5['model'] = V5
    old6 = pd.read_csv(OLD / 'anypair_v6_results.csv').rename(columns={'forecast_year': 'test_year'})
    old6['model'] = V6
    keys = ['model', 'test_year', 'seed', 'population']
    before = pd.concat((old5, old6))[keys + ['average_precision', 'candidates', 'positives']]
    after = rows[rows.model.isin([V5, V6])].rename(columns={'year': 'test_year'})
    joined = before.merge(after, on=keys, suffixes=('_saved', '_retrained'), validate='one_to_one')
    if len(joined) != len(before) or len(joined) != len(after):
        raise ValueError('Missing or extra Version 5/6 comparison rows')
    for name in ('candidates', 'positives'):
        if not (joined[f'{name}_saved'] == joined[f'{name}_retrained']).all():
            raise ValueError(f'{name} changed since the archived run')
    joined['average_precision_delta'] = (joined['average_precision_retrained']
                                          - joined['average_precision_saved'])
    return joined[keys + ['average_precision_saved', 'average_precision_retrained',
                          'average_precision_delta', 'candidates_saved', 'positives_saved']]


def summarize(data, ranking=True):
    columns = METRICS if ranking else METRICS[1:]
    seed_rows = []
    for (model, population, seed), group in data.groupby(['model', 'population', 'seed']):
        tp = group.true_positive.sum()
        predicted = group.predicted_positive.sum()
        positives = group.positives.sum()
        candidates = group.candidates.sum()
        row = dict(model=model, population=population, seed=seed,
                   **fp.confusion_metrics(tp, predicted, positives, candidates))
        if ranking:
            row['average_precision'] = group.average_precision.mean()
        seed_rows.append(row)
    seeds = pd.DataFrame(seed_rows)
    means = seeds.groupby(['model', 'population'])[columns].mean().reset_index()
    if not ranking:
        return seeds, means
    spread = seeds.groupby(['model', 'population']).average_precision.agg(['min', 'max']).reset_index()
    return seeds, means.merge(spread, on=['model', 'population'])


def plot_curves(out):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    year = YEARS[-1]
    folder = out / str(year)
    spec = json.loads((folder / 'validation.json').read_text())
    curves = json.loads((folder / 'test.json').read_text())['curves']
    keys = json.loads((folder / 'checkpoints.json').read_text())
    models = {V5: ('Version 5', '#6b7280'), V6: ('Version 6', '#146b64'),
              spec['candidate']: ('Validation-selected model', '#bc4b32')}
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4), layout='constrained')
    for ax, (view, title) in zip(axes, (('any', 'All pairs'), ('first_time', 'First-time pairs'),
                                       ('repeat', 'Repeated pairs'))):
        for tag, views in curves.items():
            model, seed = keys[tag]
            if seed != 42 or model not in models or view not in views:
                continue
            curve = views[view]
            label, color = models[model]
            ax.step(curve['recall'], curve['precision'], where='pre', linewidth=1.5,
                    color=color, label=label)
            ax.axhline(curve['positives'] / curve['total'], color='#bfc4c9',
                       linewidth=.7, linestyle=':')
        ax.set(xlim=(0, 1), xlabel='Recall', title=title, yscale='log')
        ax.grid(alpha=.16)
        ax.legend(loc='upper right', fontsize=8)
    axes[0].set_ylabel('Precision')
    fig.suptitle(f'Full-population precision–recall, {year} forecast, seed 42', fontsize=14)
    fig.savefig(out / 'precision_recall_2025.png', dpi=150)
    plt.close(fig)


def main():
    test, validation, oracle, policies, recommendations = load_results(OUT)
    replay = verify_earlier_versions(test)
    test = pd.concat((test, historical_references()), ignore_index=True)
    seeds, summary = summarize(test)
    test.to_csv(OUT / 'metrics_by_year_and_seed.csv', index=False)
    validation.to_csv(OUT / 'validation_thresholds.csv', index=False)
    oracle.to_csv(OUT / 'known_activity_validation.csv', index=False)
    seeds.to_csv(OUT / 'metrics_by_seed.csv', index=False)
    summary.to_csv(OUT / 'summary.csv', index=False)
    replay.to_csv(OUT / 'version_5_6_replay.csv', index=False)
    policies.to_csv(OUT / 'joint_f1_policy_by_year_and_seed.csv', index=False)
    _, policy_summary = summarize(policies, ranking=False)
    policy_summary.to_csv(OUT / 'joint_f1_policy_summary.csv', index=False)
    fp.atomic_json(OUT / 'model_selections.json', recommendations)
    plot_curves(OUT)
    print(summary[['model', 'population', 'average_precision', 'precision', 'recall', 'f1']].to_string(index=False))


if __name__ == '__main__':
    main()
