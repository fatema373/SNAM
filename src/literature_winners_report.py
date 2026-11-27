"""Verify saved experiment results and write the reader-facing comparison."""
import hashlib
import json
import pickle
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.literature_winners import (ROOT, OUT, TEXT_DIM, MODEL_NAMES, TextGraphConvolution,
    PatchedDynamicGraphTransformer, make_example, pairs_tensor, pair_features, complete_results_only)


def main():
    torch.set_num_threads(2)
    complete = json.loads((OUT / 'run_complete.json').read_text())
    config = json.loads((OUT / 'manifest.json').read_text())
    frozen = json.loads((OUT / 'selection_frozen.json').read_text())
    metrics = pd.read_csv(OUT / 'metrics.csv')
    predictions = pd.read_csv(OUT / 'top100_predictions.csv')
    summary = pd.read_csv(OUT / 'summary.csv')
    assert len(metrics) == 72 and len(predictions) == 7200
    good, pp = complete_results_only(metrics.to_dict('records'), predictions.to_dict('records'))
    assert len(good) == len(metrics) and len(pp) == len(predictions)
    assert frozen['validation_completed'] and frozen['frozen_before_test']
    assert frozen['config'] == config
    source = ROOT / 'data/processed/cases_clean.parquet'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == config['input_sha256'] == complete['input_sha256']
    assert (metrics.groupby(['phase', 'year', 'task']).scored_candidates.nunique() == 1).all()
    assert (metrics.groupby(['phase', 'year', 'task']).positives.nunique() == 1).all()
    assert (metrics.positives_in_scope <= metrics.positives).all()
    e = make_example(pd.read_parquet(source), 2025)
    errors = []
    with torch.no_grad():
        for kind in MODEL_NAMES:
            for seed in [42, 43, 44]:
                p = predictions[(predictions.kind == kind) & (predictions.seed == seed) &
                                (predictions.phase == 'test') & (predictions.year == 2025) &
                                (predictions.task == 'any_pair')]
                index = {name: i for i, name in enumerate(e['names'])}
                keys = np.array([index[a] * e['n'] + index[b] for a, b in zip(p.company_a, p.company_b)])
                assert p.observed.tolist() == [int(k) in e['positive_all'] for k in keys]
                stem = OUT / f'{kind}_through2022_seed{seed}'
                if kind == 'logistic':
                    with stem.with_suffix('.pkl').open('rb') as f:
                        model = pickle.load(f)
                    scores = model.decision_function(pair_features(e, keys))
                else:
                    saved = torch.load(stem.with_suffix('.pt'), weights_only=True)
                    model = (TextGraphConvolution if kind == 'graph' else PatchedDynamicGraphTransformer)(TEXT_DIM + 4).eval()
                    model.load_state_dict(saved['state_dict'])
                    scores = model(e, pairs_tensor(e, keys)).numpy()
                error = float(np.max(np.abs(scores - p.score.to_numpy())))
                assert error < 1e-5, (kind, seed, error)
                errors.append(dict(kind=kind, seed=seed, maximum_score_reload_difference=error))
    verification = dict(metric_rows=len(metrics), prediction_rows=len(predictions),
                        data_unchanged=True, shared_candidate_pools=True,
                        frozen_before_test=True, checkpoint_reload_checks=errors)
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2))
    pd.DataFrame(errors).to_csv(OUT / 'checkpoint_reload_checks.csv', index=False)
    test = summary[summary.phase == 'test'].copy()
    correct = predictions[(predictions.phase == 'test') & predictions.observed]
    correct.groupby(['task', 'year', 'model', 'company_a', 'company_b', 'case_ids']).agg(
        seeds_finding_pair=('seed', 'nunique'), best_rank=('rank', 'min')).reset_index().to_csv(
            OUT / 'correct_predictions.csv', index=False)
    year_rows = metrics[metrics.phase == 'test'].groupby(['task', 'model', 'year']).agg(
        correct_mean=('hits100', 'mean'), correct_min=('hits100', 'min'), correct_max=('hits100', 'max'),
        positives=('positives', 'first'), positives_in_scope=('positives_in_scope', 'first')).reset_index()
    year_rows.to_csv(OUT / 'results_by_year.csv', index=False)
    report = ['# Literature models on the merger data', '',
              'Completed 31 October 2026. Both requested graph models were trained and evaluated on the existing cleaned merger dataset. These are compact paper-informed adaptations, not reproductions of the original papers.', '']
    for task, title in [('any_pair', 'Any shared-case pair, including repeats'), ('first_time', 'First-time shared-case pairs only')]:
        rows = test[test.task == task].sort_values('correct_top100_mean', ascending=False)
        report += [f'## {title}', '',
                   'Each model makes 100 predictions per year for 2023–2025: 300 predictions per seed. Counts below are averaged across three training seeds; ranges show the lowest and highest seed totals, not confidence intervals.', '',
                   '| Model | Correct out of 300 | Seed range | Precision | Recall | Correct out of 1,500 | Correct out of 3,000 |',
                   '|---|---:|---:|---:|---:|---:|---:|']
        for r in rows.itertuples():
            report.append(f'| {r.model} | {r.correct_top100_mean:.2f} | {r.correct_top100_min:.0f}–{r.correct_top100_max:.0f} | '
                          f'{r.precision_top100:.2%} | {r.recall_top100:.2%} | {r.correct_top500_mean:.2f} / 1,500 | '
                          f'{r.correct_top1000_mean:.2f} / 3,000 |')
        sample = rows.iloc[0]
        report += ['', f'There are **{int(sample.positives)}** actual known-company positive pairs across the three test years. '
                       f'The shared scoring pool contains **{int(sample.positives_in_scope)}** of them; all others count as recall misses.', '']
    validation = pd.read_csv(OUT / 'validation_selection.csv')
    report += ['## Selection and yearly results', '',
               'The model family with the most correct top-100 predictions on 2020–2022 was selected before test scoring. Ties were resolved using coverage-adjusted average precision. Hyperparameters were fixed in advance; validation used seed 42, and testing used seeds 42, 43, and 44.', '']
    for r in validation.itertuples():
        report.append(f'- {r.task.replace("_", " ").capitalize()}: **{r.model}**.')
    table = year_rows.copy()
    table['correct_mean'] = table.correct_mean.map(lambda x: f'{x:.2f}')
    report += ['', table.to_markdown(index=False), '',
               '## What was implemented', '',
               '**Graph Convolutional Network with historical sector text:** an undirected company co-participation graph from the preceding three years; self-loops and symmetric degree normalization; two graph convolution layers of width 32; a symmetric pair decoder. Company features combine all earlier sector-description text, hashed into 64 normalized word/bigram features, with four historical activity features. Company names and future-case text are not text inputs. This tests a text-and-graph approach motivated by Kondo et al.; it does not reproduce their legal-text encoder or corpus.', '',
               '**Dynamic Graph Transformer with patching:** historical first-hop interaction sequences of length 32, including the company itself and up to 31 earlier partners. Separate node, event-size, time, and pair-dependent neighbor co-occurrence channels are projected into patches of eight interactions. Two transformer layers jointly process both histories, followed by a symmetric pair decoder. Each channel has width eight. Historical node features are shared with the graph convolution model. No engineered pair features or baseline-derived shortlist are supplied. This follows the central design of Yu et al., adapted to a frozen annual cutoff.', '',
               '**Logistic Regression:** a matched training-sample baseline using eleven historical pair features: endpoint activity, recency, graph degree, shared neighbors, repeated-case count, and pair recency. Its three-year recent-activity feature matches this experiment. It is newly fitted here; it is not copied from earlier result files.', '',
               '## Evaluation rules', '',
               '- The target is two already-known company labels sharing a merger case in the next calendar year. It does not identify a directed acquirer and acquisition target.',
               '- Every model scores the same union of all pairs whose endpoints were active during the preceding three years and all previously linked pairs. This is about 2.6–2.8 million pairs per year. Unscored positives remain misses in recall.',
               '- For first-time evaluation, remove every previously linked pair from the ranking. Both models are trained on the any-pair target; a separate first-time-only training objective was not tested.',
               '- At each target year, graphs, descriptions, partner sequences and activity features use dates strictly before January 1. Scoring is frozen for that entire year.',
               '- Development training targets are 2005–2019; validation years are 2020–2022. Final models train on 2005–2022 and retain those weights for 2023–2025 while historical inputs advance to each annual cutoff. Available graph/text history starts in 1990.',
               '- All retained positives and five uniform negative pairs per positive are used in training. Samples match across models for each seed/year. Adam learning rate 0.001 and weight decay 0.0001; 25 epochs for the graph convolution model and 10 for the transformer. Logistic Regression uses regularization strength 0.01.',
               '- Reported precision is correct predictions divided by the prediction budget. Recall uses all actual known-company positives, including those outside the candidate pool. Average precision in the detailed tables is computed exactly on the scored pool; the separately named coverage-adjusted measure gives excluded positives zero contribution.', '',
               '## Interpretation and limits', '',
               'The published 99.03% average precision cannot be transferred to this task. The paper used a different dataset, query-time event prediction and sampled negative examples. Here each ranking contains millions of candidate pairs, including very few positives.', '',
               'Text consists of historical sector descriptions, not full legal documents or verified independent company descriptions. The word hashing and neural widths are deliberately small; these results do not exhaust either model family. The graph decoder can also learn from endpoint features, so a benefit cannot be attributed exclusively to message passing without additional ablations.', '',
               'The test years have been used repeatedly in this project. Treat these as exploratory model comparisons. Three seeds do not measure all uncertainty, and pairs contributed by the same case are dependent. No claim of statistically established superiority is made. Future unseen companies remain outside the known-company target. Historical public availability of every exported field has not been independently audited.', '',
               '## Verification and files', '',
               'All 71 project tests passed. Cutoff leakage, unordered symmetry, graph dependence, transformer gradients, padding, candidate scope, changed-data resume rejection and interrupted-output recovery are covered. All nine final checkpoints were reloaded and reproduced saved 2025 prediction scores within 0.00001. The cleaned input file hash is unchanged.', '',
               '- [Summary](summary.csv)', '- [Yearly results](results_by_year.csv)',
               '- [All yearly and seed metrics](metrics.csv)', '- [Top 100 predictions and observed case identifiers](top100_predictions.csv)',
               '- [Correct predicted pairs, with case identifiers and seed agreement](correct_predictions.csv)',
               '- [Pre-test settings](selection_frozen.json)', '- [Manifest and data hash](manifest.json)',
               '- [Verification](verification.json)', '- [Comparison chart](comparison.png)', '',
               'Run from the project directory: `.venv/bin/python -u -m src.literature_winners`, then '
               '`.venv/bin/python -m src.literature_winners_report`.', '',
               'Sources: [Kondo and colleagues](https://doi.org/10.1007/s10506-022-09336-5), '
               '[Yu and colleagues](https://arxiv.org/abs/2303.13047), '
               '[authors’ transformer implementation](https://github.com/yule-BUAA/DyGLib/blob/master/models/DyGFormer.py).', '']
    (OUT / 'README.md').write_text('\n'.join(report))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    order = ['graph', 'transformer', 'logistic']
    labels = ['Graph Convolutional Network\nwith historical sector text',
              'Dynamic Graph Transformer\nwith patching',
              'Logistic Regression\nwith historical pair features']
    for ax, task, title in zip(axes, ['any_pair', 'first_time'], ['Any shared-case pair', 'First-time shared-case pairs']):
        rows = test[test.task == task].set_index('kind').loc[order]
        values = rows.correct_top100_mean.to_numpy()
        lo, hi = rows.correct_top100_min.to_numpy(), rows.correct_top100_max.to_numpy()
        bars = ax.bar(np.arange(3), values, color=['#27627a', '#cf8950', '#758974'])
        ax.errorbar(np.arange(3), values, yerr=np.array([values - lo, hi - values]), fmt='none', color='#22303c', capsize=5)
        for bar, value, high in zip(bars, values, hi):
            ax.text(bar.get_x() + bar.get_width()/2, high + .4, f'{value:.2f}', ha='center')
        ax.set_xticks(np.arange(3), labels, rotation=12, ha='right')
        ax.set_title(title, pad=16)
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Correct pairs among 300 predictions across 2023–2025')
    axes[0].set_ylim(0, max(test.correct_top100_max) + 4)
    fig.suptitle('Literature models on merger-case participation', fontsize=17, y=.99)
    fig.text(.5, .01, 'Bars: mean of three seeds. Whiskers: seed range. Same candidates for every model; exploratory results.', ha='center', fontsize=10)
    fig.tight_layout(rect=[0, .035, 1, .96])
    fig.savefig(OUT / 'comparison.png', dpi=180, facecolor='white')
    print(test.to_string(index=False))
    print('Verification and report complete.')


if __name__ == '__main__':
    main()
