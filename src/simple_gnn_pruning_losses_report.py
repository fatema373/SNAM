"""Tables and exportable figure for the minimal GNN pruning/loss experiment."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.simple_gnn_pruning_losses import OUT, ROOT, LOSSES, WINDOWS

LABELS = {'bce': 'Plain BCE', 'weighted_bce': 'Weighted BCE', 'focal': 'Focal'}


def build_report(destination=OUT):
    manifest = json.loads((destination/'manifest.json').read_text())
    metrics = pd.read_csv(destination/'metrics_by_year.csv')
    summary = pd.read_csv(destination/'aggregate_metrics.csv')
    test = summary[summary.phase == 'test'].copy()
    y2025 = metrics[(metrics.phase == 'test') & (metrics.year == 2025)]
    test = test.merge(y2025[['window', 'loss', 'hits100', 'first_hits100', 'precision100', 'recall100']],
                      on=['window', 'loss'], suffixes=('_pooled', '_2025'))
    table = test[['window', 'loss', 'hits100_2025', 'precision100_2025', 'recall100_2025',
                  'hits100_pooled', 'first_hits100_pooled', 'hits500', 'hits1000']].sort_values(['window', 'loss'])
    table.to_csv(destination/'comparison.csv', index=False)
    predictions = pd.read_csv(destination/'top1000_predictions.csv')
    correct = predictions[(predictions.phase == 'test') & predictions.observed & (predictions['rank'] <= 100)].copy()
    from itertools import combinations
    cases = pd.read_parquet(ROOT/'data/processed/cases_clean.parquet')
    case_ids = {}
    for row in cases[cases.year.isin([2023, 2024, 2025])].itertuples():
        for a, b in combinations(sorted(set(row.companies)), 2):
            case_ids.setdefault((row.year, a, b), []).append(str(row.case_id))
    correct['case_ids'] = ['|'.join(sorted(set(case_ids[(r.year, r.company_a, r.company_b)]))) for r in correct.itertuples()]
    correct.to_csv(destination/'correct_top100_predictions.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = ['#4361ae', '#009c87', '#db8750']
    for axis, column, title in zip(axes, ['hits100_pooled', 'hits100_2025'],
                                   ['2023–2025: 100 predictions per year', '2025: 100 predictions']):
        for i, (loss, color) in enumerate(zip(LOSSES, colors)):
            values = table[table.loss == loss].set_index('window').loc[WINDOWS, column].to_numpy()
            bars = axis.bar(np.arange(4)+(i-1)*.24, values, .24, label=LABELS[loss], color=color)
            axis.bar_label(bars, padding=3, fontsize=9)
        axis.set_xticks(np.arange(4), [str(w) for w in WINDOWS])
        axis.set_xlabel('Years of graph and sector history')
        axis.set_ylabel('Correct pairs')
        axis.set_title(title, fontsize=11, pad=15)
        axis.set_ylim(0, max(3, table[column].max()*1.35))
        axis.spines[['top', 'right']].set_visible(False)
        axis.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        axis.grid(axis='y', alpha=.18)
        axis.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle('Simple GCN–GRU with division-or-missing-history pruning', fontsize=14)
    fig.tight_layout()
    fig.savefig(destination/'loss_history_comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    selected = manifest['selection']
    chosen = test[(test.window == selected['window']) & (test.loss == selected['loss'])].iloc[0]
    coverage = y2025[y2025.loss == 'bce'][['window', 'full_candidates', 'candidates', 'candidate_reduction',
                                         'positives', 'retained_positives', 'filter_recall']].sort_values('window')
    validation = summary[summary.phase == 'validation'][['window', 'loss', 'hits100', 'hits500', 'hits1000']]
    baseline = ROOT/'results/analysis/temporal_graph_full_history'
    baseline_text = ''
    if (baseline/'manifest.json').exists():
        previous = json.loads((baseline/'manifest.json').read_text())
        input_hash = manifest['sha256']['data/processed/cases_clean.parquet']
        if previous.get('input_sha256') == input_hash:
            prior = pd.read_csv(baseline/'metrics.csv')
            baseline_text = ('\n## Earlier unpruned simple GNN\n\n'
                'The earlier full-history simple GNN used the same input file and plain BCE. '
                'Its saved 2025 top 100 results are below. The new runs change training and evaluation '
                'candidate filtering; weighted/focal runs also change the loss. This is a contextual '
                'comparison, not a fresh paired replay of the old checkpoints.\n\n' +
                prior[['window', 'hits_at_100', 'precision_at_100', 'recall_at_100']].to_markdown(index=False)+'\n')
    text = f'''# Simple GNN: logical pruning × loss × history

Completed all 12 settings: 1/3/5/10-year history × plain BCE, weighted BCE and focal loss. There are 24 new fits: 12 development fits and 12 final fits. **The model is the original minimal two-layer GCN + GRUCell + symmetric MLP, with no explicit historical pair features or sector-enriched graph edges.**

Validation selected **{selected['window']}-year {LABELS[selected['loss']]}** ({selected['hits100']}/300 validation hits). This frozen setting finds **{int(chosen.hits100_pooled)}/300** across 2023–2025 and **{int(chosen.hits100_2025)}/100** in 2025. Every setting is shown below; test results do not replace the validation choice. Single-seed results on reused evaluation years are exploratory.

## Test comparison

`hits100_pooled` is correct pairs in 300 predictions, 100 per year across 2023–2025. `hits500`/`hits1000` use 500/1000 predictions per year. Precision and recall are fractions. Recall includes all eligible known-endpoint positives, including those discarded by pruning.

{table.to_markdown(index=False)}

![Loss and history comparison](loss_history_comparison.png)

## Logical pruning and 2025 coverage

Keep a pair if the companies share at least one historical sector division **or either company has no division profile**. Two companies with known, disjoint profiles are excluded, even if they shared a case previously. Profiles use only case dates in [Y-W,Y), as do graph inputs. The rule is fixed from the earlier pruning work; it is not retuned here.

{coverage.to_markdown(index=False)}

These counts explain how much pruning removes before the neural ranking. Unknown-profile fallback may keep many pairs. Case sectors are derived participation information, not verified company industries; mixed source-code revisions are not harmonized.

## Loss definitions

- Plain BCE: `binary_cross_entropy_with_logits`.
- Weighted BCE: positive terms multiplied by 5, negative terms unchanged.
- Focal: `alpha_t * (1-p_t)^gamma * BCE`, with positive alpha = .25, negative alpha = .75, gamma = 1. This matches the new GNN loss comparison, rather than the separately tuned logistic model.

## Matched protocol

Hidden 16; 20 epochs; Adam learning rate .01, weight decay .0001; seed 42; 2 CPU threads. These are the simple full-history GNN's original settings. No dropout, explicit pair-history decoder features, feature ablation, or added change inputs. Sector metadata controls eligibility only; the graph keeps its original company/case/sector/regulation construction.

Development targets 1991–2019 and validation 2020–2022. After validation selection was written, each setting was refit on 1991–2022 and held fixed for all 2023–2025 test years. For a later target, its graph inputs may include earlier test-year observations; fitted weights remain frozen through 2022. Available graphs begin in 1990; early windows are shortened without padding.

For each year/window, use all retained positives and up to 20 uniformly sampled retained negatives per positive. Losses share exact pair identities and initial model weights, checked by hashes. Initial state is reset to seed 42 for every fit. Training loss numbers have different weighting/scales and should not be compared directly across loss families.

Company identity eligibility and repeat labels use all history before the target year. The target includes repeated and first-time shared-case relationships, not acquisition direction. Companies never observed before the target are excluded. At evaluation every retained pair is scored; negative sampling is used only in training. Rankings use score then alphabetical pair order. Selection uses pooled validation hits100, then hits1000, then smaller window, then loss name.

## Validation

{validation.to_markdown(index=False)}
{baseline_text}
## Verification

The unit tests check temporal isolation, filter coverage, stable loss values/gradients, matched initialization, graph learning, and saved-model score symmetry/reloading. The [saved-output audit](audit_saved_results.py) independently reconstructs sector profiles, candidate counts and labels; verifies all exported ranking metrics; reloads all 24 checkpoints and checks 720 saved scores. Its results are in [verification.json](verification.json). The audit does not independently rerank the entire retained population.

## Files and rerun

- [Notebook](../../../notebooks/simple_gnn_pruning_losses.ipynb)
- [Experiment implementation](../../../src/simple_gnn_pruning_losses.py)
- [Correct top100 pairs and case IDs](correct_top100_predictions.csv)
- [Comparison table](comparison.csv), [yearly metrics](metrics_by_year.csv), [pooled metrics](aggregate_metrics.csv)
- [Frozen selection](selection_before_test.json), [source/data hashes and protocol](manifest.json)
- [Matched samples and learning checks](learning_checks.csv), [training counts](training_samples.csv), [graph counts](graph_counts.csv)
- [Top 1000 predictions per setting/year](top1000_predictions.csv); `model_through*_*.pt` and `loss_through*_*.csv` hold fitted states and losses.

From the SNAM directory: `.venv/bin/python -m src.simple_gnn_pruning_losses_report` rebuilds this report. To train again without overwriting this completed run, call `run_experiment(Path("results/analysis/<new-name>"))` in the experiment module under a two-thread PyTorch/threadpool context, then pass that directory to `build_report`.

No 2026 forecast was produced. Scores are not calibrated event probabilities. This study does not establish a generally superior loss or history length.
'''
    (destination/'README.md').write_text(text)
    return metrics, summary, table


if __name__ == '__main__':
    build_report()
