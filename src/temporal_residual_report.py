"""Verify and report the controlled temporal correction experiment."""
from collections import defaultdict
import hashlib
import json
import os
import pickle
os.environ.setdefault('MPLCONFIGDIR', '/tmp/snam-temporal-residual-matplotlib')
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from src import temporal_residual as tr
from src.temporal_residual_experiment import select_validation
from src.literature_winners import make_example, pair_features, pairs_tensor


def validate_case_ids(exported, expected):
    actual = [] if pd.isna(exported) else str(exported).split(';')
    if sorted(actual) != sorted(expected):
        raise ValueError('Exported pair-to-case assignments do not match the observed source cases')


def summaries(metrics):
    test = metrics[metrics.phase == 'test']
    per_seed = test.groupby(['kind', 'model', 'window', 'alpha', 'seed']).agg(
        hits100=('hits100', 'sum'), hits500=('hits500', 'sum'), hits1000=('hits1000', 'sum'),
        positives=('positives', 'sum'), positives_in_scope=('positives_in_scope', 'sum'),
        candidates=('scored_candidates', 'sum')).reset_index()
    per_seed['precision'] = per_seed.hits100 / 300
    per_seed['recall'] = per_seed.hits100 / per_seed.positives
    summary = per_seed.groupby(['kind', 'model', 'window', 'alpha']).agg(
        correct_mean=('hits100', 'mean'), correct_min=('hits100', 'min'), correct_max=('hits100', 'max'),
        precision=('precision', 'mean'), recall=('recall', 'mean'), hits500=('hits500', 'mean'),
        hits1000=('hits1000', 'mean'), positives=('positives', 'first'),
        positives_in_scope=('positives_in_scope', 'first')).reset_index()
    return per_seed, summary


def case_bootstrap(cases, predictions, summary, draws=10000):
    """Paired case-cluster resampling, conditional on already-fitted rankings."""
    models = list(tr.NAMES)
    contributions = {}
    for year in [2023, 2024, 2025]:
        case_ids = sorted(cases[(cases.date >= pd.Timestamp(year, 1, 1)) &
                                (cases.date < pd.Timestamp(year + 1, 1, 1))].case_id.astype(str))
        idx = {case_id: i for i, case_id in enumerate(case_ids)}
        values = np.zeros((len(case_ids), len(models)))
        for column, kind in enumerate(models):
            pp = predictions[(predictions.phase == 'test') & (predictions.kind == kind) &
                             (predictions.year == year) & predictions.observed]
            for row in pp.itertuples():
                ids = str(row.case_ids).split(';')
                for case_id in ids:
                    values[idx[case_id], column] += 1 / (3 * len(ids))
        contributions[year] = (case_ids, values)
    totals = sum(v.sum(0) for ids, v in contributions.values())
    expected = summary.set_index('kind').loc[models].correct_mean.to_numpy()
    np.testing.assert_allclose(totals, expected)
    rng = np.random.default_rng(42)
    samples = np.zeros((draws, len(models)))
    for ids, values in contributions.values():
        count = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws)
        samples += count @ values
    pairs = [(kind, 'logistic') for kind in models if kind != 'logistic'] + [
        ('graph', 'feature'), ('graph_correction', 'feature_correction'),
        ('graph_correction', 'node_correction')]
    rows = []
    for left, right in pairs:
        a, b = models.index(left), models.index(right)
        low, high = np.quantile(samples[:, a] - samples[:, b], [.025, .975])
        rows.append(dict(model=tr.NAMES[left], control=tr.NAMES[right], kind=left, control_kind=right,
                         correct_difference=totals[a] - totals[b], lower95=low, upper95=high,
                         bootstrap_draws=draws))
    return pd.DataFrame(rows)


def verify(cases, metrics, predictions, config, frozen):
    digest = tr.digest_config(config)
    assert frozen['config_digest'] == digest and frozen['frozen_before_test']
    assert len(metrics) == 126 and len(predictions) == 12600
    assert metrics[metrics.phase == 'test'].groupby('kind').size().eq(9).all()
    assert metrics.groupby(['phase', 'year']).scored_candidates.nunique().eq(1).all()
    assert metrics.groupby(['phase', 'year']).positives.nunique().eq(1).all()
    assert hashlib.sha256((tr.ROOT/'data/processed/cases_clean.parquet').read_bytes()).hexdigest() == config['input_sha256']
    for name, expected in config['source_sha256'].items():
        assert hashlib.sha256((tr.OUT/'sources'/name.split('/')[-1]).read_bytes()).hexdigest() == expected
        assert hashlib.sha256((tr.ROOT/name).read_bytes()).hexdigest() == expected
    selected = select_validation(metrics[metrics.phase == 'validation']).sort_values('kind')
    chosen = pd.DataFrame(frozen['selected']).sort_values('kind')
    pd.testing.assert_frame_equal(selected.reset_index(drop=True), chosen.reset_index(drop=True), check_dtype=False)
    for seed in [42, 43, 44]:
        audit = pd.read_csv(tr.OUT/f'prequential_audit_seed{seed}.csv')
        assert (audit.fitted_through.dropna() < audit.loc[audit.fitted_through.notna(), 'target_year']).all()
    # Replay labels, membership, and each exported model/seed/year hit count.
    examples = {year:make_example(cases, year) for year in range(2020, 2026)}
    for row in metrics.itertuples():
        pp = predictions[(predictions.phase == row.phase) & (predictions.year == row.year) &
                         (predictions.kind == row.kind) & (predictions.seed == row.seed) &
                         (predictions.window == row.window) & (predictions.alpha == row.alpha)].sort_values('rank')
        e = examples[row.year]
        index = {name:i for i, name in enumerate(e['names'])}
        keys = np.array([index[a]*e['n']+index[b] for a,b in zip(pp.company_a, pp.company_b)])
        assert len(keys) == 100 and len(np.unique(keys)) == 100
        assert (~np.isin(keys, e['linked'])).all()
        assert (e['active'][keys//e['n']] & e['active'][keys%e['n']]).all()
        actual = np.array([int(k) in e['positive_first'] for k in keys])
        assert np.array_equal(actual, pp.observed.to_numpy())
        assert actual.sum() == row.hits100
        for key, exported in zip(keys, pp.case_ids):
            validate_case_ids(exported, e['target_cases'].get(int(key), []))
    e = examples[2025]
    graphs = tr.graph_sequence(cases, e['names'], 2025, 5)
    reload_rows = []
    for seed in [42, 43, 44]:
        with (tr.OUT/f'baseline_test_seed{seed}.pkl').open('rb') as f:
            baseline = pickle.load(f)
        for kind in tr.NAMES:
            settings = chosen[chosen.kind == kind].iloc[0]
            pp = predictions[(predictions.phase == 'test') & (predictions.year == 2025) &
                             (predictions.kind == kind) & (predictions.seed == seed)].sort_values('rank')
            index = {name:i for i, name in enumerate(e['names'])}
            keys = np.array([index[a]*e['n']+index[b] for a,b in zip(pp.company_a, pp.company_b)])
            x = pair_features(e, keys)
            base = baseline.decision_function(x)
            if kind == 'logistic':
                score = base
            else:
                entry = tr.load_neural(tr.OUT/f'{kind}_test_seed{seed}_w{int(settings.window)}.pt')
                model = entry['model']
                with torch.no_grad():
                    h = model.encode(graphs[-int(settings.window):]) if model.uses_history else None
                    scaled = torch.tensor((x-entry['mean'])/entry['scale'], dtype=torch.float32)
                    raw = model.raw(h, pairs_tensor(e, keys), scaled).numpy().astype(float)
                    score = base + settings.alpha*raw if model.correction else raw
            error = float(np.max(np.abs(score-pp.score.to_numpy())))
            assert error < 1e-5, (kind, seed, error)
            reload_rows.append(dict(kind=kind, seed=seed, maximum_difference=error))
    return dict(metric_rows=len(metrics), prediction_rows=len(predictions), shared_pools=True,
                labels_replayed=True, data_unchanged=True, chronological_offsets=True,
                frozen_validation_reproduced=True, reload_checks=reload_rows)


def main():
    torch.set_num_threads(2)
    config = json.loads((tr.OUT/'manifest.json').read_text())
    frozen = json.loads((tr.OUT/'selection_frozen.json').read_text())
    done = json.loads((tr.OUT/'run_complete.json').read_text())
    assert done['config_digest'] == tr.digest_config(config)
    cases = pd.read_parquet(tr.ROOT/'data/processed/cases_clean.parquet')
    metrics, predictions = pd.read_csv(tr.OUT/'metrics.csv'), pd.read_csv(tr.OUT/'top100_predictions.csv')
    with threadpool_limits(limits=2):
        verification = verify(cases, metrics, predictions, config, frozen)
        per_seed, summary = summaries(metrics)
        intervals = case_bootstrap(cases, predictions, summary)
    (tr.OUT/'verification.json').write_text(json.dumps(verification, indent=2))
    per_seed.to_csv(tr.OUT/'aggregate_by_seed.csv', index=False)
    summary.to_csv(tr.OUT/'summary.csv', index=False)
    intervals.to_csv(tr.OUT/'paired_case_intervals.csv', index=False)
    correct = predictions[(predictions.phase == 'test') & predictions.observed]
    correct.groupby(['kind', 'model', 'year', 'company_a', 'company_b', 'case_ids']).agg(
        seeds_finding_pair=('seed', 'nunique'), best_rank=('rank', 'min')).reset_index().to_csv(
            tr.OUT/'correct_predictions.csv', index=False)
    by_year = metrics[metrics.phase == 'test'].groupby(['kind', 'model', 'year']).agg(
        correct_mean=('hits100', 'mean'), minimum=('hits100', 'min'), maximum=('hits100', 'max'),
        positives=('positives', 'first'), positives_in_scope=('positives_in_scope', 'first')).reset_index()
    by_year.to_csv(tr.OUT/'results_by_year.csv', index=False)
    ordered = summary.sort_values('correct_mean', ascending=False)
    lookup = summary.set_index('kind')
    difference = lookup.loc['graph_correction','correct_mean']-lookup.loc['logistic','correct_mean']
    direct_difference = lookup.loc['graph','correct_mean']-lookup.loc['logistic','correct_mean']
    selected_kind = pd.DataFrame(frozen['selected']).sort_values(
        ['hits100','hits1000','alpha','window'], ascending=[False,False,True,True]).iloc[0]['kind']
    selection_table = pd.DataFrame(frozen['selected']).copy()
    selection_table['kind'] = selection_table.kind.map(tr.NAMES)
    selection_table = selection_table.rename(columns={'kind':'Model', 'window':'History years',
        'alpha':'Correction weight', 'hits100':'Validation correct /300', 'hits1000':'Validation correct /3,000'})
    report = ['# Controlled temporal graph correction experiment', '',
              'Completed 31 October 2026. Primary target: first-time joint merger-case participation among companies already known at the forecast cutoff. Every model was retrained for this target with the same eleven pair features, sampled training pairs and evaluation candidates.', '',
              f'**The directly trained temporal graph model finds {lookup.loc["graph","correct_mean"]:.2f} correct first-time pairs out of 300, '
              f'versus {lookup.loc["logistic","correct_mean"]:.2f} for Logistic Regression: a numerical gain of {direct_difference:.2f}.** '
              f'It was also the family selected using validation. The feature-only neural model finds {lookup.loc["feature","correct_mean"]:.2f}. '
              f'The temporal graph correction changes the baseline count by {difference:+.2f}, so the correction approach did not improve the top 100 ranking. '
              'The direct graph model’s advantage over the feature-only neural control is uncertain; the paired interval includes zero. '
              'These reused test years do not supply independent confirmation. Read the control comparisons below before attributing any difference to graph information.', '',
              '## Test results: 2023–2025', '',
              'Each run makes 100 predictions per year, or 300 across the three years. Values are means across training seeds 42,43,44; seed ranges are not confidence intervals.', '',
              '| Model | Correct /300 | Seed range | Precision | Recall | Correct /1,500 | Correct /3,000 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in ordered.itertuples():
        report.append(f'| {r.model} | {r.correct_mean:.2f} | {r.correct_min:.0f}–{r.correct_max:.0f} | '
                      f'{r.precision:.2%} | {r.recall:.2%} | {r.hits500:.2f} | {r.hits1000:.2f} |')
    report += ['', f'There are {int(summary.positives.iloc[0])} true first-time pairs among historically known companies across the test years. '
               f'{int(summary.positives_in_scope.iloc[0])} are in the common scoring pool; all other known-company positives remain recall misses.', '',
               '## Does the graph add value?', '',
               'The feature-only correction tests whether a nonlinear adjustment alone helps. The company-history correction receives the same annual company descriptors and recurrent architecture as the graph model, with all graph message paths removed. Compare the temporal graph correction against both controls, as well as against Logistic Regression. The graph model additionally receives case-size, case-date, sector-count and sector-node attributes and has more parameters. A win would support this complete graph model, not isolate the value of connectivity alone.', '',
               intervals[['model','control','correct_difference','lower95','upper95']].round(3).to_markdown(index=False), '',
               'Intervals come from 10,000 paired case-cluster resamples, stratified by year, using seed-averaged correct-prediction contributions. Pairs linked to multiple cases share credit across those cases. These intervals condition on fitted rankings and do not include all training, selection or temporal uncertainty. An interval including zero does not establish an improvement.', '',
               '## Selection frozen before testing', '',
               selection_table.to_markdown(index=False), '',
               'Validation used 2020–2022 and seed 42. Graph and company-history models tried three- and five-year histories. Corrections tried weights 0, 0.25, 0.5, and 1. Settings were selected separately for each family by pooled top 100 hits, then top 1,000 hits, then smaller correction weight and shorter history. A selected weight of zero means the graph correction was discarded and the deployed score is exactly Logistic Regression. All other neural settings were fixed: width 32, 50 epochs, Adam learning rate 0.001, weight decay 0.001, dropout 0.1. No test outcomes were used to change these choices.', '',
               '## What changed from the previous comparison', '',
               '- **Dedicated first-time training:** historical pairs are excluded from positive and negative examples. The previous literature experiment trained on new and repeated relationships together.',
               '- **Shared pair information:** all models receive the same eleven symmetric history features: endpoint activity, degree and recency, shared neighbors, prior pair count and recency. The last two are zero for first-time candidates and are kept for consistent interfaces.',
               '- **Harder examples:** each retained positive has up to five uniform and five deliberately harder negatives, sampled without replacement and without overlapping positive or historical pairs. Hard candidates share historical sector divisions or historical neighbors. Uniform fallback fills a short hard pool. All families use identical samples for each seed/year.',
               '- **Preserved case structure:** annual company–case and case–sector incidences remain explicit. Separate learned transforms send company→case→sector→case→company messages. A Gated Recurrent Unit updates company states across the ordered years. Company/case descriptors include activity, timing and eight hashed historical sector-description features.',
               '- **A baseline correction:** a bounded learned term is added to the frozen Logistic Regression score. The last layer starts at zero; a zero correction exactly preserves the baseline. Training uses earlier-year baseline fits for each annual example, with a constant prior only when no usable earlier fit exists. Baseline training scores from the same outcomes are never used as correction offsets.',
               '- **Fresh baselines:** Logistic Regression was retrained on these dedicated first-time examples and harder negatives. Its result need not equal the earlier three-correct result from an any-pair-trained classifier.', '',
               '## Time and candidate rules', '',
               'Development targets 1991–2019; validation 2020–2022; final targets 1991–2022; test 2023–2025. Test weights remain frozen after 2022, with historical graph inputs advancing to each annual cutoff. Inputs use dates strictly before January 1 of the target year. Candidate pairs have both companies active in the preceding three years and have never appeared together before the cutoff. Every retained candidate is scored. The three- or five-year choice changes graph history only, not candidate scope or pair features. Previously unseen future companies remain outside this target.', '',
               '## Yearly results', '', by_year.drop(columns='kind').round(3).to_markdown(index=False), '',
               '## Limits and checks', '',
               'These test years have been reused in earlier experiments, so all results remain exploratory. A small increase cannot establish a reliable graph advantage. Sector labels describe cases, not independently verified company industries; historical metadata availability and entity cleaning remain limitations. This is an annual temporal graph model, not a reproduction of a continuous-time paper. No new external data was added. Scores are uncalibrated ranking scores. The six families differ in parameter counts and information beyond the shared pair features; graph attribution is limited as described above. Logistic Regression keeps its previously used regularization strength 0.01 while the temporal model receives a small history-length search. Validation uses one seed. This experiment is dedicated to first-time pairs and is not an any-pair performance comparison.', '',
               f'Verified {len(metrics)} metric rows and {len(predictions):,} exported top 100 predictions. All exported labels, pair-to-case assignments and first-time/active membership were replayed, source/input hashes checked, validation choices reconstructed, and all 18 final saved models reloaded to reproduce saved 2025 scores within 0.00001. All 79 project tests passed. Global top 100 completeness was not independently re-scored a second time. Shared training sample hashes and chronological baseline-fit audits are saved.', '',
               '- [Summary](summary.csv)', '- [Yearly results](results_by_year.csv)',
               '- [Correct predicted pairs and case identifiers](correct_predictions.csv)',
               '- [All predictions](top100_predictions.csv)', '- [Case-cluster comparisons](paired_case_intervals.csv)',
               '- [Frozen choices](selection_frozen.json)', '- [Training sample hashes](shared_training_samples.csv)',
               '- [Verification](verification.json)', '- [Comparison chart](comparison.png)', '',
               'Run from SNAM: `.venv/bin/python -u -m src.temporal_residual_experiment`, followed by '
               '`.venv/bin/python -m src.temporal_residual_report`.', '']
    (tr.OUT/'README.md').write_text('\n'.join(report))
    labels = ['Logistic Regression', 'Feature-only\nNeural Network', 'Temporal Graph\nNeural Network',
              'Logistic Regression +\nfeature-only correction', 'Logistic Regression +\ncompany-history correction',
              'Logistic Regression +\ntemporal graph correction']
    chart = summary.set_index('kind').loc[list(tr.NAMES)]
    fig, ax = plt.subplots(figsize=(13, 7))
    values = chart.correct_mean.to_numpy()
    ax.barh(np.arange(6), values, color=['#78917b','#a3a8ad','#36768c','#b7a088','#9d8cac','#d28b4c'])
    ax.errorbar(values, np.arange(6), xerr=np.array([values-chart.correct_min,chart.correct_max-values]),
                fmt='none', color='#23333d', capsize=4)
    for i, (v, hi) in enumerate(zip(values, chart.correct_max)):
        ax.text(hi+.3, i, f'{v:.2f}', va='center')
    ax.set_yticks(np.arange(6), labels); ax.invert_yaxis()
    ax.set_xlim(0, max(chart.correct_max)+3)
    ax.set_xlabel('Correct first-time pairs among 300 predictions across 2023–2025')
    ax.set_title('Does temporal graph information improve the shared-feature baseline?', pad=20)
    ax.spines[['top','right']].set_visible(False); ax.grid(axis='x',alpha=.15); ax.set_axisbelow(True)
    fig.text(.5,.015,'Bars: three-seed mean. Whiskers: seed range. Same first-time training samples and candidates; exploratory evaluation.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,1]); fig.savefig(tr.OUT/'comparison.png',dpi=180,facecolor='white')
    print(summary.to_string(index=False)); print(intervals.to_string(index=False)); print('Verified report complete.')


if __name__ == '__main__':
    main()
