"""Summarize the 20-feature merger comparison over the 2015, 2020 and 2025 forecasts and seeds 42-44.

Models: quantum and classical Partner-Choice Temporal Graph Neural Networks (src/quantum_compact_merger_trial.py),
the feature-only partner-choice control and Joint Logistic Regression with validation-selected C
(src/matched20_baselines.py). All use the same 20 pair features and full-population scoring.
"""

import csv
import json
import statistics
from pathlib import Path

OUT = Path('results/analysis/quantum_partner_choice_20_three_forecasts')
YEARS = (2015, 2020, 2025)
SEEDS = (42, 43, 44)
NAMES = {
    'quantum': 'Quantum Partner-Choice Temporal Graph Neural Network (six simulated qubits)',
    'classical': 'Classical Partner-Choice Temporal Graph Neural Network',
    'control': 'Feature-only partner-choice network (matched control)',
    'logistic': 'Joint Logistic Regression (20 features, validation-selected C)',
}
COUNTS = ('candidates', 'positives', 'true_positive', 'false_positive', 'false_negative', 'predicted_positive')
POPULATIONS = ('any', 'first_time', 'repeat')


def rate(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def load(key, year, seed):
    """Returns (validation metrics, {population: test metrics}, extra) or None if the run is missing."""
    if key in ('quantum', 'classical'):
        path = OUT / str(year) / f'{key}_seed{seed}.json'
        if not path.exists():
            return None
        r = json.loads(path.read_text())
        assert r['test_year'] == year and r['validation_year'] == year - 1 and r['seed'] == seed
        return r['validation'], dict(any=r['test'], **r['test_diagnostics']), {}
    path = OUT / str(year) / 'baselines' / f'baselines_seed{seed}.json'
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    assert r['year'] == year and r['validation_year'] == year - 1 and r['seed'] == seed
    if key == 'control':
        name = 'control_h05'
        return r['validation'][name], dict(any=r['test'][name], **r['test_diagnostics'][name]), {}
    # Logistic Regression: choose C over the main grid and the extension pass by validation AP only.
    ext = path.with_name(f'baselines_ext_seed{seed}.json')
    if ext.exists():
        e = json.loads(ext.read_text())
        assert e['year'] == year and e['seed'] == seed
        for part in ('validation', 'test', 'test_diagnostics'):
            r[part] = r[part] | e[part]
    grid = [k for k in r['validation'] if k.startswith('logistic_')]
    name = max(grid, key=lambda k: r['validation'][k]['average_precision'])
    return r['validation'][name], dict(any=r['test'][name], **r['test_diagnostics'][name]), dict(
        selected_setting=name, extension_run=ext.exists())


def main():
    yearly, by_seed, summary = [], [], []
    for key, name in NAMES.items():
        runs = {}
        for year in YEARS:
            for seed in SEEDS:
                loaded = load(key, year, seed)
                if loaded is None:
                    continue
                validation, test, extra = loaded
                runs[year, seed] = test
                for population in POPULATIONS:
                    m = test[population]
                    yearly.append(dict(model=name, year=year, seed=seed, population=population,
                                       validation_year=year - 1, threshold=m['threshold'],
                                       validation_average_precision=validation['average_precision'],
                                       average_precision=m['average_precision'], precision=m['precision'],
                                       recall=m['recall'], f1=m['f1'], **{c: m[c] for c in COUNTS},
                                       selected_setting=extra.get('selected_setting', '')))
        complete = [s for s in SEEDS if all((y, s) in runs for y in YEARS)]
        for population in POPULATIONS:
            seed_rows = []
            for seed in complete:
                ms = [runs[y, seed][population] for y in YEARS]
                summed = {c: sum(m[c] for m in ms) for c in COUNTS}
                pooled = rate(summed['true_positive'], summed['false_positive'], summed['false_negative'])
                row = dict(model=name, population=population, seed=seed,
                           mean_average_precision=statistics.mean(m['average_precision'] for m in ms),
                           **{f'ap_{y}': m['average_precision'] for y, m in zip(YEARS, ms)},
                           mean_f1=statistics.mean(m['f1'] for m in ms),
                           pooled_precision=pooled[0], pooled_recall=pooled[1], pooled_f1=pooled[2], **summed)
                seed_rows.append(row)
                by_seed.append(row)
            if not seed_rows:
                continue
            fields = ['mean_average_precision', *(f'ap_{y}' for y in YEARS), 'mean_f1', 'pooled_precision',
                      'pooled_recall', 'pooled_f1', 'true_positive', 'false_positive', 'false_negative']
            out = dict(model=name, population=population, seeds=' '.join(map(str, complete)), runs=len(seed_rows))
            for f in fields:
                values = [r[f] for r in seed_rows]
                out[f] = statistics.mean(values)
                out[f'{f}_sd'] = statistics.stdev(values) if len(values) > 1 else 0.0
            out['ap_seed_min'] = min(r['mean_average_precision'] for r in seed_rows)
            out['ap_seed_max'] = max(r['mean_average_precision'] for r in seed_rows)
            summary.append(out)

    # Paired difference against each comparator, per seed and forecast (same seed and year).
    paired = []
    for other in ('classical', 'control', 'logistic'):
        for subject in ('quantum', 'classical') if other != 'classical' else ('quantum',):
            if subject == other:
                continue
            diffs = []
            for year in YEARS:
                for seed in SEEDS:
                    a, b = load(subject, year, seed), load(other, year, seed)
                    if a and b:
                        diffs.append(a[1]['any']['average_precision'] - b[1]['any']['average_precision'])
            if diffs:
                paired.append(dict(model=NAMES[subject], compared_with=NAMES[other], pairs=len(diffs),
                                   mean_ap_difference=statistics.mean(diffs),
                                   wins=sum(d > 0 for d in diffs), losses=sum(d < 0 for d in diffs)))

    for path, rows in (('yearly.csv', yearly), ('by_seed_average_over_forecasts.csv', by_seed),
                       ('summary_over_forecasts_and_seeds.csv', summary), ('paired_differences.csv', paired)):
        if rows:
            with (OUT / path).open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    for row in summary + paired:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == '__main__':
    main()
