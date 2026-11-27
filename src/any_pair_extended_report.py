"""Audit and report the expanded search without selecting on forecast outcomes."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from src.any_pair_loss_trial import PairNet

from src import full_population as fp
from src.any_pair_loss_report import summarize

OUT = fp.ROOT / 'results/analysis/any_pair_extended'


def main():
    rows, choices, audit, checkpoint_count = [], [], [], 0
    for year in (2015, 2020, 2025):
        folder = OUT / str(year)
        for checkpoint in folder.glob('*_seed*.pt'):
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            model = PairNet(hidden=saved['hidden'], graph=saved['graph'])
            model.load_state_dict(saved['state_dict'])
            assert max(saved['years']) == year - 1
            assert all(torch.isfinite(v).all() for v in saved['state_dict'].values())
            checkpoint_count += 1
        validation = json.loads((folder / 'validation.json').read_text())
        assert validation['validation_year'] == year - 1
        for rule, selected in validation['selections'].items():
            metrics = validation['metrics'][selected]['any']
            choices.append(dict(year=year, rule=rule, selected=selected, **metrics))
        for seed in (42, 43, 44):
            result = json.loads((folder / f'test_seed{seed}.json').read_text())
            assert len(result['rows']) == 9
            for row in result['rows']:
                name, task = row['selected'], row['population']
                threshold = validation['metrics'][name][task]['threshold']
                curve = result['curves'][name][task]
                assert threshold == row['threshold']
                index = curve['levels'].index(threshold)
                expected = fp.confusion_metrics(curve['true_positive'][index],
                    curve['predicted_counts'][index], curve['positives'], curve['total'])
                assert all(expected[k] == row[k] for k in expected)
                assert np.isclose(np.dot(np.diff(np.r_[0, curve['recall']]), curve['precision']),
                                  row['average_precision'], atol=1e-15, rtol=1e-12)
            for name, views in result['curves'].items():
                for key in ('total', 'positives'):
                    assert views['any'][key] == views['first_time'][key] + views['repeat'][key]
            rows.extend(result['rows'])
            audit.append(dict(year=year, seed=seed, metrics=len(result['rows'])))
    data = pd.DataFrame(rows)
    seeds, summary = summarize(data)
    data.to_csv(OUT / 'metrics.csv', index=False)
    seeds.to_csv(OUT / 'seed_summary.csv', index=False)
    summary.to_csv(OUT / 'summary.csv', index=False)
    pd.DataFrame(choices).to_csv(OUT / 'validation_selections.csv', index=False)
    fp.atomic_json(OUT / 'verification.json', dict(evaluations=len(rows), checkpoints_reloaded=checkpoint_count, runs=audit))
    print(summary.to_string(index=False))
    print(pd.DataFrame(choices)[['year', 'rule', 'selected', 'f1', 'average_precision']].to_string(index=False))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    folder = OUT / '2025'
    validation = json.loads((folder / 'validation.json').read_text())
    result = json.loads((folder / 'test_seed42.json').read_text())
    display = dict(validation['selections'])
    display['Version 6'] = 'Version 6 activity × pairing'
    for ax, task in zip(axes, ('any', 'first_time', 'repeat')):
        for label, name in display.items():
            curve = result['curves'][name][task]
            ax.step(curve['recall'], curve['precision'], where='pre', label=label)
        ax.set(title={'any':'All pairs','first_time':'First-time pairs','repeat':'Repeated pairs'}[task],
               xlabel='Recall', yscale='log', xlim=(0,1))
        ax.legend(fontsize=7)
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Precision')
    fig.suptitle('2025 forecast, seed 42, full eligible populations')
    fig.savefig(OUT / 'precision_recall.png', dpi=150)


if __name__ == '__main__':
    main()
