"""Tables for the public-benchmark trial (results/analysis/benchmarks): reproduction of the paper methods against
their published scores, and our model against them, under the DyGLib protocol.

Our model's historical-negative weight is chosen per dataset on validation only, by the rule used for the merger data
(lowest mean rank of validation average precision under random, historical and inductive negatives; ties by random).
The feature-only control is chosen the same way among its own settings.

Run: uv run --extra temporal python -m src.benchmark_report
"""
import json

import numpy as np
import pandas as pd

from src import dyglib_benchmark as db

NAMES = {'tgn': 'Temporal Graph Network', 'dygformer': 'DyGFormer', 'edgebank': 'EdgeBank',
         'partner': 'Partner-Choice Temporal Graph Neural Network (ours)',
         'control': 'Same model without the graph encoder (control)'}
NEG = {'random': 'random', 'historical': 'historical', 'inductive': 'inductive'}


def runs():
    rows = []
    for name in db.DATASETS:
        folder = db.OUT / name
        for path in sorted(folder.glob('*_seed*.json')):
            r = json.loads(path.read_text())
            family = r['model'].split('_')[0]
            for s, m in r['test'].items():
                rows.append(dict(dataset=name, family=family, setting=r['model'], seed=r['seed'], negatives=s,
                                 test_ap=m['ap'], test_auc=m['auc'], best_epoch=r['best_epoch'],
                                 epochs_run=len(r['history']), epochs=r.get('epochs'),
                                 **{f'val_{k}_ap': v['ap'] for k, v in r['validation'].items()}))
        eb = folder / 'edgebank.json'
        if eb.exists():
            for r in json.loads(eb.read_text()):
                if r['reported_by_dyglib']:
                    rows.append(dict(dataset=name, family='edgebank', setting=r['setting'], seed=-1,
                                     negatives=r['negatives'], test_ap=r['ap'], test_auc=r['auc']))
    return pd.DataFrame(rows)


def select(df, family):
    """Validation-only choice of our model's setting per dataset (mean rank over the three negative types)."""
    sub = df[(df.family == family) & (df.negatives == 'random')]
    chosen = {}
    for name, g in sub.groupby('dataset'):
        val = g.groupby('setting')[[f'val_{s}_ap' for s in db.STRATEGIES if f'val_{s}_ap' in g]].mean()
        if val.shape[1] < len(db.STRATEGIES):
            continue
        rank = val.rank(ascending=False).mean(axis=1)
        order = pd.DataFrame(dict(rank=rank, tie=-val['val_random_ap'])).sort_values(['rank', 'tie'])
        chosen[name] = order.index[0]
    return chosen


def main():
    df = runs()
    out = db.OUT
    df.to_csv(out / 'all_runs.csv', index=False)
    chosen = {f: select(df, f) for f in ('partner', 'control')}
    keep = df[~df.family.isin(chosen) | df.apply(lambda r: chosen.get(r.family, {}).get(r.dataset) == r.setting,
                                                    axis=1)]
    summary = keep.groupby(['dataset', 'negatives', 'family']).agg(
        ap=('test_ap', 'mean'), ap_sd=('test_ap', lambda x: x.std(ddof=1) if len(x) > 1 else 0.),
        auc=('test_auc', 'mean'), runs=('test_ap', 'size'), setting=('setting', 'first')).reset_index()
    summary['published_ap'] = [
        db.PUBLISHED_AP[r.family][r.negatives][db.DATASETS.index(r.dataset)] if r.family in db.PUBLISHED_AP else np.nan
        for _, r in summary.iterrows()]
    summary['gap_to_published'] = summary.ap - summary.published_ap
    summary.to_csv(out / 'summary.csv', index=False)
    (out / 'selected_settings.json').write_text(json.dumps(chosen, indent=1))

    lines = []
    for name in db.DATASETS:
        s = summary[summary.dataset == name]
        if s.empty:
            continue
        lines += [f'### {db.LABEL[name]}', '',
                  '| Model | Random: ours (published) | Historical: ours (published) | Inductive: ours (published) |',
                  '|---|---:|---:|---:|']
        for fam in ('tgn', 'dygformer', 'edgebank', 'partner', 'control'):
            cells = []
            for neg in db.STRATEGIES:
                r = s[(s.family == fam) & (s.negatives == neg)]
                if r.empty:
                    cells.append('not run')
                    continue
                r = r.iloc[0]
                txt = f'{r.ap:.2f}' + (f' ± {r.ap_sd:.2f}' if r.runs > 1 else '')
                if pd.notna(r.published_ap):
                    txt += f' ({r.published_ap:.2f})'
                cells.append(txt)
            if any(c != 'not run' for c in cells):
                lines.append(f'| {NAMES[fam]} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    (out / 'tables.md').write_text('\n'.join(lines))
    print('\n'.join(lines))
    print(json.dumps(chosen, indent=1))


if __name__ == '__main__':
    main()
