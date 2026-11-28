"""Tables for the German legal citation benchmark (OLD201k, Wendlinger et al. 2025 protocol).

Our model's setting (historical-negative weight) is chosen per cut-off and seed on the pseudo-validation split of
the training graph only, separately for the graph model and for the feature-only control. Scores are averaged over
cut-offs x draws x seeds, as the paper averages over cut-offs x draws.

Run: uv run --extra temporal python -m src.legal_report
"""
import json

import pandas as pd

from src import legal_citation_benchmark as lb

NAMES = {'selected': 'Validation-selected among all six settings of our model (protocol headline)',
         'popularity': 'Visible popularity (untrained, preferential attachment)',
         'court_popularity': 'Court-type popularity (untrained)',
         'partner': 'Partner-Choice Temporal Graph Neural Network (ours, citation version)',
         'control': 'Same model without the temporal graph encoder (control)'}


def load():
    rows = []
    for path in sorted(lb.OUT.glob('cutoff*_seed*.json')):
        rows += json.loads(path.read_text())['rows']
    df = pd.DataFrame(rows)
    df['family'] = df.model.str.split('_').str[0].where(df.model.str.contains('_h'), df.model)
    return df


def selected(df):
    trained = df[df.family.isin(['partner', 'control'])]
    val = trained.groupby(['family', 'cutoff', 'seed', 'model']).val_macro_ap.first().reset_index()
    best = val.loc[val.groupby(['family', 'cutoff', 'seed']).val_macro_ap.idxmax()]
    keep = trained.merge(best[['family', 'cutoff', 'seed', 'model']])
    # the protocol's single choice among all six settings (graph or control, three weights), validation only
    overall = val.loc[val.groupby(['cutoff', 'seed']).val_macro_ap.idxmax()]
    picked = trained.merge(overall[['cutoff', 'seed', 'model']]).assign(family='selected')
    best = pd.concat([best, overall.assign(family='selected')])
    return pd.concat([df[~df.family.isin(['partner', 'control'])], keep, picked]), best


def main():
    df = load()
    df.to_csv(lb.OUT / 'all_runs.csv', index=False)
    chosen, best = selected(df)
    cols = ['macro_ap', 'macro_auc', 'CC_ap', 'CC_auc', 'CL_ap', 'CL_auc', 'micro_ap', 'micro_auc']
    summary = chosen.groupby('family')[cols].mean()
    spread = chosen.groupby(['family', 'seed']).macro_ap.mean().groupby('family').agg(['min', 'max', 'size'])
    per_cutoff = chosen.pivot_table(index='family', columns='cutoff', values='macro_ap', aggfunc='mean')
    summary.join(spread).to_csv(lb.OUT / 'summary.csv')
    per_cutoff.to_csv(lb.OUT / 'macro_ap_by_cutoff.csv')
    best.to_csv(lb.OUT / 'selected_settings.csv', index=False)
    runs = chosen.groupby('family').size()
    lines = ['| Model | Macro AP | Macro ROC-AUC | Case→Case AP | Case→Law AP | Runs (cut-offs × draws × seeds) |',
             '|---|---:|---:|---:|---:|---:|']
    for fam in ('selected', 'partner', 'control', 'popularity', 'court_popularity'):
        if fam in summary.index:
            r = summary.loc[fam]
            lines.append(f'| {NAMES[fam]} | {r.macro_ap:.1f} | {r.macro_auc:.1f} | {r.CC_ap:.1f} | {r.CL_ap:.1f} | '
                         f'{runs[fam]} |')
    for name, (ap, auc) in sorted(lb.PUBLISHED.items(), key=lambda kv: -kv[1][0]):
        t = lb.PUBLISHED_TYPE.get(name, {})
        cc, cl = (f"{t[k]:.1f}" if k in t else 'n/a' for k in ('CC_ap', 'CL_ap'))
        lines.append(f'| {name} (published) | {ap:.1f} | {auc:.1f} | {cc} | {cl} | 20 |')
    lines += ['', 'Macro AP by cut-off:', '', per_cutoff.round(1).to_markdown()]
    (lb.OUT / 'tables.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(best.to_string(index=False))


if __name__ == '__main__':
    main()
