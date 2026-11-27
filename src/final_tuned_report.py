"""Summarise results/analysis/final_tuned: per-forecast hyperparameter selection on validation, then test lookup.

Selection rule (fixed before any test result is read): for each forecast year and model family, average each
configuration's validation full-population AP, validation ROC-AUC and validation historical-negative ROC-AUC over
seeds, rank configurations on each, and keep the lowest mean rank (ties: higher validation AP). The "selected
proposed model" applies the same rule across the selected configurations of proposals 1, 2 and the merged model.
Only after selection are the test rows of the chosen configurations looked up.
"""
import json

import numpy as np
import pandas as pd

from src import full_population as fp
from src.final_tuned_trial import FAMILY_LABEL, OUT, SEEDLESS, SEEDS, YEARS

FAMILIES = ['selected', 'proposal1', 'proposal2', 'merged', 'control', 'ablation', 'earlier', 'logistic', 'tgn',
            'dygformer', 'edgebank', 'count']
PROPOSED = ('proposal1', 'proposal2', 'merged')
LABEL = dict(FAMILY_LABEL, selected='Selected Partner-Choice Temporal Graph Neural Network '
                                    '(validation-selected among proposal 1, proposal 2 and merged, per forecast)')
SELECT = ['average_precision', 'roc_auc', 'hist_roc_auc']
COLUMNS = ['average_precision', 'roc_auc', 'ap_1to1_random', 'hist_roc_auc', 'hist_ap_1to1', 'hist_roc_first_time',
           'hist_roc_repeat', 'precision', 'recall', 'f1', 'true_positive', 'false_positive', 'predicted_positive',
           'positives', 'candidates']
OPPONENT_METRICS = ['average_precision', 'roc_auc', 'hist_roc_auc', 'f1']

# Published scores (research/review_core.md). Scale 0-1; AP percentages divided by 100.
# metric = the same quantity computed on our data; method = the family we re-ran on our data, if any.
PUBLISHED = [
    ('Rossi et al. 2020', 'Temporal Graph Network', 'Wikipedia (transductive)', 'AP, 1 random negative per positive',
     .9846, 'ap_1to1_random', 'tgn'),
    ('Rossi et al. 2020', 'Temporal Graph Network', 'Reddit (transductive)', 'AP, 1 random negative per positive',
     .9870, 'ap_1to1_random', 'tgn'),
    ('Rossi et al. 2020', 'Temporal Graph Network', 'Twitter (transductive)', 'AP, 1 random negative per positive',
     .9452, 'ap_1to1_random', 'tgn'),
    ('Yu et al. 2023', 'DyGFormer', 'Wikipedia', 'AP, 1 random negative per positive', .9903, 'ap_1to1_random',
     'dygformer'),
    ('Yu et al. 2023', 'DyGFormer', 'Wikipedia', 'AP, 1 historical negative per positive', .8223, 'hist_ap_1to1',
     'dygformer'),
    ('Yu et al. 2023', 'Temporal Graph Network (DyGLib re-run)', 'Wikipedia', 'AP, 1 historical negative per positive',
     .8686, 'hist_ap_1to1', 'tgn'),
    ('Yu et al. 2023', 'DyGFormer', 'UN Vote', 'AP, 1 random negative per positive', .5555, 'ap_1to1_random',
     'dygformer'),
    ('Poursafaei et al. 2022', 'Temporal Graph Network', 'Wikipedia', 'ROC-AUC, random negatives', .98, 'roc_auc', 'tgn'),
    ('Poursafaei et al. 2022', 'Temporal Graph Network', 'Wikipedia', 'ROC-AUC, historical negatives', .84,
     'hist_roc_auc', 'tgn'),
    ('Poursafaei et al. 2022', 'EdgeBank (time window)', 'UN Trade', 'ROC-AUC, historical negatives', .81,
     'hist_roc_auc', 'edgebank'),
    ('Poursafaei et al. 2022', 'Temporal Graph Network', 'UN Trade', 'ROC-AUC, historical negatives', .61,
     'hist_roc_auc', 'tgn'),
    ('Zhou et al. 2009', 'Resource Allocation index', 'USAir (10% edges hidden, static)', 'ROC-AUC vs non-edges', .955,
     'roc_auc', None),
    ('Kondo et al. 2023', 'Graph Convolutional Network with text', 'Japanese judgments, criminal (one cutoff)',
     'ROC-AUC', .910, 'roc_auc', None),
    ('Kondo et al. 2023', 'Graph Convolutional Network with text', 'Japanese judgments, civil (one cutoff)', 'ROC-AUC',
     .901, 'roc_auc', None),
    ('Kondo et al. 2023', 'Graph Convolutional Network with text', 'Japanese judgments, criminal (one cutoff)',
     'PR-AUC, negative population not documented', .728, None, None),
    ('Mones et al. 2021', 'Random forest (text + structure)', 'EU Court of Justice citations',
     'ROC-AUC (reported only as "above 0.95")', .95, 'roc_auc', None),
    ('Wendlinger et al. 2025', 'Heterogeneous Graph Enrichment', 'German legal citations OLD201k',
     'macro AP, 1 random negative per positive', .881, 'ap_1to1_random', None),
]


# main run; Logistic Regression supplements C = 0.001/0.01, 0.0001 and 1e-5/1e-6 (src/final_tuned_logistic.py)
SUFFIXES = ('', '_logistic', '_logistic_stronger', '_logistic_strongest')


def result_files(year, seed, kind):
    paths = [OUT / str(year) / f'{kind}{suffix}_seed{seed}.json' for suffix in SUFFIXES]
    return [p for p in paths if p.exists()]


def read(kind):
    rows = []
    for year in YEARS:
        kept = set()
        for seed in SEEDS:
            for path in result_files(year, seed, kind):
                rows += rows_of(path, kept)
    return pd.DataFrame(rows)


def rows_of(path, kept):
    rows = []
    for r in json.loads(path.read_text())['rows']:
        if r['config'] in SEEDLESS:  # deterministic: identical in every seed file, keep one copy
            if (r['config'], r.get('population', 'any')) in kept:
                continue
            kept.add((r['config'], r.get('population', 'any')))
            r = dict(r, seed=-1)
        rows.append(r)
    return rows


def select(validation):
    keys = ['year', 'family', 'config']
    means = validation.groupby(keys)[SELECT].mean()
    means['validation_runs'] = validation.groupby(keys).size()
    frames = []
    for (year, family), g in means.groupby(level=[0, 1]):
        if family == 'proposal1_member':
            continue
        frames.append(rank(g))
    table = pd.concat(frames)
    chosen = table[table.selected].reset_index()
    proposed = chosen[chosen.family.isin(PROPOSED)].set_index(keys)
    for year, g in proposed.groupby(level=0):
        g = rank(g[SELECT + ['validation_runs']])
        winner = g[g.selected].reset_index().iloc[0]
        row = winner.to_dict()
        row.update(family='selected', selected=True, chosen_family=winner.family)
        table = pd.concat([table, pd.DataFrame([row]).set_index(keys)])
    return table


def rank(g):
    g = g.copy()
    for m in SELECT:
        g[f'rank_{m}'] = g[m].rank(ascending=False, method='average')
    g['mean_rank'] = g[[f'rank_{m}' for m in SELECT]].mean(axis=1)
    best = g.sort_values(['mean_rank', 'average_precision'], ascending=[True, False]).index[0]
    g['selected'] = g.index == best
    return g


def chosen_rows(test, selection):
    picks = selection[selection.selected].reset_index()[['year', 'family', 'config']]
    rows = []
    for _, p in picks.iterrows():
        r = test[(test.year == p.year) & (test.config == p.config)].copy()
        r['family'] = p.family
        rows.append(r)
    return pd.concat(rows)


def per_seed_ap(frame):
    """AP averaged over forecasts for each seed, then its min and max across seeds."""
    by = frame.groupby(['family', 'seed']).average_precision.mean().groupby('family')
    return by.min(), by.max()


def main():
    validation, test = read('validation'), read('test')
    selection = select(validation)
    selection.to_csv(OUT / 'selection_validation_only.csv')

    picked = chosen_rows(test, selection)
    anyp = picked[picked.population == 'any']
    summary = anyp.groupby('family')[COLUMNS].mean()
    summary['ap_seed_min'], summary['ap_seed_max'] = per_seed_ap(anyp)
    summary['runs'] = anyp.groupby('family').size()
    for year in YEARS:
        summary[f'ap_{year}'] = anyp[anyp.year == year].groupby('family').average_precision.mean()
    summary = summary.loc[[f for f in FAMILIES if f in summary.index]]
    summary.insert(0, 'model', [LABEL[f] for f in summary.index])
    summary.to_csv(OUT / 'summary_any.csv')

    yearly = anyp.groupby(['family', 'year']).agg(
        config=('config', 'first'), average_precision=('average_precision', 'mean'),
        ap_min=('average_precision', 'min'), ap_max=('average_precision', 'max'), roc_auc=('roc_auc', 'mean'),
        hist_roc_auc=('hist_roc_auc', 'mean'), threshold_mean=('threshold', 'mean'),
        precision=('precision', 'mean'), recall=('recall', 'mean'), f1=('f1', 'mean'),
        true_positive=('true_positive', 'mean'), false_positive=('false_positive', 'mean'),
        positives=('positives', 'first'), candidates=('candidates', 'first'), runs=('seed', 'size'))
    yearly = yearly.reindex([f for f in FAMILIES if f in yearly.index.get_level_values(0)], level=0)
    yearly.to_csv(OUT / 'selected_by_year.csv')

    slices = picked[picked.population.isin(['first_time', 'repeat'])].groupby(['family', 'population'])[
        ['average_precision', 'true_positive', 'false_positive', 'predicted_positive', 'positives', 'candidates',
         'precision', 'recall', 'f1']].mean()
    slices = slices.reindex([f for f in FAMILIES if f in slices.index.get_level_values(0)], level=0)
    slices.to_csv(OUT / 'summary_first_time_repeat.csv')

    wins = []
    for mine in ('selected',) + PROPOSED:
        own = anyp[anyp.family == mine].set_index(['year', 'seed'])
        for other in FAMILIES:
            if other == mine:
                continue
            theirs = anyp[anyp.family == other]
            for metric in OPPONENT_METRICS:
                a, b = [], []
                for _, r in theirs.iterrows():
                    for (year, seed), f in own.iterrows():
                        if year == r.year and (r.seed == -1 or seed == r.seed):
                            a.append(f[metric]); b.append(r[metric])
                a, b = np.asarray(a), np.asarray(b)
                wins.append(dict(model=LABEL[mine], opponent=LABEL[other], metric=metric, comparisons=len(a),
                                 wins=int((a > b).sum()), ties=int((a == b).sum()), losses=int((a < b).sum()),
                                 model_mean=a.mean(), opponent_mean=b.mean()))
    pd.DataFrame(wins).to_csv(OUT / 'head_to_head.csv', index=False)

    # Diagnostic only (never used for selection): every configuration's test result.
    test.to_csv(OUT / 'metrics_by_year_and_seed_all_configs.csv', index=False)

    lit = []
    for paper, model, dataset, protocol, score, metric, method in PUBLISHED:
        lit.append(dict(paper=paper, model=model, dataset=dataset, protocol=protocol, published=score,
                        our_metric=metric,
                        ours_selected=summary.loc['selected', metric] if metric else np.nan,
                        ours_proposal1=summary.loc['proposal1', metric] if metric else np.nan,
                        ours_proposal2=summary.loc['proposal2', metric] if metric else np.nan,
                        same_method_on_our_data=summary.loc[method, metric] if metric and method else np.nan,
                        logistic_on_our_data=summary.loc['logistic', metric] if metric else np.nan))
    lit = pd.DataFrame(lit)
    lit.to_csv(OUT / 'literature_table.csv', index=False)

    verification = verify(validation, test, selection)
    plot_curves(selection)
    fp.atomic_json(OUT / 'verification.json', verification)

    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(selection.round(4).to_string())
    print(summary.drop(columns='model').round(4).to_string())
    print(yearly.round(4).to_string())
    print(slices.round(4).to_string())
    print(lit.round(4).to_string())
    print(json.dumps(verification, indent=1))


# Reference categorical palette (dataviz skill, light mode), fixed order: colour follows the family.
PLOT = [('proposal1', '#2a78d6'), ('proposal2', '#eb6834'), ('merged', '#1baf7a'), ('logistic', '#eda100'),
        ('tgn', '#e87ba4'), ('dygformer', '#008300'), ('edgebank', '#6250d6'), ('count', '#e34948')]
SHORT = dict(proposal1='Proposal 1: Activity-Gated Partner-Choice TGNN', proposal2='Proposal 2: Case-Level Partner-Choice TGNN',
             merged='Full-History Partner-Choice TGN (merged)', logistic='Joint Logistic Regression',
             tgn='Temporal Graph Network', dygformer='DyGFormer', edgebank='EdgeBank',
             count='Number of earlier joint cases')


def plot_curves(selection, seed=SEEDS[0]):
    """Full-population precision-recall curves of each family's validation-selected setting (one seed)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink, muted, surface = '#0b0b0b', '#52514e', '#fcfcfb'
    picks = selection[selection.selected].reset_index()
    fig, axes = plt.subplots(1, len(YEARS), figsize=(15, 5.6), sharey=True, facecolor=surface)
    for ax, year in zip(axes, YEARS):
        ax.set_facecolor(surface)
        curves = {}
        for suffix in SUFFIXES:
            path = OUT / str(year) / f'test{suffix}_seed{seed}.json'
            if path.exists():
                curves.update(json.loads(path.read_text())['curves'])
        prevalence = None
        for family, colour in PLOT:
            config = picks[(picks.year == year) & (picks.family == family)].config
            if config.empty or config.iloc[0] not in curves:
                continue
            c = curves[config.iloc[0]]['any']
            prevalence = c['positives'] / c['total']
            # Points before the first correct prediction carry no recall. 'pre' steps give each recall interval the
            # precision of the next reachable threshold, the same area that average precision sums.
            hit = np.asarray(c['true_positive']) > 0
            ax.step(np.asarray(c['recall'])[hit], np.asarray(c['precision'])[hit], where='pre', color=colour, lw=1.6,
                    label=SHORT[family])
            y = .97 - .055 * PLOT.index((family, colour))  # AP column: colour swatch, value in ink
            ax.text(.995, y, f"{c['average_precision']:.4f}", color=ink, fontsize=8, ha='right', va='top',
                    transform=ax.transAxes)
            ax.plot([.85, .885], [y - .017] * 2, color=colour, lw=2.5, transform=ax.transAxes, clip_on=False)
        if prevalence:
            ax.axhline(prevalence, color=muted, lw=1, ls='--')
            ax.text(.01, prevalence * 1.3, f'random scorer {prevalence:.1e}', color=muted, fontsize=8, ha='left',
                    transform=ax.get_yaxis_transform())
        ax.text(.995, 1.0, 'AP', color=muted, fontsize=8, ha='right', va='bottom', transform=ax.transAxes)
        ax.set_yscale('log')
        ax.set_ylim(1e-6, 1)
        ax.set_xlim(0, 1)
        ax.set_title(f'{year} forecast: {c["total"]:,} pairs, {c["positives"]} links', color=ink, fontsize=10)
        ax.set_xlabel('Recall', color=muted)
        ax.grid(color='#e6e5e0', lw=.6)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=muted, labelsize=8)
    axes[0].set_ylabel('Precision (log scale)', color=muted)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f'Any next-year connection: precision-recall over every eligible pair (seed {seed}; '
                 'setting chosen on validation)', color=ink, fontsize=11)
    fig.tight_layout(rect=[0, .1, 1, 1])
    fig.savefig(OUT / 'precision_recall_by_year.png', dpi=160, facecolor=surface)
    plt.close(fig)


def verify(validation, test, selection):
    out = dict(runs_per_config={k: int(v) for k, v in test[test.population == 'any'].groupby('config').size().items()},
               populations={}, positives={}, max_positive_score_drift=0., threshold_mismatches=0)
    for year in YEARS:
        e = test[(test.year == year) & (test.population == 'any')]
        if e.candidates.nunique() != 1 or e.positives.nunique() != 1:
            raise ValueError(f'{year}: models were scored on different populations')
        out['populations'][int(year)] = int(e.candidates.iloc[0])
        out['positives'][int(year)] = int(e.positives.iloc[0])
        for seed in SEEDS:
            for suffix in SUFFIXES:
                vpath = OUT / str(year) / f'validation{suffix}_seed{seed}.json'
                tpath = OUT / str(year) / f'test{suffix}_seed{seed}.json'
                if vpath.exists() and tpath.exists():
                    check_pair(out, year, vpath, tpath)
    out['selection_used_validation_only'] = True
    out['selected_configs'] = {f'{y}/{f}': c for (y, f, c) in selection[selection.selected].index}
    return out


def check_pair(out, year, vpath, tpath):
    """Test thresholds must equal the validation thresholds, and every curve must cover the whole population."""
    v, t = json.loads(vpath.read_text()), json.loads(tpath.read_text())
    out['max_positive_score_drift'] = max(out['max_positive_score_drift'], v['drift'], t['drift'])
    for r in t['rows']:
        if abs(r['threshold'] - v['thresholds'][r['config']]) > 1e-12:
            out['threshold_mismatches'] += 1
    for name, c in t['curves'].items():
        if c['any']['total'] != out['populations'][int(year)]:
            raise ValueError(f'{tpath.name} {name}: curve population differs')


if __name__ == '__main__':
    main()
