"""Readable results and heatmaps for all84 fixed-loss pruning settings."""
from itertools import combinations
import json
import os
from pathlib import Path
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'snam-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.simple_gnn_all_pruning_losses import OUT, ROOT, POLICIES, LOSSES, WINDOWS

LABELS={'none':'No pruning','section':'Shared section','division':'Shared division','class':'Shared class',
        'jaccard_025':'Division Jaccard ≥0.25','division_or_unknown':'Division OR unknown','division_or_repeat':'Division OR repeat'}
LOSS_LABELS={'bce':'Plain BCE','weighted_bce':'Weighted BCE','focal':'Focal'}


def heatmap(table,column,title,path):
    fig,axes=plt.subplots(1,3,figsize=(13.5,6.2),sharey=True)
    maximum=max(1,int(table[column].max()))
    for ax,loss in zip(axes,LOSSES):
        data=table[table.loss==loss].pivot(index='policy',columns='window',values=column).loc[POLICIES,WINDOWS]
        image=ax.imshow(data.to_numpy(),cmap='Blues',vmin=0,vmax=maximum,aspect='auto')
        for i in range(len(POLICIES)):
            for j in range(len(WINDOWS)):
                value=int(data.iloc[i,j])
                ax.text(j,i,str(value),ha='center',va='center',color='white' if value>maximum*.55 else '#17304b')
        ax.set_xticks(range(4),WINDOWS)
        ax.set_yticks(range(7),[LABELS[p] for p in POLICIES])
        ax.set_xlabel('Years of history')
        ax.set_title(LOSS_LABELS[loss])
        ax.spines[:].set_visible(False)
    fig.suptitle(title,fontsize=14,y=.99)
    fig.subplots_adjust(left=.21,right=.92,bottom=.12,top=.88,wspace=.18)
    coloraxis=fig.add_axes([.94,.15,.012,.7])
    fig.colorbar(image,cax=coloraxis,label='Correct pairs')
    fig.savefig(path,dpi=170,bbox_inches='tight')
    plt.close(fig)


def build_report(destination=OUT):
    destination=Path(destination)
    manifest=json.loads((destination/'manifest.json').read_text())
    metrics=pd.read_csv(destination/'metrics_by_year.csv')
    summary=pd.read_csv(destination/'aggregate_metrics.csv')
    test=summary[summary.phase=='test'].copy()
    validation=summary[summary.phase=='validation']
    y2025=metrics[(metrics.phase=='test')&(metrics.year==2025)]
    combined=test.merge(y2025[['window','policy','loss','hits100','precision100','recall100']],
                        on=['window','policy','loss'],suffixes=('_pooled','_2025'))
    combined=combined.merge(validation[['window','policy','loss','hits100','hits1000']].rename(
        columns={'hits100':'validation_hits100','hits1000':'validation_hits1000'}),on=['window','policy','loss'])
    combined.to_csv(destination/'comparison.csv',index=False)
    ranked=combined.sort_values(['validation_hits100','validation_hits1000','window','policy','loss'],
                                ascending=[False,False,True,True,True])
    per_policy=ranked.drop_duplicates('policy').set_index('policy').loc[POLICIES].reset_index()
    selected_columns=['policy','window','loss','validation_hits100','hits100_pooled','hits100_2025',
                      'precision100_pooled','recall100_pooled','hits1000','filter_recall','candidate_reduction']
    per_policy[selected_columns].to_csv(destination/'validation_selected_per_policy.csv',index=False)
    heatmap(combined,'hits100_pooled','Simple GCN–GRU: correct pairs /300 across 2023–2025',destination/'all_settings_2023_2025.png')
    heatmap(combined,'hits100_2025','Simple GCN–GRU: correct pairs /100 in 2025',destination/'all_settings_2025.png')
    chosen=manifest['selection']
    selected=combined[(combined.window==chosen['window'])&(combined.policy==chosen['policy'])&(combined.loss==chosen['loss'])].iloc[0]
    none=per_policy[per_policy.policy=='none'].iloc[0]
    best=combined.sort_values(['hits100_pooled','hits1000'],ascending=False).iloc[0]
    prediction=pd.read_csv(destination/'top1000_predictions.csv')
    correct=prediction[(prediction.phase=='test')&(prediction['rank']<=100)&prediction.observed].copy()
    cases=pd.read_parquet(ROOT/'data/processed/cases_clean.parquet')
    lookup={}
    for row in cases[cases.year.isin([2023,2024,2025])].itertuples():
        for a,b in combinations(sorted(set(row.companies)),2):
            lookup.setdefault((row.year,a,b),set()).add(str(row.case_id))
    correct['case_ids']=['|'.join(sorted(lookup[(r.year,r.company_a,r.company_b)])) for r in correct.itertuples()]
    correct.to_csv(destination/'correct_top100_predictions.csv',index=False)
    sections=[]
    for window in WINDOWS:
        table=combined[combined.window==window].pivot(index='policy',columns='loss',values=['hits100_pooled','hits100_2025'])
        table=table.loc[POLICIES]
        table.columns=[f'{LOSS_LABELS[loss]} {"2023–25 /300" if metric=="hits100_pooled" else "2025 /100"}' for metric,loss in table.columns]
        table.index=[LABELS[p] for p in table.index]
        sections.append(f'### {window}-year history\n\n'+table.to_markdown()+'\n')
    text=f'''# All logical pruning methods × losses × histories

Completed **84 settings**: seven pruning methods × three fixed loss functions × four history lengths, all on the original simple two-layer GCN + GRUCell + symmetric MLP. No explicit historical pair features were added.

**Validation-selected model:** {chosen['window']}-year **{LABELS[chosen['policy']]}**, **{LOSS_LABELS[chosen['loss']]}**. It finds **{int(selected.hits100_pooled)}/300** across2023–2025 and **{int(selected.hits100_2025)}/100** in2025. Its pooled precision is {selected.precision100_pooled:.2%}, recall {selected.recall100_pooled:.2%}.

The largest observed test count is {int(best.hits100_pooled)}/300 ({int(best.window)}-year {LABELS[best.policy]}, {LOSS_LABELS[best.loss]}). This test outcome does not replace validation selection. The validation-selected unpruned setting finds {int(none.hits100_pooled)}/300 and {int(none.hits100_2025)}/100 in2025. Single-seed results on reused evaluation years are exploratory; no significance claim is made.

## All84 results

Each year contributes100 predictions at the top100 budget. The three-year totals use300 predictions. Every retained pair is scored, and every known-endpoint positive stays in the recall denominator even when pruning removes it.

![All settings across2023–2025](all_settings_2023_2025.png)

{chr(10).join(sections)}

![All settings in2025](all_settings_2025.png)

## Validation-selected setting within each pruning method

These rows choose history/loss using validation only under the same fixed ranking rule. They are not the best test rows within each method. Precision/recall and candidate reduction are fractions.

{per_policy[selected_columns].to_markdown(index=False)}

## What each logical rule means

- **No pruning:** all pairs of historically known companies.
- **Shared section/division/class:** require overlapping historical sector profiles at that source-code level.
- **Jaccard ≥0.25:** shared divisions divided by their union is at least0.25.
- **Division OR unknown:** division overlap, or either company has no division history.
- **Division OR repeat:** division overlap, or the pair shared a case at any earlier date. Unknown history alone does not qualify.

Sector profiles and graph inputs use[Y-W,Y). Eligibility for historically known companies and repeat status use all earlier history. Candidate filters use no target-year sector information. Sectors describe case participation rather than verified company industry. Mixed source-code revisions are not harmonized.

## Losses and tuning status

- **Plain BCE:** positive weight1.
- **Weighted BCE:** positive weight5.
- **Focal:** positive alpha0.25, negative alpha0.75, gamma1.

This full factorial comparison uses **fixed loss parameters**. It does not tune those parameters on the GNN. Earlier [logistic loss tuning](../loss_comparison/README.md) searched positive weights1/5/20/50 and focal alpha0.25/0.5/0.75 × gamma1/2/5; plain BCE and focal tied there. The follow-up [GNN loss-tuning report](../simple_gnn_loss_tuning/README.md) searches those parameters at the pruning/history selected on validation.

## Controlled training and selection

Hidden16;20 epochs; Adam learning rate0.01/weight decay0.0001; seed42; two CPU threads per fit. Three isolated worker processes avoid shared RNG state. Every loss within a policy/window sees identical sampled pairs and starting weights; hashes are checked. All retained positives plus up to20 unique uniformly sampled retained negatives per positive; evaluation is exhaustive over retained candidates.

Development targets1991–2019; validation2020–2022; selection frozen before final fits/test scoring. Final fitting uses1991–2022 and weights stay fixed across test2023–2025. Later test targets can use earlier test-year graphs, but not fitted weights trained on their outcomes. Annual graph histories begin in1990 with shorter available histories in early years. Selection: pooled validation hits100, hits1000, smaller window, alphabetical policy, alphabetical loss.

There are **{manifest['fitted_models']} new fits and {manifest['reused_models']} verified reused checkpoints**. The reused division-or-unknown runs are the exact earlier same-setting controls after checking source/data and artifact hashes, initialization, sampled pairs and checkpoint metadata. All84 settings are evaluated in this run. Existing experiments remain read-only.

## Verification and files

- [Notebook](../../../notebooks/simple_gnn_all_pruning_losses.ipynb)
- [All84-setting table](comparison.csv), [yearly metrics](metrics_by_year.csv), [pooled metrics](aggregate_metrics.csv)
- [Validation-selected rows per policy](validation_selected_per_policy.csv), [global frozen selection](selection_before_test.json)
- [Top1000 ranked pairs per setting/year](top1000_predictions.csv), [correct top100 pairs with case IDs](correct_top100_predictions.csv)
- [Learning/init/sample checks](learning_checks.csv), [protocol and source hashes](manifest.json)
- Checkpoints, losses and per-year training sample counts are saved under`jobs/`; reused checkpoints remain linked to the preserved earlier experiment.
- [Saved-output audit](audit_saved_results.py), [audit results](verification.json)

The audit independently reconstructs set-based historical sector profiles, policy candidate counts, target labels and repeat flags; verifies exported ranking metrics, checkpoint reload scores, matched controls and frozen selection. It does not independently rerank the entire retained population.

Run `.venv/bin/python -m src.simple_gnn_all_pruning_losses_report` to rebuild this report. Training refuses to overwrite a completed output directory; use `run_experiment(destination=<new Path>)` for a new run. No2026 forecast or calibrated event probabilities are produced.
'''
    replacements={'across2023':'across 2023','in2025':'in 2025','is{':'is {','is0':'is 0','recall0':'recall 0',
                  'count is':'count is','is1':'is 1','is2':'is 2','finds0':'finds 0','finds1':'finds 1','finds2':'finds 2','finds3':'finds 3','finds4':'finds 4','finds5':'finds 5','finds6':'finds 6','finds7':'finds 7','finds8':'finds 8','finds9':'finds 9',
                  'and0':'and 0','and1':'and 1','and2':'and 2','and3':'and 3','and4':'and 4','and5':'and 5','and6':'and 6','and7':'and 7','and8':'and 8','and9':'and 9',
                  'All84':'All 84','all84':'all 84','contributes100':'contributes 100','use300':'use 300','least0.25':'least 0.25','use[Y':'use [Y',
                  'weight1':'weight 1','weight5':'weight 5','alpha0':'alpha 0','gamma1':'gamma 1','weights1':'weights 1','Hidden16;20':'Hidden 16; 20',
                  'rate0':'rate 0','decay0':'decay 0','seed42':'seed 42','to20':'to 20','targets1991':'targets 1991','validation2020':'validation 2020',
                  'uses1991':'uses 1991','test2023':'test 2023','in1990':'in 1990','under`jobs/`':'under `jobs/`','No2026':'No 2026','count is0':'count is 0'}
    for a,b in replacements.items():text=text.replace(a,b)
    (destination/'README.md').write_text(text)
    return metrics,summary,combined


if __name__=='__main__':build_report()
