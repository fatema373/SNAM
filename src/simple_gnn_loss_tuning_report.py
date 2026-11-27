"""Before/after loss tuning at a validation-selected fixed graph/filter setup."""
import json
from pathlib import Path
import pandas as pd
from src.simple_gnn_loss_tuning import OUT,REFERENCE,CANDIDATES
from src.simple_gnn_all_pruning_losses_report import LABELS,LOSS_LABELS
import matplotlib.pyplot as plt


def describe(name):
    spec=CANDIDATES[name]
    if 'alpha' in spec:return f"focal alpha={spec['alpha']}, gamma={spec['gamma']:g}"
    return f"BCE positive weight={spec['pos_weight']:g}"


def build_report(destination=OUT):
    destination=Path(destination)
    manifest=json.loads((destination/'manifest.json').read_text())
    metrics=pd.read_csv(destination/'metrics_by_year.csv')
    summary=pd.read_csv(destination/'aggregate_metrics.csv')
    validation=summary[summary.phase=='validation'].copy()
    validation['parameters']=[describe(n) for n in validation.loss]
    validation=validation.sort_values(['hits100','hits1000','loss'],ascending=[False,False,True])
    test=summary[summary.phase=='test']
    reference=pd.read_csv(REFERENCE/'aggregate_metrics.csv')
    reference=reference[(reference.phase=='test')&(reference.window==manifest['window'])&(reference.policy==manifest['policy'])]
    definitions=[('Plain BCE control','bce',False),('Fixed weighted BCE','weighted_bce',False),
                 ('Tuned weighted BCE',manifest['selection']['weighted_bce'],True),
                 ('Fixed focal','focal',False),('Tuned focal',manifest['selection']['focal'],True)]
    rows=[]
    reference_year=pd.read_csv(REFERENCE/'metrics_by_year.csv')
    for label,name,tuned in definitions:
        pool=test if tuned else reference
        row=pool[pool.loss==name].iloc[0]
        years=metrics if tuned else reference_year
        yr=years[(years.phase=='test')&(years.year==2025)&(years.window==manifest['window'])&
                 (years.policy==manifest['policy'])&(years.loss==name)].iloc[0]
        val=validation[validation.loss==name].iloc[0]
        rows.append(dict(setting=label,loss=name,parameters=describe(name),validation_hits100=int(val.hits100),
                         test_hits100=int(row.hits100),precision100=float(row.precision100),recall100=float(row.recall100),
                         correct_2025=int(yr.hits100),test_hits1000=int(row.hits1000)))
    comparison=pd.DataFrame(rows)
    comparison.to_csv(destination/'comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,4.8))
    bars=ax.bar(comparison.setting,comparison.test_hits100,color=['#7d8995','#4361ae','#009c87','#c88e69','#db8750'])
    ax.bar_label(bars,padding=4)
    ax.set_ylabel('Correct pairs /300 across 2023–2025')
    ax.set_title(f"Loss tuning: {manifest['window']}-year history, {LABELS[manifest['policy']]}")
    ax.set_ylim(0,max(3,comparison.test_hits100.max()*1.3))
    ax.spines[['top','right']].set_visible(False)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(destination/'loss_tuning_comparison.png',dpi=170,bbox_inches='tight');plt.close(fig)
    text=f'''# Simple GNN: validation-only loss hyperparameter tuning

The **{manifest['window']}-year, {LABELS[manifest['policy']]}** setup is held fixed from the full84-setting experiment's validation choice. This follow-up tunes only the loss. It does not search every pruning/history/hyperparameter combination jointly.

**Selected weighted-loss setting:** {describe(manifest['selection']['weighted_bce'])}. **Selected focal setting:** {describe(manifest['selection']['focal'])}. Choices use2020–2022 validation hits100, then hits1000, then candidate name, and were frozen before final refit/test scoring.

## Before/after tuning

Correct counts pool100 predictions per year across2023–2025. Precision/recall are fractions. All models here share the exact same pruning/history, sampled training pairs, initial weights, epochs and optimizer. Test outcomes do not replace validation choices.

{comparison.to_markdown(index=False)}

![Loss tuning comparison](loss_tuning_comparison.png)

## All13 validation candidates

- Weighted BCE positive weights:1,5,20,50 (weight1 is plain BCE).
- Focal alpha:0.25,0.5,0.75 × gamma:1,2,5.

{validation[['loss','parameters','hits100','hits500','hits1000']].to_markdown(index=False)}

Only the selected setting in each family and the plain-BCE control are evaluated in this tuning run's test phase. Fixed-weight/focal comparison rows come from the preserved same-setting full sweep.

## Protocol and limitations

Original minimal two-layer GCN + GRUCell + symmetric MLP, hidden16,20epochs,Adam lr0.01/weight decay0.0001,seed42,2threads per fit. Development targets1991–2019, validation2020–2022, final refit1991–2022 held fixed for test2023–2025. All retained candidates are scored; excluded known-endpoint positives remain recall misses. Graphs/sector profiles use only[Y-W,Y), with all-history known identities/repeat status.

The optimizer loop is reused with an isolated loss-spec namespace; the fixed-grid modules and their provenance hashes remain unchanged. Tests verify bitwise-identical plain-BCE training and unchanged fixed-grid globals. Matched sample/initialization hashes are checked for every candidate. There are {manifest['new_fits']} new fits and {manifest['reused_fits']} reused fixed-control fits.

The selected pruning/history already used these validation years, so this is a second-stage conditional search. Results use one seed and reused evaluation years; no independent confirmation or general superiority of a loss is established. No2026 forecast is produced.

## Files

- [Executed notebook](../../../notebooks/simple_gnn_loss_tuning.ipynb)
- [Full84 pruning/loss comparison](../simple_gnn_all_pruning_losses/README.md)
- [Before/after table](comparison.csv), [all metrics](metrics_by_year.csv), [pooled metrics](aggregate_metrics.csv)
- [Frozen loss choices](selection_before_test.json), [candidate grid/provenance](manifest.json)
- [Learning/init/sample checks](learning_checks.csv), [ranked predictions](top1000_predictions.csv)
- [Saved-output verification](verification.json)

Rebuild this report with `.venv/bin/python -m src.simple_gnn_loss_tuning_report`.
'''
    for a,b in {'full84':'full 84','use2020':'use 2020','pool100':'pool 100','across2023':'across 2023','All13':'All 13',
                'weights:1':'weights: 1','weight1':'weight 1','alpha:0':'alpha: 0','gamma:1':'gamma: 1',
                'hidden16,20epochs,Adam lr0':'hidden 16, 20 epochs, Adam lr 0','decay0':'decay 0','seed42,2threads':'seed 42, 2 threads',
                'targets1991':'targets 1991','validation2020':'validation 2020','refit1991':'refit 1991','test2023':'test 2023',
                'only[Y':'only [Y','are0':'are 0','are1':'are 1','are2':'are 2','and0':'and 0','and1':'and 1','and2':'and 2','and3':'and 3','and4':'and 4','and5':'and 5','No2026':'No 2026'}.items():text=text.replace(a,b)
    (destination/'README.md').write_text(text)
    return metrics,summary,comparison


if __name__=='__main__':build_report()
