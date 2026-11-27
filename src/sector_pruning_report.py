"""Reconcile and present saved sector-pruning experiment results."""
import json
from pathlib import Path
import hashlib
import os
import pickle
from itertools import combinations
from importlib.metadata import version
import numpy as np
import pandas as pd
os.environ.setdefault('MPLCONFIGDIR', '/tmp/snam-sector-pruning-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.sector_pruning import ROOT, OUT, POLICIES, WINDOWS, aggregate
from src.build_sector_graph import sector_path, sector_level

LABELS = {'none':'No filter', 'section':'Shared broad sector', 'division':'Shared division',
          'class':'Shared exact class', 'jaccard_025':'Division overlap ≥25%',
          'division_or_unknown':'Division OR missing profile',
          'division_or_repeat':'Division OR previous pair'}


def build_report():
    metrics=pd.read_csv(OUT/'metrics_by_year.csv')
    pred=pd.read_csv(OUT/'top1000_predictions.csv')
    manifest=json.loads((OUT/'manifest.json').read_text())
    selection=json.loads((OUT/'selection_before_test.json').read_text())
    reference=pd.read_csv(ROOT/'results/tables/feasibility_by_year.csv').set_index('target_year')
    for row in metrics.itertuples():
        ref=reference.loc[row.year]
        assert row.full_candidates==ref.candidates+ref.linked_pairs
        assert row.positives==ref.positives+ref.repeat_pairs
        assert row.first_positives==ref.positives
        block=pred[(pred.phase==row.phase)&(pred.year==row.year)&
                   (pred.window==row.window)&(pred.policy==row.policy)]
        assert len(block)==min(1000,row.candidates)
        assert not block.duplicated(['company_a','company_b']).any()
        for k in [100,500,1000]:
            chosen=block[block['rank']<=k]
            assert int(chosen.observed.sum())==getattr(row,f'hits{k}')
            assert int((chosen.observed&~chosen.repeated).sum())==getattr(row,f'first_hits{k}')
            assert len(chosen)==getattr(row,f'predictions{k}')
        assert row.retained_positives>=row.hits1000
        assert row.first_retained<=row.first_positives
    for name, expected in manifest['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected, name
    # Independently reconstruct actual positive pair coverage with Python sets.
    cases=pd.read_parquet(ROOT/'data/processed/cases_clean.parquet').query('year<=2025')
    for year in range(2020,2026):
        history=cases[cases.year<year]
        known={c for row in history.itertuples() for c in row.companies}
        linked={pair for row in history.itertuples() for pair in combinations(sorted(set(row.companies)),2)}
        positive={pair for row in cases[cases.year==year].itertuples()
                  for pair in combinations(sorted(set(row.companies)),2) if set(pair)<=known}
        for window in WINDOWS:
            profiles={c:{level:set() for level in ['section','division','class']} for c in known}
            for row in history[history.year>=year-window].itertuples():
                codes={parent for code in row.sectors for parent in sector_path(code)}
                for company in row.companies:
                    for code in codes:
                        level=sector_level(code)
                        if level in profiles[company]:profiles[company][level].add(code)
            retained={p:0 for p in POLICIES};novel={p:0 for p in POLICIES}
            for pair in positive:
                a,b=[profiles[c] for c in pair]
                division=bool(a['division']&b['division'])
                union=a['division']|b['division']
                rules={'none':True,'section':bool(a['section']&b['section']),
                       'division':division,'class':bool(a['class']&b['class']),
                       'jaccard_025':bool(union) and len(a['division']&b['division'])/len(union)>=.25,
                       'division_or_unknown':division or not a['division'] or not b['division'],
                       'division_or_repeat':division or pair in linked}
                for p,keep in rules.items():
                    retained[p]+=bool(keep);novel[p]+=bool(keep) and pair not in linked
            for row in metrics[(metrics.year==year)&(metrics.window==window)].itertuples():
                assert row.retained_positives==retained[row.policy]
                assert row.first_retained==novel[row.policy]
    model_files=list(OUT.glob('model_*.pkl'))
    assert len(model_files)==56
    random_x=np.random.default_rng(7).normal(size=(100,19))
    for file in model_files:
        entry=pickle.loads(file.read_bytes())
        np.testing.assert_allclose(random_x@entry['coef']+entry['intercept'],
            entry['model'].decision_function(entry['scaler'].transform(random_x)),atol=1e-10)
    summary=aggregate(metrics)
    summary.to_csv(OUT/'aggregate_metrics.csv',index=False)
    test=summary[summary.phase=='test']
    table2025=metrics[(metrics.phase=='test')&(metrics.year==2025)]

    def heatmaps(table,filename,title):
        fig,axes=plt.subplots(1,3,figsize=(15,5.6),sharey=True)
        specs=[('hits100','Correct pairs in top 100'+ (' / year' if title=='2025' else ' × 3 years'),'Blues'),
               ('filter_recall','Actual future pairs retained','YlGn'),
               ('candidate_reduction','Candidates removed','Purples')]
        for ax,(column,label,cmap) in zip(axes,specs):
            values=table.pivot(index='policy',columns='window',values=column).reindex(index=POLICIES,columns=WINDOWS).to_numpy()
            maximum=max(1,values.max()) if column=='hits100' else 1
            ax.imshow(values,cmap=cmap,vmin=0,vmax=maximum,aspect='auto')
            ax.set_xticks(range(4),[str(w) for w in WINDOWS]);ax.set_xlabel('Historical years')
            ax.set_yticks(range(7),[LABELS[p] for p in POLICIES]);ax.tick_params(length=0,pad=8)
            ax.set_title(label,pad=15)
            for i in range(7):
                for j in range(4):
                    value=values[i,j]
                    text=(f'{int(value)}' if column=='hits100' else
                          f'{value:.3%}' if column=='candidate_reduction' and value>=.99995 else
                          f'{value:.2%}' if column=='candidate_reduction' and value>0 else f'{value:.0%}')
                    ax.text(j,i,text,ha='center',va='center',color='white' if value>maximum*.55 else '#152b3c',fontsize=11)
            for spine in ax.spines.values():spine.set_visible(False)
        fig.suptitle(f'{title} · sector filters and history windows',fontsize=16,x=.57)
        fig.text(.02,.015,'Recall includes future pairs excluded by filtering. All results are exploratory; revised dataset.',fontsize=10,color='#40576a')
        fig.tight_layout(rect=(0,.045,1,.93))
        fig.savefig(OUT/filename,dpi=180,bbox_inches='tight');plt.close(fig)

    heatmaps(table2025,'sector_pruning_2025.png','2025')
    heatmaps(test,'sector_pruning_2023_2025.png','2023–2025 pooled')
    displaycols=['window','policy','hits100','first_hits100','precision100','recall100','filter_recall','candidate_reduction']
    selectedrows=[]
    for label,config in selection.items():
        for phase,data in [('2023–2025',test),('2025',table2025)]:
            r=data[(data.window==config['window'])&(data.policy==config['policy'])].iloc[0]
            selectedrows.append(dict(selection=label,period=phase,**{c:r[c] for c in displaycols}))
    selected=pd.DataFrame(selectedrows)
    selected.to_csv(OUT/'selected_comparison.csv',index=False)
    val=summary[summary.phase=='validation'].sort_values(['hits100','hits1000','retained_positives','candidates','window','policy'],ascending=[False,False,False,True,True,True])
    val.to_csv(OUT/'validation_selection_ranking.csv',index=False)
    expected_filtered=val[val.policy!='none'].iloc[0]
    expected_none=val[val.policy=='none'].iloc[0]
    for label,row in [('filtered',expected_filtered),('unfiltered',expected_none)]:
        assert selection[label]==dict(window=int(row.window),policy=row.policy)

    formatted=table2025[displaycols].copy()
    for col in ['precision100','recall100','filter_recall','candidate_reduction']:
        formatted[col]=formatted[col].map(lambda x:f'{x:.2%}')
    formatted['policy']=formatted.policy.map(LABELS)
    sel=selected.copy()
    for col in ['precision100','recall100','filter_recall','candidate_reduction']:
        sel[col]=sel[col].map(lambda x:f'{x:.2%}')
    report='\n'.join([
        '# Historical sector pruning: 1, 3, 5 and 10 years','',
        'Twenty-eight logistic ranking models were trained separately on seven candidate policies × four history windows. Each was refitted through 2022 after validation. This is a new controlled experiment, not a GNN run or a comparison against earlier fitted weights.','',
        '## Validation-selected comparison','',sel.to_markdown(index=False),'',
        'Filtered and unfiltered configurations were selected separately using only 2020–2022: pooled hits@100, then hits@1000, then retained positives, then fewer candidates, then deterministic window/policy order. Selection was saved before 2023–2025 evaluation.','',
        '## Every 2025 configuration','',formatted.to_markdown(index=False),'',
        '![2025 comparison](sector_pruning_2025.png)','',
        '## Every configuration, pooled 2023–2025','',
        test[displaycols].to_markdown(index=False),'',
        '![Pooled comparison](sector_pruning_2023_2025.png)','',
        '## What the rules mean','',
        '- **No filter:** all pairs of companies observed before the cutoff.',
        '- **Shared broad sector:** overlap at source section, e.g. C.',
        '- **Shared division:** overlap at source division, e.g. C.10.',
        '- **Shared exact class:** overlap in a four-digit source class, e.g. C.10.11; no class is inferred from a broad code.',
        '- **Division overlap ≥25%:** Jaccard intersection/union of historical division sets is at least .25.',
        '- **Division OR missing profile:** division overlap, or either company has no historical division profile within the window.',
        '- **Division OR previous pair:** division overlap, or the pair appeared together at any earlier date, including before the lookback.','',
        '## Protocol','',
        'For forecast year Y and history W, both the sector profiles and the 11 graph/activity pair features use cases in [January 1 of Y−W, January 1 of Y). For 2025 these are 2024, 2022–2024, 2020–2024, and 2015–2024. Eligibility, known endpoints and repeat labels always use all earlier history. The forecast horizon is one year.','',
        'Sector profiles are binary sets with deduplicated ancestors. Eight sector features are added to every model, including the unrestricted controls: shared section/division/class, division Jaccard, division cosine, minimum/maximum log number of divisions, and a missing-profile flag. Thus the comparison tests filtering and conditional retraining beyond merely giving the model sector information.','',
        'Development targets: 1991–2019. Validation: 2020–2022. Final fitting: 1991–2022. Exploratory evaluation: 2023–2025. All 28 combinations are reported; test-favorable combinations do not replace the frozen selection. Logistic C=.01; StandardScaler fitted only on each training population; seed42; all retained positives plus up to20 uniform retained negatives per positive per year. Tiny/sparse populations use exact enumeration when the quota cannot be reached by rejection sampling. Actual training counts are in training_samples.csv.','',
        'Every eligible pair is checked at evaluation: no sampled-negative evaluation. This controlled implementation scores all pairs before masking, so candidate reduction measures population reduction and does not establish an inference speedup. Top100/500/1000 ranks use descending decision score and alphabetical company order for ties. Scores are uncalibrated. Precision uses the actual number of returned predictions; overall recall always divides by all known-endpoint positives, including those pruned out. Filter recall is a separate ceiling before ranking. first_hits100 identifies first-time successes within the repeat-inclusive ranking; this is not a separately trained first-time model.','',
        '## Verification and limits','',
        f'All {len(metrics)} yearly configuration rows were reconciled with canonical feasibility denominators; {len(pred):,} exported ranked pairs were replayed against every reported hit count. Input and implementation hashes matched the manifest. Validation selection was independently replayed.',
        'The same evaluation years have been inspected repeatedly; these are exploratory findings rather than independent confirmation. The filter treats historical case sectors as evidence about participation, not verified company industries. Source-prefix hierarchy does not harmonize mixed NACE revisions. Historical public availability of metadata and retrospective identity cleaning remain unverified. Future companies not previously seen are excluded; partial2026 is unused. A strict filter can raise precision simply by shrinking coverage; judge both.','',
        '## Reproduce','',
        'Run `.venv/bin/python -m src.sector_pruning` from SNAM, followed by `.venv/bin/python -m src.sector_pruning_report`. The notebook loads the saved results by default; set RUN_TRAINING=True to rerun fitting. No datasets, previous experiment notebooks or previous fitted weights are modified.','',
        'Files: metrics_by_year.csv, aggregate_metrics.csv, top1000_predictions.csv, training_samples.csv, selected_comparison.csv, validation_selection_ranking.csv, selection_before_test.json, manifest.json, model_final_* and model_development_* pickles. Load pickles only from this trusted local run.',''])
    (OUT/'README.md').write_text(report)
    (OUT/'verification.json').write_text(json.dumps(dict(yearly_rows=len(metrics),ranked_pairs=len(pred),hashes_verified=True,
        selection_replayed=True,positive_coverage_independently_rebuilt=True,serialized_model_score_checks=len(model_files),
        versions={p:version(p) for p in ['numpy','pandas','scipy','scikit-learn','matplotlib']}),indent=2)+'\n')
    print(sel.to_string(index=False))
    return metrics,summary,selected


if __name__=='__main__':
    build_report()
