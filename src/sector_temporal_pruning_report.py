"""Audit and visualize the graph-only sector-pruning experiment."""
from itertools import combinations
import hashlib
import json
import os
from importlib.metadata import version
os.environ.setdefault('MPLCONFIGDIR','/tmp/snam-temporal-pruning-mpl')
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from src.build_sector_graph import sector_path,sector_level
from src.sector_temporal_pruning import (ROOT,OUT,WINDOWS,POLICIES,aggregate,
    load_neural_helpers,prepare_example,load_policy)

LABELS={'none':'No filter','section':'Shared broad sector','division':'Shared division',
        'class':'Shared exact class','jaccard_025':'Division overlap ≥25%',
        'division_or_unknown':'Division OR missing profile','division_or_repeat':'Division OR previous pair'}


def independent_candidate_counts(profiles,linked):
    """Reconstruct candidate counts by sector cliques, not streamed filter masks."""
    names=sorted(profiles);n=len(names);index={c:i for i,c in enumerate(names)}
    result={'none':n*(n-1)//2};division_keys=None
    for level in ['section','division','class']:
        buckets={}
        for i,name in enumerate(names):
            for code in profiles[name][level]:buckets.setdefault(code,[]).append(i)
        chunks=[]
        for group in buckets.values():
            members=np.array(group,dtype=np.int64)
            chunks.extend(a*n+members[j+1:] for j,a in enumerate(members[:-1]))
        repeated=np.concatenate(chunks) if chunks else np.array([],dtype=np.int64)
        keys,frequencies=np.unique(repeated,return_counts=True)
        result[level]=len(keys)
        if level=='division':
            division_keys=keys
            cardinality=np.array([len(profiles[c]['division']) for c in names])
            union=cardinality[keys//n]+cardinality[keys%n]-frequencies
            result['jaccard_025']=int((frequencies/union>=.25).sum())
    missing=sum(not profiles[c]['division'] for c in names)
    known=n-missing
    result['division_or_unknown']=result['none']-known*(known-1)//2+result['division']
    previous=np.array([index[a]*n+index[b] for a,b in linked],dtype=np.int64)
    result['division_or_repeat']=len(np.union1d(division_keys,previous))
    return result


def verify_outputs(metrics,pred,manifest):
    assert manifest['architecture']=='sector_enriched_GCN_GRU'
    assert len(metrics)==168
    assert len(metrics[['phase','year','window','policy']].drop_duplicates())==168
    assert len(list(OUT.glob('model_through*.pt')))==56
    learning=pd.read_csv(OUT/'learning_checks.csv')
    assert len(learning)==56 and (learning.graph_gradient_l1>0).all() and (learning.parameter_change_l1>0).all()
    for name,expected in manifest['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
    cases=pd.read_parquet(ROOT/'data/processed/cases_clean.parquet').query('year<=2025')
    edges=pd.read_parquet(ROOT/'data/processed/case_company_edges_clean.parquet').query('year<=2025')
    reference=pd.read_csv(ROOT/'results/tables/feasibility_by_year.csv').set_index('target_year')
    checked_pairs=0
    for year in range(2020,2026):
        history=cases[cases.year<year]
        known={c for row in history.itertuples() for c in row.companies}
        linked={pair for row in history.itertuples() for pair in combinations(sorted(set(row.companies)),2)}
        positive={pair for row in cases[cases.year==year].itertuples()
                  for pair in combinations(sorted(set(row.companies)),2) if set(pair)<=known}
        year_pred=pred[pred.year==year]
        actual=[(a,b) in positive for a,b in zip(year_pred.company_a,year_pred.company_b)]
        repeated=[(a,b) in linked for a,b in zip(year_pred.company_a,year_pred.company_b)]
        assert np.array_equal(year_pred.observed,actual)
        assert np.array_equal(year_pred.repeated,repeated)
        checked_pairs+=len(year_pred)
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
                shared=bool(a['division']&b['division']);union=a['division']|b['division']
                rules={'none':True,'section':bool(a['section']&b['section']),
                    'division':shared,'class':bool(a['class']&b['class']),
                    'jaccard_025':bool(union) and len(a['division']&b['division'])/len(union)>=.25,
                    'division_or_unknown':shared or not a['division'] or not b['division'],
                    'division_or_repeat':shared or pair in linked}
                for p,keep in rules.items():
                    retained[p]+=bool(keep);novel[p]+=bool(keep) and pair not in linked
            expected_candidates=independent_candidate_counts(profiles,linked)
            for row in metrics[(metrics.year==year)&(metrics.window==window)].itertuples():
                ref=reference.loc[year]
                assert row.full_candidates==ref.candidates+ref.linked_pairs==len(known)*(len(known)-1)//2
                assert row.positives==ref.positives+ref.repeat_pairs==len(positive)
                assert row.first_positives==ref.positives
                assert row.retained_positives==retained[row.policy]
                assert row.first_retained==novel[row.policy]
                assert row.candidates==expected_candidates[row.policy]
                block=year_pred[(year_pred.window==window)&(year_pred.policy==row.policy)].sort_values('rank')
                assert len(block)==min(1000,row.candidates)
                assert block['rank'].tolist()==list(range(1,len(block)+1))
                assert not block.duplicated(['company_a','company_b']).any()
                assert (block.company_a<block.company_b).all()
                assert np.all(np.diff(block.score)<=0)
                ordered=block.sort_values(['score','company_a','company_b'],ascending=[False,True,True])
                assert ordered['rank'].tolist()==block['rank'].tolist()
                for k in [100,500,1000]:
                    chosen=block[block['rank']<=k]
                    assert len(chosen)==getattr(row,f'predictions{k}')
                    assert int(chosen.observed.sum())==getattr(row,f'hits{k}')
                    assert int((chosen.observed&~chosen.repeated).sum())==getattr(row,f'first_hits{k}')
    # Compare actual saved neural predictions with reloaded weights and scalers.
    helpers=load_neural_helpers();reload_checks=0
    for window in WINDOWS:
        for phase,last_year,year in [('validation',2019,2022),('test',2022,2025)]:
            example=prepare_example(cases,edges,year,window,helpers)
            names=example['snapshot']['names'];index={c:i for i,c in enumerate(names)}
            for policy in POLICIES:
                model=load_policy(helpers,last_year,window,policy)
                block=pred[(pred.phase==phase)&(pred.year==year)&(pred.window==window)&(pred.policy==policy)].sort_values('rank').head(10)
                keys=np.array([index[a]*len(names)+index[b] for a,b in zip(block.company_a,block.company_b)],dtype=np.int64)
                pairs=torch.from_numpy(np.column_stack([keys//len(names),keys%len(names)]))
                X=helpers['features'](example['window_snapshot'],keys)[0]
                tensor=torch.tensor((X-model['mean'])/model['scale'],dtype=torch.float32)
                with torch.no_grad():
                    scores=model['model'].score(model['model'].encode(example['graphs']),pairs,tensor).numpy()
                np.testing.assert_allclose(scores,block.score.to_numpy(),rtol=2e-5,atol=2e-5)
                reload_checks+=1
    return dict(yearly_rows=len(metrics),ranked_pairs=checked_pairs,neural_checkpoint_score_checks=reload_checks,
                score_examples_per_checkpoint=10,all_fits_have_graph_gradients=True,hashes_verified=True,
                positive_coverage_independently_rebuilt=True,filtered_candidate_counts_independently_rebuilt=True)


def draw_heatmap(table,filename,title):
    fig,axes=plt.subplots(1,3,figsize=(15,5.6),sharey=True)
    specs=[('hits100','Correct pairs in top 100'+(' × 3 years' if 'pooled' in title else ''),'Blues'),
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
                v=values[i,j]
                label=(f'{int(v)}' if column=='hits100' else f'{v:.3%}' if column=='candidate_reduction' and v>=.99995
                       else f'{v:.2%}' if column=='candidate_reduction' and v>0 else f'{v:.0%}')
                ax.text(j,i,label,ha='center',va='center',color='white' if v>maximum*.55 else '#152b3c',fontsize=11)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle(f'{title} · sector-enriched temporal GCN–GRU',fontsize=16,x=.57)
    fig.text(.02,.015,'Each cell is a separately trained temporal graph neural network. Recall includes pairs excluded by filtering.',fontsize=10,color='#40576a')
    fig.tight_layout(rect=(0,.045,1,.93));fig.savefig(OUT/filename,dpi=180,bbox_inches='tight');plt.close(fig)


def draw_hits(table):
    values=table.pivot(index='policy',columns='window',values='hits100').reindex(index=POLICIES,columns=WINDOWS).to_numpy()
    fig,ax=plt.subplots(figsize=(7.4,4.8))
    maximum=max(1,values.max())
    ax.imshow(values,cmap='Blues',vmin=0,vmax=maximum,aspect='auto')
    ax.set_xticks(range(4),[f'{w} year' if w==1 else f'{w} years' for w in WINDOWS])
    ax.set_yticks(range(7),[LABELS[p] for p in POLICIES])
    ax.tick_params(length=0,pad=9,labelsize=10)
    for i in range(7):
        for j in range(4):
            value=values[i,j]
            ax.text(j,i,str(int(value)),ha='center',va='center',fontsize=14,
                    color='white' if value>maximum*.55 else '#152b3c')
    for spine in ax.spines.values():spine.set_visible(False)
    ax.set_title('Temporal GCN–GRU: 2025\nCorrect pairs among the top 100',pad=18,fontsize=14)
    fig.text(.03,.02,'Separate training for each cell · exploratory evaluation',fontsize=9,color='#40576a')
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(OUT/'temporal_gnn_hits_2025.png',dpi=180,bbox_inches='tight');plt.close(fig)


def build_report():
    metrics=pd.read_csv(OUT/'metrics_by_year.csv');pred=pd.read_csv(OUT/'top1000_predictions.csv')
    manifest=json.loads((OUT/'manifest.json').read_text())
    selection=json.loads((OUT/'selection_before_test.json').read_text())
    verification=verify_outputs(metrics,pred,manifest)
    summary=aggregate(metrics);summary.to_csv(OUT/'aggregate_metrics.csv',index=False)
    val=summary[summary.phase=='validation'].sort_values(['hits100','hits1000','retained_positives','candidates','window','policy'],ascending=[False,False,False,True,True,True])
    val.to_csv(OUT/'validation_selection_ranking.csv',index=False)
    for label,part in [('filtered',val[val.policy!='none']),('unfiltered',val[val.policy=='none'])]:
        assert selection[label]==dict(window=int(part.iloc[0].window),policy=part.iloc[0].policy)
    test=summary[summary.phase=='test'];y2025=metrics[(metrics.phase=='test')&(metrics.year==2025)]
    columns=['window','policy','hits100','first_hits100','precision100','recall100','filter_recall','candidate_reduction']
    selected=[]
    comparison=list(selection.items())
    if selection['filtered']['window']!=selection['unfiltered']['window']:
        comparison.append(('matched_history_control',dict(window=selection['filtered']['window'],policy='none')))
    for label,config in comparison:
        for period,table in [('2023–2025',test),('2025',y2025)]:
            row=table[(table.window==config['window'])&(table.policy==config['policy'])].iloc[0]
            selected.append(dict(selection=label,period=period,**{c:row[c] for c in columns}))
    selected=pd.DataFrame(selected);selected.to_csv(OUT/'selected_comparison.csv',index=False)
    correct=pred[(pred.year==2025)&(pred['rank']<=100)&pred.observed].copy()
    future_cases=pd.read_parquet(ROOT/'data/processed/cases_clean.parquet').query('year==2025')
    pair_cases={}
    for case in future_cases.itertuples():
        for pair in combinations(sorted(set(case.companies)),2):
            pair_cases.setdefault(pair,[]).append(case.case_id)
    correct['case_ids']=['|'.join(sorted(pair_cases[(a,b)])) for a,b in zip(correct.company_a,correct.company_b)]
    correct.to_csv(OUT/'correct_predictions_2025.csv',index=False)
    correct[~correct.repeated].to_csv(OUT/'first_time_correct_predictions_2025.csv',index=False)
    draw_heatmap(y2025,'temporal_sector_pruning_2025.png','2025')
    draw_heatmap(test,'temporal_sector_pruning_2023_2025.png','2023–2025 pooled')
    draw_hits(y2025)
    def formatted(table):
        table=table.copy()
        for c in ['precision100','recall100','filter_recall','candidate_reduction']:
            if c in table:table[c]=table[c].map(lambda v:f'{v:.2%}')
        table['policy']=table.policy.map(LABELS)
        return table.to_markdown(index=False)
    report='\n'.join([
        '# Sector filtering with a temporal graph neural network','',
        '**Every trained model in this experiment is the sector-enriched GCN–GRU. No logistic, feature-only, or non-graph model is trained here.** Seven candidate policies × four histories give28 configurations, each fitted for development and refitted for final evaluation (56 neural checkpoints).','',
        '## Validation-selected comparison','',formatted(selected),'',
        'Filtered and unrestricted choices were selected separately using pooled 2020–2022 hits@100, then hits@1000, retained positives, fewer candidates, and deterministic window/policy order. Selection was saved before test scoring. When their lookbacks differ, matched_history_control additionally shows no filtering at the selected filtered model’s history length, without another selection step. All alternatives below are reported without substituting a test-favorable winner.','',
        '## Every 2025 configuration','',formatted(y2025[columns]),'',
        '![2025 temporal GNN comparison](temporal_sector_pruning_2025.png)','',
        '## Pooled 2023–2025','',formatted(test[columns]),'',
        '![Pooled temporal GNN comparison](temporal_sector_pruning_2023_2025.png)','',
        '## Architecture and training','',
        'The graph contains company, case, sector and regulation nodes. A shared message transform combines company/sector/regulation information at cases; sector hierarchy and company–sector profile messages enrich company states. A GRU carries those states through ordered annual graphs. A symmetric neural pair decoder receives the company-state product and absolute difference plus11 historical graph/activity pair features. Hidden16, dropout.1, Adam lr.001/weight_decay.001,25 epochs, seed42, two CPU threads.','',
        'Every policy/window has its own learned graph encoder, GRU and decoder, and a StandardScaler fitted only on that policy’s training examples. All retained positives plus up to20 uniform retained negatives per positive are used per target year. No logistic regression or feature-only neural control is fitted. Scalers are preprocessing rather than prediction models. Actual sample counts and graph-gradient/parameter-change checks are saved.','',
        'Development targets1991–2019, validation2020–2022, final refit1991–2022, exploratory evaluation2023–2025. Partial2026 is unused. Targets with fewer available historical years use the available history since1990.','',
        '## History and rules','',
        'For target Y, graph annual sequence, company features, sector hierarchy/profile information and pair features all use the requested [Y-W,Y) window. In2025 the windows are2024,2022–2024,2020–2024 and2015–2024. Profiles accumulate only within that window up to each annual graph’s date. Company eligibility and any-prior relationship status use all pre-Y history. A target-local cache prevents lookbacks leaking into each other.','',
        '- **No filter:** all pairs with both endpoints historically known.',
        '- **Shared broad sector:** a source section in common, e.g.C.',
        '- **Shared division:** a source division in common, e.g.C.10.',
        '- **Shared exact class:** a source class in common, e.g.C.10.11; broad codes do not imply detailed classes.',
        '- **Division overlap ≥25%:** Jaccard intersection/union at least.25.',
        '- **Division OR missing profile:** keep matching pairs or pairs where either endpoint lacks a division profile within the window.',
        '- **Division OR previous pair:** keep matching pairs or any historically observed relationship, even before the window.','',
        'Sector evidence describes participation in sector-tagged cases rather than verified company industries. Prefix hierarchy does not harmonize mixed NACE revisions. Missing profiles have zero similarity unless the explicit fallback retains them.','',
        '## Evaluation and verification','',
        'All eligible pairs are checked against each filter and every retained pair is scored by its actual trained graph encoder/GRU/decoder. No evaluation negative sampling. Exact streamed top100/500/1000 use descending score and alphabetical pair order for ties. Precision uses actual predictions returned; recall always includes all known-endpoint positives, including pruned pairs. first_hits100 measures first-time hits inside the repeat-inclusive ranking, not a separately trained first-time task. Candidate reduction is not a measured runtime speedup.','',
        f'Full eligible candidate and positive totals in all {verification["yearly_rows"]} yearly metric rows match the canonical feasibility counts. Filtered candidate counts were independently reconstructed using sector cliques and exact unions; actual positive coverage was reconstructed with sets. All {verification["ranked_pairs"]:,} exported ranked pairs were checked against original future/history labels, and hit counts/order were replayed. All56 saved neural checkpoints were reloaded, checking10 exported predictions per checkpoint. This does not independently rescore the entire population to prove global top1000 completeness. Each fit recorded nonzero graph gradients and changed parameters. Input/source hashes match the manifest; saved outputs and checkpoints have separate SHA256 hashes.','',
        'One seed, fixed settings and repeatedly inspected evaluation years: results remain exploratory. Dates are case initiation dates; historical public availability of metadata and retrospective identity normalization are unverified. Previously unseen future companies are excluded. Scores from sampled-negative training are uncalibrated. These bounded-history models are not an exact reproduction of earlier cumulative-profile fitted weights.','',
        '## Reproduce','',
        'From SNAM run `.venv/bin/python -u -m src.sector_temporal_pruning`, then `.venv/bin/python -m src.sector_temporal_pruning_report`. The companion notebook loads saved results by default; set RUN_TRAINING=True to retrain. Prior datasets and experiments remain unchanged.','',
        'Artifacts: model_through*.pt, scaler_through*.npz, loss_through*.csv, learning_checks.csv, training_samples.csv, graph_counts.csv, metrics_by_year.csv, aggregate_metrics.csv, top1000_predictions.csv, correct_predictions_2025.csv, first_time_correct_predictions_2025.csv, selected_comparison.csv, selection_before_test.json, manifest.json and verification.json.',''])
    (OUT/'README.md').write_text(report)
    verification.update(selection_replayed=True,versions={p:version(p) for p in ['torch','numpy','pandas','scipy','scikit-learn','matplotlib']})
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    output_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir())
                   if p.is_file() and p.name!='output_hashes.json'}
    (OUT/'output_hashes.json').write_text(json.dumps(output_hashes,indent=2)+'\n')
    print(selected.to_string(index=False))
    return metrics,summary,selected


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):build_report()
