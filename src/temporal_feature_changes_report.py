"""Audit and present the controlled temporal GNN feature comparison."""
from itertools import combinations
import hashlib
import json
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/snam-temporal-pruning-mpl')
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from src.temporal_feature_changes import (ROOT,OUT,WINDOW,POLICY,GROUPS,MAIN_NAMES,
    load_neural_helpers,prepare_changes,load_model,aggregate)
from src.build_sector_graph import sector_path,sector_level

LABELS={'baseline':'Current GNN','changes':'GNN + changes','reduced':'GNN with reduced pair features',
        'combined':'Reduced pair features + changes'}


def verify(metrics,pred,manifest,selection):
    for name,expected in manifest['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
    cases=pd.read_parquet(ROOT/'data/processed/cases_clean.parquet').query('year<=2025')
    edges=pd.read_parquet(ROOT/'data/processed/case_company_edges_clean.parquet').query('year<=2025')
    assert cases.case_id.is_unique and not edges.duplicated(['case_id','company']).any()
    ref=pd.read_csv(ROOT/'results/tables/feasibility_by_year.csv').set_index('target_year')
    assert len(metrics)==39 and len(metrics[['phase','year','policy']].drop_duplicates())==39
    for year in range(2020,2026):
        history=cases[cases.year<year];known={c for row in history.itertuples() for c in row.companies}
        names=sorted(known);index={c:i for i,c in enumerate(names)};n=len(names)
        linked={pair for row in history.itertuples() for pair in combinations(sorted(set(row.companies)),2)}
        positive={pair for row in cases[cases.year==year].itertuples() for pair in combinations(sorted(set(row.companies)),2) if set(pair)<=known}
        profiles={c:set() for c in known}
        for row in history[history.year>=year-WINDOW].itertuples():
            codes={p for code in row.sectors for p in sector_path(code) if sector_level(p)=='division'}
            for company in row.companies:profiles[company].update(codes)
        buckets={}
        for company in names:
            for code in profiles[company]:buckets.setdefault(code,[]).append(index[company])
        chunks=[]
        for group in buckets.values():
            members=np.array(group,dtype=np.int64)
            chunks.extend(a*n+members[j+1:] for j,a in enumerate(members[:-1]))
        shared=len(np.unique(np.concatenate(chunks))) if chunks else 0
        observed_profiles=sum(bool(profiles[c]) for c in names)
        candidates=n*(n-1)//2-observed_profiles*(observed_profiles-1)//2+shared
        retained=sum(bool(profiles[a]&profiles[b]) or not profiles[a] or not profiles[b] for a,b in positive)
        year_pred=pred[pred.year==year]
        assert np.array_equal(year_pred.observed,[(a,b) in positive for a,b in zip(year_pred.company_a,year_pred.company_b)])
        assert np.array_equal(year_pred.repeated,[(a,b) in linked for a,b in zip(year_pred.company_a,year_pred.company_b)])
        for row in metrics[metrics.year==year].itertuples():
            assert row.candidates==candidates and row.retained_positives==retained
            assert row.full_candidates==ref.loc[year].candidates+ref.loc[year].linked_pairs
            assert row.positives==ref.loc[year].positives+ref.loc[year].repeat_pairs==len(positive)
            block=year_pred[year_pred.config==row.policy].sort_values('rank')
            assert len(block)==min(1000,candidates) and not block.duplicated(['company_a','company_b']).any()
            assert block['rank'].tolist()==list(range(1,len(block)+1))
            assert block.sort_values(['score','company_a','company_b'],ascending=[False,True,True])['rank'].tolist()==block['rank'].tolist()
            for k in [100,500,1000]:
                chosen=block[block['rank']<=k];hits=int(chosen.observed.sum())
                assert hits==getattr(row,f'hits{k}') and len(chosen)==getattr(row,f'predictions{k}')
                assert int((chosen.observed&~chosen.repeated).sum())==getattr(row,f'first_hits{k}')
                assert np.isclose(getattr(row,f'precision{k}'),hits/len(chosen))
                assert np.isclose(getattr(row,f'recall{k}'),hits/len(positive))
    summary=aggregate(metrics)
    ablations=summary[(summary.phase=='validation')&summary.policy.str.startswith('without_')].copy()
    ablations['kept']=ablations.policy.map(lambda p:11-len(GROUPS[p.removeprefix('without_')]))
    ablations=ablations.sort_values(['hits100','hits1000','kept','policy'],ascending=[False,False,True,True])
    assert selection['removed_group']==ablations.iloc[0].policy.removeprefix('without_')
    ranking=summary[(summary.phase=='validation')&summary.policy.isin(MAIN_NAMES)].sort_values(['hits100','hits1000','policy'],ascending=[False,False,True])
    assert selection['validation_selected_method']==ranking.iloc[0].policy
    # The baseline uses the same neural weights as before, not a numerically
    # different retraining that could confound the feature comparison.
    for year in [2019,2022]:
        old=torch.load(ROOT/f'results/analysis/sector_temporal_pruning/model_through{year}_5yr_{POLICY}.pt',weights_only=True)['state_dict']
        new=torch.load(OUT/f'model_baseline_through{year}.pt',weights_only=True)['state_dict']
        assert all(torch.equal(old[k],new[k]) for k in old)
        reference=np.load(OUT/f'scaler_baseline_through{year}.npz')
        for file in OUT.glob(f'scaler_*_through{year}.npz'):
            scaler=np.load(file)
            np.testing.assert_array_equal(reference['mean'],scaler['mean'])
            np.testing.assert_array_equal(reference['scale'],scaler['scale'])
    previous=pd.read_csv(ROOT/'results/analysis/sector_temporal_pruning/metrics_by_year.csv')
    old=previous[(previous.window==WINDOW)&(previous.policy==POLICY)].set_index(['phase','year'])
    for row in metrics[metrics.policy=='baseline'].itertuples():
        original=old.loc[(row.phase,row.year)]
        for column in ['candidates','retained_positives','hits100','hits500','hits1000','first_hits100']:
            assert getattr(row,column)==original[column],column
    helpers=load_neural_helpers();reload_checks=0
    for year,last_year,phase in [(2022,2019,'validation'),(2025,2022,'test')]:
        e=prepare_changes(cases,edges,year,helpers);n=e['snapshot']['n'];idx={c:i for i,c in enumerate(e['snapshot']['names'])}
        files=sorted(OUT.glob(f'model_*_through{last_year}.pt'))
        for file in files:
            config=torch.load(file,weights_only=True)['config'];entry=load_model(helpers,last_year,config)
            block=pred[(pred.phase==phase)&(pred.year==year)&(pred.config==config['name'])].sort_values('rank').head(10)
            keys=np.array([idx[a]*n+idx[b] for a,b in zip(block.company_a,block.company_b)],dtype=np.int64)
            x=helpers['features'](e['window_snapshot'],keys)[0]
            with torch.no_grad():
                score=entry['model'].score(entry['model'].encode(e['graphs']),torch.tensor(np.c_[keys//n,keys%n]),
                    torch.tensor((x-entry['mean'])/entry['scale'],dtype=torch.float32)).numpy()
            np.testing.assert_allclose(score,block.score.to_numpy(),rtol=2e-5,atol=2e-5)
            reload_checks+=1
    learning=pd.read_csv(OUT/'learning_checks.csv')
    assert len(learning)==12 and (learning.graph_gradient>0).all() and (learning.parameter_change>0).all()
    assert (learning[learning.config.isin(['changes','combined'])].change_gradient>0).all()
    assert (learning.training_action=='reused_baseline').sum()==2
    assert (learning.training_action=='new_fit').sum()==10
    return dict(metric_rows=len(metrics),ranked_pairs=len(pred),checkpoint_score_checks=reload_checks,
        sampled_scores_per_checkpoint=10,baseline_weights_identical=True,baseline_rank_metrics_reproduced=True,
        candidate_counts_independently_rebuilt=True,labels_and_rankings_verified=True,selection_replayed=True,
        fresh_neural_fits=10,reused_baseline_checkpoints=2,reduced_development_checkpoint_is_alias=True)


def build_report():
    metrics=pd.read_csv(OUT/'metrics_by_year.csv');pred=pd.read_csv(OUT/'top1000_predictions.csv')
    manifest=json.loads((OUT/'manifest.json').read_text());selection=json.loads((OUT/'selection_before_test.json').read_text())
    verification=verify(metrics,pred,manifest,selection)
    summary=aggregate(metrics);summary.to_csv(OUT/'aggregate_metrics.csv',index=False)
    main=summary[summary.policy.isin(MAIN_NAMES)]
    test=main[main.phase=='test'].set_index('policy').loc[MAIN_NAMES].reset_index()
    y2025=metrics[(metrics.phase=='test')&(metrics.year==2025)].set_index('policy').loc[MAIN_NAMES].reset_index()
    result=pd.DataFrame(dict(method=[LABELS[n] for n in MAIN_NAMES],
        correct_2025=y2025.hits100.to_numpy(),first_time_2025=y2025.first_hits100.to_numpy(),
        correct_2023_2025=test.hits100.to_numpy(),first_time_2023_2025=test.first_hits100.to_numpy(),
        precision_2025=y2025.precision100.to_numpy(),recall_2025=y2025.recall100.to_numpy(),
        correct_2023_2025_top500_per_year=test.hits500.to_numpy(),
        correct_2023_2025_top1000_per_year=test.hits1000.to_numpy(),
        first_time_2023_2025_top1000_per_year=test.first_hits1000.to_numpy()))
    result.to_csv(OUT/'main_comparison.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),sharey=True)
    labels=[LABELS[n] for n in MAIN_NAMES]
    for ax,values,title,denom in [(axes[0],result.correct_2025,'2025',100),(axes[1],result.correct_2023_2025,'2023–2025',300)]:
        bars=ax.barh(range(4),values,color=['#365b78','#497da2','#497da2','#497da2'],height=.62)
        ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set_xlim(0,max(1,values.max())*1.25)
        ax.set_title(title);ax.set_xlabel(f'Correct pairs / {denom} predictions')
        for bar,v in zip(bars,values):ax.text(v+.1,bar.get_y()+bar.get_height()/2,str(v),va='center',fontsize=12)
        for side in ['top','right','left']:ax.spines[side].set_visible(False)
        ax.tick_params(axis='y',length=0)
    fig.suptitle('Temporal GCN–GRU: feature changes and reduction',fontsize=14)
    fig.text(.02,.01,'Same five-year history, candidate filter and training pairs · one seed · exploratory evaluation',fontsize=9,color='#40576a')
    fig.tight_layout(rect=(0,.05,1,.93));fig.savefig(OUT/'feature_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
    correct=pred[(pred.phase=='test')&(pred['rank']<=100)&pred.observed].copy()
    pair_cases={}
    cases=pd.read_parquet(ROOT/'data/processed/cases_clean.parquet')
    for row in cases[cases.year.isin([2023,2024,2025])].itertuples():
        for pair in combinations(sorted(set(row.companies)),2):pair_cases.setdefault((int(row.year),*pair),[]).append(row.case_id)
    correct['case_ids']=['|'.join(sorted(pair_cases[(y,a,b)])) for y,a,b in zip(correct.year,correct.company_a,correct.company_b)]
    correct.to_csv(OUT/'correct_predictions.csv',index=False)
    ablation=pd.read_csv(OUT/'ablation_validation.csv')
    columns=['phase','policy','hits100','first_hits100','hits500','first_hits500','hits1000','first_hits1000','precision100','recall100']
    report='\n'.join([
        '# Temporal GNN: graph changes and feature reduction','',
        '**All prediction models are sector-enriched GCN–GRUs.** This is a controlled comparison with five-year history, the fixed division-match OR missing-history candidate filter, and identical sampled training pairs.','',
        'The target is whether two historically known companies participate together in at least one merger case during the following calendar year, including repeated relationships. It does not identify a directed acquirer–target transaction.','',
        '## Four main results','',result.to_markdown(index=False),'',
        'Top100/year means300 predictions pooled over2023–2025; top500/year means1500; top1000/year means3000. None of the tested variants improves pooled recovery at those budgets. Reduced and combined variants tie the baseline at top100 but recover fewer true pairs at larger budgets.','',
        '![Feature comparison](feature_comparison.png)','',
        f'Validation selected **{selection["validation_selected_method"]}** among the four methods. The reduced-feature candidate removes **{selection["removed_group"]}**, columns{selection["removed_columns"]}, chosen on2020–2022 validation only. The combined model removes those same columns and adds graph changes. Test outcomes do not replace these frozen decisions.','',
        '## Validation feature-removal trials','',ablation[['policy','hits100','hits1000','kept_pair_features']].to_markdown(index=False),'',
        'Five reductions were tried: all activity columns[0,1,2,3], recency/gaps[6,7], structure/shared-neighbor features[4,5,8], previous pair frequency/recency[9,10], and duplicate-only activity[2,3]. The duplicate-only columns exactly repeat[0,1] within a five-year history. Reduced features refers to the explicit pair decoder inputs; graph node descriptors remain unchanged. Removing a group successfully is evidence about this model/run, not proof the information is universally irrelevant.','',
        '## What changed between graphs','',
        'Each annual company node receives eight change inputs before graph messages: signed log change in case count; log numbers of newly observed, absent and continuing partners; log numbers of newly observed, absent and continuing sector divisions; and a previous-graph-available flag. Counts compare consecutive years with aligned company identities and deduplicated partners/sectors. A partner absent this year is not assumed to have ended a relationship. Changes refer to the preceding year, not first-ever observations.','',
        'Count features use log1p/5; the case-count difference preserves its sign. The first graph in each lookback has zero change features, because the preceding graph lies outside the fixed history. The added input is a learned8→16 projection into company representations before the existing company–case/sector graph messages and GRU. It does not replace graph processing.','',
        '## Training and controls','',
        'Hidden16,25 epochs, dropout.1, Adam lr.001/weight_decay.001, seed42, two CPU threads. Development targets1991–2019; validation2020–2022; final refit1991–2022; exploratory test2023–2025. Same candidate filter, training-pair identities, original eleven-column scaling statistics and full-population evaluation across methods. Features are dropped after preprocessing; surviving columns therefore keep identical scaling.','',
        'The baseline reuses the exact prior same-setting neural checkpoints after checking source/data hashes and exact scaling statistics. An attempted fresh baseline replay matched scaler statistics and almost matched losses but did not reproduce weights bitwise; that replay was stopped before validation and is not used as the control. There are10 new neural fits,2 reused baseline checkpoints, and one additional saved alias of the selected reduction’s development checkpoint. The alias is not a separate fit.','',
        'Removal selection: pooled validation hits100, then hits1000, fewer retained pair features, then name. The combined method uses that same selected group rather than choosing another removal. Final method selection uses validation hits100, then hits1000, then name, frozen before test evaluation. All four main methods are reported.','',
        '## Validation and test detail','',main[columns].to_markdown(index=False),'',
        'Every retained candidate is scored, without negative sampling at evaluation. Top100/500/1000 rankings use score then alphabetical pair order. Recall includes eligible positives excluded by the fixed filter. Known-endpoint eligibility uses all earlier history, while graph features and changes use only the five-year lookback.','',
        '## Verification and limits','',
        f'{verification["metric_rows"]} metric rows and{verification["ranked_pairs"]:,} exported pairs were checked. Candidate counts were independently reconstructed through division-clique unions and missing-profile counts; actual future/history labels and ranking/hit counts were replayed. Both baseline weight sets and baseline ranking metrics match prior saved results. Every saved neural checkpoint was reloaded and10 exported scores checked. This is not a second exhaustive scoring to independently prove global top1000 completeness. Graph gradients and change-input gradients were checked during fitting.','',
        'One seed, different parameter counts between variants, reused evaluation years and a previously selected history/filter: results are exploratory and do not establish statistical significance or an independent performance improvement. Sector profiles describe case participation, not verified company industries. Source taxonomy revisions, retrospective entity normalization and metadata availability remain unresolved. Previously unseen companies and partial2026 are excluded. Sampled-training scores are uncalibrated.','',
        '## Reproduce','',
        'From SNAM: `.venv/bin/python -u -m src.temporal_feature_changes`, then `.venv/bin/python -m src.temporal_feature_changes_report`. The executed notebook loads saved results by default; RUN_TRAINING=True repeats the experiment. Existing datasets and earlier experiments are preserved.',''])
    (OUT/'README.md').write_text(report)
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='output_hashes.json'}
    (OUT/'output_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(result.to_string(index=False))
    return metrics,summary,result


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):build_report()
