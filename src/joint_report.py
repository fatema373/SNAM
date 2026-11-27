"""Verify and list the six jointly trained model families in all three views."""
import hashlib
import json
import os
import pickle
os.environ.setdefault('MPLCONFIGDIR','/tmp/snam-joint-models-matplotlib')
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src import joint_models as jm,full_population as fp,temporal_residual as tr
from src.joint_experiment import three_curves,score,OFFSETS,VIEWS
from src.literature_winners import make_example,pair_features,pairs_tensor


def read_results():
    result=[]
    for path in sorted(jm.OUT.glob('forecast_*/*.json')):
        value=json.loads(path.read_text())
        if 'curves' in value and 'metrics' in value:result.append((path,value))
    return result


def summarize(metrics):
    test=metrics[metrics.phase=='test']
    per_seed=test.groupby(['view','kind','model','seed']).agg(average_precision=('average_precision','mean'),
        true_positive=('true_positive','sum'),false_positive=('false_positive','sum'),
        false_negative=('false_negative','sum'),true_negative=('true_negative','sum'),
        candidates=('candidates','sum'),positives=('positives','sum')).reset_index()
    for name,num,den in [('precision',per_seed.true_positive,per_seed.true_positive+per_seed.false_positive),
                         ('recall',per_seed.true_positive,per_seed.positives),
                         ('f1',2*per_seed.true_positive,2*per_seed.true_positive+per_seed.false_positive+per_seed.false_negative)]:
        per_seed[name]=np.divide(num,den,out=np.zeros(len(per_seed)),where=den>0)
    summary=per_seed.groupby(['view','kind','model']).agg(average_precision=('average_precision','mean'),
        average_precision_min=('average_precision','min'),average_precision_max=('average_precision','max'),
        precision=('precision','mean'),recall=('recall','mean'),f1=('f1','mean'),true_positive_mean=('true_positive','mean'),
        false_positive_mean=('false_positive','mean'),false_negative_mean=('false_negative','mean'),
        true_negative_mean=('true_negative','mean'),candidates=('candidates','first'),positives=('positives','first')).reset_index()
    return per_seed,summary


def choices(kind,cfg):
    if kind=='logistic':return [(0,c) for c in cfg['regularization']]
    if kind in ['temporal','temporal_two']:return [(w,.01) for w in cfg['temporal_histories']]
    return [(3,.01)] if kind=='text_graph' else [(0,.01)]


def verify(results,cases,cfg,origins=None,kinds=None):
    origins=cfg['forecast_years'] if origins is None else origins
    kinds=list(jm.NAMES) if kinds is None else kinds
    if not set(origins)<=set(cfg['forecast_years']):raise ValueError('Unknown forecast origin')
    if not set(kinds)<=set(jm.NAMES):raise ValueError('Unknown model family')
    expected_count=len(origins)*sum(len(choices(k,cfg))+len(cfg['seeds']) for k in kinds)
    if len(results)!=expected_count:raise ValueError(f'Expected{expected_count} evaluations, found{len(results)}')
    digest=tr.digest_config(cfg);expected=set()
    for origin in origins:
        for kind in kinds:
            for window,c in choices(kind,cfg):expected.add((origin,'validation',kind,42,window,c,origin-1,origin-2))
            frozen=json.loads((jm.OUT/f'forecast_{origin}'/f'selection_{kind}.json').read_text())
            assert frozen['config_digest']==digest and frozen['frozen_before_test']
            choice=frozen['choice']
            for seed in cfg['seeds']:expected.add((origin,'test',kind,seed,choice['window'],choice['regularization'],origin,origin-1))
    actual=set()
    for path,result in results:
        m=result['metrics']['combined'];actual.add((m['forecast_year'],m['phase'],m['kind'],m['seed'],m['window'],m['regularization'],m['year'],m['trained_through']))
        assert set(result['metrics'])==set(VIEWS) and set(result['curves'])==set(VIEWS)
    assert len(actual)==len(results) and actual==expected
    examples,graphs,identities={},{},{}
    reloads=[];cache_checks=[];sample_audit=pd.read_csv(jm.OUT/'shared_training_samples.csv')
    for path,result in results:
        assert result['config_digest']==digest
        meta=result['metrics']['combined'];year=meta['year'];kind=meta['kind']
        if year not in examples:
            examples[year]=make_example(cases,year);graphs[year]=tr.graph_sequence(cases,examples[year]['names'],year,5)
        e=examples[year];pos_first=fp.positives(e,'first_time');pos_repeat=fp.positives(e,'repeat')
        positive=pd.read_csv(path.with_suffix('.positive_scores.csv'),float_precision='round_trip')
        assert positive.key.tolist()==np.r_[pos_first,pos_repeat].tolist()
        assert positive['repeat'].tolist()==np.r_[np.zeros(len(pos_first),bool),np.ones(len(pos_repeat),bool)].tolist()
        for pp in positive.itertuples():
            assert pp.company_a==e['names'][pp.key//e['n']] and pp.company_b==e['names'][pp.key%e['n']]
            assert sorted(str(pp.case_ids).split(';'))==sorted(e['target_cases'][int(pp.key)])
        ranks=np.load(path.with_suffix('.rank_counts.npz'))
        np.testing.assert_array_equal(ranks['repeat_keys'],e['linked'])
        np.testing.assert_array_equal(ranks['first_positive'],positive.loc[~positive['repeat'],'raw_score'])
        np.testing.assert_array_equal(ranks['repeat_positive'],positive.loc[positive['repeat'],'raw_score'])
        repeat_y=np.isin(e['linked'],pos_repeat)
        np.testing.assert_array_equal(ranks['repeat_scores'][repeat_y],ranks['repeat_positive'])
        key=year
        pair=(result['first_candidate_sha256'],result['repeat_candidate_sha256'])
        if key in identities:assert identities[key]==pair
        identities[key]=pair
        offset=result['repeat_offset']
        rebuilt=three_curves(ranks['first_positive'],ranks['repeat_positive'],ranks['levels'],ranks['first_counts'],
                             ranks['repeat_scores'],offset,fp.candidate_count(e,'first_time'))
        for view in VIEWS:
            row,curve=result['metrics'][view],result['curves'][view]
            assert row['view']==view and row['year']==year
            for field in ['phase','forecast_year','kind','model','seed','window','regularization','trained_through']:
                assert row[field]==meta[field]
            assert row['model']==jm.NAMES[kind]
            assert row['repeat_offset']==offset and row['threshold']==result['thresholds'][view]
            assert curve==rebuilt[view]
            expected_n=(e['n']*(e['n']-1)//2 if view=='combined' else fp.candidate_count(e,view))
            expected_p=(len(e['positive_all']) if view=='combined' else len(pos_first) if view=='first_time' else len(pos_repeat))
            assert row['candidates']==curve['total']==expected_n
            assert row['positives']==curve['positives']==expected_p
            tp=np.asarray(curve['true_positive']);pred=np.asarray(curve['predicted_counts'])
            manual=float(np.dot(np.diff(np.r_[0,tp])/expected_p,np.divide(tp,pred,out=np.zeros(len(tp)),where=pred>0)))
            assert abs(row['average_precision']-manual)<1e-12
            assert abs(curve['average_precision']-manual)<1e-12
        checkpoint=path.with_suffix('.pkl' if kind=='logistic' else '.pt')
        training=json.loads(checkpoint.with_suffix('.training.json').read_text())
        s=sample_audit[(sample_audit.seed==meta['seed'])&(sample_audit.year<=meta['trained_through'])]
        assert training['rows']==int(s.rows.sum())
        assert training['first_rows']==int(s.first_rows.sum()) and training['repeat_rows']==int(s.repeat_rows.sum())
        assert training['years']==s.loc[s.rows>0,'year'].tolist()
        if meta['phase']=='validation':
            trials=[]
            for delta in OFFSETS:
                cur=three_curves(ranks['first_positive'],ranks['repeat_positive'],ranks['levels'],ranks['first_counts'],ranks['repeat_scores'],delta,fp.candidate_count(e,'first_time'))
                trials.append((delta,cur))
            best_offset,best=max(trials,key=lambda item:(item[1]['combined']['average_precision'],-abs(item[0]),-item[0]))
            assert best_offset==offset
            for view in VIEWS:assert fp.best_threshold(best[view])['threshold']==result['thresholds'][view]
            assert meta['trained_through']<year<meta['forecast_year']
            continue
        assert meta['trained_through']==year-1
        frozen=json.loads((path.parent/f'selection_{kind}.json').read_text())
        choice=frozen['choice']
        assert meta['window']==choice['window'] and meta['regularization']==choice['regularization']
        assert result['repeat_offset']==choice['repeat_offset'] and result['thresholds']==choice['thresholds']
        validation=[r for p,r in results if p.parent==path.parent and r['metrics']['combined']['phase']=='validation' and r['metrics']['combined']['kind']==kind]
        best=max(validation,key=lambda r:(r['metrics']['combined']['average_precision'],-r['metrics']['combined']['window'],-r['metrics']['combined']['regularization']))
        assert best['metrics']['combined']['average_precision']==frozen['validation_combined_average_precision']
        assert best['thresholds']==choice['thresholds'] and best['repeat_offset']==choice['repeat_offset']
        assert best['metrics']['combined']['window']==choice['window'] and best['metrics']['combined']['regularization']==choice['regularization']
        for view in VIEWS:
            row=result['metrics'][view];seen=correct=0
            for batch in pq.ParquetFile(path.with_suffix(f'.{view}.predicted.parquet')).iter_batches():
                pred=batch.to_pandas();keys=pred.key.to_numpy();actual_repeat=np.isin(keys,e['linked'])
                assert np.array_equal(actual_repeat,pred['repeat'].to_numpy())
                if view=='first_time':assert (~actual_repeat).all()
                if view=='repeat':assert actual_repeat.all()
                assert (pred.score>=row['threshold']).all() and (keys>=0).all()
                assert (keys//e['n']<keys%e['n']).all()
                actual=np.isin(keys,np.array(sorted(e['positive_all'])))
                assert np.array_equal(actual,pred.observed.to_numpy());seen+=len(keys);correct+=int(actual.sum())
                for pp in pred.itertuples():
                    assert pp.company_a==e['names'][pp.key//e['n']] and pp.company_b==e['names'][pp.key%e['n']]
                    ids=[] if not pp.case_ids else str(pp.case_ids).split(';')
                    assert sorted(ids)==sorted(e['target_cases'].get(int(pp.key),[]))
            recomputed=fp.confusion_metrics(correct,seen,row['positives'],row['candidates'])
            for name,value in recomputed.items():assert abs(row[name]-value)<1e-12
        if kind=='logistic':
            with checkpoint.open('rb') as stream:entry=dict(kind=kind,window=0,baseline=pickle.load(stream))
            h=None
        else:
            entry=jm.load(checkpoint);h=entry['model'].encode(e,graphs[year][-entry['window']:])
        first_score=score(entry,e,pos_first,h,False);repeat_score=score(entry,e,pos_repeat,h,True)
        err=max(float(np.max(np.abs(first_score-ranks['first_positive']))),float(np.max(np.abs(repeat_score-ranks['repeat_positive']))))
        assert err<1e-5,(path.name,err)
        all_repeat=score(entry,e,e['linked'],h,True)
        assert np.max(np.abs(all_repeat-ranks['repeat_scores']))<1e-5
        repeat_ap=average_precision_score(repeat_y,all_repeat+offset)
        assert abs(repeat_ap-result['metrics']['repeat']['average_precision'])<1e-10
        reloads.append(dict(kind=kind,year=year,seed=meta['seed'],maximum_difference=err))
        if kind=='transformer':
            keys=np.r_[pos_first,pos_repeat];x=pair_features(e,keys)
            scaled=torch.tensor((x-entry['mean'])/entry['scale'],dtype=torch.float32)
            old=torch.tensor(np.isin(keys,e['linked']))
            uncached=entry['model'].score(e,pairs_tensor(e,keys),scaled,old,None,cached=False).numpy()
            difference=float(np.max(np.abs(uncached-np.r_[first_score,repeat_score])))
            assert difference<1e-5,(path.name,difference)
            cache_checks.append(dict(year=year,seed=meta['seed'],cached_uncached_maximum_difference=difference))
    coverage=[]
    for origin in origins:
        e=examples[origin]
        coverage.append(dict(year=origin,known_companies=e['n'],all_observed_future_pairs=e['all_target_pairs'],
            known_company_positive_pairs=len(e['positive_all']),first_time_positive_pairs=len(e['positive_first']),
            repeated_positive_pairs=len(e['positive_all'])-len(e['positive_first']),
            pairs_involving_unseen_companies=e['all_target_pairs']-len(e['positive_all'])))
    return dict(evaluations=len(results),metric_rows=3*len(results),verified_origins=origins,verified_models=kinds,
        known_company_coverage=coverage,exact_identity_grid=True,full_populations=True,
        labels_and_case_assignments=True,frozen_validation_choices=True,training_rows_match=True,
        final_model_reload_checks=reloads,transformer_exact_cache_checks=cache_checks)


def main():
    torch.set_num_threads(2);cfg=json.loads((jm.OUT/'manifest.json').read_text());digest=tr.digest_config(cfg)
    data=fp.ROOT/'data/processed/cases_clean.parquet';assert hashlib.sha256(data.read_bytes()).hexdigest()==cfg['input_sha256']
    for kind in jm.NAMES:assert json.loads((jm.OUT/f'run_complete_{kind}.json').read_text())['config_digest']==digest
    for name,expected in cfg['source_sha256'].items():
        assert hashlib.sha256((fp.ROOT/name).read_bytes()).hexdigest()==expected
        assert hashlib.sha256((jm.OUT/'sources'/name.split('/')[-1]).read_bytes()).hexdigest()==expected
    results=read_results();cases=pd.read_parquet(data)
    with torch.no_grad(),threadpool_limits(limits=2):verification=verify(results,cases,cfg)
    fp.atomic_json(jm.OUT/'verification.json',verification)
    coverage=pd.DataFrame(verification['known_company_coverage']);coverage.to_csv(jm.OUT/'known_company_coverage.csv',index=False)
    metrics=pd.DataFrame([row for path,r in results for row in r['metrics'].values()])
    metrics.to_csv(jm.OUT/'all_metrics.csv',index=False);per_seed,summary=summarize(metrics)
    per_seed.to_csv(jm.OUT/'aggregate_by_seed.csv',index=False);summary.to_csv(jm.OUT/'summary.csv',index=False)
    yearly=metrics[metrics.phase=='test'].groupby(['view','year','kind','model']).agg(
        average_precision=('average_precision','mean'),average_precision_min=('average_precision','min'),average_precision_max=('average_precision','max'),
        precision=('precision','mean'),recall=('recall','mean'),f1=('f1','mean'),true_positive=('true_positive','mean'),false_positive=('false_positive','mean'),
        false_negative=('false_negative','mean'),true_negative=('true_negative','mean'),candidates=('candidates','first'),positives=('positives','first')).reset_index()
    yearly.to_csv(jm.OUT/'yearly_results.csv',index=False)
    ap=summary.pivot(index=['kind','model'],columns='view',values='average_precision').reset_index()
    ap.to_csv(jm.OUT/'average_precision_comparison.csv',index=False)
    prior=pd.read_csv(fp.OUT/'summary.csv');references=[]
    for kind,old_kind in [('logistic','logistic'),('feature','feature'),('temporal','graph')]:
        for view in ['first_time','repeat']:
            old=float(prior[(prior.kind==old_kind)&(prior.task==view)].average_precision.iloc[0])
            new=float(summary[(summary.kind==kind)&(summary.view==view)].average_precision.iloc[0])
            references.append(dict(model=jm.NAMES[kind],view=view,separate_training_average_precision=old,joint_training_average_precision=new,difference=new-old))
    pd.DataFrame(references).to_csv(jm.OUT/'prior_separate_training_reference.csv',index=False)
    report=['# Joint training: all six model families, full populations','',
        'Completed 31 October 2026. All six families were freshly trained on first-time and repeated relationships together. The temporal graph model is tested with one output and with two task outputs sharing the same encoder. The Graph Convolutional Network with historical text and the Dynamic Graph Transformer are included under the revised exhaustive protocol.','',
        '## Full-population average precision','',
        'Higher is better. Values are means across forecast years 2015, 2020, and 2025 and final training seeds 42, 43, and 44. These are ranking scores, not overall classification accuracy. Each model/seed evaluates 204,627,573 combined pair-years: 204,576,459 first-time candidates and 51,114 repeated candidates. There are 426 combined positives: 345 first-time and 81 repeated. No activity filter, shortlist, sampled evaluation negatives or fixed top-count primary metric is used.','',
        '| Model | Combined | First-time | Repeated |','|---|---:|---:|---:|']
    for kind in jm.NAMES:
        row=ap[ap.kind==kind].iloc[0]
        report.append(f'| {jm.NAMES[kind]} | {row.combined:.6f} | {row.first_time:.6f} | {row["repeat"]:.6f} |')
    report+=['','## Precision, recall and F1 at frozen thresholds','',
        'Each view has its own threshold selected using validation F1 before test scoring. Counts are pooled across the three origins within each seed, then metrics are averaged across seeds. The combined threshold differs from the thresholds for the individual tasks, so combined confusion counts need not equal the sum of the separate-view decision counts.','']
    for view,title in [('combined','Combined relationships'),('first_time','First-time relationships'),('repeat','Repeated relationships')]:
        report += [f'### {title}','','| Model | Average precision | Precision | Recall | F1 score | Seed range of mean average precision |','|---|---:|---:|---:|---:|---:|']
        for kind in jm.NAMES:
            r=summary[(summary.kind==kind)&(summary.view==view)].iloc[0]
            report.append(f'| {jm.NAMES[kind]} | {r.average_precision:.6f} | {r.precision:.3%} | {r.recall:.3%} | {r.f1:.6f} | {r.average_precision_min:.6f}–{r.average_precision_max:.6f} |')
    report+=['','## Comparison with earlier separate training','',pd.DataFrame(references).round(6).to_markdown(index=False),'',
        'These reference rows use the same forecast years and full populations. However, joint training adds the other task, task-balanced loss weighting, combined-average-precision configuration selection and a validation-selected cross-task score offset. The differences describe these complete pipelines, not a pure causal test of shared representations alone. The two-output comparison shares both training examples and the temporal encoder design with the one-output version, with two different output heads. Text and transformer models did not previously have a completed full-population result to reuse.','',
        '## Data, model and time rules','',
        '- Every training year combines the exact prior full-population protocol’s first-time samples (all known positives plus five uniform and five historical hard negatives per positive) and all historical repeated-pair candidates, including all-negative years. Rows and eleven symmetric pair features match across all six families. Loss weights give each available stratum equal total weight within its year. Logistic Regression receives the same weights, including weighted feature scaling.',
        '- First-time and repeat membership are known from history. The two-output model uses the first-time head for a historically unlinked pair and the repeat head for a historical pair. Both heads send gradients through the shared temporal graph encoder. It never uses a future outcome to choose a head.',
        '- Forecast 2015 uses development targets 1991–2013 and validation 2014, then refits through 2014. Forecast 2020 uses development through 2018 and validation 2019, then refits through 2019. Forecast 2025 uses development through 2023 and validation 2024, then refits through 2024. Each input uses only dates before its own annual cutoff; graph windows advance one year at a time. Partial 2026 is unused.',
        '- Joint Logistic Regression tries regularization 0.001, 0.01 and 0.1. The feature-only network has width 32. One-/two-output temporal graph models use relation-specific company–case–sector messages and a Gated Recurrent Unit, trying three-/five-year histories. Other neural models have 50 epochs with Adam learning rate 0.001, weight decay 0.001 and dropout 0.1.',
        '- The Graph Convolutional Network has two graph convolution layers on a three-year company co-participation graph with normalized self-loops. It receives 64 hashed historical sector-description word/bigram features and four historical activity descriptors per company, plus the same eleven pair features in its decoder. Full legal-document text is unavailable, so this is a historical-sector-text adaptation.',
        '- The Dynamic Graph Transformer follows the DyGFormer design with 32 interactions (self plus up to 31 partners), patches of 32, four channels of width eight, two attention layers and two heads. Channels encode historical node features, event size, time gaps and pair-dependent neighbor co-occurrence. It receives the same pair features in its decoder and trains for 20 epochs. The changed patch size is explicit; it is a compact adaptation rather than the authors’ benchmark configuration.',
        '- Transformer caching is algebraically exact: pair-independent token channels and within-history counts are reused; when there is no historical common neighbor or earlier link, cross-history counts are zero. Potentially overlapping pairs recompute actual pair-dependent tokens. Joint attention and the pair decoder still execute for every candidate; this is not shortlist reranking or sampled evaluation. Cached/uncached trained-model scores are checked within 0.00001.',
        '- Model settings and the additive repeat-score offset are selected solely by combined validation average precision. Every family receives the same offset search: −6, −3, 0, 3, 6, 9. Ties favor smaller absolute offset and simpler settings. This makes cross-task ordering explicit when outputs and sampling prevalences differ. Within-stratum ordering is preserved by a constant shift. Scores remain uncalibrated ranking logits, not annual probabilities.',
        '- After settings and offset selection, separate validation F1-maximizing thresholds are fixed for all three views. These seed-42 thresholds transfer to refits and other seeds, so calibration drift can affect classification results. No test outcome changes a setting, offset or threshold.','',
        '## Known-company coverage','',coverage.to_markdown(index=False),'',
        'The complete evaluation population covers every historically known company pair. Pairs involving a company first observed during the forecast year are outside that defined task and are disclosed above, rather than silently counted as predictable known-company pairs. No recent-activity restriction is applied to known companies.','',
        '## Limits and verification','',
        'A larger combined score can come mainly from repeated relationships, which have much higher prevalence than first-time pairs. Always inspect both separate task columns. Seed ranges describe training variability and are not confidence intervals. Histories and modelling choices have previously been examined, so these remain exploratory results rather than a new untouched final test. Additional graph/text inputs and parameter counts differ across families; a win does not isolate graph connectivity alone. Metadata availability, case-derived sector labels, entity cleaning, the annual forecast horizon and exclusion of future unseen companies retain their earlier limits.','',
        'Verified all 84 validation/test model evaluations, all 252 view-specific metric rows and all 54 final checkpoint reloads. Complete identity grids, source/input hashes, shared training row counts, actual positive/case mappings, full population counts and candidate digests, frozen model/offset/threshold choices, and all exported test decisions/confusion counts are checked. Repeat average precision is independently recomputed over every repeated candidate. Combined and first-time average precision are reconstructed from exact full-population rank sufficient statistics; the billion-row first-time evaluation is not run a second time. Transformer cache checks cover all nine final trained checkpoints.','',
        '## Files','',
        '- [Average precision comparison](average_precision_comparison.csv)','- [Full summary](summary.csv)','- [Yearly results](yearly_results.csv)',
        '- [All validation and test metrics](all_metrics.csv)','- [Prior separate-training references](prior_separate_training_reference.csv)',
        '- [Known-company coverage](known_company_coverage.csv)',
        '- [Verification](verification.json)','- [Comparison chart](comparison.png)','- [Precision–recall curves](precision_recall.png)',
        '- Forecast folders contain every newly fitted model, frozen per-family choices, all actual-positive scores, exact rank-count arrays and every predicted-positive test pair for each of the three views.','',
        'Run from SNAM: `.venv/bin/python -u -m src.joint_experiment`, followed by `.venv/bin/python -m src.joint_report`.','']
    (jm.OUT/'README.md').write_text('\n'.join(report))
    colors=['#6e8f76','#a4a8ac','#286d89','#805e9c','#cc914c','#af625e']
    fig,axes=plt.subplots(1,3,figsize=(16,6))
    labels=['Joint Logistic\nRegression','Joint Feature-only\nNeural Network','Temporal Graph Neural Network\none output','Shared Temporal Graph Neural Network\ntwo outputs',
            'Graph Convolutional Network\nwith historical text','Dynamic Graph\nTransformer']
    for ax,view,title in zip(axes,VIEWS,['Combined relationships','First-time relationships','Repeated relationships']):
        tab=summary[summary.view==view].set_index('kind').loc[list(jm.NAMES)]
        vals=tab.average_precision.to_numpy();ax.barh(np.arange(6),vals,color=colors)
        ax.errorbar(vals,np.arange(6),xerr=np.array([vals-tab.average_precision_min,tab.average_precision_max-vals]),fmt='none',color='#24323b',capsize=3)
        ax.set_yticks(np.arange(6),labels if view=='combined' else []);ax.invert_yaxis();ax.set_title(title)
        ax.set_xlabel('Full-population average precision');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
        for i,(v,hi) in enumerate(zip(vals,tab.average_precision_max)):ax.text(hi*1.03,i,f'{v:.4g}',va='center',fontsize=8)
        ax.set_xlim(0,max(tab.average_precision_max)*1.25)
    fig.suptitle('Joint training: every eligible pair, forecasts 2015 / 2020 / 2025')
    fig.text(.5,.01,'Means across three forecast origins and three seeds; whiskers show seed ranges. Every first-time and repeated pair is scored.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,.94]);fig.savefig(jm.OUT/'comparison.png',dpi=180,facecolor='white')
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    for ax,view,title in zip(axes,VIEWS,['Combined relationships','First-time relationships','Repeated relationships']):
        for path,result in results:
            row=result['metrics'][view]
            if row['phase']=='test' and row['year']==2025 and row['seed']==42:
                curve=result['curves'][view];index=list(jm.NAMES).index(row['kind'])
                ax.step(np.r_[0,curve['recall'],1],np.r_[1,curve['precision'],row['positives']/row['candidates']],where='pre',color=colors[index],label=jm.NAMES[row['kind']],linewidth=1.3)
        ax.set_title(title);ax.set_xlabel('Recall');ax.set_ylabel('Precision');ax.set_xlim(0,1);ax.set_yscale('log');ax.set_ylim(1e-7 if view!='repeat' else 1e-4,1.05);ax.grid(alpha=.15)
    handles,legend=axes[0].get_legend_handles_labels();fig.legend(handles,legend,loc='lower center',ncol=2,fontsize=8)
    fig.suptitle('Full-population precision–recall curves for 2025, seed 42')
    fig.tight_layout(rect=[0,.16,1,.95]);fig.savefig(jm.OUT/'precision_recall.png',dpi=180,facecolor='white')
    print(ap.to_string(index=False));print(summary.to_string(index=False));print('Joint all-model report verified.')


if __name__=='__main__':main()
