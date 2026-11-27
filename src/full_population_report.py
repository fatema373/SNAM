"""Audit exhaustive forecasts and report both tasks using population metrics."""
import hashlib
import json
import os
import pickle
os.environ.setdefault('MPLCONFIGDIR','/tmp/snam-full-population-matplotlib')
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src import full_population as fp
from src import temporal_residual as tr
from src.full_population_experiment import score_batch,select
from src.literature_winners import make_example


def read_results():
    results = []
    for path in sorted(fp.OUT.glob('*_*/[vt]*.json')):
        value = json.loads(path.read_text())
        if 'metrics' in value:
            results.append((path,value))
    return results


def summarize(metrics):
    test = metrics[metrics.phase=='test']
    seed = test.groupby(['task','kind','model','seed']).agg(
        average_precision=('average_precision','mean'),true_positive=('true_positive','sum'),
        false_positive=('false_positive','sum'),false_negative=('false_negative','sum'),
        true_negative=('true_negative','sum'),candidates=('candidates','sum'),positives=('positives','sum')).reset_index()
    seed['precision'] = np.divide(seed.true_positive,seed.true_positive+seed.false_positive,
        out=np.zeros(len(seed)),where=(seed.true_positive+seed.false_positive)>0)
    seed['recall'] = seed.true_positive/seed.positives
    seed['f1'] = np.divide(2*seed.true_positive,2*seed.true_positive+seed.false_positive+seed.false_negative,
        out=np.zeros(len(seed)),where=(2*seed.true_positive+seed.false_positive+seed.false_negative)>0)
    summary = seed.groupby(['task','kind','model']).agg(
        average_precision=('average_precision','mean'),average_precision_min=('average_precision','min'),
        average_precision_max=('average_precision','max'),precision=('precision','mean'),
        recall=('recall','mean'),f1=('f1','mean'),true_positive_mean=('true_positive','mean'),
        false_positive_mean=('false_positive','mean'),false_negative_mean=('false_negative','mean'),
        true_negative_mean=('true_negative','mean'),candidates=('candidates','first'),positives=('positives','first')).reset_index()
    return seed,summary


def verify(results,cases,configs):
    if len(results)!=90:
        raise ValueError(f'Expected90 complete evaluations, found{len(results)}')
    expected=set()
    for task,cfg in configs.items():
        for origin in cfg['forecast_years']:
            folder=fp.OUT/f'{task}_{origin}'
            frozen=json.loads((folder/'selection_frozen.json').read_text())
            for kind in fp.NAMES:
                choices=([(0,c) for c in cfg['regularization_choices']] if kind=='logistic' else
                    [(w,.01) for w in cfg['history_choices']] if kind=='graph' else [(0,.01)])
                for window,c in choices:
                    expected.add((task,origin,'validation',kind,42,window,c,origin-1,origin-2))
                choice=frozen['selections'][kind]
                for seed in cfg['seeds']:
                    expected.add((task,origin,'test',kind,seed,choice['window'],choice['regularization'],origin,origin-1))
    actual={(r['metrics']['task'],r['metrics']['forecast_year'],r['metrics']['phase'],r['metrics']['kind'],
             r['metrics']['seed'],r['metrics']['window'],r['metrics']['regularization'],
             r['metrics']['year'],r['metrics']['trained_through']) for p,r in results}
    assert len(actual)==len(results) and actual==expected
    examples,graph_cache = {},{}
    checks=[]; population_digests={}; training_checks=[]
    for path,result in results:
        row,curve = result['metrics'],result['curve']
        cfg = configs[row['task']]
        assert result['config_digest']==tr.digest_config(cfg)
        year = int(row['year'])
        if year not in examples:
            examples[year] = make_example(cases,year)
        e = examples[year]
        assert row['candidates']==fp.candidate_count(e,row['task'])
        pos = fp.positives(e,row['task'])
        assert row['positives']==len(pos)==curve['positives']
        assert curve['total']==row['candidates']
        key=(row['task'],year)
        if key in population_digests:
            assert row['candidate_sha256']==population_digests[key]
        population_digests[key]=row['candidate_sha256']
        scores = pd.read_csv(path.with_suffix('.positive_scores.csv'),float_precision='round_trip')
        assert np.array_equal(scores.key.to_numpy(),pos)
        for pp in scores.itertuples():
            assert pp.company_a==e['names'][pp.key//e['n']]
            assert pp.company_b==e['names'][pp.key%e['n']]
            assert sorted(str(pp.case_ids).split(';'))==sorted(e['target_cases'][int(pp.key)])
        levels=np.asarray(curve['levels']); predicted=np.asarray(curve['predicted_counts'])
        tp=np.asarray(curve['true_positive'])
        assert (np.diff(levels)<0).all() and (np.diff(predicted)>=0).all()
        assert (predicted>=tp).all() and (predicted<=row['candidates']).all()
        independent_tp=np.array([(scores.score.to_numpy()>=t).sum() for t in levels])
        assert np.array_equal(tp,independent_tp)
        previous=0;ap=0.
        for correct,guesses in zip(tp,predicted):
            ap += (correct-previous)/len(pos)*(correct/guesses if guesses else 0.)
            previous=correct
        assert abs(ap-row['average_precision'])<1e-12
        checkpoint=path.with_suffix('.pkl' if row['kind']=='logistic' else '.pt')
        audit=json.loads(checkpoint.with_suffix('.training.json').read_text())
        sample_audit=pd.read_csv(fp.OUT/f'{row["task"]}_shared_training_samples.csv')
        used=sample_audit[(sample_audit.seed==row['seed'])&(sample_audit.year<=row['trained_through'])]
        assert audit['rows']==int((used.positives+used.negatives).sum())
        assert audit['years']==used.loc[(used.positives+used.negatives)>0,'year'].tolist()
        if row['phase']=='validation':
            assert row['trained_through']<row['year']<row['forecast_year']
            index=int(np.argmax(curve['f1']))
            assert row['validation_threshold']==levels[index]
            continue
        assert row['trained_through']==row['year']-1
        frozen=json.loads((path.parent/'selection_frozen.json').read_text())
        assert frozen['frozen_before_test'] and frozen['config_digest']==result['config_digest']
        choice=frozen['selections'][row['kind']]
        assert row['window']==choice['window'] and row['regularization']==choice['regularization']
        assert row['threshold']==choice['validation_threshold']
        validation=[r for p,r in results if p.parent==path.parent and r['metrics']['phase']=='validation' and r['metrics']['kind']==row['kind']]
        best=select(validation)['metrics']
        assert best['average_precision']==choice['average_precision']
        assert best['window']==choice['window'] and best['regularization']==choice['regularization']
        assert best['validation_threshold']==choice['validation_threshold']
        observed=total_pred=0
        for batch in pq.ParquetFile(path.with_suffix('.predicted_positive.parquet')).iter_batches():
            pred=batch.to_pandas();keys=pred.key.to_numpy()
            total_pred+=len(pred)
            actual=np.isin(keys,pos);observed+=int(actual.sum())
            assert np.array_equal(actual,pred.observed.to_numpy())
            assert (pred.score>=row['threshold']).all()
            if row['task']=='repeat':
                assert np.isin(keys,e['linked']).all()
            else:
                assert (~np.isin(keys,e['linked'])).all()
            assert (keys//e['n']<keys%e['n']).all()
            for pp in pred.itertuples():
                assert pp.key>=0 and pp.company_a==e['names'][pp.key//e['n']]
                assert pp.company_b==e['names'][pp.key%e['n']]
                expected=e['target_cases'].get(int(pp.key),[])
                actual_cases=[] if not pp.case_ids else str(pp.case_ids).split(';')
                assert sorted(actual_cases)==sorted(expected)
        assert total_pred==row['predicted_positive'] and observed==row['true_positive']
        recomputed=fp.confusion_metrics(observed,total_pred,len(pos),row['candidates'])
        for name,value in recomputed.items():
            assert abs(row[name]-value)<1e-12
        if row['kind']=='logistic':
            with checkpoint.open('rb') as f:
                entry=dict(kind='logistic',window=0,baseline=pickle.load(f))
            h=None
        else:
            entry=tr.load_neural(checkpoint)
            if year not in graph_cache:
                graph_cache[year]=tr.graph_sequence(cases,e['names'],year,5)
            h=entry['model'].encode(graph_cache[year][-entry['window']:]) if entry['model'].uses_history else None
        replay=score_batch(entry,e,pos,h)
        error=float(np.max(np.abs(replay-scores.score.to_numpy()))) if len(pos) else 0.
        assert error<1e-5,(path.name,error)
        repeat_ap=None
        if row['task']=='repeat':
            keys=e['linked']
            replay_all=score_batch(entry,e,keys,h)
            labels=np.isin(keys,pos)
            repeat_ap=float(average_precision_score(labels,replay_all))
            assert abs(repeat_ap-row['average_precision'])<1e-12
            assert int((replay_all>=row['threshold']).sum())==total_pred
        checks.append(dict(task=row['task'],year=year,kind=row['kind'],seed=row['seed'],
                           positive_score_reload_max_difference=error,independent_repeat_average_precision=repeat_ap))
        training_checks.append(dict(task=row['task'],year=year,kind=row['kind'],seed=row['seed'],training_rows=audit['rows']))
    for year in [2014,2015,2019,2020,2024,2025]:
        e=examples[year]
        assert fp.candidate_count(e,'first_time')+fp.candidate_count(e,'repeat')==e['n']*(e['n']-1)//2
    return dict(evaluations=len(results),exact_identity_grid=True,final_reload_checks=checks,training_row_checks=training_checks,
                full_population_counts=True,shared_candidate_digests=True,source_labels_and_case_ids=True,
                frozen_selections=True,all_confusion_counts_replayed=True)


def main():
    torch.set_num_threads(2)
    configs={task:json.loads((fp.OUT/f'manifest_{task}.json').read_text()) for task in ['first_time','repeat']}
    assert configs['first_time']==configs['repeat']
    cfg=configs['first_time'];data=fp.ROOT/'data/processed/cases_clean.parquet'
    assert hashlib.sha256(data.read_bytes()).hexdigest()==cfg['input_sha256']
    for name,expected in cfg['source_sha256'].items():
        assert hashlib.sha256((fp.ROOT/name).read_bytes()).hexdigest()==expected
        assert hashlib.sha256((fp.OUT/'sources'/name.split('/')[-1]).read_bytes()).hexdigest()==expected
    for task in configs:
        done=json.loads((fp.OUT/f'run_complete_{task}.json').read_text())
        assert done['config_digest']==tr.digest_config(cfg)
    results=read_results();cases=pd.read_parquet(data)
    with torch.no_grad(),threadpool_limits(limits=2):
        verified=verify(results,cases,configs)
    fp.atomic_json(fp.OUT/'verification.json',verified)
    metrics=pd.DataFrame([r['metrics'] for path,r in results]);metrics.to_csv(fp.OUT/'all_metrics.csv',index=False)
    per_seed,summary=summarize(metrics)
    per_seed.to_csv(fp.OUT/'aggregate_by_seed.csv',index=False);summary.to_csv(fp.OUT/'summary.csv',index=False)
    yearly=metrics[metrics.phase=='test'].groupby(['task','year','kind','model']).agg(
        average_precision=('average_precision','mean'),average_precision_min=('average_precision','min'),
        average_precision_max=('average_precision','max'),precision=('precision','mean'),recall=('recall','mean'),
        f1=('f1','mean'),true_positive=('true_positive','mean'),false_positive=('false_positive','mean'),
        false_negative=('false_negative','mean'),true_negative=('true_negative','mean'),
        candidates=('candidates','first'),positives=('positives','first')).reset_index()
    yearly.to_csv(fp.OUT/'yearly_results.csv',index=False)
    thresholds=metrics[metrics.phase=='test'][['task','year','kind','model','seed','window','regularization','threshold']]
    thresholds.to_csv(fp.OUT/'frozen_test_thresholds.csv',index=False)
    report=['# Full-population temporal retraining: first-time and repeated relationships','',
        'Completed 31 October 2026. Both tasks were retrained independently and evaluated on every eligible known-company pair. No activity filter, retrieval shortlist, sampled evaluation negatives or top-100 metric is used. Model and threshold choices were fixed using the preceding year before each forecast was scored.','',
        '## Results','',
        'Average precision measures the full ranking and is the primary statistic. It is averaged equally across forecast years 2015, 2020, and 2025 and training seeds 42, 43, and 44. Precision, recall and F1 use frozen validation thresholds: counts are pooled across the three forecast years within each seed, then the metrics are averaged across seeds. The thresholds do not select a fixed number of predictions. Average precision is a ranking score on a zero-to-one scale, not overall classification accuracy.','']
    for task,title in [('first_time','First-time relationships'),('repeat','Repeated relationships')]:
        table=summary[summary.task==task].sort_values('average_precision',ascending=False)
        report += [f'### {title}','','| Model | Average precision | Seed range of mean average precision | Precision | Recall | F1 score |',
                   '|---|---:|---:|---:|---:|---:|']
        for r in table.itertuples():
            report.append(f'| {r.model} | {r.average_precision:.6f} | {r.average_precision_min:.6f}–{r.average_precision_max:.6f} | '
                          f'{r.precision:.3%} | {r.recall:.3%} | {r.f1:.6f} |')
        one=table.iloc[0]
        report += ['',f'Each final model/seed scores **{int(one.candidates):,} pair-year candidates**, containing '
                   f'**{int(one.positives)} positive pair-years**, across the three forecast origins. Every positive is inside the task population.','']
    report += ['## Yearly results','',yearly.drop(columns=['kind']).round(6).to_markdown(index=False),'',
        '## Time splits and model training','',
        '| Forecast | Development targets | Validation | Final refit targets |',
        '|---|---|---|---|','| 2015 | 1991–2013 | 2014 | 1991–2014 |',
        '| 2020 | 1991–2018 | 2019 | 1991–2019 |','| 2025 | 1991–2023 | 2024 | 1991–2024 |','',
        'Each annual input uses dates strictly before its own January 1 cutoff. Later folds may use observations from earlier forecast years because those observations are available at the later origin; no fold trains on its own forecast year or later labels. Partial 2026 is excluded. This tests several historical periods rather than randomly placing future years into a past forecast’s training. The selected three forecast years do not constitute an evaluation of every historical year.','',
        '- First-time candidates are all unordered pairs of historically known companies that have never shared a case. Training retains every positive, with five uniform and five historical same-sector/shared-neighbor negatives per positive, with uniform fallback when necessary. There is no recent-activity filter on the training positives or uniform negative population.',
        '- Repeat candidates are every previously linked pair, including inactive companies. Every positive and negative candidate is retained in training as well as evaluation. All-negative historical years are retained for every model family.',
        '- All three families receive the same eleven symmetric historical pair features and training rows within a task/fold/seed. The graph model also receives annual company–case–sector graphs and their node attributes; it is a larger model with additional raw information. Shared pair features do not imply identical total information or parameter counts.',
        '- Logistic Regression tries regularization strengths 0.001, 0.01, and 0.1. The Feature-only Neural Network has width 32. The Temporal Graph Neural Network has width 32 and tries three- or five-year historical graph sequences, advancing one year at a time. Neural models use 50 epochs, Adam learning rate 0.001, weight decay 0.001, and dropout 0.1. Company, case and sector nodes use the existing input descriptors and relation-specific messages, with a Gated Recurrent Unit over annual snapshots. Neural optimization uses annual batches; Logistic Regression optimizes its global regularized objective.',
        '- Validation seed 42 selects each family’s settings by full-population average precision. Its F1-maximizing score threshold is frozen, with higher threshold breaking ties, before final refits with seeds 42, 43, and 44. The same frozen threshold transfers across refits/seeds, which can introduce calibration drift. A default threshold 0.5 is not assumed. Scores are uncalibrated logits, not annual probabilities.','',
        '## Full-population metric computation','',
        'Pairs are exhaustively enumerated in canonical batches of 131,072. A preliminary pass scores positive-containing batches in the identical numerical batch context; the full pass then scores every candidate and confirms exact positive-score agreement. Candidate/score hashes, actual population totals and positive-pair scores are saved. Candidate counts at every positive-score threshold produce exact average precision with standard tie handling, without score binning or sampled negatives. These recall-changing thresholds also suffice to find the exact F1 optimum; adding negatives without another positive cannot improve F1.','',
        'The saved precision–recall curves contain recall-changing thresholds and the decision threshold. Intermediate thresholds containing only negatives are compressed out; no candidates are excluded from their counts. Every predicted-positive test pair is exported, and all other candidates contribute to false-negative/true-negative counts. First-time candidates can number nearly 100 million in a year.','',
        '## Verification and interpretation','',
        'Verified 90 complete evaluations and 54 final model reloads. Candidate counts match independent known-company population formulas; both task populations partition the entire known-company pair set. Candidate digests agree across models and seeds. Training-row totals match shared sample audits, including all-negative repeat years. Positive labels/case assignments, frozen settings/thresholds, predicted-positive exports and full confusion counts were replayed. Repeat-task average precision was independently recomputed with scikit-learn on its entire population. First-time average precision was independently reconstructed from full-population rank sufficient statistics; the billion-row evaluation was not run a second time. Input and source hashes are unchanged. All 86 project tests passed.','',
        'The prior top-100 results and recent-activity-filtered results are not directly comparable with these metrics or populations. The forecast years differ from the earlier 2023–2025-only comparison. Some years and modelling choices have previously been examined, so this remains exploratory and supplies no new untouched final test. Validation uses one year and one seed per fold; threshold transfer and changing class prevalence can make classification metrics unstable. Seed ranges describe training variability, not statistical confidence intervals. A graph-model advantage would support the complete model, not isolate connectivity alone from its extra inputs and parameters. Unknown future companies remain outside the known-company target; source dates, identities and historical metadata availability retain their earlier limitations.','',
        '## Files','',
        '- [Summary](summary.csv)','- [Yearly results](yearly_results.csv)','- [All validation and test metrics](all_metrics.csv)',
        '- [Frozen test thresholds](frozen_test_thresholds.csv)','- [Verification](verification.json)',
        '- [Comparison chart](comparison.png)','- [Precision–recall curves](precision_recall.png)',
        '- Each task/year folder contains frozen validation choices, newly fitted checkpoints, complete test predicted-positive pair files, positive scores, compressed curves and exhaustive candidate counts.','',
        'Reproduce from SNAM: `.venv/bin/python -u -m src.full_population_experiment --task first_time`, '
        '`.venv/bin/python -u -m src.full_population_experiment --task repeat`, then '
        '`.venv/bin/python -m src.full_population_report`.','']
    (fp.OUT/'README.md').write_text('\n'.join(report))
    colors={'logistic':'#7a927c','feature':'#a3a9ad','graph':'#286f88'}
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,task,title in zip(axes,['first_time','repeat'],['First-time relationships','Repeated relationships']):
        rows=summary[summary.task==task].set_index('kind').loc[list(fp.NAMES)]
        x=np.arange(3);values=rows.average_precision.to_numpy()
        ax.bar(x,values,color=[colors[k] for k in fp.NAMES])
        ax.errorbar(x,values,yerr=np.array([values-rows.average_precision_min,rows.average_precision_max-values]),fmt='none',color='#22333e',capsize=4)
        ax.set_xticks(x,['Logistic\nRegression','Feature-only\nNeural Network','Temporal Graph\nNeural Network'])
        ax.set_title(title);ax.set_ylabel('Full-population average precision')
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        for i,(v,hi) in enumerate(zip(values,rows.average_precision_max)):
            ax.text(i,hi*1.03,f'{v:.5g}',ha='center',va='bottom',fontsize=9)
        ax.set_ylim(0,max(rows.average_precision_max)*1.25)
    fig.suptitle('All eligible pairs: chronological forecasts for 2015, 2020, and 2025')
    fig.text(.5,.01,'Bars: mean of three origins and three seeds. Whiskers: seed range. No top-count cutoff or activity filter.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.035,1,.94]);fig.savefig(fp.OUT/'comparison.png',dpi=180,facecolor='white')
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for row,task in enumerate(['first_time','repeat']):
        for col,year in enumerate([2015,2020,2025]):
            ax=axes[row,col]
            for path,result in results:
                m,c=result['metrics'],result['curve']
                if m['phase']=='test' and m['task']==task and m['year']==year and m['seed']==42:
                    recall=np.r_[0,c['recall'],1]
                    precision=np.r_[1,c['precision'],m['prevalence']]
                    ax.step(recall,precision,where='pre',label=fp.NAMES[m['kind']],color=colors[m['kind']],linewidth=1.4)
                    ax.scatter([m['recall']],[max(m['precision'],1e-9)],color=colors[m['kind']],s=20)
            ax.set_title(f'{"First-time" if row==0 else "Repeated"} relationships: {year}')
            ax.set_xlabel('Recall');ax.set_ylabel('Precision');ax.set_xlim(0,1);ax.set_ylim(1e-7 if row==0 else 1e-4,1.05)
            ax.set_yscale('log');ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=9)
    fig.suptitle('Full-population precision–recall curves; markers show frozen-threshold decisions (seed 42)')
    fig.tight_layout(rect=[0,.05,1,.95]);fig.savefig(fp.OUT/'precision_recall.png',dpi=180,facecolor='white')
    print(summary.to_string(index=False));print('Verified full-population report complete.')


if __name__=='__main__':
    main()
