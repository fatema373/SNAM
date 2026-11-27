"""Joint training with exact combined/first-time/repeat population evaluation."""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import tempfile
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src import joint_models as jm,full_population as fp,temporal_residual as tr
from src.literature_winners import make_example,pair_features,pairs_tensor

OFFSETS=[-6.,-3.,0.,3.,6.,9.]
VIEWS=['combined','first_time','repeat']


def atomic_bytes(path,value):
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as stream:
        temporary=stream.name;stream.write(value)
    try:os.replace(temporary,path)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)


def atomic_json(path,value):
    atomic_bytes(path,json.dumps(value,indent=2,allow_nan=False).encode())


def three_curves(first_positive,repeat_positive,levels,first_counts,repeat_scores,offset,first_total):
    shifted=repeat_scores+offset;pos_shifted=repeat_positive+offset
    repeat_counts=fp.count_at_levels(shifted,levels)
    return dict(first_time=fp.ranking_curve(first_positive,levels,first_counts,first_total),
        repeat=fp.ranking_curve(pos_shifted,levels,repeat_counts,len(repeat_scores)),
        combined=fp.ranking_curve(np.r_[first_positive,pos_shifted],levels,first_counts+repeat_counts,first_total+len(repeat_scores)))


def config():
    files=['src/joint_models.py','src/joint_experiment.py','src/full_population.py',
           'src/temporal_residual.py','src/literature_winners.py','src/sector_pruning.py']
    return dict(input_sha256=hashlib.sha256((fp.ROOT/'data/processed/cases_clean.parquet').read_bytes()).hexdigest(),
        source_sha256={name:hashlib.sha256((fp.ROOT/name).read_bytes()).hexdigest() for name in files},
        models=jm.NAMES,forecast_years=[2015,2020,2025],seeds=[42,43,44],validation_seed=42,
        validation='preceding calendar year; development targets1991 through forecast-2; final refit through forecast-1',
        regularization=[.001,.01,.1],temporal_histories=[3,5],epochs=50,transformer_epochs=20,
        hidden=32,learning_rate=.001,weight_decay=.001,loss='task-balanced weighted binary cross entropy within each year',
        samples='exact prior first-time samples plus all historical repeat candidates',
        transformer=dict(sequence=32,patch=32,channel=8,layers=2,heads=2,exact_cache=True),
        text_graph=dict(text='64hashed historical sector-description word/bigram features',activity=4,graph_years=3,layers=2),
        repeat_offsets=OFFSETS,selection='maximum combined full-population average precision; ties smaller absolute offset/simpler settings',
        decision_threshold='maximum validation full-population F1 separately for combined, first-time and repeat; higher threshold tie-break',
        evaluation='every eligible known-company pair; no activity/retrieval filter, no sampled evaluation negatives',
        batch_size=131072,transformer_batch_size=65536)


def prepare(cases,seeds):
    examples,graphs,samples,audit={},{},{s:{} for s in seeds},[]
    start=time.time()
    for year in range(1991,2026):
        e=make_example(cases,year);examples[year]=e;graphs[year]=tr.graph_sequence(cases,e['names'],year,5)
        if year<2025:
            hard=tr.hard_candidates(cases,e)
            for seed in seeds:
                s=jm.joint_sample(cases,e,seed*10000+year,hard);samples[seed][year]=s
                audit.append(dict(year=year,seed=seed,rows=len(s['y']),positives=int(s['y'].sum()),
                    first_rows=int((~s['repeat']).sum()),repeat_rows=int(s['repeat'].sum()),
                    sample_sha256=hashlib.sha256(s['keys'].tobytes()+s['y'].tobytes()+s['weight'].tobytes()).hexdigest()))
        if year%5==0:print(f'Prepared joint histories through{year}: {time.time()-start:.1f}s',flush=True)
    atomic_bytes(jm.OUT/'shared_training_samples.csv',pd.DataFrame(audit).to_csv(index=False).encode())
    return examples,graphs,samples


def fit(kind,subset,examples,graphs,seed,window,c,path,epochs):
    if path.exists():
        if kind=='logistic':
            with path.open('rb') as f:return dict(kind=kind,window=0,baseline=pickle.load(f))
        return jm.load(path)
    if kind=='logistic':
        data=[s for s in subset.values() if len(s['y'])]
        x=np.vstack([s['x'] for s in data]);y=np.concatenate([s['y'] for s in data]);w=np.concatenate([s['weight'] for s in data])
        model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,random_state=seed))
        model.fit(x,y,standardscaler__sample_weight=w,logisticregression__sample_weight=w)
        with path.open('wb') as f:pickle.dump(model,f)
        entry=dict(kind=kind,window=0,baseline=model)
    else:
        entry=jm.fit_neural(kind,subset,examples,graphs,seed,window,epochs);jm.save(entry,path)
    atomic_json(path.with_suffix('.training.json'),dict(rows=sum(len(s['y']) for s in subset.values()),
        years=[y for y,s in sorted(subset.items()) if len(s['y'])],first_rows=sum(int((~s['repeat']).sum()) for s in subset.values()),
        repeat_rows=sum(int(s['repeat'].sum()) for s in subset.values())))
    return entry


def score(entry,e,keys,h,is_repeat):
    raw=pair_features(e,keys)
    if entry['kind']=='logistic':values=entry['baseline'].decision_function(raw)
    else:
        x=torch.tensor((raw-entry['mean'])/entry['scale'],dtype=torch.float32)
        repeat=torch.full((len(keys),),is_repeat,dtype=torch.bool)
        values=entry['model'].score(e,pairs_tensor(e,keys),x,repeat,h,cached=True,
            overlap=(raw[:,8]>0)|(raw[:,9]>0)).numpy()
    values=np.asarray(values,dtype=np.float64)
    if not np.isfinite(values).all():raise RuntimeError('Nonfinite joint score')
    return values


SCHEMA=pa.schema([('key',pa.int64()),('company_a',pa.string()),('company_b',pa.string()),
    ('score',pa.float64()),('observed',pa.bool_()),('repeat',pa.bool_()),('case_ids',pa.string())])


def export(writer,e,keys,scores,threshold,repeat):
    keep=scores>=threshold;k=keys[keep];v=scores[keep]
    if not len(k):return
    writer.write_table(pa.Table.from_pydict(dict(key=k,company_a=[e['names'][i//e['n']] for i in k],
        company_b=[e['names'][i%e['n']] for i in k],score=v,observed=np.isin(k,np.array(sorted(e['positive_all']))),
        repeat=np.full(len(k),repeat,dtype=bool),case_ids=[';'.join(e['target_cases'].get(int(i),[])) for i in k]),schema=SCHEMA))


@torch.no_grad()
def evaluate(entry,e,graphs,meta,path,digest,choice=None):
    if path.exists():
        value=json.loads(path.read_text())
        if value['config_digest']!=digest:raise ValueError('Incompatible saved joint evaluation')
        return value
    start=time.time();model=entry.get('model');h=model.encode(e,graphs[-entry['window']:]) if model is not None else None
    batch=65536 if entry['kind']=='transformer' else fp.BATCH_SIZE
    first_pos=fp.positives(e,'first_time');repeat_pos=fp.positives(e,'repeat');repeat_keys=e['linked']
    repeat_values=np.concatenate([score(entry,e,repeat_keys[i:i+batch],h,True) for i in range(0,len(repeat_keys),batch)]) if len(repeat_keys) else np.empty(0)
    repeat_positive=repeat_values[np.isin(repeat_keys,repeat_pos)]
    ordinal=fp.candidate_ordinals(e,'first_time',first_pos);bids=ordinal//batch;needed=set(bids.tolist())
    first_positive=np.empty(len(first_pos),dtype=np.float64)
    for ib,keys in enumerate(fp.candidate_batches(e,'first_time',batch)):
        if ib in needed:
            scores=score(entry,e,keys,h,False);take=np.flatnonzero(bids==ib);first_positive[take]=scores[ordinal[take]%batch]
    offsets=OFFSETS if choice is None else [choice['repeat_offset']]
    levels=fp.score_levels(np.r_[first_positive,*[repeat_positive+d for d in offsets],
        [] if choice is None else list(choice['thresholds'].values())])
    counts=np.zeros(len(levels),dtype=np.int64);total=0
    key_digest,score_digest=hashlib.sha256(),hashlib.sha256()
    writers={}
    if choice is not None:
        for view in VIEWS:writers[view]=pq.ParquetWriter(str(path.with_suffix(f'.{view}.predicted.parquet'))+'.tmp',SCHEMA)
    try:
        for ib,keys in enumerate(fp.candidate_batches(e,'first_time',batch)):
            scores=score(entry,e,keys,h,False)
            if ib in needed:
                take=np.flatnonzero(bids==ib)
                if not np.array_equal(scores[ordinal[take]%batch],first_positive[take]):raise RuntimeError('Joint positive prepass mismatch')
            counts+=fp.count_at_levels(scores,levels);total+=len(keys);key_digest.update(keys.tobytes());score_digest.update(scores.tobytes())
            if choice is not None:
                export(writers['first_time'],e,keys,scores,choice['thresholds']['first_time'],False)
                export(writers['combined'],e,keys,scores,choice['thresholds']['combined'],False)
            if (ib+1)%(500 if entry['kind']=='transformer' else 250)==0:
                print(f'{path.stem}: {total:,}/{fp.candidate_count(e,"first_time"):,} first-time pairs; {time.time()-start:.1f}s',flush=True)
        if total!=fp.candidate_count(e,'first_time'):raise RuntimeError('Incomplete joint first-time population')
        trials=[]
        for offset in offsets:
            curves=three_curves(first_positive,repeat_positive,levels,counts,repeat_values,offset,total)
            trials.append((float(offset),curves))
        offset,curves=max(trials,key=lambda item:(item[1]['combined']['average_precision'],-abs(item[0]),-item[0]))
        thresholds={view:fp.best_threshold(curves[view])['threshold'] for view in VIEWS} if choice is None else choice['thresholds']
        if choice is not None:
            export(writers['repeat'],e,repeat_keys,repeat_values+offset,thresholds['repeat'],True)
            export(writers['combined'],e,repeat_keys,repeat_values+offset,thresholds['combined'],True)
    finally:
        for writer in writers.values():writer.close()
    metrics={}
    positive_scores=dict(first_time=first_positive,repeat=repeat_positive+offset,combined=np.r_[first_positive,repeat_positive+offset])
    for view in VIEWS:
        curve=curves[view];row=dict(**meta,view=view,year=e['year'],candidates=curve['total'],positives=curve['positives'],
            average_precision=curve['average_precision'],repeat_offset=offset,threshold=thresholds[view])
        if choice is not None:
            loc=int(np.flatnonzero(levels==thresholds[view])[0])
            row.update(fp.confusion_metrics(int((positive_scores[view]>=thresholds[view]).sum()),
                curve['predicted_counts'][loc],curve['positives'],curve['total']))
            final=path.with_suffix(f'.{view}.predicted.parquet');os.replace(str(final)+'.tmp',final)
        metrics[view]=row
    allkeys=np.r_[first_pos,repeat_pos];rawscores=np.r_[first_positive,repeat_positive]
    pd.DataFrame(dict(key=allkeys,raw_score=rawscores,repeat=np.r_[np.zeros(len(first_pos),bool),np.ones(len(repeat_pos),bool)],
        company_a=[e['names'][i//e['n']] for i in allkeys],company_b=[e['names'][i%e['n']] for i in allkeys],
        case_ids=[';'.join(e['target_cases'][int(i)]) for i in allkeys])).to_csv(path.with_suffix('.positive_scores.csv'),index=False)
    np.savez(path.with_suffix('.rank_counts.npz'),levels=levels,first_counts=counts,repeat_keys=repeat_keys,repeat_scores=repeat_values,
        first_positive=first_positive,repeat_positive=repeat_positive)
    result=dict(config_digest=digest,metrics=metrics,curves=curves,repeat_offset=offset,thresholds=thresholds,
        offset_trials=[dict(offset=d,combined_average_precision=c['combined']['average_precision']) for d,c in trials],
        first_candidate_sha256=key_digest.hexdigest(),first_score_sha256=score_digest.hexdigest(),
        repeat_candidate_sha256=hashlib.sha256(repeat_keys.tobytes()).hexdigest(),repeat_score_sha256=hashlib.sha256(repeat_values.tobytes()).hexdigest(),
        seconds=time.time()-start)
    atomic_json(path,result)
    print(f'Finished {path.stem}: '+str({v:round(metrics[v]['average_precision'],7) for v in VIEWS})+f'; {time.time()-start:.1f}s',flush=True)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--models',default=','.join(jm.NAMES));args=parser.parse_args()
    kinds=args.models.split(',');torch.set_num_threads(2);jm.OUT.mkdir(parents=True,exist_ok=True)
    cfg=config();digest=tr.digest_config(cfg);manifest=jm.OUT/'manifest.json'
    if manifest.exists() and tr.digest_config(json.loads(manifest.read_text()))!=digest:raise ValueError('Changed joint source/settings/data')
    atomic_json(manifest,cfg);sources=jm.OUT/'sources';sources.mkdir(exist_ok=True)
    for name in cfg['source_sha256']:atomic_bytes(sources/name.split('/')[-1],(fp.ROOT/name).read_bytes())
    cases=pd.read_parquet(fp.ROOT/'data/processed/cases_clean.parquet');start=time.time()
    with threadpool_limits(limits=2):
        examples,graphs,samples=prepare(cases,cfg['seeds'])
        for origin in cfg['forecast_years']:
            folder=jm.OUT/f'forecast_{origin}';folder.mkdir(exist_ok=True);f=fp.fold(origin)
            for kind in kinds:
                choices=([(0,c) for c in cfg['regularization']] if kind=='logistic' else
                    [(w,.01) for w in cfg['temporal_histories']] if kind in ['temporal','temporal_two'] else
                    [(3,.01)] if kind=='text_graph' else [(0,.01)])
                epochs=cfg['transformer_epochs'] if kind=='transformer' else cfg['epochs'];validation=[]
                for window,c in choices:
                    stem=f'validation_{kind}_w{window}_c{c}'
                    subset={y:s for y,s in samples[42].items() if y<=f['development_last']}
                    entry=fit(kind,subset,examples,graphs,42,window,c,folder/(stem+('.pkl' if kind=='logistic' else '.pt')),epochs)
                    meta=dict(phase='validation',forecast_year=origin,kind=kind,model=jm.NAMES[kind],seed=42,window=window,regularization=c,trained_through=f['development_last'])
                    validation.append(evaluate(entry,examples[f['validation_year']],graphs[f['validation_year']],meta,folder/(stem+'.json'),digest))
                best=max(validation,key=lambda r:(r['metrics']['combined']['average_precision'],-r['metrics']['combined']['window'],-r['metrics']['combined']['regularization']))
                m=best['metrics']['combined'];choice=dict(window=m['window'],regularization=m['regularization'],repeat_offset=best['repeat_offset'],thresholds=best['thresholds'])
                frozen=dict(config_digest=digest,fold=f,kind=kind,choice=choice,frozen_before_test=True,
                    validation_combined_average_precision=m['average_precision'])
                freeze=folder/f'selection_{kind}.json'
                if freeze.exists() and json.loads(freeze.read_text())!=frozen:raise ValueError('Joint frozen choice changed')
                atomic_json(freeze,frozen)
                for seed in cfg['seeds']:
                    stem=f'test_{kind}_seed{seed}';subset={y:s for y,s in samples[seed].items() if y<=f['final_last']}
                    entry=fit(kind,subset,examples,graphs,seed,choice['window'],choice['regularization'],folder/(stem+('.pkl' if kind=='logistic' else '.pt')),epochs)
                    meta=dict(phase='test',forecast_year=origin,kind=kind,model=jm.NAMES[kind],seed=seed,window=choice['window'],regularization=choice['regularization'],trained_through=f['final_last'])
                    evaluate(entry,examples[origin],graphs[origin],meta,folder/(stem+'.json'),digest,choice)
                atomic_json(jm.OUT/f'progress_{kind}_{origin}.json',dict(config_digest=digest,complete=True))
    if hashlib.sha256((fp.ROOT/'data/processed/cases_clean.parquet').read_bytes()).hexdigest()!=cfg['input_sha256']:raise RuntimeError('Input changed')
    for kind in kinds:atomic_json(jm.OUT/f'run_complete_{kind}.json',dict(config_digest=digest,seconds=time.time()-start))


if __name__=='__main__':main()
