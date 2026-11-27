"""Tune loss parameters at the pruning/history chosen by full-sweep validation.

Uses the exact existing optimizer loop with an isolated loss-spec namespace;
never mutates the fixed-sweep or earlier experiment globals/artifacts.
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import gc
import hashlib
import json
import time
from types import FunctionType
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from src import simple_gnn_all_pruning_losses as sweep

ROOT=sweep.ROOT
REFERENCE=sweep.OUT
OUT=ROOT/'results/analysis/simple_gnn_loss_tuning'
CANDIDATES={name:dict(spec) for name,spec in sweep.LOSSES.items()}
CANDIDATES.update(weighted_w20={'pos_weight':20.},weighted_w50={'pos_weight':50.})
for alpha in [.25,.5,.75]:
    for gamma in [1,2,5]:
        name='focal' if (alpha,gamma)==(.25,1) else f'focal_a{alpha}_g{gamma}'
        CANDIDATES[name]={'alpha':alpha,'gamma':float(gamma)}


def tuning_loss(logits,labels,name):
    spec=CANDIDATES[name]
    ce=F.binary_cross_entropy_with_logits(logits,labels,reduction='none')
    if 'alpha' in spec:
        alpha=torch.where(labels==1,spec['alpha'],1-spec['alpha'])
        return (alpha*(-torch.expm1(-ce)).pow(spec['gamma'])*ce).mean()
    return (torch.where(labels==1,spec['pos_weight'],1.)*ce).mean()


def fit_candidate(examples,helpers,last_year,window,policy,loss_name,destination,epochs=sweep.EPOCHS):
    # A separate function namespace lets us reuse the exact checked optimizer
    # loop while preserving fixed-grid globals and their recorded source hashes.
    namespace=dict(sweep.fit_setting.__globals__)
    namespace.update(LOSSES=CANDIDATES,binary_loss=tuning_loss)
    fit=FunctionType(sweep.fit_setting.__code__,namespace,argdefs=sweep.fit_setting.__defaults__)
    return fit(examples,helpers,last_year,window,policy,loss_name,destination,epochs=epochs)


def load_candidate(checkpoint,helpers,policy,window,last_year,name):
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    expected=dict(architecture=sweep.ARCHITECTURE,hidden=16,pair_features=0,policy=policy,
                  window=window,last_year=last_year,loss_name=name,loss_spec=CANDIDATES[name],seed=sweep.SEED)
    if any(saved.get(k)!=v for k,v in expected.items()):raise ValueError('Tuning checkpoint mismatch')
    model=helpers['TemporalGraphModel'](hidden=16)
    model.load_state_dict(saved['state_dict'])
    return model.eval()


def choose_losses(metrics):
    totals=metrics[metrics.phase=='validation'].groupby('loss',as_index=False)[['hits100','hits1000']].sum()
    chosen={}
    for family in ['weighted_bce','focal']:
        names=[name for name,spec in CANDIDATES.items() if ('alpha' in spec)==(family=='focal')]
        ranked=totals[totals.loss.isin(names)].sort_values(['hits100','hits1000','loss'],ascending=[False,False,True])
        if ranked.empty:raise ValueError('Missing validation results for a loss family')
        chosen[family]=str(ranked.iloc[0].loss)
    return chosen


def tuning_job(last_year,window,policy,name,destination):
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        helpers=sweep.base.load_simple_helpers()
        cases=pd.read_parquet(ROOT/'data/processed/cases_clean.parquet').query('year<=2025')
        examples=[]
        counts=[]
        for year in range(1991,last_year+1):
            e=sweep.base.prepare_example(cases,year,window,helpers)
            keys,y=sweep.sample_policy(e,policy,seed=sweep.SEED+year)
            examples.append((e,keys,y))
            counts.append(dict(year=year,positives=int(y.sum()),negatives=int((y==0).sum()),
                               sha256=hashlib.sha256(keys.tobytes()+y.tobytes()).hexdigest()))
        jobdir=Path(destination)/'jobs'/f'through{last_year}_{name}'
        jobdir.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(counts).to_csv(jobdir/'training_samples.csv',index=False)
        expected_samples=sweep.sample_digest(examples)
        torch.manual_seed(sweep.SEED)
        expected_initial=sweep.tensor_hash(helpers['TemporalGraphModel'](hidden=16).state_dict())
        started=time.time()
        reused=name in sweep.LOSSES
        if reused:
            learning=pd.read_csv(REFERENCE/'learning_checks.csv')
            old=learning[(learning.last_year==last_year)&(learning.window==window)&
                         (learning.policy==policy)&(learning.loss==name)].iloc[0]
            checkpoint=ROOT/old.checkpoint
            # The reference sidecar includes both fresh and reused checkpoints.
            hashes=json.loads((REFERENCE/'artifact_sha256.json').read_text())
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=hashes[str(checkpoint.relative_to(ROOT))]:
                raise ValueError('Reference checkpoint hash changed')
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
            load_candidate(checkpoint,helpers,policy,window,last_year,name)
            if saved['epochs']!=sweep.EPOCHS:raise ValueError('Reference epochs differ')
            entry={key:float(old[key]) for key in ['graph_gradient_l1','parameter_change_l1','initial_loss','final_loss']}
            entry.update(initial_sha256=saved['initial_sha256'],samples_sha256=saved['samples_sha256'])
        else:
            result=fit_candidate(examples,helpers,last_year,window,policy,name,jobdir)
            checkpoint=result['checkpoint']
            entry={key:value for key,value in result.items() if key not in ['model','checkpoint']}
            del result
        if entry['initial_sha256']!=expected_initial or entry['samples_sha256']!=expected_samples:
            raise RuntimeError('Tuning sample/init mismatch')
        entry.update(last_year=last_year,window=window,policy=policy,loss=name,loss_spec=CANDIDATES[name],
                     reused=reused,checkpoint=str(checkpoint.relative_to(ROOT)),seconds=time.time()-started)
        (jobdir/'learning.json').write_text(json.dumps(entry,indent=2)+'\n')
        print(json.dumps(dict(stage='tuning_fit_complete',name=name,last_year=last_year,reused=reused)),flush=True)
        del examples
        gc.collect()
        return entry


def run_tuning(destination=OUT,workers=3):
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'manifest.json').exists():raise FileExistsError('Completed tuning exists')
    reference=json.loads((REFERENCE/'manifest.json').read_text())
    for name,digest in reference['sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Reference source/data changed')
    policy=reference['selection']['policy'];window=reference['selection']['window']
    inputs=[Path(__file__),Path(sweep.__file__),Path(sweep.base.__file__),sweep.base.SOURCE_NOTEBOOK,
            ROOT/'src/sector_pruning.py',ROOT/'src/build_sector_graph.py',ROOT/'data/processed/cases_clean.parquet',
            REFERENCE/'selection_before_test.json',REFERENCE/'manifest.json']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    started=time.time();learning=[];metrics=[];predictions=[]
    helpers=sweep.base.load_simple_helpers()
    cases=pd.read_parquet(ROOT/'data/processed/cases_clean.parquet').query('year<=2025')
    def progress(stage,**details):
        record=dict(stage=stage,seconds=round(time.time()-started,1),**details)
        (destination/'progress.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True)
    names=list(CANDIDATES)
    for phase,cutoff,years in [('validation',2019,[2020,2021,2022]),('test',2022,[2023,2024,2025])]:
        if phase=='test':
            chosen=choose_losses(pd.DataFrame(metrics))
            frozen=dict(policy=policy,window=window,losses=chosen,
                        validation_sha256=hashlib.sha256((destination/'metrics_by_year.csv').read_bytes()).hexdigest(),
                        frozen_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),test_scoring_started=False,
                        rule='within each family: validation hits100,hits1000,loss name')
            (destination/'selection_before_test.json').write_text(json.dumps(frozen,indent=2)+'\n')
            names=list(dict.fromkeys(['bce',*chosen.values()]))
            progress('tuned_choices_frozen',choices=chosen)
        progress('tuning_training',phase=phase,policy=policy,window=window,settings=len(names))
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
            records=list(pool.map(tuning_job,[cutoff]*len(names),[window]*len(names),[policy]*len(names),names,[str(destination)]*len(names)))
        learning.extend(records)
        pd.DataFrame([{k:v for k,v in r.items() if k!='loss_spec'} for r in learning]).to_csv(destination/'learning_checks.csv',index=False)
        models={(policy,r['loss']):load_candidate(ROOT/r['checkpoint'],helpers,policy,window,cutoff,r['loss']) for r in records}
        for year in years:
            progress('tuning_scoring',phase=phase,year=year,settings=len(models))
            e=sweep.base.prepare_example(cases,year,window,helpers)
            rr,pp=sweep.evaluate_all(e,models,phase)
            metrics.extend(rr);predictions.extend(pp)
            pd.DataFrame(rr).to_csv(destination/f'metrics_{phase}_{year}.csv',index=False)
            pd.DataFrame(pp).to_csv(destination/f'predictions_{phase}_{year}.csv',index=False)
            pd.DataFrame(metrics).to_csv(destination/'metrics_by_year.csv',index=False)
            progress('tuning_scoring_complete',phase=phase,year=year)
        del models
        gc.collect()
    table=pd.DataFrame(metrics)
    sweep.aggregate_metrics(table).to_csv(destination/'aggregate_metrics.csv',index=False)
    pd.DataFrame(predictions).to_csv(destination/'top1000_predictions.csv',index=False)
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p.relative_to(ROOT))] for p in inputs):
        raise RuntimeError('Tuning source/reference/data changed')
    manifest=dict(policy=policy,window=window,candidates=CANDIDATES,selection=chosen,
                  pruning_history_selection='fixed from full84 validation selection; not retuned',
                  architecture=sweep.ARCHITECTURE,hidden=16,pair_features=0,seed=sweep.SEED,epochs=sweep.EPOCHS,
                  learning_rate=.01,weight_decay=.0001,threads_per_fit=2,workers=workers,
                  development_targets=[1991,2019],validation_years=[2020,2021,2022],
                  final_targets=[1991,2022],test_years=[2023,2024,2025],final_refit='fixed through2022',
                  new_fits=sum(not r['reused'] for r in learning),reused_fits=sum(r['reused'] for r in learning),
                  sha256=hashes,seconds=time.time()-started,
                  limitations=['Tuning conditional on one validation-selected pruning/history',
                               'Single seed; reused evaluation years: exploratory','No test-based parameter selection'])
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    progress('complete',selection=chosen)
    return table,pd.DataFrame(predictions),manifest


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):run_tuning()
