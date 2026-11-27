"""Full seven-policy × three-loss × four-history minimal GCN–GRU experiment.

The older12-setting module and artifacts remain immutable. Sampling/optimization
below preserve its exact algorithm, generalized only by explicit policy arguments.
Run: .venv/bin/python -u -m src.simple_gnn_all_pruning_losses
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import gc
import hashlib
import json
import os
import time
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from src import simple_gnn_pruning_losses as base
from src.sector_pruning import POLICIES, filter_masks, candidate_pool, keep_top, ranking_metrics

ROOT=base.ROOT
OUT=ROOT/'results/analysis/simple_gnn_all_pruning_losses'
OLD=base.OUT
WINDOWS=base.WINDOWS
LOSSES=base.LOSSES
SEED=base.SEED
EPOCHS=base.EPOCHS
ARCHITECTURE=base.ARCHITECTURE
binary_loss=base.binary_loss
tensor_hash=base.tensor_hash
_WORKER_CASES=None

def sample_policy(example, policy, ratio=20, seed=SEED):
    """Uniform unique negatives conditional on the fixed logical filter."""
    if policy not in POLICIES:
        raise ValueError(f'Unknown pruning policy: {policy}')
    n = len(example['names'])
    positives = np.array(sorted(example['positives']), dtype=np.int64)
    historical = np.array(sorted(example['previous']), dtype=np.int64)
    profile = example['profile']
    retained = positives[filter_masks(profile, positives, historical)[policy]]
    if not len(retained):
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    rng = np.random.default_rng(seed)
    wanted = ratio * len(retained)
    if n*(n-1)//2 <= 100_000:
        pool = candidate_pool(profile, policy, historical)
        pool = pool[~np.isin(pool, positives)]
        negative = rng.choice(pool, size=min(wanted, len(pool)), replace=False)
    else:
        negative = set()
        for _ in range(20):
            if len(negative) >= wanted:
                break
            ab = rng.integers(n, size=(max(10000, min(200000, (wanted-len(negative))*20)), 2))
            ab.sort(axis=1)
            ab = ab[ab[:, 0] != ab[:, 1]]
            pool = ab[:, 0]*n + ab[:, 1]
            pool = pool[~np.isin(pool, positives)]
            accepted = filter_masks(profile, pool, historical)[policy]
            for key in pool[accepted]:
                negative.add(int(key))
                if len(negative) == wanted:
                    break
        if len(negative) < wanted:
            pool = candidate_pool(profile, policy, historical)
            pool = pool[~np.isin(pool, np.r_[positives, np.array(sorted(negative), dtype=np.int64)])]
            negative.update(rng.choice(pool, size=min(wanted-len(negative), len(pool)), replace=False).tolist())
        negative = np.array(sorted(negative), dtype=np.int64)
    negative = np.sort(negative)
    return (np.r_[retained, negative],
            np.r_[np.ones(len(retained), dtype=np.float32), np.zeros(len(negative), dtype=np.float32)])


def fit_setting(examples, helpers, last_year, window, policy, loss_name, destination, epochs=EPOCHS):
    if any(e['year'] > last_year or e['window'] != window for e, _, _ in examples):
        raise ValueError('Training targets/window exceed the requested fitting scope')
    if policy not in POLICIES:
        raise ValueError('Unknown pruning policy')
    if loss_name not in LOSSES:
        raise ValueError('Unknown loss')
    batches = []
    samples = hashlib.sha256()
    for e, keys, labels in examples:
        if not len(labels) or not labels.sum():
            continue
        samples.update(np.array([e['year'], window], dtype=np.int64).tobytes())
        samples.update(keys.astype(np.int64).tobytes())
        samples.update(labels.astype(np.float32).tobytes())
        n = len(e['names'])
        pairs = torch.from_numpy(np.column_stack([keys//n, keys % n]))
        batches.append((e, pairs, torch.as_tensor(labels, dtype=torch.float32)))
    if not batches:
        raise ValueError('No retained positive training examples')
    torch.manual_seed(SEED)
    model = helpers['TemporalGraphModel'](hidden=16)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    initial_sha256 = tensor_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=1e-4)
    losses = []
    graph_gradient = 0.
    for epoch in range(epochs):
        total = 0.
        model.train()
        for e, pairs, labels in batches:
            optimizer.zero_grad()
            h = model.encode(e['graphs'], len(e['names']))
            loss = binary_loss(model.score(h, pairs), labels, loss_name)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            if epoch == 0:
                graph_gradient += sum(p.grad.abs().sum().item() for name, p in model.named_parameters()
                                      if not name.startswith('decoder.') and p.grad is not None)
            optimizer.step()
            total += loss.item()
        losses.append(total/len(batches))
    parameter_change = sum((p.detach()-initial[name]).abs().sum().item()
                           for name, p in model.named_parameters())
    if graph_gradient <= 0 or parameter_change <= 0:
        raise RuntimeError('No learning through graph/GRU parameters')
    model.eval()
    destination.mkdir(parents=True, exist_ok=True)
    stem = f'through{last_year}_{window}yr_{policy}_{loss_name}'
    checkpoint = destination / f'model_{stem}.pt'
    torch.save(dict(state_dict=model.state_dict(), architecture=ARCHITECTURE, hidden=16,
                    pair_features=0, policy=policy, window=window, last_year=last_year,
                    loss_name=loss_name, loss_spec=LOSSES[loss_name], epochs=epochs, seed=SEED,
                    initial_sha256=initial_sha256, samples_sha256=samples.hexdigest()), checkpoint)
    pd.DataFrame(dict(epoch=range(1, epochs+1), loss=losses)).to_csv(destination/f'loss_{stem}.csv', index=False)
    return dict(model=model, checkpoint=checkpoint, initial_sha256=initial_sha256,
                samples_sha256=samples.hexdigest(), graph_gradient_l1=graph_gradient,
                parameter_change_l1=parameter_change, initial_loss=losses[0], final_loss=losses[-1])


def load_setting(checkpoint, helpers, policy, loss, window, last_year):
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    expected=dict(architecture=ARCHITECTURE,policy=policy,loss_name=loss,
                  loss_spec=LOSSES[loss],window=window,last_year=last_year,
                  hidden=16,pair_features=0,seed=SEED)
    if any(saved.get(k)!=v for k,v in expected.items()):
        raise ValueError('Checkpoint setting metadata mismatch')
    model=helpers['TemporalGraphModel'](hidden=16)
    model.load_state_dict(saved['state_dict'])
    return model.eval()


@torch.no_grad()
def evaluate_all(example, models, phase):
    """Score every retained pair for all settings, sharing mask construction."""
    n=len(example['names'])
    positive=np.array(sorted(example['positives']),dtype=np.int64)
    historical=np.array(sorted(example['previous']),dtype=np.int64)
    positive_masks=filter_masks(example['profile'],positive,historical)
    states={key:model.encode(example['graphs'],n) for key,model in models.items()}
    tops={key:(np.array([],dtype=np.int64),np.array([],dtype=float)) for key in models}
    counts={p:0 for p in {key[0] for key in models}}
    for start in range(0,n-1,32):
        keys=np.concatenate([a*n+np.arange(a+1,n,dtype=np.int64)
                             for a in range(start,min(start+32,n-1))])
        masks=filter_masks(example['profile'],keys,historical)
        for policy in counts:
            kept=keys[masks[policy]]
            counts[policy]+=len(kept)
            if not len(kept):continue
            pairs=torch.from_numpy(np.column_stack([kept//n,kept%n]))
            for key,model in models.items():
                if key[0]!=policy:continue
                scores=model.score(states[key],pairs).numpy().astype(float)
                if not np.isfinite(scores).all():raise RuntimeError('Nonfinite prediction')
                kk,ss=keep_top(kept,scores)
                tops[key]=keep_top(np.r_[tops[key][0],kk],np.r_[tops[key][1],ss])
    rows,predictions=[],[]
    full=n*(n-1)//2
    for (policy,loss),(keys,scores) in tops.items():
        retained=positive[positive_masks[policy]]
        row=ranking_metrics(keys,scores,example['positives'],historical,full)
        row.update(phase=phase,year=example['year'],window=example['window'],policy=policy,loss=loss,
                   candidates=counts[policy],candidate_reduction=1-counts[policy]/full if full else 0.,
                   retained_positives=len(retained),filter_recall=len(retained)/len(positive) if len(positive) else 0.,
                   first_positives=len(example['positives']-example['previous']),
                   first_retained=len(set(map(int,retained))-example['previous']))
        rows.append(row)
        for rank,(key,score) in enumerate(zip(keys,scores),1):
            a,b=divmod(int(key),n)
            predictions.append(dict(phase=phase,year=example['year'],window=example['window'],policy=policy,
                                    loss=loss,rank=rank,company_a=example['names'][a],company_b=example['names'][b],
                                    score=float(score),observed=int(key) in example['positives'],
                                    repeated=int(key) in example['previous']))
    return rows,predictions


def aggregate_metrics(metrics):
    columns=['candidates','full_candidates','positives','retained_positives','first_positives','first_retained']
    columns += [f'{prefix}{k}' for k in [100,500,1000]
                for prefix in ['hits','predictions','first_hits','repeat_hits']]
    result=metrics.groupby(['phase','window','policy','loss'],as_index=False)[columns].sum()
    for k in [100,500,1000]:
        result[f'precision{k}']=result[f'hits{k}']/result[f'predictions{k}'].replace(0,np.nan)
        result[f'recall{k}']=result[f'hits{k}']/result.positives.replace(0,np.nan)
    result['filter_recall']=result.retained_positives/result.positives.replace(0,np.nan)
    result['candidate_reduction']=1-result.candidates/result.full_candidates.replace(0,np.nan)
    return result


def select_validation(metrics):
    val=metrics[metrics.phase=='validation'].groupby(['window','policy','loss'],as_index=False)[['hits100','hits1000']].sum()
    if val.empty:raise ValueError('Validation results required')
    row=val.sort_values(['hits100','hits1000','window','policy','loss'],ascending=[False,False,True,True,True]).iloc[0]
    return dict(window=int(row.window),policy=row.policy,loss=row.loss,hits100=int(row.hits100),
                hits1000=int(row.hits1000),rule='validation hits100,hits1000,smaller window,policy name,loss name')


def sample_digest(examples):
    digest=hashlib.sha256()
    for e,keys,labels in examples:
        if not len(labels) or not labels.sum():continue
        digest.update(np.array([e['year'],e['window']],dtype=np.int64).tobytes())
        digest.update(keys.astype(np.int64).tobytes())
        digest.update(labels.astype(np.float32).tobytes())
    return digest.hexdigest()


def fit_job(last_year,window,policy,destination):
    """Isolated worker owns its RNG, graph tensors and setting-specific files."""
    global _WORKER_CASES
    torch.set_num_threads(2)
    destination=Path(destination)
    with threadpool_limits(limits=2):
        if _WORKER_CASES is None:
            _WORKER_CASES=pd.read_parquet(ROOT/'data/processed/cases_clean.parquet').query('year<=2025')
        helpers=base.load_simple_helpers()
        examples=[]
        counts=[]
        for year in range(1991,last_year+1):
            e=base.prepare_example(_WORKER_CASES,year,window,helpers)
            keys,labels=sample_policy(e,policy,seed=SEED+year)
            examples.append((e,keys,labels))
            counts.append(dict(year=year,window=window,policy=policy,positives=int(labels.sum()),
                               negatives=int((labels==0).sum()),
                               sha256=hashlib.sha256(keys.tobytes()+labels.tobytes()).hexdigest()))
        expected_samples=sample_digest(examples)
        torch.manual_seed(SEED)
        expected_initial=tensor_hash(helpers['TemporalGraphModel'](hidden=16).state_dict())
        jobdir=destination/'jobs'/f'through{last_year}_{window}yr_{policy}'
        jobdir.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(counts).to_csv(jobdir/'training_samples.csv',index=False)
        rows=[]
        for loss in LOSSES:
            started=time.time()
            reused=policy==base.POLICY
            if reused:
                checkpoint=OLD/f'model_through{last_year}_{window}yr_{loss}.pt'
                saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
                if saved['samples_sha256']!=expected_samples or saved['initial_sha256']!=expected_initial or saved['epochs']!=EPOCHS:
                    raise ValueError('Prior checkpoint is not an exact matched control')
                load_setting(checkpoint,helpers,policy,loss,window,last_year)
                oldrows=pd.read_csv(OLD/'learning_checks.csv')
                old=oldrows[(oldrows.last_year==last_year)&(oldrows.window==window)&(oldrows.loss==loss)].iloc[0]
                entry={key:float(old[key]) for key in ['graph_gradient_l1','parameter_change_l1','initial_loss','final_loss']}
                entry.update(initial_sha256=saved['initial_sha256'],samples_sha256=saved['samples_sha256'])
            else:
                fitted=fit_setting(examples,helpers,last_year,window,policy,loss,jobdir)
                checkpoint=fitted['checkpoint']
                entry={key:value for key,value in fitted.items() if key not in ['model','checkpoint']}
                del fitted
            if entry['initial_sha256']!=expected_initial or entry['samples_sha256']!=expected_samples:
                raise RuntimeError('Initialization or samples differ across losses')
            entry.update(window=window,policy=policy,loss=loss,last_year=last_year,reused=reused,
                         checkpoint=str(checkpoint.relative_to(ROOT)),seconds=time.time()-started)
            rows.append(entry)
            (jobdir/'learning.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(json.dumps(dict(stage='fit_complete',last_year=last_year,window=window,policy=policy,
                                  loss=loss,reused=reused,seconds=round(time.time()-started,1))),flush=True)
        del examples
        gc.collect()
        return rows


def run_experiment(destination=OUT,workers=3):
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'manifest.json').exists():raise FileExistsError('Completed output exists; choose a new directory')
    inputs=[ROOT/'data/processed/cases_clean.parquet',base.SOURCE_NOTEBOOK,Path(base.__file__),
            Path(__file__),ROOT/'src/sector_pruning.py',ROOT/'src/build_sector_graph.py']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    prior=json.loads((OLD/'manifest.json').read_text())
    for name,digest in prior['sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Previous experiment provenance mismatch: {name}')
    old_artifacts=json.loads((OLD/'artifact_sha256.json').read_text())
    reuse_files=[OLD/'learning_checks.csv']+[OLD/f'model_through{cutoff}_{w}yr_{loss}.pt'
                  for cutoff in [2019,2022] for w in WINDOWS for loss in LOSSES]
    for path in reuse_files:
        expected=old_artifacts[str(path.relative_to(ROOT))]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Prior checkpoint/learning artifact changed: {path.name}')
    cases=pd.read_parquet(inputs[0]).query('year<=2025')
    if not cases.case_id.is_unique or not (cases.date.dt.year==cases.year).all():
        raise ValueError('Invalid cleaned case dates/identities')
    helpers=base.load_simple_helpers()
    started=time.time()
    metrics,predictions,learning=[],[],[]
    def progress(stage,**detail):
        record=dict(stage=stage,seconds=round(time.time()-started,1),**detail)
        (destination/'progress.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True)
    for phase,last_year,years in [('validation',2019,[2020,2021,2022]),('test',2022,[2023,2024,2025])]:
        if phase=='test':
            selected=select_validation(pd.DataFrame(metrics))
            frozen=dict(selection=selected,frozen_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),
                        test_scoring_started=False,validation_sha256=hashlib.sha256(
                            (destination/'metrics_by_year.csv').read_bytes()).hexdigest())
            (destination/'selection_before_test.json').write_text(json.dumps(frozen,indent=2)+'\n')
            progress('validation_selection_frozen',selection=selected)
        progress('training_phase',phase=phase,workers=workers)
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
            futures={(w,p):pool.submit(fit_job,last_year,w,p,str(destination)) for w in WINDOWS for p in POLICIES}
            for window in WINDOWS:
                models={}
                for policy in POLICIES:
                    rows=futures[(window,policy)].result()
                    learning.extend(rows)
                    pd.DataFrame(learning).to_csv(destination/'learning_checks.csv',index=False)
                    for row in rows:
                        models[(policy,row['loss'])]=load_setting(ROOT/row['checkpoint'],helpers,policy,row['loss'],window,last_year)
                for year in years:
                    progress('scoring',phase=phase,window=window,year=year,settings=len(models))
                    e=base.prepare_example(cases,year,window,helpers)
                    rr,pp=evaluate_all(e,models,phase)
                    metrics.extend(rr)
                    predictions.extend(pp)
                    pd.DataFrame(rr).to_csv(destination/f'metrics_{phase}_{year}_{window}yr.csv',index=False)
                    pd.DataFrame(pp).to_csv(destination/f'predictions_{phase}_{year}_{window}yr.csv',index=False)
                    pd.DataFrame(metrics).to_csv(destination/'metrics_by_year.csv',index=False)
                    progress('scoring_complete',phase=phase,window=window,year=year)
                del models,e
                gc.collect()
    table=pd.DataFrame(metrics)
    aggregate_metrics(table).to_csv(destination/'aggregate_metrics.csv',index=False)
    pd.DataFrame(predictions).to_csv(destination/'top1000_predictions.csv',index=False)
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p.relative_to(ROOT))] for p in inputs):
        raise RuntimeError('Source/data changed during experiment')
    manifest=dict(architecture=ARCHITECTURE,pair_features=0,windows=WINDOWS,policies=POLICIES,losses=LOSSES,
                  seed=SEED,epochs=EPOCHS,hidden=16,optimizer='Adam',learning_rate=.01,weight_decay=.0001,
                  threads_per_fit=2,workers=workers,development_targets=[1991,2019],validation_years=[2020,2021,2022],
                  final_targets=[1991,2022],test_years=[2023,2024,2025],final_refit='fixed through2022',
                  selection=selected,sha256=hashes,prior_manifest_sha256=hashlib.sha256((OLD/'manifest.json').read_bytes()).hexdigest(),
                  fitted_models=sum(not r['reused'] for r in learning),reused_models=sum(r['reused'] for r in learning),
                  seconds=time.time()-started,loss_tuning=False,
                  limitations=['Single seed and fixed loss settings','Reused evaluation years: exploratory',
                               'Case sectors are not verified company industries','Unknown future companies excluded',
                               'Mixed NACE revisions not harmonized','No2026 forecast'])
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    progress('complete',selection=selected)
    return table,pd.DataFrame(predictions),manifest


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):run_experiment()


