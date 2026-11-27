"""Retrain the sector-enriched GCN–GRU with historical candidate filtering.

Run from SNAM: .venv/bin/python -u -m src.sector_temporal_pruning
Only temporal graph neural networks are fitted by this experiment.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
import gc
import hashlib
import json
import re
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.sparse import csr_matrix, diags, triu
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src.build_sector_graph import sector_tables, company_sector_profiles, sector_level
from src.sector_pruning import (ROOT, WINDOWS, POLICIES, SEED, sector_snapshot,
    sector_features, filter_masks, sample_training, keep_top, ranking_metrics,
    aggregate, load_graph_helpers)

OUT=ROOT/'results/analysis/sector_temporal_pruning'
EPOCHS=25
HIDDEN=16


def load_neural_helpers():
    """Load graph definitions only; never run earlier training/control cells."""
    ns=load_graph_helpers()
    ns.update(torch=torch,nn=nn,F=F,re=re,diags=diags,
              sector_tables=sector_tables,company_sector_profiles=company_sector_profiles,
              sector_level=sector_level)
    notebook=json.loads((ROOT/'notebooks/improved_temporal_graph.ipynb').read_text())
    for index in [6,8]:
        exec(''.join(notebook['cells'][index]['source']),ns)
    ns['BaseGraphPairModel']=ns['GraphPairModel']
    ns['base_annual_graph']=ns['annual_graph']
    enriched=json.loads((ROOT/'notebooks/sector_temporal_retraining.ipynb').read_text())
    exec(''.join(enriched['cells'][3]['source']),ns)
    return ns


def prepare_example(cases,edges,year,window,helpers,base=None):
    """All graph-derived information is confined to the requested lookback."""
    base=helpers['snapshot'](edges,year) if base is None else base
    first=max(int(cases.year.min()),year-window)
    historical_cases=cases[(cases.year>=first)&(cases.year<year)]
    historical_edges=edges[(edges.year>=first)&(edges.year<year)]
    # The original graph builder's snapshot cache is keyed by year, so it must
    # be local to this exact target/lookback and never shared across targets.
    cache={}
    years=list(range(first,year))
    graphs=[helpers['annual_graph'](historical_cases,historical_edges,y,base['names'],cache) for y in years]
    snapshot=helpers['window_snapshot'](edges,year,window,base)
    return dict(year=year,window=window,snapshot=base,window_snapshot=snapshot,
                graphs=graphs,graph_years=years,
                profile=sector_snapshot(cases,base['names'],year,window))


def fit_policy(examples,helpers,last_year,window,policy,destination,epochs=EPOCHS):
    """Optimize a separate real graph encoder, GRU and neural decoder."""
    if any(e['year']>last_year for e,keys,y in examples):
        raise ValueError('Training targets exceed requested fitting cutoff')
    examples=[(e,keys,y) for e,keys,y in examples if len(y) and y.sum()]
    features=helpers['features']
    all_x=np.vstack([features(e['window_snapshot'],keys)[0] for e,keys,y in examples])
    scaler=StandardScaler().fit(all_x)
    batches=[]
    for e,keys,y in examples:
        n=e['snapshot']['n']
        pairs=torch.from_numpy(np.column_stack([keys//n,keys%n]))
        x=torch.tensor(scaler.transform(features(e['window_snapshot'],keys)[0]),dtype=torch.float32)
        batches.append((e,pairs,x,torch.tensor(y,dtype=torch.float32)))
    torch.manual_seed(SEED)
    model=helpers['GraphPairModel']('enriched',True,HIDDEN)
    initial={name:p.detach().clone() for name,p in model.named_parameters()}
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.001)
    losses=[];graph_gradient=0.
    for epoch in range(epochs):
        model.train();total=0.
        for e,pairs,x,y in batches:
            optimizer.zero_grad()
            h=model.encode(e['graphs'])
            loss=F.binary_cross_entropy_with_logits(model.score(h,pairs,x),y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite GNN loss')
            loss.backward()
            if epoch==0:
                graph_gradient+=sum(p.grad.abs().sum().item() for name,p in model.named_parameters()
                                    if not name.startswith('decoder.') and p.grad is not None)
            optimizer.step();total+=loss.item()
        losses.append(total/len(batches))
    change=sum((p.detach()-initial[name]).abs().sum().item() for name,p in model.named_parameters())
    if graph_gradient<=0 or change<=0:raise RuntimeError('Graph model did not learn through graph layers')
    model.eval()
    destination.mkdir(parents=True,exist_ok=True)
    stem=f'through{last_year}_{window}yr_{policy}'
    torch.save(dict(state_dict=model.state_dict(),window=window,policy=policy,last_year=last_year,
                    hidden=HIDDEN,epochs=epochs,architecture='sector_enriched_GCN_GRU',pair_features=11),
               destination/f'model_{stem}.pt')
    np.savez(destination/f'scaler_{stem}.npz',mean=scaler.mean_,scale=scaler.scale_)
    pd.DataFrame(dict(epoch=range(1,epochs+1),loss=losses)).to_csv(destination/f'loss_{stem}.csv',index=False)
    return dict(model=model,mean=scaler.mean_,scale=scaler.scale_,losses=losses,
                graph_gradient_l1=graph_gradient,parameter_change_l1=change)


def load_policy(helpers,last_year,window,policy,destination=OUT):
    stem=f'through{last_year}_{window}yr_{policy}'
    checkpoint=torch.load(destination/f'model_{stem}.pt',map_location='cpu',weights_only=True)
    if checkpoint['architecture']!='sector_enriched_GCN_GRU':raise ValueError('Not a temporal graph checkpoint')
    model=helpers['GraphPairModel']('enriched',True,checkpoint['hidden']).eval()
    model.load_state_dict(checkpoint['state_dict'])
    scaler=np.load(destination/f'scaler_{stem}.npz')
    return dict(model=model,mean=scaler['mean'],scale=scaler['scale'])


@torch.no_grad()
def evaluate_example(example,models,helpers,phase,destination=OUT):
    start=time.time();base=example['snapshot'];n=base['n']
    positive=np.array(sorted(base['positive_all']),dtype=np.int64)
    profile=example['profile'];historical_keys=base['keys']
    masks_positive=filter_masks(profile,positive,historical_keys)
    states={p:entry['model'].encode(example['graphs']) for p,entry in models.items()}
    tops={p:(np.array([],dtype=np.int64),np.array([],dtype=float)) for p in models}
    counts={p:0 for p in models}
    for first in range(0,n-1,16):
        keys=np.concatenate([a*n+np.arange(a+1,n,dtype=np.int64) for a in range(first,min(first+16,n-1))])
        sf=sector_features(profile,keys)
        masks=filter_masks(profile,keys,historical_keys,sf)
        X=helpers['features'](example['window_snapshot'],keys)[0]
        for policy,entry in models.items():
            mask=masks[policy];counts[policy]+=int(mask.sum())
            kept=keys[mask]
            if not len(kept):continue
            pairs=torch.from_numpy(np.column_stack([kept//n,kept%n]))
            x=torch.tensor((X[mask]-entry['mean'])/entry['scale'],dtype=torch.float32)
            scores=entry['model'].score(states[policy],pairs,x).numpy().astype(float)
            if not np.isfinite(scores).all():raise RuntimeError('Nonfinite GNN evaluation score')
            kk,ss=keep_top(kept,scores)
            tops[policy]=keep_top(np.r_[tops[policy][0],kk],np.r_[tops[policy][1],ss])
    metrics=[];predictions=[];full=n*(n-1)//2
    for policy,(keys,scores) in tops.items():
        retained=positive[masks_positive[policy]]
        novel=sum(int(k) in base['positive_first'] for k in retained)
        row=ranking_metrics(keys,scores,base['positive_all'],historical_keys,full)
        row.update(phase=phase,year=example['year'],window=example['window'],policy=policy,
            candidates=counts[policy],candidate_reduction=1-counts[policy]/full,
            retained_positives=len(retained),filter_recall=len(retained)/len(positive) if len(positive) else 0.,
            first_positives=len(base['positive_first']),first_retained=novel,
            first_filter_recall=novel/len(base['positive_first']) if base['positive_first'] else 0.,
            all_observed_pairs=base['all_target_count'],
            known_endpoint_coverage=len(positive)/base['all_target_count'] if base['all_target_count'] else 0.)
        metrics.append(row)
        for rank,(key,score) in enumerate(zip(keys,scores),1):
            a,b=divmod(int(key),n)
            predictions.append(dict(phase=phase,year=example['year'],window=example['window'],policy=policy,
                rank=rank,company_a=base['names'][a],company_b=base['names'][b],score=float(score),
                observed=int(key) in base['positive_all'],repeated=int(key) in base['linked']))
    destination.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(metrics).to_csv(destination/f'progress_{phase}_{example["year"]}_{example["window"]}yr.csv',index=False)
    # Save each window/year independently, so completed scoring survives interruption.
    pd.DataFrame(predictions).to_csv(destination/f'predictions_{phase}_{example["year"]}_{example["window"]}yr.csv',index=False)
    print(f'Evaluated {phase} {example["year"]}/{example["window"]}yr in {time.time()-start:.1f}s',flush=True)
    return metrics,predictions


def run_experiment():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[ROOT/p for p in ['data/processed/cases_clean.parquet','data/processed/case_company_edges_clean.parquet',
        'src/sector_temporal_pruning.py','src/sector_pruning.py','src/build_sector_graph.py',
        'notebooks/improved_temporal_graph.ipynb','notebooks/history_window_comparison.ipynb',
        'notebooks/sector_temporal_retraining.ipynb']]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    cases=pd.read_parquet(files[0]).query('year<=2025').copy()
    edges=pd.read_parquet(files[1]).query('year<=2025').copy()
    assert cases.case_id.is_unique and not edges.duplicated(['case_id','company']).any()
    assert (cases.date.dt.year==cases.year).all()
    helpers=load_neural_helpers()
    started=time.time();rows=[];predictions=[];training=[];graphs=[];learning=[]
    bases={year:helpers['snapshot'](edges,year) for year in range(1991,2026)}
    for window in WINDOWS:
        examples={};draws={}
        for year in range(1991,2023):
            e=prepare_example(cases,edges,year,window,helpers,bases[year])
            examples[year]=e
            draws[year]=sample_training(e['snapshot'],e['profile'],seed=SEED+year)
            graphs.append(dict(target_year=year,window=window,annual_graphs=len(e['graphs']),
                graph_years='|'.join(map(str,e['graph_years'])),known_companies=e['snapshot']['n'],
                company_sector_edges=sum(g['sector_to_company']._nnz() for g in e['graphs']),
                hierarchy_edges=sum(g['sector_hierarchy']._nnz() for g in e['graphs'])))
        print(f'Prepared {window}yr training graph sequences',flush=True)
        development={}
        for policy in POLICIES:
            for year in examples:
                keys,y=draws[year][policy]
                training.append(dict(year=year,window=window,policy=policy,positives=int(y.sum()),negatives=int((y==0).sum())))
            for last_year in [2019,2022]:
                batches=[(e,*draws[y][policy]) for y,e in examples.items() if y<=last_year]
                start=time.time()
                fitted=fit_policy(batches,helpers,last_year,window,policy,OUT)
                learning.append(dict(last_year=last_year,window=window,policy=policy,
                    graph_gradient_l1=fitted['graph_gradient_l1'],parameter_change_l1=fitted['parameter_change_l1'],
                    initial_loss=fitted['losses'][0],final_loss=fitted['losses'][-1],seconds=time.time()-start))
                if last_year==2019:development[policy]=fitted
                else:del fitted
                pd.DataFrame(learning).to_csv(OUT/'learning_checks.csv',index=False)
                print(f'Fitted GCN-GRU {window}yr/{policy} through{last_year}: {time.time()-start:.1f}s',flush=True)
        for year in [2020,2021,2022]:
            rr,pp=evaluate_example(examples[year],development,helpers,'validation');rows+=rr;predictions+=pp
        pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False)
        pd.DataFrame(training).to_csv(OUT/'training_samples.csv',index=False)
        pd.DataFrame(graphs).to_csv(OUT/'graph_counts.csv',index=False)
        del examples,draws,development
        gc.collect()
    validation=aggregate(pd.DataFrame(rows))
    ranked=validation.sort_values(['hits100','hits1000','retained_positives','candidates','window','policy'],
                                  ascending=[False,False,False,True,True,True])
    selected={label:dict(window=int(g.iloc[0].window),policy=g.iloc[0].policy)
        for label,g in [('filtered',ranked[ranked.policy!='none']),('unfiltered',ranked[ranked.policy=='none'])]}
    (OUT/'selection_before_test.json').write_text(json.dumps(selected,indent=2)+'\n')
    print('Frozen graph-only validation selection:',selected,flush=True)
    for window in WINDOWS:
        final={p:load_policy(helpers,2022,window,p) for p in POLICIES}
        for year in [2023,2024,2025]:
            e=prepare_example(cases,edges,year,window,helpers,bases[year])
            rr,pp=evaluate_example(e,final,helpers,'test');rows+=rr;predictions+=pp
        del final,e
        gc.collect()
    metrics=pd.DataFrame(rows);pred=pd.DataFrame(predictions)
    metrics.to_csv(OUT/'metrics_by_year.csv',index=False)
    pred.to_csv(OUT/'top1000_predictions.csv',index=False)
    aggregate(metrics).to_csv(OUT/'aggregate_metrics.csv',index=False)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p.relative_to(ROOT))] for p in files)
    manifest=dict(architecture='sector_enriched_GCN_GRU',hidden=HIDDEN,epochs=EPOCHS,seed=SEED,
        optimizer='Adam',learning_rate=.001,weight_decay=.001,dropout=.1,negatives_per_retained_positive=20,
        windows=WINDOWS,policies=POLICIES,selection=selected,pair_features=11,
        development_targets=[1991,2019],validation_years=[2020,2021,2022],final_targets=[1991,2022],
        test_years=[2023,2024,2025],sha256=hashes,seconds=time.time()-started,
        graph_history='Annual graphs and all derived graph inputs restricted to [Y-W,Y); all-history known endpoints/repeats',
        limitations=['One seed, fixed hyperparameters','Reused evaluation years: exploratory',
        'Case sectors are not verified company industries','Mixed NACE revisions not harmonized',
        'Retrospective metadata and identity normalization','Unknown future endpoints excluded',
        'Uncalibrated sampled-training scores'])
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Finished graph-only experiment in',round(time.time()-started,1),'seconds',flush=True)
    return metrics,pred,manifest


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):run_experiment()
