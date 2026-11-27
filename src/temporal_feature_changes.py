"""Controlled graph temporal feature reduction and annual-change experiment."""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src.build_sector_graph import sector_path,sector_level
from src.sector_temporal_pruning import load_neural_helpers,prepare_example
from src.sector_pruning import (ROOT,SEED,sample_training,filter_masks,sector_features,
                               keep_top,ranking_metrics,aggregate)

OUT=ROOT/'results/analysis/temporal_feature_changes'
WINDOW=5
POLICY='division_or_unknown'
GROUPS={'activity':[0,1,2,3],'recency':[6,7],'structure':[4,5,8],'pair_history':[9,10],
        'duplicate_activity':[2,3]}
CHANGE_NAMES=['case_count_change','new_partners','partners_not_seen','continuing_partners',
              'new_divisions','divisions_not_seen','continuing_divisions','previous_graph_available']
MAIN_NAMES=['baseline','changes','reduced','combined']


def prepare_changes(cases,edges,year,helpers,base=None):
    e=prepare_example(cases,edges,year,WINDOW,helpers,base)
    names=e['snapshot']['names'];index={c:i for i,c in enumerate(names)}
    previous=None
    for y,g in zip(e['graph_years'],e['graphs']):
        count=np.zeros(len(names));partners=[set() for _ in names];divisions=[set() for _ in names]
        for row in cases[cases.year==y].itertuples():
            companies=sorted({index[c] for c in row.companies if c in index})
            codes={p for code in row.sectors for p in sector_path(code) if sector_level(p)=='division'}
            for i in companies:
                count[i]+=1;divisions[i].update(codes)
            for a,b in combinations(companies,2):partners[a].add(b);partners[b].add(a)
        change=np.zeros((len(names),8),dtype=np.float32)
        if previous is not None:
            old_count,old_partners,old_divisions=previous
            delta=count-old_count
            change[:,0]=np.sign(delta)*np.log1p(np.abs(delta))/5
            for i in range(len(names)):
                change[i,1:7]=np.log1p([len(partners[i]-old_partners[i]),len(old_partners[i]-partners[i]),
                    len(partners[i]&old_partners[i]),len(divisions[i]-old_divisions[i]),
                    len(old_divisions[i]-divisions[i]),len(divisions[i]&old_divisions[i])])/5
            change[:,7]=1
        g['change_x']=torch.tensor(change)
        previous=count,partners,divisions
    return e


def model_class(helpers):
    Base=helpers['GraphPairModel']
    class FeatureGraphModel(Base):
        def __init__(self,changes=False,drop_group=None):
            super().__init__('enriched',True,16)
            self.use_changes=changes
            self.pair_columns=[i for i in range(11) if drop_group is None or i not in GROUPS[drop_group]]
            if len(self.pair_columns)!=11:
                self.decoder=nn.Sequential(nn.Linear(32+len(self.pair_columns),16),nn.ReLU(),nn.Dropout(.1),nn.Linear(16,1))
            if changes:self.change_input=nn.Linear(8,16,bias=False)

        def encode(self,graphs):
            if not self.use_changes:return super().encode(graphs)
            state=self.company_input.weight.new_zeros(len(graphs[0]['company_x']),16)
            message=self.messages[0]
            for graph in graphs:
                company=F.relu(self.company_input(graph['company_x'])+self.change_input(graph['change_x']))
                sector=F.relu(self.sector_input(graph['enriched_sector_x']))
                sector=F.relu(sector+self.profile_message(torch.sparse.mm(graph['company_to_sector'],company)))
                for _ in range(3):
                    sector=F.relu(sector+self.hierarchy_message(torch.sparse.mm(graph['sector_hierarchy'],sector)))
                case=self.case_input(graph['case_x'])
                regulation=F.relu(self.regulation_input(graph['regulation_x']))
                for relation,source in [('company_to_case',company),('sector_to_case',sector),('regulation_to_case',regulation)]:
                    case=case+message(torch.sparse.mm(graph[relation],source))
                annual=company+message(torch.sparse.mm(graph['case_to_company'],F.relu(case)))
                annual=F.relu(annual+self.profile_message(torch.sparse.mm(graph['sector_to_company'],sector)))
                state=self.gru(annual,state)*graph['alive'][:,None]
            return state

        def score(self,states,pairs,pair_x):
            return super().score(states,pairs,pair_x[:,self.pair_columns])
    return FeatureGraphModel


def fit(examples,helpers,last_year,config,destination=OUT,epochs=25):
    if any(e['year']>last_year for e,keys,y in examples):raise ValueError('Training cutoff exceeded')
    examples=[(e,k,y) for e,k,y in examples if len(y) and y.sum()]
    raw=[helpers['features'](e['window_snapshot'],keys)[0] for e,keys,y in examples]
    scaler=StandardScaler().fit(np.vstack(raw))
    batches=[]
    for (e,keys,y),x in zip(examples,raw):
        n=e['snapshot']['n']
        batches.append((e,torch.tensor(np.c_[keys//n,keys%n]),
                        torch.tensor(scaler.transform(x),dtype=torch.float32),torch.tensor(y,dtype=torch.float32)))
    torch.manual_seed(SEED)
    model=model_class(helpers)(config['changes'],config['drop_group'])
    initial={name:p.detach().clone() for name,p in model.named_parameters()}
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.001)
    losses=[];graph_gradient=0.;change_gradient=0.
    for epoch in range(epochs):
        model.train();total=0.
        for e,pairs,x,y in batches:
            optimizer.zero_grad()
            loss=F.binary_cross_entropy_with_logits(model.score(model.encode(e['graphs']),pairs,x),y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            loss.backward()
            if epoch==0:
                graph_gradient+=sum(p.grad.abs().sum().item() for name,p in model.named_parameters()
                    if not name.startswith('decoder.') and p.grad is not None)
                if config['changes']:change_gradient+=model.change_input.weight.grad.abs().sum().item()
            optimizer.step();total+=loss.item()
        losses.append(total/len(batches))
    parameter_change=sum((p.detach()-initial[name]).abs().sum().item() for name,p in model.named_parameters())
    if graph_gradient<=0 or (config['changes'] and change_gradient<=0):raise RuntimeError('Missing graph/change gradients')
    model.eval();destination.mkdir(parents=True,exist_ok=True)
    stem=f'{config["name"]}_through{last_year}'
    torch.save(dict(state_dict=model.state_dict(),config=config,last_year=last_year,
                    architecture='sector_enriched_GCN_GRU_feature_experiment',pair_columns=model.pair_columns),destination/f'model_{stem}.pt')
    np.savez(destination/f'scaler_{stem}.npz',mean=scaler.mean_,scale=scaler.scale_)
    pd.DataFrame(dict(epoch=range(1,epochs+1),loss=losses)).to_csv(destination/f'loss_{stem}.csv',index=False)
    return dict(model=model,mean=scaler.mean_,scale=scaler.scale_,losses=losses,
        graph_gradient_l1=graph_gradient,change_gradient_l1=change_gradient,
        parameter_change_l1=parameter_change,baseline_equal=None,training_action='new_fit',config=config)


def reuse_baseline(examples,helpers,last_year,config,destination=OUT):
    """Use the exact existing trained control, checking its data and scaling."""
    prior=ROOT/'results/analysis/sector_temporal_pruning'
    manifest=json.loads((prior/'manifest.json').read_text())
    for name,expected in manifest['sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f'Baseline input/source changed: {name}')
    if any(e['year']>last_year for e,k,y in examples):raise ValueError('Baseline cutoff exceeded')
    raw=np.vstack([helpers['features'](e['window_snapshot'],keys)[0]
                   for e,keys,y in examples if len(y) and y.sum()])
    scaler=StandardScaler().fit(raw)
    stem=f'through{last_year}_5yr_{POLICY}'
    saved=np.load(prior/f'scaler_{stem}.npz')
    np.testing.assert_array_equal(scaler.mean_,saved['mean'])
    np.testing.assert_array_equal(scaler.scale_,saved['scale'])
    state=torch.load(prior/f'model_{stem}.pt',weights_only=True,map_location='cpu')['state_dict']
    model=model_class(helpers)(False,None).eval();model.load_state_dict(state)
    destination.mkdir(parents=True,exist_ok=True)
    target=f'baseline_through{last_year}'
    torch.save(dict(state_dict=model.state_dict(),config=config,last_year=last_year,
        architecture='sector_enriched_GCN_GRU_feature_experiment',pair_columns=model.pair_columns,
        training_action='reused_baseline'),destination/f'model_{target}.pt')
    np.savez(destination/f'scaler_{target}.npz',mean=scaler.mean_,scale=scaler.scale_)
    loss=pd.read_csv(prior/f'loss_{stem}.csv');loss.to_csv(destination/f'loss_{target}.csv',index=False)
    learning=pd.read_csv(prior/'learning_checks.csv')
    row=learning[(learning.last_year==last_year)&(learning.window==5)&(learning.policy==POLICY)].iloc[0]
    return dict(model=model,mean=scaler.mean_,scale=scaler.scale_,losses=loss.loss.tolist(),
        graph_gradient_l1=float(row.graph_gradient_l1),change_gradient_l1=0.,parameter_change_l1=float(row.parameter_change_l1),
        baseline_equal=True,training_action='reused_baseline',config=config)


def load_model(helpers,last_year,config,destination=OUT):
    stem=f'{config["name"]}_through{last_year}'
    saved=torch.load(destination/f'model_{stem}.pt',weights_only=True,map_location='cpu')
    assert saved['config']==config
    model=model_class(helpers)(config['changes'],config['drop_group']).eval()
    model.load_state_dict(saved['state_dict'])
    scaler=np.load(destination/f'scaler_{stem}.npz')
    return dict(model=model,mean=scaler['mean'],scale=scaler['scale'],config=config)


@torch.no_grad()
def evaluate(e,models,helpers,phase,destination=OUT):
    start=time.time();base=e['snapshot'];n=base['n']
    positive=np.array(sorted(base['positive_all']),dtype=np.int64)
    retained_positive=positive[filter_masks(e['profile'],positive,base['keys'])[POLICY]]
    states={name:entry['model'].encode(e['graphs']) for name,entry in models.items()}
    top={name:(np.array([],dtype=np.int64),np.array([],dtype=float)) for name in models}
    candidates=0
    for first in range(0,n-1,16):
        keys=np.concatenate([a*n+np.arange(a+1,n,dtype=np.int64) for a in range(first,min(first+16,n-1))])
        masks=filter_masks(e['profile'],keys,base['keys'])
        keys=keys[masks[POLICY]];candidates+=len(keys)
        if not len(keys):continue
        raw=helpers['features'](e['window_snapshot'],keys)[0]
        pairs=torch.tensor(np.c_[keys//n,keys%n])
        # All models have identical fitting pairs and standardization statistics.
        reference=next(iter(models.values()))
        x=torch.tensor((raw-reference['mean'])/reference['scale'],dtype=torch.float32)
        for name,entry in models.items():
            scores=entry['model'].score(states[name],pairs,x).numpy().astype(float)
            if not np.isfinite(scores).all():raise RuntimeError('Nonfinite neural score')
            kk,ss=keep_top(keys,scores);top[name]=keep_top(np.r_[top[name][0],kk],np.r_[top[name][1],ss])
    rows=[];predictions=[]
    for name,(keys,scores) in top.items():
        row=ranking_metrics(keys,scores,base['positive_all'],base['keys'],n*(n-1)//2)
        row.update(phase=phase,year=e['year'],window=WINDOW,policy=name,candidate_filter=POLICY,candidates=candidates,
            candidate_reduction=1-candidates/(n*(n-1)//2),retained_positives=len(retained_positive),
            filter_recall=len(retained_positive)/len(positive) if len(positive) else 0.,
            first_positives=len(base['positive_first']),first_retained=sum(int(k) in base['positive_first'] for k in retained_positive))
        rows.append(row)
        for rank,(key,score) in enumerate(zip(keys,scores),1):
            a,b=divmod(int(key),n)
            predictions.append(dict(phase=phase,year=e['year'],config=name,rank=rank,company_a=base['names'][a],
                company_b=base['names'][b],score=float(score),observed=int(key) in base['positive_all'],repeated=int(key) in base['linked']))
    destination.mkdir(parents=True,exist_ok=True)
    label='_'.join(models)
    pd.DataFrame(rows).to_csv(destination/f'metrics_{phase}_{e["year"]}_{label}.csv',index=False)
    pd.DataFrame(predictions).to_csv(destination/f'predictions_{phase}_{e["year"]}_{label}.csv',index=False)
    print(f'Evaluated {phase} {e["year"]}: {list(models)} in {time.time()-start:.1f}s',flush=True)
    return rows,predictions


def run_experiment():
    OUT.mkdir(parents=True,exist_ok=True);started=time.time()
    files=[ROOT/p for p in ['data/processed/cases_clean.parquet','data/processed/case_company_edges_clean.parquet',
        'src/temporal_feature_changes.py','src/sector_temporal_pruning.py','src/sector_pruning.py','src/build_sector_graph.py',
        'notebooks/sector_temporal_retraining.ipynb','notebooks/improved_temporal_graph.ipynb','notebooks/history_window_comparison.ipynb']]
    files += [ROOT/f'results/analysis/sector_temporal_pruning/{kind}_through{year}_5yr_{POLICY}.{suffix}'
              for year in [2019,2022] for kind,suffix in [('model','pt'),('scaler','npz')]]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    cases=pd.read_parquet(files[0]).query('year<=2025');edges=pd.read_parquet(files[1]).query('year<=2025')
    helpers=load_neural_helpers();examples={};draws={};samples=[]
    for year in range(1991,2026):
        e=prepare_changes(cases,edges,year,helpers);examples[year]=e
        if year<=2022:
            draws[year]=sample_training(e['snapshot'],e['profile'],seed=SEED+year)[POLICY]
            keys,y=draws[year]
            samples.append(dict(year=year,positives=int(y.sum()),negatives=int((y==0).sum()),
                pair_key_sha256=hashlib.sha256(keys.tobytes()).hexdigest()))
        print('Prepared graph changes for target',year,flush=True)
    pd.DataFrame(samples).to_csv(OUT/'training_samples.csv',index=False)
    configs=[dict(name='baseline',changes=False,drop_group=None),dict(name='changes',changes=True,drop_group=None)]
    configs += [dict(name=f'without_{g}',changes=False,drop_group=g) for g in GROUPS]
    rows=[];predictions=[];learning=[]
    def train(config,last_year):
        begin=time.time()
        batches=[(examples[y],*draws[y]) for y in draws if y<=last_year]
        fitted=(reuse_baseline(batches,helpers,last_year,config) if config['name']=='baseline'
                else fit(batches,helpers,last_year,config))
        learning.append(dict(config=config['name'],last_year=last_year,graph_gradient=fitted['graph_gradient_l1'],
            change_gradient=fitted['change_gradient_l1'],parameter_change=fitted['parameter_change_l1'],
            baseline_equal=fitted['baseline_equal'],training_action=fitted['training_action'],final_loss=fitted['losses'][-1]))
        pd.DataFrame(learning).to_csv(OUT/'learning_checks.csv',index=False)
        print(f'Fitted {config["name"]} through{last_year} in {time.time()-begin:.1f}s',flush=True)
        return fitted
    development={c['name']:train(c,2019) for c in configs}
    for year in [2020,2021,2022]:
        rr,pp=evaluate(examples[year],development,helpers,'validation');rows+=rr;predictions+=pp
    summary=aggregate(pd.DataFrame(rows))
    ablations=summary[summary.policy.str.startswith('without_')].copy()
    ablations['kept_pair_features']=ablations.policy.map(lambda p:11-len(GROUPS[p.removeprefix('without_')]))
    ablations=ablations.sort_values(['hits100','hits1000','kept_pair_features','policy'],ascending=[False,False,True,True])
    selected_group=ablations.iloc[0].policy.removeprefix('without_')
    reduction=dict(name='reduced',changes=False,drop_group=selected_group)
    combined=dict(name='combined',changes=True,drop_group=selected_group)
    # Selected reduction reuses its already trained development checkpoint; save
    # an explicit alias checkpoint/config for the four-method comparison.
    source_config=next(c for c in configs if c['name']==f'without_{selected_group}')
    reduced=load_model(helpers,2019,source_config)
    reduced['config']=reduction
    torch.save(dict(state_dict=reduced['model'].state_dict(),config=reduction,last_year=2019,
        architecture='sector_enriched_GCN_GRU_feature_experiment',pair_columns=reduced['model'].pair_columns),OUT/'model_reduced_through2019.pt')
    np.savez(OUT/'scaler_reduced_through2019.npz',mean=reduced['mean'],scale=reduced['scale'])
    dev_combined=train(combined,2019)
    for year in [2020,2021,2022]:
        rr,pp=evaluate(examples[year],{'combined':dev_combined},helpers,'validation');rows+=rr;predictions+=pp
    # Add selected-reduced aliases to metrics/predictions without rescoring.
    reduced_rows=[dict(r,policy='reduced') for r in rows if r['policy']==source_config['name']]
    reduced_pred=[dict(p,config='reduced') for p in predictions if p['config']==source_config['name']]
    rows+=reduced_rows;predictions+=reduced_pred
    main_configs=[configs[0],configs[1],reduction,combined]
    ranked=aggregate(pd.DataFrame(rows))
    ranked=ranked[ranked.policy.isin(MAIN_NAMES)].sort_values(['hits100','hits1000','policy'],ascending=[False,False,True])
    selection=dict(removed_group=selected_group,removed_columns=GROUPS[selected_group],
        reduced_source=source_config['name'],validation_selected_method=ranked.iloc[0].policy,
        main_configs=main_configs,window=WINDOW,candidate_filter=POLICY)
    (OUT/'selection_before_test.json').write_text(json.dumps(selection,indent=2)+'\n')
    pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False)
    ablations.to_csv(OUT/'ablation_validation.csv',index=False)
    print('Frozen feature decisions:',selection,flush=True)
    del development,dev_combined,reduced
    final={c['name']:train(c,2022) for c in main_configs}
    for year in [2023,2024,2025]:
        rr,pp=evaluate(examples[year],final,helpers,'test');rows+=rr;predictions+=pp
    metrics=pd.DataFrame(rows);pred=pd.DataFrame(predictions)
    metrics.to_csv(OUT/'metrics_by_year.csv',index=False);pred.to_csv(OUT/'top1000_predictions.csv',index=False)
    aggregate(metrics).to_csv(OUT/'aggregate_metrics.csv',index=False)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p.relative_to(ROOT))] for p in files)
    manifest=dict(architecture='sector_enriched_GCN_GRU',window=WINDOW,candidate_filter=POLICY,
        seed=SEED,epochs=25,hidden=16,learning_rate=.001,weight_decay=.001,dropout=.1,
        change_features=CHANGE_NAMES,pair_feature_groups=GROUPS,selection=selection,sha256=hashes,
        seconds=time.time()-started,development_targets=[1991,2019],validation_years=[2020,2021,2022],
        final_targets=[1991,2022],test_years=[2023,2024,2025],
        limitations=['One seed; reused evaluation years','Reduction affects explicit pair features only; node descriptors remain',
        'Annual absence is not relationship termination','Case sectors are not verified company industries',
        'Unharmonized source taxonomy, retrospective metadata/identity assumptions','Unseen future companies excluded'])
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Finished feature experiment in',round(time.time()-started,1),'seconds',flush=True)
    return metrics,pred,manifest


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):run_experiment()
