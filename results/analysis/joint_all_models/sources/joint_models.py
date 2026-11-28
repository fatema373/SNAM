"""Joint first-time/repeat models, including the requested text and dynamic models."""
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from src import full_population as fp
from src import temporal_residual as tr
from src.literature_winners import pair_features,pairs_tensor,cooccurrence_counts,lookup

OUT=fp.ROOT/'results/analysis/joint_all_models'
NAMES=dict(logistic='Joint Logistic Regression',feature='Joint Feature-only Neural Network',
    temporal='Joint Temporal Graph Neural Network — one output',
    temporal_two='Shared Temporal Graph Neural Network — two outputs',
    text_graph='Graph Convolutional Network with historical text and pair features',
    transformer='Dynamic Graph Transformer with patching and pair features')
SEQUENCE,PATCH,CHANNEL=32,32,8


def joint_sample(cases,e,seed,hard=None):
    hard=tr.hard_candidates(cases,e) if hard is None else hard
    first,y1,audit1=fp.training_sample(e,'first_time',hard,seed)
    repeat,y2,audit2=fp.training_sample(e,'repeat',np.empty(0,dtype=np.int64),seed)
    keys=np.r_[first,repeat];labels=np.r_[y1,y2].astype(np.float32)
    r=np.r_[np.zeros(len(first),dtype=bool),np.ones(len(repeat),dtype=bool)]
    weights=np.ones(len(keys),dtype=np.float32)
    groups=int(len(first)>0)+int(len(repeat)>0)
    for mask in [~r,r]:
        if mask.any():weights[mask]=len(keys)/(groups*mask.sum())
    return dict(keys=keys,y=labels,repeat=r,weight=weights,x=pair_features(e,keys),
                pairs=pairs_tensor(e,keys),first_audit=audit1,repeat_audit=audit2)


class DynamicEncoder(nn.Module):
    def __init__(self,inputs=68,hidden=32):
        super().__init__()
        self.frequency=nn.Parameter(torch.logspace(0,-3,8));self.phase=nn.Parameter(torch.zeros(8))
        self.cooccurrence=nn.Sequential(nn.Linear(1,CHANNEL),nn.ReLU(),nn.Linear(CHANNEL,CHANNEL))
        self.project=nn.ModuleDict(dict(node=nn.Linear(PATCH*inputs,CHANNEL),edge=nn.Linear(PATCH,CHANNEL),
            time=nn.Linear(PATCH*8,CHANNEL),cooccurrence=nn.Linear(PATCH*CHANNEL,CHANNEL)))
        layer=nn.TransformerEncoderLayer(4*CHANNEL,2,128,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.output=nn.Linear(4*CHANNEL,hidden)

    def tokens(self,e,nodes,other):
        own=e['sequence'][nodes];valid=(own>=0)[...,None]
        counts=cooccurrence_counts(own,other)
        co=self.cooccurrence(counts[...,None]).sum(-2)*valid
        channels=dict(node=e['x'][own.clamp(min=0)]*valid,edge=e['event_features'][nodes]*valid,
            time=torch.cos(e['gaps'][nodes,:,None]*self.frequency+self.phase)*valid,cooccurrence=co)
        return torch.cat([self.project[name](value.reshape(len(nodes),SEQUENCE//PATCH,-1)) for name,value in channels.items()],-1)

    def cache(self,e):
        result=[]
        for start in range(0,e['n'],2048):
            nodes=torch.arange(start,min(start+2048,e['n']))
            result.append(self.tokens(e,nodes,torch.full_like(e['sequence'][nodes],-1)))
        return torch.cat(result)

    def forward(self,e,pairs,cache=None,overlap=None):
        a,b=pairs[:,0],pairs[:,1]
        if cache is None:
            left=self.tokens(e,a,e['sequence'][b]);right=self.tokens(e,b,e['sequence'][a])
        else:
            left,right=cache[a].clone(),cache[b].clone()
            if overlap is None:
                aa,bb=a.numpy(),b.numpy();keys=np.minimum(aa,bb)*e['n']+np.maximum(aa,bb)
                overlap=(lookup(e['cnkeys'],e['cnvalues'],keys)>0)|np.isin(keys,e['linked'])
            indices=torch.from_numpy(np.flatnonzero(overlap))
            if len(indices):
                left[indices]=self.tokens(e,a[indices],e['sequence'][b[indices]])
                right[indices]=self.tokens(e,b[indices],e['sequence'][a[indices]])
        out=self.transformer(torch.cat([left,right],1))
        patches=SEQUENCE//PATCH
        return self.output(out[:,:patches].mean(1)),self.output(out[:,patches:].mean(1))


class JointPredictor(nn.Module):
    def __init__(self,kind,hidden=32):
        super().__init__();self.kind,self.hidden=kind,hidden
        if kind in ['temporal','temporal_two']:self.encoder=tr.TemporalCaseEncoder(hidden,True)
        if kind=='text_graph':self.conv1,self.conv2=nn.Linear(68,hidden),nn.Linear(hidden,hidden)
        if kind=='transformer':self.dynamic=DynamicEncoder(68,hidden)
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(11+(0 if kind=='feature' else 2*hidden),hidden),
            nn.ReLU(),nn.Dropout(.1),nn.Linear(hidden,1)) for _ in range(2 if kind=='temporal_two' else 1)])

    def encode(self,e,graphs):
        if self.kind in ['temporal','temporal_two']:return self.encoder(graphs)
        if self.kind=='text_graph':
            h=F.relu(self.conv1(torch.sparse.mm(e['adj'],e['x'])))
            h=F.dropout(h,.1,self.training)
            return self.conv2(torch.sparse.mm(e['adj'],h))
        if self.kind=='transformer' and not self.training:return self.dynamic.cache(e)
        return None

    def score(self,e,pairs,x,repeat,h,cached=True,overlap=None):
        parts=[x]
        if self.kind=='transformer':
            a,b=self.dynamic(e,pairs,h if cached else None,overlap)
            parts += [a*b,(a-b).abs()]
        elif self.kind!='feature':
            a,b=h[pairs[:,0]],h[pairs[:,1]];parts += [a*b,(a-b).abs()]
        features=torch.cat(parts,-1)
        if len(self.heads)==1:return self.heads[0](features).squeeze(-1)
        result=features.new_empty(len(features))
        for i in range(2):
            mask=repeat==bool(i)
            if mask.any():result[mask]=self.heads[i](features[mask]).squeeze(-1)
        return result


def fit_neural(kind,samples,examples,graphs,seed,window,epochs):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    years=[y for y,s in sorted(samples.items()) if len(s['y'])]
    scaler=StandardScaler().fit(np.vstack([samples[y]['x'] for y in years]),
        sample_weight=np.concatenate([samples[y]['weight'] for y in years]))
    model=JointPredictor(kind,32);optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.001)
    batches={y:(samples[y]['pairs'],torch.tensor(scaler.transform(samples[y]['x']),dtype=torch.float32),
        torch.from_numpy(samples[y]['repeat']),torch.from_numpy(samples[y]['y']),torch.from_numpy(samples[y]['weight'])) for y in years}
    losses=[];encoder_gradient=0.;started=time.time()
    for epoch in range(epochs):
        model.train();total=count=0
        for year in rng.permutation(years):
            pairs,x,repeat,y,weights=batches[year]
            order=rng.permutation(len(y));batch=512 if kind=='transformer' else len(y)
            for first in range(0,len(order),batch):
                take=order[first:first+batch]
                optimizer.zero_grad()
                h=model.encode(examples[year],graphs[year][-window:])
                scores=model.score(examples[year],pairs[take],x[take],repeat[take],h,cached=False)
                loss=(F.binary_cross_entropy_with_logits(scores,y[take],reduction='none')*weights[take]).mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite joint loss')
                loss.backward()
                if epoch==1:
                    encoder_gradient += sum(p.grad.abs().sum().item() for name,p in model.named_parameters()
                        if not name.startswith('heads.') and p.grad is not None)
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
                total+=loss.item()*len(take);count+=len(take)
        losses.append(total/count)
        if epoch==0 or (epoch+1)%10==0:print(f'{kind} seed{seed} epoch{epoch+1}/{epochs}: {losses[-1]:.5f}; {time.time()-started:.1f}s',flush=True)
    if kind!='feature' and encoder_gradient<=0:raise RuntimeError('Joint encoder received no gradients')
    return dict(model=model.eval(),kind=kind,hidden=32,window=window,seed=seed,mean=scaler.mean_,scale=scaler.scale_,
                losses=losses,encoder_gradient=encoder_gradient,training_rows=sum(len(samples[y]['y']) for y in years),training_years=years)


def save(entry,path):
    torch.save(dict(state_dict=entry['model'].state_dict(),kind=entry['kind'],hidden=entry['hidden'],window=entry['window'],seed=entry['seed'],
        mean=torch.tensor(entry['mean']),scale=torch.tensor(entry['scale']),losses=entry['losses'],encoder_gradient=entry['encoder_gradient'],
        training_rows=entry['training_rows'],training_years=entry['training_years']),path)


def load(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    model=JointPredictor(data['kind'],data['hidden']).eval();model.load_state_dict(data.pop('state_dict'))
    data.update(model=model,mean=data['mean'].numpy(),scale=data['scale'].numpy())
    return data
