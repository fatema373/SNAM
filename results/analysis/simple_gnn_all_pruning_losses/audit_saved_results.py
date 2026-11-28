"""Independent set-based population/label audit and saved-checkpoint replay."""
from itertools import combinations
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src import simple_gnn_all_pruning_losses as m
from src.build_sector_graph import sector_path,sector_level
OUT=Path(__file__).resolve().parent

def run():
    torch.set_num_threads(2)
    manifest=json.loads((OUT/'manifest.json').read_text())
    metrics=pd.read_csv(OUT/'metrics_by_year.csv')
    pred=pd.read_csv(OUT/'top1000_predictions.csv')
    learning=pd.read_csv(OUT/'learning_checks.csv')
    assert len(metrics)==504 and len(learning)==168
    assert len(pred)==int(metrics.predictions1000.sum())
    assert not metrics.duplicated(['phase','year','window','policy','loss']).any()
    assert (learning.graph_gradient_l1>0).all() and (learning.parameter_change_l1>0).all()
    for key,g in learning.groupby(['last_year','window','policy']):
        assert len(g)==3 and g.samples_sha256.nunique()==g.initial_sha256.nunique()==1
    for name,digest in manifest['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    cases=pd.read_parquet(ROOT/'data/processed/cases_clean.parquet').query('year<=2025')
    helpers=m.base.load_simple_helpers()
    models={}
    score_checks=0;maximum_error=0.
    for (phase,year,window),group in metrics.groupby(['phase','year','window']):
        past=cases[cases.year<year]
        names=sorted({n for row in past.companies for n in row})
        index={n:i for i,n in enumerate(names)}
        profiles={level:{n:set() for n in names} for level in ['section','division','class']}
        history=past[past.date>=pd.Timestamp(year-window,1,1)]
        for row in history.itertuples():
            for code in {s for c in row.sectors for s in sector_path(c)}:
                level=sector_level(code)
                if level not in profiles:continue
                for n in set(row.companies):profiles[level][n].add(code)
        positive={pair for row in cases[cases.year==year].companies for pair in combinations(sorted(set(row)&index.keys()),2)}
        repeated={pair for row in past.companies for pair in combinations(sorted(set(row)),2)}
        full=len(names)*(len(names)-1)//2
        overlap={}
        for level,values in profiles.items():
            inverse={}
            for n,codes in values.items():
                for c in codes:inverse.setdefault(c,set()).add(n)
            pairs=set()
            for a,codes in values.items():
                if not codes:continue
                neighbors=set().union(*(inverse[c] for c in codes))
                pairs.update((a,b) for b in neighbors if a<b)
            overlap[level]=pairs
        divisions=profiles['division']
        known=sum(bool(s) for s in divisions.values())
        jaccard={p for p in overlap['division'] if len(divisions[p[0]]&divisions[p[1]])/len(divisions[p[0]]|divisions[p[1]])>=.25}
        populations={'none':full,'section':len(overlap['section']),'division':len(overlap['division']),
                     'class':len(overlap['class']),'jaccard_025':len(jaccard),
                     'division_or_unknown':full-known*(known-1)//2+len(overlap['division']),
                     'division_or_repeat':len(overlap['division']|repeated)}
        def kept(pair,policy):
            if policy=='none':return True
            if policy in ['section','division','class']:return pair in overlap[policy]
            if policy=='jaccard_025':return pair in jaccard
            if policy=='division_or_unknown':return not divisions[pair[0]] or not divisions[pair[1]] or pair in overlap['division']
            return pair in overlap['division'] or pair in repeated
        e=m.base.prepare_example(cases,int(year),int(window),helpers)
        for row in group.itertuples():
            retained={p for p in positive if kept(p,row.policy)}
            assert row.full_candidates==full and row.candidates==populations[row.policy]
            assert row.positives==len(positive) and row.retained_positives==len(retained)
            assert row.first_positives==len(positive-repeated) and row.first_retained==len(retained-repeated)
            pp=pred[(pred.phase==phase)&(pred.year==year)&(pred.window==window)&(pred.policy==row.policy)&(pred.loss==row.loss)].sort_values('rank')
            assert len(pp)==min(1000,row.candidates)
            assert pp['rank'].tolist()==list(range(1,len(pp)+1))
            pairs=list(zip(pp.company_a,pp.company_b))
            assert len(set(pairs))==len(pairs)
            assert pairs==[p for p,s in sorted(zip(pairs,pp.score),key=lambda item:(-item[1],item[0]))]
            for pair,observed,repeat in zip(pairs,pp.observed,pp.repeated):
                assert pair[0]<pair[1] and kept(pair,row.policy)
                assert observed==(pair in positive) and repeat==(pair in repeated)
            for k in [100,500,1000]:
                chosen=pairs[:k];hits=sum(p in positive for p in chosen)
                first=sum(p in positive and p not in repeated for p in chosen)
                assert getattr(row,f'hits{k}')==hits and getattr(row,f'first_hits{k}')==first
                assert np.isclose(getattr(row,f'precision{k}'),hits/len(chosen) if chosen else 0)
                assert np.isclose(getattr(row,f'recall{k}'),hits/len(positive))
            cutoff=2019 if phase=='validation' else 2022
            key=(cutoff,window,row.policy,row.loss)
            if key not in models:
                record=learning[(learning.last_year==cutoff)&(learning.window==window)&(learning.policy==row.policy)&(learning.loss==row.loss)].iloc[0]
                models[key]=m.load_setting(ROOT/record.checkpoint,helpers,row.policy,row.loss,int(window),cutoff)
            sample=pp.iloc[np.unique(np.linspace(0,len(pp)-1,min(10,len(pp))).astype(int))]
            tensor=torch.tensor([[index[p.company_a],index[p.company_b]] for p in sample.itertuples()])
            with torch.no_grad():actual=models[key].score(models[key].encode(e['graphs'],len(names)),tensor).numpy()
            error=float(np.max(np.abs(actual-sample.score.to_numpy()))) if len(sample) else 0.
            maximum_error=max(maximum_error,error)
            np.testing.assert_allclose(actual,sample.score.to_numpy(),rtol=1e-5,atol=2e-6)
            score_checks+=len(sample)
    frozen=json.loads((OUT/'selection_before_test.json').read_text())
    selected=m.select_validation(metrics)
    assert selected==frozen['selection']==manifest['selection']
    lines=(OUT/'metrics_by_year.csv').read_bytes().splitlines(keepends=True)
    assert hashlib.sha256(b''.join(lines[:253])).hexdigest()==frozen['validation_sha256']
    old=pd.read_csv(m.OLD/'metrics_by_year.csv')
    current=metrics[metrics.policy==m.base.POLICY].sort_values(['phase','year','window','loss']).reset_index(drop=True)
    old=old.sort_values(['phase','year','window','loss']).reset_index(drop=True)
    for c in ['hits100','hits500','hits1000','candidates','retained_positives','first_hits100']:
        np.testing.assert_array_equal(old[c],current[c])
    record=dict(metric_rows=len(metrics),prediction_rows=len(pred),checkpoint_loads=len(models),
                replayed_scores=score_checks,max_score_error=maximum_error,
                independently_reconstructed_policy_populations=True,all_exported_labels_and_metrics_verified=True,
                earlier_12_setting_metrics_reproduced=True,source_hashes_and_frozen_selection_verified=True,
                limitation='Global top1000 completeness not independently rescored.')
    (OUT/'verification.json').write_text(json.dumps(record,indent=2)+'\n')
    files=[p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='artifact_sha256.json']
    files += [ROOT/name for name in learning.checkpoint]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (OUT/'artifact_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(json.dumps(record,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2):run()
