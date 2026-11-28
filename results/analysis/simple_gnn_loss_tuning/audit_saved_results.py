"""Audit tuned loss choices, historical labels and replay saved neural scores."""
from pathlib import Path
from itertools import combinations
import hashlib,json,sys
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src import simple_gnn_loss_tuning as m
from src.build_sector_graph import sector_path,sector_level
OUT=Path(__file__).resolve().parent

def run():
    torch.set_num_threads(2)
    manifest=json.loads((OUT/'manifest.json').read_text())
    metrics=pd.read_csv(OUT/'metrics_by_year.csv');pred=pd.read_csv(OUT/'top1000_predictions.csv')
    learning=pd.read_csv(OUT/'learning_checks.csv')
    frozen=json.loads((OUT/'selection_before_test.json').read_text())
    reference=json.loads((m.REFERENCE/'manifest.json').read_text())
    refverify=json.loads((m.REFERENCE/'verification.json').read_text())
    assert refverify['independently_reconstructed_policy_populations']
    assert manifest['window']==reference['selection']['window'] and manifest['policy']==reference['selection']['policy']
    assert frozen['losses']==m.choose_losses(metrics)==manifest['selection']
    selected=set(['bce',*manifest['selection'].values()])
    assert set(metrics[metrics.phase=='test'].loss)==selected
    assert len(metrics[metrics.phase=='validation'])==39
    assert len(metrics[metrics.phase=='test'])==3*len(selected)
    assert len(pred)==int(metrics.predictions1000.sum())
    for cutoff,g in learning.groupby('last_year'):
        assert g.initial_sha256.nunique()==g.samples_sha256.nunique()==1
    for name,digest in manifest['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    nval=int((metrics.phase=='validation').sum())
    lines=(OUT/'metrics_by_year.csv').read_bytes().splitlines(keepends=True)
    assert hashlib.sha256(b''.join(lines[:nval+1])).hexdigest()==frozen['validation_sha256']
    fullmetrics=pd.read_csv(m.REFERENCE/'metrics_by_year.csv')
    cases=pd.read_parquet(ROOT/'data/processed/cases_clean.parquet').query('year<=2025')
    helpers=m.sweep.base.load_simple_helpers();models={};checks=0;max_error=0.
    for (phase,year),group in metrics.groupby(['phase','year']):
        past=cases[cases.year<year];names=sorted({n for row in past.companies for n in row});index={n:i for i,n in enumerate(names)}
        positive={p for row in cases[cases.year==year].companies for p in combinations(sorted(set(row)&index.keys()),2)}
        repeated={p for row in past.companies for p in combinations(sorted(set(row)),2)}
        history=past[past.date>=pd.Timestamp(year-manifest['window'],1,1)]
        profiles={level:{n:set() for n in names} for level in ['section','division','class']}
        for row in history.itertuples():
            for code in {s for c in row.sectors for s in sector_path(c)}:
                level=sector_level(code)
                if level not in profiles:continue
                for n in set(row.companies):profiles[level][n].add(code)
        def kept(p):
            policy=manifest['policy'];division=profiles['division']
            if policy=='none':return True
            if policy in profiles:return bool(profiles[policy][p[0]]&profiles[policy][p[1]])
            if policy=='jaccard_025':
                union=division[p[0]]|division[p[1]]
                return len(division[p[0]]&division[p[1]])/len(union)>=.25 if union else False
            shared=bool(division[p[0]]&division[p[1]])
            if policy=='division_or_unknown':return shared or not division[p[0]] or not division[p[1]]
            return shared or p in repeated
        retained={p for p in positive if kept(p)}
        ref=fullmetrics[(fullmetrics.phase==phase)&(fullmetrics.year==year)&(fullmetrics.window==manifest['window'])&
                        (fullmetrics.policy==manifest['policy'])].iloc[0]
        e=m.sweep.base.prepare_example(cases,int(year),manifest['window'],helpers)
        for row in group.itertuples():
            assert row.candidates==ref.candidates and row.positives==len(positive) and row.retained_positives==len(retained)
            pp=pred[(pred.phase==phase)&(pred.year==year)&(pred.loss==row.loss)].sort_values('rank')
            pairs=list(zip(pp.company_a,pp.company_b))
            assert len(set(pairs))==len(pairs)==min(1000,row.candidates)
            assert pairs==[p for p,s in sorted(zip(pairs,pp.score),key=lambda item:(-item[1],item[0]))]
            for p,obs,rep in zip(pairs,pp.observed,pp.repeated):
                assert kept(p) and obs==(p in positive) and rep==(p in repeated)
            for k in [100,500,1000]:
                hits=sum(p in positive for p in pairs[:k]);first=sum(p in positive and p not in repeated for p in pairs[:k])
                assert hits==getattr(row,f'hits{k}') and first==getattr(row,f'first_hits{k}')
                assert np.isclose(getattr(row,f'precision{k}'),hits/min(k,len(pairs)))
                assert np.isclose(getattr(row,f'recall{k}'),hits/len(positive))
            cutoff=2019 if phase=='validation' else 2022;key=(cutoff,row.loss)
            if key not in models:
                record=learning[(learning.last_year==cutoff)&(learning.loss==row.loss)].iloc[0]
                models[key]=m.load_candidate(ROOT/record.checkpoint,helpers,manifest['policy'],manifest['window'],cutoff,row.loss)
            sample=pp.iloc[np.unique(np.linspace(0,len(pp)-1,min(10,len(pp))).astype(int))]
            tensor=torch.tensor([[index[r.company_a],index[r.company_b]] for r in sample.itertuples()])
            with torch.no_grad():actual=models[key].score(models[key].encode(e['graphs'],len(names)),tensor).numpy()
            max_error=max(max_error,float(np.max(np.abs(actual-sample.score.to_numpy()))))
            np.testing.assert_allclose(actual,sample.score.to_numpy(),rtol=1e-5,atol=2e-6)
            checks+=len(sample)
    record=dict(validation_settings=13,test_settings=len(selected),metric_rows=len(metrics),prediction_rows=len(pred),
                checkpoint_loads=len(models),replayed_scores=checks,max_score_error=max_error,
                all_labels_and_ranking_metrics_verified=True,validation_only_choices_verified=True,
                populations_match_independently_audited_full_sweep=True,
                limitation='Global top1000 completeness not independently rescored.')
    (OUT/'verification.json').write_text(json.dumps(record,indent=2)+'\n')
    files=[p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='artifact_sha256.json']
    files += [ROOT/name for name in learning.checkpoint]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (OUT/'artifact_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(json.dumps(record,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2):run()
