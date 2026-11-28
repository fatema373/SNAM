"""Historical sector candidate filtering, matched window features and ranking.

Run from SNAM: .venv/bin/python -m src.sector_pruning
Uses existing notebook graph-feature definitions, without running their experiments.
"""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src.build_sector_graph import sector_path, sector_level

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/analysis/sector_pruning'
WINDOWS = [1, 3, 5, 10]
POLICIES = ['none', 'section', 'division', 'class', 'jaccard_025',
            'division_or_unknown', 'division_or_repeat']
SECTOR_FEATURES = ['shared_section', 'shared_division', 'shared_class',
                   'division_jaccard', 'division_cosine', 'min_log_divisions',
                   'max_log_divisions', 'missing_division_profile']
SEED = 42


def sector_snapshot(cases, names, year, window):
    """Binary, deduplicated source-prefix profiles in [year-window, year)."""
    index = {name:i for i, name in enumerate(names)}
    profiles = {level:[set() for _ in names] for level in ['section', 'division', 'class']}
    history = cases[(cases.date >= pd.Timestamp(year-window, 1, 1)) &
                    (cases.date < pd.Timestamp(year, 1, 1))]
    for row in history.itertuples():
        ancestors = {parent for code in row.sectors for parent in sector_path(code)}
        for company in set(row.companies):
            if company in index:
                for code in ancestors:
                    level = sector_level(code)
                    if level in profiles:
                        profiles[level][index[company]].add(code)
    result = {'n':len(names), 'bits':{}, 'counts':{}}
    for level, rows in profiles.items():
        vocabulary = sorted(set().union(*rows)) if rows else []
        columns = {code:i for i, code in enumerate(vocabulary)}
        bits = np.zeros((len(names), max(1, (len(vocabulary)+63)//64)), dtype=np.uint64)
        for i, codes in enumerate(rows):
            for code in codes:
                j = columns[code]
                bits[i, j//64] |= np.uint64(1) << np.uint64(j%64)
        result['bits'][level] = bits
        result['counts'][level] = np.array([len(row) for row in rows], dtype=float)
    return result


def sector_features(profile, keys):
    a, b = keys//profile['n'], keys%profile['n']
    overlap = {}
    for level, bits in profile['bits'].items():
        joint = bits[a] & bits[b]
        overlap[level] = (np.bitwise_count(joint).sum(axis=1) if level=='division'
                          else np.any(joint, axis=1).astype(float))
    x, y = profile['counts']['division'][a], profile['counts']['division'][b]
    intersection = overlap['division']
    union = x+y-intersection
    jaccard = np.divide(intersection, union, out=np.zeros(len(keys)), where=union>0)
    norm = np.sqrt(x*y)
    cosine = np.divide(intersection, norm, out=np.zeros(len(keys)), where=norm>0)
    return np.column_stack([overlap['section']>0, intersection>0, overlap['class']>0,
        jaccard, cosine, np.log1p(np.minimum(x,y)), np.log1p(np.maximum(x,y)), (x==0)|(y==0)])


def filter_masks(profile, keys, historical_keys, values=None):
    values = sector_features(profile, keys) if values is None else values
    division = values[:,1]>0
    return dict(none=np.ones(len(keys), dtype=bool), section=values[:,0]>0,
                division=division, **{'class':values[:,2]>0},
                jaccard_025=values[:,3]>=.25,
                division_or_unknown=division | (values[:,7]>0),
                division_or_repeat=division | np.isin(keys, historical_keys))


def sample_training(base, profile, ratio=20, seed=42):
    """All retained positives and uniform negatives conditional on each filter.

    A common random proposal stream couples comparisons without changing each
    policy's uniform marginal sampling. Small populations are enumerated exactly.
    """
    n = base['n']
    positive = np.array(sorted(base['positive_all']), dtype=np.int64)
    masks = filter_masks(profile, positive, base['keys'])
    pos = {p:positive[masks[p]] for p in POLICIES}
    wanted = {p:ratio*len(pos[p]) for p in POLICIES}
    negative = {p:set() for p in POLICIES}
    rng = np.random.default_rng(seed)
    small = n*(n-1)//2 <= 100_000
    if small:
        pool = np.array([a*n+b for a in range(n) for b in range(a+1,n)], dtype=np.int64)
        pool = pool[~np.isin(pool, positive)]
        pool = rng.permutation(pool)
        accepted = filter_masks(profile, pool, base['keys'])
        for p in POLICIES:
            negative[p].update(pool[accepted[p]][:wanted[p]].tolist())
    else:
        for attempt in range(20):
            pending = [p for p in POLICIES if len(negative[p])<wanted[p]]
            if not pending:
                break
            ab = rng.integers(n, size=(max(10_000, min(200_000, max(wanted[p]-len(negative[p]) for p in pending)*20)), 2))
            ab.sort(axis=1)
            pool = ab[ab[:,0]!=ab[:,1]]
            pool = pool[:,0]*n+pool[:,1]
            pool = pool[~np.isin(pool, positive)]
            accepted = filter_masks(profile, pool, base['keys'])
            for p in pending:
                for key in pool[accepted[p]]:
                    negative[p].add(int(key))
                    if len(negative[p])==wanted[p]:
                        break
        # Very strict filters can have fewer negatives than the requested quota.
        # Enumerate the remaining filtered pool exactly instead of retrying forever.
        for p in POLICIES:
            need = wanted[p]-len(negative[p])
            if need<=0:
                continue
            pool = candidate_pool(profile, p, base['keys'])
            pool = pool[~np.isin(pool, np.r_[positive, np.array(sorted(negative[p]),dtype=np.int64)])]
            chosen = rng.choice(pool, size=min(need,len(pool)), replace=False)
            negative[p].update(chosen.tolist())
    return {p:(np.r_[pos[p], np.array(sorted(negative[p]),dtype=np.int64)],
               np.r_[np.ones(len(pos[p])), np.zeros(len(negative[p]))]) for p in POLICIES}


def candidate_pool(profile, policy, historical_keys):
    """Exact sparse overlap pool for rejection-sampling fallback."""
    n = profile['n']
    level = 'class' if policy=='class' else 'section' if policy=='section' else 'division'
    bits = profile['bits'][level]
    chunks = []
    for word in range(bits.shape[1]):
        for bit in range(64):
            members = np.flatnonzero(bits[:,word] & (np.uint64(1)<<np.uint64(bit)))
            if len(members)>1:
                chunks.extend(a*n+members[j+1:] for j,a in enumerate(members[:-1]))
    if policy=='division_or_repeat':
        chunks.append(np.asarray(historical_keys,dtype=np.int64))
    if policy=='none' or policy=='division_or_unknown':
        unknown = profile['counts']['division']==0
        for a in range(n-1):
            following = np.arange(a+1,n,dtype=np.int64)
            if policy=='division_or_unknown' and not unknown[a]:
                following = following[unknown[following]]
            chunks.append(a*n+following)
    pool = np.unique(np.concatenate(chunks)) if chunks else np.array([],dtype=np.int64)
    return pool[filter_masks(profile,pool,historical_keys)[policy]]


def keep_top(keys, scores, k=1000):
    if len(keys)>k:
        cutoff = np.partition(scores, len(scores)-k)[len(scores)-k]
        high = np.flatnonzero(scores>cutoff)
        ties = np.flatnonzero(scores==cutoff)
        ties = ties[np.argsort(keys[ties])[:k-len(high)]]
        take = np.r_[high, ties]
        keys, scores = keys[take], scores[take]
    order = np.lexsort((keys, -scores))
    return keys[order], scores[order]


def ranking_metrics(keys, scores, positives, historical_keys, full_candidates):
    keys, scores = keep_top(keys, scores)
    row = {'full_candidates':full_candidates, 'positives':len(positives)}
    repeat = set(map(int, historical_keys))
    for k in [100, 500, 1000]:
        chosen = keys[:k]
        hits = sum(int(key) in positives for key in chosen)
        first_hits = sum(int(key) in positives and int(key) not in repeat for key in chosen)
        row.update({f'hits{k}':hits, f'predictions{k}':len(chosen),
                    f'precision{k}':hits/len(chosen) if len(chosen) else 0.,
                    f'recall{k}':hits/len(positives) if positives else 0.,
                    f'first_hits{k}':first_hits, f'repeat_hits{k}':hits-first_hits})
    return row


def load_graph_helpers():
    """Reuse established all-history identity/label and window-feature logic."""
    from collections import Counter
    from scipy.sparse import csr_matrix, triu
    ns = dict(np=np, pd=pd, Counter=Counter, combinations=combinations,
              csr_matrix=csr_matrix, triu=triu)
    notebook = json.loads((ROOT/'notebooks/improved_temporal_graph.ipynb').read_text())
    exec(''.join(notebook['cells'][4]['source']), ns)
    notebook = json.loads((ROOT/'notebooks/history_window_comparison.ipynb').read_text())
    code = ''.join(notebook['cells'][7]['source']).split('def draw_pair_keys')[0]
    exec(code, ns)
    return ns


def fit_models(samples, last_year, phase):
    fitted = {}
    for (window, policy), annual in samples.items():
        rows = [(x,y) for year,x,y in annual if year<=last_year and len(y)]
        X = np.vstack([x for x,y in rows])
        y = np.concatenate([y for x,y in rows])
        if len(np.unique(y))<2:
            raise ValueError(f'Cannot train {window}/{policy}: fewer than two classes')
        scaler = StandardScaler().fit(X)
        model = LogisticRegression(C=.01, max_iter=2000, random_state=SEED)
        model.fit(scaler.transform(X), y)
        if model.n_iter_[0]>=2000:
            raise RuntimeError(f'Non-convergence: {window}/{policy}')
        coef = model.coef_[0]/scaler.scale_
        intercept = float(model.intercept_[0]-np.dot(coef, scaler.mean_))
        fitted[(window,policy)] = {'model':model, 'scaler':scaler, 'coef':coef, 'intercept':intercept}
        with (OUT/f'model_{phase}_{window}yr_{policy}.pkl').open('wb') as f:
            pickle.dump(fitted[(window,policy)], f)
    return fitted


def evaluate(year, phase, models, cases, edges, helpers, base):
    metrics, predictions = [], []
    positive = np.array(sorted(base['positive_all']),dtype=np.int64)
    repeat_keys = base['keys']
    full_candidates = base['n']*(base['n']-1)//2
    for window in WINDOWS:
        start = time.time()
        s = helpers['window_snapshot'](edges, year, window, base)
        profile = sector_snapshot(cases, base['names'], year, window)
        pm = filter_masks(profile, positive, repeat_keys)
        top = {p:(np.array([],dtype=np.int64),np.array([],dtype=float)) for p in POLICIES}
        counts = {p:0 for p in POLICIES}
        coefficients = np.column_stack([models[(window,p)]['coef'] for p in POLICIES])
        intercepts = np.array([models[(window,p)]['intercept'] for p in POLICIES])
        for first in range(0,base['n']-1,24):
            keys = np.concatenate([a*base['n']+np.arange(a+1,base['n'],dtype=np.int64)
                for a in range(first,min(first+24,base['n']-1))])
            sf = sector_features(profile, keys)
            masks = filter_masks(profile, keys, repeat_keys, sf)
            X = np.column_stack([helpers['features'](s, keys)[0], sf])
            scores = X @ coefficients + intercepts
            for j,p in enumerate(POLICIES):
                mask = masks[p]
                counts[p] += int(mask.sum())
                kk, ss = keep_top(keys[mask], scores[mask,j])
                top[p] = keep_top(np.r_[top[p][0],kk],np.r_[top[p][1],ss])
        for p in POLICIES:
            keys, scores = top[p]
            row = ranking_metrics(keys,scores,base['positive_all'],repeat_keys,full_candidates)
            retained = positive[pm[p]]
            first_total = len(base['positive_first'])
            first_retained = sum(int(key) in base['positive_first'] for key in retained)
            row.update(phase=phase, year=year, window=window, policy=p,
                candidates=counts[p], candidate_reduction=1-counts[p]/full_candidates,
                retained_positives=len(retained), filter_recall=len(retained)/len(positive) if len(positive) else 0.,
                first_positives=first_total, first_retained=first_retained,
                first_filter_recall=first_retained/first_total if first_total else 0.,
                all_observed_pairs=base['all_target_count'],
                known_endpoint_coverage=len(positive)/base['all_target_count'])
            metrics.append(row)
            for rank,(key,score) in enumerate(zip(keys,scores),1):
                a,b = divmod(int(key),base['n'])
                predictions.append(dict(phase=phase,year=year,window=window,policy=p,rank=rank,
                    company_a=base['names'][a],company_b=base['names'][b],score=float(score),
                    observed=int(key) in base['positive_all'],repeated=int(key) in base['linked']))
        pd.DataFrame(metrics).to_csv(OUT/f'progress_{phase}_{year}.csv',index=False)
        print(f'Evaluated {phase} {year} / {window}yr: {time.time()-start:.1f}s',flush=True)
    return metrics,predictions


def aggregate(metrics):
    rows=[]
    for (phase,window,policy),g in metrics.groupby(['phase','window','policy']):
        row=dict(phase=phase,window=int(window),policy=policy,
                 candidates=int(g.candidates.sum()),full_candidates=int(g.full_candidates.sum()),
                 positives=int(g.positives.sum()),retained_positives=int(g.retained_positives.sum()),
                 first_positives=int(g.first_positives.sum()),first_retained=int(g.first_retained.sum()))
        row['candidate_reduction']=1-row['candidates']/row['full_candidates']
        row['filter_recall']=row['retained_positives']/row['positives']
        row['first_filter_recall']=row['first_retained']/row['first_positives']
        for k in [100,500,1000]:
            hit=int(g[f'hits{k}'].sum()); count=int(g[f'predictions{k}'].sum())
            row.update({f'hits{k}':hit,f'predictions{k}':count,f'precision{k}':hit/count if count else 0.,
                f'recall{k}':hit/row['positives'], f'first_hits{k}':int(g[f'first_hits{k}'].sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def run_experiment():
    OUT.mkdir(parents=True, exist_ok=True)
    files = [ROOT/p for p in ['data/processed/cases_clean.parquet',
        'data/processed/case_company_edges_clean.parquet','src/sector_pruning.py',
        'src/build_sector_graph.py','notebooks/improved_temporal_graph.ipynb',
        'notebooks/history_window_comparison.ipynb']]
    hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    cases = pd.read_parquet(files[0]).query('year<=2025').copy()
    edges = pd.read_parquet(files[1]).query('year<=2025').copy()
    assert cases.case_id.is_unique and not edges.duplicated(['case_id','company']).any()
    helpers = load_graph_helpers()
    samples = {(w,p):[] for w in WINDOWS for p in POLICIES}
    sample_rows=[]
    bases={}
    started=time.time()
    for year in range(1991,2026):
        base=helpers['snapshot'](edges,year)
        if year>=2020: bases[year]=base
        if year>2022: continue
        for window in WINDOWS:
            profile=sector_snapshot(cases,base['names'],year,window)
            s=helpers['window_snapshot'](edges,year,window,base)
            draws=sample_training(base,profile,seed=SEED+year)
            for policy,(keys,y) in draws.items():
                X=np.column_stack([helpers['features'](s,keys)[0],sector_features(profile,keys)])
                samples[(window,policy)].append((year,X,y))
                sample_rows.append(dict(year=year,window=window,policy=policy,
                    positives=int(y.sum()),negatives=int((y==0).sum())))
        print('Prepared training year',year,flush=True)
    pd.DataFrame(sample_rows).to_csv(OUT/'training_samples.csv',index=False)
    development=fit_models(samples,2019,'development')
    print('Fitted 28 development models',flush=True)
    rows,predictions=[],[]
    for year in [2020,2021,2022]:
        rr,pp=evaluate(year,'validation',development,cases,edges,helpers,bases[year]);rows+=rr;predictions+=pp
    summary=aggregate(pd.DataFrame(rows))
    ranked=summary.sort_values(['hits100','hits1000','retained_positives','candidates','window','policy'],
                               ascending=[False,False,False,True,True,True])
    selected={label:dict(window=int(g.iloc[0].window),policy=g.iloc[0].policy)
        for label,g in [('filtered',ranked[ranked.policy!='none']),('unfiltered',ranked[ranked.policy=='none'])]}
    (OUT/'selection_before_test.json').write_text(json.dumps(selected,indent=2)+'\n')
    pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False)
    print('Frozen validation selection:',selected,flush=True)
    final=fit_models(samples,2022,'final')
    for year in [2023,2024,2025]:
        rr,pp=evaluate(year,'test',final,cases,edges,helpers,bases[year]);rows+=rr;predictions+=pp
    metrics=pd.DataFrame(rows);pred=pd.DataFrame(predictions)
    metrics.to_csv(OUT/'metrics_by_year.csv',index=False)
    pred.to_csv(OUT/'top1000_predictions.csv',index=False)
    aggregate(metrics).to_csv(OUT/'aggregate_metrics.csv',index=False)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p.relative_to(ROOT))] for p in files)
    manifest=dict(seed=SEED,windows=WINDOWS,policies=POLICIES,model='LogisticRegression',C=.01,
        negatives_per_retained_positive=20,features='11 window graph/activity features + 8 sector features',
        sector_features=SECTOR_FEATURES,validation_years=[2020,2021,2022],test_years=[2023,2024,2025],
        selection=selected,sha256=hashes,seconds=time.time()-started,
        limitations=['Reused evaluation years: exploratory','Sector profiles describe case participation',
        'Source-prefix taxonomy; mixed NACE revisions unharmonized','Retrospective metadata and identity mapping',
        'Unknown future endpoints excluded','Uncalibrated sampled-training scores'])
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Finished in',round(time.time()-started,1),'seconds',flush=True)
    return metrics,pred,manifest


if __name__=='__main__':
    with threadpool_limits(limits=2):
        run_experiment()
