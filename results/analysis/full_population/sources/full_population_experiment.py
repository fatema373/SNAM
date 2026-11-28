"""Retrain both relationship tasks and score every eligible pair in batches."""
import argparse
import hashlib
import json
import os
import pickle
import shutil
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
from torch.nn import functional as F
from src import full_population as fp
from src import temporal_residual as tr
from src.literature_winners import make_example, pair_features, pairs_tensor


def prepare(cases,task,seeds,years):
    examples,graphs,samples,audits = {},{},{s:{} for s in seeds},[]
    start = time.time()
    for year in range(1991,max(years)+1):
        e = make_example(cases,year)
        examples[year] = e
        graphs[year] = tr.graph_sequence(cases,e['names'],year,5)
        if year < max(years):
            hard = tr.hard_candidates(cases,e) if task == 'first_time' else np.empty(0,dtype=np.int64)
            for seed in seeds:
                keys,y,audit = fp.training_sample(e,task,hard,seed*10000+year)
                samples[seed][year] = dict(keys=keys,pairs=pairs_tensor(e,keys),x=pair_features(e,keys),y=y)
                audits.append(dict(task=task,year=year,seed=seed,
                    sample_sha256=hashlib.sha256(keys.tobytes()+y.tobytes()).hexdigest(),**audit))
        if year%5 == 0:
            print(f'{task}: prepared through {year}, {time.time()-start:.1f}s',flush=True)
    pd.DataFrame(audits).to_csv(fp.OUT/f'{task}_shared_training_samples.csv',index=False)
    return examples,graphs,samples


def fit_neural_all(kind,subset,graphs,seed,window,epochs=50):
    """Train on every nonempty year, including years containing only negatives."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    years = [year for year,s in sorted(subset.items()) if len(s['y'])]
    scaler = StandardScaler().fit(np.vstack([subset[y]['x'] for y in years]))
    model = tr.PairPredictor(kind,32)
    batches = {y:(subset[y]['pairs'],torch.tensor(scaler.transform(subset[y]['x']),dtype=torch.float32),
                   torch.from_numpy(subset[y]['y'])) for y in years}
    optimizer = torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.001)
    losses,gradient = [],0.
    for epoch in range(epochs):
        model.train(); total=count=0
        for year in rng.permutation(years):
            pairs,x,y = batches[year]
            optimizer.zero_grad()
            h = model.encode(graphs[year][-window:]) if model.uses_history else None
            loss = F.binary_cross_entropy_with_logits(model.raw(h,pairs,x),y)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite neural training loss')
            loss.backward()
            if model.uses_history and epoch==1:
                gradient += sum(p.grad.abs().sum().item() for p in model.encoder.parameters() if p.grad is not None)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step();total += loss.item()*len(y);count += len(y)
        losses.append(total/count)
    if model.uses_history and epochs>1 and gradient<=0:
        raise RuntimeError('Graph encoder received no gradients')
    return dict(model=model.eval(),mean=scaler.mean_,scale=scaler.scale_,losses=losses,
        hidden=32,kind=kind,window=window,seed=seed,encoder_gradient=gradient,
        training_rows=sum(len(subset[y]['y']) for y in years),training_years=years)


def fit(kind,subset,graphs,seed,window,c,checkpoint,epochs):
    if kind == 'logistic':
        if checkpoint.exists():
            with checkpoint.open('rb') as f:
                return dict(kind=kind,window=0,baseline=pickle.load(f))
        rows = [v for v in subset.values() if len(v['y'])]
        model = make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,random_state=seed))
        model.fit(np.vstack([v['x'] for v in rows]),np.concatenate([v['y'] for v in rows]))
        with checkpoint.open('wb') as f:
            pickle.dump(model,f)
        fp.atomic_json(checkpoint.with_suffix('.training.json'),dict(
            rows=sum(len(s['y']) for s in subset.values()),years=[y for y,s in sorted(subset.items()) if len(s['y'])]))
        return dict(kind=kind,window=0,baseline=model)
    if checkpoint.exists():
        return tr.load_neural(checkpoint)
    start = time.time()
    entry = fit_neural_all(kind,subset,graphs,seed,window,epochs=epochs)
    tr.save_neural(entry,checkpoint)
    fp.atomic_json(checkpoint.with_suffix('.training.json'),dict(rows=entry['training_rows'],years=entry['training_years']))
    print(f'Fitted {checkpoint.name}: {time.time()-start:.1f}s, loss {entry["losses"][-1]:.5f}',flush=True)
    return entry


def score_batch(entry,e,keys,h):
    x = pair_features(e,keys)
    if entry['kind'] == 'logistic':
        values = entry['baseline'].decision_function(x)
    else:
        scaled = torch.tensor((x-entry['mean'])/entry['scale'],dtype=torch.float32)
        values = entry['model'].raw(h,pairs_tensor(e,keys),scaled).numpy()
    values = np.asarray(values,dtype=np.float64)
    if not np.isfinite(values).all():
        raise RuntimeError('Nonfinite full-population score')
    return values


@torch.no_grad()
def evaluate(entry,e,graphs,task,metadata,path,digest,threshold=None,batch_size=fp.BATCH_SIZE):
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['config_digest'] != digest:
            raise ValueError('Incompatible evaluation output')
        return saved
    started = time.time()
    model = entry.get('model')
    h = model.encode(graphs[-entry['window']:]) if model is not None and model.uses_history else None
    pos = fp.positives(e,task)
    ordinals = fp.candidate_ordinals(e,task,pos)
    positive_batches = set((ordinals//batch_size).tolist())
    positive_scores = np.empty(len(pos),dtype=np.float64)
    # Obtain each positive's score in exactly its canonical full-pass batch.
    for ib,keys in enumerate(fp.candidate_batches(e,task,batch_size)):
        if ib not in positive_batches:
            continue
        values = score_batch(entry,e,keys,h)
        take = np.flatnonzero(ordinals//batch_size == ib)
        positive_scores[take] = values[ordinals[take]%batch_size]
    levels = fp.score_levels(positive_scores,threshold)
    counts = np.zeros(len(levels),dtype=np.int64)
    total = predicted = 0
    score_digest,candidate_digest = hashlib.sha256(),hashlib.sha256()
    minimum,maximum = None,None
    positive_path = path.with_suffix('.positive_scores.csv')
    pd.DataFrame(dict(key=pos,score=positive_scores,
        company_a=[e['names'][k//e['n']] for k in pos],company_b=[e['names'][k%e['n']] for k in pos],
        case_ids=[';'.join(e['target_cases'][int(k)]) for k in pos])).to_csv(positive_path,index=False)
    prediction_path = path.with_suffix('.predicted_positive.parquet')
    writer = None
    schema = pa.schema([('key',pa.int64()),('company_a',pa.string()),('company_b',pa.string()),
                        ('score',pa.float64()),('observed',pa.bool_()),('case_ids',pa.string())])
    if threshold is not None:
        writer = pq.ParquetWriter(str(prediction_path)+'.tmp',schema)
    try:
        for ib,keys in enumerate(fp.candidate_batches(e,task,batch_size)):
            values = score_batch(entry,e,keys,h)
            if ib in positive_batches:
                take = np.flatnonzero(ordinals//batch_size == ib)
                if not np.array_equal(values[ordinals[take]%batch_size],positive_scores[take]):
                    raise RuntimeError('Positive prepass differs from canonical full-pass scores')
            counts += fp.count_at_levels(values,levels)
            total += len(keys)
            score_digest.update(values.tobytes()); candidate_digest.update(keys.tobytes())
            if len(values):
                minimum = float(values.min()) if minimum is None else min(minimum,float(values.min()))
                maximum = float(values.max()) if maximum is None else max(maximum,float(values.max()))
            if writer is not None:
                keep = values >= threshold
                chosen,ss = keys[keep],values[keep]
                predicted += len(chosen)
                if len(chosen):
                    table = pa.Table.from_pydict(dict(key=chosen,
                        company_a=[e['names'][k//e['n']] for k in chosen],
                        company_b=[e['names'][k%e['n']] for k in chosen],score=ss,
                        observed=np.isin(chosen,pos),
                        case_ids=[';'.join(e['target_cases'].get(int(k),[])) for k in chosen]),schema=schema)
                    writer.write_table(table)
            if (ib+1)%250 == 0:
                print(f'{path.stem}: scored {total:,}/{fp.candidate_count(e,task):,}; {time.time()-started:.1f}s',flush=True)
    finally:
        if writer is not None:
            writer.close()
    if total != fp.candidate_count(e,task):
        raise RuntimeError('Full population enumeration incomplete')
    curve = fp.ranking_curve(positive_scores,levels,counts,total)
    row = dict(**metadata,task=task,year=e['year'],candidates=total,positives=len(pos),
               average_precision=curve['average_precision'],prevalence=len(pos)/total if total else 0.,
               candidate_sha256=candidate_digest.hexdigest(),score_sha256=score_digest.hexdigest(),
               seconds=time.time()-started,minimum_score=minimum,maximum_score=maximum,
               all_observed_pairs=e['all_target_pairs'],known_positive_pairs=len(e['positive_all']))
    if threshold is None:
        decision = fp.best_threshold(curve)
        row.update(validation_threshold=decision['threshold'],validation_f1=decision['f1'],
                   validation_precision=decision['precision'],validation_recall=decision['recall'])
    else:
        ix = int(np.flatnonzero(levels == threshold)[0])
        if int(counts[ix]) != predicted:
            raise RuntimeError('Threshold count does not match exported predictions')
        row.update(threshold=float(threshold),**fp.confusion_metrics(
            int((positive_scores>=threshold).sum()),predicted,len(pos),total))
        os.replace(str(prediction_path)+'.tmp',prediction_path)
    result = dict(config_digest=digest,metrics=row,curve=curve)
    fp.atomic_json(path,result)
    print(f'Finished {path.stem}: {total:,} pairs; average precision {curve["average_precision"]:.6g}; '
          f'{time.time()-started:.1f}s',flush=True)
    return result


def select(validation):
    return max(validation,key=lambda r:(r['metrics']['average_precision'],
        -r['metrics']['window'],-r['metrics']['regularization']))


def config():
    source = fp.ROOT/'data/processed/cases_clean.parquet'
    files = [fp.ROOT/name for name in ['src/full_population.py','src/full_population_experiment.py',
        'src/temporal_residual.py','src/literature_winners.py','src/sector_pruning.py']]
    return dict(input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(fp.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        models=fp.NAMES,forecast_years=[2015,2020,2025],validation='preceding calendar year',
        development='targets1991 through forecastyear-2',final='targets1991 through forecastyear-1',
        seeds=[42,43,44],validation_seed=42,history_choices=[3,5],regularization_choices=[.001,.01,.1],
        epochs=50,hidden=32,learning_rate=.001,weight_decay=.001,dropout=.1,
        first_time_training='all known first-time positives; five uniform plus five historical hard negatives; no activity filter on uniform sampling',
        repeat_training='all historically linked pairs',
        first_time_evaluation='all historically known unordered pairs minus all historical links',
        repeat_evaluation='all historical links',batch_size=fp.BATCH_SIZE,
        primary='full-population average precision; select settings on validation average precision',
        threshold='validation maximum F1; ties higher threshold; frozen across final refits',
        score_context='positive prepass uses identical full-pass canonical batches; exact ties, no score bins',
        graph_nodes=['company','case','sector'],graph_relations=['company-case','case-sector'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task',choices=['first_time','repeat'],required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    fp.OUT.mkdir(parents=True,exist_ok=True)
    cfg = config(); digest = tr.digest_config(cfg)
    manifest = fp.OUT/f'manifest_{args.task}.json'
    if manifest.exists() and tr.digest_config(json.loads(manifest.read_text())) != digest:
        raise ValueError('Existing experiment has changed data/settings/source')
    fp.atomic_json(manifest,cfg)
    source_dir = fp.OUT/'sources'; source_dir.mkdir(exist_ok=True)
    for name in cfg['source_sha256']:
        shutil.copyfile(fp.ROOT/name,source_dir/name.split('/')[-1])
    data_file = fp.ROOT/'data/processed/cases_clean.parquet'
    cases = pd.read_parquet(data_file)
    begun = time.time()
    with threadpool_limits(limits=2):
        examples,graphs,samples = prepare(cases,args.task,cfg['seeds'],cfg['forecast_years'])
        for year in cfg['forecast_years']:
            f = fp.fold(year)
            folder = fp.OUT/f'{args.task}_{year}'; folder.mkdir(exist_ok=True)
            selections = {}
            for kind in fp.NAMES:
                choices = [(0,c) for c in cfg['regularization_choices']] if kind == 'logistic' else (
                    [(w,.01) for w in cfg['history_choices']] if kind == 'graph' else [(0,.01)])
                validation = []
                for window,c in choices:
                    stem = f'validation_{kind}_w{window}_c{c}'
                    checkpoint = folder/(stem+('.pkl' if kind == 'logistic' else '.pt'))
                    subset = {y:s for y,s in samples[42].items() if y<=f['development_last']}
                    entry = fit(kind,subset,graphs,42,window,c,checkpoint,cfg['epochs'])
                    row = dict(phase='validation',forecast_year=year,kind=kind,model=fp.NAMES[kind],seed=42,
                               window=window,regularization=c,trained_through=f['development_last'])
                    validation.append(evaluate(entry,examples[f['validation_year']],graphs[f['validation_year']],args.task,
                        row,folder/(stem+'.json'),digest))
                best = select(validation)
                selections[kind] = {k:best['metrics'][k] for k in ['window','regularization','validation_threshold','average_precision']}
            frozen = dict(config_digest=digest,fold=f,selections=selections,frozen_before_test=True)
            freeze_path = folder/'selection_frozen.json'
            if freeze_path.exists() and json.loads(freeze_path.read_text()) != frozen:
                raise ValueError('Previously frozen validation choices changed')
            fp.atomic_json(freeze_path,frozen)
            for seed in cfg['seeds']:
                subset = {y:s for y,s in samples[seed].items() if y<=f['final_last']}
                for kind,choice in selections.items():
                    window,c = int(choice['window']),choice['regularization']
                    stem = f'test_{kind}_seed{seed}'
                    checkpoint = folder/(stem+('.pkl' if kind == 'logistic' else '.pt'))
                    entry = fit(kind,subset,graphs,seed,window,c,checkpoint,cfg['epochs'])
                    row = dict(phase='test',forecast_year=year,kind=kind,model=fp.NAMES[kind],seed=seed,
                               window=window,regularization=c,trained_through=f['final_last'])
                    evaluate(entry,examples[year],graphs[year],args.task,row,folder/(stem+'.json'),digest,
                             threshold=choice['validation_threshold'])
    if hashlib.sha256(data_file.read_bytes()).hexdigest() != cfg['input_sha256']:
        raise RuntimeError('Input data changed')
    fp.atomic_json(fp.OUT/f'run_complete_{args.task}.json',dict(config_digest=digest,seconds=time.time()-begun))
    print(f'COMPLETE {args.task}: {time.time()-begun:.1f}s',flush=True)


if __name__ == '__main__':
    main()
