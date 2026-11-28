"""Exhaustive pair populations and exact, bounded-memory ranking metrics."""
from pathlib import Path
import json
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/analysis/full_population'
BATCH_SIZE = 131072
NAMES = dict(logistic='Logistic Regression', feature='Feature-only Neural Network',
             graph='Temporal Graph Neural Network with pair features')


def fold(year):
    return dict(test_year=year, validation_year=year-1, development_last=year-2, final_last=year-1)


def candidate_count(e, task):
    if task == 'repeat':
        return len(e['linked'])
    if task != 'first_time':
        raise ValueError(task)
    return e['n']*(e['n']-1)//2-len(e['linked'])


def positives(e, task):
    if task == 'first_time':
        return np.array(sorted(e['positive_first']), dtype=np.int64)
    if task == 'repeat':
        return np.intersect1d(np.array(sorted(e['positive_all']), dtype=np.int64), e['linked'], assume_unique=True)
    raise ValueError(task)


def candidate_batches(e, task, batch_size=BATCH_SIZE):
    """Canonical sorted enumeration; includes inactive known companies."""
    if task == 'repeat':
        for start in range(0, len(e['linked']), batch_size):
            yield e['linked'][start:start+batch_size]
        return
    if task != 'first_time':
        raise ValueError(task)
    n, linked = e['n'], e['linked']
    parts, size = [], 0
    for a in range(n-1):
        keys = a*n + np.arange(a+1,n,dtype=np.int64)
        left, right = np.searchsorted(linked, [a*n,(a+1)*n])
        if right > left:
            mask = np.ones(len(keys),dtype=bool)
            mask[linked[left:right] - a*n - a - 1] = False
            keys = keys[mask]
        offset = 0
        while offset < len(keys):
            take = min(batch_size-size,len(keys)-offset)
            parts.append(keys[offset:offset+take]); size += take; offset += take
            if size == batch_size:
                yield np.concatenate(parts)
                parts, size = [], 0
    if size:
        yield np.concatenate(parts)


def candidate_ordinals(e, task, keys):
    if task == 'repeat':
        return np.searchsorted(e['linked'],keys)
    a, b = keys//e['n'], keys%e['n']
    return a*(2*e['n']-a-1)//2 + (b-a-1) - np.searchsorted(e['linked'],keys,side='left')


def training_sample(e, task, hard, seed):
    if task == 'repeat':
        keys = e['linked'].copy()
        y = np.isin(keys, positives(e,task)).astype(np.float32)
        return keys,y,dict(positives=int(y.sum()),negatives=int((y==0).sum()),hard_negatives=0)
    pos = positives(e,task)
    forbidden = np.union1d(e['linked'],pos)
    population = candidate_count(e,task)-len(pos)
    wanted = min(10*len(pos),population)
    rng = np.random.default_rng(seed)
    if candidate_count(e,task) <= 100000:
        chunks = list(candidate_batches(e,task))
        pool = np.concatenate(chunks) if chunks else np.empty(0,dtype=np.int64)
        negative = pool[~np.isin(pool,pos)]
        uniform = rng.choice(negative,size=min(5*len(pos),wanted),replace=False)
    else:
        found = set()
        target = min(5*len(pos),wanted)
        while len(found) < target:
            ab = rng.integers(e['n'],size=(max(1024,4*(target-len(found))),2))
            ab.sort(axis=1); ab = ab[ab[:,0]!=ab[:,1]]
            proposed = ab[:,0]*e['n']+ab[:,1]
            proposed = proposed[~np.isin(proposed,forbidden)]
            for key in proposed:
                found.add(int(key))
                if len(found) == target:
                    break
        uniform = np.array(sorted(found),dtype=np.int64)
    hard = hard[~np.isin(hard,np.r_[forbidden,uniform])]
    difficult = rng.choice(hard,size=min(5*len(pos),len(hard),wanted-len(uniform)),replace=False)
    negative = set(np.r_[uniform,difficult].tolist())
    if candidate_count(e,task) <= 100000:
        available = pool[~np.isin(pool,np.r_[forbidden,np.array(sorted(negative),dtype=np.int64)])]
        extra = rng.choice(available,size=wanted-len(negative),replace=False)
        negative.update(extra.tolist())
    else:
        while len(negative) < wanted:
            ab = rng.integers(e['n'],size=(max(1024,4*(wanted-len(negative))),2))
            ab.sort(axis=1); ab = ab[ab[:,0]!=ab[:,1]]
            proposed = ab[:,0]*e['n']+ab[:,1]
            proposed = proposed[~np.isin(proposed,forbidden)]
            for key in proposed:
                negative.add(int(key))
                if len(negative) == wanted:
                    break
    keys = np.r_[pos,np.array(sorted(negative),dtype=np.int64)]
    return keys,np.r_[np.ones(len(pos)),np.zeros(len(negative))].astype(np.float32),dict(
        positives=len(pos),negatives=len(negative),hard_negatives=len(difficult))


def score_levels(positive_scores, threshold=None):
    values = np.asarray(positive_scores,dtype=np.float64)
    if threshold is not None:
        values = np.r_[values,float(threshold)]
    return np.unique(values)[::-1].copy()


def count_at_levels(scores, levels):
    ordered = np.sort(np.asarray(scores,dtype=np.float64))
    return len(ordered)-np.searchsorted(ordered,levels,side='left')


def confusion_metrics(true_positive,predicted_positive,positive,total):
    tp, predicted, p, n = map(int,[true_positive,predicted_positive,positive,total])
    fp, fn = predicted-tp,p-tp
    if min(tp,fp,fn,n-p-fp) < 0:
        raise ValueError('Inconsistent confusion counts')
    precision = tp/predicted if predicted else 0.
    recall = tp/p if p else 0.
    return dict(true_positive=tp,false_positive=fp,false_negative=fn,true_negative=n-p-fp,
                predicted_positive=predicted,precision=precision,recall=recall,
                f1=2*tp/(predicted+p) if predicted+p else 0.)


def ranking_curve(positive_scores, levels, predicted_counts, total):
    positive_scores = np.asarray(positive_scores,dtype=np.float64)
    levels = np.asarray(levels,dtype=np.float64)
    counts = np.asarray(predicted_counts,dtype=np.int64)
    tp = count_at_levels(positive_scores,levels)
    if (counts<tp).any() or (counts>total).any() or (np.diff(counts)<0).any():
        raise ValueError('Population rank counts are inconsistent')
    precision = np.divide(tp,counts,out=np.zeros(len(tp),dtype=float),where=counts>0)
    recall = tp/len(positive_scores) if len(positive_scores) else np.zeros(len(tp))
    delta = np.diff(np.r_[0,recall])
    ap = float(np.dot(precision,delta))
    f1 = np.divide(2*tp,counts+len(positive_scores),out=np.zeros(len(tp),dtype=float),where=counts+len(positive_scores)>0)
    return dict(average_precision=ap,total=int(total),positives=len(positive_scores),
                levels=levels.tolist(),predicted_counts=counts.tolist(),true_positive=tp.tolist(),
                precision=precision.tolist(),recall=recall.tolist(),f1=f1.tolist())


def best_threshold(curve):
    if not curve['levels']:
        raise ValueError('A validation threshold requires positive labels')
    best = int(np.argmax(curve['f1']))
    return dict(threshold=curve['levels'][best],f1=curve['f1'][best],
                precision=curve['precision'][best],recall=curve['recall'][best])


def atomic_json(path,value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False))
    os.replace(temporary,path)
