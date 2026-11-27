"""Fit, select, and evaluate the controlled temporal graph comparison."""
import hashlib
import json
import pickle
import shutil
import time
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from src import temporal_residual as tr
from src.literature_winners import make_example, pair_features, pairs_tensor
from src.sector_pruning import keep_top


def select_validation(metrics):
    if (metrics.phase != 'validation').any():
        raise ValueError('Selection may only read validation results')
    pooled = metrics.groupby(['kind', 'window', 'alpha']).agg(
        hits100=('hits100', 'sum'), hits1000=('hits1000', 'sum')).reset_index()
    return pooled.sort_values(['hits100', 'hits1000', 'alpha', 'window'],
                              ascending=[False, False, True, True]).groupby('kind', sort=False).head(1)


def prepare(cases, seeds):
    examples, graphs, pools = {}, {}, {}
    samples = {seed: {} for seed in seeds}
    sampling = []
    start = time.time()
    for year in range(1991, 2026):
        e = make_example(cases, year)
        examples[year] = e
        graphs[year] = tr.graph_sequence(cases, e['names'], year, 5)
        pool = tr.first_time_pool(e)
        if year >= 2020:
            pools[year] = pool
        if year <= 2022:
            hard = tr.hard_candidates(cases, e, pool)
            for seed in seeds:
                keys, y, audit = tr.sample_pairs(e, hard, seed * 10_000 + year, pool)
                samples[seed][year] = dict(keys=keys, pairs=pairs_tensor(e, keys),
                                          x=pair_features(e, keys), y=y)
                sample_hash = hashlib.sha256(keys.tobytes() + y.tobytes()).hexdigest()
                sampling.append(dict(year=year, seed=seed, sample_sha256=sample_hash, **audit))
        if year % 5 == 0 or year == 2025:
            print(f'Prepared histories through {year}, {time.time()-start:.1f}s', flush=True)
    pd.DataFrame(sampling).to_csv(tr.OUT / 'shared_training_samples.csv', index=False)
    return examples, graphs, pools, samples


@torch.no_grad()
def evaluate(entry, baseline, e, graphs, pool, phase, seed, alphas, digest):
    kind, window = entry['kind'], entry['window']
    tops = {a: (np.array([], dtype=np.int64), np.array([], dtype=float)) for a in alphas}
    model = entry.get('model')
    h = model.encode(graphs[-window:]) if model is not None and model.uses_history else None
    started = time.time()
    for start in range(0, len(pool), 65536):
        keys = pool[start:start + 65536]
        x = pair_features(e, keys)
        base = baseline.decision_function(x)
        if kind == 'logistic':
            raw = base
        else:
            scaled = torch.tensor((x - entry['mean']) / entry['scale'], dtype=torch.float32)
            raw = model.raw(h, pairs_tensor(e, keys), scaled).numpy().astype(float)
        for alpha in alphas:
            score = base + alpha * raw if model is not None and model.correction else raw
            if not np.isfinite(score).all():
                raise RuntimeError('Nonfinite evaluation score')
            kk, ss = keep_top(keys, score, 1000)
            tops[alpha] = keep_top(np.r_[tops[alpha][0], kk], np.r_[tops[alpha][1], ss], 1000)
    positive = np.array(sorted(e['positive_first']), dtype=np.int64)
    retained = int(np.isin(pool, positive).sum())
    for alpha, (keys, scores) in tops.items():
        hit = np.isin(keys, positive)
        row = dict(phase=phase, seed=seed, year=e['year'], kind=kind, model=tr.NAMES[kind],
                   window=window, alpha=float(alpha), scored_candidates=len(pool), positives=len(positive),
                   positives_in_scope=retained, full_candidates=e['n']*(e['n']-1)//2-len(e['linked']))
        for k in [100, 500, 1000]:
            hits = int(hit[:k].sum())
            row.update({f'hits{k}': hits, f'precision{k}': hits / min(k, len(pool)) if len(pool) else 0.,
                        f'recall{k}': hits / len(positive) if len(positive) else 0.})
        predictions = []
        for rank, (key, score, observed) in enumerate(zip(keys[:100], scores[:100], hit[:100]), 1):
            predictions.append(dict(phase=phase, seed=seed, year=e['year'], kind=kind, model=tr.NAMES[kind],
                window=window, alpha=float(alpha), rank=rank, company_a=e['names'][key//e['n']],
                company_b=e['names'][key%e['n']], score=float(score), observed=bool(observed),
                case_ids=';'.join(e['target_cases'].get(int(key), []))))
        path = bundle_path(phase, kind, seed, window, alpha, e['year'])
        tr.save_bundle(path, dict(config_digest=digest, metrics=[row], predictions=predictions))
    result = {a: sum(int(k) in e['positive_first'] for k in top[0][:100]) for a, top in tops.items()}
    print(f'{phase} {e["year"]} seed{seed} {kind} window{window}: {result}; {time.time()-started:.1f}s', flush=True)


def bundle_path(phase, kind, seed, window, alpha, year):
    return tr.OUT / 'bundles' / f'{phase}_{kind}_{seed}_w{window}_a{alpha}_{year}.json'


def collect(digest):
    metrics, predictions = [], []
    for path in sorted((tr.OUT / 'bundles').glob('*.json')):
        bundle = tr.load_bundle(path, digest)
        metrics += bundle['metrics']; predictions += bundle['predictions']
    mm, pp = pd.DataFrame(metrics), pd.DataFrame(predictions)
    mm.to_csv(tr.OUT / 'metrics.csv', index=False)
    pp.to_csv(tr.OUT / 'top100_predictions.csv', index=False)
    return mm, pp


def fit_baseline(samples, last_year):
    selected = [s for year, s in sorted(samples.items()) if year <= last_year and len(s['y'])]
    return tr.logistic_fit(np.vstack([s['x'] for s in selected]), np.concatenate([s['y'] for s in selected]))


def main():
    torch.set_num_threads(2)
    tr.OUT.mkdir(parents=True, exist_ok=True)
    (tr.OUT / 'bundles').mkdir(exist_ok=True)
    source = tr.ROOT / 'data/processed/cases_clean.parquet'
    paths = [tr.ROOT / f for f in ['src/temporal_residual.py', 'src/temporal_residual_experiment.py',
                                  'src/literature_winners.py', 'src/sector_pruning.py']]
    config = dict(input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  source_sha256={str(p.relative_to(tr.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                  task='First-time co-participation among historically known companies', models=tr.NAMES,
                  training_first_year=1991, development_last_year=2019, final_last_year=2022,
                  validation=[2020, 2021, 2022], test=[2023, 2024, 2025], seeds=[42, 43, 44],
                  hidden=32, epochs=50, history_choices=[3, 5], correction_weights=[0., .25, .5, 1.],
                  negative_sample='five uniform plus five harder negatives per retained positive; uniform fallback',
                  learning_rate=.001, weight_decay=.001, correction_penalty=.01,
                  candidate_pool='All three-year-active pairs, excluding all historically linked pairs',
                  pair_features=11, limitations=['Test years previously reused: exploratory findings.',
                  'No independent company industries or future unseen-company prediction.',
                  'Annual frozen-origin snapshots; not a reproduction of continuous-time event models.'])
    digest = tr.digest_config(config)
    manifest = tr.OUT / 'manifest.json'
    if manifest.exists() and tr.digest_config(json.loads(manifest.read_text())) != digest:
        raise ValueError('Existing output uses different data, source or settings; use another output directory')
    manifest.write_text(json.dumps(config, indent=2))
    (tr.OUT / 'sources').mkdir(exist_ok=True)
    for path in paths:
        shutil.copyfile(path, tr.OUT / 'sources' / path.name)
    started = time.time()
    cases = pd.read_parquet(source)
    with threadpool_limits(limits=2):
        examples, graphs, pools, samples = prepare(cases, config['seeds'])
        offsets = {}
        for seed in config['seeds']:
            offsets[seed], audit = tr.prequential_offsets(samples[seed])
            pd.DataFrame(audit).to_csv(tr.OUT / f'prequential_audit_seed{seed}.csv', index=False)
        for phase in ['validation', 'test']:
            years = config[phase]
            last_year = config['development_last_year'] if phase == 'validation' else config['final_last_year']
            if phase == 'test':
                metrics, _ = collect(digest)
                selected = select_validation(metrics[metrics.phase == 'validation'])
                selected.to_csv(tr.OUT / 'validation_selection.csv', index=False)
                frozen = dict(config_digest=digest, selected=selected.to_dict('records'), frozen_before_test=True)
                frozen_path = tr.OUT / 'selection_frozen.json'
                if frozen_path.exists() and json.loads(frozen_path.read_text()) != frozen:
                    raise ValueError('Frozen validation selections changed')
                frozen_path.write_text(json.dumps(frozen, indent=2))
                chosen = selected.set_index('kind').to_dict('index')
            for seed in ([42] if phase == 'validation' else config['seeds']):
                baseline = fit_baseline(samples[seed], last_year)
                with (tr.OUT / f'baseline_{phase}_seed{seed}.pkl').open('wb') as f:
                    pickle.dump(baseline, f)
                subset = {y:s for y, s in samples[seed].items() if y <= last_year}
                for kind in tr.NAMES:
                    histories = ([3, 5] if kind in ['graph', 'graph_correction', 'node_correction'] else [0]) if phase == 'validation' else [int(chosen[kind]['window'])]
                    alphas = ([0., .25, .5, 1.] if kind.endswith('_correction') else [1.]) if phase == 'validation' else [float(chosen[kind]['alpha'])]
                    for window in histories:
                        pending = [year for year in years if not all(bundle_path(phase, kind, seed, window, alpha, year).exists() for alpha in alphas)]
                        if not pending:
                            continue
                        if kind == 'logistic':
                            entry = dict(kind=kind, window=0)
                        else:
                            checkpoint = tr.OUT / f'{kind}_{phase}_seed{seed}_w{window}.pt'
                            if checkpoint.exists():
                                entry = tr.load_neural(checkpoint)
                            else:
                                fitted = time.time()
                                entry = tr.fit_neural(kind, subset, graphs, offsets[seed], seed, window=window,
                                                      epochs=config['epochs'], hidden=config['hidden'])
                                tr.save_neural(entry, checkpoint)
                                print(f'Fitted {phase} {kind} seed{seed} window{window}: '
                                      f'{time.time()-fitted:.1f}s, loss {entry["losses"][-1]:.4f}', flush=True)
                        for year in pending:
                            evaluate(entry, baseline, examples[year], graphs[year], pools[year], phase, seed, alphas, digest)
                        collect(digest)
        metrics, predictions = collect(digest)
    if hashlib.sha256(source.read_bytes()).hexdigest() != config['input_sha256']:
        raise RuntimeError('Input changed during training')
    (tr.OUT / 'run_complete.json').write_text(json.dumps(dict(config_digest=digest, seconds=time.time()-started,
        metric_rows=len(metrics), prediction_rows=len(predictions)), indent=2))
    print(metrics[metrics.phase == 'test'].groupby(['kind', 'seed']).hits100.sum().to_string(), flush=True)


if __name__ == '__main__':
    main()
