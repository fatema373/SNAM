"""Score the project's literature models (GCN with historical text, patched Dynamic Graph Transformer) and classical
heuristics on the same fixed benchmark sets as v4. Models are retrained with literature_winners.fit_model unchanged,
using training targets through forecast-1 only."""
import sys, time, tempfile, pathlib
import numpy as np, pandas as pd, torch
from src import literature_winners as lw, full_population as fp, v2_features as vf, v3_experiment as ve
from src.v2_experiment import OUT
from src.v4_experiment import benchmark, benchmark_sets

def main(seeds):
    cases = pd.read_parquet(fp.ROOT / 'data/processed/cases_clean.parquet')
    examples, extras, store = ve.load_all()
    tmp = pathlib.Path(tempfile.mkdtemp())
    rows = []
    for Y in (2015, 2020, 2025):
        e, v = examples[Y], extras[Y]; n = e['n']
        sets = benchmark_sets(cases, e, Y)
        heur = {'Common neighbours': 8, 'Adamic-Adar': 14, 'Resource Allocation': 15}
        for name, col in heur.items():
            f = lambda K, col=col: vf.features(e, v, K)[:, col] + 1e-9 * vf.features(e, v, K)[:, 1]
            rows.append(dict(year=Y, seed=0, model=name, **benchmark(f, sets)))
        rows.append(dict(year=Y, seed=0, model='Preferential Attachment',
                         **benchmark(lambda K: np.log1p(e['degree'][K // n]) + np.log1p(e['degree'][K % n]), sets)))
        for seed in seeds:
            for kind, label in (('graph', 'Graph Convolutional Network with historical text'),
                                ('transformer', 'Dynamic Graph Transformer (patched)')):
                t = time.time()
                model = lw.fit_model(kind, examples, seed, Y - 1, destination=tmp)
                model.eval()
                with torch.no_grad():
                    if kind == 'graph':
                        emb = model.encode(e)
                        f = lambda K: model.score(emb, lw.pairs_tensor(e, K)).numpy()
                    else:
                        f = lambda K: np.concatenate([model(e, lw.pairs_tensor(e, K[i:i + 8192])).numpy()
                                                      for i in range(0, len(K), 8192)])
                    bm = benchmark(f, sets)
                rows.append(dict(year=Y, seed=seed, model=label, **bm))
                print(Y, seed, label, {k: round(x, 3) for k, x in bm.items()}, f'{time.time() - t:.0f}s', flush=True)
                pd.DataFrame(rows).to_csv(OUT / 'first_time_literature_models_benchmark.csv', index=False)
    pd.DataFrame(rows).to_csv(OUT / 'first_time_literature_models_benchmark.csv', index=False)
    print('COMPLETE literature benchmark')

if __name__ == '__main__':
    torch.set_num_threads(1)
    main([int(s) for s in sys.argv[1:]] or [42, 43, 44])
