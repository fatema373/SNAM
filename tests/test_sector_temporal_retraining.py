"""The enriched temporal model must use only historical sector links."""
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]


class SectorTemporalTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / 'notebooks/sector_temporal_retraining.ipynb'
        self.assertTrue(path.exists(), 'Sector retraining notebook is not implemented')
        self.ns = {'ROOT': ROOT}
        for cell in json.loads(path.read_text())['cells']:
            if cell.get('metadata', {}).get('role') == 'definitions':
                exec(''.join(cell['source']), self.ns)
        self.cases = pd.DataFrame([
            ('old', 2018, ['A', 'B'], ['C.10.11'], '4064/89'),
            ('recent', 2019, ['B', 'C'], ['C.20.12'], '139/2004'),
            ('future', 2020, ['A', 'C', 'NEW'], ['K.64'], '139/2004'),
        ], columns=['case_id', 'year', 'companies', 'sectors', 'regulation'])
        self.cases['date'] = pd.to_datetime(self.cases.year.astype(str) + '-06-01')
        self.edges = self.cases[['case_id', 'year', 'companies']].explode('companies').rename(columns={'companies': 'company'})

    def target(self, cases=None):
        return self.ns['prepare_target'](self.cases if cases is None else cases, self.edges, 2020, 2)

    def test_cutoff_hierarchy_and_cumulative_sector_profiles(self):
        a = self.target()
        changed = self.cases.copy(deep=True)
        changed.at[2, 'sectors'] = ['A.01.11']
        b = self.target(changed)
        graph = a['graphs'][-1]
        self.assertIn('C.10.11', graph['sector_names'])  # Old history remains in sector profiles.
        self.assertNotIn('K.64', graph['sector_names'])
        self.assertGreater(graph['sector_hierarchy']._nnz(), 0)
        self.assertGreater(graph['sector_to_company']._nnz(), 0)
        self.assertEqual(graph['sector_names'], b['graphs'][-1]['sector_names'])
        for name in ['sector_to_company', 'sector_hierarchy']:
            self.assertTrue(torch.equal(graph[name].to_dense(), b['graphs'][-1][name].to_dense()))
        # B's two sector observations share ancestor C, counted once per case.
        ci = graph['sector_names'].index('C')
        self.assertEqual(graph['profile_counts'].toarray()[1, ci], 2)

    def test_previous_architecture_control_matches_original_graph_encoding(self):
        e = self.target()
        original = [self.ns['base_annual_graph'](self.cases, self.edges, year,
                    e['snapshot']['names'], {}) for year in [2018, 2019]]
        torch.manual_seed(42)
        model = self.ns['GraphPairModel']('shared', True, 16).eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(model.encode(e['graphs']), model.encode(original), atol=1e-6))

    def test_new_relations_receive_gradients_and_pair_scores_are_symmetric(self):
        torch.manual_seed(42)
        model = self.ns['GraphPairModel']('enriched', True, 16).eval()
        e = self.target()
        h = model.encode(e['graphs'])
        pairs = torch.tensor([[0, 1], [0, 2]])
        x = torch.ones(2, 11)
        scores = model.score(h, pairs, x)
        self.assertTrue(torch.equal(scores, model.score(h, pairs.flip(1), x)))
        scores.sum().backward()
        for layer in [model.hierarchy_message, model.profile_message, model.gru]:
            grads = [p.grad for p in layer.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)
        altered = self.target()
        for graph in altered['graphs']:
            graph['sector_to_company'] = graph['sector_to_company'] * 0
        with torch.no_grad():
            self.assertFalse(torch.allclose(h, model.encode(altered['graphs'])))


if __name__ == '__main__':
    unittest.main()
