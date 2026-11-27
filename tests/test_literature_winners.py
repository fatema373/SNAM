import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src import literature_winners as lw


class LiteratureWinnersTests(unittest.TestCase):
    def test_resume_rejects_changed_data_or_model_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'manifest.json'
            config = dict(input_sha256='original', sequence=32, seeds=[42])
            lw.write_manifest_safely(path, config)
            lw.write_manifest_safely(path, dict(config, seeds=[42, 43]))
            self.assertEqual(json.loads(path.read_text())['seeds'], [42, 43])
            for changed in [dict(config, input_sha256='changed'), dict(config, sequence=16)]:
                with self.assertRaises(ValueError):
                    lw.write_manifest_safely(path, changed)
            self.assertEqual(json.loads(path.read_text())['input_sha256'], 'original')

    def test_interrupted_result_pair_is_recomputed_on_resume(self):
        rows = [dict(phase='test', seed=42, kind='graph', year=2025,
                     task=task, scored_candidates=2) for task in ['any_pair', 'first_time']]
        predictions = [dict(phase='test', seed=42, kind='graph', year=2025,
                            task=task, rank=rank) for task in ['any_pair', 'first_time'] for rank in [1, 2]]
        good, pred = lw.complete_results_only(rows, predictions)
        self.assertEqual((len(good), len(pred)), (2, 4))
        partial, pred = lw.complete_results_only(rows, predictions[:-1])
        self.assertEqual((partial, pred), ([], []))

    def cases(self):
        rows = [('old', '2017-06-01', ['A', 'B'], ['Manufacture of food']),
                ('recent', '2019-06-01', ['B', 'C'], ['Banking services']),
                ('future', '2020-01-01', ['A', 'C', 'NEW'], ['Future only words'])]
        df = pd.DataFrame(rows, columns=['case_id', 'date', 'companies', 'sector_labels_raw'])
        df['date'] = pd.to_datetime(df.date)
        df['year'] = df.date.dt.year
        return df

    def test_future_data_cannot_change_history_or_vocabulary(self):
        cases = self.cases()
        e = lw.make_example(cases, 2020)
        changed = cases.copy(deep=True)
        changed.at[2, 'sector_labels_raw'] = ['Totally different information']
        changed.at[2, 'companies'] = ['NEW', 'C']
        other = lw.make_example(changed, 2020)
        self.assertEqual(e['names'], ['A', 'B', 'C'])
        for field in ['x', 'sequence', 'gaps', 'event_features']:
            self.assertTrue(torch.equal(e[field], other[field]), field)
        self.assertTrue(torch.equal(e['adj'].to_dense(), other['adj'].to_dense()))
        self.assertEqual(e['positive_first'], {2})  # A,C, with 3-node encoding.
        self.assertNotIn('NEW', e['names'])

    def test_scope_is_exact_and_negative_samples_are_valid(self):
        e = lw.make_example(self.cases(), 2020)
        pool = lw.candidate_keys(e)
        self.assertEqual(set(pool), {1, 2, 5})
        keys, y = lw.training_sample(e, seed=42, ratio=20)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(set(keys[y == 1]), e['positive_all'])
        self.assertFalse(set(keys[y == 0]) & e['positive_all'])
        self.assertTrue(set(keys) <= set(pool))
        # Removing the recent event makes C unseen and preserves an old repeat.
        old = lw.make_example(self.cases().iloc[[0]], 2025)
        self.assertEqual(set(lw.candidate_keys(old)), {1})

    def test_graph_model_is_symmetric_and_depends_on_edges(self):
        torch.manual_seed(42)
        e = lw.make_example(self.cases(), 2020)
        m = lw.TextGraphConvolution(e['x'].shape[1]).eval()
        pairs = torch.tensor([[0, 1], [0, 2]])
        scores = m(e, pairs)
        self.assertTrue(torch.allclose(scores, m(e, pairs.flip(1)), atol=1e-6))
        changed = dict(e, adj=torch.eye(3).to_sparse())
        self.assertFalse(torch.allclose(scores, m(changed, pairs)))
        scores.sum().backward()
        self.assertGreater(m.conv1.weight.grad.abs().sum().item(), 0)

    def test_transformer_patching_padding_symmetry_and_learning(self):
        torch.manual_seed(42)
        e = lw.make_example(self.cases(), 2020)
        m = lw.PatchedDynamicGraphTransformer(e['x'].shape[1]).eval()
        pairs = torch.tensor([[0, 1], [0, 2]])
        scores = m(e, pairs)
        self.assertTrue(torch.isfinite(scores).all())
        self.assertTrue(torch.allclose(scores, m(e, pairs.flip(1)), atol=1e-6))
        ids = torch.tensor([[0, 2, -1, -1]])
        other = torch.tensor([[2, 2, -1, -1]])
        counts = lw.cooccurrence_counts(ids, other)
        self.assertEqual(counts.tolist(), [[[1., 0.], [1., 2.], [0., 0.], [0., 0.]]])
        scores.sum().backward()
        for layer in [m.cooccurrence[0], m.project['node'], m.transformer.layers[0].self_attn]:
            grads = [p.grad for p in layer.parameters() if p.grad is not None]
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)
        empty = dict(e, sequence=torch.full_like(e['sequence'], -1))
        self.assertTrue(torch.isfinite(m(empty, pairs)).all())
        self.assertFalse(torch.allclose(scores, m(empty, pairs)))


if __name__ == '__main__':
    unittest.main()
