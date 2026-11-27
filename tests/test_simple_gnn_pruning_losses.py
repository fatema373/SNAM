"""Catch loss-weight, temporal-leakage and filtered-population regressions."""
import importlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch


class SimplePrunedLossTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / 'src/simple_gnn_pruning_losses.py'
        self.assertTrue(path.exists(), 'The simple GNN pruning/loss experiment is missing')
        self.m = importlib.import_module('src.simple_gnn_pruning_losses')
        self.cases = pd.DataFrame([
            ('old', '2018-05-01', ['A', 'B'], ['K.64'], 'R'),
            ('a', '2019-01-01', ['A'], ['C.10.11'], 'R'),
            ('b', '2019-02-01', ['B'], ['C.10.12'], 'R'),
            ('c', '2019-03-01', ['C'], ['C.20.11'], 'R'),
            ('d', '2019-04-01', ['D'], [], 'R'),
            ('hit', '2020-01-01', ['A', 'B'], ['FUTURE'], 'FUTURE'),
            ('miss', '2020-02-01', ['A', 'C', 'NEW'], ['FUTURE'], 'FUTURE'),
        ], columns=['case_id', 'date', 'companies', 'sectors', 'regulation'])
        self.cases['date'] = pd.to_datetime(self.cases.date)
        self.cases['year'] = self.cases.date.dt.year
        self.helpers = self.m.load_simple_helpers()

    def test_losses_match_hand_values_and_extreme_logits_have_finite_gradients(self):
        for name, expected in [('bce', math.log(2)), ('weighted_bce', 3*math.log(2)),
                               ('focal', .25*math.log(2))]:
            logits = torch.zeros(2, requires_grad=True)
            loss = self.m.binary_loss(logits, torch.tensor([1., 0.]), name)
            self.assertAlmostEqual(loss.item(), expected, places=6)
            loss.backward()
            self.assertLess(logits.grad[0].item(), 0)
            self.assertGreater(logits.grad[1].item(), 0)
            extreme = torch.tensor([-1000., 1000.], requires_grad=True)
            value = self.m.binary_loss(extreme, torch.tensor([1., 0.]), name)
            value.backward()
            self.assertTrue(torch.isfinite(value) and torch.isfinite(extreme.grad).all())
        with self.assertRaises(ValueError):
            self.m.binary_loss(torch.zeros(1), torch.zeros(1), 'typo')

    def test_graphs_and_pruning_use_only_lookback_and_ignore_target_metadata(self):
        e = self.m.prepare_example(self.cases, 2020, 1, self.helpers)
        self.assertEqual(e['names'], ['A', 'B', 'C', 'D'])
        self.assertEqual(e['graph_years'], [2019])
        self.assertEqual(e['positives'], {1, 2})
        self.assertEqual(e['previous'], {1})
        changed = self.cases.copy(deep=True)
        changed.at[0, 'sectors'] = ['A.01']
        changed.at[5, 'sectors'] = ['A.01']
        changed.at[6, 'companies'] = ['B', 'D', 'NEW']
        other = self.m.prepare_example(changed, 2020, 1, self.helpers)
        for (a, x), (b, y) in zip(e['graphs'], other['graphs']):
            self.assertTrue(torch.equal(a.to_dense(), b.to_dense()))
            self.assertTrue(torch.equal(x, y))
        np.testing.assert_array_equal(e['profile']['bits']['division'], other['profile']['bits']['division'])
        self.assertEqual(self.m.prepare_example(self.cases, 2020, 10, self.helpers)['graph_years'], [2018, 2019])

    def test_sampling_is_unique_filtered_and_keeps_all_retained_positives(self):
        e = self.m.prepare_example(self.cases, 2020, 1, self.helpers)
        keys, labels = self.m.sample_filtered(e, seed=42)
        self.assertEqual(keys.tolist(), [1, 3, 7, 11])
        self.assertEqual(labels.tolist(), [1., 0., 0., 0.])
        x, y = self.m.sample_filtered(e, seed=42)
        np.testing.assert_array_equal(keys, x)
        np.testing.assert_array_equal(labels, y)
        e['positives'] = {2}  # All positives excluded: no negative-only optimization.
        self.assertEqual(len(self.m.sample_filtered(e)[0]), 0)

    def test_full_evaluation_counts_pruned_positives_as_misses_and_breaks_ties(self):
        e = self.m.prepare_example(self.cases, 2020, 1, self.helpers)
        model = self.helpers['TemporalGraphModel']()
        for p in model.parameters():
            torch.nn.init.zeros_(p)
        rows, predictions = self.m.evaluate_models(e, {'bce': model}, 'fixture')
        row = rows[0]
        self.assertEqual(row['full_candidates'], 6)
        self.assertEqual(row['candidates'], 4)
        self.assertEqual(row['positives'], 2)
        self.assertEqual(row['retained_positives'], 1)
        self.assertEqual(row['hits100'], 1)
        self.assertEqual(row['first_hits100'], 0)
        self.assertEqual(row['precision100'], .25)
        self.assertEqual(row['recall100'], .5)
        self.assertEqual([(p['company_a'], p['company_b']) for p in predictions],
                         [('A', 'B'), ('A', 'D'), ('B', 'D'), ('C', 'D')])

    def test_matched_initialization_graph_learning_and_saved_model_roundtrip(self):
        torch.set_num_threads(2)
        e = self.m.prepare_example(self.cases, 2020, 1, self.helpers)
        keys, labels = self.m.sample_filtered(e)
        with TemporaryDirectory() as tmp:
            entries = [self.m.fit_model([(e, keys, labels)], self.helpers, 2020, 1, loss,
                                       Path(tmp), epochs=2) for loss in ['bce', 'weighted_bce', 'focal']]
            self.assertEqual(len({v['initial_sha256'] for v in entries}), 1)
            self.assertEqual(len({v['samples_sha256'] for v in entries}), 1)
            for entry in entries:
                self.assertGreater(entry['graph_gradient_l1'], 0)
                self.assertGreater(entry['parameter_change_l1'], 0)
                loaded = self.m.load_model(entry['checkpoint'], self.helpers)
                pairs = torch.tensor([[0, 1], [0, 2]])
                a = entry['model'].score(entry['model'].encode(e['graphs'], 4), pairs)
                b = loaded.score(loaded.encode(e['graphs'], 4), pairs)
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                reverse = loaded.score(loaded.encode(e['graphs'], 4), pairs.flip(1))
                torch.testing.assert_close(b, reverse, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                self.m.fit_model([(e, keys, labels)], self.helpers, 2019, 1, 'bce', Path(tmp))


if __name__ == '__main__':
    unittest.main()
