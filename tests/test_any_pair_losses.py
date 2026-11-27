import unittest

import numpy as np
import torch

from src.any_pair_loss_metrics import evaluate_scores
from src.any_pair_loss_trial import ranking_loss, training_keys


class AnyPairLossTests(unittest.TestCase):
    def test_ranking_objectives_reward_correct_order(self):
        positive = torch.tensor([-1., -2.])
        negative = torch.tensor([-4., -5.])
        for name in ('pairwise', 'average_precision'):
            with self.subTest(name=name):
                good = ranking_loss(name, positive, negative)
                bad = ranking_loss(name, negative, positive)
                self.assertLess(good.item(), bad.item())

    def test_mixed_training_preserves_both_kinds_of_positives(self):
        e = dict(n=5, linked=np.array([1, 7, 13]), positive_all={1, 2})
        keys, labels = training_keys(e, np.array([1, 1, 1, 0, 0]), 42, 'mixed')
        self.assertEqual(set(keys[labels == 1]), {1, 2})
        self.assertIn(13, set(keys[labels == 0]))
        self.assertEqual(len(keys), len(set(keys)))

    def test_combined_curve_and_frozen_threshold(self):
        e = dict(n=4, linked=np.array([1, 6]), positive_all={1, 3}, positive_first={3})
        scores = np.array([0., 2., 4., 1., 0., 0., 3., 0., 0., 0., 0., -1.])
        curves, rows = evaluate_scores(
            e, lambda keys: {'fit': scores[keys]}, {'fit': dict(any=3, first_time=3, repeat=3)},
            batch_size=2,
        )
        self.assertAlmostEqual(curves['fit']['any']['average_precision'], (1./3 + 2./4)/2)
        self.assertAlmostEqual(curves['fit']['first_time']['average_precision'], .5)
        self.assertAlmostEqual(curves['fit']['repeat']['average_precision'], .5)
        self.assertEqual(rows['fit']['any']['false_positive'], 2)
        self.assertEqual(rows['fit']['any']['false_negative'], 2)

    def test_joint_f1_policy_can_skip_a_group(self):
        from src.any_pair_loss_metrics import joint_f1_thresholds

        curves = {
            'first_time': dict(positives=2, levels=[-.2], predicted_counts=[100], true_positive=[2]),
            'repeat': dict(positives=2, levels=[-.5], predicted_counts=[2], true_positive=[2]),
        }
        choice = joint_f1_thresholds(curves)
        self.assertEqual(choice, dict(first_time=1., repeat=-.5))

    def test_compiled_tree_counts_split_tie_left(self):
        import shutil
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from src.any_pair_tree_scores import compile_trees

        if not (shutil.which('clang') or shutil.which('cc')):
            self.skipTest('No C compiler')
        node = dict(decision_type='<=', missing_type='None', split_feature=0,
                    threshold=1.25, left_child={'leaf_value': .125},
                    right_child={'leaf_value': -.125})
        spec = dict(num_tree_per_iteration=1, max_feature_idx=0,
                    tree_info=[{'tree_structure': node}])
        with TemporaryDirectory() as directory:
            predict = compile_trees(spec, Path(directory))
            np.testing.assert_array_equal(predict(np.array([[1.], [1.25], [1.5]])),
                                          [.125, .125, -.125])

    def test_graph_cached_during_inference_can_be_used_for_training(self):
        import pandas as pd

        from src.any_pair_loss_trial import Data
        from src.temporal_residual import TemporalCaseEncoder, graph_sequence

        data = Data.__new__(Data)
        data.graphs = {}
        data.examples = {2020: {'names': ['A', 'B']}}
        data.graph_sequence = graph_sequence
        data.cases = pd.DataFrame({
            'date': pd.to_datetime(['2019-06-01']), 'case_id': ['case'],
            'companies': [['A', 'B']], 'sectors': [['C.10']],
            'sector_labels_raw': [['Food manufacturing']],
        })
        with torch.inference_mode():
            data.graph(2020)
        encoder = TemporalCaseEncoder(hidden=8)
        output = encoder(data.graph(2020))
        output.sum().backward()
        self.assertIsNotNone(encoder.case_input.weight.grad)
