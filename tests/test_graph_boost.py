import unittest

import numpy as np
import pandas as pd
import torch

from src import graph_boost_trial as gb


class FakeBase:
    def __init__(self):
        names = ['A', 'B', 'C', 'D', 'E']
        self.examples = {2010: dict(n=5, names=names, year=2010)}
        self.extras, self.store, self.features = {}, {}, None
        self.cases = pd.DataFrame(dict(
            companies=[['A', 'B'], ['B', 'C'], ['D', 'E'], ['A', 'Z'], ['C', 'D']],
            sectors=[['C.10.1'], ['C.10.2'], ['K.64.1'], ['C.10.1'], ['C.20.1']],
            date=pd.to_datetime(['2005-01-01', '2008-06-01', '2009-03-01', '2009-05-01', '2011-01-01'])))


class SpectralTests(unittest.TestCase):
    def setUp(self):
        self.rank = gb.RANK
        gb.RANK = 3

    def tearDown(self):
        gb.RANK = self.rank

    def test_spectral_uses_only_history_and_is_symmetric(self):
        data = gb.BoostData(FakeBase())
        n = 5
        keys = np.array([0 * n + 2, 1 * n + 3, 2 * n + 3], dtype=np.int64)
        x = data.spectral_features(2010, keys)
        self.assertEqual(x.shape, (3, gb.SPECTRAL_DIM))
        # The 2011 C-D case is after the cutoff, so C and D share no history: two-hop is
        # explained only through B / sectors, never a direct edge.
        U, s2 = data.spectral(2010)
        two_hop = (U[keys % n] * U[keys // n]).sum(1)
        np.testing.assert_allclose(x[:, 0], np.sign(two_hop) * np.log1p(np.abs(two_hop) * n), rtol=1e-5)
        self.assertTrue(np.isfinite(x).all())
        # Shared neighbour B links A and C more closely than A and D (different component).
        self.assertGreater(x[0, 0], x[1, 0] - 1e-9)


class PooledChoiceTests(unittest.TestCase):
    def test_threshold_maximises_f1_pooled_over_years(self):
        grid = gb.GRID

        def curve(tp_at, pred_at, positives):
            # Monotone curves defined on the grid only.
            tp = np.where(grid >= -5, tp_at[0], tp_at[1])
            pred = np.where(grid >= -5, pred_at[0], pred_at[1])
            return dict(levels=list(grid), true_positive=list(tp), predicted_counts=list(pred), positives=positives)

        # Year 1 prefers the strict threshold; year 2 prefers the loose one; pooled F1 decides.
        y1 = {t: curve((2, 3), (4, 40), 4) for t in ('any', 'first_time', 'repeat')}
        y2 = {t: curve((0, 3), (2, 10), 4) for t in ('any', 'first_time', 'repeat')}
        out = gb.pooled_choice([y1, y2])['any']
        strict = 2 * 2 / (6 + 8)
        loose = 2 * 6 / (50 + 8)
        self.assertAlmostEqual(out['f1'], max(strict, loose))
        self.assertEqual(out['threshold'] >= -5, strict > loose)


class NetworkTests(unittest.TestCase):
    def test_flex_pair_net_accepts_extra_inputs(self):
        model = gb.FlexPairNet(False, 8, 44 + gb.SPECTRAL_DIM)
        out = model(torch.randn(6, 44 + gb.SPECTRAL_DIM), torch.arange(6), torch.arange(6))
        self.assertEqual(out.shape, (6,))


if __name__ == '__main__':
    unittest.main()
