import unittest

import numpy as np
import torch

from src import pmp_activity as pa


def toy_example():
    # Companies 0-3; edges 0-1 (2 shared cases), 0-2 (1), 2-3 (1).
    n = 4
    linked = np.array([0 * n + 1, 0 * n + 2, 2 * n + 3], dtype=np.int64)
    return dict(n=n, linked=linked, frequency=np.array([2., 1., 1.]))


class PartitionTests(unittest.TestCase):
    def test_last_year_label_uses_one_year_count(self):
        x2 = np.zeros((3, 42), dtype=np.float32)
        x2[1, 0] = np.log1p(2.)
        np.testing.assert_array_equal(pa.last_year_active({'X2': x2}), [0., 1., 0.])

    def test_operators_split_neighbours_by_label(self):
        e = toy_example()
        active = np.array([0., 1., 0., 1.], dtype=np.float32)
        g = pa.graph_parts(e, active)
        dense = {k: v.to_dense().numpy() for k, v in g.items()}
        np.testing.assert_allclose(dense['active'] + dense['inactive'], dense['all'], rtol=1e-6)
        # Columns of inactive companies never feed the active channel, and vice versa.
        self.assertTrue((dense['active'][:, active == 0] == 0).all())
        self.assertTrue((dense['inactive'][:, active == 1] == 0).all())
        # Row normalisation by 1 + weighted degree, weights log(1 + shared cases).
        w01, w02 = np.log1p(2.), np.log1p(1.)
        self.assertAlmostEqual(dense['all'][0, 1], w01 / (1 + w01 + w02), places=6)

    def test_variants_produce_one_logit_per_company(self):
        e = toy_example()
        g = pa.graph_parts(e, np.array([0., 1., 0., 1.], dtype=np.float32))
        x = torch.randn(4, 5)
        for variant in pa.VARIANTS:
            model = pa.ActivityNet(5, variant, hidden=8).eval()
            out = model(x, None if variant == 'mlp' else g)
            self.assertEqual(tuple(out.shape), (4,))
            self.assertTrue(torch.isfinite(out).all())

    def test_pmp_ignores_inactive_channel_when_all_neighbours_active(self):
        e = toy_example()
        g = pa.graph_parts(e, np.ones(4, dtype=np.float32))
        model = pa.ActivityNet(5, 'pmp', hidden=8).eval()
        x = torch.randn(4, 5)
        before = model(x, g)
        with torch.no_grad():
            model.inactive.weight.add_(torch.randn_like(model.inactive.weight))
        torch.testing.assert_close(model(x, g), before)


if __name__ == '__main__':
    unittest.main()
