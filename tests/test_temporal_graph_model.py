"""Behavior checks for the definitions in the simple temporal-GNN notebook."""

import importlib.util
import json
from itertools import combinations
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


class TemporalGraphTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/simple_temporal_graph_model.ipynb"
        self.assertTrue(path.exists(), "The temporal graph notebook has not been implemented")
        if importlib.util.find_spec("torch") is None:
            self.skipTest("Install the temporal extra")
        import torch

        self.torch = torch
        self.ns = dict(np=np, pd=pd, torch=torch, nn=torch.nn, F=torch.nn.functional,
                       combinations=combinations)
        for cell in json.loads(path.read_text())["cells"]:
            if cell.get("metadata", {}).get("role") == "definitions":
                exec("".join(cell["source"]), self.ns)
        self.data = pd.DataFrame([
            ("old", 2018, ["A", "B"], ["S1"], "R"),
            ("recent1", 2019, ["B", "C"], ["S2"], "R"),
            ("recent2", 2019, ["A", "B"], ["S2"], "R"),
            ("target", 2020, ["A", "C", "NEW"], ["FUTURE"], "FUTURE"),
        ], columns=["case_id", "year", "companies", "sectors", "regulation"])

    def test_cutoff_excludes_future_nodes_attributes_and_graph_edges(self):
        build = self.ns["make_example"]
        a = build(self.data, 2020, 1)
        self.assertEqual(a["names"], ["A", "B", "C"])
        self.assertEqual(a["positives"], {2})  # A--C; unseen NEW is excluded.
        self.assertEqual(a["previous"], {1, 5})
        changed = self.data.copy(deep=True)
        changed.loc[changed.year == 2020, "regulation"] = "CHANGED"
        changed.at[3, "sectors"] = ["CHANGED"]
        b = build(changed, 2020, 1)
        for (aa, xa), (ab, xb) in zip(a["graphs"], b["graphs"]):
            self.assertTrue(self.torch.equal(aa.to_dense(), ab.to_dense()))
            self.assertTrue(self.torch.equal(xa, xb))
        adj, x = a["graphs"][0]
        self.assertEqual(len(x), 7)  # 3 companies, 2 cases, one shared sector, one regulation.
        self.assertEqual(x[:, :4].sum(0).tolist(), [3., 2., 1., 1.])
        self.assertTrue(self.torch.allclose(adj.to_dense(), adj.to_dense().T))

    def test_first_time_sampling_does_not_forget_old_relationships(self):
        e = self.ns["make_example"](self.data, 2020, 1)
        pairs, labels = self.ns["sample_pairs"](e, first_time=True)
        self.assertEqual(pairs.tolist(), [[0, 2]])
        self.assertEqual(labels.tolist(), [1.])
        pairs, labels = self.ns["sample_pairs"](e, first_time=False)
        self.assertEqual(len(pairs), 3)
        self.assertEqual(int(labels.sum()), 1)

    def test_pair_scores_are_symmetric_and_temporal_order_matters(self):
        torch = self.torch
        torch.manual_seed(42)
        model = self.ns["TemporalGraphModel"]()
        e = self.ns["make_example"](self.data, 2020, 2)
        h = model.encode(e["graphs"], 3)
        reversed_h = model.encode(list(reversed(e["graphs"])), 3)
        self.assertFalse(torch.allclose(h, reversed_h))
        a = model.score(h, torch.tensor([[0, 2]]))
        b = model.score(h, torch.tensor([[2, 0]]))
        self.assertTrue(torch.equal(a, b))

    def test_training_backpropagates_through_graph_layers_and_gru(self):
        torch = self.torch
        torch.manual_seed(42)
        e = self.ns["make_example"](self.data, 2020, 2)
        model = self.ns["TemporalGraphModel"]()
        pairs, labels = self.ns["sample_pairs"](e)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model.score(model.encode(e["graphs"], 3), pairs), labels)
        loss.backward()
        for layer in [model.gcn1, model.gcn2, model.gru, model.decoder]:
            grads = [p.grad for p in layer.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)

    def test_training_and_full_pair_evaluation_on_tiny_graph(self):
        e = self.ns["make_example"](self.data, 2020, 2)
        model, losses = self.ns["train_model"]([e], epochs=2)
        self.assertEqual(len(losses), 2)
        self.assertTrue(np.isfinite(losses).all())
        result, predictions = self.ns["evaluate"](model, e)
        self.assertEqual(result["candidates"], 3)
        self.assertEqual(result["positives"], 1)
        self.assertEqual(result["hits_at_100"], 1)
        self.assertAlmostEqual(result["precision_at_100"], 1 / 3)
        self.assertEqual(len(predictions), 3)
        self.assertEqual(int(predictions.observed.sum()), 1)

    def test_top100_uses_score_then_alphabetical_pair_order(self):
        best = self.ns["best100"]
        keys, scores = best(np.array([4, 1, 3, 2]), np.array([2., 1., 2., 3.]))
        self.assertEqual(keys.tolist(), [2, 3, 4, 1])
        keys, scores = best(np.arange(110, 0, -1), np.ones(110))
        self.assertEqual(keys.tolist(), list(range(1, 101)))

    def test_full_history_window_starts_at_first_observed_year(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/temporal_graph_full_history.ipynb"
        self.assertTrue(path.exists(), "Full-history temporal comparison is not implemented")
        for cell in json.loads(path.read_text())["cells"]:
            if cell.get("metadata", {}).get("role") == "definitions":
                exec("".join(cell["source"]), self.ns)
        example = self.ns["make_example"](self.data, 2019, 10)
        self.assertEqual(len(example["graphs"]), 1)  # Only 2018 is actually available.
        self.assertEqual(example["names"], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
