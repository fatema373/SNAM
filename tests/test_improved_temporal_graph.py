"""Check information flow and chronological isolation in the improved experiment."""

import importlib.util
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
import math
import re
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, triu


class ImprovedTemporalGraphTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/improved_temporal_graph.ipynb"
        self.assertTrue(path.exists(), "Improved temporal graph experiment is not implemented")
        if importlib.util.find_spec("torch") is None:
            self.skipTest("Install the temporal extra")
        import torch
        self.torch = torch
        self.ns = dict(np=np, pd=pd, torch=torch, nn=torch.nn, F=torch.nn.functional,
                       Counter=Counter, combinations=combinations, math=math, re=re,
                       csr_matrix=csr_matrix, diags=diags, triu=triu)
        for cell in json.loads(path.read_text())["cells"]:
            if cell.get("metadata", {}).get("role") == "definitions":
                exec("".join(cell["source"]), self.ns)
        self.cases = pd.DataFrame([
            ("old", 2018, ["A", "B"], ["C.10"], "4064/89"),
            ("recent1", 2019, ["B", "C"], ["C.20"], "139/2004"),
            ("recent2", 2019, ["A", "B"], ["C.20"], "139/2004"),
            ("target", 2020, ["A", "C", "NEW"], ["C.30"], "139/2004"),
        ], columns=["case_id", "year", "companies", "sectors", "regulation"])
        self.edges = self.cases[["case_id", "year", "companies"]].explode("companies").rename(columns={"companies": "company"})

    def target(self, cases=None):
        return self.ns["prepare_target"](self.cases if cases is None else cases, self.edges, 2020, 2)

    def test_future_cases_cannot_change_inputs_or_known_nodes(self):
        a = self.target()
        changed = self.cases.copy(deep=True)
        changed.at[3, "sectors"] = ["FUTURE"]
        changed.at[3, "regulation"] = "FUTURE"
        b = self.target(changed)
        self.assertEqual(a["snapshot"]["names"], ["A", "B", "C"])
        self.assertEqual(a["snapshot"]["positive_all"], {2})
        for g1, g2 in zip(a["graphs"], b["graphs"]):
            for key in ["company_x", "case_x", "sector_x", "regulation_x", "alive"]:
                self.assertTrue(self.torch.equal(g1[key], g2[key]))
            for key in ["company_to_case", "sector_to_case", "regulation_to_case", "case_to_company"]:
                self.assertTrue(self.torch.equal(g1[key].to_dense(), g2[key].to_dense()))

    def test_sector_identity_and_shared_relations_are_encoded(self):
        a = self.target()
        latest = a["graphs"][-1]
        self.assertEqual(latest["sector_x"].shape, (1, 101))
        self.assertEqual(latest["sector_x"][0, 20].item(), 1)
        self.assertTrue(self.torch.equal(latest["sector_to_case"].to_dense(), self.torch.ones(2, 1)))
        changed = self.cases.copy(deep=True)
        changed.at[1, "sectors"] = ["C.25"]
        changed.at[2, "sectors"] = ["C.25"]
        b = self.target(changed)
        self.torch.manual_seed(42)
        model = self.ns["GraphPairModel"](encoder="relational", pair_features=True)
        self.assertFalse(self.torch.allclose(model.encode(a["graphs"]), model.encode(b["graphs"])))

    def test_pair_memory_and_negative_sampling_remain_correct(self):
        s = self.target()["snapshot"]
        x, _ = self.ns["features"](s, np.array([1, 2]))
        self.assertAlmostEqual(x[0, 9], np.log1p(2))  # A--B appeared twice.
        self.assertEqual(x[1, 9], 0)  # A--C is first-time.
        for kind in ["uniform", "mixed"]:
            keys, y = self.ns["training_keys"](s, kind=kind, seed=42)
            self.assertEqual(len(keys), len(set(keys)))
            self.assertEqual(set(keys[y == 1]), s["positive_all"])
            self.assertFalse(set(keys[y == 0]) & s["positive_all"])

    def test_symmetric_scores_and_gradients_reach_graph_and_gru(self):
        torch = self.torch
        torch.manual_seed(42)
        model = self.ns["GraphPairModel"](encoder="relational", pair_features=True)
        model.eval()
        e = self.target()
        h = model.encode(e["graphs"])
        pairs = torch.tensor([[0, 2], [0, 1]])
        x = torch.tensor(self.ns["features"](e["snapshot"], np.array([2, 1]))[0], dtype=torch.float32)
        self.assertTrue(torch.equal(model.score(h, pairs, x), model.score(h, pairs.flip(1), x)))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model.score(h, pairs, x), torch.tensor([1., 0.]))
        loss.backward()
        for component in [model.company_input, model.sector_input, model.messages, model.gru, model.decoder]:
            gradients = [p.grad for p in component.parameters() if p.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)


if __name__ == "__main__":
    unittest.main()
