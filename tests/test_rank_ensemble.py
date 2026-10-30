"""Check rank fusion without using outcome labels in its ranking."""

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


class RankEnsembleTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/temporal_model_ensembles.ipynb"
        self.assertTrue(path.exists(), "Rank-ensemble experiment is not implemented")
        self.ns = dict(np=np, pd=pd)
        for c in json.loads(path.read_text())["cells"]:
            if c.get("metadata", {}).get("role") == "fusion":
                exec("".join(c["source"]), self.ns)
        self.ranks = pd.DataFrame([
            ("m1", 1, "A", "B", True, True),
            ("m1", 2, "A", "C", False, False),
            ("m2", 1, "A", "C", False, False),
            ("m2", 2, "A", "B", True, True),
            ("m2", 3, "B", "C", True, False),
        ], columns=["config", "rank", "company_a", "company_b", "observed", "repeated"])

    def test_symmetric_consensus_ties_use_alphabetical_pairs(self):
        for method in ["rrf", "borda", "vote"]:
            r = self.ns["fuse"](self.ranks, ["m1", "m2"], method, depth=3)
            self.assertEqual(list(zip(r.company_a, r.company_b)), [("A", "B"), ("A", "C"), ("B", "C")])
            self.assertEqual(r.votes.tolist(), [2, 2, 1])

    def test_outcomes_do_not_influence_fused_ranking(self):
        changed = self.ranks.copy()
        changed["observed"] = ~changed.observed
        for method in ["rrf", "borda", "vote"]:
            a = self.ns["fuse"](self.ranks, ["m1", "m2"], method, depth=3)
            b = self.ns["fuse"](changed, ["m1", "m2"], method, depth=3)
            pd.testing.assert_frame_equal(a[["company_a", "company_b", "fusion_score", "votes"]],
                                          b[["company_a", "company_b", "fusion_score", "votes"]])

    def test_omitted_pairs_count_against_full_task_recall(self):
        r = self.ns["fuse"](self.ranks, ["m1", "m2"], "rrf", depth=3)
        m = self.ns["fusion_metrics"](r, candidates=1000, positives=10)
        self.assertEqual(m["hits100"], 2)
        self.assertEqual(m["recall100"], .2)
        self.assertEqual(m["pool_positives"], 2)
        self.assertEqual(m["pool_recall"], .2)


if __name__ == "__main__":
    unittest.main()
