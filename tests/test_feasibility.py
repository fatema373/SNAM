"""Small hand-calculated temporal graph checks, including the partial final year."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import feasibility
from build_network import company_pairs, snapshot_graphs


def history():
    rows = []
    for case_id, year, companies in [('M.1', 1990, ['A', 'B']),
                                      ('M.2', 1991, ['C', 'D']),
                                      ('M.3', 2025, ['A', 'C']),
                                      ('M.4', 2026, ['A', 'D'])]:
        for company in companies:
            rows.append((case_id, pd.Timestamp(year, 1, 1), year, company))
    return pd.DataFrame(rows, columns=['case_id', 'date', 'year', 'company'])


class FullPeriodTests(unittest.TestCase):
    def test_summary_includes_early_years_and_separates_partial_2026(self):
        table = feasibility.feasibility_table(history())
        summary = feasibility.summarise(table)
        self.assertEqual(summary['positives, all available target years'], 2)
        self.assertEqual(summary['new pairs, all available target years'], 3)
        self.assertAlmostEqual(summary['pooled coverage, all available target years'], 2 / 3)
        self.assertEqual(summary['positives, all complete target years'], 1)
        self.assertAlmostEqual(summary['pooled coverage, all complete target years'], 1 / 2)
        self.assertEqual(summary['positives in 2026 (partial year)'], 1)
        self.assertEqual(table.iloc[0].target_year, 1991)
        self.assertEqual(table.iloc[-1].target_year, 2026)
        self.assertTrue(table.iloc[-1].partial_year)

    def test_cumulative_graphs_include_1990_and_2026_without_future_links(self):
        edges = history()
        graphs = {end: g for kind, start, end, cases, g in
                  snapshot_graphs(edges, company_pairs(edges)) if kind == 'cumulative'}
        self.assertEqual(set(graphs), set(range(1990, 2027)))
        self.assertEqual(set(graphs[1990]), {'A', 'B'})
        self.assertFalse(graphs[2025].has_edge('A', 'D'))
        self.assertTrue(graphs[2026].has_edge('A', 'D'))


if __name__ == '__main__':
    unittest.main()
