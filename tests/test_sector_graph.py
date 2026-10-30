"""Sector history must count cases, preserve identifiers and exclude future data."""
import importlib
import importlib.util
import sys
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


class SectorGraphTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('build_sector_graph'),
                             'Sector graph builder has not been implemented')
        self.module = importlib.import_module('build_sector_graph')
        self.cases = pd.DataFrame([
            ('M.1', '2019-01-01', ['A', 'B'], ['C.10.52', 'C.10.51', 'C.10.52']),
            ('M.2', '2020-12-31', ['A', 'C'], ['C.10.52']),
            ('M.3', '2021-01-01', ['NEW', 'A'], ['J.62.01']),
        ], columns=['case_id', 'date', 'companies', 'sectors'])
        self.cases['date'] = pd.to_datetime(self.cases.date)
        self.cases['year'] = self.cases.date.dt.year
        self.cases['regulation'] = 'R'
        self.cases['title'] = self.cases.case_id
        self.cases['participant_source'] = 'caseCompanies'

    def test_parent_codes_keep_leading_zeros_and_complete_group_identifiers(self):
        self.assertEqual(self.module.sector_path('A.01.21'), ['A.01.21', 'A.01.2', 'A.01', 'A'])
        self.assertEqual(self.module.sector_path('C.10.5'), ['C.10.5', 'C.10', 'C'])
        with self.assertRaises(ValueError):
            self.module.sector_path('not a sector')

    def test_ancestor_frequency_counts_unique_cases_and_recency_uses_cutoff(self):
        p = self.module.company_sector_profiles(self.cases, target_year=2021)
        row = p[(p.company == 'A') & (p.sector == 'C.10.5')].iloc[0]
        self.assertEqual(row.n_cases, 2)
        self.assertEqual(row.recency_days, 1)
        self.assertEqual(row.first_date, pd.Timestamp('2019-01-01'))
        self.assertEqual(row.last_date, pd.Timestamp('2020-12-31'))
        self.assertNotIn('NEW', set(p.company))
        self.assertNotIn('J.62.01', set(p.sector))

    def test_target_year_changes_cannot_affect_historical_profiles_or_graph(self):
        changed = self.cases.copy(deep=True)
        changed.at[2, 'companies'] = ['FUTURE']
        changed.at[2, 'sectors'] = ['Z.99.99']
        a = self.module.company_sector_profiles(self.cases, 2021)
        b = self.module.company_sector_profiles(changed, 2021)
        pd.testing.assert_frame_equal(a, b)
        graph = self.module.build_graph(self.cases, target_year=2021)
        self.assertEqual(set(graph), set(self.module.build_graph(changed, target_year=2021)))
        self.assertNotIn('case:M.3', graph)
        self.assertTrue(graph.has_edge('sector:C.10.52', 'sector:C.10.5'))
        self.assertEqual(graph['company:A']['sector:C']['n_cases'], 2)
        self.assertEqual(graph['case:M.1']['company:A']['relation'], 'INVOLVES_COMPANY')

    def test_graph_roundtrip_preserves_typed_nodes_and_dated_profiles(self):
        graph = self.module.build_graph(self.cases, target_year=2021)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'graph.graphml'
            nx.write_graphml(graph, path)
            loaded = nx.read_graphml(path)
            self.assertEqual(loaded.nodes['sector:C.10.52']['level'], 'class')
            self.assertEqual(loaded['company:A']['sector:C']['recency_days'], 1)

    def test_empty_history_and_cases_without_companies_are_retained_safely(self):
        p = self.module.company_sector_profiles(self.cases, 2019)
        self.assertTrue(p.empty)
        self.assertEqual(self.module.build_graph(self.cases, 2019).number_of_nodes(), 0)
        self.cases.at[0, 'companies'] = []
        graph = self.module.build_graph(self.cases, 2020)
        self.assertIn('case:M.1', graph)
        self.assertTrue(graph.has_edge('case:M.1', 'sector:C.10.52'))

    def test_empty_full_export_writes_readable_tables_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / 'data/processed'
            processed.mkdir(parents=True)
            self.cases.iloc[:0].to_parquet(processed / 'cases_clean.parquet', index=False)
            raw = root / 'data/raw/case-data-M.json'
            raw.parent.mkdir(parents=True)
            raw.write_text('{}')
            for relative in ['config/excluded_participants.csv', 'config/aliases.csv',
                             'config/cleaning_aliases.csv', 'src/names.py', 'src/prepare_data.py',
                             'src/clean_data.py', 'src/build_sector_graph.py']:
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.module.ROOT / relative, target)
            output = processed / 'sector_expansion'
            with patch.object(self.module, 'ROOT', root), patch.object(self.module, 'PROCESSED', processed), \
                    patch.object(self.module, 'OUTPUT', output):
                self.module.main()
            self.assertTrue(pd.read_parquet(output / 'company_sector_history.parquet').empty)
            self.assertTrue(pd.read_csv(output / 'graph_nodes.csv').empty)
            self.assertTrue(pd.read_csv(output / 'graph_edges.csv').empty)
            self.assertEqual(nx.read_graphml(output / 'extended_network.graphml').number_of_nodes(), 0)
            self.assertTrue((output / 'manifest.json').exists())


if __name__ == '__main__':
    unittest.main()
