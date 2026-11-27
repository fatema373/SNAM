import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src import temporal_residual as tr
from src.literature_winners import make_example


class TemporalResidualTests(unittest.TestCase):
    def cases(self):
        rows = [('a', '2017-06-01', ['A', 'B'], ['C.10'], ['Food manufacturing']),
                ('b', '2018-06-01', ['B', 'C'], ['C.10'], ['Food manufacturing']),
                ('c', '2019-06-01', ['C', 'D'], ['K.64'], ['Financial services']),
                ('future', '2020-01-01', ['A', 'C', 'NEW'], ['F.41'], ['Future only text'])]
        cases = pd.DataFrame(rows, columns=['case_id', 'date', 'companies', 'sectors', 'sector_labels_raw'])
        cases['date'] = pd.to_datetime(cases.date)
        cases['year'] = cases.date.dt.year
        return cases

    def test_future_cases_cannot_change_graph_inputs(self):
        cases = self.cases()
        e = make_example(cases, 2020)
        graphs = tr.graph_sequence(cases, e['names'], 2020, 3)
        changed = cases.copy(deep=True)
        changed.at[3, 'companies'] = ['NEW', 'D']
        changed.at[3, 'sectors'] = ['A.01']
        changed.at[3, 'sector_labels_raw'] = ['Other future text']
        other = tr.graph_sequence(changed, e['names'], 2020, 3)
        self.assertEqual([g['year'] for g in graphs], [2017, 2018, 2019])
        for left, right in zip(graphs, other):
            for field in ['company_x', 'case_x', 'sector_x']:
                self.assertTrue(torch.equal(left[field], right[field]))
            for field in ['company_case', 'case_company', 'case_sector', 'sector_case']:
                self.assertTrue(torch.equal(left[field].to_dense(), right[field].to_dense()))
            self.assertNotIn('future', left['case_ids'])
        empty = tr.annual_graph(cases, e['names'], 1990)
        self.assertEqual(empty['case_x'].shape[0], 0)
        h = tr.TemporalCaseEncoder(hidden=8)([empty])
        self.assertTrue(torch.isfinite(h).all())
        self.assertTrue(torch.equal(h, torch.zeros_like(h)))

    def test_first_time_samples_are_shared_valid_and_hard(self):
        cases = self.cases()
        e = make_example(cases, 2020)
        pool = tr.first_time_pool(e)
        hard = tr.hard_candidates(cases, e)
        keys, labels, audit = tr.sample_pairs(e, hard, seed=42)
        self.assertEqual(set(pool), {2, 3, 7})  # A,C; A,D; B,D.
        self.assertIn(2, hard)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertFalse(set(keys) & set(e['linked']))
        self.assertEqual(set(keys[labels == 1]), e['positive_first'])
        self.assertFalse(set(keys[labels == 0]) & e['positive_all'])
        self.assertTrue(set(keys) <= set(pool))
        self.assertEqual(audit['positives'], 1)
        self.assertEqual(tr.sample_pairs(e, hard, seed=42)[0].tolist(), keys.tolist())

    def test_temporal_encoder_depends_on_edges_order_and_learns(self):
        e = make_example(self.cases(), 2020)
        graphs = tr.graph_sequence(self.cases(), e['names'], 2020, 3)
        torch.manual_seed(42)
        encoder = tr.TemporalCaseEncoder(hidden=8, graph=True).eval()
        h = encoder(graphs)
        removed = [dict(g, company_case=g['company_case'] * 0,
                        case_company=g['case_company'] * 0) for g in graphs]
        self.assertFalse(torch.allclose(h, encoder(removed)))
        self.assertFalse(torch.allclose(h, encoder(list(reversed(graphs)))))
        h.square().sum().backward()
        for layer in [encoder.case_to_company, encoder.case_to_sector, encoder.recurrent]:
            grads = [p.grad for p in layer.parameters() if p.grad is not None]
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)

    def test_zero_correction_is_exact_baseline_and_scores_symmetric(self):
        e = make_example(self.cases(), 2020)
        graphs = tr.graph_sequence(self.cases(), e['names'], 2020, 3)
        pairs = torch.tensor([[0, 2], [1, 3]])
        x = torch.randn(2, 11)
        baseline = torch.tensor([-.5, 1.5])
        model = tr.PairPredictor('graph_correction', hidden=8).eval()
        h = model.encode(graphs)
        self.assertTrue(torch.equal(model.score(h, pairs, x, baseline), baseline))
        with torch.no_grad():
            model.decoder[-1].weight.fill_(.1)
        score = model.score(h, pairs, x, baseline)
        self.assertTrue(torch.allclose(score, model.score(h, pairs.flip(1), x, baseline)))
        self.assertTrue(torch.equal(model.score(h, pairs, x, baseline, alpha=0), baseline))
        score.sum().backward()
        self.assertGreater(model.encoder.case_to_company.weight.grad.abs().sum().item(), 0)

    def test_chronological_offsets_never_fit_the_current_year(self):
        rng = np.random.default_rng(42)
        samples = {}
        for year in [2000, 2001, 2002]:
            samples[year] = dict(x=rng.normal(size=(6, 11)), y=np.array([1, 0, 0, 0, 0, 0], dtype=np.float32))
        offsets, audit = tr.prequential_offsets(samples)
        self.assertEqual([r['fitted_through'] for r in audit], [None, 2000, 2001])
        changed = {y:dict(v) for y, v in samples.items()}
        changed[2002]['y'] = 1 - changed[2002]['y']
        again, _ = tr.prequential_offsets(changed)
        for year in samples:
            np.testing.assert_allclose(offsets[year], again[year])

    def test_atomic_bundle_guards_configuration_and_output_completeness(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'result.json'
            bundle = dict(config_digest='a', metrics=[dict(scored_candidates=2)], predictions=[dict(rank=1), dict(rank=2)])
            tr.save_bundle(path, bundle)
            self.assertEqual(tr.load_bundle(path, 'a'), bundle)
            with self.assertRaises(ValueError):
                tr.load_bundle(path, 'changed')
            with self.assertRaises(ValueError):
                tr.save_bundle(path, dict(bundle, predictions=[]))

    def test_validation_selection_uses_only_earlier_year_results(self):
        from src.temporal_residual_experiment import select_validation
        rows = []
        for window, alpha, hits in [(3, 0., 2), (3, .5, 3), (5, .5, 3)]:
            for year in [2020, 2021, 2022]:
                rows.append(dict(phase='validation', kind='graph_correction', window=window,
                                 alpha=alpha, year=year, hits100=hits, hits1000=10))
        selected = select_validation(pd.DataFrame(rows))
        self.assertEqual(selected.iloc[0]['window'], 3)
        self.assertEqual(selected.iloc[0]['alpha'], .5)
        with self.assertRaises(ValueError):
            select_validation(pd.DataFrame(rows + [dict(rows[0], phase='test')]))

    def test_report_rejects_wrong_case_assignments_before_bootstrap(self):
        from src.temporal_residual_report import validate_case_ids
        validate_case_ids('M.1;M.2', ['M.2', 'M.1'])
        validate_case_ids(float('nan'), [])
        with self.assertRaises(ValueError):
            validate_case_ids('M.999', ['M.1'])


if __name__ == '__main__':
    unittest.main()
