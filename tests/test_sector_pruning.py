"""Guard temporal isolation and population coverage in sector pruning."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from src import sector_pruning as pruning


class SectorPruningTests(unittest.TestCase):
    def setUp(self):
        self.cases = pd.DataFrame([
            ('old', '2014-12-31', ['A', 'B'], ['C.10.11']),
            ('boundary', '2015-01-01', ['A'], ['C.10.11', 'C.10.12']),
            ('recent', '2024-12-31', ['B'], ['C.10.13']),
            ('different', '2024-06-01', ['C'], ['C.20.11']),
            ('empty', '2024-07-01', ['D'], []),
            ('target', '2025-01-01', ['A', 'C'], ['K.64']),
        ], columns=['case_id', 'date', 'companies', 'sectors'])
        self.cases['date'] = pd.to_datetime(self.cases.date)
        self.cases['year'] = self.cases.date.dt.year
        self.names = ['A', 'B', 'C', 'D']

    def test_window_boundary_and_future_invariance(self):
        # Including the lower boundary gives A a profile at ten years, not five.
        p = pruning.sector_snapshot(self.cases, self.names, 2025, 10)
        f = pruning.sector_features(p, np.array([1, 2, 3]))
        np.testing.assert_allclose(f[0, :4], [1, 1, 0, 1])
        self.assertEqual(f[1, 0], 1)  # Same section C, different division.
        changed = self.cases.copy(deep=True)
        changed.at[5, 'sectors'] = ['A.01.11']
        q = pruning.sector_snapshot(changed, self.names, 2025, 10)
        np.testing.assert_array_equal(f, pruning.sector_features(q, np.array([1, 2, 3])))
        short = pruning.sector_snapshot(self.cases, self.names, 2025, 5)
        self.assertEqual(pruning.sector_features(short, np.array([1]))[0, 1], 0)
        self.assertEqual(p['counts']['division'][0], 1)  # Two child codes, one division.

    def test_missing_profiles_and_repeat_fallback(self):
        p = pruning.sector_snapshot(self.cases, self.names, 2025, 1)
        keys = np.array([1, 6, 11])  # AB, BC, CD.
        masks = pruning.filter_masks(p, keys, np.array([1]))
        np.testing.assert_array_equal(masks['division'], [False, False, False])
        np.testing.assert_array_equal(masks['section'], [False, True, False])
        np.testing.assert_array_equal(masks['division_or_unknown'], [True, False, True])
        np.testing.assert_array_equal(masks['division_or_repeat'], [True, False, False])
        self.assertTrue(np.isfinite(pruning.sector_features(p, keys)).all())

    def test_tiny_sampling_and_pruned_positive_denominator(self):
        p = pruning.sector_snapshot(self.cases, self.names, 2025, 10)
        base = {'n':4, 'positive_all':{1, 3}, 'keys':np.array([1])}
        samples = pruning.sample_training(base, p, ratio=20, seed=42)
        keys, labels = samples['division']
        self.assertEqual(keys.tolist(), [1])
        self.assertEqual(labels.tolist(), [1.0])
        allkeys, ally = samples['none']
        self.assertEqual(len(allkeys), 6)
        self.assertEqual(int(ally.sum()), 2)
        scores = np.array([.9, .8, .1])
        row = pruning.ranking_metrics(np.array([1, 2, 6]), scores, {1, 3}, {1}, 6)
        self.assertEqual(row['hits100'], 1)
        self.assertEqual(row['recall100'], .5)
        self.assertAlmostEqual(row['precision100'], 1/3)
        self.assertEqual(row['first_hits100'], 0)

    def test_streaming_evaluation_reconciles_filtered_population(self):
        # Wrong row ordering, positive denominator, or fallback mask breaks this fixture.
        helpers = pruning.load_graph_helpers()
        edges = self.cases[['case_id', 'year', 'companies']].explode('companies').rename(columns={'companies':'company'})
        base = helpers['snapshot'](edges, 2025)
        models = {(w,p):{'coef':np.zeros(19), 'intercept':0.}
                  for w in pruning.WINDOWS for p in pruning.POLICIES}
        original = pruning.OUT
        try:
            with TemporaryDirectory() as temp:
                pruning.OUT = Path(temp)
                rows, predictions = pruning.evaluate(2025, 'fixture', models, self.cases, edges, helpers, base)
        finally:
            pruning.OUT = original
        table = {(r['window'],r['policy']):r for r in rows}
        self.assertEqual(table[(1,'none')]['candidates'], 6)
        self.assertEqual(table[(1,'none')]['hits100'], 1)
        self.assertEqual(table[(1,'division')]['predictions100'], 0)
        self.assertEqual(table[(1,'division')]['positives'], 1)
        self.assertEqual(table[(1,'section')]['candidates'], 1)
        self.assertEqual(table[(1,'section')]['hits100'], 0)
        self.assertEqual(table[(1,'division_or_unknown')]['candidates'], 5)
        self.assertEqual(table[(1,'division_or_unknown')]['hits100'], 1)
        self.assertEqual(table[(1,'division_or_repeat')]['candidates'], 1)
        allpred = [p for p in predictions if p['window']==1 and p['policy']=='none']
        self.assertEqual([(p['company_a'],p['company_b']) for p in allpred],
                         [('A','B'),('A','C'),('A','D'),('B','C'),('B','D'),('C','D')])

    def test_large_population_sampling_excludes_positives_and_obeys_filter(self):
        # Catch rejection sampling that accidentally admits positives or unfiltered negatives.
        names = self.names + [f'X{i}' for i in range(496)]
        profile = pruning.sector_snapshot(self.cases, names, 2025, 10)
        samples = pruning.sample_training({'n':500,'positive_all':{1},'keys':np.array([1])},
                                          profile,ratio=2,seed=42)
        keys, labels = samples['none']
        self.assertEqual(len(keys), 3)
        self.assertEqual(len(np.unique(keys)), 3)
        self.assertEqual(int(labels.sum()), 1)
        for policy, (keys, labels) in samples.items():
            self.assertTrue(pruning.filter_masks(profile, keys, np.array([1]))[policy].all())
            self.assertNotIn(1, keys[labels==0])

    def test_fitted_stream_scores_match_scaler_and_model(self):
        # A wrong scaler/intercept conversion would change every exported ranking.
        X=np.array([[0.,1.,2.],[1.,2.,4.],[2.,3.,1.],[4.,6.,3.]])
        y=np.array([0.,1.,0.,1.])
        original=pruning.OUT
        try:
            with TemporaryDirectory() as temp:
                pruning.OUT=Path(temp)
                fitted=pruning.fit_models({(1,'none'):[(2019,X,y)]},2019,'fixture')
                entry=fitted[(1,'none')]
                expected=entry['model'].decision_function(entry['scaler'].transform(X))
                np.testing.assert_allclose(X@entry['coef']+entry['intercept'],expected,atol=1e-12)
        finally:
            pruning.OUT=original


if __name__ == '__main__':
    unittest.main()
