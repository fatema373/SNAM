import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from src import full_population as fp


class FullPopulationTests(unittest.TestCase):
    def example(self):
        return dict(n=5, linked=np.array([1, 4, 8, 19], dtype=np.int64),
                    positive_all={2, 4, 13}, positive_first={2, 13})

    def test_all_pairs_include_inactive_companies_and_correct_ordinals(self):
        e = self.example()
        for task, expected in [('first_time', [2, 3, 7, 9, 13, 14]), ('repeat', [1, 4, 8, 19])]:
            batches = list(fp.candidate_batches(e, task, batch_size=2))
            keys = np.concatenate(batches)
            self.assertEqual(keys.tolist(), expected)
            self.assertEqual(len(keys), fp.candidate_count(e, task))
            self.assertEqual(fp.candidate_ordinals(e, task, keys).tolist(), list(range(len(keys))))
        # Neither risk set consults an activity flag or shortlist.
        e['active'] = np.zeros(5, dtype=bool)
        self.assertEqual(len(np.concatenate(list(fp.candidate_batches(e, 'first_time', 2)))), 6)

    def test_task_samples_have_correct_risk_sets(self):
        e = self.example()
        first, y, audit = fp.training_sample(e, 'first_time', np.array([3, 7]), seed=42)
        self.assertEqual(set(first[y == 1]), {2, 13})
        self.assertFalse(set(first) & set(e['linked']))
        self.assertEqual(len(first), len(set(first)))
        repeat, yy, audit = fp.training_sample(e, 'repeat', np.array([],dtype=np.int64), seed=42)
        self.assertEqual(repeat.tolist(), e['linked'].tolist())
        self.assertEqual(repeat[yy == 1].tolist(), [4])

    def test_streaming_average_precision_and_thresholds_match_full_array(self):
        labels = np.array([0, 1, 0, 1, 1, 0, 0, 0])
        scores = np.array([.9, .8, .8, .5, .5, .3, .2, .1])
        levels = fp.score_levels(scores[labels == 1])
        counts = np.zeros(len(levels), dtype=np.int64)
        for values in [scores[:3], scores[3:6], scores[6:]]:
            counts += fp.count_at_levels(values, levels)
        curve = fp.ranking_curve(scores[labels == 1], levels, counts, len(scores))
        self.assertAlmostEqual(curve['average_precision'], average_precision_score(labels,scores))
        threshold = fp.best_threshold(curve)
        full_best = max(f1_score(labels,scores >= t) for t in np.unique(scores))
        self.assertAlmostEqual(threshold['f1'], full_best)
        row = fp.confusion_metrics(int(((scores>=.5)&(labels==1)).sum()),int((scores>=.5).sum()),3,8)
        self.assertAlmostEqual(row['precision'], precision_score(labels,scores>=.5))
        self.assertAlmostEqual(row['recall'], recall_score(labels,scores>=.5))
        self.assertAlmostEqual(row['f1'], f1_score(labels,scores>=.5))
        self.assertEqual(row['true_negative']+row['false_positive']+row['false_negative']+row['true_positive'],8)

    def test_folds_never_train_on_validation_or_forecast(self):
        for year in [2015,2020,2025]:
            fold = fp.fold(year)
            self.assertLess(fold['development_last'],fold['validation_year'])
            self.assertLess(fold['validation_year'],fold['test_year'])
            self.assertEqual(fold['final_last'],year-1)

    def test_exhaustive_evaluator_matches_direct_scores_for_both_tasks(self):
        from src.full_population_experiment import evaluate
        from src.literature_winners import make_example,pair_features
        from src.temporal_residual import logistic_fit
        rows = [('old',2017,['A','B']),('other',2018,['B','C']),('third',2019,['C','D']),
                ('new',2020,['A','C']),('repeat',2020,['A','B'])]
        cases = pd.DataFrame(rows,columns=['case_id','year','companies'])
        cases['date'] = pd.to_datetime(cases.year.astype(str)+'-06-01')
        cases['sector_labels_raw'] = [['Food'] for _ in rows]
        e = make_example(cases,2020)
        for task in ['first_time','repeat']:
            keys = np.concatenate(list(fp.candidate_batches(e,task,2)))
            y = np.isin(keys,fp.positives(e,task))
            model = logistic_fit(pair_features(e,keys),y)
            scores = model.decision_function(pair_features(e,keys))
            threshold = float(np.median(scores)+.000001)
            entry = dict(kind='logistic',window=0,baseline=model)
            with tempfile.TemporaryDirectory() as folder:
                result = evaluate(entry,e,[],task,dict(kind='logistic'),Path(folder)/'result.json',
                                  'digest',threshold=threshold,batch_size=2)
                metric = result['metrics']
                self.assertEqual(metric['candidates'],len(keys))
                self.assertAlmostEqual(metric['average_precision'],average_precision_score(y,scores))
                self.assertAlmostEqual(metric['f1'],f1_score(y,scores>=threshold))
                predicted = pd.read_parquet(Path(folder)/'result.predicted_positive.parquet')
                self.assertEqual(set(predicted.key),set(keys[scores>=threshold]))

    def test_neural_training_retains_all_negative_years(self):
        import torch
        from src.full_population_experiment import fit_neural_all
        rng = np.random.default_rng(42)
        subset = {1991:dict(x=rng.normal(size=(3,11)),y=np.zeros(3,dtype=np.float32),pairs=torch.tensor([[0,1]]*3)),
                  1992:dict(x=rng.normal(size=(6,11)),y=np.array([1,0,0,0,0,0],dtype=np.float32),pairs=torch.tensor([[0,1]]*6))}
        entry = fit_neural_all('feature',subset,{},42,0,epochs=2)
        self.assertEqual(entry['training_rows'],9)
        self.assertEqual(entry['training_years'],[1991,1992])
        np.testing.assert_allclose(entry['mean'],np.vstack([s['x'] for s in subset.values()]).mean(0))

    def test_streaming_metrics_match_reference_across_sparse_tied_rankings(self):
        rng=np.random.default_rng(42)
        for count in [1,3,30]:
            labels=np.zeros(2000,dtype=int)
            labels[rng.choice(len(labels),count,replace=False)]=1
            scores=np.round(rng.normal(size=len(labels)),1)
            levels=fp.score_levels(scores[labels==1],threshold=.17)
            counts=sum((fp.count_at_levels(scores[i:i+137],levels) for i in range(0,len(scores),137)),
                       np.zeros(len(levels),dtype=np.int64))
            curve=fp.ranking_curve(scores[labels==1],levels,counts,len(scores))
            self.assertAlmostEqual(curve['average_precision'],average_precision_score(labels,scores))


if __name__ == '__main__':
    unittest.main()
