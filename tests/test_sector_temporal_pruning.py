"""Temporal graph retraining must really use graph messages and ordered history."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
import torch
from src import sector_temporal_pruning as experiment


class TemporalPruningTests(unittest.TestCase):
    def setUp(self):
        self.cases=pd.DataFrame([
            ('outside',2014,['A','B'],['K.64'],'4064/89'),
            ('boundary',2015,['A','C'],['C.10.11'],'139/2004'),
            ('recent1',2023,['B','C'],['C.20.12'],'139/2004'),
            ('recent2',2024,['C','D'],['C.30.11'],'139/2004'),
            ('future',2025,['A','D','NEW'],['A.01.11'],'139/2004'),
        ],columns=['case_id','year','companies','sectors','regulation'])
        self.cases['date']=pd.to_datetime(self.cases.year.astype(str)+'-01-01')
        self.edges=self.cases[['case_id','year','companies']].explode('companies').rename(columns={'companies':'company'})
        self.ns=experiment.load_neural_helpers()

    def target(self,window=3,cases=None):
        return experiment.prepare_example(self.cases if cases is None else cases,self.edges,2025,window,self.ns)

    def test_strict_window_graph_profiles_and_future_invariance(self):
        short=self.target(3)
        self.assertEqual(short['graph_years'],[2022,2023,2024])
        self.assertNotIn('K.64',short['graphs'][-1]['sector_names'])
        self.assertNotIn('C.10.11',short['graphs'][-1]['sector_names'])
        self.assertNotIn('A.01.11',short['graphs'][-1]['sector_names'])
        self.assertIn('C.10.11',self.target(10)['graphs'][-1]['sector_names'])
        self.assertNotIn('K.64',self.target(10)['graphs'][-1]['sector_names'])
        self.assertNotIn('NEW',short['snapshot']['names'])
        changed=self.cases.copy(deep=True);changed.at[4,'sectors']=['J.61']
        other=self.target(3,changed)
        for a,b in zip(short['graphs'],other['graphs']):
            self.assertTrue(torch.equal(a['company_x'],b['company_x']))
            self.assertTrue(torch.equal(a['sector_to_company'].to_dense(),b['sector_to_company'].to_dense()))
        # A-B is an all-history repeat, even though absent from graph lookback.
        self.assertIn(1,short['snapshot']['linked'])
        masks=experiment.filter_masks(short['profile'],np.array([1]),short['snapshot']['keys'])
        self.assertTrue(masks['division_or_repeat'][0])

    def test_graph_gradients_order_sensitivity_and_checkpoint_reload(self):
        torch.manual_seed(42)
        model=self.ns['GraphPairModel']('enriched',True,16).eval()
        example=self.target(3)
        pairs=torch.tensor([[0,3],[1,2]])
        x=torch.ones((2,11))
        h=model.encode(example['graphs']);scores=model.score(h,pairs,x)
        self.assertTrue(torch.equal(scores,model.score(h,pairs.flip(1),x)))
        scores.sum().backward()
        for layer in [model.company_input,model.hierarchy_message,model.profile_message,model.gru]:
            self.assertGreater(sum(p.grad.abs().sum().item() for p in layer.parameters() if p.grad is not None),0)
        with torch.no_grad():
            reversed_h=model.encode(list(reversed(example['graphs'])))
            self.assertFalse(torch.allclose(h,reversed_h))
            original=model.score(h,pairs,x)
        with TemporaryDirectory() as temp:
            path=Path(temp)/'weights.pt';torch.save(model.state_dict(),path)
            reloaded=self.ns['GraphPairModel']('enriched',True,16).eval()
            reloaded.load_state_dict(torch.load(path,weights_only=True))
            with torch.no_grad():
                self.assertTrue(torch.equal(original,reloaded.score(reloaded.encode(example['graphs']),pairs,x)))

    def test_neural_fit_changes_weights_and_records_graph_gradient(self):
        example=self.target(3)
        keys=np.array([3,1,6]);labels=np.array([1.,0.,0.],dtype=np.float32)
        examples=[(example,keys,labels)]
        with TemporaryDirectory() as temp:
            fitted=experiment.fit_policy(examples,self.ns,2025,3,'fixture',Path(temp),epochs=2)
            self.assertEqual(fitted['model'].encoder,'enriched')
            self.assertEqual(len(fitted['losses']),2)
            self.assertGreater(fitted['graph_gradient_l1'],0)
            self.assertGreater(fitted['parameter_change_l1'],0)
            self.assertTrue(np.isfinite(fitted['losses']).all())
            loaded=experiment.load_policy(self.ns,2025,3,'fixture',Path(temp))
            with torch.no_grad():
                pairs=torch.tensor([[0,3],[1,2]])
                raw=self.ns['features'](example['window_snapshot'],np.array([3,6]))[0]
                a=torch.tensor((raw-fitted['mean'])/fitted['scale'],dtype=torch.float32)
                b=torch.tensor((raw-loaded['mean'])/loaded['scale'],dtype=torch.float32)
                original=fitted['model'].score(fitted['model'].encode(example['graphs']),pairs,a)
                actual=loaded['model'].score(loaded['model'].encode(example['graphs']),pairs,b)
                self.assertTrue(torch.equal(original,actual))

    def test_neural_fit_rejects_targets_beyond_cutoff(self):
        example=self.target(3)
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError,'cutoff'):
                experiment.fit_policy([(example,np.array([3,1]),np.array([1.,0.]))],
                    self.ns,2019,3,'fixture',Path(temp),epochs=1)

    def test_streamed_neural_evaluation_preserves_full_recall_denominator(self):
        example=self.target(1)
        torch.manual_seed(42)
        models={p:dict(model=self.ns['GraphPairModel']('enriched',True,16).eval(),
                       mean=np.zeros(11),scale=np.ones(11)) for p in experiment.POLICIES}
        with TemporaryDirectory() as temp:
            rows,predictions=experiment.evaluate_example(example,models,self.ns,'fixture',Path(temp))
        table={r['policy']:r for r in rows}
        self.assertEqual(table['none']['candidates'],6)
        self.assertEqual(table['none']['positives'],1)
        self.assertEqual(table['none']['hits100'],1)
        self.assertEqual(table['division']['candidates'],1)
        self.assertEqual(table['division']['retained_positives'],0)
        self.assertEqual(table['division']['positives'],1)
        self.assertEqual(table['division']['recall100'],0)
        self.assertEqual(table['division_or_repeat']['candidates'],4)
        self.assertEqual(table['division_or_unknown']['candidates'],6)
        for p in experiment.POLICIES:
            block=[x for x in predictions if x['policy']==p]
            self.assertEqual(len(block),table[p]['candidates'])
            self.assertEqual(sum(x['observed'] for x in block),table[p]['hits100'])


if __name__=='__main__':unittest.main()
