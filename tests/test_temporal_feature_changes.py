"""Changes must describe past annual graphs and still train a temporal GNN."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
import torch
from src import temporal_feature_changes as experiment


class TemporalFeatureChangesTests(unittest.TestCase):
    def setUp(self):
        self.cases=pd.DataFrame([
            ('outside',2019,['A','X'],['K.64'],'139/2004'),
            ('first',2020,['A','B'],['C.10'],'139/2004'),
            ('before',2023,['A','B','C'],['C.10'],'139/2004'),
            ('now',2024,['A','C','D','E'],['C.20'],'139/2004'),
            ('now2',2024,['A','C'],['C.20'],'139/2004'),
            ('future',2025,['A','D','NEW'],['J.61'],'139/2004'),
        ],columns=['case_id','year','companies','sectors','regulation'])
        self.cases['date']=pd.to_datetime(self.cases.year.astype(str)+'-01-01')
        self.edges=self.cases[['case_id','year','companies']].explode('companies').rename(columns={'companies':'company'})
        self.helpers=experiment.load_neural_helpers()

    def example(self,cases=None):
        return experiment.prepare_changes(self.cases if cases is None else cases,self.edges,2025,self.helpers)

    def test_change_values_deduplicate_partners_and_divisions(self):
        e=self.example();i=e['snapshot']['names'].index('A')
        actual=e['graphs'][-1]['change_x'][i].numpy()
        log2=np.log(2)/5;log3=np.log(3)/5
        np.testing.assert_allclose(actual,[log2,log3,log2,log2,log2,log2,0,1],atol=1e-7)
        self.assertTrue(torch.equal(e['graphs'][0]['change_x'],torch.zeros_like(e['graphs'][0]['change_x'])))
        self.assertNotIn('NEW',e['snapshot']['names'])

    def test_future_and_outside_window_do_not_change_inputs(self):
        e=self.example();changed=self.cases.copy(deep=True)
        changed.at[0,'sectors']=['A.01'];changed.at[5,'sectors']=['K.64']
        other=self.example(changed)
        for a,b in zip(e['graphs'],other['graphs']):
            self.assertTrue(torch.equal(a['change_x'],b['change_x']))
            self.assertTrue(torch.equal(a['company_x'],b['company_x']))

    def test_baseline_initialization_matches_existing_graph_model(self):
        Model=experiment.model_class(self.helpers)
        torch.manual_seed(42);original=self.helpers['GraphPairModel']('enriched',True,16).eval()
        torch.manual_seed(42);new=Model(False,None).eval()
        e=self.example()
        with torch.no_grad():
            self.assertTrue(torch.equal(original.encode(e['graphs']),new.encode(e['graphs'])))
        self.assertEqual(list(original.state_dict()),list(new.state_dict()))

    def test_change_input_gradients_reduced_width_and_symmetric_scores(self):
        Model=experiment.model_class(self.helpers)
        torch.manual_seed(42);model=Model(True,'pair_history').eval();e=self.example()
        pairs=torch.tensor([[0,3],[1,2]]);x=torch.ones((2,11))
        h=model.encode(e['graphs']);scores=model.score(h,pairs,x)
        self.assertEqual(model.decoder[0].in_features,41)
        self.assertTrue(torch.equal(scores,model.score(h,pairs.flip(1),x)))
        scores.sum().backward()
        self.assertGreater(model.change_input.weight.grad.abs().sum().item(),0)
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.gru.parameters()),0)

    def test_fit_and_checkpoint_roundtrip(self):
        e=self.example();keys=np.array([3,1,2]);labels=np.array([1.,0.,0.])
        config=dict(name='fixture',changes=True,drop_group='activity')
        with TemporaryDirectory() as temp:
            entry=experiment.fit([(e,keys,labels)],self.helpers,2025,config,Path(temp),epochs=2)
            loaded=experiment.load_model(self.helpers,2025,config,Path(temp))
            raw=self.helpers['features'](e['window_snapshot'],keys)[0]
            pairs=torch.tensor(np.c_[keys//e['snapshot']['n'],keys%e['snapshot']['n']])
            with torch.no_grad():
                a=entry['model'].score(entry['model'].encode(e['graphs']),pairs,torch.tensor((raw-entry['mean'])/entry['scale'],dtype=torch.float32))
                b=loaded['model'].score(loaded['model'].encode(e['graphs']),pairs,torch.tensor((raw-loaded['mean'])/loaded['scale'],dtype=torch.float32))
            self.assertTrue(torch.equal(a,b))
            self.assertGreater(entry['change_gradient_l1'],0)

    def test_five_year_duplicate_activity_columns_can_be_removed(self):
        e=self.example()
        x=self.helpers['features'](e['window_snapshot'],np.array([3,1,2]))[0]
        np.testing.assert_array_equal(x[:,0:2],x[:,2:4])
        model=experiment.model_class(self.helpers)(False,'duplicate_activity')
        self.assertEqual(model.pair_columns,[0,1,4,5,6,7,8,9,10])
        self.assertEqual(model.decoder[0].in_features,41)


if __name__=='__main__':unittest.main()
