"""Guard loss-grid semantics, isolated training and validation-only choices."""
import importlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
import torch


class LossTuningTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).resolve().parents[1]/'src/simple_gnn_loss_tuning.py'
        self.assertTrue(path.exists(),'GNN loss tuning is missing')
        self.m=importlib.import_module('src.simple_gnn_loss_tuning')

    def test_weight_and_focal_grid_change_the_correct_terms(self):
        y=torch.tensor([1.,0.])
        for name in self.m.CANDIDATES:
            spec=self.m.CANDIDATES[name]
            z=torch.tensor([math.log(3),0.],requires_grad=True)
            if 'alpha' in spec:
                want=(spec['alpha']*(.25**spec['gamma'])*math.log(4/3)+
                      (1-spec['alpha'])*(.5**spec['gamma'])*math.log(2))/2
            else:want=(spec['pos_weight']*math.log(4/3)+math.log(2))/2
            value=self.m.tuning_loss(z,y,name)
            self.assertAlmostEqual(value.item(),want,places=5)
            value.backward()
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertLess(z.grad[0].item(),0)
            self.assertGreater(z.grad[1].item(),0)

    def test_shared_fitter_preserves_plain_bce_and_does_not_mutate_fixed_grid(self):
        torch.set_num_threads(2)
        helpers=self.m.sweep.base.load_simple_helpers()
        cases=pd.DataFrame([
            ('a',2018,['A','B'],['C.10'],'R'),
            ('b',2019,['A','C'],['C.10'],'R'),
            ('c',2020,['B','C'],['C.10'],'R')],columns=['case_id','year','companies','sectors','regulation'])
        cases['date']=pd.to_datetime(cases.year.astype(str)+'-01-01')
        e=self.m.sweep.base.prepare_example(cases,2020,1,helpers)
        keys,y=self.m.sweep.sample_policy(e,'none')
        before=dict(self.m.sweep.LOSSES)
        with TemporaryDirectory() as tmp:
            a=self.m.sweep.fit_setting([(e,keys,y)],helpers,2020,1,'none','bce',Path(tmp)/'fixed',epochs=2)
            b=self.m.fit_candidate([(e,keys,y)],helpers,2020,1,'none','bce',Path(tmp)/'tuned',epochs=2)
            for key,value in a['model'].state_dict().items():
                torch.testing.assert_close(value,b['model'].state_dict()[key],rtol=0,atol=0)
            c=self.m.fit_candidate([(e,keys,y)],helpers,2020,1,'none','weighted_w20',Path(tmp)/'extra',epochs=2)
            loaded=self.m.load_candidate(c['checkpoint'],helpers,'none',1,2020,'weighted_w20')
            self.assertEqual(set(loaded.state_dict()),set(a['model'].state_dict()))
        self.assertEqual(dict(self.m.sweep.LOSSES),before)

    def test_tuning_selects_each_family_from_validation_only(self):
        rows=pd.DataFrame([
            dict(phase='validation',loss='bce',hits100=3,hits1000=5),
            dict(phase='validation',loss='weighted_w20',hits100=1,hits1000=50),
            dict(phase='test',loss='weighted_w20',hits100=100,hits1000=100),
            dict(phase='validation',loss='focal',hits100=2,hits1000=5),
            dict(phase='validation',loss='focal_a0.5_g2',hits100=2,hits1000=6)])
        choice=self.m.choose_losses(rows)
        self.assertEqual(choice['weighted_bce'],'bce')
        self.assertEqual(choice['focal'],'focal_a0.5_g2')


if __name__=='__main__':unittest.main()
