"""Guard full-factorial pruning/loss comparisons against population mixing."""
import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
import torch


class AllPruningLossTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).resolve().parents[1]/'src/simple_gnn_all_pruning_losses.py'
        self.assertTrue(path.exists(), 'Full pruning/loss runner missing')
        self.m=importlib.import_module('src.simple_gnn_all_pruning_losses')
        self.helpers=self.m.base.load_simple_helpers()
        self.cases=pd.DataFrame([
            ('old','2018-01-01',['A','C'],['K.64'],'R'),
            ('ab','2019-01-01',['A','B'],['C.10.11'],'R'),
            ('c','2019-02-01',['C'],['C.20.11'],'R'),
            ('d','2019-03-01',['D'],[],'R'),
            ('target','2020-01-01',['A','B','C'],['FUTURE'],'R'),
        ],columns=['case_id','date','companies','sectors','regulation'])
        self.cases['date']=pd.to_datetime(self.cases.date)
        self.cases['year']=self.cases.date.dt.year
        self.e=self.m.base.prepare_example(self.cases,2020,1,self.helpers)

    def test_uniform_sampling_uses_each_policy_without_cross_contamination(self):
        expected={'none':([1,2,6,3,7,11],[1,1,1,0,0,0]),
                  'section':([1,2,6],[1,1,1]), 'division':([1],[1]),
                  'class':([1],[1]), 'jaccard_025':([1],[1]),
                  'division_or_unknown':([1,3,7,11],[1,0,0,0]),
                  'division_or_repeat':([1,2],[1,1])}
        for policy,(want_keys,want_labels) in expected.items():
            with self.subTest(policy=policy):
                keys,labels=self.m.sample_policy(self.e,policy)
                self.assertEqual(keys.tolist(),want_keys)
                self.assertEqual(labels.tolist(),want_labels)
        with self.assertRaises(ValueError):self.m.sample_policy(self.e,'unknown')

    def test_evaluation_keeps_correct_denominator_for_all_policies(self):
        model=self.helpers['TemporalGraphModel']()
        for p in model.parameters():torch.nn.init.zeros_(p)
        models={(p,'bce'):model for p in self.m.POLICIES}
        rows,pred=self.m.evaluate_all(self.e,models,'fixture')
        rows={r['policy']:r for r in rows}
        for policy,count,hits in [('none',6,3),('section',3,3),('division',1,1),
                                 ('class',1,1),('jaccard_025',1,1),
                                 ('division_or_unknown',4,1),('division_or_repeat',2,2)]:
            self.assertEqual(rows[policy]['candidates'],count)
            self.assertEqual(rows[policy]['positives'],3)
            self.assertEqual(rows[policy]['hits100'],hits)
            self.assertAlmostEqual(rows[policy]['recall100'],hits/3)

    def test_checkpoint_policy_and_loss_metadata_and_matched_initialization(self):
        torch.set_num_threads(2)
        keys,y=self.m.sample_policy(self.e,'none')
        with TemporaryDirectory() as tmp:
            entries=[self.m.fit_setting([(self.e,keys,y)],self.helpers,2020,1,'none',loss,
                                       Path(tmp),epochs=2) for loss in self.m.base.LOSSES]
            self.assertEqual(len({e['initial_sha256'] for e in entries}),1)
            self.assertEqual(len({e['samples_sha256'] for e in entries}),1)
            for loss,entry in zip(self.m.base.LOSSES,entries):
                loaded=self.m.load_setting(entry['checkpoint'],self.helpers,'none',loss,1,2020)
                pairs=torch.tensor([[0,1],[0,2]])
                with torch.no_grad():
                    a=entry['model'].score(entry['model'].encode(self.e['graphs'],4),pairs)
                    b=loaded.score(loaded.encode(self.e['graphs'],4),pairs)
                torch.testing.assert_close(a,b,rtol=0,atol=0)
                with self.assertRaises(ValueError):
                    self.m.load_setting(entry['checkpoint'],self.helpers,'division',loss,1,2020)

    def test_validation_selection_never_uses_test_hits(self):
        rows=[]
        for phase,policy,hits in [('validation','none',2),('validation','division',1),
                                  ('test','none',0),('test','division',100)]:
            row=dict(phase=phase,year=2020,window=1,policy=policy,loss='bce',hits100=hits,hits1000=hits)
            rows.append(row)
        selected=self.m.select_validation(pd.DataFrame(rows))
        self.assertEqual(selected['policy'],'none')


if __name__=='__main__':unittest.main()
