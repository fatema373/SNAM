import unittest
import numpy as np
import pandas as pd
import torch
from src import joint_models as jm
from src.literature_winners import make_example,pair_features,pairs_tensor
from src.temporal_residual import graph_sequence
from src import full_population as fp


class JointModelTests(unittest.TestCase):
    def test_parallel_metadata_writes_use_distinct_temporary_files(self):
        import tempfile,json
        from pathlib import Path
        from concurrent.futures import ThreadPoolExecutor
        from src.joint_experiment import atomic_json
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'manifest.json'
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda i:atomic_json(path,dict(value=i)),range(100)))
            self.assertIn(json.loads(path.read_text())['value'],range(100))
            self.assertEqual(list(Path(folder).glob('*.tmp')),[])

    def data(self):
        rows=[('a',2017,['A','B'],['C.10']),('b',2018,['B','C'],['C.10']),
              ('c',2019,['C','D'],['K.64']),('future',2020,['A','C'],['F.41']),
              ('again',2020,['A','B'],['C.10'])]
        c=pd.DataFrame(rows,columns=['case_id','year','companies','sectors'])
        c['date']=pd.to_datetime(c.year.astype(str)+'-06-01')
        c['sector_labels_raw']=[['Food manufacturing'],['Food manufacturing'],['Financial services'],['Future text'],['Future text']]
        return c,make_example(c,2020)

    def test_joint_samples_preserve_both_prior_task_populations(self):
        c,e=self.data()
        s=jm.joint_sample(c,e,42)
        first=s['keys'][~s['repeat']];repeat=s['keys'][s['repeat']]
        self.assertFalse(set(first)&set(e['linked']))
        self.assertEqual(set(repeat),set(e['linked']))
        self.assertEqual(set(s['keys'][s['y']==1]),e['positive_all'])
        self.assertEqual(len(s['keys']),len(set(s['keys'])))
        self.assertAlmostEqual(s['weight'][~s['repeat']].sum(),s['weight'][s['repeat']].sum())

    def test_two_task_heads_share_graph_encoder_and_are_symmetric(self):
        c,e=self.data();g=graph_sequence(c,e['names'],2020,3)
        pairs=torch.tensor([[0,2],[0,1]]);x=torch.ones(2,11);repeat=torch.tensor([False,True])
        model=jm.JointPredictor('temporal_two',hidden=8).eval()
        h=model.encode(e,g)
        score=model.score(e,pairs,x,repeat,h)
        self.assertTrue(torch.allclose(score,model.score(e,pairs.flip(1),x,repeat,h)))
        score.sum().backward()
        self.assertGreater(model.heads[0][-1].weight.grad.abs().sum().item(),0)
        self.assertGreater(model.heads[1][-1].weight.grad.abs().sum().item(),0)
        self.assertGreater(model.encoder.recurrent.weight_hh.grad.abs().sum().item(),0)
        before=score.detach().clone()
        with torch.no_grad():model.heads[1][-1].bias.add_(1)
        after=model.score(e,pairs,x,repeat,h)
        self.assertAlmostEqual((after-before)[0].item(),0)
        self.assertAlmostEqual((after-before)[1].item(),1,places=6)

    def test_text_graph_depends_on_edges_text_and_learns(self):
        c,e=self.data();pairs=torch.tensor([[0,2],[1,3]])
        m=jm.JointPredictor('text_graph',hidden=8).eval();x=torch.ones(2,11);r=torch.zeros(2,dtype=torch.bool)
        score=m.score(e,pairs,x,r,m.encode(e,[]))
        changed=dict(e,adj=torch.eye(e['n']).to_sparse())
        self.assertFalse(torch.allclose(score,m.score(changed,pairs,x,r,m.encode(changed,[]))))
        changed=dict(e,x=e['x'].clone());changed['x'][:,:64]=0
        self.assertFalse(torch.allclose(score,m.score(changed,pairs,x,r,m.encode(changed,[]))))
        score.sum().backward()
        self.assertGreater(m.conv1.weight.grad.abs().sum().item(),0)

    def test_transformer_cache_exactly_matches_full_pair_conditioning(self):
        torch.manual_seed(42)
        c,e=self.data();pairs=pairs_tensor(e,np.array([1,2,3,6,7,11]))
        model=jm.JointPredictor('transformer',hidden=32).eval()
        x=torch.tensor(pair_features(e,np.array([1,2,3,6,7,11])),dtype=torch.float32)
        repeat=torch.tensor([True,False,False,True,False,True])
        with torch.no_grad():
            full=model.score(e,pairs,x,repeat,None,cached=False)
            cache=model.encode(e,[])
            fast=model.score(e,pairs,x,repeat,cache,cached=True)
            self.assertTrue(torch.allclose(full,fast,atol=1e-6,rtol=1e-6))
            self.assertTrue(torch.allclose(full,model.score(e,pairs.flip(1),x,repeat,None,cached=False),atol=1e-6))
        model.train();model.score(e,pairs,x,repeat,None,cached=False).sum().backward()
        self.assertGreater(model.dynamic.cooccurrence[0].weight.grad.abs().sum().item(),0)
        self.assertGreater(model.dynamic.transformer.layers[0].self_attn.in_proj_weight.grad.abs().sum().item(),0)

    def test_three_view_ranking_matches_direct_arrays(self):
        from src.joint_experiment import three_curves
        from sklearn.metrics import average_precision_score
        first=np.array([.1,.3,.2,.9]);first_pos=np.array([.3])
        repeat=np.array([.4,.8,.5]);repeat_pos=np.array([.8])
        offsets=[-3.,0.,3.]
        levels=fp.score_levels(np.r_[first_pos,*[repeat_pos+d for d in offsets]])
        first_counts=fp.count_at_levels(first,levels)
        for offset in offsets:
            curves=three_curves(first_pos,repeat_pos,levels,first_counts,repeat,offset,len(first))
            self.assertAlmostEqual(curves['first_time']['average_precision'],average_precision_score([0,1,0,0],first))
            self.assertAlmostEqual(curves['repeat']['average_precision'],average_precision_score([0,1,0],repeat+offset))
            self.assertAlmostEqual(curves['combined']['average_precision'],average_precision_score([0,1,0,0,0,1,0],np.r_[first,repeat+offset]))

    def test_joint_evaluator_matches_full_arrays_and_exports_all_decisions(self):
        import tempfile
        from pathlib import Path
        from sklearn.metrics import average_precision_score,f1_score
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from src.joint_experiment import evaluate,score
        c,e=self.data();s=jm.joint_sample(c,e,42)
        baseline=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=1000)).fit(s['x'],s['y'])
        entry=dict(kind='logistic',window=0,baseline=baseline)
        with tempfile.TemporaryDirectory() as folder:
            val=evaluate(entry,e,[],dict(phase='validation'),Path(folder)/'val.json','test')
            choice=dict(repeat_offset=val['repeat_offset'],thresholds=val['thresholds'])
            result=evaluate(entry,e,[],dict(phase='test'),Path(folder)/'test.json','test',choice)
            for view in ['first_time','repeat','combined']:
                first=np.concatenate(list(fp.candidate_batches(e,'first_time')))
                repeat=e['linked']
                keys=first if view=='first_time' else repeat if view=='repeat' else np.r_[first,repeat]
                old=np.isin(keys,e['linked']);values=baseline.decision_function(pair_features(e,keys))+old*choice['repeat_offset']
                labels=np.isin(keys,np.array(sorted(e['positive_all'])))
                self.assertAlmostEqual(result['metrics'][view]['average_precision'],average_precision_score(labels,values))
                self.assertAlmostEqual(result['metrics'][view]['f1'],f1_score(labels,values>=choice['thresholds'][view]))
                exported=pd.read_parquet(Path(folder)/f'test.{view}.predicted.parquet')
                self.assertEqual(set(exported.key),set(keys[values>=choice['thresholds'][view]]))


if __name__=='__main__':unittest.main()
