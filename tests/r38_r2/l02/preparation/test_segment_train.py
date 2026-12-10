import copy
import tempfile
import unittest
from pathlib import Path
import torch
from matched_loop import WindowAdapter
from candidate_forward import Candidate
from test_candidate_forward import fixture
from training_ledger import TrainingLedger, canonical, sha
from segment_train import run_segment


def setup():
    model,adapter,_=fixture()
    c=Candidate(WindowAdapter,adapter.state_dict(),axis='depth',visits=3)
    opt=torch.optim.AdamW(c.parameters(),lr=.001,weight_decay=0)
    fit={str(i):dict(group=str(i),role='fit',direction=d,ids=[i+1,2,3],start=1) for i,d in enumerate(('zh-my','my-zh','zh-my','my-zh'))}
    schedules=[[dict(group=str(i),row_sha256=sha(canonical(fit[str(i)]))) for i in pair] for pair in ((0,1),(2,3))]
    return model,c,opt,fit,schedules


def loss(m,c,r):
    x=torch.tensor(r['ids'],dtype=torch.float32).reshape(1,-1,1).expand(-1,-1,8)*.1
    return c(m,x,(15,18),grad=True)[:,r['start']-1:-1].square().mean()


class Tests(unittest.TestCase):
    def test_segment_resume_equivalence(self):
        with tempfile.TemporaryDirectory() as t:
            m,c,o,fit,s=setup(); binding={'plan':'fixture','arm':'depth3'}; pins=[sha(canonical(x)) for x in s]
            l=TrainingLedger(Path(t)/'full',binding,pins,create=True)
            out=run_segment(l,m,c,o,s,fit,loss,updates=2);self.assertEqual(out['end'],2)
            m2,c2,o2,_,_=setup();p=TrainingLedger(Path(t)/'split',binding,pins,create=True)
            run_segment(p,m2,c2,o2,s,fit,loss,updates=1)
            m3,c3,o3,_,_=setup();out=run_segment(p,m3,c3,o3,s,fit,loss,updates=1)
            self.assertEqual(out['start'],1);self.assertEqual(out['end'],2)
            self.assertTrue(all(torch.equal(v,c3.state_dict()[k]) for k,v in c.state_dict().items()))
            self.assertTrue(all(int(x['step'])==2 for x in o3.state.values()))
    def test_reject_drift_before_reserve(self):
        with tempfile.TemporaryDirectory() as t:
            m,c,o,fit,s=setup();l=TrainingLedger(Path(t)/'run',{},[sha(canonical(x)) for x in s],create=True)
            bad=copy.deepcopy(fit);bad['2']['ids'][0]=99
            with self.assertRaises(ValueError):run_segment(l,m,c,o,s,bad,loss,updates=2)
            with self.assertRaises(ValueError):run_segment(l,m,c,o,s[::-1],fit,loss,updates=1)
            with self.assertRaises(ValueError):run_segment(l,m,c,o,s,fit,loss,updates=3)
            self.assertEqual(l.scan()[0],[])
    def test_failed_step_is_consumed(self):
        with tempfile.TemporaryDirectory() as t:
            m,c,o,fit,s=setup();l=TrainingLedger(Path(t)/'run',{},[sha(canonical(x)) for x in s],create=True)
            with self.assertRaises(ValueError):run_segment(l,m,c,o,s,fit,lambda m,c,r:loss(m,c,r)*float('nan'),updates=1)
            with self.assertRaisesRegex(ValueError,'HOLD'):run_segment(l,m,c,o,s,fit,loss,updates=1)

if __name__=='__main__':unittest.main()
