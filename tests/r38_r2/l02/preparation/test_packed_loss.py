import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from matched_loop import WindowAdapter, window_forward
from candidate_forward import Candidate
from test_candidate_forward import Base
from packed_loss import make_loss
from training_ledger import TrainingLedger, canonical, sha
from segment_train import run_segment


class PackedFixture(Base):
    def __init__(self):
        super().__init__()
        self.register_buffer('emb',torch.randn(17,8))
        self.register_buffer('head',torch.randn(17,8))
        self.emb_kind='fixture'
    def logits(self,x): return F.linear(x,self.head).float()


def setup():
    torch.manual_seed(42);m=PackedFixture();a=WindowAdapter(width=8,rank=4)
    with torch.no_grad():a.g.fill_(.1);a.b.fill_(.2)
    c=Candidate(WindowAdapter,a.state_dict(),axis='control')
    row=dict(group='g',role='fit',direction='zh-my',ids=[1,4,7,9,3],start=3)
    return m,a,c,row


def decode(x,kind):
    if kind!='fixture':raise ValueError('kind')
    return x


class Tests(unittest.TestCase):
    def test_exact_l01_response_objective(self):
        m,a,c,row=setup();obs=[];loss=make_loss(decode,(15,18),width=8,vocab=17,observe=obs.append)(m,c,row)
        x=torch.tensor([row['ids']]);h=m.emb[x];y=window_forward(m,h,a,dict(window=(15,18),mode='sequential_shared_block'),grad=True)
        expected=F.cross_entropy(m.logits(y[:,2:-1]).reshape(-1,17),x[0,3:])
        self.assertTrue(torch.equal(loss,expected));self.assertEqual(obs[0]['response_tokens'],2);self.assertEqual(obs[0]['block_calls'],52)
        loss.backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in c.parameters()))
    def test_fit_boundary_and_vocab(self):
        m,a,c,row=setup();fn=make_loss(decode,(3,3),width=8,vocab=17)
        for change in ({'role':'selection'},{'start':0},{'start':5},{'ids':[1,2,3,4,17]},{'ids':[1,2,3,4,-1]}):
            with self.assertRaises(ValueError):fn(m,c,{**row,**change})
    def test_segment_actual_ce(self):
        m,a,c,row=setup();c=Candidate(WindowAdapter,a.state_dict(),axis='depth',visits=3)
        opt=torch.optim.AdamW(c.parameters(),lr=.001,weight_decay=0)
        fit={'g':row,'h':{**row,'group':'h','direction':'my-zh','ids':[2,4,5,6,8]}}
        schedule=[[dict(group=k,row_sha256=sha(canonical(v))) for k,v in fit.items()]]
        before={k:v.clone() for k,v in m.state_dict().items()};obs=[]
        with tempfile.TemporaryDirectory() as t:
            l=TrainingLedger(Path(t)/'run',{'arm':'depth3-fixture'},[sha(canonical(s)) for s in schedule],create=True)
            out=run_segment(l,m,c,opt,schedule,fit,make_loss(decode,(15,18),width=8,vocab=17,observe=obs.append),updates=1)
            self.assertEqual(out['end'],1);self.assertEqual(len(l.scan()[0]),1)
        self.assertEqual([r['block_calls'] for r in obs],[56,56]);self.assertTrue(all(torch.equal(v,before[k]) for k,v in m.state_dict().items()))
        self.assertTrue(all(int(s['step'])==1 for s in opt.state.values()))

if __name__=='__main__':unittest.main()
