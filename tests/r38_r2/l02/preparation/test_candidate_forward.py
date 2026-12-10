import unittest
import torch
from torch import nn
from matched_loop import WindowAdapter, window_forward
from candidate_forward import Candidate
from matched_step import matched_step

class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks=nn.ModuleList(nn.Linear(8,8) for _ in range(48))
        for b in self.blocks:
            with torch.no_grad():
                b.weight.mul_(.02).add_(torch.eye(8));b.bias.mul_(.01)
        self.norm=nn.Identity();self.requires_grad_(False)

def fixture():
    torch.manual_seed(12)
    m=Base();a=WindowAdapter(width=8,rank=4)
    with torch.no_grad(): a.g.fill_(.1);a.b.fill_(.2)
    x=torch.randn(1,3,8)
    return m,a,x

class Tests(unittest.TestCase):
    def test_parity_and_visits(self):
        m,a,x=fixture()
        for w in ((3,3),(15,18)):
            baseline=window_forward(m,x,a,dict(window=w,mode='sequential_shared_block'))
            for axis,rank,visits in [('control',4,2),('rank',16,2),('depth',4,3),('depth',4,4),('state',4,2)]:
                c=Candidate(WindowAdapter,a.state_dict(),axis=axis,rank=rank,visits=visits);obs={}
                y=c(m,x,w,observe=obs)
                torch.testing.assert_close(y,baseline,atol=1e-6,rtol=1e-5)
                self.assertEqual(len(obs['block_calls']),48+(w[1]-w[0]+1)*(visits-1))
                self.assertEqual(sum(p.numel() for p in c.parameters()),2*8*rank+9+(visits-2 if axis=='depth' else int(axis=='state')))
    def test_step_and_freeze(self):
        for axis,rank,visits in [('rank',16,2),('depth',4,3),('state',4,2)]:
            m,a,x=fixture();c=Candidate(WindowAdapter,a.state_dict(),axis=axis,rank=rank,visits=visits)
            before={k:v.clone() for k,v in m.state_dict().items()};o=torch.optim.AdamW(c.parameters(),lr=.001,weight_decay=0)
            rows=[dict(group='a',role='fit',direction='zh-my',x=x),dict(group='b',role='fit',direction='my-zh',x=-x)]
            out=matched_step(m,c,o,rows,lambda m,c,r:c(m,r['x'],(15,18),grad=True).square().mean())
            self.assertEqual(out['status'],'ONE_UPDATE_COMPLETED');self.assertTrue(all(torch.equal(v,before[k]) for k,v in m.state_dict().items()))
            self.assertTrue(all(int(s['step'])==1 for s in o.state.values()))
            self.assertIsNotNone(out['direction_cosine'])
    def test_disabled(self):
        m,a,x=fixture();c=Candidate(WindowAdapter,a.state_dict(),axis='depth',visits=4);obs={}
        y=c(m,x,(15,18),enabled=False,observe=obs)
        ref=window_forward(m,x,a,dict(window=None,mode='unused'))
        self.assertTrue(torch.equal(y,ref));self.assertEqual(len(obs['block_calls']),48)
    def test_reject(self):
        m,a,x=fixture()
        for cfg in [dict(axis='rank',rank=16,visits=3),dict(axis='gate'),dict(axis='control',rank=16),dict(axis='depth',visits=2)]:
            with self.assertRaises(ValueError):Candidate(WindowAdapter,a.state_dict(),**cfg)
        c=Candidate(WindowAdapter,a.state_dict(),axis='control')
        with self.assertRaises(ValueError):c(m,x,(1,2))

if __name__=='__main__':unittest.main()
