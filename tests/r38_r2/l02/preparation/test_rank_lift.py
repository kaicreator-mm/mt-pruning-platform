import unittest
import torch
from torch.nn import functional as F
from rank_lift import lift_adapter_state


def state():
    r=torch.Generator().manual_seed(42)
    return {'A':torch.randn(4,2048,generator=r)*.02,'B':torch.randn(2048,4,generator=r)*.02,'g':torch.randn(2048,generator=r)*.01,'b':torch.tensor(.2)}


def delta(s,x):
    v=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)
    d=F.linear(F.linear(v,s['A']),s['B'])
    limit=.1*torch.linalg.vector_norm(x,dim=-1,keepdim=True)
    return d*torch.minimum(torch.ones_like(limit),limit/torch.linalg.vector_norm(d,dim=-1,keepdim=True).clamp_min(1e-12))


class RankLiftTest(unittest.TestCase):
    def test_function_and_parameter_count(self):
        s=state();x=torch.randn(2,7,2048,generator=torch.Generator().manual_seed(7))
        for r in (4,16,32,64):
            q=lift_adapter_state(s,r,seed=17)
            self.assertEqual(sum(t.numel() for t in q.values()),2*2048*r+2049)
            torch.testing.assert_close(delta(q,x),delta(s,x),atol=1e-7,rtol=1e-5)
            for k in ('g','b'):self.assertTrue(torch.equal(s[k],q[k]))
            self.assertTrue(torch.equal(s['A'],q['A'][:4]));self.assertTrue(torch.equal(s['B'],q['B'][:,:4]))
            self.assertEqual(int(torch.count_nonzero(q['B'][:,4:])),0)
    def test_new_columns_can_learn(self):
        q={k:v.requires_grad_() for k,v in lift_adapter_state(state(),16,seed=17).items()}
        x=torch.randn(2,7,2048,generator=torch.Generator().manual_seed(7))
        (delta(q,x)*torch.tanh(x@q['g']+q['b']).unsqueeze(-1)).sum().backward()
        self.assertGreater(float(q['B'].grad[:,4:].norm()),0)
        self.assertEqual(float(q['A'].grad[4:].norm()),0)
    def test_no_mutation_and_reproducibility(self):
        s=state();a=lift_adapter_state(s,16,seed=17);b=lift_adapter_state(s,16,seed=17);c=lift_adapter_state(s,16,seed=18)
        self.assertTrue(torch.equal(a['A'],b['A']));self.assertFalse(torch.equal(a['A'],c['A']))
        a['A'][0,0]=999;self.assertNotEqual(float(s['A'][0,0]),999)
    def test_fail_closed(self):
        s=state()
        for target in (2,8,128):
            with self.assertRaises(ValueError):lift_adapter_state(s,target,seed=17)
        for bad in ({**s,'b':torch.tensor(float('nan'))},{**s,'B':s['B'].half()},{**s,'g':torch.zeros(3)},{**s,'extra':torch.zeros(1)}):
            with self.assertRaises(ValueError):lift_adapter_state(bad,16,seed=17)

if __name__=='__main__':unittest.main()
