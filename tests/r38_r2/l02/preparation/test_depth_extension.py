import unittest
import torch
from torch import nn
from depth_extension import DepthExtension


class Adapter(nn.Module):
    # Small synthetic analogue of the original L01 transition; not Hy-MT3.
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.03))
        self.gate = nn.Parameter(torch.tensor(.2))
    def delta(self, feature, anchor):
        return self.weight * feature
    def branch(self,h,u,visit,mode,enabled):
        assert mode == 'sequential_shared_block' and enabled
        v=visit(h+.125*(u-h)+self.delta(u,h),1)
        d=v-u
        return u+.5*torch.tanh(self.gate)*d,d


class DepthTest(unittest.TestCase):
    def setup_case(self):
        a=Adapter();h=torch.tensor([[1.,2.,3.]]);calls=[]
        def visit(x,j):
            calls.append(j)
            return x*1.2+.4
        u=visit(h,0)
        return a,h,u,visit,calls
    def test_initial_parity_and_visit_counts(self):
        for n in (2,3,4):
            a,h,u,v,c=self.setup_case();expected,_=a.branch(h,u,v,'sequential_shared_block',True);c.clear()
            e=DepthExtension(n);actual,ids=e(a,h,u,v)
            self.assertTrue(torch.equal(actual,expected));self.assertEqual(ids,tuple(range(1,n)));self.assertEqual(c,list(range(1,n)))
            self.assertEqual(sum(p.numel() for p in e.parameters()),n-2)
    def test_gates_can_learn(self):
        a,h,u,v,c=self.setup_case();e=DepthExtension(4);y,_=e(a,h,u,v);y.sum().backward()
        self.assertTrue(torch.isfinite(e.extra_gate.grad).all());self.assertTrue(torch.all(e.extra_gate.grad.abs()>0))
    def test_active_extension_changes_output(self):
        a,h,u,v,c=self.setup_case();e=DepthExtension(3);base,_=e(a,h,u,v)
        with torch.no_grad():e.extra_gate[0]=.3
        actual,_=e(a,h,u,v);self.assertFalse(torch.equal(base,actual))
    def test_disabled_skips_visits(self):
        a,h,u,v,c=self.setup_case();e=DepthExtension(4);c.clear();y,ids=e(a,h,u,v,extra_enabled=False)
        self.assertEqual(c,[1]);self.assertEqual(ids,(1,));c.clear();y,ids=e(a,h,u,v,enabled=False);self.assertIs(y,u);self.assertEqual(c,[]);self.assertEqual(ids,())
    def test_invalid_visit_count(self):
        for n in (1,5,8):
            with self.assertRaises(ValueError):DepthExtension(n)

if __name__=='__main__':unittest.main()
