import unittest
import torch
from torch import nn
from state_gate import StateGateExtension, direction_gradients


class FixtureAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = nn.Parameter(torch.tensor([.1, -.2, .3]))
        self.b = nn.Parameter(torch.tensor(.2))
        self.scale = nn.Parameter(torch.tensor(.03))
    def norm(self, x):
        x=x.float()
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)
    def delta(self, x, h):
        return self.scale * self.norm(x)
    def gate(self,u):
        return .5*torch.tanh(self.norm(u)@self.g+self.b).unsqueeze(-1)
    def branch(self,h,u,visit):
        z=(h.float()+.125*(u.float()-h.float())+self.delta(u,h)).to(h.dtype)
        v=visit(z,1);d=v.float()-u.float()
        return (u.float()+self.gate(u)*d).to(u.dtype),d


def fixture():
    a=FixtureAdapter();h=torch.tensor([[1.,2.,3.]]);calls=[]
    def visit(x,j):
        calls.append(j)
        return x*1.2+.4
    return a,h,visit(h,0),visit,calls


class Tests(unittest.TestCase):
    def test_initial_equivalence_and_visits(self):
        for axis in ('state','gate'):
            a,h,u,v,c=fixture();base,delta=a.branch(h,u,v);c.clear()
            ext=StateGateExtension(axis);y,d=ext(a,h,u,v)
            self.assertTrue(torch.equal(y,base));self.assertTrue(torch.equal(d,delta));self.assertEqual(c,[1])
            self.assertEqual(sum(p.numel() for p in ext.parameters()),1)
    def test_gradient_and_effect(self):
        for axis in ('state','gate'):
            a,h,u,v,c=fixture();ext=StateGateExtension(axis);y,_=ext(a,h,u,v)
            y.sum().backward();self.assertGreater(abs(float(ext.adjustment.grad)),0)
            with torch.no_grad():ext.adjustment.fill_(.5)
            new,_=ext(a,h,u,v);self.assertFalse(torch.equal(y,new))
    def test_disable_and_axis_rejection(self):
        a,h,u,v,c=fixture();c.clear();y,d=StateGateExtension('state')(a,h,u,v,enabled=False)
        self.assertIs(y,u);self.assertIsNone(d);self.assertEqual(c,[])
        with self.assertRaises(ValueError):StateGateExtension('both')
    def test_direction_conflict_no_grad_mutation(self):
        p=nn.Parameter(torch.tensor([1.,2.]));p.grad=torch.tensor([9.,9.]);q=nn.Parameter(torch.tensor(2.))
        r=direction_gradients([('p',p),('q',q)],{'zh-my':p.sum()+q*0,'my-zh':-p.sum()+q*0})
        self.assertAlmostEqual(r['aggregate']['cosine'],-1.)
        self.assertIsNone(r['parameters']['q']['cosine']);self.assertTrue(torch.equal(p.grad,torch.tensor([9.,9.])))
        self.assertIsNone(q.grad)
    def test_direction_audit_rejects_missing_and_unused(self):
        p=nn.Parameter(torch.tensor(1.));q=nn.Parameter(torch.tensor(2.))
        with self.assertRaises(ValueError):direction_gradients([('p',p)],{'zh-my':p})
        with self.assertRaises(RuntimeError):direction_gradients([('p',p),('q',q)],{'zh-my':p,'my-zh':p})
        with self.assertRaises(ValueError):direction_gradients([('p',p),('p2',p)],{'zh-my':p,'my-zh':p})
        with self.assertRaises(ValueError):direction_gradients([('p',p)],{'zh-my':p*float('nan'),'my-zh':p})
    def test_actual_extension_direction_audit(self):
        for axis in ('state','gate'):
            a,h,u,v,c=fixture();ext=StateGateExtension(axis);y,_=ext(a,h,u,v);z,_=ext(a,2*h,2*u,v)
            r=direction_gradients(ext.named_parameters(),{'zh-my':y.square().mean(),'my-zh':z.square().mean()})
            self.assertGreater(r['aggregate']['zh_my_norm'],0);self.assertGreater(r['aggregate']['my_zh_norm'],0)
            self.assertIsNone(ext.adjustment.grad)
            print(axis, r['aggregate'])

if __name__=='__main__':unittest.main()
