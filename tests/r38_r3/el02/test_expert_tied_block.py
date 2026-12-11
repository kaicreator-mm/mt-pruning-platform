import unittest
import torch
from torch import nn
from test_visit_attention import Base as AttentionBase,Norm
from test_visit_router import Base as MoEBase
from expert_tied_block import ExpertTiedBlock

class Block(AttentionBase):
    def __init__(self):
        super().__init__();self.n2=Norm(2048);self.mlp=MoEBase()
    def forward(self,x):
        z=super().forward(x);return z+self.mlp(self.n2(z))

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23);self.b=Block();self.x=torch.randn(1,3,2048)
    def test_zero_and_off_all_axes(self):
        for axis in ('control','router','attention','combined'):
            a=ExpertTiedBlock(axis);ref=self.b(self.x)
            for visit in (0,1):
                self.assertTrue(torch.equal(a(self.b,self.x,visit=visit),ref))
                self.assertTrue(torch.equal(a(self.b,self.x,visit=visit,enabled=False),ref))
    def test_two_visit_gradient_shared_storage(self):
        a=ExpertTiedBlock('combined');ref=self.b(self.x).detach()
        ptr={n:t.data_ptr() for n,t in self.b.named_buffers()}
        ver={n:t._version for n,t in self.b.named_buffers()}
        opt=torch.optim.SGD(a.parameters(),lr=.005)
        first=a(self.b,self.x,visit=0);second=a(self.b,first,visit=1)
        self.assertTrue(torch.equal(second,self.b(first)))
        second.square().mean().backward()
        self.assertGreater(a.router.B.grad.norm().item(),0)
        for d in a.attention.deltas.values():self.assertGreater(d.B.grad.norm().item(),0)
        for p in a.norm.delta.values():self.assertGreater(p.grad.norm().item(),0)
        opt.step()
        self.assertFalse(torch.equal(second,a(self.b,first,visit=1)))
        self.assertTrue(torch.equal(ref,a(self.b,self.x,visit=0)))
        self.assertEqual(ptr,{n:t.data_ptr() for n,t in self.b.named_buffers()})
        self.assertEqual(ver,{n:t._version for n,t in self.b.named_buffers()})
        self.assertEqual(sum(p.numel() for p in a.parameters()),82432)
        self.assertFalse(any(k.startswith('block.') or 'packed' in k for k in a.state_dict()))
    def test_observers_and_prefix(self):
        a=ExpertTiedBlock('combined')
        with torch.no_grad():
            a.attention.deltas['k'].B.fill_(.002)
            a.router.B.fill_(.002)
            kv=[];routes=[]
            y=a(self.b,self.x,visit=1,observe_kv=lambda *v:kv.append(v),observe_route=lambda *v:routes.append(v))
            self.assertEqual(kv[0][1].shape,(1,4,3,128));self.assertEqual(routes[0][1].shape,(3,8))
            self.assertEqual(kv[0][0],1);self.assertEqual(routes[0][0],1)
            torch.testing.assert_close(y[:,:2],a(self.b,self.x[:,:2],visit=1),atol=3e-5,rtol=3e-5)
    def test_single_axis_counts_and_invalid(self):
        for axis,count in [('control',0),('router',8448),('attention',69632),('combined',82432)]:
            self.assertEqual(sum(p.numel() for p in ExpertTiedBlock(axis).parameters()),count)
        with self.assertRaises(ValueError):ExpertTiedBlock('norm')
        with self.assertRaises(ValueError):ExpertTiedBlock('router')(self.b,self.x,visit=2)

if __name__=='__main__':unittest.main()
