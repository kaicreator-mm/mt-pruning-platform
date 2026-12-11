import unittest
import torch
from torch import nn
from torch.nn import functional as F
from visit_router import VisitRouter,moe_visit

class Bank(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer('packed',torch.linspace(.1,1,64));self.calls=[]
    def forward(self,x,i):
        self.calls.append(i);return x*self.packed[i].to(x.dtype)

class Base(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer('router',torch.randn(64,2048)*.02);self.register_buffer('bias',torch.linspace(-.15,.15,64));self.gate=Bank();self.up=Bank();self.down=Bank();self.shared=nn.Identity()
    def forward(self,x):
        shape=x.shape;v=x.reshape(-1,2048);p=F.linear(v.float(),self.router).sigmoid();ids=(p+self.bias).topk(8,dim=-1,sorted=False).indices
        weights=p.gather(1,ids);weights=weights/(weights.sum(-1,keepdim=True)+1e-20)*2.826
        z=torch.zeros_like(v)
        for i in ids.unique().tolist():
            row,slot=torch.where(ids==i);u=v[row];y=self.down(F.silu(self.gate(u,i))*self.up(u,i),i)
            z.index_add_(0,row,(y*weights[row,slot,None]).to(v.dtype))
        return (z+self.shared(v)).reshape(shape)

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3);self.base=Base();self.a=VisitRouter();self.x=torch.randn(1,3,2048)
    def test_zero_off_both_precisions(self):
        for dtype in (torch.float32,torch.float16):
            x=self.x.to(dtype);ref=self.base(x)
            for visit in (0,1):
                self.assertTrue(torch.equal(ref,moe_visit(self.base,x,self.a,visit=visit)))
            self.assertTrue(torch.equal(ref,moe_visit(self.base,x,self.a,visit=1,enabled=False)))
    def test_unbiased_weights(self):
        v=self.x.reshape(-1,2048);ids,w=self.a(v,self.base.router,self.base.bias,visit=1)
        p=F.linear(v,self.base.router).sigmoid();self.assertTrue(torch.equal(ids,(p+self.base.bias).topk(8,dim=-1,sorted=False).indices))
        raw=p.gather(1,ids);self.assertTrue(torch.equal(w,raw/(raw.sum(-1,keepdim=True)+1e-20)*2.826));self.assertTrue(torch.allclose(w.sum(-1),torch.full((3,),2.826)))
    def test_gradient_and_visit_isolation(self):
        orig=self.base(self.x).detach();saved={k:v.clone() for k,v in self.base.state_dict().items()};ptrs=[b.packed.data_ptr() for b in (self.base.gate,self.base.up,self.base.down)]
        opt=torch.optim.SGD(self.a.parameters(),lr=.1)
        y=moe_visit(self.base,self.x,self.a,visit=1);y.square().mean().backward()
        self.assertGreater(self.a.B.grad.norm().item(),0);self.assertEqual(self.a.A.grad.norm().item(),0);opt.step();opt.zero_grad()
        y=moe_visit(self.base,self.x,self.a,visit=1);y.square().mean().backward();self.assertGreater(self.a.A.grad.norm().item(),0)
        self.assertFalse(torch.equal(orig,y));self.assertTrue(torch.equal(orig,moe_visit(self.base,self.x,self.a,visit=0)));self.assertTrue(torch.equal(orig,moe_visit(self.base,self.x,self.a,visit=1,enabled=False)))
        self.assertEqual(ptrs,[b.packed.data_ptr() for b in (self.base.gate,self.base.up,self.base.down)]);self.assertTrue(all(torch.equal(v,self.base.state_dict()[k]) for k,v in saved.items()));self.assertEqual(sum(p.numel() for p in self.a.parameters()),8448)
        self.assertEqual(set(self.a.state_dict()),{'A','B'})
    def test_observe_and_invalid_visit(self):
        seen=[];moe_visit(self.base,self.x,self.a,visit=1,observe=lambda *v:seen.append(v));self.assertEqual(seen[0][1].shape,(3,8));self.assertEqual(seen[0][0],1)
        with self.assertRaises(ValueError):moe_visit(self.base,self.x,self.a,visit=2)
        with self.assertRaises(ValueError):self.a(self.x.reshape(-1,2048),self.base.router.requires_grad_(),self.base.bias,visit=0)

if __name__=='__main__':unittest.main()
