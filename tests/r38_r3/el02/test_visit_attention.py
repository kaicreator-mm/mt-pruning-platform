import unittest
import torch
from torch import nn
from torch.nn import functional as F
from visit_attention import VisitAttention,SHAPES

class Dense(nn.Module):
    def __init__(self,shape):
        super().__init__();self.register_buffer('weight',torch.randn(*shape)*.01);self.adapt=False
    def forward(self,x):return F.linear(x,self.weight)

class Norm(nn.Module):
    def __init__(self,n):
        super().__init__();self.register_buffer('weight',torch.ones(n))
    def forward(self,x):
        z=x.float();return (z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-5)*self.weight).to(x.dtype)

class Base(nn.Module):
    def __init__(self):
        super().__init__();self.n1=Norm(2048);self.qn=Norm(128);self.kn=Norm(128)
        for name,shape in SHAPES.items():setattr(self,name,Dense(shape))
    def forward(self,x):
        b,n,_=x.shape;y=self.n1(x);q=self.qn(self.q(y).reshape(b,n,32,128).transpose(1,2));k=self.kn(self.k(y).reshape(b,n,4,128).transpose(1,2));v=self.v(y).reshape(b,n,4,128).transpose(1,2)
        inv=1./(11158840.0**(torch.arange(0,128,2,device=x.device,dtype=torch.float32)/128));t=torch.arange(n,device=x.device,dtype=torch.float32)[:,None]*inv;emb=torch.cat((t,t),-1)
        c=emb.cos().to(x.dtype);s=emb.sin().to(x.dtype)
        def rot(x):
            a,b=x.chunk(2,-1);return x*c+torch.cat((-b,a),-1)*s
        q=rot(q);k=rot(k).repeat_interleave(8,dim=1);v=v.repeat_interleave(8,dim=1)
        a=q@k.transpose(-2,-1)*128**-0.5;a=a.masked_fill(torch.ones((n,n),device=x.device,dtype=torch.bool).triu(1),float('-inf'));z=(a.softmax(-1,dtype=torch.float32).to(x.dtype)@v).transpose(1,2).contiguous().reshape(b,n,-1)
        return x+self.o(z)

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3);self.base=Base();self.a=VisitAttention();self.x=torch.randn(1,4,2048)
    def test_zero_and_off(self):
        for dtype in (torch.float32,torch.float16):
            self.base.to(dtype=dtype);x=self.x.to(dtype);ref=self.base(x)
            for visit in (0,1):self.assertTrue(torch.equal(ref,self.a(self.base,x,visit=visit)))
            self.assertTrue(torch.equal(ref,self.a(self.base,x,visit=1,enabled=False)))
    def test_gradient_and_storage(self):
        ref=self.base(self.x);ptrs={n:b.data_ptr() for n,b in self.base.named_buffers()};versions={n:b._version for n,b in self.base.named_buffers()}
        opt=torch.optim.SGD(self.a.parameters(),lr=.1)
        y=self.a(self.base,self.x,visit=1);y.square().mean().backward()
        for d in self.a.deltas.values():
            self.assertGreater(d.B.grad.norm().item(),0);self.assertEqual(d.A.grad.norm().item(),0)
        opt.step();opt.zero_grad();y=self.a(self.base,self.x,visit=1);y.square().mean().backward()
        for d in self.a.deltas.values():self.assertGreater(d.A.grad.norm().item(),0)
        self.assertFalse(torch.equal(y,ref));self.assertTrue(torch.equal(ref,self.a(self.base,self.x,visit=0)));self.assertTrue(torch.equal(ref,self.a(self.base,self.x,visit=1,enabled=False)))
        self.assertEqual(ptrs,{n:b.data_ptr() for n,b in self.base.named_buffers()});self.assertEqual(versions,{n:b._version for n,b in self.base.named_buffers()});self.assertEqual(sum(p.numel() for p in self.a.parameters()),69632);self.assertEqual(len(self.a.state_dict()),8)
    def test_causal_prefix_and_visit_kv(self):
        with torch.no_grad():
            self.a.deltas['k'].B.fill_(.01);self.a.deltas['v'].B.fill_(.01)
            seen=[];ref=self.a(self.base,self.x,visit=0,observe=lambda *v:seen.append(v));y=self.a(self.base,self.x,visit=1,observe=lambda *v:seen.append(v))
            prefix=self.a(self.base,self.x[:,:3],visit=1)
            torch.testing.assert_close(y[:,:3],prefix,atol=2e-5,rtol=2e-5)
            self.assertEqual(seen[0][1].shape,(1,4,4,128));self.assertEqual([s[0] for s in seen],[0,1]);self.assertFalse(torch.equal(seen[0][1],seen[1][1]));self.assertFalse(torch.equal(seen[0][2],seen[1][2]));self.assertFalse(torch.equal(ref,y))
    def test_reject_invalid(self):
        with self.assertRaises(ValueError):self.a(self.base,self.x,visit=2)
        with self.assertRaises(ValueError):self.a(self.base,self.x[:,:,:16],visit=1)
        self.base.q.adapt=True
        with self.assertRaises(ValueError):self.a(self.base,self.x,visit=1)

if __name__=='__main__':unittest.main()
