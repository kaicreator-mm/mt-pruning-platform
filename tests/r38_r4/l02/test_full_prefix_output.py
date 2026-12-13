import unittest,torch
from torch import nn
from full_prefix_output import adapted_block,run_blocks

def rot(z,c,s):
    u,v=z.chunk(2,-1);return z*c+torch.cat((-v,u),-1)*s
class FakeBlock(nn.Module):
    def __init__(self):
        super().__init__();self.n1=self.n2=self.qn=self.kn=nn.Identity()
        self.q=lambda x:torch.cat((x,x),-1)
        self.k=lambda x:x[...,:512]
        self.v=lambda x:x[...,512:1024]
        self.o=lambda x:x[...,:2048]*.125
        self.mlp=lambda x:x*.0625
    def forward(self,x):
        b,n,_=x.shape;y=self.n1(x);q=self.qn(self.q(y).reshape(b,n,32,128).transpose(1,2));k=self.kn(self.k(y).reshape(b,n,4,128).transpose(1,2));v=self.v(y).reshape(b,n,4,128).transpose(1,2)
        inv=1./(11158840.0**(torch.arange(0,128,2,device=x.device,dtype=torch.float32)/128));t=torch.arange(n,device=x.device,dtype=torch.float32)[:,None]*inv;emb=torch.cat((t,t),-1)
        c=emb.cos().to(x.dtype);s=emb.sin().to(x.dtype);q=rot(q,c,s);k=rot(k,c,s).repeat_interleave(8,dim=1);v=v.repeat_interleave(8,dim=1)
        a=q@k.transpose(-2,-1)*128**-0.5;a=a.masked_fill(torch.ones((n,n),device=x.device,dtype=torch.bool).triu(1),float('-inf'));z=(a.softmax(-1,dtype=torch.float32).to(x.dtype)@v).transpose(1,2).contiguous().reshape(b,n,-1)
        x=x+self.o(z);return x+self.mlp(self.n2(x))
class Adapter(nn.Module):
    def __init__(self):
        super().__init__();self.down=nn.Linear(2048,4,bias=False);self.up=nn.Linear(4,2048,bias=False);nn.init.zeros_(self.up.weight)
    def forward(self,x):return x+self.up(self.down(x))
class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9);self.x=torch.randn(1,3,2048);self.b=FakeBlock();self.a=Adapter();self.bs=[nn.Identity() for _ in range(48)];self.bs[23]=self.b
    def test_zero_parity(self):self.assertTrue(torch.equal(adapted_block(self.b,self.x,self.a,rot),self.b(self.x)))
    def test_nonrepeat_parity(self):self.assertTrue(torch.equal(run_blocks(self.bs,self.x,self.a,rot,layer=23,repeat=False,training=False),self.b(self.x)))
    def test_repeat_parity(self):self.assertTrue(torch.equal(run_blocks(self.bs,self.x,self.a,rot,layer=23,repeat=True,training=False),self.b(self.b(self.x))))
    def test_checkpoint_gradient(self):
        nn.init.normal_(self.a.up.weight,std=.01)
        for repeat in (False,True):
            self.a.zero_grad();v=run_blocks(self.bs,self.x,self.a,rot,layer=23,repeat=repeat,training=False);v.square().mean().backward();g=[p.grad.clone() for p in self.a.parameters()]
            self.a.zero_grad();w=run_blocks(self.bs,self.x,self.a,rot,layer=23,repeat=repeat,training=True);w.square().mean().backward()
            self.assertTrue(torch.equal(v,w));self.assertTrue(all(torch.equal(a,b.grad) for a,b in zip(g,self.a.parameters())));self.assertGreater(sum(float(p.grad.norm()) for p in self.a.parameters()),0)
    def test_causal_fixture(self):
        nn.init.normal_(self.a.up.weight,std=.01);z=self.x.clone();z[:,2:]+=7
        a=adapted_block(self.b,self.x,self.a,rot);b=adapted_block(self.b,z,self.a,rot)
        self.assertTrue(torch.equal(a[:,:2],b[:,:2]))
    def test_invalid_layer(self):self.assertRaises(ValueError,run_blocks,self.bs,self.x,self.a,rot,layer=48,repeat=False,training=False)
if __name__=='__main__':unittest.main()
