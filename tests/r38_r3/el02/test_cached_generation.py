import unittest
import torch
from torch import nn
from test_visit_attention import Base as AttentionBase,Norm
from test_visit_router import Base as MoEBase
from visit_attention import SHAPES
from loop_window import LoopWindow
from matched_loop import WindowAdapter
from cached_window import CachedWindow
from cached_generation import greedy_cached

class Projection(nn.Module):
    # Distinct rank-one synthetic matrices, evaluated without materializing dense weights.
    def __init__(self,shape,dtype):
        super().__init__();out,inp=shape
        self.register_buffer('weight',(torch.randn(out,1)*(.02/inp)).to(dtype).expand(out,inp));self.adapt=False
    def forward(self,x):return (x.float().sum(-1,keepdim=True)*self.weight[:,0].float()).to(x.dtype)

class DenseFFN(nn.Module):
    def forward(self,x):return x*.01

class Block(AttentionBase):
    def __init__(self,l,dtype):
        nn.Module.__init__(self);self.n1=Norm(2048);self.n2=Norm(2048);self.qn=Norm(128);self.kn=Norm(128)
        for name,shape in SHAPES.items():setattr(self,name,Projection(shape,dtype))
        self.mlp=DenseFFN() if l==0 else MoEBase()
        if l:
            self.mlp.shared=DenseFFN()
            for b in (self.mlp.gate,self.mlp.up,self.mlp.down):b.packed.mul_(.15)
    def forward(self,x):
        z=super().forward(x);return z+self.mlp(self.n2(z))

class Model(nn.Module):
    def __init__(self,dtype):
        super().__init__();self.blocks=nn.ModuleList(Block(l,dtype) for l in range(48));self.norm=Norm(2048)
        self.register_buffer('emb',torch.randn(17,2048).to(dtype)*.1);self.emb_kind='fixture'
        self.register_buffer('head',torch.randn(17,2048)*.02)
    def logits(self,x):return x.float()@self.head.T

def decode(x,k):return x

class Tests(unittest.TestCase):
    def setup_model(self,w,dtype):
        torch.manual_seed(101);m=Model(dtype);a=LoopWindow(w,'combined');b=WindowAdapter();b.b.data.fill_(.2)
        for layer in a.adapters.values():
            layer.attention.deltas['k'].B.data.fill_(.001);layer.attention.deltas['v'].B.data.fill_(.001);layer.router.B.data.fill_(.001)
        return m,a,b
    def test_full_model_cache_slots_and_parity(self):
        for w,dtype in (((3,3),torch.float32),((15,18),torch.float16)):
            m,a,b=self.setup_model(w,dtype);x=m.emb[[1,2,3,4]].unsqueeze(0)
            for repeat in (True,False):
                c=CachedWindow(a,m,b,full_model=True,max_tokens=4,repeat=repeat);y=torch.cat([c.append(x[:,:2]),c.append(x[:,2:3]),c.append(x[:,3:])],1)
                ref=a(m,x,bridge=b,repeat=repeat);tol=.012 if dtype==torch.float16 else 4e-4
                torch.testing.assert_close(y,ref,atol=tol,rtol=tol)
                self.assertEqual(set(c.kv),set(a.schedule(repeat)));self.assertEqual(c.position,4);self.assertEqual(len(c.kv),48+(w[1]-w[0]+1 if repeat else 0))
                self.assertTrue(all(k.shape==(1,4,4,128) for k,v in c.kv.values()))
    def test_greedy_matches_full_prefix(self):
        m,a,b=self.setup_model((15,18),torch.float32);prompt=[1,3];checks=[]
        expected=[];eos=0
        for _ in range(4):
            ids=prompt+expected;y=m.logits(a(m,m.emb[ids].unsqueeze(0),bridge=b)[:,-1:]);token=int(y.argmax().item())
            if token==eos:break
            expected.append(token)
        out=greedy_cached(m,a,b,decode,prompt,vocab=17,eos=eos,n_predict=4,context_limit=8,check_resource=lambda:checks.append(1))
        self.assertEqual(out['tokens'],expected);self.assertEqual(out['decisions'],len(expected)+(len(expected)<4));self.assertEqual(out['stop'],'EOS' if len(expected)<4 else 'LENGTH');self.assertEqual(out['processed_tokens'],len(prompt)+out['decisions']-1);self.assertEqual(out['logical_slots'],52);self.assertEqual(len(checks),1+2*out['decisions'])
        first=int(m.logits(a(m,m.emb[prompt].unsqueeze(0),bridge=b)[:,-1:]).argmax().item())
        stop=greedy_cached(m,a,b,decode,prompt,vocab=17,eos=first,n_predict=4,context_limit=8,check_resource=lambda:None)
        self.assertEqual(stop['tokens'],[]);self.assertEqual(stop['decisions'],1);self.assertEqual(stop['stop'],'EOS')
    def test_logits_atomic_failure_and_policy(self):
        m,a,b=self.setup_model((3,3),torch.float32);c=CachedWindow(a,m,b,full_model=True,max_tokens=6);x=m.emb[[1,2,3]].unsqueeze(0);c.append(x[:,:1],logits_vocab=17);prior=c.kv
        with self.assertRaisesRegex(ValueError,'logits shape'):c.append(x[:,1:],logits_vocab=18)
        self.assertIs(c.kv,prior);self.assertEqual(c.position,1)
        c.append(x[:,1:],logits_vocab=17);c.rewind(1)
        torch.testing.assert_close(c.append(x[:,1:],logits_vocab=17),m.logits(a(m,x,bridge=b)[:,-1:]),atol=4e-4,rtol=4e-4)
        c.repeat=False
        with self.assertRaisesRegex(ValueError,'binding drift'):c.append(x[:,:1])
        with self.assertRaisesRegex(ValueError,'fixed policy drift'):c.reset()
    def test_bad_generation_contract(self):
        m,a,b=self.setup_model((3,3),torch.float32)
        for ids,limit in (([17],8),([1,2],2),([],8)):
            with self.assertRaises(ValueError):greedy_cached(m,a,b,decode,ids,vocab=17,eos=0,n_predict=1,context_limit=limit,check_resource=lambda:self.fail('unexpected resource check'))

if __name__=='__main__':unittest.main()
