import unittest
import torch
from torch import nn
from packed_kv_candidate import PackedKVSession,Geometry,rotate

# Independent full-prefix reference block using identical operation order and
# geometry on a tiny CPU fixture, not the real Hy-MT3 model.
class Block(nn.Module):
    def __init__(self):
        super().__init__();self.n1=nn.LayerNorm(8);self.n2=nn.LayerNorm(8)
        self.q=nn.Linear(8,16,bias=False);self.k=nn.Linear(8,4,bias=False);self.v=nn.Linear(8,4,bias=False)
        self.o=nn.Linear(16,8,bias=False);self.qn=nn.LayerNorm(4);self.kn=nn.LayerNorm(4);self.mlp=nn.Linear(8,8,bias=False)
    def forward(self,x):
        b,n,_=x.shape;y=self.n1(x)
        q=self.qn(self.q(y).reshape(b,n,4,4).transpose(1,2));k=self.kn(self.k(y).reshape(b,n,1,4).transpose(1,2));v=self.v(y).reshape(b,n,1,4).transpose(1,2)
        inv=1./(11158840.0**(torch.arange(0,4,2,dtype=torch.float32)/4));t=torch.arange(n,dtype=torch.float32)[:,None]*inv;emb=torch.cat((t,t),-1)
        c=emb.cos().to(x.dtype);s=emb.sin().to(x.dtype);q=rotate(q,c,s);k=rotate(k,c,s).repeat_interleave(4,dim=1);v=v.repeat_interleave(4,dim=1)
        a=q@k.transpose(-2,-1)*4**-0.5;a=a.masked_fill(torch.ones((n,n),dtype=torch.bool).triu(1),float('-inf'))
        z=(a.softmax(-1,dtype=torch.float32).to(x.dtype)@v).transpose(1,2).contiguous().reshape(b,n,16)
        x=x+self.o(z);return x+self.mlp(self.n2(x))
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.blocks=nn.ModuleList(Block() for _ in range(48));self.norm=nn.LayerNorm(8)
class Adapter(nn.Module):
    # Fixture with nonzero token-local branch/gate. Actual path reuses WindowAdapter.
    def branch(self,h,u,visit,mode,enabled=True):
        if not enabled:return u,None
        if mode=='sequential_shared_block':d=visit(h+.125*(u-h)+.01*u,1)-u
        elif mode=='parallel_nonrecurrent_branch':d=visit(h+.01*h,1)-u
        elif mode=='parameter_only_nonrecurrent_residual':d=.01*u
        else:raise ValueError(mode)
        return u+.1*d,d

def full(m,a,arm,x,enabled=True):
    if arm['window'] is None:
        for b in m.blocks:x=b(x)
    else:
        i,j=arm['window']
        for b in m.blocks[:i]:x=b(x)
        def visit(h,k):
            for b in m.blocks[i:j+1]:h=b(h)
            return h
        u=visit(x,0);x,_=a.branch(x,u,visit,arm['mode'],enabled)
        for b in m.blocks[j+1:]:x=b(x)
    return m.norm(x)

class TestKV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);torch.manual_seed(127);cls.m=Model().eval();cls.a=Adapter();cls.x=torch.randn(1,8,8);cls.geom=Geometry(4,1,4)
    def session(self,arm,enabled=True):return PackedKVSession(self.m,self.a,arm,enabled=enabled,geom=self.geom,max_context=8)
    def test_all_six_arms(self):
        arms=[{'window':None,'mode':'frozen_matched_base'}]+[{'window':w,'mode':m} for w in ([3,3],[15,18]) for m in ('sequential_shared_block','parallel_nonrecurrent_branch')]+[{'window':[3,3],'mode':'parameter_only_nonrecurrent_residual'}]
        with torch.no_grad():
            for arm in arms:
                with self.subTest(arm=arm):
                    s=self.session(arm);obs={};ys=[s.append(self.x[:,:3],obs),s.append(self.x[:,3:4]),s.append(self.x[:,4:])]
                    ref=full(self.m,self.a,arm,self.x)
                    torch.testing.assert_close(torch.cat(ys,dim=1),ref,rtol=2e-5,atol=2e-5)
                    extra=0 if arm['window'] is None or arm['mode']=='parameter_only_nonrecurrent_residual' else arm['window'][1]-arm['window'][0]+1
                    self.assertEqual(len(s.cache),48+extra);self.assertEqual(obs['routed_expert_calls'],3*8*(47+extra));self.assertEqual(s.offset,8)
                    self.assertTrue(all(k.shape[2]==8 for k,v in s.cache.values()))
    def test_rewind_reset_and_context(self):
        arm={'window':[15,18],'mode':'sequential_shared_block'};s=self.session(arm)
        y=s.append(self.x);s.rewind(4);z=s.append(self.x[:,4:]);torch.testing.assert_close(z,y[:,4:],rtol=2e-5,atol=2e-5)
        with self.assertRaises(ValueError):s.append(self.x[:,:1])
        self.assertEqual(s.offset,8);s.reset();self.assertFalse(s.cache);torch.testing.assert_close(s.append(self.x),y)
    def test_disabled(self):
        arm={'window':[3,3],'mode':'sequential_shared_block'};s=self.session(arm,False)
        ref=full(self.m,self.a,{'window':None},self.x);torch.testing.assert_close(s.append(self.x),ref);self.assertEqual(len(s.cache),48)
    def test_failure_atomic(self):
        arm={'window':None,'mode':'frozen_matched_base'};s=self.session(arm);s.append(self.x[:,:2]);before=s.cache
        bad=self.x[:,2:3].clone();bad.fill_(float('nan'))
        with self.assertRaises(ValueError):s.append(bad)
        self.assertIs(s.cache,before);self.assertEqual(s.offset,2)
if __name__=='__main__':unittest.main()
