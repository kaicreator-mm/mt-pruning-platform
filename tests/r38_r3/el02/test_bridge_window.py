import unittest
import torch
from torch import nn
from test_visit_attention import Base as AttentionBase,Norm
from test_visit_router import Base as MoEBase
from expert_tied_block import ExpertTiedBlock
from loop_window import LoopWindow
from matched_loop import WindowAdapter,window_forward

class Block(AttentionBase):
    def __init__(self):
        super().__init__();self.n2=Norm(2048);self.mlp=MoEBase()
    def forward(self,x):
        z=super().forward(x);return z+self.mlp(self.n2(z))

class Model(nn.Module):
    def __init__(self,window):
        super().__init__();self.blocks=nn.ModuleList(Block() if window[0]<=l<=window[1] else nn.Identity() for l in range(48));self.norm=Norm(2048)

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11);self.x=torch.randn(1,3,2048)
    def test_all_axes_observe_parity(self):
        b=Block()
        for axis in ('control','router','attention','combined'):
            a=ExpertTiedBlock(axis)
            for visit in (0,1):
                for enabled in (False,True):
                    kv=[];routes=[]
                    ref=a(b,self.x,visit=visit,enabled=enabled)
                    y=a(b,self.x,visit=visit,enabled=enabled,observe_kv=lambda *v:kv.append(v),observe_route=lambda *v:routes.append(v))
                    self.assertTrue(torch.equal(ref,y));self.assertEqual(kv[0][0],visit);self.assertEqual(routes[0][0],visit)
                    self.assertEqual(kv[0][1].shape,(1,4,3,128));self.assertEqual(routes[0][1].shape,(3,8))
    def test_window_parity_and_slot_coverage(self):
        for window,count in (((3,3),384),((15,18),408)):
            m=Model(window);bridge=WindowAdapter();bridge.b.data.fill_(.2)
            a=LoopWindow(window,'combined');arm=dict(window=window,mode='sequential_shared_block')
            for enabled in (True,False):
                obs={};y=a(m,self.x,bridge=bridge,repeat=enabled,observe=lambda l,v,k,*p:obs.setdefault((l,v,k),p))
                self.assertTrue(torch.equal(y,window_forward(m,self.x,bridge,arm,enabled=enabled)))
                expected={(l,v) for l in range(window[0],window[1]+1) for v in range(2 if enabled else 1)}
                self.assertEqual(set(obs),{(l,v,k) for l,v in expected for k in ('kv','route')})
                self.assertEqual(8*sum(l!=0 for l,_ in a.schedule(enabled)),count if enabled else 376)
    def test_grad_and_prefix(self):
        w=(15,18);m=Model(w);a=LoopWindow(w,'router');bridge=WindowAdapter();bridge.b.data.fill_(.2)
        ptr={n:t.data_ptr() for n,t in m.named_buffers()};ver={n:t._version for n,t in m.named_buffers()}
        y=a(m,self.x,bridge=bridge);y[:,:,0].square().mean().backward()
        self.assertTrue(all(v.router.B.grad.norm()>0 for v in a.adapters.values()))
        torch.optim.SGD(a.parameters(),lr=.01).step()
        with torch.no_grad():
            obs={};z=a(m,self.x,bridge=bridge,observe=lambda l,v,k,*p:obs.setdefault((l,v,k),p));p=a(m,self.x[:,:2],bridge=bridge)
            self.assertFalse(torch.equal(y,z));torch.testing.assert_close(z[:,:2],p,atol=2e-4,rtol=2e-4)
        self.assertEqual(ptr,{n:t.data_ptr() for n,t in m.named_buffers()});self.assertEqual(ver,{n:t._version for n,t in m.named_buffers()})
    def test_bridge_is_distinct_from_plain_repeat(self):
        m=Model((3,3));a=LoopWindow((3,3),'control');bridge=WindowAdapter();bridge.b.data.fill_(.2)
        self.assertFalse(torch.equal(a(m,self.x),a(m,self.x,bridge=bridge)))
    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):LoopWindow((30,33),'router')
        a=LoopWindow((3,3),'router');m=Model((3,3));m.blocks=nn.ModuleList([nn.Identity()])
        with self.assertRaises(ValueError):a(m,self.x,bridge=WindowAdapter())

if __name__=='__main__':unittest.main()
